# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-episode and batched Stage 4 joint_rollout export strictly matching groot_finetune."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Callable

import jax
import numpy as np

from ..schema import ResetNoiseSpec
from ..sim.protocol import SimBackend
from ..world_model.dynamics import act, initialize, load_checkpoint, read_checkpoint_metadata


def rollout_batch(
    sim: SimBackend,
    policy_fn: Callable[[Any, np.ndarray], Any],
    *,
    init_noise: ResetNoiseSpec | None = None,
    max_steps: int | None = None,
) -> list[dict[str, Any]]:
    """Run all ``sim.num_envs`` worlds from frame 0 until completion and return per-env episodes."""
    num_frames = int(sim.reference.q.shape[0])
    horizon = num_frames if max_steps is None else min(int(max_steps), num_frames)
    state, t = sim.reset(first=True, init_noise=init_noise)

    n = sim.num_envs
    active = np.ones(n, dtype=bool)
    joints: list[list[np.ndarray]] = [[] for _ in range(n)]
    targets: list[list[np.ndarray]] = [[] for _ in range(n)]
    poses: list[list[np.ndarray]] = [[] for _ in range(n)]
    reasons: list[str] = ["incomplete_reference"] * n
    eligible: list[bool] = [False] * n

    for step_idx in range(horizon):
        if not active.any():
            break
        action = np.asarray(policy_fn(state, t), dtype=np.float32)
        for env_i in np.nonzero(active)[0]:
            joints[env_i].append(np.asarray(state.q[env_i], dtype=np.float32).copy())
            pose = np.concatenate((state.pos[env_i], state.quat[env_i]), axis=-1).astype(np.float32)
            poses[env_i].append(pose[None, :])  # [1, 7]

        step = sim.step(action)
        term = np.asarray(step.terminated, dtype=bool)
        trunc = np.asarray(step.truncated, dtype=bool)

        for env_i in np.nonzero(active)[0]:
            targets[env_i].append(np.asarray(step.applied_target[env_i], dtype=np.float32).copy())
            if term[env_i] or trunc[env_i]:
                reached_end = bool(trunc[env_i] and not term[env_i] and len(joints[env_i]) == horizon)
                eligible[env_i] = reached_end
                reasons[env_i] = (
                    "timeout"
                    if reached_end
                    else ("tracking_failure" if term[env_i] else "incomplete_reference")
                )
                active[env_i] = False

        state = step.state
        t = t + active.astype(np.int32)

    # When max_steps < num_frames, environments that complete the full requested
    # horizon without early termination succeeded over that horizon.
    for env_i in np.nonzero(active)[0]:
        if len(joints[env_i]) == horizon:
            eligible[env_i] = True
            reasons[env_i] = "timeout"
            active[env_i] = False

    episodes: list[dict[str, Any]] = []
    for env_i in range(n):
        j_arr = np.stack(joints[env_i], axis=0)
        a_arr = np.stack(targets[env_i], axis=0)
        p_arr = np.stack(poses[env_i], axis=0)
        for arr in (j_arr, a_arr, p_arr):
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite replay array in env {env_i}")
        if len(a_arr) > 1 and not np.any(a_arr[-1]) and np.any(a_arr[-2]):
            raise ValueError(f"terminal command appears reset-cleared in env {env_i}")
        episodes.append(
            {
                "joint_pos": j_arr,
                "action_target": a_arr,
                "object_pose": p_arr,
                "source_success": bool(eligible[env_i]),
                "reason": reasons[env_i],
                "env_idx": env_i,
            }
        )
    return episodes


def _validate_contract_and_checkpoint(
    sim: SimBackend,
    checkpoint: Path,
    contract: dict[str, Any],
    *,
    strict_reference_hash: bool,
) -> tuple[list[int], dict[str, str]]:
    order = contract["joint_names"]
    if (
        contract.get("schema_version") != 1
        or int(contract.get("fps", -1)) != int(sim.metadata["fps"])
        or set(order) != set(sim.joint_names)
        or len(order) != len(sim.joint_names)
        or "timeout" not in contract.get("source_terminations", ())
    ):
        raise ValueError(
            "embodiment contract does not match simulator FPS, joint names, or timeout termination"
        )
    meta = read_checkpoint_metadata(checkpoint)
    required_keys = ["algorithm", "joints", "fps"]
    if strict_reference_hash:
        required_keys.extend(("objects", "reference_control_sha256"))
    elif "control_sha256" in meta and "control_sha256" in sim.metadata:
        required_keys.append("control_sha256")
    for key in required_keys:
        if meta.get(key) != str(sim.metadata.get(key)):
            raise ValueError(f"checkpoint mismatch on {key!r}: {meta.get(key)!r} != {sim.metadata.get(key)!r}")
    joint_order_ids = [sim.joint_names.index(name) for name in order]
    return joint_order_ids, meta


def export_rollouts(
    sim: SimBackend,
    checkpoint: str | Path,
    contract_path: str | Path,
    directory: str | Path,
    *,
    num_episodes: int | None = None,
    init_noise: ResetNoiseSpec | None = None,
    max_steps: int | None = None,
    replace_export: bool = False,
    strict_reference_hash: bool = True,
) -> dict[str, Any]:
    """Export one or more Virtuoso rollouts in the ``groot_finetune`` ``joint_rollout`` format."""
    ckpt_path = Path(checkpoint).expanduser().resolve()
    contract_file = Path(contract_path).expanduser().resolve()
    out_dir = Path(directory).expanduser().resolve()
    contract = json.loads(contract_file.read_text(encoding="utf-8"))
    order = contract["joint_names"]

    ids, meta = _validate_contract_and_checkpoint(
        sim,
        ckpt_path,
        contract,
        strict_reference_hash=strict_reference_hash,
    )

    total_target = sim.num_envs if num_episodes is None else int(num_episodes)
    if total_target < 1:
        raise ValueError(f"num_episodes must be >= 1, got {total_target}")
    if init_noise is None and total_target > 1:
        raise ValueError("exporting multiple deterministic episodes without init_noise would duplicate trajectories")

    if out_dir.exists() and any(out_dir.iterdir()):
        if not replace_export:
            raise FileExistsError(f"choose an empty export directory (or pass replace_export=True): {out_dir}")
        shutil.rmtree(out_dir)

    # Load actor weights once
    s0, t0 = sim.reset(first=True)
    ref = jax.device_put(sim.reference)
    _, template, _ = initialize(jax.random.PRNGKey(0), s0, t0, ref, int(meta["width"]))
    actor, _ = load_checkpoint(ckpt_path, template)
    policy = jax.jit(act)

    collected: list[dict[str, Any]] = []
    while len(collected) < total_target:
        batch_eps = rollout_batch(
            sim,
            lambda st, fr: policy(actor, st, fr, ref),
            init_noise=init_noise,
            max_steps=max_steps,
        )
        needed = total_target - len(collected)
        collected.extend(batch_eps[:needed])

    out_dir.mkdir(parents=True, exist_ok=True)
    lengths: list[int] = []
    success_count = 0
    reason_counts: dict[str, int] = {}

    for ep_idx, ep in enumerate(collected):
        lengths.append(int(ep["joint_pos"].shape[0]))
        ok = bool(ep["source_success"])
        success_count += int(ok)
        reason = str(ep["reason"])
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        np.savez_compressed(
            out_dir / f"episode_{ep_idx:06d}.npz",
            joint_pos=ep["joint_pos"][:, ids],
            action_target=ep["action_target"][:, ids],
            object_pose=ep["object_pose"],
            source_success=np.asarray(ok),
            termination_reasons=np.asarray([reason]),
            env_idx=np.asarray(ep["env_idx"]),
        )

    contract_sha = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "format": "joint_rollout",
        "schema_version": 1,
        "embodiment_contract": contract["contract_id"],
        "embodiment_contract_sha256": contract_sha,
        "joint_names": order,
        "object_names": list(sim.object_names),
        "fps": int(contract["fps"]),
        "timeout_termination": "timeout",
        "source_task": f"virtuoso/{sim.metadata.get('sim_backend', 'mujoco_warp')}",
        "checkpoint": ckpt_path.name,
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "action_target_source": "control.joint_target_pos at final physics substep",
        "episode_count": len(collected),
        "episode_lengths": lengths,
        "source_successful_episode_count": success_count,
        "source_unsuccessful_episode_count": len(collected) - success_count,
        "termination_reasons": reason_counts,
        "source_success_criterion": "unassisted full reference without tracking failure",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
