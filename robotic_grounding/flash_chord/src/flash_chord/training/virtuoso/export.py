# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""One frame-zero FlashCHORD run in the Vega joint_rollout format."""

import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from flash_chord.training.checkpoint import load_checkpoint, read_checkpoint_metadata

from .model import act, initialize


def rollout(sim, s, t, policy):
    """Collect pre-action states and the corresponding final-substep targets."""
    if sim.n != 1:
        raise ValueError("evaluation requires one world")
    joints, targets, poses = [], [], []
    for i in range(len(sim.reference.q)):
        if t.item() != i:
            raise ValueError("expected one frame per unassisted control step")
        joints.append(s.q[0])
        poses.append(np.concatenate((s.pos, s.quat), axis=1))
        s, term, trunc, applied = sim.step(policy(s, t))
        targets.append(applied[0])
        if term.item() or trunc.item():
            break
        t = t + 1
    eligible = bool(trunc.item() and not term.item() and len(joints) == len(sim.reference.q))
    reason = "timeout" if eligible else "tracking_failure" if term.item() else "incomplete_reference"
    for data in (joints, targets, poses):
        if not np.isfinite(data).all():
            raise ValueError("non-finite replay")
    if len(targets) > 1 and not np.any(targets[-1]) and np.any(targets[-2]):
        raise ValueError("terminal command appears reset-cleared")
    return np.stack(joints), np.stack(targets), np.stack(poses), eligible, reason


def export(sim, checkpoint, contract_path, directory):
    if sim.n != 1:
        raise ValueError("use one world to avoid duplicating the deterministic sequence")
    c = json.loads(Path(contract_path).read_text())
    order = c["joint_names"]
    if (
        c["contract_id"] != "vega_sharpa_joint"
        or c["fps"] != 20
        or c["schema_version"] != 1
        or len(order) != 58
        or set(order) != set(sim.names)
        or "timeout" not in c["source_terminations"]
    ):
        raise ValueError("expected the 20 Hz Vega joint contract with the same named joints")
    ids = [sim.names.index(name) for name in order]
    meta = read_checkpoint_metadata(checkpoint)
    for key in ("algorithm", "joints", "objects", "reference_control_sha256", "fps"):
        if meta.get(key) != str(sim.metadata[key]):
            raise ValueError(f"checkpoint mismatch: {key}")
    out = Path(directory)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"choose an empty export directory: {out}")
    s, t = sim.reset(first=True)
    ref = jax.device_put(sim.reference)
    _, template, _ = initialize(jax.random.PRNGKey(0), s, t, ref, int(meta["width"]))
    actor, _ = load_checkpoint(checkpoint, template)
    policy = jax.jit(act)
    joints, targets, poses, eligible, reason = rollout(sim, s, t, lambda state, frame: policy(actor, state, frame, ref))
    manifest = {
        "format": "joint_rollout",
        "schema_version": 1,
        "embodiment_contract": c["contract_id"],
        "embodiment_contract_sha256": hashlib.sha256(
            json.dumps(c, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "joint_names": order,
        "object_names": list(sim.objects),
        "fps": 20,
        "timeout_termination": "timeout",
        "source_task": "flash_chord/vega_virtuoso",
        "checkpoint": Path(checkpoint).name,
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "action_target_source": "control.joint_target_pos at final physics substep",
        "episode_count": 1,
        "episode_lengths": [len(joints)],
        "source_successful_episode_count": int(eligible),
        "source_unsuccessful_episode_count": int(not eligible),
        "termination_reasons": {reason: 1},
        "source_success_criterion": "unassisted full reference without tracking failure",
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "episode_000000.npz",
        joint_pos=joints[:, ids],
        action_target=targets[:, ids],
        object_pose=poses,
        source_success=np.asarray(eligible),
        termination_reasons=np.asarray([reason]),
        env_idx=np.asarray(0),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
