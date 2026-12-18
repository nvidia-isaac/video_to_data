# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Train or load a standalone Virtuoso Vega actor and score an unassisted tissue-box rollout."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

GROUNDING = Path(__file__).resolve().parents[2]
if str(GROUNDING) not in sys.path:
    sys.path.insert(0, str(GROUNDING))

import numpy as np
import warp as wp
from groot_finetune.closed_loop.evaluation import evaluate_lift_hold
from groot_finetune.contracts import VEGA_SHARPA_JOINT, write_embodiment_contract
from groot_finetune.replay_export import load_replay_export
from groot_finetune.task_profile import load_task_profile

from virtuoso.export.rollouts import export_rollouts, rollout_batch
from virtuoso.rl.trainer import train
from virtuoso.schema import ControlConfig, SimConfig, TrainingConfig
from virtuoso.sim.mujoco_warp import MuJoCoWarpBackend
from virtuoso.tasks import load_motion_v1_task

MOTION = (
    GROUNDING
    / "source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/processed"
    / "sequence_id=tissue_box_simple/robot_name=vega_sharpa"
)
PROFILE = GROUNDING / "groot_finetune/task_profiles/tissue_box_lift_hold.json"


def score(poses: np.ndarray, complete: bool, evaluator) -> dict:
    result = evaluate_lift_hold(poses[:, 0, 2], config=evaluator)
    return {
        "frames": int(len(poses)),
        "complete": bool(complete),
        "passed": bool(complete and result.success),
        "task": asdict(result),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=256)
    parser.add_argument("--checkpoint", type=Path, help="Skip training and evaluate an existing policy.")
    parser.add_argument("--compare-zero", action="store_true", help="Also run a zero-residual reference baseline.")
    args = parser.parse_args(argv)

    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error("choose an empty output directory")
    out.mkdir(parents=True, exist_ok=True)

    evaluator = load_task_profile(PROFILE).evaluator
    contract_path = out / "embodiment.json"
    write_embodiment_contract(contract_path, VEGA_SHARPA_JOINT)

    task = load_motion_v1_task(MOTION, fps=20, contract_path=contract_path)
    sim_cfg = SimConfig(device=args.device, num_envs=1, fps=20, substeps=10, seed=42)
    train_cfg = TrainingConfig(
        seed=42,
        iterations=args.iterations,
        gpu_replay=args.device != "cpu",
    )

    results: dict = {}
    with wp.ScopedDevice(args.device):
        if args.checkpoint is not None:
            ckpt = args.checkpoint
        else:
            train_sim = MuJoCoWarpBackend(task, sim_cfg=sim_cfg, control_cfg=ControlConfig())
            ckpt = train(train_sim, train_cfg, out)
            train_sim.close()

        eval_sim = MuJoCoWarpBackend(task, sim_cfg=sim_cfg, control_cfg=ControlConfig())
        manifest = export_rollouts(eval_sim, ckpt, contract_path, out / "rollout")
        replay = load_replay_export(
            out / "rollout",
            VEGA_SHARPA_JOINT,
            ("tissue_box_simple",),
            source_success_only=False,
        )
        (episode,) = replay.episodes
        results["checkpoint_sha256"] = manifest["checkpoint_sha256"]
        results["termination"] = manifest["termination_reasons"]
        results["policy"] = score(episode.object_pose, episode.source_success, evaluator)

        if args.compare_zero:
            baseline = MuJoCoWarpBackend(task, sim_cfg=sim_cfg, control_cfg=ControlConfig())
            (zero_ep,) = rollout_batch(baseline, lambda s, t: np.zeros_like(s.q))
            results["zero_residual"] = score(zero_ep["object_pose"], zero_ep["source_success"], evaluator)
            shared = min(len(episode.action_target), len(zero_ep["action_target"]))
            delta = episode.action_target[:shared] - zero_ep["action_target"][:shared]
            results["target_delta_rms_rad"] = float(np.sqrt(np.mean(delta**2)))
            trace = np.full((len(eval_sim.reference.q), 4), np.nan)
            trace[:, 0] = np.arange(len(trace)) / VEGA_SHARPA_JOINT.fps
            for col, z in enumerate(
                (eval_sim.reference.pos[:, 2], episode.object_pose[:, 0, 2], zero_ep["object_pose"][:, 0, 2]),
                1,
            ):
                trace[: len(z), col] = z - z[0]
            np.savetxt(
                out / "lift.csv",
                trace,
                delimiter=",",
                header="time_s,reference_m,policy_m,zero_residual_m",
                comments="",
                fmt="%.8f",
            )
            baseline.close()
        eval_sim.close()

    report = json.dumps(results, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0 if results["policy"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
