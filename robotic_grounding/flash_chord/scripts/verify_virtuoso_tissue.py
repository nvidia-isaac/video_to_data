# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Train or load a Vega actor and score a fresh, unassisted tissue-box rollout."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import warp as wp
from groot_finetune.closed_loop.evaluation import evaluate_lift_hold
from groot_finetune.contracts import VEGA_SHARPA_JOINT, write_embodiment_contract
from groot_finetune.replay_export import load_replay_export
from groot_finetune.task_profile import load_task_profile

from flash_chord.configuration import compose_config
from flash_chord.training.virtuoso.export import export, rollout
from flash_chord.training.virtuoso.runner import train
from flash_chord.training.virtuoso.vega import build_vega

GROUNDING = Path(__file__).resolve().parents[2]
MOTION = (
    GROUNDING
    / "source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/processed"
    / "sequence_id=tissue_box_simple/robot_name=vega_sharpa"
)
PROFILE = GROUNDING / "groot_finetune/task_profiles/tissue_box_lift_hold.json"


def score(poses, complete, evaluator):
    result = evaluate_lift_hold(poses[:, 0, 2], config=evaluator)
    return {
        "frames": len(poses),
        "complete": complete,
        "passed": bool(complete and result.success),
        "task": asdict(result),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, help="Skip training and evaluate an existing tissue-box actor.")
    parser.add_argument(
        "--compare-zero", action="store_true", help="Also simulate the reference drive with zero residual."
    )
    args = parser.parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error("choose an empty output directory")
    cfg = compose_config("train_virtuoso")
    cfg.task.parquet = str(MOTION)
    cfg.training.device = args.device
    cfg.scene.world_count = 1
    cfg.output_dir = str(out)
    evaluator = load_task_profile(PROFILE).evaluator
    contract = out / "embodiment.json"
    write_embodiment_contract(contract, VEGA_SHARPA_JOINT)
    results = {}
    with wp.ScopedDevice(args.device):
        ckpt = args.checkpoint or train(build_vega(cfg), cfg.training, out, cfg.logging.log_interval)
        sim = build_vega(cfg)
        manifest = export(sim, ckpt, contract, out / "rollout")
        replay = load_replay_export(
            out / "rollout", VEGA_SHARPA_JOINT, ("tissue_box_simple",), source_success_only=False
        )
        (episode,) = replay.episodes
        results["checkpoint_sha256"] = manifest["checkpoint_sha256"]
        results["termination"] = manifest["termination_reasons"]
        results["policy"] = score(episode.object_pose, episode.source_success, evaluator)
        if args.compare_zero:
            baseline = build_vega(cfg)
            state, frame = baseline.reset(first=True)
            _, zero_targets, poses, complete, _ = rollout(baseline, state, frame, lambda s, t: np.zeros_like(s.q))
            results["zero_residual"] = score(poses, complete, evaluator)
            order = [baseline.names.index(name) for name in VEGA_SHARPA_JOINT.joint_names]
            shared = min(len(episode.action_target), len(zero_targets))
            delta = episode.action_target[:shared] - zero_targets[:shared, order]
            results["target_delta_rms_rad"] = float(np.sqrt(np.mean(delta**2)))
            # Preserve early stops as missing samples instead of extending the last pose.
            trace = np.full((len(sim.reference.q), 4), np.nan)
            trace[:, 0] = np.arange(len(trace)) / VEGA_SHARPA_JOINT.fps
            for col, z in enumerate((sim.reference.pos[:, 2], episode.object_pose[:, 0, 2], poses[:, 0, 2]), 1):
                trace[: len(z), col] = z - z[0]
            np.savetxt(
                out / "lift.csv",
                trace,
                delimiter=",",
                header="time_s,reference_m,policy_m,zero_residual_m",
                comments="",
                fmt="%.8f",
            )
    report = json.dumps(results, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n")
    print(report)
    return 0 if results["policy"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
