# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Export single or parallel perturbed Virtuoso rollouts in Stage 4 joint_rollout format."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, type=Path, help="Stage 2 motion_v1 Parquet file or partition directory")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained Virtuoso policy .safetensors")
    parser.add_argument("--contract", required=True, type=Path, help="EmbodimentContract JSON")
    parser.add_argument("--export-dir", required=True, type=Path, help="Output directory for manifest.json and episode_*.npz")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--static-scene-mesh", type=Path, help="Optional Stage 1 scene_collision_mesh.obj")
    scene.add_argument("--simfoundry-scene", type=Path, help="Vega fixed_scene.npz from run_e2e.sh simfoundry")
    parser.add_argument(
        "--static-scene-placement",
        type=Path,
        default=None,
        help="Optional placement.json or *_vega_sharpa_ik.npz transforming --static-scene-mesh into robot world",
    )
    parser.add_argument("--device", default="cuda:0", help="Warp device")
    parser.add_argument("--num-envs", type=int, default=1, help="Parallel simulator worlds")
    parser.add_argument("--num-episodes", type=int, default=None, help="Total episodes to export (defaults to --num-envs)")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on rollout length")
    parser.add_argument("--seed", type=int, default=41, help="Random seed for reset perturbations")
    parser.add_argument("--fps", type=int, default=20, help="Control frequency [Hz]")
    parser.add_argument("--motion-speed", type=float, default=0.5, help="Reference playback speed factor")
    parser.add_argument("--substeps", type=int, default=10, help="Physics substeps per control step")
    parser.add_argument("--reset-arm-noise-rad", type=float, default=0.0)
    parser.add_argument("--reset-finger-noise-rad", type=float, default=0.0)
    parser.add_argument("--reset-object-xy-noise-m", type=float, default=0.0)
    parser.add_argument("--reset-object-yaw-noise-rad", type=float, default=0.0)
    parser.add_argument("--replace-export", action="store_true", help="Clear existing export directory before writing")
    parser.add_argument("--allow-cross-task", action="store_true", help="Skip strict single-reference hash verification")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import warp as wp

    from virtuoso.export.rollouts import export_rollouts
    from virtuoso.schema import ControlConfig, ResetNoiseSpec, SimConfig
    from virtuoso.sim.mujoco_warp import MuJoCoWarpBackend
    from virtuoso.tasks import load_motion_v1_task

    task = load_motion_v1_task(
        args.parquet,
        fps=args.fps,
        motion_speed=args.motion_speed,
        contract_path=args.contract,
        static_collision_mesh=args.static_scene_mesh,
        static_collision_placement=args.static_scene_placement,
        simfoundry_scene=args.simfoundry_scene,
    )
    sim_cfg = SimConfig(
        device=args.device,
        num_envs=args.num_envs,
        fps=args.fps,
        substeps=args.substeps,
        seed=args.seed,
    )
    noise = ResetNoiseSpec(
        arm_noise_rad=args.reset_arm_noise_rad,
        finger_noise_rad=args.reset_finger_noise_rad,
        object_xy_noise_m=args.reset_object_xy_noise_m,
        object_yaw_noise_rad=args.reset_object_yaw_noise_rad,
    )
    with wp.ScopedDevice(args.device):
        sim = MuJoCoWarpBackend(task, sim_cfg=sim_cfg, control_cfg=ControlConfig())
        try:
            manifest = export_rollouts(
                sim,
                args.checkpoint,
                args.contract,
                args.export_dir,
                num_episodes=args.num_episodes,
                init_noise=noise if noise.enabled else None,
                max_steps=args.max_steps,
                replace_export=args.replace_export,
                strict_reference_hash=not args.allow_cross_task,
            )
        finally:
            sim.close()
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
