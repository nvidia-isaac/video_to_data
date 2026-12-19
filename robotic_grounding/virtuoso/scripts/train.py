# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone CLI entry point for Virtuoso differentiable world-model training."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, type=Path, help="Stage 2 motion_v1 Parquet file or partition directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for policy/model safetensors")
    parser.add_argument("--contract", type=Path, default=None, help="Optional EmbodimentContract JSON")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--static-scene-mesh", type=Path, help="Optional Stage 1 scene_collision_mesh.obj")
    scene.add_argument("--simfoundry-scene", type=Path, help="Vega fixed_scene.npz from run_e2e.sh simfoundry")
    parser.add_argument(
        "--static-scene-placement",
        type=Path,
        default=None,
        help="Optional placement.json or *_vega_sharpa_ik.npz transforming --static-scene-mesh into robot world",
    )
    parser.add_argument("--device", default="cuda:0", help="Warp device (e.g. cuda:0 or cpu)")
    parser.add_argument("--num-envs", type=int, default=32, help="Parallel MuJoCo-Warp worlds")
    parser.add_argument("--iterations", type=int, default=256, help="Control-step outer iterations")
    parser.add_argument("--warmup", type=int, default=32, help="World-model warmup iterations before actor updates")
    parser.add_argument("--capacity", type=int, default=256, help="Replay ring buffer capacity (steps per env)")
    parser.add_argument("--batch", type=int, default=128, help="Replay minibatch size")
    parser.add_argument("--width", type=int, default=256, help="MLP hidden width")
    parser.add_argument("--updates", type=int, default=2, help="World-model gradient steps per iteration")
    parser.add_argument("--k", type=int, default=4, help="Autoregressive world-model supervision horizon")
    parser.add_argument("--h", type=int, default=8, help="Differentiable imagination rollout horizon")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fps", type=int, default=20, help="Control frequency [Hz]")
    parser.add_argument("--motion-speed", type=float, default=0.5, help="Reference playback speed factor")
    parser.add_argument("--substeps", type=int, default=10, help="Physics substeps per control step")
    parser.add_argument("--decompose-objects", action="store_true", help="Enable CoACD convex decomposition for objects")
    parser.add_argument("--no-gpu-replay", action="store_true", help="Keep replay buffer in host NumPy memory")
    parser.add_argument("--log-interval", type=int, default=25, help="Logging interval in iterations")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import warp as wp

    from virtuoso.rl.trainer import train
    from virtuoso.schema import ControlConfig, SimConfig, TrainingConfig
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
        convex_decompose=args.decompose_objects,
    )
    sim_cfg = SimConfig(
        device=args.device,
        num_envs=args.num_envs,
        fps=args.fps,
        substeps=args.substeps,
        seed=args.seed,
    )
    train_cfg = TrainingConfig(
        seed=args.seed,
        iterations=args.iterations,
        capacity=args.capacity,
        batch=args.batch,
        width=args.width,
        warmup=args.warmup,
        updates=args.updates,
        k=args.k,
        h=args.h,
        log_interval=args.log_interval,
        gpu_replay=not args.no_gpu_replay,
    )
    with wp.ScopedDevice(args.device):
        sim = MuJoCoWarpBackend(task, sim_cfg=sim_cfg, control_cfg=ControlConfig())
        try:
            ckpt = train(sim, train_cfg, args.output_dir)
        finally:
            sim.close()
    print(ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
