# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refine a kinematically retargeted Parquet with Annealed Sampling-MPC (MPPI) + Physics Gate.

Bridges SPIDER's annealed physics sampling, Do as I Do's random external force
perturbations, and CHORD's contact-wrench tracking objective directly on top of
FlashCHORD's MuJoCo-Warp ``BaseEnv``.

Usage (inside the FlashCHORD container):
    # Refine one sequence and run Tier A/B/C Physics Gate
    python scripts/refine_retarget_mppi.py \
        --parquet /v2d/assets/human_motion_data/ego_recon/processed/sequence_id=tissue_box_simple/robot_name=sharpa_wave \
        --output_dir outputs/refined/tissue_box_simple \
        --world_count 256

    # Also generate 4 SPIDER-style physically augmented variants (scale / friction / mass / XY jitter)
    python scripts/refine_retarget_mppi.py \
        --parquet <path> --output_dir outputs/refined/tissue_box_simple \
        --world_count 256 --augment_variants 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from flash_chord.embodiments.sharpa_hands import SharpaHands, SharpaHandsConfig
from flash_chord.envs.base import BaseEnv, BaseEnvConfig
from flash_chord.objectives.config import (
    ContactSupportObjectiveTermConfig,
    ObjectiveConfig,
    ObjectiveTermConfig,
    ShapedObjectiveTermConfig,
)
from flash_chord.runtime.actions.hand_pose import ActionConfig
from flash_chord.runtime.sim import SimConfig
from flash_chord.sampling.config import (
    AugmentationConfig,
    MPPIConfig,
    PerturbationConfig,
    PhysicsGateConfig,
)
from flash_chord.sampling.export import (
    AugmentationVariant,
    export_refined_parquet,
    generate_augmentation_variants,
)
from flash_chord.sampling.mppi import BaseEnvRolloutBackend, FlashChordMPPIRefiner
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.scene.setup import setup_scene


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Physics-based retarget refinement via FlashCHORD Annealed MPPI + Physics Gate."
    )
    parser.add_argument("--parquet", type=Path, required=True, help="Input retargeted Parquet or directory.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory for refined Parquet + report.")
    parser.add_argument("--device", type=str, default=None, help="Warp device (e.g. 'cuda:0' or 'cpu').")
    parser.add_argument("--world_count", type=int, default=256, help="Number of parallel MPPI rollout worlds.")
    parser.add_argument("--horizon", type=int, default=16, help="MPPI receding planning horizon (control frames).")
    parser.add_argument("--iterations", type=int, default=6, help="Annealed MPPI iterations per control step.")
    parser.add_argument("--sigma_init", type=float, default=0.35, help="Initial MPPI noise std.")
    parser.add_argument("--sigma_final", type=float, default=0.05, help="Final annealed MPPI noise std.")
    parser.add_argument("--temperature", type=float, default=0.2, help="MPPI softmax temperature.")
    parser.add_argument("--force_std", type=float, default=0.5, help="Random external force perturbation std [N].")
    parser.add_argument("--torque_std", type=float, default=0.02, help="Random external torque perturbation std [N*m].")
    parser.add_argument("--control_fps", type=float, default=20.0, help="Control rate [Hz] (matches sim/rl.yaml).")
    parser.add_argument("--substeps", type=int, default=5, help="Physics substeps per control frame.")
    parser.add_argument("--motion_speed", type=float, default=0.5, help="Playback speed multiplier.")
    parser.add_argument("--motion_start_frame", type=int, default=0, help="Start frame index after resampling.")
    parser.add_argument("--motion_end_frame", type=int, default=-1, help="End frame index (-1 = full sequence).")
    parser.add_argument("--include_support", action="store_true", default=False, help="Load support-surface USDA.")
    parser.add_argument("--no_decompose", action="store_true", default=False, help="Disable CoACD convex decomposition.")
    parser.add_argument("--augment_variants", type=int, default=0, help="Number of SPIDER-style physics augmentations.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args(argv)


def _apply_variant_mass_and_offset(scene, variant: AugmentationVariant) -> None:
    """Scale object body masses and add planar root offsets for one augmentation variant."""
    if variant.mass_scale != 1.0:
        mass = scene.model.body_mass.numpy()
        bodies_per_world = scene.model.body_count // scene.world_count
        for w in range(scene.world_count):
            for obj in scene.objects:
                for body in obj.bodies:
                    mass[w * bodies_per_world + body.body_id] *= variant.mass_scale
        scene.model.body_mass.assign(mass)
    dx, dy = variant.root_xy_offset_m
    if dx != 0.0 or dy != 0.0:
        scene.object_root_position_offsets_w[:, :, 0] += dx
        scene.object_root_position_offsets_w[:, :, 1] += dy


def _run_one(
    args: argparse.Namespace,
    mppi_cfg: MPPIConfig,
    out_dir: Path,
    *,
    variant: AugmentationVariant | None = None,
    warm_actions: np.ndarray | None = None,
):
    embodiment = SharpaHands(config=SharpaHandsConfig())
    collision = CollisionPolicy()
    scale = variant.object_scale if variant is not None else 1.0
    friction = variant.contact_friction if variant is not None else 1.0

    setup = setup_scene(
        parquet=args.parquet,
        control_fps=args.control_fps,
        motion_speed=args.motion_speed,
        embodiment=embodiment,
        collision=collision,
        world_count=args.world_count,
        include_support=args.include_support,
        decompose_objects=not args.no_decompose,
        object_scale_min=scale,
        object_scale_max=scale,
        contact_friction=friction,
        motion_start_frame=args.motion_start_frame,
        motion_end_frame=args.motion_end_frame,
    )
    if variant is not None:
        _apply_variant_mass_and_offset(setup.scene, variant)

    env_cfg = BaseEnvConfig(
        sim=SimConfig(
            fps=args.control_fps,
            substeps=args.substeps,
            njmax=512,
            nconmax=256,
        ),
        action=ActionConfig(),
        objective=ObjectiveConfig(
            object_keypoints=ShapedObjectiveTermConfig(weight=10.0, var=0.1),
            hand_keypoints=ShapedObjectiveTermConfig(weight=2.0, var=0.1),
            hand_joint_pos=ShapedObjectiveTermConfig(weight=1.0, var=1.0),
            contact_wrench_support=ContactSupportObjectiveTermConfig(weight=5.0),
            missed_contact=ObjectiveTermConfig(weight=-1.0),
            unintended_contact=ObjectiveTermConfig(weight=-2.0),
            termination=ObjectiveTermConfig(weight=-50.0),
            action_rate_l2=ObjectiveTermConfig(weight=-0.05),
            action_l2=ObjectiveTermConfig(weight=-0.01),
        ),
        voc_scale=1.0,
    )
    env = BaseEnv(setup.scene, setup.reference, env_cfg, device=args.device)
    backend = BaseEnvRolloutBackend(env)
    refiner = FlashChordMPPIRefiner(backend, mppi_cfg)
    result = refiner.refine(initial_actions=warm_actions)

    # Extract exact wrist / finger q IDs from HandLayout for ManoSharpa Parquet export.
    wrist_pos_q_ids: dict[str, tuple[int, ...]] = {}
    wrist_orient_q_id: dict[str, int] = {}
    finger_q_ids: dict[str, tuple[int, ...]] = {}
    layout = setup.scene.layout
    for hand in layout.hands:
        side = hand.side
        if hand.wrist_pos_q_ids:
            wrist_pos_q_ids[side] = hand.wrist_pos_q_ids
        if hand.wrist_orient_q_id >= 0:
            wrist_orient_q_id[side] = hand.wrist_orient_q_id
        if hand.finger_q_ids:
            finger_q_ids[side] = hand.finger_q_ids

    paths = export_refined_parquet(
        args.parquet,
        out_dir,
        result,
        control_fps=args.control_fps,
        variant=variant,
        wrist_pos_q_ids=wrist_pos_q_ids or None,
        wrist_orient_q_id=wrist_orient_q_id or None,
        finger_q_ids=finger_q_ids or None,
    )
    return result, paths


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mppi_cfg = MPPIConfig(
        horizon=args.horizon,
        num_iterations=args.iterations,
        sigma_init=args.sigma_init,
        sigma_final=args.sigma_final,
        temperature=args.temperature,
        seed=args.seed,
        perturbation=PerturbationConfig(
            force_std_n=args.force_std,
            torque_std_nm=args.torque_std,
        ),
        gate=PhysicsGateConfig(),
    )

    result, paths = _run_one(args, mppi_cfg, args.output_dir)
    print(
        f"[refine_retarget_mppi] nominal tier={result.gate.tier} "
        f"mppe={result.gate.mean_mppe_cm:.2f}cm "
        f"completion={result.gate.completion_ratio:.1%} "
        f"perturbed_survival={result.gate.perturbed_survival_ratio:.1%} "
        f"-> {paths['parquet']}"
    )

    manifest: dict[str, object] = {
        "nominal": {"gate": result.gate.to_dict(), "parquet": str(paths["parquet"])},
        "augmentations": [],
    }

    if args.augment_variants > 0 and result.gate.tier in ("A", "B"):
        aug_cfg = AugmentationConfig(num_variants=args.augment_variants, seed=args.seed)
        variants = generate_augmentation_variants(aug_cfg)
        aug_entries = []
        for var in variants:
            var_dir = args.output_dir / f"aug_{var.variant_id:03d}"
            var_res, var_paths = _run_one(
                args, mppi_cfg, var_dir, variant=var, warm_actions=result.refined_actions
            )
            kept = var_res.gate.tier in aug_cfg.keep_tiers
            print(
                f"  [aug_{var.variant_id:03d}] scale={var.object_scale:.3f} "
                f"mu={var.contact_friction:.2f} mass={var.mass_scale:.2f} "
                f"tier={var_res.gate.tier} mppe={var_res.gate.mean_mppe_cm:.2f}cm kept={kept}"
            )
            aug_entries.append(
                {
                    "variant": var.to_dict(),
                    "kept": kept,
                    "gate": var_res.gate.to_dict(),
                    "parquet": str(var_paths["parquet"]),
                }
            )
        manifest["augmentations"] = aug_entries

    manifest_path = args.output_dir / "refinement_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"[refine_retarget_mppi] wrote manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
