# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Difix3D+ single-step diffusion novel-view artifact repair & 3DGS distillation.

Implements the optional static-scene novel-view enhancement stage for monocular
egocentric 3DGS reconstructions:

1. Synthesize perturbed novel-view camera poses around the observed camera
   trajectory (small lateral/elevation offsets looking toward the scene anchor)
   where narrow-baseline monocular 3DGS typically exhibits floaters or holes.
2. Render noisy novel views from the initial 3DGS model (or consume externally
   rendered views), pair each novel view with its nearest clean training view as
   reference, and run single-step diffusion repair (``nvidia/difix_ref`` via
   ``diffusers`` or a pluggable callable for deterministic offline testing).
3. Register the repaired pseudo-views back into the COLMAP training set with
   full-frame static masks so a short distillation fine-tune cleans novel-view
   artifacts directly inside the 3D Gaussians.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


DEFAULT_DIFIX_MODEL_ID = "nvidia/difix_ref"


@dataclass(frozen=True)
class NovelViewPose:
    """A synthesized novel camera viewpoint paired with its nearest reference frame."""

    view_index: int
    ref_frame_index: int
    c2w: np.ndarray  # (4, 4) float64 OpenCV camera-to-world
    offset_m: tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float


@dataclass(frozen=True)
class DifixReport:
    """Summary emitted after novel-view Difix3D+ repair."""

    enabled: bool
    model_id: str
    num_views_requested: int
    num_views_repaired: int
    repaired_dir: str
    status: str
    reason: str | None = None


def generate_novel_view_cameras(
    c2w_by_frame: dict[int, np.ndarray],
    *,
    num_views: int = 12,
    lateral_offset_m: float = 0.14,
    vertical_offset_m: float = 0.08,
    max_yaw_deg: float = 12.0,
    max_pitch_deg: float = 8.0,
    focus_depth_m: float = 0.9,
) -> list[NovelViewPose]:
    """Generate deterministic novel viewpoints bracketing the observed camera trajectory.

    Each pose is offset in the reference camera's local right/up plane and aimed
    back toward the reference camera's forward look-at point at ``focus_depth_m``
    so the manipulated workspace stays centered in the novel frustum.
    """
    if num_views <= 0 or not c2w_by_frame:
        return []

    frame_ids = sorted(c2w_by_frame.keys())
    picks = np.linspace(0, len(frame_ids) - 1, num=min(num_views, len(frame_ids)), dtype=int)
    out: list[NovelViewPose] = []

    for i in range(int(num_views)):
        ref_idx = frame_ids[int(picks[i % len(picks)])]
        c2w_ref = np.asarray(c2w_by_frame[ref_idx], dtype=np.float64).reshape(4, 4)
        R_ref = c2w_ref[:3, :3]
        t_ref = c2w_ref[:3, 3]

        # Deterministic alternating ring around the reference pose.
        angle = 2.0 * np.pi * (i / max(1, int(num_views)))
        dx = float(lateral_offset_m * np.cos(angle))
        dy = float(vertical_offset_m * np.sin(angle))
        dz = float(-0.04 * np.cos(2.0 * angle))
        local_offset = np.array([dx, dy, dz], dtype=np.float64)
        t_new = t_ref + R_ref @ local_offset

        # Aim +Z axis toward the focus point in front of the reference camera
        # while preserving the reference camera's approximate down (+Y) direction.
        focus_world = t_ref + R_ref @ np.array([0.0, 0.0, float(focus_depth_m)], dtype=np.float64)
        fwd = focus_world - t_new
        fwd_norm = float(np.linalg.norm(fwd))
        if fwd_norm < 1e-6:
            R_new = R_ref.copy()
        else:
            z_axis = fwd / fwd_norm
            down_hint = R_ref[:, 1]
            x_axis = np.cross(down_hint, z_axis)
            x_norm = float(np.linalg.norm(x_axis))
            if x_norm < 1e-6:
                R_new = R_ref.copy()
            else:
                x_axis /= x_norm
                y_axis = np.cross(z_axis, x_axis)
                R_new = np.stack([x_axis, y_axis, z_axis], axis=1)

        # Clamp rotation deviation from R_ref to avoid extreme out-of-distribution views.
        rel_rot = Rotation.from_matrix(R_ref.T @ R_new)
        rot_deg = float(np.rad2deg(rel_rot.magnitude()))
        max_angle = float(np.hypot(max_yaw_deg, max_pitch_deg))
        if rot_deg > max_angle and rot_deg > 1e-6:
            rv = rel_rot.as_rotvec() * (max_angle / rot_deg)
            R_new = R_ref @ Rotation.from_rotvec(rv).as_matrix()

        c2w_new = np.eye(4, dtype=np.float64)
        c2w_new[:3, :3] = R_new
        c2w_new[:3, 3] = t_new

        euler_deg = Rotation.from_matrix(R_ref.T @ R_new).as_euler("yxz", degrees=True)
        out.append(
            NovelViewPose(
                view_index=i,
                ref_frame_index=int(ref_idx),
                c2w=c2w_new,
                offset_m=(dx, dy, dz),
                yaw_deg=float(euler_deg[0]),
                pitch_deg=float(euler_deg[1]),
            )
        )
    return out


def _load_difix_pipeline(model_id: str, device: str = "cuda") -> Any:
    """Lazily load the single-step Difix3D+ pipeline from ``diffusers``."""
    try:
        import torch  # noqa: PLC0415
        from diffusers import DiffusionPipeline  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "Difix3D+ requires `diffusers` and `torch` installed in the static-scene environment."
        ) from exc

    dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
    if not device.startswith("cuda"):
        dtype = torch.float32
    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    pipe = pipe.to(device)
    return pipe


def run_difix_single_step_repair(
    rendered_views: Sequence[tuple[Path, Path]],
    output_dir: Path,
    *,
    model_id: str = DEFAULT_DIFIX_MODEL_ID,
    prompt: str = "remove degradation",
    num_inference_steps: int = 1,
    timestep: int = 199,
    device: str = "cuda",
    repair_fn: Callable[[Image.Image, Image.Image], Image.Image] | None = None,
) -> DifixReport:
    """Repair rendered novel views using single-step Difix3D+ diffusion.

    Parameters
    ----------
    rendered_views:
        Sequence of ``(rendered_novel_path, reference_clean_path)`` pairs.
    output_dir:
        Destination directory where repaired PNG images and ``difix_manifest.json``
        are written.
    repair_fn:
        Optional injectable ``(novel_img, ref_img) -> repaired_img`` callable for
        unit testing or custom backends without downloading remote weights.
    """
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not rendered_views:
        return DifixReport(
            enabled=True,
            model_id=model_id,
            num_views_requested=0,
            num_views_repaired=0,
            repaired_dir=str(output_dir),
            status="skipped",
            reason="no_rendered_novel_views",
        )

    pipe = None
    if repair_fn is None:
        try:
            pipe = _load_difix_pipeline(model_id, device=device)
        except Exception as exc:
            report = DifixReport(
                enabled=True,
                model_id=model_id,
                num_views_requested=len(rendered_views),
                num_views_repaired=0,
                repaired_dir=str(output_dir),
                status="unavailable",
                reason=str(exc),
            )
            (output_dir / "difix_manifest.json").write_text(json.dumps(report.__dict__, indent=2))
            return report

    repaired_entries: list[dict[str, Any]] = []
    for idx, (novel_path, ref_path) in enumerate(rendered_views):
        if not novel_path.is_file() or not ref_path.is_file():
            continue
        with Image.open(novel_path) as im_n, Image.open(ref_path) as im_r:
            novel_img = im_n.convert("RGB")
            ref_img = im_r.convert("RGB")
            orig_size = novel_img.size
            if repair_fn is not None:
                fixed = repair_fn(novel_img, ref_img)
            else:
                result = pipe(
                    prompt,
                    image=novel_img,
                    ref_image=ref_img,
                    num_inference_steps=int(num_inference_steps),
                    timesteps=[int(timestep)],
                    guidance_scale=0.0,
                )
                fixed = result.images[0]
            if fixed.size != orig_size:
                fixed = fixed.resize(orig_size, Image.BICUBIC)
            out_path = output_dir / f"difix_{idx:04d}.png"
            fixed.save(out_path)
            repaired_entries.append(
                {
                    "index": idx,
                    "source_novel": str(novel_path),
                    "reference_clean": str(ref_path),
                    "repaired_path": str(out_path),
                }
            )

    report = DifixReport(
        enabled=True,
        model_id=model_id,
        num_views_requested=len(rendered_views),
        num_views_repaired=len(repaired_entries),
        repaired_dir=str(output_dir),
        status="ok" if repaired_entries else "empty",
    )
    payload = {**report.__dict__, "views": repaired_entries}
    (output_dir / "difix_manifest.json").write_text(json.dumps(payload, indent=2))
    return report
