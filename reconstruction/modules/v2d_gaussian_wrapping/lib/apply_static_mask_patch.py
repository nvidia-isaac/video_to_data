# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idempotently patch upstream Gaussian Wrapping ``train.py`` for static-scene masking.

Upstream ``diego1401/GaussianWrapping`` treats RGBA ``gt_mask`` as an object-cutout
silhouette (painting masked regions to the background color, which carves holes into
a static scene when hands or manipulated objects occlude the background).

This patch adds an optional ``--static_masks_dir`` CLI flag to ``train.py``:
when provided, per-frame binary static masks (255 = static background, 0 = dynamic
foreground hand/object) are applied symmetrically to both ``image`` and ``gt_image``
before L1/SSIM loss computation and to the depth-normal consistency map, so dynamic
foreground pixels contribute zero gradient without carving holes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

_SENTINEL = "# [V2D_STATIC_MASK_PATCH]"

_LOSS_ANCHOR = """        # Rendering loss
        if args.decoupled_appearance or args.exposure_compensation:
            Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.uid)
        else:
            Ll1 = l1_loss(image, gt_image)
        ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), padding="valid")
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)"""

_LOSS_REPLACEMENT = """        # [V2D_STATIC_MASK_PATCH] Exclude dynamic foreground occluders from loss
        v2d_static_mask = None
        if getattr(args, "static_masks_dir", None):
            if not hasattr(viewpoint_cam, "_v2d_static_mask_cache"):
                _mask_tensor = None
                for _ext in (".png", ".jpg", ".jpeg"):
                    _cand = os.path.join(args.static_masks_dir, viewpoint_cam.image_name + _ext)
                    if os.path.isfile(_cand):
                        from PIL import Image as _PILImage
                        _m_im = _PILImage.open(_cand).convert("L")
                        _target_hw = (int(image.shape[1]), int(image.shape[2]))
                        if _m_im.size != (_target_hw[1], _target_hw[0]):
                            _m_im = _m_im.resize((_target_hw[1], _target_hw[0]), resample=_PILImage.NEAREST)
                        _m_arr = (np.asarray(_m_im, dtype=np.float32) > 127.5).astype(np.float32)
                        _mask_tensor = torch.from_numpy(_m_arr).unsqueeze(0)
                        break
                viewpoint_cam._v2d_static_mask_cache = _mask_tensor
            if viewpoint_cam._v2d_static_mask_cache is not None:
                v2d_static_mask = viewpoint_cam._v2d_static_mask_cache.cuda()

        # Rendering loss
        image_for_loss = image if v2d_static_mask is None else (image * v2d_static_mask)
        gt_for_loss = gt_image if v2d_static_mask is None else (gt_image * v2d_static_mask)
        if args.decoupled_appearance or args.exposure_compensation:
            Ll1 = L1_loss_appearance(image_for_loss, gt_for_loss, gaussians, viewpoint_cam.uid)
        else:
            Ll1 = l1_loss(image_for_loss, gt_for_loss)
        ssim_value = fused_ssim(image_for_loss.unsqueeze(0), gt_for_loss.unsqueeze(0), padding="valid")
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)"""

_DEPTH_NORMAL_ANCHOR = """            depth_normal_loss = depth_normal_loss.mean()"""

_DEPTH_NORMAL_REPLACEMENT = """            if v2d_static_mask is not None and depth_normal_loss.ndim >= 2:
                depth_normal_loss = depth_normal_loss * v2d_static_mask.squeeze(0)
            depth_normal_loss = depth_normal_loss.mean()"""

_CLI_ANCHOR = """    parser.add_argument("--wandb_name", type=str, default=None)"""

_CLI_REPLACEMENT = """    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--static_masks_dir", type=str, default=None)"""


def is_patched(train_py: Path) -> bool:
    """Return True if ``train.py`` already carries the V2D static-mask patch."""
    if not train_py.is_file():
        return False
    return _SENTINEL in train_py.read_text(encoding="utf-8", errors="ignore")


def patch_train_py(train_py: Path) -> bool:
    """Apply the static-mask patch to ``gaussian_wrapping/train.py``.

    Returns ``True`` if the file was modified, ``False`` if already patched.
    """
    if not train_py.is_file():
        raise FileNotFoundError(f"Gaussian Wrapping train.py not found: {train_py}")

    raw = train_py.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")

    if _SENTINEL in text:
        return False

    for name, anchor in (
        ("rendering loss", _LOSS_ANCHOR),
        ("depth-normal mean", _DEPTH_NORMAL_ANCHOR),
        ("CLI parser", _CLI_ANCHOR),
    ):
        if anchor not in text:
            raise RuntimeError(
                f"Could not locate {name} anchor in {train_py}; upstream Gaussian Wrapping may have changed."
            )

    text = text.replace(_LOSS_ANCHOR, _LOSS_REPLACEMENT, 1)
    text = text.replace(_DEPTH_NORMAL_ANCHOR, _DEPTH_NORMAL_REPLACEMENT, 1)
    text = text.replace(_CLI_ANCHOR, _CLI_REPLACEMENT, 1)

    train_py.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Path to the cloned diego1401/GaussianWrapping repository root.",
    )
    args = parser.parse_args()
    train_py = args.root / "gaussian_wrapping" / "train.py"
    changed = patch_train_py(train_py)
    status = "patched" if changed else "already patched"
    print(f"[v2d_gaussian_wrapping] {train_py}: {status}")


if __name__ == "__main__":
    main()
