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

_LOSS_REPLACEMENT = """        # [V2D_STATIC_MASK_PATCH] Unbiased static-mask loss (exposure before mask, eroded SSIM, mask-normalized)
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
        if v2d_static_mask is None:
            if args.decoupled_appearance or args.exposure_compensation:
                Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.uid)
            else:
                Ll1 = l1_loss(image, gt_image)
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), padding="valid")
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        else:
            _valid_px = v2d_static_mask.sum().clamp_min(1.0)
            image_for_loss = image * v2d_static_mask
            gt_for_loss = gt_image * v2d_static_mask
            if args.decoupled_appearance or args.exposure_compensation:
                # Apply affine appearance transform on full render BEFORE masking so dynamic
                # zeros never bias exposure offset/gain estimation.
                _exp = gaussians.get_exposure_from_name(viewpoint_cam.image_name) if hasattr(gaussians, "get_exposure_from_name") else None
                if _exp is not None:
                    _img_exp = torch.matmul(image.permute(1, 2, 0), _exp[:3, :3]).permute(2, 0, 1) + _exp[:3, 3, None, None]
                    Ll1 = (torch.abs(_img_exp - gt_image) * v2d_static_mask).sum() / (_valid_px * float(image.shape[0]))
                else:
                    Ll1 = L1_loss_appearance(image_for_loss, gt_for_loss, gaussians, viewpoint_cam.uid) * (float(v2d_static_mask.numel()) / _valid_px)
            else:
                Ll1 = (torch.abs(image - gt_image) * v2d_static_mask).sum() / (_valid_px * float(image.shape[0]))
            # Erode mask by 5 px so 11x11 fused_ssim windows never straddle hard mask edges.
            _eroded = 1.0 - torch.nn.functional.max_pool2d(1.0 - v2d_static_mask.unsqueeze(0), kernel_size=11, stride=1, padding=5).squeeze(0)
            _ssim_px = _eroded.sum().clamp_min(1.0)
            _ssim_raw = fused_ssim(image_for_loss.unsqueeze(0), gt_for_loss.unsqueeze(0), padding="valid")
            _static_frac = (_ssim_px / float(v2d_static_mask.numel())).clamp_min(1e-3)
            # Re-normalize (1 - SSIM) by static interior fraction so occluded frames keep full weight.
            _dssim = ((1.0 - _ssim_raw) / _static_frac).clamp(0.0, 1.0)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * _dssim"""

_DEPTH_NORMAL_ANCHOR = """            depth_normal_loss = depth_normal_loss.mean()"""

_DEPTH_NORMAL_REPLACEMENT = """            if v2d_static_mask is not None and depth_normal_loss.ndim >= 2:
                _dn_mask = v2d_static_mask.squeeze(0)
                depth_normal_loss = (depth_normal_loss * _dn_mask).sum() / _dn_mask.sum().clamp_min(1.0)
            else:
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


def patch_texture_mesh_py(texture_mesh_py: Path) -> bool:
    """Apply ``--static_masks_dir`` exclusion to ``gaussian_wrapping/texture_mesh.py``.

    Prevents the 1000-step mesh vertex-color refinement pass from baking
    unmasked dynamic hands/objects back onto the static scene mesh.
    """
    if not texture_mesh_py.is_file():
        return False
    raw = texture_mesh_py.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if _SENTINEL in text:
        return False

    changed = False
    # Inject CLI flag alongside --n_iter.
    cli_anchor = 'parser.add_argument("--n_iter"'
    if cli_anchor in text:
        idx = text.index(cli_anchor)
        line_end = text.index("\n", idx)
        text = (
            text[: line_end + 1]
            + f"    {_SENTINEL}\n"
            + '    parser.add_argument("--static_masks_dir", type=str, default=None)\n'
            + text[line_end + 1 :]
        )
        changed = True

    # Mask L1 loss in texture refinement loop if standard l1_loss(image, gt_image) pattern exists.
    for loss_pat in ("l1_loss(image, gt_image)", "l1_loss(rendered, gt_image)", "F.l1_loss(image, gt_image)"):
        if loss_pat in text:
            render_var = "rendered" if "rendered" in loss_pat else "image"
            helper = (
                "((torch.abs(" + render_var + " - gt_image) * "
                "viewpoint_cam._v2d_tex_mask.cuda()).sum() / "
                "(viewpoint_cam._v2d_tex_mask.sum().clamp_min(1.0) * float(gt_image.shape[0])) "
                "if getattr(viewpoint_cam, '_v2d_tex_mask', None) is not None else " + loss_pat + ")"
            )
            text = text.replace(loss_pat, helper, 1)
            changed = True
            break

    if changed:
        texture_mesh_py.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return changed


def patch_simple_knn_cfloat(simple_knn_cu: Path) -> bool:
    """Ensure ``#include <cfloat>`` is present for ``FLT_MAX`` under CUDA 12.8 / GCC 13+."""
    if not simple_knn_cu.is_file():
        return False
    raw = simple_knn_cu.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if "#include <cfloat>" in text or "#include <float.h>" in text:
        return False
    anchor = '#include "simple_knn.h"'
    if anchor not in text:
        return False
    text = text.replace(anchor, anchor + "\n#include <cfloat>", 1)
    simple_knn_cu.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return True


def patch_rasterizer_cstdint(header_path: Path) -> bool:
    """Ensure ``#include <cstdint>`` is present for ``uint32_t``/``std::uintptr_t`` under GCC 13+."""
    if not header_path.is_file():
        return False
    raw = header_path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if "#include <cstdint>" in text or "#include <stdint.h>" in text:
        return False
    anchor = "#pragma once"
    if anchor not in text:
        return False
    text = text.replace(anchor, anchor + "\n#include <cstdint>", 1)
    header_path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return True


def patch_sof_dataclasses(sof_init_py: Path) -> bool:
    """Fix Python 3.11+ mutable dataclass defaults in ``diff_gaussian_rasterization_sof``."""
    if not sof_init_py.is_file():
        return False
    raw = sof_init_py.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    changed = False
    if "from dataclasses import dataclass, asdict\n" in text:
        text = text.replace(
            "from dataclasses import dataclass, asdict\n",
            "from dataclasses import dataclass, asdict, field\n",
            1,
        )
        changed = True
    for cls_name in ("SortQueueSizes", "SortSettings", "CullingSettings", "MeshingSettings"):
        old = f"= {cls_name}()"
        new = f"= field(default_factory={cls_name})"
        if old in text:
            text = text.replace(old, new)
            changed = True
    if changed:
        sof_init_py.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return changed


def patch_tetra_find_torch_abi(find_torch_cmake: Path) -> bool:
    """Detect ``torch._C._GLIBCXX_USE_CXX11_ABI`` dynamically in ``tetra_triangulation/cmake/FindTorch.cmake``."""
    if not find_torch_cmake.is_file():
        return False
    raw = find_torch_cmake.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    old = 'string(APPEND CMAKE_CXX_FLAGS " -Wno-deprecated-declarations -D_GLIBCXX_USE_CXX11_ABI=0")'
    if old not in text:
        return False
    new = (
        'execute_process(COMMAND "${PYTHON_EXECUTABLE}" -c '
        '"import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI),end=\'\')" '
        "OUTPUT_VARIABLE TORCH_CXX11_ABI)\n"
        'string(APPEND CMAKE_CXX_FLAGS " -Wno-deprecated-declarations -D_GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}")'
    )
    text = text.replace(old, new, 1)
    find_torch_cmake.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return True


def patch_mesh_rasterizer_cuda(mesh_py: Path) -> bool:
    """Default ``MeshRasterizer`` to ``nvdiffrast`` CUDA context on headless GPU nodes.

    ``nvdiffrast.torch.RasterizeGLContext()`` aborts with ``eglInitialize() failed``
    on headless compute servers without NVIDIA EGL vendor ICDs. Using
    ``RasterizeCudaContext()`` by default avoids EGL dependencies while allowing
    opt-in OpenGL via ``V2D_GW_NVDIFFRAST_BACKEND=opengl``.
    """
    if not mesh_py.is_file():
        return False
    raw = mesh_py.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if "V2D_GW_NVDIFFRAST_BACKEND" in text:
        return False
    old = """        if use_opengl:
            self.gl_context = dr.RasterizeGLContext()
        else:
            self.gl_context = dr.RasterizeCudaContext()"""
    if old not in text:
        return False
    new = """        import os as _os
        _use_gl = use_opengl and _os.environ.get("V2D_GW_NVDIFFRAST_BACKEND", "cuda").lower() == "opengl"
        if _use_gl:
            self.gl_context = dr.RasterizeGLContext()
        else:
            self.gl_context = dr.RasterizeCudaContext()"""
    text = text.replace(old, new, 1)
    mesh_py.write_bytes(text.replace("\n", newline).encode("utf-8"))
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
    texture_mesh_py = args.root / "gaussian_wrapping" / "texture_mesh.py"
    if texture_mesh_py.is_file():
        tex_changed = patch_texture_mesh_py(texture_mesh_py)
        tex_status = "patched (static masks)" if tex_changed else "already patched"
        print(f"[v2d_gaussian_wrapping] {texture_mesh_py}: {tex_status}")
    simple_knn_cu = args.root / "submodules" / "simple-knn" / "simple_knn.cu"
    if simple_knn_cu.is_file():
        knn_changed = patch_simple_knn_cfloat(simple_knn_cu)
        knn_status = "patched (<cfloat>)" if knn_changed else "already patched"
        print(f"[v2d_gaussian_wrapping] {simple_knn_cu}: {knn_status}")
    for sub in (
        "diff-gaussian-rasterization",
        "diff-gaussian-rasterization_ours",
        "diff-gaussian-rasterization_ms",
        "diff-gaussian-rasterization_sof",
    ):
        hdr = args.root / "submodules" / sub / "cuda_rasterizer" / "rasterizer_impl.h"
        if hdr.is_file():
            hdr_changed = patch_rasterizer_cstdint(hdr)
            hdr_status = "patched (<cstdint>)" if hdr_changed else "already patched"
            print(f"[v2d_gaussian_wrapping] {hdr}: {hdr_status}")
    sof_init = (
        args.root
        / "submodules"
        / "diff-gaussian-rasterization_sof"
        / "diff_gaussian_rasterization_sof"
        / "__init__.py"
    )
    if sof_init.is_file():
        sof_changed = patch_sof_dataclasses(sof_init)
        sof_status = "patched (default_factory)" if sof_changed else "already patched"
        print(f"[v2d_gaussian_wrapping] {sof_init}: {sof_status}")
    find_torch_cmake = (
        args.root / "submodules" / "tetra_triangulation" / "cmake" / "FindTorch.cmake"
    )
    if find_torch_cmake.is_file():
        abi_changed = patch_tetra_find_torch_abi(find_torch_cmake)
        abi_status = "patched (CXX11 ABI)" if abi_changed else "already patched"
        print(f"[v2d_gaussian_wrapping] {find_torch_cmake}: {abi_status}")
    mesh_py = args.root / "gaussian_wrapping" / "scene" / "mesh.py"
    if mesh_py.is_file():
        mesh_changed = patch_mesh_rasterizer_cuda(mesh_py)
        mesh_status = "patched (CUDA nvdiffrast default)" if mesh_changed else "already patched"
        print(f"[v2d_gaussian_wrapping] {mesh_py}: {mesh_status}")


if __name__ == "__main__":
    main()
