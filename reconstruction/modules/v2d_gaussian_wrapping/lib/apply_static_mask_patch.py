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

_LOSS_REPLACEMENT = """        # [V2D_STATIC_MASK_PATCH] v2
        from v2d.gaussian_wrapping.lib.static_supervision import (
            interior, masked_mean, masked_photometric, static_mask,
        )
        viewpoint_cam._static_masks_dir = args.static_masks_dir
        v2d_static_mask = static_mask(viewpoint_cam, args.static_masks_dir, image)
        if v2d_static_mask is None:
            if args.decoupled_appearance or args.exposure_compensation:
                Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.uid)
            else:
                Ll1 = l1_loss(image, gt_image)
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), padding="valid")
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        else:
            appearance = None
            if args.decoupled_appearance or args.exposure_compensation:
                def appearance(image_for_loss):
                    return L1_loss_appearance(image_for_loss, gt_image, gaussians,
                                              viewpoint_cam.uid, return_transformed_image=True)
            loss = masked_photometric(image, gt_image, v2d_static_mask, opt.lambda_dssim,
                                      fused_ssim, appearance)"""

_EARLY_MEAN = "torch.where(valid_points.squeeze(), normal_error_map, torch.zeros_like(normal_error_map)).mean()"
_DEPTH_NORMAL_ANCHOR = """            depth_normal_loss = depth_normal_loss.mean()"""
_DEPTH_NORMAL_REPLACEMENT = """            if v2d_static_mask is not None:
                # Normals depend on a cross of adjacent depths. Exclude the halo too.
                _dn_mask = interior(v2d_static_mask, 1)[0]
                if args.mask_depth_normal:
                    _dn_mask = _dn_mask & valid_points.squeeze(0)
                depth_normal_loss = masked_mean(depth_normal_loss, _dn_mask)
            else:
                depth_normal_loss = depth_normal_loss.mean()"""

_CLI_ANCHOR = """    parser.add_argument("--wandb_name", type=str, default=None)"""
_CLI_REPLACEMENT = _CLI_ANCHOR + '\n    parser.add_argument("--static_masks_dir", type=str, default=None)'


def is_patched(train_py: Path) -> bool:
    return train_py.is_file() and _SENTINEL + " v2" in train_py.read_text(encoding="utf-8")


def _patch(path, transform):
    if not path.is_file():
        return False
    raw = path.read_bytes()
    text = raw.decode().replace("\r\n", "\n")
    if _SENTINEL + " v2" in text:
        return False
    out = transform(text)
    if b"\r\n" in raw:
        out = out.replace("\n", "\r\n")
    path.write_bytes(out.encode())
    return True


def _replace(text, anchor, replacement, count=1):
    if text.count(anchor) != count:
        raise RuntimeError(f"Unexpected Gaussian Wrapping source for {anchor[:65]!r}. Check the pinned revision.")
    return text.replace(anchor, replacement)


def patch_train_py(train_py: Path) -> bool:
    if not train_py.is_file():
        raise FileNotFoundError(train_py)

    def transform(text):
        if _SENTINEL in text:  # Upgrade an existing editable v1 installation.
            start = text.index("        " + _SENTINEL)
            end = text.index("\n", text.index("opt.lambda_dssim * _dssim", start))
            text = text[:start] + _LOSS_REPLACEMENT + text[end:]
            start = text.index("            if v2d_static_mask is not None and depth_normal_loss.ndim")
            end = text.index("\n", text.index("depth_normal_loss = depth_normal_loss.mean()", start))
            text = text[:start] + _DEPTH_NORMAL_REPLACEMENT + text[end:]
        else:
            text = _replace(text, _LOSS_ANCHOR, _LOSS_REPLACEMENT)
            text = _replace(text, _DEPTH_NORMAL_ANCHOR, _DEPTH_NORMAL_REPLACEMENT)
            text = _replace(text, _CLI_ANCHOR, _CLI_REPLACEMENT)
        if "normal_error_map" in text:
            # Preserve upstream weighting when SAM is disabled.
            text = _replace(text, _EARLY_MEAN, _EARLY_MEAN.removesuffix(".mean()") +
                            "\n                if v2d_static_mask is None:\n"
                            "                    depth_normal_loss = depth_normal_loss.mean()")
        return text

    return _patch(train_py, transform)


def patch_multiview_py(path: Path) -> bool:
    def transform(text):
        anchor = "            weights[~d_mask] = 0"
        insert = """            # [V2D_STATIC_MASK_PATCH] v2
            from v2d.gaussian_wrapping.lib.static_supervision import mask_correspondences
            d_mask = mask_correspondences(d_mask, viewpoint_cam, nearest_cam,
                                          pts_in_nearest_cam, self.patch_size)
"""
        # Both PatchMatch and PatchMatchFast use this gate before geometry and NCC.
        return _replace(text, anchor, insert + anchor, count=2)
    return _patch(path, transform)


def patch_texture_mesh_py(texture_mesh_py: Path) -> bool:
    def transform(text):
        if _SENTINEL in text:
            text = text.replace(_SENTINEL, _SENTINEL + " v2", 1)
        else:
            end = text.index("\n", text.index('parser.add_argument("--n_iter"'))
            text = text[:end] + '\n    # [V2D_STATIC_MASK_PATCH] v2\n    parser.add_argument("--static_masks_dir", type=str, default=None)' + text[end:]
        anchor = "        Ll1 = l1_loss(mesh_rgb, gt_image)"
        if "mesh_rgb" in text:
            start = text.index(anchor)
            end = text.index("\n", text.index("        loss = ", start))
            original = "\n".join("    " + line for line in text[start:end].splitlines())
            text = text[:start] + """        from v2d.gaussian_wrapping.lib.static_supervision import static_mask, masked_photometric
        valid = static_mask(cameras[viewpoint_idx], args.static_masks_dir, mesh_rgb)
        if valid is not None:
            loss = masked_photometric(mesh_rgb, gt_image, valid, args.lambda_dssim, fused_ssim)
        else:
""" + original + text[end:]
        return text
    return _patch(texture_mesh_py, transform)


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
    patch_multiview_py(train_py.parent / "regularization" / "multiview_gggs.py")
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
