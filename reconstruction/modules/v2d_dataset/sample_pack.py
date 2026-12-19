# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic high-fidelity Scene Dataset v2 (``.h2s``) Sample Pack generator.

CLI usage::

    python -m v2d_dataset.sample_pack --output /path/to/sample_scene.h2s

Generates a visually compelling tabletop manipulation clip (120 frames @ 30 fps):
  - ``static_scene/gaussians.spz``: ~25,000 procedural oriented 3D Gaussians with
    SH degree-1 directional sheen (warm wood table, matte wall backdrop, desk
    lamp glow, coffee mat, and ambient bokeh)
  - ``static_scene/visual_mesh.glb`` & ``static_scene/collision_mesh.glb``
  - ``static_scene/env_lighting.json``
  - ``objects/obj_01/visual.glb``: UV-mapped PBR textured cardboard tissue box
    (real embedded PNG texture + metallic/roughness PBR material)
  - ``objects/obj_01/collision_hulls.glb`` & ``objects/obj_01/gaussians.spz``
  - ``tracks/{timestamps,camera,object_obj_01,hand_left,hand_right,contacts}.parquet``
    with realistic pick-lift-rotate-place motion and an 8-frame
    ``PROPAGATED_HAND`` occlusion + ``REACQUIRED`` recovery segment
  - ``rollouts/virtuoso_policy.parquet``: slightly perturbed RL policy rollout
    for Compare mode
  - ``raw/source_video.mp4``: real H.264 video rendered with exact pinhole
    camera intrinsics matching the 3D scene and object/hand trajectories
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from v2d_dataset.env_lighting import extract_env_lighting
from v2d_dataset.schema import CameraModel, ScenePlacement, TrackingStatus
from v2d_dataset.sh_rotation import SH_C0
from v2d_dataset.spz_codec import GaussianCloud
from v2d_dataset.writer import SceneDatasetWriter

try:
    from PIL import Image as _PILImage

    _HAS_PIL = True
except ImportError:
    _PILImage = None
    _HAS_PIL = False


def _rgb_to_f_dc(rgb: np.ndarray) -> np.ndarray:
    return ((np.asarray(rgb, dtype=np.float32) - 0.5) / SH_C0).astype(np.float32)


def _encode_png_rgb(rgb: np.ndarray) -> bytes:
    """Minimal dependency-free RGB PNG encoder (fallback when PIL is absent)."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 3
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _inject_png_pbr_texture_into_glb(
    glb_bytes: bytes,
    png_bytes: bytes,
    *,
    metallic_factor: float = 0.08,
    roughness_factor: float = 0.45,
) -> bytes:
    """Embed a PNG baseColorTexture + PBR material into an existing glTF 2.0 GLB."""
    magic, version, total_len = struct.unpack("<III", glb_bytes[:12])
    if magic != 0x46546C67 or version != 2:
        raise ValueError("Input bytes are not a valid glTF 2.0 GLB")

    json_len, json_type = struct.unpack("<II", glb_bytes[12:20])
    assert json_type == 0x4E4F534A
    json_start = 20
    json_end = json_start + json_len
    gltf = json.loads(glb_bytes[json_start:json_end].decode("utf-8"))

    bin_start = json_end
    if bin_start + 8 <= len(glb_bytes):
        bin_len, bin_type = struct.unpack("<II", glb_bytes[bin_start : bin_start + 8])
        assert bin_type == 0x004E4942
        bin_payload = bytearray(glb_bytes[bin_start + 8 : bin_start + 8 + bin_len])
    else:
        bin_payload = bytearray()

    # Align binary payload to 4 bytes before appending PNG image
    while len(bin_payload) % 4 != 0:
        bin_payload.append(0)
    img_offset = len(bin_payload)
    bin_payload.extend(png_bytes)
    while len(bin_payload) % 4 != 0:
        bin_payload.append(0)

    buffers = gltf.setdefault("buffers", [{"byteLength": 0}])
    buffers[0]["byteLength"] = len(bin_payload)

    buffer_views = gltf.setdefault("bufferViews", [])
    bv_index = len(buffer_views)
    buffer_views.append(
        {
            "buffer": 0,
            "byteOffset": img_offset,
            "byteLength": len(png_bytes),
        }
    )

    images = gltf.setdefault("images", [])
    img_index = len(images)
    images.append({"bufferView": bv_index, "mimeType": "image/png"})

    samplers = gltf.setdefault("samplers", [])
    sampler_index = len(samplers)
    samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})

    textures = gltf.setdefault("textures", [])
    tex_index = len(textures)
    textures.append({"sampler": sampler_index, "source": img_index})

    materials = gltf.setdefault("materials", [])
    mat_index = len(materials)
    materials.append(
        {
            "name": "TissueBoxPBR",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_index},
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": float(metallic_factor),
                "roughnessFactor": float(roughness_factor),
            },
            "doubleSided": False,
        }
    )

    for mesh_def in gltf.get("meshes", []):
        for prim in mesh_def.get("primitives", []):
            prim["material"] = mat_index

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    new_total = 12 + 8 + len(json_bytes) + 8 + len(bin_payload)
    return (
        struct.pack("<III", 0x46546C67, 2, new_total)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_payload), 0x004E4942)
        + bytes(bin_payload)
    )


def _quat_from_normal(normals: np.ndarray) -> np.ndarray:
    """Compute wxyz quaternions aligning local +Z axis to target surface normals."""
    n = np.asarray(normals, dtype=np.float64)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dots = np.clip(n @ z, -1.0, 1.0)
    quats = np.zeros((len(n), 4), dtype=np.float32)
    for i in range(len(n)):
        c = dots[i]
        if c > 1.0 - 1e-6:
            quats[i] = [1.0, 0.0, 0.0, 0.0]
        elif c < -1.0 + 1e-6:
            quats[i] = [0.0, 1.0, 0.0, 0.0]
        else:
            axis = np.cross(z, n[i])
            axis /= np.linalg.norm(axis)
            half = 0.5 * math.acos(c)
            quats[i] = [math.cos(half), *(math.sin(half) * axis)]
    return quats


def generate_static_scene_gaussians(
    *,
    num_gaussians: int = 25000,
    seed: int = 42,
) -> GaussianCloud:
    """Generate ~25,000 oriented procedural 3D Gaussians with SH1 directional sheen.

    Scene coordinate convention: Z-up right-handed world, table top at ``z = 0.0``.
    - Warm walnut wood tabletop (``x in [-0.70, 0.70]``, ``y in [-0.45, 0.55]``, ``z = 0``)
    - Woven dark teal coffee mat (``x in [-0.26, 0.26]``, ``y in [-0.14, 0.24]``, ``z = 0.002``)
    - Matte warm-beige rear wall backdrop (``y = 0.58``, ``z in [-0.15, 0.85]``)
    - Desk lamp shade + warm amber glow emitter at ``(-0.48, 0.36, 0.44)``
    - Soft ambient room bokeh depth layer behind wall/sides
    """
    rng = np.random.default_rng(seed)

    n_table = int(num_gaussians * 0.46)
    n_mat = int(num_gaussians * 0.14)
    n_wall = int(num_gaussians * 0.24)
    n_lamp = int(num_gaussians * 0.08)
    n_bokeh = num_gaussians - (n_table + n_mat + n_wall + n_lamp)

    # Light source position for SH1 directional sheen
    lamp_pos = np.array([-0.46, 0.34, 0.44], dtype=np.float64)

    pos_list: list[np.ndarray] = []
    scale_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    opa_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    sh1_list: list[np.ndarray] = []

    def _compute_sh1(pts: np.ndarray, base_rgb: np.ndarray, sheen: float) -> np.ndarray:
        """Synthesize plausible SH1 directional highlight pointing toward the desk lamp."""
        lvec = lamp_pos[None, :] - pts
        ldir = lvec / np.maximum(np.linalg.norm(lvec, axis=-1, keepdims=True), 1e-4)
        # 3DGS SH1 basis: [-SH_C1 * y, +SH_C1 * z, -SH_C1 * x]
        # To peak along ldir, coefficients are proportional to [-ly, +lz, -lx]
        coeff_dir = np.stack([-ldir[:, 1], ldir[:, 2], -ldir[:, 0]], axis=-1)  # (N, 3)
        warm_tint = np.array([1.05, 0.96, 0.82], dtype=np.float64)[None, :]
        # Channel-major (N, 9) = [R0,R1,R2, G0,G1,G2, B0,B1,B2]
        sh1 = np.empty((len(pts), 3, 3), dtype=np.float32)
        for c in range(3):
            sh1[:, c, :] = (sheen * warm_tint[0, c] * (0.4 + 0.6 * base_rgb[:, c:c + 1]) * coeff_dir).astype(
                np.float32
            )
        return sh1.reshape(len(pts), 9)

    # 1. Warm walnut wood tabletop (oriented flat surfels along +Z)
    tx = rng.uniform(-0.70, 0.70, size=n_table)
    ty = rng.uniform(-0.45, 0.55, size=n_table)
    tz = rng.normal(0.0, 0.0012, size=n_table)
    p_table = np.stack([tx, ty, tz], axis=-1)
    grain = 0.5 + 0.5 * np.sin(ty * 42.0 + 3.0 * np.sin(tx * 4.5) + rng.normal(0, 0.25, n_table))
    dist_lamp = np.linalg.norm(p_table - lamp_pos[None, :], axis=-1)
    pool_light = 0.72 + 0.45 * np.exp(-0.5 * (dist_lamp / 0.55) ** 2)
    r_tab = np.clip((0.46 + 0.16 * grain) * pool_light, 0.08, 0.95)
    g_tab = np.clip((0.30 + 0.12 * grain) * pool_light, 0.05, 0.85)
    b_tab = np.clip((0.17 + 0.07 * grain) * pool_light, 0.03, 0.65)
    rgb_table = np.stack([r_tab, g_tab, b_tab], axis=-1)
    s_table = np.column_stack(
        [
            np.full(n_table, np.log(0.014)),
            np.full(n_table, np.log(0.014)),
            np.full(n_table, np.log(0.0022)),
        ]
    )
    rot_table = _quat_from_normal(np.tile([0.0, 0.0, 1.0], (n_table, 1)))
    pos_list.append(p_table)
    scale_list.append(s_table)
    rot_list.append(rot_table)
    opa_list.append(np.full(n_table, 3.2))
    rgb_list.append(rgb_table)
    sh1_list.append(_compute_sh1(p_table, rgb_table, sheen=0.22))

    # 2. Textured coffee / desk mat
    mx = rng.uniform(-0.26, 0.26, size=n_mat)
    my = rng.uniform(-0.14, 0.24, size=n_mat)
    mz = np.full(n_mat, 0.0025) + rng.normal(0.0, 0.0005, size=n_mat)
    p_mat = np.stack([mx, my, mz], axis=-1)
    weave = 0.5 + 0.5 * np.sin(mx * 120.0) * np.sin(my * 120.0)
    border = (np.abs(mx) > 0.235) | (my < -0.115) | (my > 0.215)
    rgb_mat = np.zeros((n_mat, 3), dtype=np.float64)
    rgb_mat[:, 0] = np.where(border, 0.72, 0.13 + 0.05 * weave)
    rgb_mat[:, 1] = np.where(border, 0.66, 0.26 + 0.06 * weave)
    rgb_mat[:, 2] = np.where(border, 0.54, 0.29 + 0.06 * weave)
    s_mat = np.column_stack(
        [
            np.full(n_mat, np.log(0.008)),
            np.full(n_mat, np.log(0.008)),
            np.full(n_mat, np.log(0.0016)),
        ]
    )
    rot_mat = _quat_from_normal(np.tile([0.0, 0.0, 1.0], (n_mat, 1)))
    pos_list.append(p_mat)
    scale_list.append(s_mat)
    rot_list.append(rot_mat)
    opa_list.append(np.full(n_mat, 3.6))
    rgb_list.append(rgb_mat)
    sh1_list.append(_compute_sh1(p_mat, rgb_mat, sheen=0.12))

    # 3. Matte warm plaster wall backdrop (y = 0.58, normal along -Y)
    wx = rng.uniform(-0.95, 0.95, size=n_wall)
    wy = np.full(n_wall, 0.58) + rng.normal(0.0, 0.003, size=n_wall)
    wz = rng.uniform(-0.15, 0.85, size=n_wall)
    p_wall = np.stack([wx, wy, wz], axis=-1)
    dist_wl = np.linalg.norm(p_wall - lamp_pos[None, :], axis=-1)
    wall_glow = 0.68 + 0.42 * np.exp(-0.5 * (dist_wl / 0.48) ** 2)
    noise_w = rng.normal(0.0, 0.015, size=n_wall)
    rgb_wall = np.clip(
        np.stack(
            [
                (0.76 + noise_w) * wall_glow,
                (0.73 + noise_w) * wall_glow,
                (0.67 + noise_w) * wall_glow,
            ],
            axis=-1,
        ),
        0.1,
        0.98,
    )
    s_wall = np.column_stack(
        [
            np.full(n_wall, np.log(0.022)),
            np.full(n_wall, np.log(0.022)),
            np.full(n_wall, np.log(0.004)),
        ]
    )
    rot_wall = _quat_from_normal(np.tile([0.0, -1.0, 0.0], (n_wall, 1)))
    pos_list.append(p_wall)
    scale_list.append(s_wall)
    rot_list.append(rot_wall)
    opa_list.append(np.full(n_wall, 3.0))
    rgb_list.append(rgb_wall)
    sh1_list.append(_compute_sh1(p_wall, rgb_wall, sheen=0.08))

    # 4. Desk lamp stand, brass shade, and bright warm bulb glow
    n_bulb = n_lamp // 2
    n_shade = n_lamp - n_bulb
    phi_b = rng.uniform(0, 2 * np.pi, size=n_bulb)
    cos_t = rng.uniform(-1.0, 1.0, size=n_bulb)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    rad_b = rng.uniform(0.01, 0.065, size=n_bulb)
    p_bulb = lamp_pos[None, :] + np.stack(
        [rad_b * sin_t * np.cos(phi_b), rad_b * sin_t * np.sin(phi_b), rad_b * cos_t],
        axis=-1,
    )
    rgb_bulb = np.tile([1.0, 0.92, 0.72], (n_bulb, 1))
    s_bulb = np.full((n_bulb, 3), np.log(0.024))
    rot_bulb = np.tile([1.0, 0.0, 0.0, 0.0], (n_bulb, 1))

    # Lamp shade cone + stem
    t_sh = rng.uniform(0.0, 1.0, size=n_shade)
    ang_sh = rng.uniform(0.0, 2 * np.pi, size=n_shade)
    is_stem = t_sh < 0.35
    r_cone = 0.04 + 0.075 * (1.0 - (t_sh - 0.35) / 0.65)
    px_s = np.where(is_stem, lamp_pos[0] - 0.04 + 0.008 * np.cos(ang_sh), lamp_pos[0] + r_cone * np.cos(ang_sh))
    py_s = np.where(is_stem, lamp_pos[1] + 0.04 + 0.008 * np.sin(ang_sh), lamp_pos[1] + r_cone * np.sin(ang_sh))
    pz_s = np.where(is_stem, (t_sh / 0.35) * 0.48, lamp_pos[2] + 0.02 + 0.11 * ((t_sh - 0.35) / 0.65))
    p_shade = np.stack([px_s, py_s, pz_s], axis=-1)
    rgb_shade = np.where(
        is_stem[:, None],
        np.array([[0.18, 0.18, 0.20]]),
        np.array([[0.76, 0.56, 0.24]]),
    )
    s_shade = np.full((n_shade, 3), np.log(0.011))
    rot_shade = np.tile([1.0, 0.0, 0.0, 0.0], (n_shade, 1))

    p_lamp = np.concatenate([p_bulb, p_shade], axis=0)
    rgb_lamp = np.concatenate([rgb_bulb, rgb_shade], axis=0)
    pos_list.append(p_lamp)
    scale_list.append(np.concatenate([s_bulb, s_shade], axis=0))
    rot_list.append(np.concatenate([rot_bulb, rot_shade], axis=0))
    opa_list.append(np.concatenate([np.full(n_bulb, 1.4), np.full(n_shade, 3.2)]))
    rgb_list.append(rgb_lamp)
    sh1_list.append(_compute_sh1(p_lamp, rgb_lamp, sheen=0.35))

    # 5. Soft ambient room bokeh orbs in deep background
    bx = rng.uniform(-1.3, 1.3, size=n_bokeh)
    by = rng.uniform(0.65, 1.45, size=n_bokeh)
    bz = rng.uniform(0.05, 1.05, size=n_bokeh)
    p_bokeh = np.stack([bx, by, bz], axis=-1)
    palette = np.array(
        [
            [0.86, 0.72, 0.52],
            [0.42, 0.58, 0.66],
            [0.64, 0.56, 0.48],
            [0.92, 0.80, 0.60],
        ],
        dtype=np.float64,
    )
    rgb_bokeh = palette[rng.integers(0, len(palette), size=n_bokeh)]
    s_bokeh = np.full((n_bokeh, 3), np.log(0.045))
    rot_bokeh = np.tile([1.0, 0.0, 0.0, 0.0], (n_bokeh, 1))
    pos_list.append(p_bokeh)
    scale_list.append(s_bokeh)
    rot_list.append(rot_bokeh)
    opa_list.append(np.full(n_bokeh, -0.4))
    rgb_list.append(rgb_bokeh)
    sh1_list.append(_compute_sh1(p_bokeh, rgb_bokeh, sheen=0.10))

    positions = np.concatenate(pos_list, axis=0).astype(np.float32)
    scales = np.concatenate(scale_list, axis=0).astype(np.float32)
    rotations = np.concatenate(rot_list, axis=0).astype(np.float32)
    opacities = np.concatenate(opa_list, axis=0).astype(np.float32)
    rgb_all = np.concatenate(rgb_list, axis=0).astype(np.float32)
    f_dc = _rgb_to_f_dc(rgb_all)
    f_rest = np.concatenate(sh1_list, axis=0).astype(np.float32)

    return GaussianCloud(
        positions=positions,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        f_dc=f_dc,
        f_rest=f_rest,
        sh_degree=1,
        antialiased=True,
    )


def _create_static_scene_meshes(tmp_dir: Path) -> tuple[Path, Path]:
    """Create matching visual_mesh.glb and collision_mesh.glb for the tabletop scene."""
    table = trimesh.creation.box(extents=[1.40, 1.00, 0.04])
    table.apply_translation([0.0, 0.05, -0.02])
    table.visual.vertex_colors = np.tile([132, 92, 58, 255], (len(table.vertices), 1)).astype(np.uint8)

    mat = trimesh.creation.box(extents=[0.52, 0.38, 0.004])
    mat.apply_translation([0.0, 0.05, 0.002])
    mat.visual.vertex_colors = np.tile([42, 76, 84, 255], (len(mat.vertices), 1)).astype(np.uint8)

    wall = trimesh.creation.box(extents=[1.90, 0.04, 1.00])
    wall.apply_translation([0.0, 0.60, 0.35])
    wall.visual.vertex_colors = np.tile([206, 198, 184, 255], (len(wall.vertices), 1)).astype(np.uint8)

    vis_mesh = trimesh.util.concatenate([table, mat, wall])
    vis_path = tmp_dir / "visual_mesh.glb"
    vis_mesh.export(str(vis_path))

    coll_mesh = trimesh.util.concatenate([table, wall])
    coll_path = tmp_dir / "collision_mesh.glb"
    coll_mesh.export(str(coll_path))
    return vis_path, coll_path


def _generate_box_pbr_texture(size: int = 256) -> np.ndarray:
    """Procedural multi-color cardboard tissue box texture with stripes, oval slot, and label."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    tex = np.zeros((size, size, 3), dtype=np.float32)
    # Warm teal-blue base
    tex[:, :, 0] = 0.14
    tex[:, :, 1] = 0.45
    tex[:, :, 2] = 0.62

    # Diagonal coral/cream decorative bands
    stripe = np.sin((xx * 6.0 + yy * 3.0) * np.pi)
    coral = stripe > 0.55
    cream = (stripe > 0.15) & (stripe <= 0.55)
    tex[coral] = [0.88, 0.38, 0.28]
    tex[cream] = [0.95, 0.91, 0.82]

    # Central cream label emblem + dark top tissue opening slot
    cx = (xx - 0.5) / 0.24
    cy = (yy - 0.5) / 0.16
    emblem = (cx * cx + cy * cy) < 1.0
    tex[emblem] = [0.97, 0.95, 0.90]
    slot = ((xx - 0.5) / 0.14) ** 2 + ((yy - 0.5) / 0.05) ** 2 < 1.0
    tex[slot] = [0.16, 0.15, 0.18]

    # Subtle paper grain
    rng = np.random.default_rng(7)
    tex = np.clip(tex + rng.normal(0.0, 0.015, size=tex.shape), 0.0, 1.0)
    return (tex * 255.0).astype(np.uint8)


def _create_dynamic_object_assets(tmp_dir: Path) -> tuple[Path, Path, GaussianCloud, np.ndarray]:
    """Create UV-mapped PBR textured dynamic object GLB, collision hulls, and object 3DGS."""
    extents = np.array([0.14, 0.10, 0.08], dtype=np.float64)
    hx, hy, hz = extents * 0.5

    # Build a clean 24-vertex UV-mapped box (4 unique vertices per face -> crisp UV & normals)
    faces_spec = [
        # (corners in CCW outward order)
        ([-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]),      # +Z top
        ([-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]),  # -Z bottom
        ([-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]),  # -Y front
        ([hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]),      # +Y back
        ([hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]),      # +X right
        ([-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]),  # -X left
    ]
    verts_l: list[list[float]] = []
    uvs_l: list[list[float]] = []
    faces_l: list[list[int]] = []
    for quad in faces_spec:
        base = len(verts_l)
        verts_l.extend(quad)
        uvs_l.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        faces_l.append([base, base + 1, base + 2])
        faces_l.append([base, base + 2, base + 3])

    verts = np.asarray(verts_l, dtype=np.float32)
    uvs = np.asarray(uvs_l, dtype=np.float32)
    faces = np.asarray(faces_l, dtype=np.int32)
    tex_rgb = _generate_box_pbr_texture(256)

    vis_path = tmp_dir / "obj_visual.glb"
    if _HAS_PIL:
        mat = trimesh.visual.material.PBRMaterial(
            name="TissueBoxPBR",
            baseColorTexture=_PILImage.fromarray(tex_rgb, mode="RGB"),
            metallicFactor=0.08,
            roughnessFactor=0.45,
        )
        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=faces,
            visual=trimesh.visual.TextureVisuals(uv=uvs, material=mat),
            process=False,
        )
        mesh.export(str(vis_path))
    else:
        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=faces,
            visual=trimesh.visual.TextureVisuals(uv=uvs),
            process=False,
        )
        raw_glb = mesh.export(file_type="glb")
        png_bytes = _encode_png_rgb(tex_rgb)
        pbr_glb = _inject_png_pbr_texture_into_glb(
            raw_glb, png_bytes, metallic_factor=0.08, roughness_factor=0.45
        )
        vis_path.write_bytes(pbr_glb)

    coll_path = tmp_dir / "obj_collision.glb"
    trimesh.creation.box(extents=extents).export(str(coll_path))

    # Surface Gaussians on the tissue box (1,200 oriented surfels)
    rng = np.random.default_rng(99)
    n_obj_gs = 1200
    sampled_pts, face_ids = trimesh.sample.sample_surface(mesh, n_obj_gs, seed=99)
    sampled_normals = mesh.face_normals[face_ids]
    # Sample texture color using planar UV approximation on each face
    u_coord = np.clip(((sampled_pts[:, 0] / extents[0]) + 0.5) * 255, 0, 255).astype(int)
    v_coord = np.clip(((sampled_pts[:, 1] / extents[1]) + 0.5) * 255, 0, 255).astype(int)
    gs_rgb = tex_rgb[v_coord, u_coord].astype(np.float32) / 255.0
    obj_cloud = GaussianCloud(
        positions=sampled_pts.astype(np.float32),
        scales=np.column_stack(
            [
                np.full(n_obj_gs, np.log(0.006)),
                np.full(n_obj_gs, np.log(0.006)),
                np.full(n_obj_gs, np.log(0.0015)),
            ]
        ).astype(np.float32),
        rotations=_quat_from_normal(sampled_normals),
        opacities=np.full(n_obj_gs, 3.5, dtype=np.float32),
        f_dc=_rgb_to_f_dc(gs_rgb),
        f_rest=np.zeros((n_obj_gs, 9), dtype=np.float32),
        sh_degree=1,
    )
    return vis_path, coll_path, obj_cloud, extents


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


def _generate_trajectories(
    num_frames: int = 120,
    fps: float = 30.0,
) -> dict[str, np.ndarray]:
    """Generate smooth 120-frame pick-lift-rotate-place trajectories in Z-up world."""
    ts = np.arange(num_frames, dtype=np.float64) / float(fps)

    c2w = np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1))
    o2w = np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1))
    lh_w2w = np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1))
    rh_w2w = np.tile(np.eye(4, dtype=np.float64), (num_frames, 1, 1))

    # Object rests on mat at z = 0.044 (half-height 0.04 + mat thickness 0.004)
    z_rest = 0.044
    p_start = np.array([-0.10, 0.04, z_rest], dtype=np.float64)
    p_end = np.array([0.12, 0.06, z_rest], dtype=np.float64)

    status_enum = np.full(num_frames, int(TrackingStatus.OBSERVED), dtype=np.int8)
    # Realistic 8-frame PROPAGATED_HAND occlusion (frames 56..63) + REACQUIRED at 64
    status_enum[56:64] = int(TrackingStatus.PROPAGATED_HAND)
    status_enum[64] = int(TrackingStatus.REACQUIRED)

    # Finger articulation (15x3 axis-angle)
    lh_finger = np.zeros((num_frames, 15, 3), dtype=np.float32)
    rh_finger = np.zeros((num_frames, 15, 3), dtype=np.float32)
    lh_active = np.zeros(num_frames, dtype=bool)
    rh_active = np.zeros(num_frames, dtype=bool)

    for i in range(num_frames):
        u = i / float(max(num_frames - 1, 1))
        # 1. Ego camera: gentle natural head sway looking down at tabletop center
        cam_pos = np.array(
            [
                0.04 * math.sin(2.0 * math.pi * u),
                -0.54 + 0.03 * math.cos(2.0 * math.pi * u),
                0.44 + 0.015 * math.sin(4.0 * math.pi * u),
            ],
            dtype=np.float64,
        )
        target = np.array([0.01 + 0.03 * math.sin(np.pi * u), 0.05, 0.08], dtype=np.float64)
        z_cam = target - cam_pos
        z_cam /= np.linalg.norm(z_cam)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_cam = np.cross(z_cam, world_up)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)  # OpenCV camera +Y points downward
        c2w[i, :3, :3] = np.stack([x_cam, y_cam, z_cam], axis=1)
        c2w[i, :3, 3] = cam_pos

        # 2. Object motion: rest (0..23), lift+translate+rotate (24..95), rest (96..119)
        move_t = _smoothstep(24.0, 95.0, float(i))
        lift = math.sin(math.pi * move_t)
        pos_obj = (1.0 - move_t) * p_start + move_t * p_end + np.array([0.0, 0.0, 0.17 * lift])
        yaw = math.radians(38.0) * move_t
        pitch = math.radians(22.0) * lift
        roll = math.radians(-14.0) * math.sin(2.0 * math.pi * move_t) * lift
        R_obj = Rotation.from_euler("zyx", [yaw, pitch, roll]).as_matrix()
        o2w[i, :3, :3] = R_obj
        o2w[i, :3, 3] = pos_obj

        # 3. Dual hands: approach (0..22), grasp & transport (22..97), retract (97..119)
        grasp_alpha = _smoothstep(8.0, 22.0, float(i)) * (1.0 - _smoothstep(97.0, 112.0, float(i)))
        in_grasp = 22 <= i <= 97
        lh_active[i] = in_grasp
        rh_active[i] = in_grasp

        # Local grasp offsets in object frame (left on -X side, right on +X side)
        l_local_grasp = np.array([-0.082, -0.015, 0.005])
        r_local_grasp = np.array([0.082, -0.015, 0.005])
        l_rest = np.array([-0.30, -0.18, 0.14])
        r_rest = np.array([0.30, -0.18, 0.14])

        l_target_w = R_obj @ l_local_grasp + pos_obj
        r_target_w = R_obj @ r_local_grasp + pos_obj
        lh_pos = (1.0 - grasp_alpha) * l_rest + grasp_alpha * l_target_w
        rh_pos = (1.0 - grasp_alpha) * r_rest + grasp_alpha * r_target_w

        lh_w2w[i, :3, :3] = R_obj @ Rotation.from_euler("z", math.radians(15.0)).as_matrix()
        lh_w2w[i, :3, 3] = lh_pos
        rh_w2w[i, :3, :3] = R_obj @ Rotation.from_euler("z", math.radians(-15.0)).as_matrix()
        rh_w2w[i, :3, 3] = rh_pos

        curl = 0.55 * grasp_alpha
        lh_finger[i, :, 1] = curl
        rh_finger[i, :, 1] = curl

    w2c = np.linalg.inv(c2w)
    lh_w2c = np.einsum("nij,njk->nik", w2c, lh_w2w)
    rh_w2c = np.einsum("nij,njk->nik", w2c, rh_w2w)
    lh_orient = np.array([Rotation.from_matrix(m[:3, :3]).as_rotvec() for m in lh_w2c], dtype=np.float32)
    rh_orient = np.array([Rotation.from_matrix(m[:3, :3]).as_rotvec() for m in rh_w2c], dtype=np.float32)

    return {
        "timestamps": ts,
        "c2w": c2w,
        "o2w": o2w,
        "status_enum": status_enum,
        "lh_w2w": lh_w2w,
        "rh_w2w": rh_w2w,
        "lh_orient_cam": lh_orient,
        "rh_orient_cam": rh_orient,
        "lh_trans_cam": lh_w2c[:, :3, 3].astype(np.float32),
        "rh_trans_cam": rh_w2c[:, :3, 3].astype(np.float32),
        "lh_finger": lh_finger,
        "rh_finger": rh_finger,
        "lh_active": lh_active,
        "rh_active": rh_active,
    }


def _render_source_video(
    output_mp4: Path,
    camera: CameraModel,
    c2w: np.ndarray,
    o2w: np.ndarray,
    lh_w2w: np.ndarray,
    rh_w2w: np.ndarray,
    obj_extents: np.ndarray,
    fps: float = 30.0,
) -> bool:
    """Render a pinhole-accurate synthetic source MP4 matching camera & object/hand tracks."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False

    w, h = int(camera.width), int(camera.height)
    K = np.array(
        [[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    K_inv = np.linalg.inv(K)

    # Precompute pixel ray grid in camera space
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rays_cam = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ K_inv.T  # (H, W, 3)

    hx, hy, hz = obj_extents * 0.5
    box_corners = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    box_faces = [
        ([4, 5, 6, 7], np.array([236, 224, 200], dtype=np.uint8)),  # top cream
        ([0, 1, 5, 4], np.array([42, 124, 168], dtype=np.uint8)),   # front teal
        ([2, 3, 7, 6], np.array([220, 96, 72], dtype=np.uint8)),    # back coral
        ([1, 2, 6, 5], np.array([224, 102, 74], dtype=np.uint8)),   # right coral
        ([3, 0, 4, 7], np.array([48, 136, 178], dtype=np.uint8)),   # left teal
        ([0, 3, 2, 1], np.array([36, 98, 132], dtype=np.uint8)),    # bottom
    ]

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    def _fill_convex_quad(img: np.ndarray, pts2d: np.ndarray, color: np.ndarray) -> None:
        xs = pts2d[:, 0]
        ys = pts2d[:, 1]
        x0 = max(0, int(math.floor(xs.min())))
        x1 = min(w - 1, int(math.ceil(xs.max())))
        y0 = max(0, int(math.floor(ys.min())))
        y1 = min(h - 1, int(math.ceil(ys.max())))
        if x1 <= x0 or y1 <= y0:
            return
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        inside_pos = np.ones_like(gx, dtype=bool)
        inside_neg = np.ones_like(gx, dtype=bool)
        for k in range(4):
            p0 = pts2d[k]
            p1 = pts2d[(k + 1) % 4]
            cross = (p1[0] - p0[0]) * (gy - p0[1]) - (p1[1] - p0[1]) * (gx - p0[0])
            inside_pos &= cross >= -0.5
            inside_neg &= cross <= 0.5
        mask = inside_pos | inside_neg
        sub = img[y0 : y1 + 1, x0 : x1 + 1]
        sub[mask] = color

    def _draw_disk(img: np.ndarray, cx_p: float, cy_p: float, rad: float, color: np.ndarray) -> None:
        x0 = max(0, int(cx_p - rad - 1))
        x1 = min(w - 1, int(cx_p + rad + 1))
        y0 = max(0, int(cy_p - rad - 1))
        y1 = min(h - 1, int(cy_p + rad + 1))
        if x1 <= x0 or y1 <= y0:
            return
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        m = (gx - cx_p) ** 2 + (gy - cy_p) ** 2 <= rad * rad
        sub = img[y0 : y1 + 1, x0 : x1 + 1]
        sub[m] = color

    try:
        for i in range(len(c2w)):
            R_c2w = c2w[i, :3, :3]
            cam_pos = c2w[i, :3, 3]
            w2c = np.linalg.inv(c2w[i])

            # Raycast background wall (y = 0.58) and wood table plane (z = 0.0)
            rays_w = rays_cam @ R_c2w.T
            img = np.full((h, w, 3), [196, 188, 174], dtype=np.uint8)

            # Table plane z = 0
            denom = rays_w[:, :, 2]
            t_plane = np.where(denom < -1e-4, -cam_pos[2] / np.minimum(denom, -1e-4), -1.0)
            hit_table = (t_plane > 0.05) & (t_plane < 4.0)
            hx_w = cam_pos[0] + t_plane * rays_w[:, :, 0]
            hy_w = cam_pos[1] + t_plane * rays_w[:, :, 1]
            on_table = hit_table & (np.abs(hx_w) <= 0.70) & (hy_w >= -0.45) & (hy_w <= 0.55)
            grain = (0.5 + 0.5 * np.sin(hy_w * 42.0 + 2.5 * np.sin(hx_w * 4.0)))
            img[on_table, 0] = np.clip((118 + 38 * grain[on_table]), 0, 255).astype(np.uint8)
            img[on_table, 1] = np.clip((78 + 28 * grain[on_table]), 0, 255).astype(np.uint8)
            img[on_table, 2] = np.clip((46 + 18 * grain[on_table]), 0, 255).astype(np.uint8)

            on_mat = on_table & (np.abs(hx_w) <= 0.26) & (hy_w >= -0.14) & (hy_w <= 0.24)
            img[on_mat] = [38, 72, 82]

            # Project dynamic tissue box faces sorted back-to-front
            corners_w = box_corners @ o2w[i, :3, :3].T + o2w[i, :3, 3]
            corners_c = corners_w @ w2c[:3, :3].T + w2c[:3, 3]
            if np.all(corners_c[:, 2] > 0.05):
                proj = (corners_c @ K.T)
                pts2d = proj[:, :2] / proj[:, 2:3]
                face_depths = [
                    (float(corners_c[fidx, 2].mean()), fidx, col)
                    for fidx, col in box_faces
                ]
                for _, fidx, col in sorted(face_depths, key=lambda item: item[0], reverse=True):
                    _fill_convex_quad(img, pts2d[fidx], col)

            # Project left and right hand wrist + fingertip proxies
            for h_pose, skin_col in (
                (lh_w2w[i], np.array([224, 174, 142], dtype=np.uint8)),
                (rh_w2w[i], np.array([218, 166, 134], dtype=np.uint8)),
            ):
                p_c = w2c[:3, :3] @ h_pose[:3, 3] + w2c[:3, 3]
                if p_c[2] > 0.05:
                    uv = (K @ p_c)[:2] / p_c[2]
                    rad = float(np.clip(0.032 * camera.fx / p_c[2], 6.0, 28.0))
                    _draw_disk(img, float(uv[0]), float(uv[1]), rad, skin_col)

            proc.stdin.write(img.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
    return ret == 0 and output_mp4.is_file()


def generate_sample_pack(
    output_dir: str | Path,
    *,
    num_frames: int = 120,
    fps: float = 30.0,
    num_scene_gaussians: int = 25000,
    render_video: bool = True,
    seed: int = 42,
) -> Path:
    """Generate a complete, deterministic Scene Dataset v2 (``.h2s``) Sample Pack."""
    out_path = Path(output_dir).expanduser().resolve()
    camera = CameraModel(
        fx=380.0,
        fy=380.0,
        cx=240.0,
        cy=180.0,
        width=480,
        height=360,
    )

    with tempfile.TemporaryDirectory(prefix="h2s_sample_pack_") as tmp:
        tmp_dir = Path(tmp)
        scene_cloud = generate_static_scene_gaussians(
            num_gaussians=num_scene_gaussians,
            seed=seed,
        )
        env_lighting = extract_env_lighting(scene_cloud)
        vis_mesh_path, coll_mesh_path = _create_static_scene_meshes(tmp_dir)
        obj_vis_path, obj_coll_path, obj_cloud, obj_extents = _create_dynamic_object_assets(tmp_dir)
        traj = _generate_trajectories(num_frames=num_frames, fps=fps)

        video_path = tmp_dir / "source_video.mp4"
        has_video = False
        if render_video:
            has_video = _render_source_video(
                video_path,
                camera,
                traj["c2w"],
                traj["o2w"],
                traj["lh_w2w"],
                traj["rh_w2w"],
                obj_extents,
                fps=fps,
            )

        with SceneDatasetWriter(
            out_path,
            dataset_id="sample_tabletop_pick_place",
            num_frames=num_frames,
            fps=fps,
            world_up="z_up",
            camera=camera,
            prefer_parquet=True,
            atomic=True,
        ) as writer:
            writer.set_static_scene(
                gaussians=scene_cloud,
                visual_mesh_path=vis_mesh_path,
                collision_mesh_path=coll_mesh_path,
                env_lighting=env_lighting,
                method="gaussian_wrapping",
                gravity_aligned=True,
            )
            writer.add_object(
                "obj_01",
                name="cardboard_tissue_box",
                visual_glb_path=obj_vis_path,
                collision_hulls_path=obj_coll_path,
                gaussians=obj_cloud,
            )

            writer.write_timestamps(traj["timestamps"])
            writer.write_camera_track(traj["c2w"])
            writer.write_object_track(
                "obj_01",
                traj["o2w"],
                valid=np.ones(num_frames, dtype=bool),
                status_enum=traj["status_enum"],
            )
            writer.write_hand_track(
                "left",
                traj["lh_w2w"],
                valid=np.ones(num_frames, dtype=bool),
                betas=np.zeros(10, dtype=np.float32),
                wrist_orient_cam=traj["lh_orient_cam"],
                wrist_trans_cam=traj["lh_trans_cam"],
                finger_pose=traj["lh_finger"],
            )
            writer.write_hand_track(
                "right",
                traj["rh_w2w"],
                valid=np.ones(num_frames, dtype=bool),
                betas=np.zeros(10, dtype=np.float32),
                wrist_orient_cam=traj["rh_orient_cam"],
                wrist_trans_cam=traj["rh_trans_cam"],
                finger_pose=traj["rh_finger"],
            )

            # Contacts table (both hands across all frames)
            c_frames: list[int] = []
            c_sides: list[str] = []
            c_active: list[bool] = []
            c_score: list[float] = []
            c_pen_mm: list[float] = []
            c_gap_mm: list[float] = []
            c_targets: list[str] = []
            c_normals: list[str] = []
            c_weights: list[str] = []
            hx, hy, hz = obj_extents * 0.5
            for side, act_arr, x_sign in (
                ("left", traj["lh_active"], -1.0),
                ("right", traj["rh_active"], 1.0),
            ):
                pts_obj = [
                    [float(x_sign * hx), -0.02, 0.01],
                    [float(x_sign * hx), 0.01, 0.015],
                    [float(x_sign * hx), 0.02, -0.01],
                ]
                norms_obj = [[float(x_sign), 0.0, 0.0]] * 3
                for fidx in range(num_frames):
                    act = bool(act_arr[fidx])
                    c_frames.append(fidx)
                    c_sides.append(side)
                    c_active.append(act)
                    c_score.append(0.94 if act else 0.05)
                    c_pen_mm.append(0.45 + 0.15 * math.sin(fidx * 0.2) if act else 0.0)
                    c_gap_mm.append(0.8 + 0.2 * math.cos(fidx * 0.15) if act else 45.0)
                    c_targets.append(json.dumps(pts_obj if act else []))
                    c_normals.append(json.dumps(norms_obj if act else []))
                    c_weights.append(json.dumps([0.34, 0.33, 0.33] if act else []))

            writer.write_contacts(
                {
                    "frame_index": np.asarray(c_frames, dtype=np.int32),
                    "side": c_sides,
                    "active": np.asarray(c_active, dtype=bool),
                    "score": np.asarray(c_score, dtype=np.float32),
                    "penetration_mm": np.asarray(c_pen_mm, dtype=np.float32),
                    "gap_mm": np.asarray(c_gap_mm, dtype=np.float32),
                    "target_points_json": c_targets,
                    "normal_vectors_json": c_normals,
                    "weights_json": c_weights,
                }
            )

            # Virtuoso RL policy rollout (slightly perturbed for Compare mode)
            rng_rl = np.random.default_rng(seed + 101)
            phase = np.linspace(0.0, 2.0 * np.pi, num_frames)
            drift = np.stack(
                [
                    0.006 * np.sin(phase) + rng_rl.normal(0.0, 0.001, num_frames),
                    0.004 * np.cos(phase * 1.5) + rng_rl.normal(0.0, 0.001, num_frames),
                    0.005 * np.sin(phase * 0.5),
                ],
                axis=-1,
            )
            o2w_rl = traj["o2w"].copy()
            o2w_rl[:, :3, 3] += drift
            q_rl = np.array(
                [
                    Rotation.from_matrix(m[:3, :3]).as_quat()[[3, 0, 1, 2]]
                    for m in o2w_rl
                ],
                dtype=np.float64,
            )
            pos_err_mm = (np.linalg.norm(drift, axis=-1) * 1000.0).astype(np.float32)
            writer.write_rollout(
                "virtuoso_policy",
                {
                    "frame_index": np.arange(num_frames, dtype=np.int32),
                    "object_tx": o2w_rl[:, 0, 3],
                    "object_ty": o2w_rl[:, 1, 3],
                    "object_tz": o2w_rl[:, 2, 3],
                    "object_qw": q_rl[:, 0],
                    "object_qx": q_rl[:, 1],
                    "object_qy": q_rl[:, 2],
                    "object_qz": q_rl[:, 3],
                    "position_error_mm": pos_err_mm,
                    "reward": np.clip(1.0 - pos_err_mm / 30.0, 0.0, 1.0).astype(np.float32),
                },
            )

            # Default robot placement (table centered in front of robot at +0.55m X, z=0.75m)
            T_place = np.eye(4, dtype=np.float64)
            T_place[:3, 3] = [0.55, 0.0, 0.75]
            writer.set_placement(
                ScenePlacement(
                    world_to_robot=T_place.tolist(),
                    scene_scale=1.0,
                    table_height_m=0.75,
                    robot_name="g1_dual_arm",
                    notes="Default tabletop workspace placement for Human2Sim Sample Pack",
                )
            )

            if has_video:
                writer.add_raw_asset("source_video", video_path, dest_name="source_video.mp4")

            writer.manifest.metadata["description"] = (
                "Reproducible Human2Sim Scene Dataset v2 Sample Pack: "
                "tabletop pick-lift-rotate-place with SH1 3DGS SPZ, PBR object GLB, "
                "occlusion recovery, contacts, and Virtuoso rollout."
            )
            return writer.commit()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="Output .h2s directory path")
    p.add_argument("--num_frames", type=int, default=120)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--num_gaussians", type=int, default=25000)
    p.add_argument("--no_video", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out = generate_sample_pack(
        args.output,
        num_frames=args.num_frames,
        fps=args.fps,
        num_scene_gaussians=args.num_gaussians,
        render_video=not args.no_video,
        seed=args.seed,
    )
    print(f"[v2d_dataset.sample_pack] Generated Scene Dataset v2 -> {out}")


if __name__ == "__main__":
    main()
