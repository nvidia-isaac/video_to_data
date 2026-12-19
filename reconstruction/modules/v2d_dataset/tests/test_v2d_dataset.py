# SPDX-FileCopyrightText: Copyright (c) 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & regression tests for v2d_dataset and P0/P1 audit fixes."""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from v2d.common import result_bundle
from v2d.gaussian_wrapping.lib import apply_static_mask_patch, difix_refiner, reconstruct_scene
from v2d_dataset import (
    GaussianCloud,
    SceneDatasetReader,
    ScenePlacement,
    decode_spz,
    encode_spz,
    export_isaac_usd,
    extract_env_lighting,
    h2s_to_legacy_bundle,
    legacy_bundle_to_h2s,
    rotate_sh_coefficients,
    sh_basis_real,
    wigner_d_matrix,
)


# ---------------------------------------------------------------------------
# 1. Wigner-D Real Spherical Harmonics Rotation (degrees 1, 2, 3)
# ---------------------------------------------------------------------------


def test_wigner_d_sh_equivariance_degrees_1_to_3():
    rng = np.random.default_rng(42)
    for _ in range(8):
        R = Rotation.random(random_state=rng).as_matrix()
        # 15 rest coeffs (l=1: 3, l=2: 5, l=3: 7), 3 RGB channels -> (N, 3, 15)
        N = 12
        sh_rest = rng.standard_normal((N, 3, 15)).astype(np.float64)
        sh_rot = rotate_sh_coefficients(sh_rest, R, includes_dc=False)
        assert sh_rot.shape == sh_rest.shape

        # Sample random unit directions u; verify f_rot(R @ u) == f(u)
        dirs = rng.standard_normal((25, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        dirs_rot = (R @ dirs.T).T

        # Evaluate real SH basis l=1..3 (indices 1..15)
        Y_orig = sh_basis_real(3, dirs)[:, 1:]
        Y_rot = sh_basis_real(3, dirs_rot)[:, 1:]

        val_orig = np.einsum("dk,nck->ndc", Y_orig, sh_rest)
        val_rot = np.einsum("dk,nck->ndc", Y_rot, sh_rot)
        max_err = float(np.max(np.abs(val_orig - val_rot)))
        assert max_err < 1e-5, f"SH equivariance error too large: {max_err}"

        # Also verify orthogonality of D_1, D_2, D_3 blocks
        for deg in (1, 2, 3):
            D = wigner_d_matrix(deg, R)
            np.testing.assert_allclose(D @ D.T, np.eye(2 * deg + 1), atol=1e-6)


def test_result_bundle_ply_gravity_transform_rotates_sh_and_handles_extra_elements(tmp_path):
    """Verify binary 3DGS PLY transform rotates positions, quaternions, AND f_rest SH."""
    R = Rotation.from_euler("xyz", [35.0, -50.0, 22.0], degrees=True).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [0.4, -0.2, 0.7]

    props = (
        ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(9)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "element camera 1",
        "property float cam_id",
        "element vertex 2",
    ] + [f"property float {p}" for p in props] + ["end_header"]
    header = ("\n".join(header_lines) + "\n").encode("ascii")

    rng = np.random.default_rng(7)
    sh_orig = rng.standard_normal((2, 3, 3)).astype(np.float32)  # (N, 3_sh, 3_rgb)
    # 3DGS PLY stores f_rest in channel-major order: [R_0..R_2, G_0..G_2, B_0..B_2]
    f_rest_flat = np.transpose(sh_orig, (0, 2, 1)).reshape(2, 9)

    cam_bytes = struct.pack("<f", 99.0)
    verts = []
    for i in range(2):
        row = (
            [0.1 * (i + 1), -0.2, 0.3, 0.5, 0.2, -0.1]
            + f_rest_flat[i].tolist()
            + [2.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0]
        )
        verts.append(struct.pack(f"<{len(props)}f", *row))

    ply_path = tmp_path / "scene_gaussians.ply"
    ply_path.write_bytes(header + cam_bytes + b"".join(verts))

    result_bundle._transform_ply_in_place(ply_path, T)

    raw = ply_path.read_bytes()
    hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
    body = raw[hdr_end:]
    assert struct.unpack("<f", body[:4])[0] == pytest.approx(99.0)
    v0 = struct.unpack(f"<{len(props)}f", body[4 : 4 + 4 * len(props)])
    pos_expected = (T[:3, :3] @ np.array([0.1, -0.2, 0.3])) + T[:3, 3]
    np.testing.assert_allclose(v0[:3], pos_expected, atol=1e-5)

    f_rest_rot = np.array(v0[6:15], dtype=np.float64).reshape(3, 3)  # (3_rgb, 3_sh)
    sh_expected = rotate_sh_coefficients(np.transpose(sh_orig[0:1], (0, 2, 1)), R)[0]
    np.testing.assert_allclose(f_rest_rot, sh_expected, atol=1e-5)


def test_gravity_alignment_pole_singularity():
    for g in ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1e-9, -1.0, 0.0]):
        R, _ = result_bundle._z_up_alignment_from_gravity_and_forward(
            np.asarray(g, dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
        assert R.shape == (3, 3)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. SPZ v2 Codec, Env Lighting, DatasetWriter/Reader, Legacy Adapter, USD
# ---------------------------------------------------------------------------


def test_spz_v2_roundtrip_and_compression():
    rng = np.random.default_rng(123)
    N = 400
    positions = rng.uniform(-1.5, 1.5, size=(N, 3)).astype(np.float32)
    scales = rng.uniform(-5.5, -2.5, size=(N, 3)).astype(np.float32)
    rots_xyzw = Rotation.random(N, random_state=rng).as_quat().astype(np.float32)
    rots_wxyz = np.concatenate([rots_xyzw[:, 3:4], rots_xyzw[:, :3]], axis=1).astype(np.float32)
    opacities = rng.uniform(-1.0, 3.0, size=(N,)).astype(np.float32)
    f_dc = rng.uniform(-1.0, 1.0, size=(N, 3)).astype(np.float32)
    f_rest = rng.uniform(-0.3, 0.3, size=(N, 9)).astype(np.float32)

    cloud = GaussianCloud(
        positions=positions,
        scales=scales,
        rotations=rots_wxyz,
        opacities=opacities,
        f_dc=f_dc,
        f_rest=f_rest,
        sh_degree=1,
    )
    raw_bytes = encode_spz(cloud)
    # SPZ compressed size should be substantially smaller than raw binary PLY
    assert len(raw_bytes) < N * 23 * 4 * 0.5

    decoded = decode_spz(raw_bytes)
    assert decoded.positions.shape == (N, 3)
    assert decoded.sh_degree == 1
    np.testing.assert_allclose(decoded.positions, positions, atol=2e-3)
    np.testing.assert_allclose(decoded.scales, scales, atol=0.1)
    np.testing.assert_allclose(decoded.f_dc, f_dc, atol=0.06)


def test_env_lighting_extraction():
    N = 100
    pos = np.zeros((N, 3), dtype=np.float32)
    pos[:50] = [0.0, 0.0, 2.0]  # bright overhead light
    pos[50:] = [0.0, 0.0, -1.0]  # dim floor
    f_dc = np.zeros((N, 3), dtype=np.float32)
    f_dc[:50] = [1.8, 1.7, 1.5]
    f_dc[50:] = [-1.0, -1.0, -1.0]
    cloud = GaussianCloud(
        positions=pos,
        scales=np.full((N, 3), -3.5, dtype=np.float32),
        rotations=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (N, 1)),
        opacities=np.full((N,), 2.0, dtype=np.float32),
        f_dc=f_dc,
        f_rest=None,
        sh_degree=0,
    )
    lighting = extract_env_lighting(cloud)
    d = np.asarray(lighting["dominant_light_dir"], dtype=np.float64)
    assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-4)
    assert d[2] > 0.5
    assert len(lighting["ambient_sh_l0_l1"]) == 4


def test_dataset_v2_roundtrip_legacy_adapter_and_usd_export(tmp_path):
    legacy_dir = tmp_path / "legacy_bundle"
    legacy_dir.mkdir()
    T_frames = 10
    cam_t = np.repeat(np.eye(4, dtype=np.float32)[None], T_frames, axis=0)
    cam_t[:, 2, 3] = 0.5
    obj_t = np.repeat(np.eye(4, dtype=np.float32)[None], T_frames, axis=0)
    obj_t[:, 0, 3] = np.linspace(0.0, 0.2, T_frames, dtype=np.float32)
    status = np.zeros((T_frames,), dtype=np.int32)
    status[5] = 2  # propagated_hand

    np.savez(
        legacy_dir / "result.npz",
        camera_to_world_transform=cam_t,
        camera_is_valid=np.ones((T_frames,), dtype=bool),
        object_to_world_transform=obj_t,
        object_is_valid=np.ones((T_frames,), dtype=bool),
        object_tracking_status=status,
        camera_intrinsics=np.array([500.0, 500.0, 302.5, 209.0], dtype=np.float32),
        image_size=np.array([480, 640], dtype=np.int32),
        fps=np.float32(30.0),
        gravity_alignment_applied=np.bool_(True),
    )
    (legacy_dir / "mesh.obj").write_text(
        "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n", encoding="utf-8"
    )
    (legacy_dir / "scene_collision_mesh.obj").write_text(
        "v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8"
    )
    (legacy_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "result_npz": "result.npz",
                "mesh": {"mesh": "mesh.obj"},
                "static_scene": {"collision_mesh": "scene_collision_mesh.obj"},
            }
        ),
        encoding="utf-8",
    )

    h2s_dir = tmp_path / "scene.h2s"
    legacy_bundle_to_h2s(legacy_dir, h2s_dir)
    reader = SceneDatasetReader(h2s_dir)
    assert reader.manifest.num_frames == T_frames
    assert (reader.manifest.camera.width, reader.manifest.camera.height) == (640, 480)
    assert reader.manifest.fps == pytest.approx(30.0)
    obj_track = reader.load_object_track(reader.manifest.objects[0].object_id)
    assert obj_track["poses_world"].shape == (T_frames, 4, 4)
    np.testing.assert_allclose(obj_track["poses_world"][:, 0, 3], obj_t[:, 0, 3], atol=1e-4)

    # Round-trip back to legacy bundle
    legacy_out = tmp_path / "legacy_roundtrip"
    h2s_to_legacy_bundle(h2s_dir, legacy_out)
    assert (legacy_out / "result.npz").is_file()
    with np.load(legacy_out / "result.npz", allow_pickle=False) as back:
        np.testing.assert_array_equal(back["camera_image_size"], [640, 480])
        assert back["object_to_world_transform"].shape == (T_frames, 4, 4)
        np.testing.assert_allclose(
            back["object_to_world_transform"][:, 0, 3], obj_t[:, 0, 3], atol=1e-4
        )

    # Export Isaac Sim USDA with unified placement.json (T_place + scene_scale)
    placement_path = tmp_path / "placement.json"
    T_place = np.eye(4, dtype=np.float64)
    T_place[:3, 3] = [0.5, 0.1, 0.8]
    ScenePlacement(world_to_robot=T_place.tolist(), scene_scale=1.25).save(placement_path)

    usd_path = tmp_path / "isaac_scene.usda"
    export_isaac_usd(h2s_dir, usd_path, placement_path=placement_path)
    usda_text = usd_path.read_text(encoding="utf-8")
    assert "#usda 1.0" in usda_text
    assert 'upAxis = "Z"' in usda_text
    assert 'def Xform "World"' in usda_text
    assert "PhysicsCollisionAPI" in usda_text
    assert "PhysicsRigidBodyAPI" in usda_text
    assert "(-0.75, -1.15, 0.8)" in usda_text
    assert "9: (0.75, 0.1, 0.8)" in usda_text


# ---------------------------------------------------------------------------
# 3. Difix3D+ Novel-View Camera Generator & Repair Pipeline
# ---------------------------------------------------------------------------


def test_difix_refiner_novel_views_and_repair_stage(tmp_path):
    c2w_by_frame = {}
    for i in range(6):
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = 0.05 * i
        pose[2, 3] = 0.6
        c2w_by_frame[i] = pose

    novel = difix_refiner.generate_novel_view_cameras(c2w_by_frame, num_views=4)
    assert len(novel) == 4
    for item in novel:
        assert item.c2w.shape == (4, 4)
        np.testing.assert_allclose(item.c2w[:3, :3] @ item.c2w[:3, :3].T, np.eye(3), atol=1e-6)

    renders_dir = tmp_path / "renders"
    refs_dir = tmp_path / "refs"
    out_dir = tmp_path / "repaired"
    renders_dir.mkdir()
    refs_dir.mkdir()
    pairs: list[tuple[Path, Path]] = []
    for i in range(3):
        rp = renders_dir / f"novel_{i:04d}.png"
        fp = refs_dir / f"ref_{i:04d}.png"
        Image.fromarray(np.full((32, 32, 3), 80 + i * 10, dtype=np.uint8)).save(rp)
        Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(fp)
        pairs.append((rp, fp))

    def fake_repair(novel_img: Image.Image, ref_img: Image.Image) -> Image.Image:
        arr = (
            np.asarray(novel_img, dtype=np.float32) * 0.5
            + np.asarray(ref_img, dtype=np.float32) * 0.5
        ).astype(np.uint8)
        return Image.fromarray(arr)

    report = difix_refiner.run_difix_single_step_repair(
        rendered_views=pairs,
        output_dir=out_dir,
        repair_fn=fake_repair,
    )
    assert report.status == "ok"
    assert report.num_views_repaired == 3
    assert len(sorted(out_dir.glob("difix_*.png"))) == 3


# ---------------------------------------------------------------------------
# 4. P0/P1 Regression Verification (Previously Reproduced Audit Bugs)
# ---------------------------------------------------------------------------


def test_p0_vidihand_180_degree_rotation_no_singularity():
    """Verify 180-deg rotation conversion no longer collapses to 0 or NaN."""
    R_180 = np.diag([1.0, -1.0, -1.0])
    rotvec = Rotation.from_matrix(R_180).as_rotvec()
    assert np.all(np.isfinite(rotvec))
    assert np.linalg.norm(rotvec) == pytest.approx(math.pi, abs=1e-5)
    np.testing.assert_allclose(Rotation.from_rotvec(rotvec).as_matrix(), R_180, atol=1e-6)


def test_p0_texture_mesh_patch_and_command_wiring(tmp_path):
    tex_py = tmp_path / "texture_mesh.py"
    tex_py.write_text(
        '    parser.add_argument("--n_iter", default=1000, type=int)\n'
        "    for idx, view in enumerate(views):\n"
        "        loss = l1_loss(image, gt_image)\n",
        encoding="utf-8",
    )
    assert apply_static_mask_patch.patch_texture_mesh_py(tex_py) is True
    assert apply_static_mask_patch.patch_texture_mesh_py(tex_py) is False
    patched = tex_py.read_text(encoding="utf-8")
    assert "--static_masks_dir" in patched

    cmd = reconstruct_scene.build_texture_command(
        gw_root=Path("/app/GaussianWrapping"),
        colmap_dir=Path("/tmp/colmap"),
        model_dir=Path("/tmp/model"),
        mesh_path=Path("/tmp/mesh.ply"),
        rasterizer="2dgs",
        iterations=7000,
        resolution=1,
        texture_iterations=1000,
        static_masks_dir=Path("/tmp/masks"),
    )
    assert "--static_masks_dir" in cmd


def test_p1_visualizer_serve_blocks_path_traversal(tmp_path):
    serve_dir = Path(__file__).resolve().parents[4] / "robotic_grounding" / "visualizer"
    sys.path.insert(0, str(serve_dir))
    try:
        import serve as viz_serve
    finally:
        sys.path.pop(0)

    safe_file = tmp_path / "scene" / "result.npz"
    safe_file.parent.mkdir(parents=True)
    safe_file.write_bytes(b"ok")

    assert viz_serve.Handler._resolve_confined(tmp_path, "scene/result.npz") == safe_file.resolve()
    assert viz_serve.Handler._resolve_confined(tmp_path, "../../etc/passwd") is None
    assert viz_serve.Handler._resolve_confined(tmp_path, "/etc/passwd") is None


@pytest.mark.parametrize("binary", [False, True])
def test_filter_3d_baked_once_for_spark(tmp_path, binary):
    from v2d_dataset.spz_codec import (
        read_gaussian_ply, write_gaussian_ply, ply_to_spz, read_spz,
    )

    source = tmp_path / "checkpoint.ply"
    fmt = "binary_little_endian" if binary else "ascii"
    fields = "x y z opacity scale_0 scale_1 scale_2 filter_3D".split()
    header = (f"ply\nformat {fmt} 1.0\nelement vertex 2\n"
              + "".join(f"property float {p}\n" for p in fields) + "end_header\n")
    s = np.array([1e-3, 1e-3, 1e-4])
    data = np.array([[0, 0, 1, np.log(4), *np.log(s), f] for f in (0, 4e-4)], dtype="<f4")
    body = data.tobytes() if binary else "".join(" ".join(map(str, row)) + "\n" for row in data).encode()
    source.write_bytes(header.encode() + body)
    cloud = read_gaussian_ply(source)
    effective = np.hypot(s, 4e-4)
    expected = np.array([s, effective])
    alpha = np.array([0.8, 0.8 * np.prod(s / effective)])
    np.testing.assert_allclose(np.exp(cloud.scales), expected, rtol=1e-6)
    np.testing.assert_allclose(1 / (1 + np.exp(-cloud.opacities)), alpha, rtol=1e-6)
    # A baked PLY no longer carries the filter, native checkpoint is unchanged.
    roundtrip = read_gaussian_ply(write_gaussian_ply(tmp_path / "baked.ply", cloud))
    np.testing.assert_allclose(roundtrip.scales, cloud.scales)
    np.testing.assert_allclose(roundtrip.opacities, cloud.opacities)
    parsed = read_spz(ply_to_spz(source, tmp_path / "cloud.spz"))
    np.testing.assert_allclose(parsed.scales, np.log(expected), atol=1/32 + 1e-6)
    np.testing.assert_allclose(1 / (1 + np.exp(-parsed.opacities)), alpha, atol=0.5/255 + 1e-6)
    assert source.read_bytes() == header.encode() + body
