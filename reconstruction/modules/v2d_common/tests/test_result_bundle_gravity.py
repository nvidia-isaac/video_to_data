import json

import numpy as np

from v2d.common import result_bundle


def _write_geocalib_calibration(path, vector_camera):
    path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "frame_index": 0,
                        "gravity": {"vector_camera": vector_camera},
                    }
                ]
            }
        )
    )


def test_geocalib_vertical_vector_is_negated_to_bundle_gravity():
    raw = np.array([0.0, -np.sqrt(0.5), -np.sqrt(0.5)])

    converted = result_bundle._geocalib_gravity_to_opencv_camera(raw)

    np.testing.assert_allclose(
        converted,
        [0.0, np.sqrt(0.5), np.sqrt(0.5)],
        atol=1e-8,
    )


def test_z_up_alignment_keeps_downward_pitched_camera_looking_down(tmp_path):
    calibration_path = tmp_path / "geocalib.json"
    _write_geocalib_calibration(
        calibration_path,
        [0.0, -np.sqrt(0.5), -np.sqrt(0.5)],
    )
    arrays = {
        "camera_to_world_transform": np.eye(4, dtype=np.float32)[None, :, :],
        "camera_is_valid": np.array([True]),
    }

    gravity_world, forward_world, *_ = (
        result_bundle._estimate_world_gravity_and_forward_from_result(
            arrays,
            str(calibration_path),
        )
    )
    R_align, _ = result_bundle._z_up_alignment_from_gravity_and_forward(
        gravity_world,
        forward_world,
    )

    aligned_forward = R_align @ forward_world

    np.testing.assert_allclose(gravity_world, [0.0, np.sqrt(0.5), np.sqrt(0.5)])
    np.testing.assert_allclose(R_align @ gravity_world, [0.0, 0.0, -1.0], atol=1e-8)
    assert aligned_forward[2] < -0.7


def test_write_result_bundle_bakes_object_pose_scale_into_mesh(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "000000.png").write_bytes(b"")

    intrinsics_path = tmp_path / "intrinsics.json"
    intrinsics_path.write_text(
        json.dumps(
            {
                "fx": 100.0,
                "fy": 101.0,
                "cx": 50.0,
                "cy": 51.0,
                "width": 100,
                "height": 100,
            }
        )
    )

    mesh_path = tmp_path / "mesh.obj"
    mesh_path.write_text(
        "v 1 0 0\n"
        "v 0 2 0\n"
        "v 0 0 3\n"
        "f 1 2 3\n"
    )

    poses_dir = tmp_path / "poses"
    poses_dir.mkdir()
    (poses_dir / "000000.json").write_text(
        json.dumps(
            {
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "translation": [1.0, 2.0, 3.0],
                "scale": [2.0, 2.0, 2.0],
            }
        )
    )

    result_dir = tmp_path / "result"
    result_bundle.write_result_bundle(
        result_dir=str(result_dir),
        frames_dir=str(frames_dir),
        intrinsics_path=str(intrinsics_path),
        mesh_path=str(mesh_path),
        object_poses_dir=str(poses_dir),
        object_scale=1.0,
    )

    with np.load(result_dir / "result.npz") as arrays:
        object_pose = arrays["object_to_camera_transform"][0]
        np.testing.assert_allclose(
            np.linalg.svd(object_pose[:3, :3], compute_uv=False),
            [1.0, 1.0, 1.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(object_pose[:3, 3], [1.0, 2.0, 3.0])
        assert float(arrays["object_scale"]) == 1.0

    vertices = []
    for line in (result_dir / "mesh.obj").read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(v) for v in line.split()[1:4]])
    np.testing.assert_allclose(
        vertices,
        [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]],
    )

    manifest = json.loads((result_dir / "manifest.json").read_text())
    assert manifest["sources"]["object_scale"] == 1.0
    assert manifest["sources"]["object_pose_scale_baked_into_mesh"] == [2.0, 2.0, 2.0]
    assert manifest["sources"]["object_transform_convention"] == "rigid_pose_no_scale"


def _write_binary_gaussian_ply(path, xyz, normals, quats_wxyz, tail_bytes=b""):
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ]
    )
    arr = np.zeros(len(xyz), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["nx"], arr["ny"], arr["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        quats_wxyz[:, 0], quats_wxyz[:, 1], quats_wxyz[:, 2], quats_wxyz[:, 3]
    )
    arr["red"], arr["green"], arr["blue"] = 10, 20, 30
    path.write_bytes(header + arr.tobytes() + tail_bytes)
    return dtype


def _read_binary_gaussian_ply(path, dtype):
    raw = path.read_bytes()
    marker = b"end_header\n"
    idx = raw.index(marker) + len(marker)
    body = raw[idx:]
    n = len(body) // dtype.itemsize
    arr = np.frombuffer(body[: n * dtype.itemsize], dtype=dtype)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1)
    normals = np.stack([arr["nx"], arr["ny"], arr["nz"]], axis=-1)
    quats = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=-1)
    return xyz, normals, quats, body[n * dtype.itemsize :]


def test_gravity_alignment_transforms_static_scene_assets_and_realigns(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "000000.png").write_bytes(b"")

    intrinsics_path = tmp_path / "intrinsics.json"
    intrinsics_path.write_text(
        json.dumps({"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0, "width": 100, "height": 100})
    )
    obj_mesh = tmp_path / "object.obj"
    obj_mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

    poses_dir = tmp_path / "poses"
    poses_dir.mkdir()
    (poses_dir / "000000.json").write_text(
        json.dumps({"rotation": [1.0, 0.0, 0.0, 0.0], "translation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]})
    )

    scene_obj = tmp_path / "src_scene.obj"
    scene_obj.write_text("v 1 2 3\nvn 0 1 0\nf 1//1 1//1 1//1\n")

    scene_ply = tmp_path / "src_scene.ply"
    scene_ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "element face 1\nproperty list uchar int vertex_indices\n"
        "end_header\n"
        "1 2 3 0 1 0\n"
        "3 0 0 0\n"
    )

    scene_gaussians = tmp_path / "src_gaussians.ply"
    xyz0 = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    n0 = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    q0 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    tail = b"FACE_BYTES_PRESERVED"
    dtype = _write_binary_gaussian_ply(scene_gaussians, xyz0, n0, q0, tail_bytes=tail)

    result_dir = tmp_path / "result"
    result_bundle.write_result_bundle(
        result_dir=str(result_dir),
        frames_dir=str(frames_dir),
        intrinsics_path=str(intrinsics_path),
        mesh_path=str(obj_mesh),
        object_poses_dir=str(poses_dir),
        scene_mesh_path=str(scene_ply),
        scene_obj_path=str(scene_obj),
        scene_gaussians_path=str(scene_gaussians),
        scene_collision_mesh_path=str(scene_obj),
    )

    calib = tmp_path / "geocalib.json"
    _write_geocalib_calibration(calib, [0.0, -np.sqrt(0.5), -np.sqrt(0.5)])

    result_bundle.gravity_align_result_bundle(str(result_dir), str(calib), target="z_up")
    manifest = json.loads((result_dir / "manifest.json").read_text())
    A_zup = np.asarray(manifest["gravity_alignment"]["alignment_transform"], dtype=np.float64)
    R_zup = A_zup[:3, :3]
    expected_pt = R_zup @ np.array([1.0, 2.0, 3.0])
    expected_n = R_zup @ np.array([0.0, 1.0, 0.0])

    # Check OBJ
    obj_lines = (result_dir / "scene_mesh.obj").read_text().splitlines()
    v_tokens = [float(x) for x in obj_lines[0].split()[1:4]]
    vn_tokens = [float(x) for x in obj_lines[1].split()[1:4]]
    np.testing.assert_allclose(v_tokens, expected_pt, atol=1e-5)
    np.testing.assert_allclose(vn_tokens, expected_n, atol=1e-5)

    # Check ASCII PLY + preserved face line
    ply_lines = (result_dir / "scene_mesh.ply").read_text().splitlines()
    idx_end = ply_lines.index("end_header")
    v_ply = [float(x) for x in ply_lines[idx_end + 1].split()[:3]]
    np.testing.assert_allclose(v_ply, expected_pt, atol=1e-5)
    assert ply_lines[idx_end + 2] == "3 0 0 0"

    # Check binary Gaussian PLY (position, normal, quaternion, trailing bytes)
    xyz_g, n_g, q_g, rem = _read_binary_gaussian_ply(result_dir / "scene_gaussians.ply", dtype)
    np.testing.assert_allclose(xyz_g[0], expected_pt, atol=1e-5)
    np.testing.assert_allclose(n_g[0], expected_n, atol=1e-5)
    assert rem == tail
    R_from_q = result_bundle._rotation_matrix_from_wxyz(q_g[0].tolist())
    np.testing.assert_allclose(R_from_q, R_zup, atol=1e-5)

    # Re-align to y_up and verify delta rotation undoes z_up accurately.
    result_bundle.gravity_align_result_bundle(str(result_dir), str(calib), target="y_up")
    manifest2 = json.loads((result_dir / "manifest.json").read_text())
    A_yup = np.asarray(manifest2["gravity_alignment"]["alignment_transform"], dtype=np.float64)
    expected_pt2 = A_yup[:3, :3] @ np.array([1.0, 2.0, 3.0])
    xyz_g2, _, _, _ = _read_binary_gaussian_ply(result_dir / "scene_gaussians.ply", dtype)
    np.testing.assert_allclose(xyz_g2[0], expected_pt2, atol=1e-5)
