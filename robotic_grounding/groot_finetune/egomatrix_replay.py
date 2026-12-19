# SPDX-License-Identifier: Apache-2.0
"""Render successful Human2Sim rollouts and composite them onto RGB plates.

Run from robotic_grounding in the v2d_egomatrix environment. This is an
additional source-view export. It never changes the control stream or the
three-camera GR00T HDF5 contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import VEGA_SHARPA_JOINT
from .replay_export import load_replay_export


def object_transform(pose):
    """Simulation poses are xyz followed by a wxyz quaternion."""
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def camera_schedule(n, hz, render_hz, valid):
    if not 0 < render_hz <= hz or n < 1 or not valid.any():
        raise ValueError("Need valid frames and a positive render rate at most the control rate")
    sim = np.arange(0, n, hz / render_hz).astype(int)
    available = np.flatnonzero(valid)
    # Map to the nearest valid camera at each normalized video time. Only
    # the plate/camera clock changes when the target clip is shorter.
    source = sim * (len(valid) - 1) / max(1, n - 1)
    camera = np.array([available[np.argmin(abs(available - i))] for i in source])
    return sim, camera


def srgb_to_linear(image):
    x = np.asarray(image, dtype=np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def composite(background, foreground, mask, lit, unlit):
    """Eq. 7 and Appendix B. Shadow ratios apply only to the background."""
    ratio = np.divide(lit, unlit, out=np.ones_like(lit), where=unlit > 1e-6).clip(0, 1)
    linear = srgb_to_linear(background) * ratio[..., None]
    rgb = np.where(linear < 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.where(mask[..., None], foreground, np.rint(255 * rgb)).astype(np.uint8)


def render(geometry, camera, intrinsics, background, table_z):
    """One depth test for robot and object, with a directional shadow on the table."""
    import igl
    from scipy.ndimage import gaussian_filter

    vertices, faces, colors = [], [], []
    count = 0
    for mesh in geometry:
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + count)
        visual = mesh.visual
        if visual.kind == "texture":
            visual = visual.to_color()
        colors.append(visual.face_colors[:, :3])
        count += len(mesh.vertices)
    v = np.ascontiguousarray(np.concatenate(vertices), dtype=np.float64)
    f = np.ascontiguousarray(np.concatenate(faces), dtype=np.int64)
    albedo = np.concatenate(colors)
    tree = igl.AABB()
    tree.init(v, f)
    height, width = background.shape[:2]
    fx, fy, cx, cy = intrinsics
    light = np.array([-0.4, -0.3, 1.0])
    light /= np.linalg.norm(light)
    foreground = np.zeros_like(background)
    mask = np.zeros((height, width), bool)
    shadow = np.zeros((height, width), np.float32)
    # Bound ray memory for high-resolution videos.
    for start in range(0, height, 64):
        tile = slice(start, min(start + 64, height))
        y, x = np.mgrid[tile, :width]
        ray = (
            np.column_stack(((x.ravel() - cx) / fx, (y.ravel() - cy) / fy, np.ones(x.size)))
            @ camera[:3, :3].T
        )
        eye = np.tile(camera[:3, 3], (len(ray), 1))
        face, z, _ = tree.intersect_ray_first(v, f, eye, ray)
        table = np.full(len(ray), np.inf)
        down = ray[:, 2] < -1e-6
        table[down] = (table_z - camera[2, 3]) / ray[down, 2]
        table[table <= 0] = np.inf
        hit = (face >= 0) & (z > 0) & (z < table + 0.001)
        mask[tile] = hit.reshape(x.shape)
        tri = v[f[face[hit]]]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-10)
        lambert = 0.45 + 0.55 * np.clip(normal @ light, 0, 1)
        foreground[tile].reshape(-1, 3)[hit] = albedo[face[hit]] * lambert[:, None]
        receiver = (~hit) & np.isfinite(table)
        if receiver.any():
            origin = eye[receiver] + ray[receiver] * table[receiver, None]
            blocker, _, _ = tree.intersect_ray_first(
                v, f, origin + 0.001 * light, np.tile(light, (len(origin), 1))
            )
            shadow[tile].ravel()[receiver] = blocker >= 0
    # Under a constant ambient + directional light the two support renders
    # differ only where a ray to the light intersects the foreground.
    unlit = np.ones_like(shadow)
    lit = unlit - 0.45 * gaussian_filter(shadow, sigma=max(1, width / 600))
    return composite(background, foreground, mask, lit, unlit), mask


def _validate_rigid_se3(matrix: np.ndarray, label: str = "Placement") -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if (
        arr.shape != (4, 4)
        or not np.isfinite(arr).all()
        or not np.allclose(arr[3], [0, 0, 0, 1])
        or not np.allclose(arr[:3, :3].T @ arr[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(arr[:3, :3]) < 0
    ):
        raise ValueError(f"{label} must be a rigid SE(3) matrix")
    return arr


def load_placement_spec(placement) -> tuple[np.ndarray, float, str]:
    """Load an explicit placement transform from placement.json, *_vega_sharpa_ik.npz, .npy, dict, or ndarray.

    Returns ``(matrix, scene_scale, kind)`` where ``kind`` is:
    - ``"sim_from_world"`` when loaded from ``T_place`` + ``scene_scale`` (placement.json / IK .npz / dict), or
    - ``"world_from_sim"`` when loaded from a legacy 4x4 ``.npy`` / raw ndarray.
    """
    if isinstance(placement, (str, Path)):
        path = Path(placement).expanduser()
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            t_place = _validate_rigid_se3(payload["T_place"], "T_place")
            scale = float(payload.get("scene_scale", 1.0))
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"scene_scale must be finite and positive, got {scale}")
            return t_place, scale, "sim_from_world"
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                t_place = _validate_rigid_se3(data["T_place"], "T_place")
                scale = float(np.asarray(data["scene_scale"]).item()) if "scene_scale" in data else 1.0
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"scene_scale must be finite and positive, got {scale}")
            return t_place, scale, "sim_from_world"
        arr = np.load(path, allow_pickle=False)
        return _validate_rigid_se3(arr, "Placement"), 1.0, "world_from_sim"
    if isinstance(placement, dict):
        t_place = _validate_rigid_se3(placement["T_place"], "T_place")
        scale = float(placement.get("scene_scale", 1.0))
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scene_scale must be finite and positive, got {scale}")
        return t_place, scale, "sim_from_world"
    return _validate_rigid_se3(placement, "Placement"), 1.0, "world_from_sim"


def camera_to_sim_from_placement(
    cameras: np.ndarray,
    matrix: np.ndarray,
    scene_scale: float,
    kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Map bundle world cameras into the simulation frame without depending on perturbed object resets."""
    cams = np.asarray(cameras, dtype=np.float64)
    if kind == "sim_from_world":
        scaled_cams = cams.copy()
        scaled_cams[:, :3, 3] *= float(scene_scale)
        cam_to_sim = matrix @ scaled_cams
        world_from_sim = np.diag([1.0 / float(scene_scale)] * 3 + [1.0]) @ np.linalg.inv(matrix)
        return cam_to_sim, world_from_sim
    world_from_sim = matrix
    cam_to_sim = np.linalg.inv(world_from_sim) @ cams
    return cam_to_sim, world_from_sim


def synthesize(
    export_dir,
    bundle,
    frames,
    output,
    urdf,
    *,
    render_hz=20,
    camera_bundle=None,
    placement=None,
    scene_scale=1.0,
    masks=None,
    table_z=None,
):
    import cv2
    import trimesh
    from yourdfpy import URDF

    contract = VEGA_SHARPA_JOINT
    meta = json.loads((export_dir / "manifest.json").read_text())
    objects = tuple(meta["object_names"])
    if len(objects) != 1:
        raise ValueError("The monocular bundle contains one manipulated object")
    rollouts = load_replay_export(export_dir, contract, objects, source_success_only=True)
    if camera_bundle is not None and placement is None:
        raise ValueError("A target camera bundle requires one rigid world_from_sim placement")
    parsed_placement: tuple[np.ndarray, float, str] | None = None
    if placement is not None:
        mat, p_scale, kind = load_placement_spec(placement)
        eff_scale = p_scale if p_scale != 1.0 else float(scene_scale)
        if not np.isfinite(eff_scale) or eff_scale <= 0.0:
            raise ValueError(f"scene_scale must be finite and positive, got {eff_scale}")
        parsed_placement = (mat, eff_scale, kind)
    with np.load((camera_bundle or bundle) / "result.npz", allow_pickle=False) as data:
        cameras = data["camera_to_world_transform"]
        valid = data["camera_is_valid"]
        k = data["camera_intrinsics"]
    with np.load(bundle / "result.npz", allow_pickle=False) as data:
        usable = np.flatnonzero(data["object_is_valid"] & data["camera_is_valid"])
        if not len(usable):
            raise ValueError("No valid source object and camera pose")
        initial = data["object_to_world_transform"][usable[0]]
    if (
        k.shape != (4,)
        or not np.isfinite(k).all()
        or min(k[:2]) <= 0
        or cameras.shape != (len(valid), 4, 4)
        or not np.isfinite(cameras[valid]).all()
    ):
        raise ValueError("Invalid replay camera calibration")
    if masks is not None and not masks.is_dir():
        raise FileNotFoundError(masks)
    # yourdfpy can otherwise skip missing visuals and yield a partial robot.
    from xml.etree import ElementTree

    for node in ElementTree.parse(urdf).iterfind(".//visual/geometry/mesh"):
        asset = urdf.parent / node.attrib["filename"]
        if not asset.is_file():
            raise FileNotFoundError(f"Missing robot visual {asset}. Fetch Git LFS assets first.")
        with asset.open("rb") as stream:
            if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"Unresolved Git LFS pointer for {asset}")
    robot = URDF.load(str(urdf))
    if set(contract.joint_names) != set(robot.actuated_joint_names) or not robot.scene.geometry:
        raise ValueError("Expected the rollout's reduced Vega Sharpa URDF with visual meshes")
    mesh = trimesh.load(bundle / "mesh.obj", force="mesh")
    mesh_scale = parsed_placement[1] if parsed_placement is not None else float(scene_scale)
    if abs(mesh_scale - 1.0) > 1e-12:
        mesh = mesh.copy()
        mesh.apply_scale(mesh_scale)
    for episode in rollouts.episodes:
        directory = output / episode.path.stem
        directory.mkdir(parents=True, exist_ok=True)
        steps, indices = camera_schedule(len(episode.joint_pos), contract.fps, render_hz, valid)
        pose0 = object_transform(episode.object_pose[0, 0])
        if parsed_placement is not None:
            mat, p_scale, kind = parsed_placement
            cam, transform = camera_to_sim_from_placement(cameras[indices], mat, p_scale, kind)
        else:
            transform = initial @ np.linalg.inv(pose0)
            cam = np.linalg.inv(transform) @ cameras[indices]
        support = (
            table_z if table_z is not None else mesh.copy().apply_transform(pose0).bounds[0, 2]
        )
        writer = None
        visible_fraction = []
        try:
            for i, (t, j) in enumerate(zip(steps, indices)):
                name = f"{j:06d}.png"
                bg = cv2.imread(str(frames / name))
                if bg is None:
                    raise FileNotFoundError(frames / name)
                if masks is not None:
                    removal = np.zeros(bg.shape[:2], np.uint8)
                    for path in masks.glob(f"*/{name}"):
                        region = cv2.imread(str(path), 0)
                        if region is None or region.shape != removal.shape:
                            raise ValueError(f"Invalid removal mask {path}")
                        removal |= region
                    bg = cv2.inpaint(
                        bg, cv2.dilate(removal, np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA
                    )
                robot.update_cfg(dict(zip(contract.joint_names, episode.joint_pos[t])))
                obj = mesh.copy().apply_transform(object_transform(episode.object_pose[t, 0]))
                rgb, mask = render([*robot.scene.dump(), obj], cam[i], k, bg[:, :, ::-1], support)
                visible_fraction.append(mask.mean())
                if writer is None:
                    size = rgb.shape[1::-1]
                    writer = cv2.VideoWriter(
                        str(directory / "rgb.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), render_hz, size
                    )
                    if not writer.isOpened():
                        raise OSError("Cannot open mp4v video encoder")
                if rgb.shape[1::-1] != size:
                    raise ValueError("All background frames must have the same resolution")
                writer.write(np.ascontiguousarray(rgb[:, :, ::-1]))
        finally:
            if writer is not None:
                writer.release()
        if not any(visible_fraction):
            raise ValueError(
                "No replay geometry visible. Check camera placement and support height."
            )
        np.savez_compressed(
            directory / "paired.npz",
            foreground_fraction=visible_fraction,
            state_index=steps,
            camera_index=indices,
            camera_to_sim=cam,
            camera_intrinsics=k,
            world_from_sim=transform,
            video_hz=render_hz,
            control_hz=contract.fps,
            joint_names=contract.joint_names,
            joint_pos=episode.joint_pos,
            object_pose=episode.object_pose,
            action_target=episode.action_target,
            source_success=episode.source_success,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("export-dir", "bundle", "frames", "output", "urdf"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--render-hz", type=float, default=20)
    p.add_argument("--camera-bundle", type=Path)
    p.add_argument(
        "--placement",
        type=Path,
        help="Explicit placement.json, *_vega_sharpa_ik.npz (T_place + scene_scale), or 4x4 world_from_sim .npy",
    )
    p.add_argument("--scene-scale", type=float, default=1.0, help="Optional scene scale override")
    p.add_argument("--table-z", type=float, help="Support height in the rollout frame")
    p.add_argument(
        "--masks", type=Path, help="Optional masks/<track>/<frame>.png for inpainting raw frames"
    )
    args = p.parse_args()
    synthesize(**vars(args))


if __name__ == "__main__":
    main()
