# SPDX-License-Identifier: Apache-2.0
"""Point2Pose tracking, metric registration and short occlusion recovery for Human2Sim."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from v2d.common.datatypes import CameraIntrinsics, Transform3d
from v2d.common.mano import load_mano_right_model
from v2d.common.result_bundle import _copy_mesh_assets

from .geometry import Mano, Surface
from .install_point2pose import POINT2POSE, TAPNET
from .model_map import (
    SIZE,
    build_map,
    correspondences,
    create_tracker,
    crop_transform,
    foreground,
)
from .object_motion import Observation, initialize, metric_scale, optimize
from .observations import load_depth, mano_vertices, mask, tracks


def solve_pose(xyz, xy, k, visible, depth, surface):
    """Fit absolute PnP, reject unsupported solutions and estimate log depth ratio."""
    from point2pose.modules.register.pnp_cluster_ransac_register import (
        PnPClusterRANSACRegister,
    )

    if len(xy) < 8 or visible.sum() < 32:
        return None
    extent = max(cv2.boundingRect(visible.astype(np.uint8))[2:])
    tolerance = float(np.clip(0.02 * extent, 2, 10))
    # With many competing views the inlier fraction can be small on the first
    # frame. Retry with a smaller minimal sample and the same acceptance gates.
    for method, iterations in (("EPNP", 500), ("AP3P", 2048)):
        register = PnPClusterRANSACRegister(
            dict(
                min_inliers=8,
                max_clusters=3,
                ransac_iters=iterations,
                pnp_ransac_method=method,
                reproj_thres_px=tolerance,
                min_image_span_px=max(4, 0.12 * extent),
                min_3d_span_m=0.0,
            )
        )
        # This revision fits src_pcd and projects tgt_pcd for its reprojection errors.
        # Both inputs must be canonical. Metric depth is evaluated separately below.
        try:
            pose, stats = register.register(
                xyz, xyz, cur_frame=SimpleNamespace(intrinsics=k), img_pts=xy
            )
        except cv2.error:
            continue
        inliers = stats["inliers"] & (stats["reproj_errors"] <= tolerance)
        if (
            inliers.sum() >= max(8, len(xy) * 0.15)
            and np.isfinite(pose).all()
            and np.ptp(xy[inliers], axis=0).max() >= 0.18 * extent
        ):
            break
    else:
        return None
    r, t = pose[:3, :3], pose[:3, 3]
    if (xyz[inliers] @ r[2] + t[2] <= 0).any():
        return None
    y, x = np.nonzero(visible)
    ids = np.linspace(0, len(x) - 1, min(512, len(x)), dtype=int)
    x, y = x[ids], y[ids]
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T
    origin = np.broadcast_to(-t @ r, rays.shape).copy()
    faces, z, _ = surface.ray_first(origin, rays @ r)
    hit = (faces >= 0) & np.isfinite(z) & (z > 0)
    if hit.mean() < 0.5:
        return None
    ratio = None
    if depth is not None:
        d = depth[y, x]
        ok = hit & np.isfinite(d) & (d > 0)
        if ok.sum() >= 16:
            ratio = float(np.exp(np.median(np.log(d[ok]) - np.log(z[ok]))))
    error = float(np.median(stats["reproj_errors"][inliers]))
    return Observation(pose, xyz[inliers], xy[inliers], ratio, error)


def read_hands(root, frame, model, models, hand_tracks):
    evidence = {}
    if model is None:
        return evidence
    for side, track in hand_tracks.items():
        path = root / "vidihand" / track / f"{frame:06d}.json"
        if not path.is_file():
            continue
        rec = json.loads(path.read_text())
        if side not in models:
            models[side] = Mano(model, rec["mano"]["betas"], side, "cpu")
        hand = models[side]
        v = mano_vertices(hand, rec)
        if np.isfinite(v).all() and v[:, 2].min() > 0:
            evidence[side] = (v, hand.regions)
    return evidence


def track(
    root,
    mesh_path,
    depth_dir,
    output_dir,
    weights_dir,
    slam_dir=None,
    mano_assets_root=None,
    trust_scale=False,
    device="cuda",
):
    k = CameraIntrinsics.load(root / "intrinsics_stable.json").to_matrix().astype(float)
    obj = str(int(json.loads((root / "object_track.json").read_text())["object_id"]))
    hand_tracks = tracks(root) if (root / "hand_tracks.json").exists() else {}
    mano = load_mano_right_model(mano_assets_root) if mano_assets_root else None
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    raw = Surface(mesh.vertices, mesh.faces)
    tracker = create_tracker(weights_dir, device)
    paths = sorted((root / "frames").glob("[0-9]*.png"))

    def read_frame(path):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        visible = mask(root / "masks" / obj / path.name, rgb.shape[:2])
        for track_id in hand_tracks.values():
            visible &= ~mask(root / "masks" / track_id / path.name, visible.shape)
        return rgb, visible

    examples = []
    for ids in np.array_split(np.arange(len(paths)), min(8, max(len(paths), 1))):
        for j in ids:
            rgb, visible = read_frame(paths[j])
            if visible.sum() >= 32:
                crop = cv2.warpAffine(
                    foreground(rgb, visible), crop_transform(visible), (SIZE, SIZE)
                )
                examples.append(crop)
                break
    points = build_map(mesh, tracker, examples)
    initial_causal_state = (
        [{k_name: v.clone() for k_name, v in level.items()} for level in tracker._causal_state]
        if isinstance(getattr(tracker, "_causal_state", None), list)
        else None
    )
    observations, cameras, hands = [], [], []
    models = {}
    transform = None
    for i, path in enumerate(paths):
        if int(path.stem) != i:
            raise ValueError(f"Expected contiguous video frames from 000000.png, got {path}")
        camera = np.eye(4)
        if slam_dir:
            pose_path = slam_dir / f"{i:06d}.json"
            camera = Transform3d.load(pose_path).to_matrix() if pose_path.exists() else None
        cameras.append(camera)
        hands.append(read_hands(root, i, mano, models, hand_tracks))
        rgb, visible = read_frame(path)
        if visible.sum() >= 32:
            transform = crop_transform(visible)
        obs = None
        if transform is not None:
            depth_file = depth_dir / path.name
            depth = (
                None
                if (trust_scale or not depth_file.is_file())
                else load_depth(depth_file)
            )
            if depth is not None and depth.shape != visible.shape:
                depth = cv2.resize(depth, visible.shape[::-1], interpolation=cv2.INTER_NEAREST)
            xyz, xy = correspondences(tracker, points, i, rgb, visible, transform)
            if len(xy) >= 8 and camera is not None:
                obs = solve_pose(xyz, xy, k, visible, depth, raw)
            # Dynamic per-frame crop recentering/rescaling or heavy hand occlusion can
            # poison TapirTracker's causal temporal state. Reset to the initial causal
            # state and retry once when tracking loses lock.
            if obs is None and visible.sum() >= 32 and initial_causal_state is not None:
                tracker._causal_state = [
                    {k_name: v.clone() for k_name, v in level.items()}
                    for level in initial_causal_state
                ]
                xyz, xy = correspondences(tracker, points, 0, rgb, visible, transform)
                if len(xy) >= 8 and camera is not None:
                    obs = solve_pose(xyz, xy, k, visible, depth, raw)
        observations.append(obs)
    scale = metric_scale(observations, trust_scale)
    if not trust_scale:
        # Large depth disagreements indicate a false lock. Require fresh evidence,
        # then recompute metric_scale from the cleaned inlier set.
        purged = False
        for i, obs in enumerate(observations):
            if obs and obs.depth_ratio and abs(np.log(obs.depth_ratio / scale)) > np.log(1.35):
                observations[i] = None
                purged = True
        if purged and any(o is not None and o.depth_ratio is not None for o in observations):
            scale = metric_scale(observations, trust_scale)
    surface = Surface(raw.v * scale, raw.f)
    poses, mode, priors = initialize(observations, cameras, hands, surface, scale)
    poses = optimize(poses, mode, priors, observations, cameras, surface, k, scale)
    output_dir.mkdir(exist_ok=True, parents=True)
    report = output_dir / "tracking.json"
    report.unlink(missing_ok=True)
    _copy_mesh_assets(str(mesh_path), str(output_dir), vertex_scale=scale)
    for name in ("poses", "measured"):
        dst = output_dir / name
        dst.mkdir(exist_ok=True)
        for old in dst.glob("[0-9]*.json"):
            old.unlink()
        for i, pose in enumerate(poses):
            if mode[i] == "missing" or (name == "measured" and observations[i] is None):
                continue
            Transform3d.from_matrix(pose).save(dst / f"{i:06d}.json")
    summary = {
        "backend": "point2pose",
        "point2pose_revision": POINT2POSE,
        "tapnet_revision": TAPNET,
        "map_points": len(points),
        "mesh_scale": scale,
        "trusted_scale": trust_scale,
        "counts": dict(Counter(mode.tolist())),
        "mode": mode.tolist(),
        "inliers": [len(o.xy) if o else 0 for o in observations],
        "median_reprojection_px": [o.error if o else None for o in observations],
    }
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(report)
    print(f"Point2Pose mesh scale {scale:.6g}, poses {summary['counts']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "mesh_path", "depth_dir", "output_dir", "weights_dir"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--slam_dir", type=Path)
    parser.add_argument("--mano_assets_root", type=Path)
    parser.add_argument("--trust_scale", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    track(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
