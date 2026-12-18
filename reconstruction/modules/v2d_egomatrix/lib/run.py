# SPDX-License-Identifier: Apache-2.0
"""EgoMatrix stages on V2D monocular observations and a portable initial bundle."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from v2d.common.mano import load_mano_right_model
from v2d.common.result_bundle import (
    _copy_mesh_assets,
    _estimate_world_gravity_and_forward_from_result,
)

from .contacts import adjacency, contact_intervals
from .geometry import Mano, Surface, array, rotation, vertex_normals
from .observations import SIDES, anchor, load_depth, mask, read_views
from .optimizer import Hand, Scene, align, coarse, fine


def object_baseline(root, data, mesh, valid, trust_scale):
    """Refit one uniform scale from visible surface extent. Hold through occlusion."""
    poses = data["object_to_camera_transform"].copy()
    world = data["camera_to_world_transform"]
    k = data["camera_intrinsics"]
    track = str(int(json.loads((root / "object_track.json").read_text())["object_id"]))
    area = np.zeros(len(valid))
    ratios = []
    for t in np.flatnonzero(valid):
        name = f"{t:06d}.png"
        path = root / "egomatrix" / "depth" / name
        d = load_depth(path)
        visible = mask(root / "masks" / track / name, d.shape)
        area[t] = visible.sum()
        if trust_scale or area[t] < 64:
            continue
        y, x = np.nonzero(visible & np.isfinite(d) & (d > 0))
        if len(x) < 64:
            continue
        ids = np.linspace(0, len(x) - 1, min(512, len(x)), dtype=int)
        x, y = x[ids], y[ids]
        rays = np.column_stack(((x - k[2]) / k[0], (y - k[3]) / k[1], np.ones(len(x))))
        r = poses[t, :3, :3]
        origin = -poses[t, :3, 3] @ r
        _, z, _ = mesh.tree.intersect_ray_first(
            mesh.v, mesh.f, np.tile(origin, (len(x), 1)).astype(float), rays @ r
        )
        ok = (z > 0) & np.isfinite(z)
        if ok.mean() < 0.5:
            continue

        def extent(depth):
            points = rays[ok] * depth[ok, None]
            return np.linalg.norm(
                np.percentile(points, 95, axis=0) - np.percentile(points, 5, axis=0)
            )

        # The FP mesh is already metric. Reject frames with unreliable depth
        # spread (e.g. mask leaks onto the far background).
        ratio = extent(d[y, x]) / max(extent(z), 1e-8)
        if 0.8 < ratio < 1.25:
            ratios.append(ratio)
    scale = float(np.median(ratios)) if len(ratios) >= 3 else 1.0
    poses[valid, :3, 3] *= scale
    median = np.median(area[area > 0]) if area.any() else 0
    propagated = []
    for t in np.flatnonzero(valid):
        if not t or not valid[t - 1] or area[t] >= 0.15 * median and area[t] > 0:
            continue
        prior = np.linalg.inv(world[t]) @ world[t - 1] @ poses[t - 1]
        if area[t] >= max(16, 0.03 * median):
            prior[:3, 3] += np.clip(poses[t, :3, 3] - prior[:3, 3], -0.01, 0.01)
        poses[t] = prior
        propagated.append(int(t))
    return poses, scale, propagated


def load_haco(path, sides, shape):
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as src:
        result = {}
        for side in sides:
            if side not in src:
                raise ValueError(f"HACO archive is missing {side}")
            p = src[side]
            if p.shape != shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                raise ValueError(
                    f"Expected finite {side} HACO probabilities in [0,1] with shape {shape}"
                )
            result[side] = p.astype(np.float32)
        return result


def contact_signals(scene, hand, proximity, near, prior):
    local = array((hand.vertices() - scene.trans[:, None]) @ scene.rot)
    if prior is None:
        distance, _, normals, _ = scene.surface.nearest(local)
        # Explicit geometric fallback, never presented as learned HACO scores.
        hn = array(vertex_normals(torch.as_tensor(local, device=hand.rot.device), hand.model.faces))
        oppose = np.clip(-(hn * normals).sum(-1), 0, 1)
        prior = np.exp(-0.5 * (distance / 0.032) ** 2) * (0.4 + 0.6 * oppose)
    confidence = np.zeros(len(proximity))
    for t, p in enumerate(prior):
        selected = p[near[t]]
        if len(selected):
            confidence[t] = np.sort(selected)[-max(3, len(selected) // 10) :].mean()
    active, score = contact_intervals(confidence, proximity, array(hand.valid & scene.valid))
    hand.prob = hand.center.new_tensor(prior)
    hand.active = torch.as_tensor(active, device=hand.center.device)
    return score


def update_hand(data, side, h, valid):
    prefix = f"hand_{side}_"
    # Match the exact V2D params consumed by EgoReconLoader and Three.js.
    r = array(h.rot[valid])
    sign = array(h.model.axis_sign)
    t = array(h.center[valid] - h.model.pivot)
    orient = Rotation.from_matrix(r).as_rotvec() * sign
    data[prefix + "wrist_orient_in_camera"][valid] = orient
    data[prefix + "wrist_trans_in_camera"][valid] = t
    data[prefix + "finger_pose"][valid] = array(h.pose[valid])
    transform = data[prefix + "wrist_to_camera_transform"]
    transform[valid, :3, 3] = t
    transform[valid, :3, :3] = Rotation.from_rotvec(orient).as_matrix()
    data[prefix + "wrist_to_world_transform"] = data["camera_to_world_transform"] @ transform


def reconstruct(root, output, model, haco_npz, coarse_steps, local_steps, device):
    work = root / "egomatrix"
    initial = work / "initial"
    manifest = json.loads((initial / "manifest.json").read_text())
    with np.load(initial / "result.npz", allow_pickle=False) as src:
        data = dict(src)
    valid = data["object_is_valid"] & data["camera_is_valid"]
    if not valid.any():
        raise ValueError("EgoMatrix needs at least one valid tracked object and camera")
    if not all(np.isfinite(x).all() for x in data.values() if x.dtype.kind == "f"):
        raise ValueError("Non-finite initial result bundle")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device).clone()

    hands = {}
    for s in SIDES:
        prefix = f"hand_{s}_"
        ok = valid & data[prefix + "is_valid"]
        if not ok.any():
            continue
        m = Mano(model, data[prefix + "betas"], s, device)
        pose = tensor(data[prefix + "finger_pose"])
        hands[s] = Hand(
            m,
            adjacency(array(m.faces), m.count),
            tensor(data[prefix + "wrist_trans_in_camera"]) + m.pivot,
            rotation(tensor(data[prefix + "wrist_orient_in_camera"]) * m.axis_sign),
            pose,
            m(pose),
            torch.as_tensor(ok, device=device),
            torch.zeros(len(ok), device=device, dtype=torch.bool),
            torch.zeros(len(ok), m.count, device=device),
        )
    if not hands:
        raise ValueError("No hand observation overlaps the tracked object")
    haco = load_haco(haco_npz, hands, (len(valid), len(model["v_template"])))
    mesh = Surface.from_obj(initial / "mesh.obj")
    sources = manifest["sources"]
    poses, scale, propagated = object_baseline(
        root, data, mesh, valid, sources.get("trust_object_scale", False)
    )
    if scale != 1:
        mesh = Surface(mesh.v * scale, mesh.f)
    views, proximity, near = read_views(
        root, data, {s: array(h.vertices()) for s, h in hands.items()}, device
    )
    up = None
    if sources.get("run_geocalib"):
        gravity, *_ = _estimate_world_gravity_and_forward_from_result(
            data, str(root / "geocalib" / "calibration.json")
        )
        up = tensor(-gravity)
    scene = Scene(
        mesh,
        tensor(mesh.samples()),
        views,
        tensor(data["camera_to_world_transform"]),
        torch.as_tensor(valid, device=device),
        tensor(poses[:, :3, :3]),
        tensor(poses[:, :3, 3]),
        list(hands.values()),
        up,
    )
    align(scene)
    report = json.loads((work / "anchor.json").read_text())
    report.update(
        {
            "contact_source": "haco" if haco else "geometry",
            "object_scale_correction": scale,
            "propagated_frames": propagated,
            "coarse_steps": coarse_steps,
            "local_steps": local_steps,
        }
    )
    info = {}
    for s, h in hands.items():
        info[s + "_score"] = contact_signals(scene, h, proximity[s], near[s], haco.get(s))
        info[s + "_contact"] = array(h.active)
        report[s + "_contact_frames"] = int(h.active.sum())
    scene.ground()
    report["support_height_before_gravity_alignment"] = scene.support
    print("EgoMatrix rigid refinement", report)
    paths = coarse(scene, coarse_steps)
    for i, name in enumerate(("candidate_count", "chosen_candidate", "violation_m")):
        info[name] = paths[:, i].astype(np.int32) if i < 2 else paths[:, i]
    data["object_to_camera_transform"][:, :3, :3] = array(scene.rot)
    data["object_to_camera_transform"][:, :3, 3] = array(scene.trans)
    data["object_to_world_transform"] = (
        data["camera_to_world_transform"] @ data["object_to_camera_transform"]
    )
    for s, h in hands.items():
        print(f"EgoMatrix local refinement ({s})")
        targets, weights = fine(scene, h, local_steps)
        info[s + "_target_object"] = targets
        info[s + "_weight"] = weights
        normals = np.zeros_like(targets)
        if (weights > 0).any():
            normals[weights > 0] = scene.surface.nearest(targets[weights > 0])[2]
        info[s + "_normal_object"] = normals
        ok = array(h.valid)
        update_hand(data, s, h, ok)
        local = array((h.vertices() - scene.trans[:, None]) @ scene.rot)
        distance, *_ = scene.surface.nearest(local[ok])
        info[s + "_penetration_m"] = np.zeros(len(ok))
        info[s + "_penetration_m"][ok] = np.maximum(0, -distance.min(1))
        info[s + "_gap_m"] = (weights * np.linalg.norm(local - targets, axis=-1)).sum(1)
        has_target = weights.sum(1) > 0
        report[s + "_target_frames"] = int(has_target.sum())
        report[s + "_gap_p95_mm"] = (
            float(1000 * np.percentile(info[s + "_gap_m"][has_target], 95))
            if has_target.any()
            else None
        )
        report[s + "_penetration_p95_mm"] = float(
            1000 * np.percentile(info[s + "_penetration_m"][ok], 95)
        )
    for name, x in {**data, **info}.items():
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            raise FloatingPointError(f"EgoMatrix produced non-finite {name}")
    shutil.copytree(initial, output, dirs_exist_ok=True)
    if scale != 1:
        _copy_mesh_assets(str(initial / "mesh.obj"), str(output), vertex_scale=scale)
        applied = np.array(sources["object_mesh_vertex_scale_applied"]) * scale
        sources["object_mesh_vertex_scale_applied"] = applied.tolist()
        manifest["mesh"]["vertex_scale_applied"] = applied.tolist()
    sources["pipeline"] = "egomatrix"
    manifest["egomatrix"] = report
    np.savez_compressed(output / "contacts.npz", **info)
    np.savez(output / "result.tmp.npz", **data)
    (output / "result.tmp.npz").replace(output / "result.npz")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("anchor", "refine"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--mano_assets_root", type=Path, required=True)
    p.add_argument("--haco_npz", type=Path)
    p.add_argument("--coarse_steps", type=int, default=45)
    p.add_argument("--local_steps", type=int, default=1000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if min(args.coarse_steps, args.local_steps) < 1:
        p.error("Optimization step counts must be positive")
    model = load_mano_right_model(args.mano_assets_root)
    if args.stage == "anchor":
        anchor(args.root, args.output_dir, model)
    else:
        reconstruct(
            args.root,
            args.output_dir,
            model,
            args.haco_npz,
            args.coarse_steps,
            args.local_steps,
            args.device,
        )


if __name__ == "__main__":
    main()
