# SPDX-License-Identifier: Apache-2.0
"""Sequence scale and visibility-aware source-view evidence, in metres."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from v2d.common.datatypes import CameraIntrinsics, DepthImage

from .geometry import Mano, Surface, array, rotation

SIDES = ("right", "left")


def tracks(root):
    meta = json.loads((root / "hand_tracks.json").read_text())["tracks"]
    return {
        ("right" if row["is_right"] else "left"): str(int(row["object_id"]))
        for row in meta
        if row.get("role", "hand") == "hand"
    }


def mask(path, shape):
    if not path.exists():
        return np.zeros(shape, bool)
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize(shape[::-1], Image.Resampling.NEAREST)) > 0


def load_depth(path):
    with np.errstate(divide="ignore"):
        return DepthImage.load(str(path)).depth


def mano_vertices(hand, rec):
    params = rec["mano"]
    pose = torch.tensor(params["hand_pose"], dtype=torch.float32).reshape(1, 15, 3)
    rot = rotation(torch.tensor(params["global_orient"], dtype=torch.float32) * hand.axis_sign)
    return array(hand(pose)[0] @ rot.T + hand.pivot) + rec["camera"]["cam_t"]


def estimate_scale(root: Path, model):
    """Robust median of per-frame log ratios on unoccluded visible MANO raster samples."""
    intr = CameraIntrinsics.load(str(root / "intrinsics_stable.json"))
    hand_tracks = tracks(root)
    obj_track = None
    obj_track_path = root / "object_track.json"
    if obj_track_path.is_file():
        try:
            obj_track = str(int(json.loads(obj_track_path.read_text())["object_id"]))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            obj_track = None

    ratios = []
    for side, track in hand_tracks.items():
        frame_paths = sorted((root / "vidihand" / track).glob("[0-9]*.json"))
        if not frame_paths:
            continue
        # Use temporal median betas across the track rather than freezing frame-0 betas.
        beta_samples = []
        records = []
        for path in frame_paths:
            rec = json.loads(path.read_text())
            records.append((path, rec))
            betas = rec.get("mano", {}).get("betas")
            if betas is not None:
                beta_samples.append(np.asarray(betas, dtype=np.float64).reshape(10))
        if not beta_samples:
            continue
        median_betas = np.median(np.stack(beta_samples, axis=0), axis=0)
        hand = Mano(model, median_betas, side, "cpu")
        other_tracks = [tid for s, tid in hand_tracks.items() if s != side]
        if obj_track is not None:
            other_tracks.append(obj_track)

        for path, rec in records:
            name = path.stem + ".png"
            depth_path = root / "depth" / name
            if not depth_path.is_file():
                continue
            v = mano_vertices(hand, rec)
            if not np.isfinite(v).all() or v[:, 2].min() <= 0:
                continue
            depth = load_depth(depth_path)
            h_d, w_d = depth.shape[:2]
            sx = float(w_d) / float(intr.width) if intr.width > 0 else 1.0
            sy = float(h_d) / float(intr.height) if intr.height > 0 else 1.0
            fx, fy, cx, cy = intr.fx * sx, intr.fy * sy, intr.cx * sx, intr.cy * sy

            keep = (
                mask(root / "masks" / track / name, depth.shape)
                & np.isfinite(depth)
                & (depth > 0)
            )
            # Exclude pixels occluded by the held object or other hand so depth
            # ratios are not biased by foreground object surfaces.
            for other_tid in other_tracks:
                keep &= ~mask(root / "masks" / other_tid / name, depth.shape)

            y, x = np.nonzero(keep)
            if len(x) < 16:
                continue
            indices = np.linspace(0, len(x) - 1, min(len(x), 1024), dtype=int)
            x, y = x[indices], y[indices]
            # Unnormalized direction gives optical-axis depth, not ray length.
            rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x))))
            mesh = Surface(v, array(hand.faces))
            _, z, _ = mesh.ray_first(np.zeros_like(rays), rays)
            valid = np.isfinite(z) & (z > 0)
            if valid.sum() >= 16:
                ratios.append(np.median(np.log(z[valid]) - np.log(depth[y[valid], x[valid]])))
    if not ratios:
        raise ValueError("No valid MANO/mask/depth overlap for EgoMatrix scale registration")
    return float(np.exp(np.median(ratios))), len(ratios)


def anchor(root, output, model):
    scale, n = estimate_scale(root, model)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Non-finite or non-positive hand scale")
    out = output / "depth"
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((root / "depth").glob("[0-9]*.png")):
        DepthImage(load_depth(path) * scale).save(str(out / path.name))
    report = {"depth_scale": scale, "hand_frames": n}
    (output / "anchor.json").write_text(json.dumps(report, indent=2))
    print(f"EgoMatrix depth scale {scale:.5f} from {n} visible hand frames")


def project(points, k):
    return points[..., :2] / np.maximum(points[..., 2:], 0.01) * k[:2] + k[2:]


def contact_evidence(hand, obj, pixels):
    """Distance to both observed masks, scaled to a 640px image width.

    When the hand is completely occluded behind the object in 2D (``not hand.any()``)
    yet projected MANO vertices overlap the visible object silhouette, preserve
    partial proximity evidence instead of unconditionally killing back-of-object grasps.
    """
    if not obj.any():
        return 0.0, np.zeros(len(pixels), bool)
    h, w = obj.shape
    radius = max(3.0, w * 12 / 640)
    dist = ndimage.distance_transform_edt(~obj)
    x, y = pixels.round().astype(int).T
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    yc, xc = y.clip(0, h - 1), x.clip(0, w - 1)
    if not hand.any():
        behind_obj = ok & (dist[yc, xc] <= radius)
        if not behind_obj.any():
            return 0.0, behind_obj
        # Conservative proximity score for 2D-occluded back-of-object hand grasp.
        return float(np.clip(0.55 * (1.0 - dist[yc[behind_obj], xc[behind_obj]].min() / radius), 0.25, 0.55)), behind_obj
    proximity = float(np.clip(1 - (dist[hand].min() - 1) / radius, 0, 1))
    near = ok & (dist[yc, xc] <= radius) & (ndimage.distance_transform_edt(~hand)[yc, xc] <= radius)
    return proximity, near


def view_features(entity, others, depth):
    """Distance field, sampled visible boundary and four robust depth patches."""
    visible = entity & ~others
    dist = ndimage.distance_transform_edt(~(entity | others))
    boundary = visible & ~ndimage.binary_erosion(entity) & ~ndimage.binary_dilation(others)
    xy = np.argwhere(boundary)[:, ::-1]
    outline = np.zeros((32, 2))
    if len(xy):
        outline[:] = xy[np.linspace(0, len(xy) - 1, len(outline), dtype=int)]
    reliable = visible & np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(reliable)
    patches = np.zeros((4, 3))
    if len(x):
        group = (x > np.median(x)).astype(int) + 2 * (y > np.median(y))
        for i in range(4):
            use = group == i
            if use.sum() >= 3:
                patches[i] = [
                    np.median(x[use]),
                    np.median(y[use]),
                    np.median(depth[y[use], x[use]]),
                ]
    return dist, outline, patches, [visible.any(), bool(len(xy))]


@dataclass
class Views:
    k: torch.Tensor
    dist: torch.Tensor
    boundary: torch.Tensor
    patches: torch.Tensor
    exists: torch.Tensor

    def loss(self, points, indices):
        """Symmetric silhouette and visibility-masked depth order/gap (Eqs. 9-11)."""
        k = self.k
        h, w = self.dist.shape[-2:]
        total = 0
        depths = []
        projected = []
        for i, p in enumerate(points):
            # Sample a common number of projected surface points per hypothesis.
            p = p[:, :: max(len(p[0]) // 384, 1)]
            xy = p[..., :2] / p[..., 2:].clamp_min(0.01) * k[:2] + k[2:]
            uv = xy * xy.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1
            field = self.dist[indices, i, None]
            d = F.grid_sample(field, uv[:, None], align_corners=True, padding_mode="border")[
                :, 0, 0
            ]
            flags = self.exists[indices, i]
            outside = F.relu(uv.abs() - 1).sum(-1) * h
            total = total + flags[:, 0] * (
                (outside + d).mean(1) + F.relu(0.01 - p[..., 2]).mean(1) * 100
            )
            patch = self.patches[indices, i]
            target = torch.cat([self.boundary[indices, i], patch[:, :, :2]], dim=1)
            # Differentiable closest projected point, with nearer z preferred
            # among samples covering the same pixel.
            distances = torch.cdist(target, xy, compute_mode="donot_use_mm_for_euclid_dist")
            total = total + flags[:, 1] * distances[:, :-4].amin(-1).mean(-1)
            spatial = distances[:, -4:]
            z = p[:, None, :, 2]
            weights = torch.softmax(-spatial.square() / 2 - z / 0.01, -1)
            depths.append(((weights * z).sum(-1), patch[:, :, 2], spatial.amin(-1) < 5))
            projected.append((xy, z, flags[:, 0]))
        for i, (za, da, hit_a) in enumerate(depths):
            # A pixel labelled as entity i should not be occluded by a
            # nearer projection of a different entity. Soften coverage
            # near sample boundaries to provide a gradient in image space.
            pixels = self.patches[indices, i, :, :2]
            for j, (xy, z, exists) in enumerate(projected):
                if i == j:
                    continue
                distance = torch.cdist(pixels, xy, compute_mode="donot_use_mm_for_euclid_dist")
                cover = torch.sigmoid((2 - distance.amin(-1)) / 0.5)
                front = (torch.softmax(-distance.square() / 2 - z / 0.01, -1) * z).sum(-1)
                overlap = cover * F.relu(za - front + 0.002) * hit_a * (da > 0)
                total = total + 80 * overlap.sum(1) * exists / (da > 0).sum(1).clamp_min(1)
            for zb, db, hit_b in depths[:i]:
                dz = za[:, :, None] - zb[:, None, :]
                dd = da[:, :, None] - db[:, None, :]
                valid = (da[:, :, None] > 0) & (db[:, None, :] > 0)
                gap = F.smooth_l1_loss(dz, dd, beta=0.01, reduction="none")
                order = F.relu(0.002 - dd.sign() * dz) * (dd.abs() > 0.003)
                cost = torch.where(hit_a[:, :, None] & hit_b[:, None, :], gap + order, 0.05)
                total = total + 80 * (cost * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
        return total


def read_views(root, arrays, initial, device):
    """Stream the PNGs. Keep only low resolution fields and per-vertex evidence."""
    track = tracks(root)
    obj = str(int(json.loads((root / "object_track.json").read_text())["object_id"]))
    k = arrays["camera_intrinsics"]
    n = len(arrays["object_is_valid"])
    near = {s: np.zeros(initial[s].shape[:2], bool) for s in initial}
    proximity = {s: np.zeros(n) for s in initial}
    fields = []
    for t in range(n):
        name = f"{t:06d}.png"
        depth = load_depth(root / "egomatrix" / "depth" / name)
        h, w = depth.shape
        obj_mask = mask(root / "masks" / obj / name, depth.shape)
        masks = [obj_mask]
        for s in initial:
            m = (
                mask(root / "masks" / track[s] / name, depth.shape)
                if arrays[f"hand_{s}_is_valid"][t]
                else np.zeros_like(obj_mask)
            )
            proximity[s][t], near[s][t] = contact_evidence(m, obj_mask, project(initial[s][t], k))
            masks.append(m)
        size = (min(160, w), max(2, round(h * min(160, w) / w)))
        small = [np.array(Image.fromarray(m).resize(size, Image.Resampling.NEAREST)) for m in masks]
        depth = np.array(Image.fromarray(depth).resize(size, Image.Resampling.NEAREST))
        union = np.sum(small, axis=0)
        fields.append([view_features(m, union > m, depth) for m in small])
    scaled_k = k * np.tile(np.array(size) / [w, h], 2)

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)

    features = [tensor([[entry[i] for entry in frame] for frame in fields]) for i in range(4)]
    return Views(tensor(scaled_k), *features), proximity, near
