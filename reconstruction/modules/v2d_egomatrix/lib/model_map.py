# SPDX-License-Identifier: Apache-2.0
"""Point2Pose model-based queries for an OBJ in its original coordinate frame."""

from types import SimpleNamespace

import cv2
import numpy as np
import torch
import trimesh

from .geometry import Surface

SIZE = 256
CHECKPOINT = "causal_bootstapir_checkpoint.pt"


def create_tracker(weights_dir, device):
    from point2pose.modules.tracker.tapir_tracker import TapirTracker

    path = weights_dir / CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/download_ego_reconstruction_weights.sh"
        )
    # Upstream disables gradients globally in its constructor.
    with torch.no_grad():
        return TapirTracker(
            dict(
                device=device,
                checkpoint_path=str(path),
                img_width=SIZE,
                img_height=SIZE,
                resize_width=SIZE,
                resize_height=SIZE,
            )
        )


def views(mesh):
    """Rasterize the mesh from 42 directions on a sphere using the existing CPU BVH."""
    surface = Surface(mesh.vertices, mesh.faces)
    center = mesh.bounds.mean(0)
    radius = np.linalg.norm(surface.v - center, axis=1).max()
    if radius <= 0 or surface.area.sum() <= 0:
        raise ValueError("Degenerate object mesh")
    y, x = np.mgrid[:SIZE, :SIZE]
    rays = np.column_stack(
        ((x.ravel() - SIZE / 2) / SIZE, (y.ravel() - SIZE / 2) / SIZE, np.ones(x.size))
    )
    visual = mesh.visual
    material = getattr(visual, "material", None)
    image = getattr(material, "image", None)
    if image is None:
        image = getattr(material, "baseColorTexture", None)
    if image is None:
        colors = (visual.to_color() if visual.kind == "texture" else visual).vertex_colors[:, :3]
    directions = trimesh.creation.icosphere(subdivisions=1).vertices
    for forward in directions[np.argsort(-directions[:, 2], kind="stable")]:
        up = [0, 1, 0] if abs(forward[1]) < 0.99 else [0, 0, 1]
        right = np.cross(up, forward)
        right /= np.linalg.norm(right)
        origin = center - 2.75 * radius * forward
        dirs = rays @ np.stack((right, np.cross(forward, right), forward))
        faces, z, _ = surface.tree.intersect_ray_first(
            surface.v, surface.f, np.broadcast_to(origin, dirs.shape).copy(), dirs
        )
        hits = (faces >= 0) & np.isfinite(z) & (z > 0)
        if hits.sum() < 32:
            continue
        xyz = origin + z[hits, None] * dirs[hits]
        idx = surface.f[faces[hits]]
        bary = trimesh.triangles.points_to_barycentric(surface.v[idx], xyz)
        if image is not None:
            uv = np.einsum("ni,nij->nj", bary, visual.uv[idx])
            albedo = trimesh.visual.color.uv_to_color(uv, image)[:, :3]
        else:
            albedo = np.einsum("ni,nij->nj", bary, colors[idx])
        shade = 0.6 + 0.4 * np.abs(surface.n[faces[hits]] @ forward)
        rgb = np.zeros((x.size, 3), np.uint8)
        rgb[hits] = (albedo * shade[:, None]).clip(0, 255)
        yield rgb.reshape(SIZE, SIZE, 3), hits.reshape(SIZE, SIZE), origin, dirs, z


def landmarks(rgb, mask, count=32):
    """Supplement sparse corners with spread-out surface samples on low-texture views."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    features = cv2.goodFeaturesToTrack(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), count, 0.01, 8, mask=inner
    )
    xy = [] if features is None else features.reshape(-1, 2).astype(int).tolist()
    candidates = np.argwhere(inner)[:, ::-1]
    candidates = candidates[:: max(1, len(candidates) // 1500)]
    if not len(candidates):
        return np.empty((0, 2), int)
    if not xy:
        xy.append(candidates[len(candidates) // 2])
    dist = np.full(len(candidates), np.inf)
    for p in xy:
        dist = np.minimum(dist, ((candidates - p) ** 2).sum(1))
    while len(xy) < count and dist.max() >= 36:
        xy.append(candidates[dist.argmax()])
        dist = np.minimum(dist, ((candidates - xy[-1]) ** 2).sum(1))
    return np.array(xy, dtype=int)


def foreground(rgb, mask):
    """Match synthetic and live backgrounds and compensate for camera exposure."""
    out = np.zeros_like(rgb)
    pixels = rgb[mask]
    if len(pixels):
        gain = 200 / max(15, np.percentile(pixels, 96))
        out[mask] = np.clip(pixels * gain, 0, 255).astype(np.uint8)
    return out


def descriptor(image):
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    vector = cv2.GaussianBlur(small, (3, 3), 0.8).ravel()
    return vector / max(1e-8, np.linalg.norm(vector))


def ranked_views(mesh, examples):
    """Spend the finite query budget on views similar to the segmented clip.

    Score small thumbnails at 15 degree rolls. Each sampled frame chooses a
    candidate in turn. Suppress nearby rolls of that view after selection.
    """
    templates, candidates, features = [], [], []
    for rgb, mask, origin, dirs, z in views(mesh):
        xy = landmarks(rgb, mask, 28)
        if not len(xy):
            continue
        pixels = xy[:, 1] * SIZE + xy[:, 0]
        xyz = origin + z[pixels, None] * dirs[pixels]
        image = foreground(rgb, mask)
        small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        for angle in range(0, 360, 15):
            matrix = cv2.getRotationMatrix2D((32, 32), angle, 1)
            rotated = cv2.warpAffine(small, matrix, (64, 64))
            crop = crop_transform(cv2.cvtColor(rotated, cv2.COLOR_RGB2GRAY)) * (32 / SIZE)
            features.append(descriptor(cv2.warpAffine(rotated, crop, (32, 32))))
            candidates.append((len(templates), angle))
        templates.append((image, mask, xy, xyz))
    if not features:
        raise ValueError("No usable Point2Pose mesh views")
    scores = np.stack(features) @ np.stack([descriptor(x) for x in examples]).T
    ids, angles = np.array(candidates).T
    for step in range(16):
        j = scores[:, step % len(examples)].argmax()
        idx, angle = candidates[j]
        scores[(ids == idx) & (abs((angles - angle + 180) % 360 - 180) < 45)] = -np.inf
        image, mask, xy, xyz = templates[idx]
        rotate = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, 1)
        rotated = cv2.warpAffine(mask.astype(np.uint8), rotate, (SIZE, SIZE))
        affine = crop_transform(rotated) @ np.vstack((rotate, [0, 0, 1]))
        yield cv2.warpAffine(image, affine, (SIZE, SIZE)), xy @ affine[:, :2].T + affine[:, 2], xyz


@torch.no_grad()
def build_map(mesh, tracker, examples):
    """Map Point2Pose query IDs to first ray hits, preserving the original OBJ origin."""
    if not examples:
        raise ValueError("Point2Pose needs a visible object mask")
    points = []
    for image, xy, xyz in ranked_views(mesh, examples):
        # Each query lives in a separate one-frame clip. Leave the causal state
        # at its initial value until the actual video starts.
        ids = tracker.add_query_points(SimpleNamespace(id=0, rgb=image), xy)
        if not np.array_equal(ids, np.arange(len(points), len(points) + len(xy))):
            raise ValueError("Point2Pose query IDs do not match the canonical map")
        points.extend(xyz)
    if len(points) < 8:
        raise ValueError("Insufficient rendered object surface for Point2Pose")
    return np.array(points)


def crop_transform(mask):
    """Full-resolution XY to a padded object crop, including objects at image edges."""
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    side = max(32, 1.55 * max(w, h))
    s = SIZE / side
    return np.array([[s, 0, SIZE / 2 - (x + w / 2) * s], [0, s, SIZE / 2 - (y + h / 2) * s]])


@torch.no_grad()
def correspondences(tracker, points, index, rgb, visible, transform):
    crop = cv2.warpAffine(foreground(rgb, visible), transform, (SIZE, SIZE))
    xy, uncertainty, seen = tracker.track_once(SimpleNamespace(id=index, rgb=crop))
    xy = (xy - transform[:, 2]) / transform[0, 0]
    h, w = visible.shape
    ok = (
        seen.ravel()
        & (uncertainty.ravel() < 0.4)
        & np.isfinite(xy).all(1)
        & (xy >= 0).all(1)
        & (xy < [w - 0.5, h - 0.5]).all(1)
    )
    x, y = xy[ok].round().astype(int).T
    inside = visible[y, x]
    return points[ok][inside], xy[ok][inside]
