# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Object collision proxies and surface projection for retargeting.

Reusable, dependency-light (NumPy + trimesh only) helpers to keep retargeted hand
keypoints out of the manipulated object. The monocular MANO reconstruction often
penetrates the object collider; feeding those penetrating keypoints to IK produces a
reference the sim contact solver fights. ``ObbSurfaceProjector``,
``SdfSurfaceProjector``, and ``ConvexDecompSurfaceProjector`` push penetrating
keypoints back onto the object surface before IK, optionally preserving hand shape by
moving whole fingers (or the whole hand) rigidly.

Three geometry backends are supported via :func:`make_object_projector`:
- ``"obb"``: minimum-volume oriented bounding box per object body (exact for boxes).
- ``"sdf"``: triangle-mesh signed distance using exact solid-angle generalized winding
  numbers (handles concave/non-convex meshes and tolerates small holes).
- ``"coacd"``: CoACD convex decomposition into watertight convex hulls (requires the
  optional ``coacd`` package).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import trimesh

from robotic_grounding.retarget.params import MANO_JOINTS_ORDER


def _mano_finger_groups() -> list[list[int]]:
    """Group the 21 MANO joint indices into [wrist] + one list per finger.

    Derived from :data:`MANO_JOINTS_ORDER` (``params.py``) by stripping the trailing
    joint number, so the grouping stays in sync with the canonical joint order rather
    than being hardcoded. Yields ``[[0], [1,2,3,4], ...]`` (wrist, thumb, index,
    middle, ring, pinky) for the standard 21-joint layout.
    """
    wrist: list[int] = []
    fingers: dict[str, list[int]] = {}
    for idx, name in enumerate(MANO_JOINTS_ORDER):
        if name == "wrist":
            wrist.append(idx)
            continue
        finger = name.rstrip("0123456789")
        fingers.setdefault(finger, []).append(idx)
    return [wrist, *fingers.values()]


#: ``[[0], [1,2,3,4], [5,6,7,8], [9,10,11,12], [13,14,15,16], [17,18,19,20]]``
#: (wrist, thumb, index, middle, ring, pinky) — derived from ``MANO_JOINTS_ORDER``.
MANO21_FINGER_GROUPS: list[list[int]] = _mano_finger_groups()


def quat_wxyz_to_matrix(wxyz: np.ndarray) -> np.ndarray:
    """Convert a ``wxyz`` quaternion to a rotation matrix.

    Args:
        wxyz: Quaternion(s) with shape ``(..., 4)`` in ``(w, x, y, z)`` order.

    Returns:
        Rotation matrix/matrices with shape ``(..., 3, 3)``.
    """
    q = np.asarray(wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def resolve_groups(granularity: str, num_points: int) -> list[list[int]]:
    """Resolve a granularity string to index groups over ``num_points`` points.

    Args:
        granularity: ``"hand"`` (one rigid group), ``"finger"`` (per-finger rigid,
            requires 21 MANO joints), or ``"joint"`` (each point independent).
        num_points: Number of keypoints being projected.

    Returns:
        A list of index lists partitioning ``range(num_points)``.
    """
    if granularity == "hand":
        return [list(range(num_points))]
    if granularity == "joint":
        return [[i] for i in range(num_points)]
    if granularity == "finger":
        if num_points != len(MANO_JOINTS_ORDER):
            raise ValueError(
                f"finger granularity expects {len(MANO_JOINTS_ORDER)} MANO joints, "
                f"got {num_points}"
            )
        return MANO21_FINGER_GROUPS
    raise ValueError(f"unknown granularity {granularity!r}")


@dataclass(frozen=True)
class OrientedBox:
    """An oriented bounding box in an object's canonical (local) frame.

    Attributes:
        center: Box center in the local frame, shape ``(3,)``.
        axes: Orthonormal box axes as columns, shape ``(3, 3)``.
        half_extents: Half-extents along each axis, shape ``(3,)``.
    """

    center: np.ndarray
    axes: np.ndarray
    half_extents: np.ndarray

    @classmethod
    def from_points(cls, verts: np.ndarray) -> "OrientedBox":
        """Fit a minimum-volume oriented bounding box to a point cloud.

        Uses rotating calipers on the convex hull
        (:func:`trimesh.bounds.oriented_bounds`) rather than PCA. PCA axes are
        pulled toward dense vertex clusters — a box's end-caps outweigh its faces
        in the covariance — so for a thin, tilted slab PCA can miss the thin
        dimension entirely (on ``wood_box`` PCA reports a ~33 cm minimum side while
        the true thickness is ~13 cm, inflating penetration/offset estimates). The
        min-volume box recovers the real slab. Falls back to PCA on degenerate
        inputs (e.g. coplanar points where the hull is not 3D).
        """
        v = np.asarray(verts, dtype=np.float64)
        try:
            to_origin, extents = trimesh.bounds.oriented_bounds(v)
            from_origin = np.linalg.inv(to_origin)
            return cls(
                center=from_origin[:3, 3],
                axes=from_origin[:3, :3],  # columns = box axes in the input frame
                half_extents=np.asarray(extents, dtype=np.float64) / 2.0,
            )
        except Exception:
            c0 = v.mean(axis=0)
            vc = v - c0
            _evals, evecs = np.linalg.eigh(vc.T @ vc)  # columns are axes
            proj = vc @ evecs
            lo, hi = proj.min(axis=0), proj.max(axis=0)
            center = c0 + evecs @ ((lo + hi) / 2.0)
            half_extents = (hi - lo) / 2.0
            return cls(center=center, axes=evecs, half_extents=half_extents)

    def to_box_coords(self, pts_local: np.ndarray) -> np.ndarray:
        """Express local-frame points in box-axis coordinates: ``axes.T @ (p - center)``."""
        return (np.asarray(pts_local, dtype=np.float64) - self.center) @ self.axes

    def signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        """Per-point signed distance (m) to the box surface: >0 outside, <0 inside.

        Args:
            pts_local: Points in the box's local frame, shape ``(N, 3)``.

        Returns:
            Signed distance per point, shape ``(N,)``.
        """
        q = np.abs(self.to_box_coords(pts_local)) - self.half_extents
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(q.max(axis=1), 0.0)
        return outside + inside

    def closest_surface_point(self, pts_local: np.ndarray) -> np.ndarray:
        """Closest point ON the box surface per query point (local frame).

        Outside points clamp to the box; inside points snap to the nearest face.

        Args:
            pts_local: Points in the box's local frame, shape ``(N, 3)``.

        Returns:
            Surface points in the local frame, shape ``(N, 3)``.
        """
        b = self.to_box_coords(pts_local)
        c = np.clip(b, -self.half_extents, self.half_extents)
        inside = np.all(np.abs(b) < self.half_extents, axis=1)
        if inside.any():
            bi = b[inside]
            ci = c[inside]
            nearest_axis = (self.half_extents - np.abs(bi)).argmin(axis=1)
            rows = np.arange(len(bi))
            signs = np.where(bi[rows, nearest_axis] >= 0.0, 1.0, -1.0)
            ci[rows, nearest_axis] = signs * self.half_extents[nearest_axis]
            c[inside] = ci
        return self.center + c @ self.axes.T

    def penetration_depth(self, pts_local: np.ndarray) -> np.ndarray:
        """Per-point penetration depth (m): distance below the nearest face, else 0.

        Args:
            pts_local: Points in the box's local frame, shape ``(N, 3)``.

        Returns:
            Depth per point, shape ``(N,)``; ``0`` for points outside the box.
        """
        b = np.abs(self.to_box_coords(pts_local))
        inside = np.all(b < self.half_extents, axis=1)
        nearest_face = (self.half_extents - b).min(axis=1)
        return np.where(inside, nearest_face, 0.0)

    def push_out(
        self, pts_local: np.ndarray, margin: float, groups: list[list[int]]
    ) -> np.ndarray:
        """Rigidly push penetrating point-groups out to ``half_extent + margin``.

        For each group with at least one interior point, the group is translated (as a
        rigid unit, preserving intra-group geometry) along the *deepest* member's
        nearest-face normal by ``depth + margin``. Iterated up to 3x so a group whose
        points straddle two faces (e.g. a finger near a box edge) is fully cleared.
        Points/groups already outside are left untouched.

        Args:
            pts_local: Points in the box's local frame, shape ``(N, 3)``.
            margin: Extra clearance (m) added beyond the face.
            groups: Index lists; each is moved rigidly.

        Returns:
            Projected points, shape ``(N, 3)``.
        """
        out = np.array(pts_local, dtype=np.float64, copy=True)
        for _ in range(3):
            b = self.to_box_coords(out)
            absb = np.abs(b)
            slack = self.half_extents - absb  # dist to each face (neg => outside)
            inside = np.all(absb < self.half_extents, axis=1)
            if not inside.any():
                break
            moved = False
            for grp in groups:
                members = [i for i in grp if inside[i]]
                if not members:
                    continue
                face_slack = slack[members].min(axis=1)  # nearest-face dist per member
                deep = members[int(np.argmax(face_slack))]  # largest => deepest inside
                axis = int(np.argmin(slack[deep]))  # nearest face of the deepest point
                sign = 1.0 if b[deep, axis] >= 0 else -1.0
                shift = sign * (slack[deep, axis] + margin) * self.axes[:, axis]
                out[grp] += shift  # rigid: same shift for every member of the group
                moved = True
            if not moved:
                break
        return out


class SurfaceProjector(Protocol):
    """Pushes world-frame keypoints out of one or more posed object bodies."""

    def project_out(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
        margin: float,
        granularity: str = "finger",
    ) -> np.ndarray:
        """Return ``points_world`` with penetrating points pushed onto the surface."""
        ...

    def penetration(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
    ) -> np.ndarray:
        """Return per-point penetration depth (m), max over bodies."""


class ObbSurfaceProjector:
    """:class:`SurfaceProjector` backed by one :class:`OrientedBox` per object body."""

    def __init__(self, boxes: list[OrientedBox]) -> None:
        """Wrap one oriented box per object body, in body order."""
        self.boxes = boxes

    def _pose(
        self, obj_positions: np.ndarray, obj_wxyzs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalize and validate per-body poses against the box list."""
        pos = np.asarray(obj_positions, dtype=np.float64).reshape(-1, 3)
        wxyz = np.asarray(obj_wxyzs, dtype=np.float64).reshape(-1, 4)
        if not (len(pos) == len(wxyz) == len(self.boxes)):
            raise ValueError(
                f"pose count mismatch: {len(pos)} positions, {len(wxyz)} quats, "
                f"{len(self.boxes)} boxes"
            )
        return pos, wxyz

    def project_out(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
        margin: float,
        granularity: str = "finger",
    ) -> np.ndarray:
        """Push penetrating points out to the box surface, one body at a time."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        groups = resolve_groups(granularity, len(pts))
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        for box, p, q in zip(self.boxes, pos, wxyz, strict=True):
            r = quat_wxyz_to_matrix(q)  # (3,3)
            local = (pts - p) @ r  # world -> body-local (r.T @ x via right-mul)
            local = box.push_out(local, margin, groups)
            pts = local @ r.T + p  # body-local -> world
        return pts

    def penetration(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
    ) -> np.ndarray:
        """Return per-point penetration depth in metres, max over bodies."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        depth = np.zeros(len(pts))
        for box, p, q in zip(self.boxes, pos, wxyz, strict=True):
            r = quat_wxyz_to_matrix(q)
            local = (pts - p) @ r
            depth = np.maximum(depth, box.penetration_depth(local))
        return depth

    def signed_distance(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
    ) -> np.ndarray:
        """Per-point, per-body signed surface distance (m): >0 outside, <0 inside.

        Returns:
            Signed distances, shape ``(N, num_bodies)``.
        """
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        out = np.empty((len(pts), len(self.boxes)))
        for body_idx, (box, p, q) in enumerate(zip(self.boxes, pos, wxyz, strict=True)):
            r = quat_wxyz_to_matrix(q)
            out[:, body_idx] = box.signed_distance((pts - p) @ r)
        return out

    def closest_surface_points(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
        body_idx: int,
    ) -> np.ndarray:
        """Closest points ON one body's surface, world frame. Shape ``(N, 3)``."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        box, p, q = self.boxes[body_idx], pos[body_idx], wxyz[body_idx]
        r = quat_wxyz_to_matrix(q)
        local = box.closest_surface_point((pts - p) @ r)
        return local @ r.T + p


def _load_mesh(mesh_path: str, vertex_scale: float) -> trimesh.Trimesh:
    """Load a mesh as a single scaled :class:`trimesh.Trimesh`."""
    mesh = trimesh.load(mesh_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"failed to load triangle mesh for projector: {mesh_path!r}")
    mesh = mesh.copy()
    if float(vertex_scale) != 1.0:
        mesh.apply_scale(float(vertex_scale))
    return mesh


def _load_mesh_vertices(mesh_path: str, vertex_scale: float) -> np.ndarray:
    """Load a mesh and return scaled vertices, mirroring the retarget's trimesh use."""
    mesh = trimesh.load(mesh_path)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    return np.asarray(mesh.vertices, dtype=np.float64) * float(vertex_scale)


def _generalized_winding_number(
    triangles: np.ndarray,
    points: np.ndarray,
    *,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute exact 3D generalized winding number per query point (Jacobson et al. 2013).

    Pure NumPy (no ``rtree`` / ray-tracer dependency). Returns ~1.0 inside a
    positively-oriented closed mesh, ~0.0 outside, and degrades smoothly across small
    reconstruction holes.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    num_pts = len(pts)
    if num_pts == 0 or len(triangles) == 0:
        return np.zeros(num_pts, dtype=np.float64)

    v0 = triangles[:, 0, :]  # (F, 3)
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]
    out = np.empty(num_pts, dtype=np.float64)

    for start in range(0, num_pts, chunk_size):
        p = pts[start : start + chunk_size]  # (C, 3)
        a = v0[None, :, :] - p[:, None, :]  # (C, F, 3)
        b = v1[None, :, :] - p[:, None, :]
        c = v2[None, :, :] - p[:, None, :]

        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)

        # det([a, b, c]) = a . (b x c)
        num = np.einsum("cfi,cfi->cf", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("cfi,cfi->cf", a, b) * lc
            + np.einsum("cfi,cfi->cf", b, c) * la
            + np.einsum("cfi,cfi->cf", c, a) * lb
        )
        # Solid angle omega = 2 * atan2(num, den); winding number = sum(omega) / (4*pi)
        out[start : start + chunk_size] = np.arctan2(num, den).sum(axis=1) / (
            2.0 * np.pi
        )
    return out


def _closest_mesh_points(
    mesh: trimesh.Trimesh, pts_local: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Query closest surface points, unsigned distances, and triangle IDs.

    Uses ``rtree``-accelerated ``trimesh.proximity.closest_point`` when available and
    transparently falls back to ``closest_point_naive`` otherwise.
    """
    pts = np.asarray(pts_local, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    try:
        closest, dist, tri_ids = trimesh.proximity.closest_point(mesh, pts)
    except (ImportError, ModuleNotFoundError):
        closest, dist, tri_ids = trimesh.proximity.closest_point_naive(mesh, pts)
    return (
        np.asarray(closest, dtype=np.float64),
        np.asarray(dist, dtype=np.float64),
        np.asarray(tri_ids, dtype=np.int64),
    )


class TriangleMeshSdf:
    """Non-convex triangle-mesh signed-distance proxy in an object's local frame.

    Sign convention matches :class:`OrientedBox`: **> 0 outside, < 0 inside**.
    Uses exact generalized winding numbers so concave objects (mugs, bowls, handles)
    and slightly open reconstructed meshes work accurately without requiring ``rtree``.
    """

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        *,
        winding_threshold: float = 0.5,
        push_iterations: int = 4,
    ) -> None:
        """Initialize the mesh SDF proxy from a non-empty triangle mesh."""
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError("TriangleMeshSdf requires a non-empty Trimesh")
        self.mesh = mesh
        self.winding_threshold = float(winding_threshold)
        self.push_iterations = int(push_iterations)
        self._triangles = np.asarray(mesh.triangles, dtype=np.float64)
        self._face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
        self._aabb_min = np.asarray(mesh.bounds[0], dtype=np.float64)
        self._aabb_max = np.asarray(mesh.bounds[1], dtype=np.float64)
        # Ensure outward winding sign if mesh has inverted orientation (negative volume).
        self._winding_sign = (
            -1.0 if (mesh.is_watertight and float(mesh.volume) < 0.0) else 1.0
        )

    def _is_inside(self, pts_local: np.ndarray) -> np.ndarray:
        """Return boolean mask of points inside the mesh (with fast AABB pre-filter)."""
        pts = np.asarray(pts_local, dtype=np.float64).reshape(-1, 3)
        in_aabb = np.all(
            (pts >= self._aabb_min - 1e-9) & (pts <= self._aabb_max + 1e-9), axis=1
        )
        inside = np.zeros(len(pts), dtype=bool)
        if not in_aabb.any():
            return inside
        wn = (
            self._winding_sign
            * _generalized_winding_number(self._triangles, pts[in_aabb])
        )
        inside[in_aabb] = wn >= self.winding_threshold
        return inside

    def signed_distance(self, pts_local: np.ndarray) -> np.ndarray:
        """Per-point signed distance (m) to the mesh surface: >0 outside, <0 inside."""
        pts = np.asarray(pts_local, dtype=np.float64).reshape(-1, 3)
        _, dist, _ = _closest_mesh_points(self.mesh, pts)
        inside = self._is_inside(pts)
        return np.where(inside, -dist, dist)

    def closest_surface_point(self, pts_local: np.ndarray) -> np.ndarray:
        """Closest point ON the mesh surface per query point (local frame)."""
        closest, _, _ = _closest_mesh_points(self.mesh, pts_local)
        return closest

    def penetration_depth(self, pts_local: np.ndarray) -> np.ndarray:
        """Per-point penetration depth (m): positive inside the mesh, else 0."""
        return np.maximum(-self.signed_distance(pts_local), 0.0)

    def push_out(
        self, pts_local: np.ndarray, margin: float, groups: list[list[int]]
    ) -> np.ndarray:
        """Rigidly push penetrating point-groups out to ``surface + margin``.

        For each group with at least one interior point, translates the group rigidly
        along the unit vector from the deepest interior member to its nearest surface
        point (falling back to the outward triangle normal when on-surface) by
        ``depth + margin``. Iterated up to ``push_iterations`` times to clear corners
        and concavities cleanly.
        """
        out = np.array(pts_local, dtype=np.float64, copy=True).reshape(-1, 3)
        for _ in range(self.push_iterations):
            inside = self._is_inside(out)
            if not inside.any():
                break
            closest, dist, tri_ids = _closest_mesh_points(self.mesh, out)
            moved = False
            for grp in groups:
                members = [i for i in grp if inside[i]]
                if not members:
                    continue
                deep = members[int(np.argmax(dist[members]))]
                depth = float(dist[deep])
                vec = closest[deep] - out[deep]
                norm = float(np.linalg.norm(vec))
                if norm > 1e-9:
                    direction = vec / norm
                else:
                    direction = self._winding_sign * self._face_normals[tri_ids[deep]]
                    dnorm = float(np.linalg.norm(direction))
                    direction = direction / dnorm if dnorm > 1e-9 else np.array([0.0, 0.0, 1.0])
                out[grp] += (depth + margin) * direction
                moved = True
            if not moved:
                break
        return out


class SdfSurfaceProjector:
    """:class:`SurfaceProjector` backed by one :class:`TriangleMeshSdf` per object body."""

    def __init__(self, sdfs: list[TriangleMeshSdf]) -> None:
        """Wrap one triangle-mesh SDF per object body, in body order."""
        self.sdfs = sdfs

    def _pose(
        self, obj_positions: np.ndarray, obj_wxyzs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(obj_positions, dtype=np.float64).reshape(-1, 3)
        wxyz = np.asarray(obj_wxyzs, dtype=np.float64).reshape(-1, 4)
        if not (len(pos) == len(wxyz) == len(self.sdfs)):
            raise ValueError(
                f"pose count mismatch: {len(pos)} positions, {len(wxyz)} quats, "
                f"{len(self.sdfs)} meshes"
            )
        return pos, wxyz

    def project_out(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
        margin: float,
        granularity: str = "finger",
    ) -> np.ndarray:
        """Push penetrating points out to each body's triangle-mesh surface."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        groups = resolve_groups(granularity, len(pts))
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        for sdf, p, q in zip(self.sdfs, pos, wxyz, strict=True):
            r = quat_wxyz_to_matrix(q)
            local = (pts - p) @ r
            local = sdf.push_out(local, margin, groups)
            pts = local @ r.T + p
        return pts

    def penetration(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
    ) -> np.ndarray:
        """Return per-point penetration depth in metres, max over bodies."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        depth = np.zeros(len(pts), dtype=np.float64)
        for sdf, p, q in zip(self.sdfs, pos, wxyz, strict=True):
            r = quat_wxyz_to_matrix(q)
            local = (pts - p) @ r
            depth = np.maximum(depth, sdf.penetration_depth(local))
        return depth

    def signed_distance(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
    ) -> np.ndarray:
        """Per-point, per-body signed surface distance (m): >0 outside, <0 inside."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        out = np.empty((len(pts), len(self.sdfs)), dtype=np.float64)
        for body_idx, (sdf, p, q) in enumerate(zip(self.sdfs, pos, wxyz, strict=True)):
            r = quat_wxyz_to_matrix(q)
            out[:, body_idx] = sdf.signed_distance((pts - p) @ r)
        return out

    def closest_surface_points(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
        body_idx: int,
    ) -> np.ndarray:
        """Closest points ON one body's mesh surface, world frame. Shape ``(N, 3)``."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        sdf, p, q = self.sdfs[body_idx], pos[body_idx], wxyz[body_idx]
        r = quat_wxyz_to_matrix(q)
        local = sdf.closest_surface_point((pts - p) @ r)
        return local @ r.T + p


class ConvexDecompSurfaceProjector:
    """:class:`SurfaceProjector` backed by CoACD convex-hull decompositions per body.

    Decomposing a noisy or open reconstructed mesh into watertight convex hulls gives
    exact half-space collision resolution for non-convex objects (mugs, handles, tools)
    without requiring the input mesh to be watertight.
    """

    def __init__(self, body_hulls: list[list[TriangleMeshSdf]]) -> None:
        """Wrap per-body lists of convex-hull SDFs, in body order."""
        self.body_hulls = body_hulls

    def _pose(
        self, obj_positions: np.ndarray, obj_wxyzs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(obj_positions, dtype=np.float64).reshape(-1, 3)
        wxyz = np.asarray(obj_wxyzs, dtype=np.float64).reshape(-1, 4)
        if not (len(pos) == len(wxyz) == len(self.body_hulls)):
            raise ValueError(
                f"pose count mismatch: {len(pos)} positions, {len(wxyz)} quats, "
                f"{len(self.body_hulls)} bodies"
            )
        return pos, wxyz

    def project_out(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
        margin: float,
        granularity: str = "finger",
    ) -> np.ndarray:
        """Push penetrating points out of every convex hull of every object body."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        groups = resolve_groups(granularity, len(pts))
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        for hulls, p, q in zip(self.body_hulls, pos, wxyz, strict=True):
            r = quat_wxyz_to_matrix(q)
            local = (pts - p) @ r
            for _ in range(3):
                changed = False
                for hull in hulls:
                    before = local
                    local = hull.push_out(local, margin, groups)
                    if not np.allclose(local, before):
                        changed = True
                if not changed:
                    break
            pts = local @ r.T + p
        return pts

    def penetration(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
    ) -> np.ndarray:
        """Return per-point penetration depth in metres, max over hulls and bodies."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        depth = np.zeros(len(pts), dtype=np.float64)
        for hulls, p, q in zip(self.body_hulls, pos, wxyz, strict=True):
            r = quat_wxyz_to_matrix(q)
            local = (pts - p) @ r
            for hull in hulls:
                depth = np.maximum(depth, hull.penetration_depth(local))
        return depth

    def signed_distance(
        self,
        points_world: np.ndarray,
        obj_positions: np.ndarray,
        obj_wxyzs: np.ndarray,
    ) -> np.ndarray:
        """Per-point, per-body union SDF (min over hulls): >0 outside, <0 inside."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pos, wxyz = self._pose(obj_positions, obj_wxyzs)
        out = np.full((len(pts), len(self.body_hulls)), np.inf, dtype=np.float64)
        for body_idx, (hulls, p, q) in enumerate(
            zip(self.body_hulls, pos, wxyz, strict=True)
        ):
            r = quat_wxyz_to_matrix(q)
            local = (pts - p) @ r
            for hull in hulls:
                out[:, body_idx] = np.minimum(
                    out[:, body_idx], hull.signed_distance(local)
                )
        return out


def _decompose_mesh_coacd(
    mesh: trimesh.Trimesh,
    *,
    threshold: float = 0.05,
    max_convex_hull: int = 16,
) -> list[TriangleMeshSdf]:
    """Decompose a mesh into convex hulls via CoACD, falling back to its convex hull."""
    try:
        import coacd  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "method='coacd' requires the optional 'coacd' package; "
            "install coacd or use method='sdf'"
        ) from exc
    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int32),
        ),
        threshold=float(threshold),
        max_convex_hull=int(max_convex_hull),
    )
    hulls = [
        TriangleMeshSdf(trimesh.Trimesh(vertices=v, faces=f, process=False))
        for v, f in parts
        if len(f) > 0
    ]
    if not hulls:
        hulls = [TriangleMeshSdf(mesh.convex_hull)]
    return hulls


def make_object_projector(
    mesh_paths: list[str], vertex_scale: float = 1.0, method: str = "obb"
) -> SurfaceProjector:
    """Build a :class:`SurfaceProjector` from per-body object mesh paths.

    Args:
        mesh_paths: One mesh path per object body (as stored in ``object_mesh_paths``).
        vertex_scale: Scale applied to mesh vertices (use the dataset's
            ``mesh_vertex_scale``; e.g. handles ``_cm.obj`` centimetre meshes).
        method: Collision proxy type: ``"obb"`` (minimum-volume oriented box),
            ``"sdf"`` (exact non-convex triangle-mesh SDF via generalized winding
            numbers), or ``"coacd"`` (CoACD convex-hull decomposition).

    Returns:
        A projector with one proxy per body, in ``mesh_paths`` order.
    """
    for path in mesh_paths:
        if not path or not Path(path).exists():
            raise FileNotFoundError(f"object mesh not found for projector: {path!r}")

    if method == "obb":
        return ObbSurfaceProjector(
            [
                OrientedBox.from_points(_load_mesh_vertices(path, vertex_scale))
                for path in mesh_paths
            ]
        )
    if method == "sdf":
        return SdfSurfaceProjector(
            [TriangleMeshSdf(_load_mesh(path, vertex_scale)) for path in mesh_paths]
        )
    if method == "coacd":
        return ConvexDecompSurfaceProjector(
            [_decompose_mesh_coacd(_load_mesh(path, vertex_scale)) for path in mesh_paths]
        )
    raise ValueError(
        f"unknown projector method {method!r}; expected one of 'obb', 'sdf', 'coacd'"
    )
