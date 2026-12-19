# SPDX-License-Identifier: Apache-2.0
"""Metric geometry. Row points, column SE(3), OpenCV cameras and radians."""

from __future__ import annotations

import igl
import numpy as np
import torch
import torch.nn.functional as F
import trimesh


def array(x):
    return x.detach().cpu().numpy()


def rotation(v):
    """Differentiable Rodrigues map, including at the zero residual."""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)
    a = v.norm(dim=-1)[..., None, None] / torch.pi
    return (
        torch.eye(3, device=v.device, dtype=v.dtype)
        + torch.sinc(a) * k
        + 0.5 * torch.sinc(a / 2).square() * (k @ k)
    )


def apply(points, rot, trans):
    return points @ rot.transpose(-1, -2) + trans[..., None, :]


def vertex_normals(vertices, faces):
    tri = vertices[..., faces, :]
    n = torch.linalg.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :])
    result = torch.zeros_like(vertices)
    for i in range(3):
        result.index_add_(-2, faces[:, i], n)
    return F.normalize(result, dim=-1)


class Mano:
    """Shape-fixed differentiable LBS in wrist coordinates.

    V2D stores both sides in MANO_RIGHT parameter space. Mirror *after* LBS
    and conjugate root rotations so the solver always sees physical poses.
    """

    def __init__(self, model, betas, side, device):
        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        self.mirror = tensor([-1 if side == "left" else 1, 1, 1])
        self.axis_sign = self.mirror * self.mirror[0]
        self.shape = tensor(model["v_template"]) + tensor(model["shapedirs"]) @ tensor(betas)
        self.joints = tensor(model["J_regressor"]) @ self.shape
        self.pivot = self.joints[0] * self.mirror
        self.parents = model["parents"].tolist()
        self.correctives = tensor(model["posedirs"]).reshape(-1, 135)
        self.weights = tensor(model["weights"])
        self.regions = np.argmax(model["weights"], axis=1)
        faces = np.asarray(model["faces"], dtype=np.int64)
        self.faces = torch.as_tensor(
            faces[:, [0, 2, 1]] if side == "left" else faces, device=device
        )
        self.closed = close_wrist(array(self.faces))
        self.count = len(self.shape)

    def __call__(self, pose):
        # The global wrist rotation is applied separately, about J0.
        r = rotation(pose)
        eye = torch.eye(3, device=pose.device).expand(len(pose), 3, 3)
        verts = self.shape + ((r - eye[:, None]).flatten(1) @ self.correctives.T).view(
            len(pose), -1, 3
        )
        rots, joints = [eye], [torch.zeros_like(pose[:, 0])]
        for i in range(1, 16):
            p = self.parents[i]
            rots.append(rots[p] @ r[:, i - 1])
            joints.append(joints[p] + rots[p] @ (self.joints[i] - self.joints[p]))
        rots = torch.stack(rots, 1)
        offsets = torch.stack(joints, 1) - (rots @ self.joints[..., None]).squeeze(-1)
        skin = (self.weights @ rots.flatten(2)).view(len(pose), -1, 3, 3)
        return ((skin @ verts[..., None]).squeeze(-1) + self.weights @ offsets) * self.mirror


def close_wrist(faces):
    """Cap the MANO wrist for inside tests only. No change to vertex IDs."""
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    _, ids, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    boundary = edges[counts[ids.ravel()] == 1]
    if not len(boundary):
        return faces
    root = boundary[0, 0]
    cap = [[b, a, root] for a, b in boundary if root not in (a, b)]
    return np.vstack((faces, cap))


class Surface:
    """Reusable exact closest-triangle and all-hit acceleration structure."""

    def __init__(self, vertices, faces):
        self.v = np.ascontiguousarray(vertices, dtype=np.float64)
        self.f = np.ascontiguousarray(faces, dtype=np.int64)
        if not len(self.f) or not np.isfinite(self.v).all():
            raise ValueError("Expected a nonempty finite triangle mesh")
        tri = self.v[self.f]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.area = np.linalg.norm(normal, axis=-1)
        self.n = normal / self.area[:, None].clip(1e-15)
        self.tree = igl.AABB()
        self.tree.init(self.v, self.f)
        self._ray_tree = None
        self._v_ray = None
        self._ray_scale = 1.0

    def _ensure_ray_tree(self):
        if self._ray_tree is None:
            pos = self.area[self.area > 0]
            med = float(np.median(pos)) if len(pos) else 1.0
            # libigl's Moller-Trumbore ray-triangle kernel rejects |det| < 1e-6.
            # Dense high-res meshes (e.g. GenIA 600k+ faces at ~15 cm scale) have
            # sub-millimeter triangles with ||e1 x e2|| ~ 1e-7 < 1e-6, causing all
            # rays to miss unless vertices and origins are scaled before raycasting.
            if med < 1e-2:
                self._ray_scale = float(np.clip(1.0 / np.sqrt(max(med, 1e-24)), 1.0, 1e5))
                self._v_ray = np.ascontiguousarray(self.v * self._ray_scale, dtype=np.float64)
                tree = igl.AABB()
                tree.init(self._v_ray, self.f)
                self._ray_tree = tree
            else:
                self._ray_scale = 1.0
                self._v_ray = self.v
                self._ray_tree = self.tree
        return self._ray_tree, self._v_ray, self._ray_scale

    def ray_first(self, origins, directions):
        """Scale-invariant first ray-triangle hit (faces, t, uv)."""
        tree, v_ray, scale = self._ensure_ray_tree()
        orig = np.ascontiguousarray(origins, dtype=np.float64)
        dirs = np.ascontiguousarray(directions, dtype=np.float64)
        if scale != 1.0:
            orig = np.ascontiguousarray(orig * scale, dtype=np.float64)
        faces, z, uv = tree.intersect_ray_first(v_ray, self.f, orig, dirs)
        if scale != 1.0:
            z = z / scale
        return faces, z, uv

    @classmethod
    def from_obj(cls, path):
        mesh = trimesh.load(path, force="mesh", skip_materials=True, process=True)
        mesh.update_faces(mesh.nondegenerate_faces())
        # Only use signed volume to flip orientation on watertight meshes;
        # open surfaces have origin-dependent signed volume and could invert outward normals.
        if not mesh.is_winding_consistent or (mesh.is_watertight and mesh.volume < 0):
            mesh.fix_normals()
        return cls(mesh.vertices, mesh.faces)

    def samples(self, count=1024):
        # Fixed area-stratified samples, independent of UV seams / tessellation.
        cdf = self.area.cumsum()
        ids = np.searchsorted(cdf, (np.arange(count) + 0.5) * cdf[-1] / count)
        w = np.random.default_rng(0).dirichlet(np.ones(3), count)
        return (self.v[self.f[ids]] * w[:, :, None]).sum(1)

    def nearest(self, points):
        p = np.ascontiguousarray(points.reshape(-1, 3), dtype=np.float64)
        if not np.isfinite(p).all():
            raise FloatingPointError("Invalid surface query coordinates")
        shape = points.shape[:-1]
        # Prefer exact angle-weighted pseudonormal signed distance (libigl) so
        # exterior points near sharp convex/concave edges never flip sign.
        signed_distance_fn = getattr(igl, "signed_distance", None)
        if signed_distance_fn is not None:
            try:
                sd_type = getattr(
                    igl,
                    "SIGNED_DISTANCE_TYPE_PSEUDONORMAL",
                    0,
                )
                sd, face, xyz, n_pseudo = signed_distance_fn(
                    p, self.v, self.f, return_normals=True, sign_type=sd_type
                )
                n_out = self.n[face]
                return (
                    np.asarray(sd, dtype=np.float64).reshape(shape),
                    np.asarray(xyz, dtype=np.float64).reshape(points.shape),
                    np.asarray(n_out, dtype=np.float64).reshape(points.shape),
                    np.asarray(face, dtype=np.int64).reshape(shape),
                )
            except TypeError:
                try:
                    sd, face, xyz, _ = signed_distance_fn(p, self.v, self.f)
                    n_out = self.n[face]
                    return (
                        np.asarray(sd, dtype=np.float64).reshape(shape),
                        np.asarray(xyz, dtype=np.float64).reshape(points.shape),
                        np.asarray(n_out, dtype=np.float64).reshape(points.shape),
                        np.asarray(face, dtype=np.int64).reshape(shape),
                    )
                except Exception:
                    pass
            except Exception:
                pass

        dsq, face, xyz = self.tree.squared_distance(self.v, self.f, p)
        n = self.n[face]
        # Fallback: use libigl fast_winding_number if available for robust sign.
        fwn = getattr(igl, "fast_winding_number_for_meshes", None) or getattr(
            igl, "fast_winding_number", None
        )
        if fwn is not None:
            try:
                w = np.asarray(fwn(self.v, self.f, p), dtype=np.float64).reshape(-1)
                sign = np.where(w > 0.5, -1.0, 1.0)
            except Exception:
                sign = np.where(((p - xyz) * n).sum(-1) < 0, -1.0, 1.0)
        else:
            sign = np.where(((p - xyz) * n).sum(-1) < 0, -1.0, 1.0)
        return (
            (np.sqrt(dsq) * sign).reshape(shape),
            xyz.reshape(points.shape),
            n.reshape(points.shape),
            face.reshape(shape),
        )

    def intersections(self, origin, points):
        """Return all distinct positive hits sorted by depth, including backfaces."""
        tree, v_ray, scale = self._ensure_ray_tree()
        directions = points - origin
        lengths = np.linalg.norm(directions, axis=-1)
        directions /= lengths[:, None].clip(1e-12)
        orig = np.broadcast_to(origin, points.shape).copy().astype(float)
        if scale != 1.0:
            orig *= scale
        hits = tree.intersect_ray(
            v_ray,
            self.f,
            orig,
            directions.astype(float),
        )
        for i, row in enumerate(hits):
            previous = 0.0
            rank = 0
            for face, raw_distance, *_ in sorted(row, key=lambda h: h[1]):
                distance = raw_distance / scale
                if distance - previous <= 1e-6:
                    continue  # shared edge
                yield (
                    i,
                    rank,
                    distance - lengths[i],
                    origin + directions[i] * distance,
                    self.n[face],
                )
                rank += 1
                previous = distance


def reverse_associations(hands, faces, samples):
    """Closest point on each *closed* hand as differentiable barycentrics."""
    ids, weights, signs = [], [], []
    for h, p in zip(hands, samples):
        d, xyz, _, face = Surface(h, faces).nearest(p)
        idx = faces[face]
        ids.append(idx)
        weights.append(trimesh.triangles.points_to_barycentric(h[idx], xyz))
        signs.append(np.where(d < 0, -1, 1))
    return np.stack(ids), np.nan_to_num(np.stack(weights)), np.stack(signs)
