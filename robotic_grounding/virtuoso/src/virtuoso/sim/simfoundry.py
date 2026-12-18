# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Load a self-contained, robot-frame SimFoundry collision archive into Newton."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np


def add_fixed_scene(builder, path: Path, default_mu: float) -> None:
    """Register each convex piece separately before replicating the environment."""
    import newton

    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta.get("version") != 1 or not meta.get("parts"):
            raise ValueError(f"invalid SimFoundry collision archive: {path}")
        base = dataclasses.replace(
            builder.default_shape_cfg,
            density=0.0,
            mu=default_mu,
            has_shape_collision=True,
        )
        if meta["plane"] is not None:
            plane = np.asarray(meta["plane"], dtype=float)
            if (
                plane.shape != (4,)
                or not np.isfinite(plane).all()
                or not np.isclose(np.linalg.norm(plane[:3]), 1.0)
            ):
                raise ValueError("invalid SimFoundry support plane")
            builder.add_shape_plane(plane=tuple(plane), width=0.0, length=0.0, body=-1, cfg=base)
        for i, part in enumerate(meta["parts"]):
            verts, faces = data[f"v{i}"], data[f"f{i}"]
            if (
                verts.dtype != np.float32
                or verts.ndim != 2
                or verts.shape[1] != 3
                or len(verts) < 4
                or not np.isfinite(verts).all()
                or faces.dtype != np.int32
                or faces.ndim != 2
                or faces.shape[1] != 3
                or len(faces) < 4
                or faces.min() < 0
                or faces.max() >= len(verts)
            ):
                raise ValueError(f"invalid SimFoundry convex piece {i}")
            mu = default_mu if part["friction"] is None else float(part["friction"])
            if not np.isfinite(mu) or mu < 0:
                raise ValueError(f"invalid friction for piece {i}")
            mesh = newton.Mesh(verts, faces.reshape(-1), compute_inertia=False)
            builder.add_shape_mesh(body=-1, mesh=mesh, cfg=dataclasses.replace(base, mu=mu))
