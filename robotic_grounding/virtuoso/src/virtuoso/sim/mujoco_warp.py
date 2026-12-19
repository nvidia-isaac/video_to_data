# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Lightweight native MuJoCo-Warp simulation backend built directly on Newton SolverMuJoCo.

Zero dependency on ``flash_chord``. Loads Vega Sharpa URDF, rigid object URDFs, and optional
Stage 1 static scene collision meshes (``scene_collision_mesh.obj``), runs unassisted parallel
MuJoCo-Warp physics, supports initial reset noise for Stage 4 rollout collection, and exposes
device-aware state snapshots (DLPack GPU zero-copy on CUDA, NumPy on CPU).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import jax
import jax.dlpack
import jax.numpy as jnp
import newton
import numpy as np
import trimesh
import warp as wp

from ..control import TargetDelayQueue, build_control_params, command_np
from ..schema import (
    ControlConfig,
    ControlParams,
    ReferenceData,
    ResetNoiseSpec,
    SceneSpec,
    SimConfig,
    SimState,
    SimStep,
    TerminationConfig,
    compute_control_hash,
    compute_reference_control_hash,
)
from ..tasks import LoadedMotionTask
from .simfoundry import add_fixed_scene
from .vega_urdf import VegaRobotLayout, build_vega_in_builder


def tip_positions_np(body_q_xyzw: np.ndarray, body_ids: list[int], offsets: np.ndarray) -> np.ndarray:
    """Transform body-local offsets into world coordinates using Newton xyzw body_q."""
    selected = body_q_xyzw[:, body_ids]  # [N, K, 7] -> (x, y, z, qx, qy, qz, qw)
    xyz = selected[..., 3:6]
    w = selected[..., 6:]
    cross = np.cross(xyz, offsets)
    return (selected[..., :3] + offsets + 2.0 * (w * cross + np.cross(xyz, cross))).astype(np.float32)


def tip_positions_jax(body_q_xyzw: jnp.ndarray, body_ids: jnp.ndarray, offsets: jnp.ndarray) -> jnp.ndarray:
    """JAX counterpart of ``tip_positions_np`` for zero-copy GPU extraction."""
    selected = body_q_xyzw[:, body_ids]
    xyz = selected[..., 3:6]
    w = selected[..., 6:]
    cross = jnp.cross(xyz, offsets)
    return (selected[..., :3] + offsets + 2.0 * (w * cross + jnp.cross(xyz, cross))).astype(jnp.float32)


def _quat_rotate_xyzw(q_xyzw: np.ndarray, pts: np.ndarray) -> np.ndarray:
    xyz = q_xyzw[:3]
    w = q_xyzw[3]
    cross = np.cross(xyz, pts)
    return pts + 2.0 * (w * cross + np.cross(xyz, cross))


def _wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    return np.asarray([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)


def _yaw_quat_wxyz(yaw: np.ndarray) -> np.ndarray:
    half = 0.5 * yaw
    out = np.zeros((len(yaw), 4), dtype=np.float32)
    out[:, 0] = np.cos(half)
    out[:, 3] = np.sin(half)
    return out


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    ).astype(np.float32)


def _quat_angle_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(q1 * q2, axis=-1))
    return (2.0 * np.arccos(np.clip(dot, 0.0, 1.0))).astype(np.float32)


_HIGH_RES_FACE_LIMIT = 25_000


def _cluster_decimate_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    grid_bins: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast pure-NumPy vertex-grid clustering for high-res (>25k face) reconstructed meshes."""
    bounds_min = verts.min(axis=0)
    extent = float(np.max(verts.max(axis=0) - bounds_min))
    if extent <= 0.0:
        return verts, faces
    pitch = extent / float(grid_bins)
    grid_idx = np.floor((verts - bounds_min) / pitch).astype(np.int64)
    _, unique_idx, inv = np.unique(grid_idx, axis=0, return_index=True, return_inverse=True)
    f_clustered = inv[faces]
    valid = (
        (f_clustered[:, 0] != f_clustered[:, 1])
        & (f_clustered[:, 1] != f_clustered[:, 2])
        & (f_clustered[:, 2] != f_clustered[:, 0])
    )
    f_clustered = f_clustered[valid].astype(np.int32)
    if len(f_clustered) < 4:
        return verts, faces
    v_clustered = np.zeros((len(unique_idx), 3), dtype=np.float64)
    counts = np.bincount(inv, minlength=len(unique_idx))
    for axis in range(3):
        v_clustered[:, axis] = np.bincount(inv, weights=verts[:, axis], minlength=len(unique_idx)) / counts
    return v_clustered, f_clustered


def _add_object_urdf(obj_builder: newton.ModelBuilder, urdf_path: Path) -> None:
    """Import an object URDF, pre-simplifying high-resolution (>25k face) mesh files.

    High-resolution GenIA meshes (400k-700k faces) cause Newton's URDF mesh
    inertia/hull loader and CoACD to exhaust host RAM (>150 GiB). When any mesh
    referenced by the URDF exceeds ``_HIGH_RES_FACE_LIMIT`` faces, write a
    clustered temporary copy before invoking ``add_urdf``.
    """
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = urdf_path.parent
    mesh_elems = list(root.iter("mesh"))
    oversized: dict[Path, trimesh.Trimesh] = {}
    for elem in mesh_elems:
        filename = elem.get("filename")
        if not filename or filename.startswith("package://"):
            continue
        candidate = Path(filename)
        if not candidate.is_absolute():
            candidate = (urdf_dir / candidate).resolve()
        if candidate in oversized or not candidate.is_file():
            continue
        loaded = trimesh.load(str(candidate), force="mesh", process=False)
        if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > _HIGH_RES_FACE_LIMIT:
            oversized[candidate] = loaded

    if not oversized:
        obj_builder.add_urdf(
            source=str(urdf_path),
            floating=True,
            collapse_fixed_joints=True,
            enable_self_collisions=False,
            ignore_inertial_definitions=False,
        )
        return

    with tempfile.TemporaryDirectory(prefix="virtuoso_urdf_") as tmp:
        tmp_dir = Path(tmp)
        remapped: dict[Path, Path] = {}
        for idx, (src_path, mesh) in enumerate(oversized.items()):
            v_dec, f_dec = _cluster_decimate_mesh(
                np.asarray(mesh.vertices, dtype=np.float64),
                np.asarray(mesh.faces, dtype=np.int32),
            )
            dst_mesh = tmp_dir / f"mesh_{idx}.obj"
            trimesh.Trimesh(v_dec, f_dec, process=False).export(dst_mesh)
            remapped[src_path] = dst_mesh
        for elem in mesh_elems:
            filename = elem.get("filename")
            if not filename or filename.startswith("package://"):
                continue
            candidate = Path(filename)
            if not candidate.is_absolute():
                candidate = (urdf_dir / candidate).resolve()
            if candidate in remapped:
                elem.set("filename", str(remapped[candidate]))
            elif candidate.is_file():
                elem.set("filename", str(candidate))
        tmp_urdf = tmp_dir / urdf_path.name
        tree.write(tmp_urdf, encoding="utf-8", xml_declaration=True)
        obj_builder.add_urdf(
            source=str(tmp_urdf),
            floating=True,
            collapse_fixed_joints=True,
            enable_self_collisions=False,
            ignore_inertial_definitions=False,
        )


def _decompose_object_mesh(
    builder: newton.ModelBuilder,
    shape_start: int,
    shape_stop: int,
) -> None:
    import coacd

    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    mesh_type = int(newton.GeoType.MESH)
    originals = [
        s
        for s in range(shape_start, shape_stop)
        if int(builder.shape_type[s]) == mesh_type and (int(builder.shape_flags[s]) & collide)
    ]
    new_hulls: list[int] = []
    for s in originals:
        src = builder.shape_source[s]
        verts = np.asarray(src.vertices, dtype=np.float64)
        faces = np.asarray(src.indices, dtype=np.int32).reshape(-1, 3)
        if len(faces) > _HIGH_RES_FACE_LIMIT:
            verts, faces = _cluster_decimate_mesh(verts, faces)
            parts = coacd.run_coacd(
                coacd.Mesh(verts, faces),
                preprocess_resolution=30,
                max_convex_hull=16,
            )
        else:
            parts = coacd.run_coacd(coacd.Mesh(verts, faces))
        body = builder.shape_body[s]
        xform = builder.shape_transform[s]
        scale = builder.shape_scale[s]
        cfg = dataclasses.replace(
            builder.default_shape_cfg,
            is_visible=False,
            has_shape_collision=True,
            density=0.0,
        )
        for hull_verts, hull_faces in parts:
            mesh = newton.Mesh(
                np.asarray(hull_verts, dtype=np.float32),
                np.asarray(hull_faces, dtype=np.int32).reshape(-1),
                compute_inertia=False,
            )
            new_hulls.append(builder.add_shape_mesh(body=body, xform=xform, mesh=mesh, scale=scale, cfg=cfg))
        builder.shape_flags[s] &= ~collide
    for i, sa in enumerate(new_hulls):
        for sb in new_hulls[i + 1 :]:
            builder.add_shape_collision_filter_pair(min(sa, sb), max(sa, sb))


def _object_lowest_world_z(
    builder: newton.ModelBuilder,
    shape_start: int,
    shape_stop: int,
    pos0: np.ndarray,
    quat0_wxyz: np.ndarray,
) -> float:
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    mesh_type = int(newton.GeoType.MESH)
    lowest = np.inf
    body_quat_xyzw = _wxyz_to_xyzw(quat0_wxyz)
    for s in range(shape_start, shape_stop):
        if not (int(builder.shape_flags[s]) & collide):
            continue
        if int(builder.shape_type[s]) != mesh_type:
            continue
        src = builder.shape_source[s]
        if src is None or not hasattr(src, "vertices"):
            continue
        verts = np.asarray(src.vertices, dtype=np.float64)
        scale = np.asarray(builder.shape_scale[s], dtype=np.float64)
        xform = builder.shape_transform[s]
        s_pos = np.asarray([float(xform[i]) for i in range(3)], dtype=np.float64)
        s_quat = np.asarray([float(xform[i]) for i in range(3, 7)], dtype=np.float64)
        pts_body = _quat_rotate_xyzw(s_quat, verts * scale) + s_pos
        pts_world = _quat_rotate_xyzw(body_quat_xyzw, pts_body) + np.asarray(pos0, dtype=np.float64)
        lowest = min(lowest, float(pts_world[:, 2].min()))
    if not np.isfinite(lowest):
        raise ValueError("object has no active mesh collision vertices to infer ground height")
    return lowest


def _load_static_scene_placement(placement_path: Path) -> tuple[np.ndarray, float]:
    """Load world-to-robot (T_place, scene_scale) from placement.json or *_vega_sharpa_ik.npz."""
    path = Path(placement_path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        t_place = np.asarray(payload["T_place"], dtype=np.float64)
        scene_scale = float(payload.get("scene_scale", 1.0))
    else:
        with np.load(path, allow_pickle=False) as qa:
            t_place = np.asarray(qa["T_place"], dtype=np.float64)
            scene_scale = float(np.asarray(qa["scene_scale"]).item())
    if (
        t_place.shape != (4, 4)
        or not np.isfinite(t_place).all()
        or not np.allclose(t_place[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
        or not np.allclose(t_place[:3, :3].T @ t_place[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(t_place[:3, :3]) < 0.0
    ):
        raise ValueError(f"invalid rigid T_place in {path}")
    if not np.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError(f"invalid scene_scale={scene_scale} in {path}")
    return t_place, scene_scale


def _add_static_scene_mesh(
    builder: newton.ModelBuilder,
    mesh_path: Path,
    contact_friction: float,
    placement_path: Path | None = None,
) -> None:
    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int32).reshape(-1)
    if verts.size == 0 or faces.size == 0:
        raise ValueError(f"static collision mesh is empty: {mesh_path}")
    if placement_path is not None:
        t_place, scene_scale = _load_static_scene_placement(placement_path)
        transform = t_place @ np.diag([scene_scale, scene_scale, scene_scale, 1.0])
        verts = (verts @ transform[:3, :3].T) + transform[:3, 3]
    mesh = newton.Mesh(verts.astype(np.float32), faces, compute_inertia=False)
    cfg = dataclasses.replace(
        builder.default_shape_cfg,
        mu=float(contact_friction),
        density=0.0,
        has_shape_collision=True,
    )
    builder.add_shape_mesh(body=-1, mesh=mesh, cfg=cfg)


def _compute_reference_fk(
    single_model: newton.Model,
    layout: VegaRobotLayout,
    joint_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate robot FK across all T frames to produce exact fingertip [T, 30] and palm [T, 2, 3]."""
    state = single_model.state()
    q_template = state.joint_q.numpy().copy()
    qd_zeros = np.zeros_like(state.joint_qd.numpy())
    tip_ids = [f.body_id for f in layout.fingertips]
    tip_offsets = np.asarray([f.local_pos for f in layout.fingertips], dtype=np.float32)
    palm_ids = [f.body_id for f in layout.palms]
    palm_offsets = np.asarray([f.local_pos for f in layout.palms], dtype=np.float32)
    q_ids = list(layout.q_ids)

    num_frames = joint_pos.shape[0]
    tips_out = np.empty((num_frames, 30), dtype=np.float32)
    palms_out = np.empty((num_frames, 2, 3), dtype=np.float32)
    q_buf = wp.zeros_like(state.joint_q)
    qd_buf = wp.array(qd_zeros, dtype=wp.float32, device=single_model.device)
    for t in range(num_frames):
        q_cur = q_template.copy()
        q_cur[q_ids] = joint_pos[t]
        q_buf.assign(q_cur)
        newton.eval_fk(single_model, q_buf, qd_buf, state)
        body_q = state.body_q.numpy()[None, ...]  # [1, B, 7]
        tips_out[t] = tip_positions_np(body_q, tip_ids, tip_offsets).reshape(30)
        palms_out[t] = tip_positions_np(body_q, palm_ids, palm_offsets)[0]
    return tips_out, palms_out


def _solver_options(cfg: SimConfig, scene: SceneSpec) -> dict[str, Any]:
    return {
        "solver": cfg.solver,
        "integrator": cfg.integrator,
        "njmax": cfg.njmax,
        "nconmax": cfg.nconmax,
        "impratio": cfg.impratio,
        "cone": cfg.cone,
        "iterations": cfg.iterations,
        "ls_iterations": cfg.ls_iterations,
        "use_mujoco_contacts": cfg.use_mujoco_contacts,
        # A single point contact can sink through thin, flat convex supports.
        "enable_multiccd": scene.simfoundry_scene is not None,
    }


class MuJoCoWarpBackend:
    """Standalone Newton + MuJoCo-Warp simulation backend implementing ``SimBackend``."""

    def __init__(
        self,
        task: LoadedMotionTask,
        sim_cfg: SimConfig | None = None,
        control_cfg: ControlConfig | None = None,
        termination_cfg: TerminationConfig | None = None,
    ) -> None:
        self.task = task
        self.sim_cfg = sim_cfg or SimConfig()
        self.control_cfg = control_cfg or ControlConfig()
        self.termination_cfg = termination_cfg or TerminationConfig()

        if len(task.spec.objects) != 1:
            raise ValueError(
                f"MuJoCoWarpBackend v1 requires exactly one rigid object, got {len(task.spec.objects)}"
            )
        if int(task.spec.fps) != int(self.sim_cfg.fps):
            raise ValueError(f"task fps ({task.spec.fps}) != sim fps ({self.sim_cfg.fps})")

        self.num_envs = int(self.sim_cfg.num_envs)
        self.dt = float(self.sim_cfg.frame_dt)
        self.sim_dt = float(self.sim_cfg.sim_dt)
        self.device = wp.get_device(self.sim_cfg.device)
        self._is_cuda = bool(self.device.is_cuda)
        self.rng = np.random.default_rng(self.sim_cfg.seed)

        # Build single-world template
        single = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=-9.81)
        self.layout = build_vega_in_builder(
            single,
            task.spec.joint_names,
            urdf_path=self.sim_cfg.urdf_path,
            arm_feedback_scale=self.sim_cfg.arm_feedback_scale,
            gravity_compensation=self.sim_cfg.gravity_compensation,
        )

        # Import rigid object into an isolated builder and append to template
        obj_spec = task.spec.objects[0]
        obj_builder = newton.ModelBuilder(up_axis=single.up_axis, gravity=single.gravity)
        obj_builder.default_shape_cfg = copy.copy(single.default_shape_cfg)
        obj_builder.default_shape_cfg.mu = float(task.spec.scene.contact_friction)
        newton.solvers.SolverMuJoCo.register_custom_attributes(obj_builder)
        _add_object_urdf(obj_builder, Path(obj_spec.urdf_path))
        if obj_spec.convex_decompose:
            _decompose_object_mesh(obj_builder, 0, obj_builder.shape_count)
        if obj_builder.body_count != 1:
            raise ValueError(
                f"expected single rigid body in object URDF {obj_spec.urdf_path}, got {obj_builder.body_count}"
            )

        body_offset = single.body_count
        q_offset = single.joint_coord_count
        dof_offset = single.joint_dof_count
        shape_offset = single.shape_count
        single.add_builder(obj_builder)

        self.obj_body_id = body_offset
        self.obj_q_start = q_offset
        self.obj_dof_start = dof_offset
        obj_shape_stop = single.shape_count

        # Apply uniform contact friction across all active robot + object collision shapes.
        collide_flag = int(newton.ShapeFlags.COLLIDE_SHAPES)
        for shape_idx in range(single.shape_count):
            if int(single.shape_flags[shape_idx]) & collide_flag:
                single.shape_material_mu[shape_idx] = float(task.spec.scene.contact_friction)

        # Ground plane or Stage 1 static collision mesh
        scene_spec = task.spec.scene
        if scene_spec.simfoundry_scene is not None:
            add_fixed_scene(single, scene_spec.simfoundry_scene, scene_spec.contact_friction)
            self.ground_height = None
        elif scene_spec.static_collision_mesh is not None:
            _add_static_scene_mesh(
                single,
                scene_spec.static_collision_mesh,
                scene_spec.contact_friction,
                placement_path=scene_spec.static_collision_placement,
            )
            self.ground_height = None
        elif scene_spec.ground_plane:
            if scene_spec.ground_at_object_start:
                height = _object_lowest_world_z(
                    single,
                    shape_offset,
                    obj_shape_stop,
                    task.object_pos[0, 0],
                    task.object_quat_wxyz[0, 0],
                )
            else:
                height = 0.0
            self.ground_height = float(height)
            single.add_ground_plane(
                height=self.ground_height,
                cfg=dataclasses.replace(single.default_shape_cfg, mu=float(scene_spec.contact_friction)),
            )
        else:
            self.ground_height = None

        # Compute exact reference fingertips & palms via single-world FK on CPU/device
        with wp.ScopedDevice(self.device):
            single_model = single.finalize()
            ref_tips, ref_palms = _compute_reference_fk(single_model, self.layout, task.joint_pos)

        # Replicate template into multi-world Model
        with wp.ScopedDevice(self.device):
            if self.num_envs == 1:
                self.model = single_model
            else:
                world_builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=-9.81)
                newton.solvers.SolverMuJoCo.register_custom_attributes(world_builder)
                world_builder.replicate(single, self.num_envs)
                self.model = world_builder.finalize()

            self.solver = newton.solvers.SolverMuJoCo(self.model, **_solver_options(self.sim_cfg, scene_spec))
            self.state_0 = self.model.state()
            self.state_1 = self.model.state()
            self.control_buf = self.model.control()
            if self.sim_cfg.use_mujoco_contacts:
                self.contacts = newton.Contacts(
                    rigid_contact_max=self.solver.get_max_contact_count(),
                    soft_contact_max=0,
                    device=self.device,
                    requested_attributes={"force"},
                )
            else:
                self.contacts = self.model.contacts()

        self.coords_per_world = self.model.joint_coord_count // self.num_envs
        self.dofs_per_world = self.model.joint_dof_count // self.num_envs
        self.bodies_per_world = self.model.body_count // self.num_envs

        self.joint_names = self.layout.joint_names
        self.object_names = (obj_spec.name,)
        self.q_ids = list(self.layout.q_ids)
        self.dof_ids = list(self.layout.dof_ids)
        self.arm_idx = np.asarray(self.layout.arm_indices, dtype=np.int32)
        self.finger_idx = np.asarray(self.layout.finger_indices, dtype=np.int32)

        self.tip_body_ids = [f.body_id for f in self.layout.fingertips]
        self.tip_offsets = np.asarray([f.local_pos for f in self.layout.fingertips], dtype=np.float32)
        self.palm_body_ids = [f.body_id for f in self.layout.palms]
        self.palm_offsets = np.asarray([f.local_pos for f in self.layout.palms], dtype=np.float32)

        # Device arrays for DLPack zero-copy extraction on GPU
        self._tip_body_ids_jax = jnp.asarray(self.tip_body_ids, dtype=jnp.int32)
        self._tip_offsets_jax = jnp.asarray(self.tip_offsets, dtype=jnp.float32)
        self._q_ids_jax = jnp.asarray(self.q_ids, dtype=jnp.int32)
        self._dof_ids_jax = jnp.asarray(self.dof_ids, dtype=jnp.int32)

        # Reference trajectories (host)
        self.reference = ReferenceData(
            q=np.ascontiguousarray(task.joint_pos, dtype=np.float32),
            drive=np.ascontiguousarray(task.joint_pos, dtype=np.float32),
            tips=np.ascontiguousarray(ref_tips, dtype=np.float32),
            pos=np.ascontiguousarray(task.object_pos[:, 0], dtype=np.float32),
            quat=np.ascontiguousarray(task.object_quat_wxyz[:, 0], dtype=np.float32),
        )
        self._ref_palms = np.ascontiguousarray(ref_palms, dtype=np.float32)
        self.num_frames = int(self.reference.q.shape[0])

        # Unified control parameters
        self.control: ControlParams = build_control_params(
            self.joint_names,
            self.layout.lower_limits,
            self.layout.upper_limits,
            self.control_cfg,
        )
        self._delay_queue = TargetDelayQueue(self.num_envs, len(self.joint_names), self.control_cfg.delay_substeps)

        # Per-world mutable runtime buffers
        self.timestep = np.zeros(self.num_envs, dtype=np.int32)
        self.filtered = np.zeros((self.num_envs, len(self.joint_names)), dtype=np.float32)
        self.processed_target = np.zeros((self.num_envs, len(self.joint_names)), dtype=np.float32)
        self._arm_integral_vel = np.zeros((self.num_envs, len(self.arm_idx)), dtype=np.float32)
        self._arm_kp = self.layout.kp[self.arm_idx]
        self._arm_kd = self.layout.kd[self.arm_idx]
        self._arm_effort = self.layout.effort_limit[self.arm_idx]

        # Metadata for checkpoints & verification
        self.control_sha256 = compute_control_hash(
            self.control, self.control_cfg, self.sim_cfg, self.joint_names
        )
        self.reference_control_sha256 = compute_reference_control_hash(
            self.reference,
            self.control,
            self.control_cfg,
            self.sim_cfg,
            task.spec.scene,
            self.joint_names,
            self.object_names,
        )
        self.metadata: dict[str, Any] = {
            "algorithm": "virtuoso_v1",
            "sim_backend": "mujoco_warp",
            "embodiment_contract": task.spec.embodiment_contract_id,
            "embodiment_contract_sha256": task.spec.embodiment_contract_sha256 or "",
            "control_sha256": self.control_sha256,
            "reference_control_sha256": self.reference_control_sha256,
            "joints": json.dumps(self.joint_names),
            "objects": json.dumps(self.object_names),
            "fps": int(self.sim_cfg.fps),
            "task_id": task.spec.task_id,
        }

    def _read_state_np(self) -> SimState:
        n = self.num_envs
        q_all = self.state_0.joint_q.numpy().reshape(n, self.coords_per_world)
        qd_all = self.state_0.joint_qd.numpy().reshape(n, self.dofs_per_world)
        body_q = self.state_0.body_q.numpy().reshape(n, self.bodies_per_world, 7)
        body_qd = self.state_0.body_qd.numpy().reshape(n, self.bodies_per_world, 6)

        q = np.ascontiguousarray(q_all[:, self.q_ids], dtype=np.float32)
        v = np.ascontiguousarray(qd_all[:, self.dof_ids], dtype=np.float32)
        tips = tip_positions_np(body_q, self.tip_body_ids, self.tip_offsets).reshape(n, 30)
        obj = body_q[:, self.obj_body_id]
        pos = np.ascontiguousarray(obj[:, :3], dtype=np.float32)
        quat = np.ascontiguousarray(obj[:, [6, 3, 4, 5]], dtype=np.float32)  # xyzw -> wxyz
        twist = np.ascontiguousarray(body_qd[:, self.obj_body_id], dtype=np.float32)
        state = SimState(
            q=q,
            v=v,
            tips=tips,
            pos=pos,
            quat=quat,
            twist=twist,
            filtered=self.filtered.copy(),
            target=self.processed_target.copy(),
        )
        if not all(np.isfinite(x).all() for x in state):
            raise FloatingPointError("non-finite simulator state")
        return state

    def read_state_jax(self) -> SimState:
        """Zero-copy GPU state read via DLPack when running on CUDA (falls back to NumPy on CPU)."""
        if not self._is_cuda:
            return jax.device_put(self._read_state_np())
        n = self.num_envs
        q_all = jax.dlpack.from_dlpack(wp.to_dlpack(self.state_0.joint_q)).reshape(n, self.coords_per_world)
        qd_all = jax.dlpack.from_dlpack(wp.to_dlpack(self.state_0.joint_qd)).reshape(n, self.dofs_per_world)
        body_q = jax.dlpack.from_dlpack(wp.to_dlpack(self.state_0.body_q)).reshape(n, self.bodies_per_world, 7)
        body_qd = jax.dlpack.from_dlpack(wp.to_dlpack(self.state_0.body_qd)).reshape(n, self.bodies_per_world, 6)

        q = q_all[:, self._q_ids_jax]
        v = qd_all[:, self._dof_ids_jax]
        tips = tip_positions_jax(body_q, self._tip_body_ids_jax, self._tip_offsets_jax).reshape(n, 30)
        obj = body_q[:, self.obj_body_id]
        pos = obj[:, :3]
        quat = obj[:, jnp.asarray([6, 3, 4, 5])]
        twist = body_qd[:, self.obj_body_id]
        return SimState(
            q=q,
            v=v,
            tips=tips,
            pos=pos,
            quat=quat,
            twist=twist,
            filtered=jnp.asarray(self.filtered, dtype=jnp.float32),
            target=jnp.asarray(self.processed_target, dtype=jnp.float32),
        )

    def reset(
        self,
        env_mask: np.ndarray | None = None,
        *,
        first: bool = False,
        frame_ids: np.ndarray | None = None,
        init_noise: ResetNoiseSpec | None = None,
    ) -> tuple[SimState, np.ndarray]:
        n = self.num_envs
        mask = np.ones(n, dtype=bool) if env_mask is None else np.asarray(env_mask, dtype=bool)
        if mask.shape != (n,):
            raise ValueError(f"env_mask shape {mask.shape} != ({n},)")

        if frame_ids is not None:
            frames = np.asarray(frame_ids, dtype=np.int32)
            if frames.shape != (n,):
                raise ValueError(f"frame_ids shape {frames.shape} != ({n},)")
        elif first:
            frames = np.zeros(n, dtype=np.int32)
        else:
            max_start = max(1, self.num_frames - 1)
            frames = self.rng.integers(0, max_start, size=n, dtype=np.int32)

        idx = np.nonzero(mask)[0]
        if idx.size > 0:
            self.timestep[idx] = frames[idx]
            q_all = self.state_0.joint_q.numpy().reshape(n, self.coords_per_world).copy()
            qd_all = self.state_0.joint_qd.numpy().reshape(n, self.dofs_per_world).copy()

            ref_q = self.reference.q[frames[idx]].copy()
            ref_pos = self.reference.pos[frames[idx]].copy()
            ref_quat = self.reference.quat[frames[idx]].copy()

            if init_noise is not None and init_noise.enabled:
                if init_noise.arm_noise_rad > 0.0:
                    ref_q[:, self.arm_idx] += self.rng.uniform(
                        -init_noise.arm_noise_rad,
                        init_noise.arm_noise_rad,
                        size=(idx.size, self.arm_idx.size),
                    ).astype(np.float32)
                if init_noise.finger_noise_rad > 0.0:
                    ref_q[:, self.finger_idx] += self.rng.uniform(
                        -init_noise.finger_noise_rad,
                        init_noise.finger_noise_rad,
                        size=(idx.size, self.finger_idx.size),
                    ).astype(np.float32)
                ref_q = np.clip(ref_q, self.control.lower, self.control.upper)
                if init_noise.object_xy_noise_m > 0.0:
                    ref_pos[:, :2] += self.rng.uniform(
                        -init_noise.object_xy_noise_m,
                        init_noise.object_xy_noise_m,
                        size=(idx.size, 2),
                    ).astype(np.float32)
                if init_noise.object_yaw_noise_rad > 0.0:
                    yaw = self.rng.uniform(
                        -init_noise.object_yaw_noise_rad,
                        init_noise.object_yaw_noise_rad,
                        size=(idx.size,),
                    ).astype(np.float32)
                    ref_quat = _quat_mul_wxyz(_yaw_quat_wxyz(yaw), ref_quat)

            # Write robot scalar joints
            for j_pos, q_id in enumerate(self.q_ids):
                q_all[idx, q_id] = ref_q[:, j_pos]
            for dof_id in self.dof_ids:
                qd_all[idx, dof_id] = 0.0

            # Write object free root (Newton joint_q uses xyz + xyzw)
            q_all[idx, self.obj_q_start : self.obj_q_start + 3] = ref_pos
            q_all[idx, self.obj_q_start + 3] = ref_quat[:, 1]
            q_all[idx, self.obj_q_start + 4] = ref_quat[:, 2]
            q_all[idx, self.obj_q_start + 5] = ref_quat[:, 3]
            q_all[idx, self.obj_q_start + 6] = ref_quat[:, 0]
            qd_all[idx, self.obj_dof_start : self.obj_dof_start + 6] = 0.0

            self.state_0.joint_q.assign(q_all.reshape(-1))
            self.state_0.joint_qd.assign(qd_all.reshape(-1))
            with wp.ScopedDevice(self.device):
                newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

            self.filtered[idx] = 0.0
            self.processed_target[idx] = ref_q
            self._arm_integral_vel[idx] = 0.0
            self._delay_queue.reset(mask, self.processed_target)

        return self._read_state_np(), self.timestep.copy()

    def _compute_arm_integral_vel(self, target_pos_all: np.ndarray) -> np.ndarray | None:
        gain = float(self.sim_cfg.arm_integral_gain_s_inv2)
        if gain <= 0.0:
            return None
        n = self.num_envs
        q_all = self.state_0.joint_q.numpy().reshape(n, self.coords_per_world)
        qd_all = self.state_0.joint_qd.numpy().reshape(n, self.dofs_per_world)
        arm_q_ids = [self.q_ids[i] for i in self.arm_idx]
        arm_dof_ids = [self.dof_ids[i] for i in self.arm_idx]
        q_arm = q_all[:, arm_q_ids]
        qd_arm = qd_all[:, arm_dof_ids]
        tgt_arm = target_pos_all[:, arm_dof_ids]
        err = tgt_arm - q_arm
        nominal = np.clip(self._arm_kp * err - self._arm_kd * qd_arm, -self._arm_effort, self._arm_effort)
        vel = self._arm_integral_vel + self.sim_dt * gain * err
        max_frac = float(self.sim_cfg.arm_integral_max_effort_fraction)
        int_eff = np.clip(self._arm_kd * vel, -max_frac * self._arm_effort, max_frac * self._arm_effort)
        int_eff = np.clip(int_eff, -self._arm_effort - nominal, self._arm_effort - nominal)
        self._arm_integral_vel = (int_eff / np.maximum(self._arm_kd, 1e-8)).astype(np.float32)
        return self._arm_integral_vel

    def _evaluate_termination(self, state: SimState) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.termination_cfg
        t = np.minimum(self.timestep, self.num_frames - 1)
        terminated = np.zeros(self.num_envs, dtype=bool)
        if cfg.check_object_pos:
            obj_err = np.linalg.norm(state.pos - self.reference.pos[t], axis=-1)
            terminated |= obj_err > cfg.object_pos_threshold
        if cfg.check_object_rot:
            rot_err = _quat_angle_wxyz(state.quat, self.reference.quat[t])
            terminated |= rot_err > cfg.object_rot_threshold
        if cfg.check_wrist_pos:
            body_q = self.state_0.body_q.numpy().reshape(self.num_envs, self.bodies_per_world, 7)
            palms = tip_positions_np(body_q, self.palm_body_ids, self.palm_offsets)  # [N, 2, 3]
            palm_err = np.linalg.norm(palms - self._ref_palms[t], axis=-1).max(axis=-1)
            terminated |= palm_err > cfg.wrist_pos_threshold
        truncated = (self.timestep >= (self.num_frames - 1)) & (~terminated)
        return terminated, truncated

    def step(self, action: Any) -> SimStep:
        act_np = np.asarray(action, dtype=np.float32)
        if act_np.shape != (self.num_envs, len(self.joint_names)):
            raise ValueError(f"action shape {act_np.shape} != {(self.num_envs, len(self.joint_names))}")
        if not np.isfinite(act_np).all():
            raise FloatingPointError("non-finite action passed to MuJoCoWarpBackend.step")

        t_clamped = np.minimum(self.timestep, self.num_frames - 1)
        drive = self.reference.drive[t_clamped]
        self.filtered, self.processed_target = command_np(
            self.filtered,
            self.processed_target,
            act_np,
            drive,
            self.control,
            input_mode=self.control_cfg.input_mode,
            normalized_mapping=self.control_cfg.normalized_mapping,
            clip_to_joint_limits=self.control_cfg.clip_to_joint_limits,
        )

        target_pos_all = np.zeros((self.num_envs, self.dofs_per_world), dtype=np.float32)
        target_vel_all = np.zeros((self.num_envs, self.dofs_per_world), dtype=np.float32)
        applied_last = self.processed_target.copy()
        arm_dof_ids = [self.dof_ids[i] for i in self.arm_idx]

        with wp.ScopedDevice(self.device):
            for substep in range(self.sim_cfg.substeps):
                applied = self._delay_queue.push_and_pop(self.processed_target)
                applied_last = applied
                for j_pos, dof_id in enumerate(self.dof_ids):
                    target_pos_all[:, dof_id] = applied[:, j_pos]
                arm_vel = self._compute_arm_integral_vel(target_pos_all)
                if arm_vel is not None:
                    for k, dof_id in enumerate(arm_dof_ids):
                        target_vel_all[:, dof_id] = arm_vel[:, k]
                self.control_buf.joint_target_pos.assign(target_pos_all.reshape(-1))
                self.control_buf.joint_target_vel.assign(target_vel_all.reshape(-1))
                self.state_0.clear_forces()
                self.solver.step(self.state_0, self.state_1, self.control_buf, self.contacts, self.sim_dt)
                if self.sim_cfg.substeps % 2 != 0 and substep == self.sim_cfg.substeps - 1:
                    self.state_0.assign(self.state_1)
                else:
                    self.state_0, self.state_1 = self.state_1, self.state_0

        state = self._read_state_np()
        terminated, truncated = self._evaluate_termination(state)
        active = ~(terminated | truncated)
        self.timestep[active] += 1
        return SimStep(
            state=state,
            applied_target=np.ascontiguousarray(applied_last, dtype=np.float32),
            terminated=terminated,
            truncated=truncated,
        )

    def close(self) -> None:
        pass
