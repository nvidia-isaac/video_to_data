# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained ASCII OpenUSD (``.usda``) exporter for Isaac Lab / Omniverse.

Produces a valid, self-contained USD scene with:
  - Standard ``upAxis = "Z"`` and ``metersPerUnit = 1``
  - Static scene collision mesh with ``UsdPhysics.CollisionAPI`` and ``MeshCollisionAPI``
  - Dynamic object mesh with ``UsdPhysics.RigidBodyAPI``, ``CollisionAPI``, ``MassAPI``,
    and time-sampled rigid pose animation (``xformOp:translate``, ``xformOp:orient``)
  - Optional SimFoundry fixed props (loaded from ``simfoundry_npz``)
  - All world geometry and poses consistently transformed by unified ``placement.json``
    (``T_place`` / ``world_to_robot`` and ``scene_scale``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from v2d_dataset.reader import SceneDatasetReader
from v2d_dataset.schema import ScenePlacement


def _load_mesh_verts_faces(path: Path) -> tuple[np.ndarray, np.ndarray]:
    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"Unsupported mesh type at {path}: {type(loaded)}")
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def _format_vec3_list(arr: np.ndarray) -> str:
    return ", ".join(f"({v[0]:.6g}, {v[1]:.6g}, {v[2]:.6g})" for v in arr)


def _format_int_list(arr: np.ndarray) -> str:
    return ", ".join(str(int(x)) for x in arr.ravel())


def _pose_to_translate_quat_wxyz(pose: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    R = np.asarray(pose[:3, :3], dtype=np.float64)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    q_xyzw = Rotation.from_matrix(R).as_quat()
    t = pose[:3, 3]
    return (float(t[0]), float(t[1]), float(t[2])), (
        float(q_xyzw[3]),
        float(q_xyzw[0]),
        float(q_xyzw[1]),
        float(q_xyzw[2]),
    )


def _format_mesh_prim(
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    indent: str = "        ",
    collision: bool = True,
    collision_approx: str = "meshSimplification",
    rigid_body: bool = False,
    mass_kg: float | None = None,
    display_color: tuple[float, float, float] = (0.72, 0.72, 0.75),
    time_samples: list[tuple[int, np.ndarray]] | None = None,
    static_pose: np.ndarray | None = None,
) -> list[str]:
    apis: list[str] = []
    if rigid_body:
        apis.append('"PhysicsRigidBodyAPI"')
    if collision:
        apis.append('"PhysicsCollisionAPI"')
        apis.append('"PhysicsMeshCollisionAPI"')
    if mass_kg is not None:
        apis.append('"PhysicsMassAPI"')

    lines: list[str] = []
    if apis:
        lines.append(f'{indent}def Mesh "{name}" (')
        lines.append(f"{indent}    prepend apiSchemas = [{', '.join(apis)}]")
        lines.append(f"{indent})")
    else:
        lines.append(f'{indent}def Mesh "{name}"')
    lines.append(f"{indent}{{")

    if len(vertices) > 0:
        vmin = vertices.min(axis=0)
        vmax = vertices.max(axis=0)
        lines.append(
            f"{indent}    float3[] extent = [({vmin[0]:.6g}, {vmin[1]:.6g}, {vmin[2]:.6g}), "
            f"({vmax[0]:.6g}, {vmax[1]:.6g}, {vmax[2]:.6g})]"
        )
    lines.append(f"{indent}    int[] faceVertexCounts = [{', '.join(['3'] * len(faces))}]")
    lines.append(f"{indent}    int[] faceVertexIndices = [{_format_int_list(faces)}]")
    lines.append(f"{indent}    point3f[] points = [{_format_vec3_list(vertices)}]")
    lines.append(
        f"{indent}    color3f[] primvars:displayColor = [({display_color[0]:.4g}, {display_color[1]:.4g}, {display_color[2]:.4g})]"
    )

    if collision:
        lines.append(f'{indent}    uniform token physics:approximation = "{collision_approx}"')
        lines.append(f"{indent}    bool physics:collisionEnabled = true")
    if rigid_body:
        lines.append(f"{indent}    bool physics:rigidBodyEnabled = true")
    if mass_kg is not None:
        lines.append(f"{indent}    float physics:mass = {float(mass_kg):.6g}")

    if time_samples:
        t_entries = []
        q_entries = []
        for frame_idx, pose in time_samples:
            t_vec, q_wxyz = _pose_to_translate_quat_wxyz(pose)
            t_entries.append(f"{indent}        {frame_idx}: ({t_vec[0]:.6g}, {t_vec[1]:.6g}, {t_vec[2]:.6g}),")
            q_entries.append(
                f"{indent}        {frame_idx}: ({q_wxyz[0]:.6g}, {q_wxyz[1]:.6g}, {q_wxyz[2]:.6g}, {q_wxyz[3]:.6g}),"
            )
        lines.append(f"{indent}    double3 xformOp:translate.timeSamples = {{")
        lines.extend(t_entries)
        lines.append(f"{indent}    }}")
        lines.append(f"{indent}    quatf xformOp:orient.timeSamples = {{")
        lines.extend(q_entries)
        lines.append(f"{indent}    }}")
        lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')
    elif static_pose is not None:
        t_vec, q_wxyz = _pose_to_translate_quat_wxyz(static_pose)
        lines.append(
            f"{indent}    double3 xformOp:translate = ({t_vec[0]:.6g}, {t_vec[1]:.6g}, {t_vec[2]:.6g})"
        )
        lines.append(
            f"{indent}    quatf xformOp:orient = ({q_wxyz[0]:.6g}, {q_wxyz[1]:.6g}, {q_wxyz[2]:.6g}, {q_wxyz[3]:.6g})"
        )
        lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]')

    lines.append(f"{indent}}}")
    return lines


def _load_source_scene(
    h2s_or_bundle_dir: Path,
) -> dict[str, Any]:
    """Load static mesh, object mesh, poses, fps, and placement from ``.h2s`` or legacy ``result/``."""
    if (h2s_or_bundle_dir / "dataset.json").is_file():
        reader = SceneDatasetReader(h2s_or_bundle_dir)
        placement = reader.load_placement()
        st = reader.manifest.static_scene
        static_mesh_path = reader.resolve(st.collision_mesh or st.visual_mesh)
        obj_mesh_path = None
        obj_poses = None
        obj_valid = None
        obj_name = "Object_01"
        if reader.manifest.objects:
            obj = reader.manifest.objects[0]
            obj_name = obj.object_id
            obj_mesh_path = reader.resolve(obj.collision_hulls or obj.visual_glb or obj.visual_obj)
            ot = reader.load_object_track(obj.object_id)
            obj_poses = ot["poses_world"]
            obj_valid = ot["valid"]
        return {
            "fps": reader.manifest.fps,
            "num_frames": reader.manifest.num_frames,
            "static_mesh_path": static_mesh_path,
            "object_name": obj_name,
            "object_mesh_path": obj_mesh_path,
            "object_poses_world": obj_poses,
            "object_valid": obj_valid,
            "placement": placement,
        }

    # Legacy result/ bundle
    manifest_path = h2s_or_bundle_dir / "manifest.json"
    npz_path = h2s_or_bundle_dir / "result.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Expected dataset.json (.h2s) or result.npz (legacy bundle) in {h2s_or_bundle_dir}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    with np.load(npz_path, allow_pickle=False) as data:
        o2w = data["object_to_world_transform"].astype(np.float64)
        obj_valid = data.get("object_is_valid", np.ones((len(o2w),), dtype=bool)).astype(bool)
        fps = float(manifest.get("fps", float(data["fps"]) if "fps" in data else 30.0))

    static_info = manifest.get("static_scene") or {}
    static_rel = (
        static_info.get("collision_mesh")
        or static_info.get("mesh_obj")
        or static_info.get("mesh_ply")
    )
    static_mesh_path = (h2s_or_bundle_dir / static_rel) if static_rel else None
    mesh_info = manifest.get("mesh") or {}
    obj_rel = mesh_info.get("glb") or mesh_info.get("mesh") or "mesh.obj"
    obj_mesh_path = h2s_or_bundle_dir / obj_rel
    if not obj_mesh_path.is_file():
        obj_mesh_path = None
    return {
        "fps": fps,
        "num_frames": len(o2w),
        "static_mesh_path": static_mesh_path if static_mesh_path and static_mesh_path.is_file() else None,
        "object_name": "DynamicObject",
        "object_mesh_path": obj_mesh_path,
        "object_poses_world": o2w,
        "object_valid": obj_valid,
        "placement": None,
    }


def _load_simfoundry_props(
    simfoundry_npz: Path,
    placement: ScenePlacement,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]]:
    """Extract fixed scene prop meshes from a SimFoundry ``.npz`` archive.

    Supports either:
      - ``prop_names`` / ``prop_<idx>_vertices`` & ``prop_<idx>_faces`` (and optional ``prop_<idx>_pose``)
      - ``vertices`` & ``faces`` (single prop mesh)
      - ``box_centers`` & ``box_extents`` (box primitives)
    """
    props: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]] = []
    with np.load(simfoundry_npz, allow_pickle=False) as data:
        keys = set(data.files)
        if "prop_names" in keys:
            names = [str(x) for x in data["prop_names"].tolist()]
            for i, raw_name in enumerate(names):
                vk = f"prop_{i}_vertices"
                fk = f"prop_{i}_faces"
                if vk in keys and fk in keys:
                    verts = placement.apply_points(data[vk].astype(np.float64))
                    faces = data[fk].astype(np.int32)
                    pk = f"prop_{i}_pose"
                    pose = placement.apply_pose(data[pk]) if pk in keys else None
                    safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in raw_name) or f"Prop_{i}"
                    props.append((safe_name, verts, faces, pose))
        elif "vertices" in keys and "faces" in keys:
            verts = placement.apply_points(data["vertices"].astype(np.float64))
            faces = data["faces"].astype(np.int32)
            props.append(("SimFoundryProp", verts, faces, None))
        elif "box_centers" in keys and "box_extents" in keys:
            centers = np.asarray(data["box_centers"], dtype=np.float64).reshape(-1, 3)
            extents = np.asarray(data["box_extents"], dtype=np.float64).reshape(-1, 3)
            for i, (c, ext) in enumerate(zip(centers, extents)):
                box = trimesh.creation.box(extents=ext)
                box_verts = box.vertices + c[None, :]
                verts = placement.apply_points(box_verts)
                props.append((f"SimFoundryBox_{i}", verts, np.asarray(box.faces, dtype=np.int32), None))
    return props


def export_isaac_usd(
    h2s_or_bundle_dir: str | Path,
    output_usd_path: str | Path,
    *,
    placement_path: str | Path | None = None,
    simfoundry_npz: str | Path | None = None,
    object_mass_kg: float = 0.25,
) -> Path:
    """Export a self-contained Isaac Lab / OpenUSD ASCII ``.usda`` scene.

    All static scene geometry, dynamic object poses, and optional SimFoundry
    fixed props are transformed consistently by ``placement`` (``T_place`` &
    ``scene_scale``).
    """
    src_dir = Path(h2s_or_bundle_dir).expanduser().resolve()
    out_path = Path(output_usd_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scene_data = _load_source_scene(src_dir)
    if placement_path is not None:
        placement = ScenePlacement.load(placement_path)
    elif scene_data["placement"] is not None:
        placement = scene_data["placement"]
    else:
        placement = ScenePlacement()

    fps = float(scene_data["fps"])
    num_frames = int(scene_data["num_frames"])
    end_time = max(0, num_frames - 1)

    lines: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        f"    framesPerSecond = {fps:.6g}",
        f"    timeCodesPerSecond = {fps:.6g}",
        "    startTimeCode = 0",
        f"    endTimeCode = {end_time}",
        ")",
        "",
        'def Xform "World"',
        "{",
        '    def PhysicsScene "PhysicsScene"',
        "    {",
        "        vector3f physics:gravityDirection = (0, 0, -1)",
        "        float physics:gravityMagnitude = 9.81",
        "    }",
        "",
    ]

    # Static scene collision mesh
    static_mesh_path = scene_data["static_mesh_path"]
    if static_mesh_path is not None and Path(static_mesh_path).is_file():
        s_verts, s_faces = _load_mesh_verts_faces(Path(static_mesh_path))
        if len(s_verts) > 0 and len(s_faces) > 0:
            s_verts_placed = placement.apply_points(s_verts)
            lines.append('    def Xform "StaticScene"')
            lines.append("    {")
            lines.extend(
                _format_mesh_prim(
                    "StaticCollisionMesh",
                    s_verts_placed,
                    s_faces,
                    indent="        ",
                    collision=True,
                    collision_approx="meshSimplification",
                    rigid_body=False,
                    display_color=(0.62, 0.56, 0.48),
                )
            )
            lines.append("    }")
            lines.append("")

    # Dynamic object with RigidBodyAPI + CollisionAPI + time-sampled poses
    obj_mesh_path = scene_data["object_mesh_path"]
    obj_poses = scene_data["object_poses_world"]
    obj_valid = scene_data["object_valid"]
    if obj_mesh_path is not None and Path(obj_mesh_path).is_file():
        o_verts, o_faces = _load_mesh_verts_faces(Path(obj_mesh_path))
        if len(o_verts) > 0 and len(o_faces) > 0:
            o_verts_scaled = o_verts * float(placement.scene_scale)
            samples: list[tuple[int, np.ndarray]] = []
            if obj_poses is not None:
                for fidx in range(len(obj_poses)):
                    if obj_valid is None or bool(obj_valid[fidx]):
                        samples.append((fidx, placement.apply_pose(obj_poses[fidx])))
            safe_obj_name = (
                "".join(c if c.isalnum() or c == "_" else "_" for c in str(scene_data["object_name"]))
                or "DynamicObject"
            )
            lines.append('    def Xform "DynamicObjects"')
            lines.append("    {")
            lines.extend(
                _format_mesh_prim(
                    safe_obj_name,
                    o_verts_scaled,
                    o_faces,
                    indent="        ",
                    collision=True,
                    collision_approx="convexDecomposition",
                    rigid_body=True,
                    mass_kg=object_mass_kg,
                    display_color=(0.24, 0.58, 0.82),
                    time_samples=samples if samples else None,
                    static_pose=placement.to_matrix() if not samples else None,
                )
            )
            lines.append("    }")
            lines.append("")

    # Optional SimFoundry fixed props
    if simfoundry_npz is not None and Path(simfoundry_npz).is_file():
        props = _load_simfoundry_props(Path(simfoundry_npz), placement)
        if props:
            lines.append('    def Xform "SimFoundryProps"')
            lines.append("    {")
            for prop_name, p_verts, p_faces, p_pose in props:
                lines.extend(
                    _format_mesh_prim(
                        prop_name,
                        p_verts,
                        p_faces,
                        indent="        ",
                        collision=True,
                        collision_approx="convexHull",
                        rigid_body=False,
                        display_color=(0.55, 0.65, 0.52),
                        static_pose=p_pose,
                    )
                )
            lines.append("    }")
            lines.append("")

    lines.append("}")
    lines.append("")

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(out_path)
    return out_path
