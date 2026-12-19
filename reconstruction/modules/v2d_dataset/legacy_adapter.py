# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bidirectional adapter between legacy ``result/`` bundles and Scene Dataset v2 (``.h2s``)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import trimesh

from v2d_dataset.env_lighting import extract_env_lighting_from_file
from v2d_dataset.reader import SceneDatasetReader
from v2d_dataset.schema import (
    STATUS_TO_TRACKING_MODE,
    TRACKING_MODE_TO_STATUS,
    CameraModel,
    TrackingStatus,
)
from v2d_dataset.spz_codec import spz_to_ply
from v2d_dataset.writer import SceneDatasetWriter


def _export_glb_if_needed(src_mesh: Path, dst_glb: Path) -> Path:
    loaded = trimesh.load(str(src_mesh), process=False)
    dst_glb.parent.mkdir(parents=True, exist_ok=True)
    loaded.export(str(dst_glb))
    return dst_glb


def legacy_bundle_to_h2s(
    result_dir: str | Path,
    output_dir: str | Path,
    *,
    dataset_id: str | None = None,
    object_id: str = "obj_01",
    fps: float | None = None,
    source_video_path: str | Path | None = None,
    prefer_parquet: bool = True,
) -> Path:
    """Convert a legacy ``result/`` bundle (``result.npz`` + ``manifest.json``) to ``.h2s`` v2."""
    src_root = Path(result_dir).expanduser().resolve()
    npz_path = src_root / "result.npz"
    manifest_path = src_root / "manifest.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing result.npz in {src_root}")
    legacy_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )

    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}

    c2w = arrays["camera_to_world_transform"].astype(np.float64)
    n_frames = int(c2w.shape[0])
    cam_valid = arrays.get("camera_is_valid", np.ones((n_frames,), dtype=bool)).astype(bool)

    intr_arr = arrays["camera_intrinsics"].astype(np.float64).reshape(4)
    fx, fy, cx, cy = [float(x) for x in intr_arr]
    width = int(round(cx * 2.0)) if cx > 0 else 640
    height = int(round(cy * 2.0)) if cy > 0 else 480
    # A displaced principal point is not half the sensor size. Embedded metadata
    # wins over paths which can be stale after moving or regenerating a bundle.
    intr_src = legacy_manifest.get("sources", {}).get("intrinsics_path")
    if "camera_image_size" in arrays:
        width, height = map(int, arrays["camera_image_size"].reshape(2))
    elif "image_size" in arrays:
        height, width = map(int, arrays["image_size"].reshape(2))
    elif intr_src and Path(intr_src).is_file():
        try:
            intr_meta = json.loads(Path(intr_src).read_text(encoding="utf-8"))
            width = int(intr_meta.get("width", width))
            height = int(intr_meta.get("height", height))
        except Exception:
            pass

    if min(width, height) < 1:
        raise ValueError("Invalid camera image dimensions in result.npz")
    eff_fps = float(
        fps
        if fps is not None
        else legacy_manifest.get("fps", float(arrays["fps"]) if "fps" in arrays else 30.0)
    )
    grav = legacy_manifest.get("gravity_alignment") or {}
    world_up = str(grav.get("target", "z_up"))

    with SceneDatasetWriter(
        output_dir,
        dataset_id=dataset_id or src_root.name,
        num_frames=n_frames,
        fps=eff_fps,
        world_up=world_up,
        camera=CameraModel(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height),
        prefer_parquet=prefer_parquet,
        atomic=True,
    ) as writer:
        writer.manifest.gravity_alignment = grav or None
        writer.manifest.metadata["scene_export_version"] = 2
        writer.manifest.metadata["legacy_manifest_sources"] = legacy_manifest.get("sources", {})

        # Timestamps
        if "frame_timestamps_sec" in arrays:
            ts = arrays["frame_timestamps_sec"].astype(np.float64)
        else:
            ts = np.arange(n_frames, dtype=np.float64) / eff_fps
        writer.write_timestamps(ts)

        # Camera track
        writer.write_camera_track(c2w, valid=cam_valid)

        # Object track + status_enum from point2pose tracking mode if available
        o2w = arrays["object_to_world_transform"].astype(np.float64)
        obj_valid = arrays.get("object_is_valid", np.ones((n_frames,), dtype=bool)).astype(bool)
        tracking_modes = (
            legacy_manifest.get("sources", {}).get("object_tracking", {}).get("mode", [])
        )
        if len(tracking_modes) == n_frames:
            status_enum = np.array(
                [int(TRACKING_MODE_TO_STATUS.get(str(m), TrackingStatus.OBSERVED)) for m in tracking_modes],
                dtype=np.int8,
            )
        else:
            status_enum = np.where(
                obj_valid, int(TrackingStatus.OBSERVED), int(TrackingStatus.MISSING)
            ).astype(np.int8)
        writer.write_object_track(object_id, o2w, valid=obj_valid, status_enum=status_enum)

        # Object mesh & optional GLB / Gaussians
        mesh_info = legacy_manifest.get("mesh", {})
        obj_mesh_file = src_root / mesh_info.get("mesh", "mesh.obj")
        glb_rel = mesh_info.get("glb")
        glb_file = (src_root / glb_rel) if glb_rel else (src_root / "mesh.glb")
        obj_gs_rel = legacy_manifest.get("object_gaussians")
        obj_gs_file = (src_root / obj_gs_rel) if obj_gs_rel else None

        temp_glb: Path | None = None
        if not glb_file.is_file() and obj_mesh_file.is_file():
            temp_glb = writer.root / "_tmp_obj.glb"
            _export_glb_if_needed(obj_mesh_file, temp_glb)
            glb_file = temp_glb

        writer.add_object(
            object_id,
            name=object_id,
            visual_glb_path=glb_file if glb_file.is_file() else None,
            visual_obj_path=obj_mesh_file if obj_mesh_file.is_file() else None,
            gaussians_ply_path=(
                obj_gs_file if obj_gs_file and obj_gs_file.suffix.lower() == ".ply" else None
            ),
            gaussians_spz_path=(
                obj_gs_file if obj_gs_file and obj_gs_file.suffix.lower() == ".spz" else None
            ),
            scale_baked=mesh_info.get("vertex_scale_applied", [1.0, 1.0, 1.0]),
        )
        if temp_glb is not None and temp_glb.exists():
            temp_glb.unlink()

        # Static scene assets
        static_info = legacy_manifest.get("static_scene") or {}
        gs_rel = static_info.get("gaussians_ply")
        gs_path = (src_root / gs_rel) if gs_rel else None
        vis_rel = static_info.get("mesh_ply") or static_info.get("mesh_obj")
        vis_path = (src_root / vis_rel) if vis_rel else None
        coll_rel = static_info.get("collision_mesh")
        coll_path = (src_root / coll_rel) if coll_rel else None

        env_lighting = None
        if gs_path is not None and gs_path.is_file():
            env_lighting = extract_env_lighting_from_file(gs_path)

        if any(p is not None and p.is_file() for p in (gs_path, vis_path, coll_path)):
            writer.set_static_scene(
                gaussians_ply_path=gs_path if gs_path and gs_path.is_file() else None,
                visual_mesh_path=vis_path if vis_path and vis_path.is_file() else None,
                collision_mesh_path=coll_path if coll_path and coll_path.is_file() else None,
                env_lighting=env_lighting,
                method=str(static_info.get("method", "gaussian_wrapping")),
                gravity_aligned=bool(static_info.get("gravity_aligned", False)),
            )

        # Hand tracks
        for side in ("left", "right"):
            prefix = f"hand_{side}_"
            if f"{prefix}is_valid" not in arrays:
                continue
            h_valid = arrays[f"{prefix}is_valid"].astype(bool)
            if not h_valid.any():
                continue
            writer.write_hand_track(
                side,
                arrays[f"{prefix}wrist_to_world_transform"],
                valid=h_valid,
                betas=arrays.get(f"{prefix}betas"),
                wrist_orient_cam=arrays.get(f"{prefix}wrist_orient_in_camera"),
                wrist_trans_cam=arrays.get(f"{prefix}wrist_trans_in_camera"),
                finger_pose=arrays.get(f"{prefix}finger_pose"),
                scale=arrays.get(f"{prefix}scale"),
            )

        # Contacts from contacts.npz if present
        contacts_npz = src_root / "contacts.npz"
        if contacts_npz.is_file():
            with np.load(contacts_npz, allow_pickle=False) as cdata:
                rows_frame: list[int] = []
                rows_side: list[str] = []
                rows_active: list[bool] = []
                rows_score: list[float] = []
                rows_pen_mm: list[float] = []
                rows_gap_mm: list[float] = []
                rows_targets: list[list[list[float]]] = []
                rows_normals: list[list[list[float]]] = []
                rows_weights: list[list[float]] = []
                for side in ("left", "right"):
                    if f"{side}_contact" not in cdata:
                        continue
                    active = cdata[f"{side}_contact"].astype(bool)
                    score = cdata.get(f"{side}_score", np.zeros(n_frames, dtype=np.float32))
                    pen_m = cdata.get(f"{side}_penetration_m", np.zeros(n_frames, dtype=np.float32))
                    gap_m = cdata.get(f"{side}_gap_m", np.zeros(n_frames, dtype=np.float32))
                    w_arr = cdata.get(f"{side}_weight")
                    t_arr = cdata.get(f"{side}_target_object")
                    n_arr = cdata.get(f"{side}_normal_object")
                    for fidx in range(n_frames):
                        rows_frame.append(fidx)
                        rows_side.append(side)
                        rows_active.append(bool(active[fidx]))
                        rows_score.append(float(score[fidx]))
                        rows_pen_mm.append(float(pen_m[fidx]) * 1000.0)
                        rows_gap_mm.append(float(gap_m[fidx]) * 1000.0)
                        if w_arr is not None and active[fidx]:
                            ids = np.flatnonzero(w_arr[fidx] > 0)
                            rows_targets.append(t_arr[fidx, ids].tolist() if t_arr is not None else [])
                            rows_normals.append(n_arr[fidx, ids].tolist() if n_arr is not None else [])
                            rows_weights.append(w_arr[fidx, ids].tolist())
                        else:
                            rows_targets.append([])
                            rows_normals.append([])
                            rows_weights.append([])
                if rows_frame:
                    writer.write_contacts(
                        {
                            "frame_index": np.asarray(rows_frame, dtype=np.int32),
                            "side": rows_side,
                            "active": np.asarray(rows_active, dtype=bool),
                            "score": np.asarray(rows_score, dtype=np.float32),
                            "penetration_mm": np.asarray(rows_pen_mm, dtype=np.float32),
                            "gap_mm": np.asarray(rows_gap_mm, dtype=np.float32),
                            "target_points_json": [json.dumps(x) for x in rows_targets],
                            "normal_vectors_json": [json.dumps(x) for x in rows_normals],
                            "weights_json": [json.dumps(x) for x in rows_weights],
                        }
                    )

        if source_video_path is not None and Path(source_video_path).is_file():
            writer.add_raw_asset("source_video", source_video_path, dest_name="source_video.mp4")

        return writer.commit()


def h2s_to_legacy_bundle(
    h2s_dir: str | Path,
    output_dir: str | Path,
    *,
    object_id: str | None = None,
) -> Path:
    """Export a Scene Dataset v2 (``.h2s``) back to a legacy ``result/`` bundle."""
    reader = SceneDatasetReader(h2s_dir)
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    c2w, cam_valid = reader.load_camera_track()
    n_frames = len(c2w)
    w2c = np.linalg.inv(c2w)

    obj_asset = (
        next((o for o in reader.manifest.objects if o.object_id == object_id), None)
        if object_id
        else (reader.manifest.objects[0] if reader.manifest.objects else None)
    )
    if obj_asset is not None:
        obj_track = reader.load_object_track(obj_asset.object_id)
        o2w = obj_track["poses_world"]
        obj_valid = obj_track["valid"]
        obj_status = obj_track["status_enum"]
    else:
        o2w = np.tile(np.eye(4, dtype=np.float64), (n_frames, 1, 1))
        obj_valid = np.zeros((n_frames,), dtype=bool)
        obj_status = np.full((n_frames,), int(TrackingStatus.MISSING), dtype=np.int8)

    o2c = np.einsum("nij,njk->nik", w2c, o2w)
    cam = reader.manifest.camera
    arrays: dict[str, np.ndarray] = {
        "camera_to_world_transform": c2w.astype(np.float32),
        "camera_is_valid": cam_valid.astype(bool),
        "camera_intrinsics": np.array([cam.fx, cam.fy, cam.cx, cam.cy], dtype=np.float32),
        "camera_image_size": np.array([cam.width, cam.height], dtype=np.int32),
        "object_to_camera_transform": o2c.astype(np.float32),
        "object_to_world_transform": o2w.astype(np.float32),
        "object_scale": np.float32(1.0),
        "object_is_valid": obj_valid.astype(bool),
        "fps": np.float32(reader.manifest.fps),
        "frame_timestamps_sec": reader.load_timestamps().astype(np.float64),
    }

    for side in ("left", "right"):
        prefix = f"hand_{side}_"
        if f"hand_{side}" in reader.manifest.tracks:
            ht = reader.load_hand_track(side)
            h_w2w = ht["wrist_to_world"]
            h_w2c = np.einsum("nij,njk->nik", w2c, h_w2w)
            arrays[prefix + "betas"] = ht["betas"].astype(np.float32)
            arrays[prefix + "wrist_orient_in_camera"] = ht["wrist_orient_cam"].astype(np.float32)
            arrays[prefix + "wrist_trans_in_camera"] = ht["wrist_trans_cam"].astype(np.float32)
            arrays[prefix + "wrist_to_camera_transform"] = h_w2c.astype(np.float32)
            arrays[prefix + "wrist_to_world_transform"] = h_w2w.astype(np.float32)
            arrays[prefix + "finger_pose"] = ht["finger_pose"].astype(np.float32)
            arrays[prefix + "scale"] = ht["scale"].astype(np.float32)
            arrays[prefix + "is_valid"] = ht["valid"].astype(bool)
        else:
            arrays[prefix + "betas"] = np.zeros((10,), dtype=np.float32)
            arrays[prefix + "wrist_orient_in_camera"] = np.zeros((n_frames, 3), dtype=np.float32)
            arrays[prefix + "wrist_trans_in_camera"] = np.zeros((n_frames, 3), dtype=np.float32)
            arrays[prefix + "wrist_to_camera_transform"] = np.tile(np.eye(4, dtype=np.float32), (n_frames, 1, 1))
            arrays[prefix + "wrist_to_world_transform"] = np.tile(np.eye(4, dtype=np.float32), (n_frames, 1, 1))
            arrays[prefix + "finger_pose"] = np.zeros((n_frames, 15, 3), dtype=np.float32)
            arrays[prefix + "scale"] = np.ones((n_frames,), dtype=np.float32)
            arrays[prefix + "is_valid"] = np.zeros((n_frames,), dtype=bool)

    mesh_manifest: dict[str, Any] = {"mesh": "mesh.obj", "materials": [], "textures": []}
    if obj_asset is not None:
        if obj_asset.visual_obj:
            src_obj = reader.resolve(obj_asset.visual_obj)
            if src_obj and src_obj.is_file():
                shutil.copy2(src_obj, out_root / "mesh.obj")
        elif obj_asset.visual_glb:
            src_glb = reader.resolve(obj_asset.visual_glb)
            if src_glb and src_glb.is_file():
                trimesh.load(str(src_glb), force="mesh").export(str(out_root / "mesh.obj"))
        if obj_asset.visual_glb:
            src_glb = reader.resolve(obj_asset.visual_glb)
            if src_glb and src_glb.is_file():
                shutil.copy2(src_glb, out_root / "mesh.glb")
                mesh_manifest["glb"] = "mesh.glb"

    static_manifest: dict[str, Any] | None = None
    st = reader.manifest.static_scene
    if any([st.gaussians_spz, st.gaussians_ply, st.visual_mesh, st.collision_mesh]):
        static_manifest = {
            "method": st.method,
            "coordinate_frame": "world",
            "gravity_aligned": st.gravity_aligned,
        }
        if st.gaussians_spz:
            spz_to_ply(reader.resolve(st.gaussians_spz), out_root / "scene_gaussians.ply")
            static_manifest["gaussians_ply"] = "scene_gaussians.ply"
        elif st.gaussians_ply:
            shutil.copy2(reader.resolve(st.gaussians_ply), out_root / "scene_gaussians.ply")
            static_manifest["gaussians_ply"] = "scene_gaussians.ply"
        if st.visual_mesh:
            src_vis = reader.resolve(st.visual_mesh)
            if src_vis and src_vis.is_file():
                if src_vis.suffix.lower() in {".ply", ".obj"}:
                    dst_name = f"scene_mesh{src_vis.suffix.lower()}"
                    shutil.copy2(src_vis, out_root / dst_name)
                    key = "mesh_obj" if src_vis.suffix.lower() == ".obj" else "mesh_ply"
                    static_manifest[key] = dst_name
                else:
                    trimesh.load(str(src_vis), force="mesh").export(str(out_root / "scene_mesh.obj"))
                    static_manifest["mesh_obj"] = "scene_mesh.obj"
        if st.collision_mesh:
            src_coll = reader.resolve(st.collision_mesh)
            if src_coll and src_coll.is_file():
                if src_coll.suffix.lower() == ".obj":
                    shutil.copy2(src_coll, out_root / "scene_collision_mesh.obj")
                else:
                    trimesh.load(str(src_coll), force="mesh").export(
                        str(out_root / "scene_collision_mesh.obj")
                    )
                static_manifest["collision_mesh"] = "scene_collision_mesh.obj"

    result_npz = out_root / "result.npz"
    np.savez(result_npz, **arrays)

    tracking_modes = [
        STATUS_TO_TRACKING_MODE.get(TrackingStatus(int(s)), "missing") for s in obj_status
    ]
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "n_frames": n_frames,
        "fps": reader.manifest.fps,
        "result_npz": "result.npz",
        "camera_pose_convention": "camera_to_world",
        "mesh": mesh_manifest,
        "sources": {
            "converted_from_h2s": str(reader.root),
            "object_tracking": {"mode": tracking_modes},
        },
        "keys": sorted(arrays.keys()),
    }
    if static_manifest is not None:
        manifest["static_scene"] = static_manifest
    if reader.manifest.gravity_alignment is not None:
        manifest["gravity_alignment"] = reader.manifest.gravity_alignment

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_root
