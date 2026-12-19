# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified egocentric reconstruction entrypoint.

Runs the modernized monocular egocentric reconstruction stack:
AnyCalib -> Depth Pro 2-L -> ViDiHand2 -> SAM 3.1 -> MANO scale -> ViPE4D ->
GenIA -> Point2Pose -> EgoMatrix refinement -> optional Gaussian Wrapping
static scene reconstruction -> GeoCalib gravity alignment -> Three.js scene export.

Run from ``reconstruction/``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

_STATIC_SCENE_ASSETS = (
    "scene_mesh.ply",
    "scene_mesh.obj",
    "scene_gaussians.ply",
    "scene_collision_mesh.obj",
)

GSPLAT_DEFAULTS = {
    "epochs": 10,
    "batch_size": 4,
    "train_resolution_scale": 0.5,
    "lr_gaussians": 1e-3,
    "lr_object_pose": 1e-3,
    "lr_object_scale": 1e-3,
    "lr_hand_pose": 1e-3,
    "lr_hand_articulation": 1e-3,
    "lr_hand_shape": 1e-3,
    "lr_hand_scale": 1e-3,
    "lr_camera_pose": 1e-3,
    "init_opacity_obj": 0.5,
    "init_opacity_hand": 0.5,
    "init_opacity_bg": 0.5,
    "init_gaussian_scale_factor": 1.0,
    "w_perceptual": 1.0,
    "w_hand_object_penetration": 0.0,
    "hand_object_penetration_margin": 0.003,
    "object_sdf_resolution": 96,
    "hand_object_penetration_max_verts": 256,
    "perceptual_resize": 224,
    "lr_schedule": "cosine",
    "lr_cosine_min_factor": 0.1,
    "w_smooth_object_rot": 0.0,
    "w_smooth_object_trans": 0.0,
    "w_smooth_hand_rot": 0.0,
    "w_smooth_hand_articulation": 0.0,
    "w_smooth_hand_trans": 0.0,
    "w_smooth_camera_rot": 100.0,
    "w_smooth_camera_trans": 100.0,
    "w_vertex_smoothness": 100.0,
    "vertex_smoothness_scale": 0.01,
    "vertex_smoothness_max_vertices": 1024,
    "w_mask": 1.0,
    "w_relative_depth": 1.0,
    "render_every": 25,
    "w_smooth_hand_object_relative_rot": 0.0,
    "w_smooth_hand_object_relative_trans": 0.0,
}


def _import_run_ego_wilor() -> Callable[..., None]:
    try:
        from v2d.pipelines.run_ego_wilor import run_ego_wilor  # noqa: PLC0415
    except ModuleNotFoundError as exc:  # Direct execution before editable install.
        if exc.name not in {
            "v2d",
            "v2d.pipelines",
            "v2d.pipelines.run_ego_wilor",
        }:
            raise
        from run_ego_wilor import run_ego_wilor  # noqa: PLC0415
    return run_ego_wilor


def _import_result_bundle_tools() -> (
    tuple[Callable[..., str], Callable[..., str], Callable[..., bool]]
):
    from v2d.common.result_bundle import (  # noqa: PLC0415
        gravity_align_result_bundle,
        result_bundle_has_gravity_alignment,
        write_result_bundle,
    )

    return (
        write_result_bundle,
        gravity_align_result_bundle,
        result_bundle_has_gravity_alignment,
    )


def _import_geocalib() -> Callable[..., None]:
    from v2d.geocalib.docker.run_video_to_calibration import (  # noqa: PLC0415
        run_video_to_calibration,
    )

    return run_video_to_calibration


def _import_threejs_exporter() -> Callable[..., dict]:
    try:
        from v2d.pipelines.export_result_threejs_scene import (  # noqa: PLC0415
            export_scene,
        )
    except ModuleNotFoundError as exc:  # Direct execution before editable install.
        if exc.name not in {
            "v2d",
            "v2d.pipelines",
            "v2d.pipelines.export_result_threejs_scene",
        }:
            raise
        from export_result_threejs_scene import export_scene  # noqa: PLC0415
    return export_scene


def _has_files(directory: Path) -> bool:
    return directory.is_dir() and any(directory.iterdir())


def _step(label: str, done: bool) -> bool:
    if done:
        print(f"  [skip] {label}")
        return True
    print(f"  [run ] {label}")
    return False


def _result_bundle_done(result_dir: Path, *, require_static_scene: bool = False) -> bool:
    base_ok = (result_dir / "result.npz").is_file() and (result_dir / "mesh.obj").is_file()
    if not base_ok:
        return False
    if require_static_scene:
        return all((result_dir / name).is_file() for name in _STATIC_SCENE_ASSETS)
    return True


def _postprocess_video_path(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir).resolve()
    if args.undistort:
        return output_dir / "anycalib" / "undistorted.mp4"
    return Path(args.video).resolve()


def _copy_result_bundle(src: Path, dst: Path) -> None:
    if not _result_bundle_done(src):
        raise FileNotFoundError(f"Missing source result bundle: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.tmp.", dir=dst.parent))
    tmp_dir.rmdir()
    backup_dir: Path | None = None
    try:
        shutil.copytree(src, tmp_dir)
        if not (src / "contacts.npz").exists():
            (tmp_dir / "contacts.npz").unlink(missing_ok=True)
        if dst.exists() or dst.is_symlink():
            backup_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.old.", dir=dst.parent))
            backup_dir.rmdir()
            os.replace(dst, backup_dir)
        os.replace(tmp_dir, dst)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not dst.exists():
            os.replace(backup_dir, dst)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    else:
        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)


def _bundle_current(
    src: Path,
    dst: Path,
    *,
    require_static_scene: bool = False,
) -> bool:
    """A previously exported GS bundle cannot satisfy an EgoMatrix run."""
    if not ((dst / "result.npz").is_file() and (src / "result.npz").is_file()):
        return False
    if (src / "result.npz").stat().st_mtime_ns > (dst / "result.npz").stat().st_mtime_ns:
        return False
    if (src / "contacts.npz").is_file() != (dst / "contacts.npz").is_file():
        return False
    for asset in _STATIC_SCENE_ASSETS:
        src_has = (src / asset).is_file()
        dst_has = (dst / asset).is_file()
        if src_has != dst_has:
            return False
        if require_static_scene and not dst_has:
            return False
        if src_has and (src / asset).stat().st_mtime_ns > (dst / asset).stat().st_mtime_ns:
            return False
    return True


def _run_geocalib_postprocess(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir).resolve()
    geocalib_dir = output_dir / "geocalib"
    intrinsics_path = geocalib_dir / "intrinsics.json"
    distortion_path = geocalib_dir / "distortion.json"
    gravity_path = geocalib_dir / "gravity.json"
    calibration_path = geocalib_dir / "calibration.json"
    done = all(
        p.exists()
        for p in (intrinsics_path, distortion_path, gravity_path, calibration_path)
    )
    if not _step("GeoCalib intrinsics + gravity", done):
        geocalib_dir.mkdir(parents=True, exist_ok=True)
        run_video_to_calibration = _import_geocalib()
        run_video_to_calibration(
            video_path=str(_postprocess_video_path(args)),
            intrinsics_path=str(intrinsics_path),
            distortion_path=str(distortion_path),
            gravity_path=str(gravity_path),
            calibration_path=str(calibration_path),
            weights_path=args.geocalib_weights_path,
            weights=args.geocalib_weights,
            camera_model=args.geocalib_camera_model,
            num_samples=args.geocalib_num_samples,
            dev=args.dev,
        )
    return calibration_path


def _copy_stage_result(
    args: argparse.Namespace, src_result_dir: Path, suffix: str
) -> Path:
    output_dir = Path(args.output_dir).resolve()
    dst = output_dir / suffix
    require_static = bool(getattr(args, "run_static_scene", False))
    if not _step(
        f"Copy {suffix}/",
        _result_bundle_done(dst, require_static_scene=require_static)
        and _bundle_current(src_result_dir, dst, require_static_scene=require_static),
    ):
        _copy_result_bundle(src_result_dir, dst)
    return dst


def _gravity_align_stage_result(
    args: argparse.Namespace, src_result_dir: Path, suffix: str
) -> Path:
    output_dir = Path(args.output_dir).resolve()
    dst = output_dir / suffix
    _, gravity_align_result_bundle, result_bundle_has_gravity_alignment = (
        _import_result_bundle_tools()
    )
    require_static = bool(getattr(args, "run_static_scene", False))
    needs_copy = (
        not _bundle_current(src_result_dir, dst, require_static_scene=require_static)
        or not result_bundle_has_gravity_alignment(
            str(dst), target=args.gravity_align_target
        )
        or not _result_bundle_done(dst, require_static_scene=require_static)
    )
    if needs_copy:
        _copy_result_bundle(src_result_dir, dst)
    if not _step(
        f"Gravity-align {suffix}/",
        result_bundle_has_gravity_alignment(str(dst), target=args.gravity_align_target)
        and _result_bundle_done(dst, require_static_scene=require_static),
    ):
        calibration_path = _run_geocalib_postprocess(args)
        gravity_align_result_bundle(
            result_dir=str(dst),
            geocalib_calibration_path=str(calibration_path),
            target=args.gravity_align_target,
        )
    return dst


def _finalize_result_bundle(args: argparse.Namespace, base_result_dir: Path) -> Path:
    final_result_dir = base_result_dir
    if args.run_slam:
        # The pipeline already packages result/ with ViPE4D SLAM poses when
        # --run_slam is set. Keep a named copy for downstream consumers.
        final_result_dir = _copy_stage_result(args, base_result_dir, "result_slam")

    if args.run_gravity_alignment:
        suffix = (
            "result_slam_gravity_aligned"
            if args.run_slam
            else "result_gravity_aligned"
        )
        final_result_dir = _gravity_align_stage_result(args, final_result_dir, suffix)

    return final_result_dir


def _default_threejs_mano_assets_root(args: argparse.Namespace) -> Path:
    if args.threejs_mano_assets_root is not None:
        return Path(args.threejs_mano_assets_root)
    return Path(args.mano_weights or args.vidihand_weights)


def _threejs_scene_done(output_dir: Path) -> bool:
    required = ("index.html", "scene_data.js", "three.module.js", "OrbitControls.js")
    return all(
        (output_dir / name).exists() and (output_dir / name).stat().st_size > 0
        for name in required
    )


def _import_h2s_exporter() -> Callable[..., object] | None:
    for mod_name in ("v2d_dataset.legacy_adapter", "v2d.dataset.legacy_adapter"):
        try:
            mod = __import__(mod_name, fromlist=["legacy_bundle_to_h2s"])
            fn = getattr(mod, "legacy_bundle_to_h2s", None)
            if callable(fn):
                return fn
        except ModuleNotFoundError:
            continue
    return None


def _export_h2s_dataset(args: argparse.Namespace, result_dir: Path) -> Path | None:
    if not bool(getattr(args, "export_h2s_dataset", True)):
        return None
    exporter = _import_h2s_exporter()
    if exporter is None:
        print("  [skip] Export .h2s dataset (optional v2d_dataset module not installed)")
        return None
    h2s_dir = result_dir.with_name(f"{result_dir.name}.h2s")
    dataset_json = h2s_dir / "dataset.json"
    result_npz = result_dir / "result.npz"
    current = (
        dataset_json.is_file()
        and result_npz.is_file()
        and dataset_json.stat().st_mtime_ns >= result_npz.stat().st_mtime_ns
        and all(dataset_json.stat().st_mtime_ns >= p.stat().st_mtime_ns
                for p in (result_dir / "scene_gaussians.ply", result_dir / "manifest.json") if p.is_file())
    )
    if current:
        try:
            current = json.loads(dataset_json.read_text()).get("metadata", {}).get("scene_export_version") == 2
        except (OSError, ValueError):
            current = False
    if not _step(f"Export {h2s_dir.name}/", current):
        sig = inspect.signature(exporter)
        accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        kwargs: dict[str, object] = {}
        optional_args = {
            "frames_dir": Path(args.output_dir).resolve() / "frames",
            "video_path": _postprocess_video_path(args),
        }
        for key, value in optional_args.items():
            if accepts_varkw or key in sig.parameters:
                kwargs[key] = value
        exporter(result_dir, h2s_dir, **kwargs)
        print(f"Wrote H2S dataset: {h2s_dir}")
    return h2s_dir


def _export_threejs_result(args: argparse.Namespace, result_dir: Path) -> None:
    if not args.export_threejs_result:
        return
    output_dir = (
        Path(args.threejs_output_dir)
        if args.threejs_output_dir
        else result_dir / "threejs_scene"
    )
    current = (_threejs_scene_done(output_dir)
               and (output_dir / "index.html").stat().st_mtime_ns >= (result_dir / "result.npz").stat().st_mtime_ns)
    if not _step("Export Three.js result scene", current):
        export_scene = _import_threejs_exporter()
        data = export_scene(
            result_dir=result_dir,
            output_dir=output_dir,
            frames_dir=Path(args.output_dir).resolve() / "frames",
            depth_dir=Path(args.output_dir).resolve() / ("depth" if args.run_gsplat_refinement else "egomatrix/depth"),
            intrinsics_dir=Path(args.output_dir).resolve() / "intrinsics",
            frames=args.threejs_frames,
            num_frames=args.threejs_num_frames,
            depth_stride=max(1, args.threejs_depth_stride),
            max_depth_points=max(1, args.threejs_max_depth_points),
            max_depth=args.threejs_max_depth,
            max_object_faces=args.threejs_max_object_faces,
            max_scene_faces=args.threejs_max_scene_faces,
            mano_assets_root=_default_threejs_mano_assets_root(args),
        )
        print(f"Wrote Three.js scene: {output_dir / 'index.html'}")
        print(f"  frames: {data['meta']['frame_indices']}")
        print(f"  hand meshes: {data['meta']['hand_mesh_status']}")


def _add_weight_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--depth_pro2_weights",
        "--moge_weights",
        dest="depth_pro2_weights",
        default="data/weights/depth_pro2",
    )
    p.add_argument("--depth_pro2_window", type=int, default=16)
    p.add_argument("--depth_pro2_overlap", type=int, default=4)
    p.add_argument(
        "--depth_pro2_mode",
        choices=("buffered", "unbuffered"),
        default="buffered",
    )
    p.add_argument(
        "--depth_pro2_precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
    )
    p.add_argument("--sam3_weights", default="data/weights/sam3")
    p.add_argument(
        "--genia_weights",
        "--sam3d_weights",
        dest="genia_weights",
        default="data/weights/genia",
    )
    p.add_argument("--genia_max_views", type=int, default=6)
    p.add_argument("--no_genia_two_pass", action="store_true")
    p.add_argument("--genia_min_view_angle_deg", type=float, default=15.0)
    p.add_argument("--genia_static_min_angle_deg", type=float, default=8.0)
    p.add_argument(
        "--genia_depth_backend",
        choices=("auto", "gt", "moge", "map_anything", "loopmap"),
        default="auto",
    )
    p.add_argument(
        "--genia_low_vram", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument("--genia_icp", action="store_true")
    p.add_argument("--point2pose_weights", default="data/weights/point2pose")
    p.add_argument("--anycalib_weights", default="data/weights/anycalib")
    p.add_argument(
        "--vipe4d_weights",
        "--slam_weights",
        dest="vipe4d_weights",
        default="data/weights/vipe4d",
    )
    p.add_argument("--geocalib_weights_path", default="data/weights/geocalib")
    p.add_argument("--vidihand_weights", default="data/weights/vidihand")
    p.add_argument("--mano_weights", default=None)


def _add_gsplat_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("gsplat refinement")
    g.add_argument(
        "--gsplat_refine_epochs", type=int, default=GSPLAT_DEFAULTS["epochs"]
    )
    g.add_argument(
        "--gsplat_refine_batch_size", type=int, default=GSPLAT_DEFAULTS["batch_size"]
    )
    g.add_argument(
        "--gsplat_refine_train_resolution_scale",
        type=float,
        default=GSPLAT_DEFAULTS["train_resolution_scale"],
    )
    g.add_argument(
        "--gsplat_refine_lr_gaussians",
        type=float,
        default=GSPLAT_DEFAULTS["lr_gaussians"],
    )
    g.add_argument(
        "--gsplat_refine_lr_object_pose",
        type=float,
        default=GSPLAT_DEFAULTS["lr_object_pose"],
    )
    g.add_argument(
        "--gsplat_refine_lr_object_scale",
        type=float,
        default=GSPLAT_DEFAULTS["lr_object_scale"],
    )
    g.add_argument(
        "--gsplat_refine_lr_hand_pose",
        type=float,
        default=GSPLAT_DEFAULTS["lr_hand_pose"],
    )
    g.add_argument(
        "--gsplat_refine_lr_hand_articulation",
        type=float,
        default=GSPLAT_DEFAULTS["lr_hand_articulation"],
    )
    g.add_argument(
        "--gsplat_refine_lr_hand_shape",
        type=float,
        default=GSPLAT_DEFAULTS["lr_hand_shape"],
    )
    g.add_argument(
        "--gsplat_refine_lr_hand_scale",
        type=float,
        default=GSPLAT_DEFAULTS["lr_hand_scale"],
    )
    g.add_argument(
        "--gsplat_refine_lr_camera_pose",
        type=float,
        default=GSPLAT_DEFAULTS["lr_camera_pose"],
    )
    g.add_argument(
        "--gsplat_refine_init_opacity_obj",
        type=float,
        default=GSPLAT_DEFAULTS["init_opacity_obj"],
    )
    g.add_argument(
        "--gsplat_refine_init_opacity_hand",
        type=float,
        default=GSPLAT_DEFAULTS["init_opacity_hand"],
    )
    g.add_argument(
        "--gsplat_refine_init_opacity_bg",
        type=float,
        default=GSPLAT_DEFAULTS["init_opacity_bg"],
    )
    g.add_argument(
        "--gsplat_refine_init_gaussian_scale_factor",
        type=float,
        default=GSPLAT_DEFAULTS["init_gaussian_scale_factor"],
    )
    g.add_argument(
        "--gsplat_refine_w_perceptual",
        type=float,
        default=GSPLAT_DEFAULTS["w_perceptual"],
    )
    g.add_argument(
        "--gsplat_refine_w_hand_object_penetration",
        type=float,
        default=GSPLAT_DEFAULTS["w_hand_object_penetration"],
    )
    g.add_argument(
        "--gsplat_refine_hand_object_penetration_margin",
        type=float,
        default=GSPLAT_DEFAULTS["hand_object_penetration_margin"],
    )
    g.add_argument(
        "--gsplat_refine_object_sdf_resolution",
        type=int,
        default=GSPLAT_DEFAULTS["object_sdf_resolution"],
    )
    g.add_argument(
        "--gsplat_refine_hand_object_penetration_max_verts",
        type=int,
        default=GSPLAT_DEFAULTS["hand_object_penetration_max_verts"],
    )
    g.add_argument(
        "--gsplat_refine_perceptual_resize",
        type=int,
        default=GSPLAT_DEFAULTS["perceptual_resize"],
    )
    g.add_argument(
        "--gsplat_refine_lr_schedule",
        choices=("constant", "cosine"),
        default=GSPLAT_DEFAULTS["lr_schedule"],
    )
    g.add_argument(
        "--gsplat_refine_lr_cosine_min_factor",
        type=float,
        default=GSPLAT_DEFAULTS["lr_cosine_min_factor"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_object_rot",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_object_rot"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_object_trans",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_object_trans"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_hand_rot",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_hand_rot"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_hand_articulation",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_hand_articulation"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_hand_trans",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_hand_trans"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_camera_rot",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_camera_rot"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_camera_trans",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_camera_trans"],
    )
    g.add_argument(
        "--gsplat_refine_w_vertex_smoothness",
        type=float,
        default=GSPLAT_DEFAULTS["w_vertex_smoothness"],
        help="Weight for world-space vertex acceleration smoothness. 0 disables.",
    )
    g.add_argument(
        "--gsplat_refine_vertex_smoothness_scale",
        type=float,
        default=GSPLAT_DEFAULTS["vertex_smoothness_scale"],
        help="Metric tolerance in meters used to normalize vertex acceleration.",
    )
    g.add_argument(
        "--gsplat_refine_vertex_smoothness_max_vertices",
        type=int,
        default=GSPLAT_DEFAULTS["vertex_smoothness_max_vertices"],
        help="Max vertices sampled per object/hand for vertex smoothness. <=0 uses all.",
    )
    g.add_argument(
        "--gsplat_refine_w_mask", type=float, default=GSPLAT_DEFAULTS["w_mask"]
    )
    g.add_argument(
        "--gsplat_refine_w_relative_depth",
        type=float,
        default=GSPLAT_DEFAULTS["w_relative_depth"],
    )
    g.add_argument(
        "--gsplat_refine_render_every",
        type=int,
        default=GSPLAT_DEFAULTS["render_every"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_hand_object_relative_rot",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_hand_object_relative_rot"],
    )
    g.add_argument(
        "--gsplat_refine_w_smooth_hand_object_relative_trans",
        type=float,
        default=GSPLAT_DEFAULTS["w_smooth_hand_object_relative_trans"],
    )
    g.add_argument("--gsplat_refine_mask_background", action="store_true")
    g.add_argument("--gsplat_refine_debug_frame", type=int, default=None)
    g.add_argument(
        "--gsplat_refine_vgg_weights_path",
        default="data/weights/gsplat_refinement/vgg16-397923af.pth",
        help="Local VGG16 ImageNet checkpoint provisioned by reconstruction setup.",
    )


def _add_gaussian_wrapping_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("gaussian wrapping static scene reconstruction")
    g.add_argument(
        "--gw_rasterizer",
        choices=("ours", "radegs"),
        default="ours",
        help="Gaussian Wrapping rasterizer ('ours' median-depth or 'radegs').",
    )
    g.add_argument("--gw_iterations", type=int, default=30000)
    g.add_argument(
        "--gw_resolution",
        type=int,
        default=-1,
        help="Image downscale factor (-1 auto <=1600px, or 1/2/4/8).",
    )
    g.add_argument("--gw_max_gaussians", type=int, default=6000000)
    g.add_argument("--gw_isosurface_value", type=float, default=0.0)
    g.add_argument("--gw_no_postprocess", action="store_true")
    g.add_argument("--gw_no_refine_texture", action="store_true")
    g.add_argument("--gw_texture_iterations", type=int, default=1000)
    g.add_argument(
        "--gw_use_pam",
        action="store_true",
        help="Run Primal Adaptive Meshing refinement after pivot extraction (requires --gw_rasterizer ours).",
    )
    g.add_argument("--gw_pam_max_points", type=int, default=1000000)
    g.add_argument("--gw_pam_bounding_box_scaling", type=float, default=1.0)
    g.add_argument("--gw_pam_bounding_box_file", default=None)
    g.add_argument("--gw_frame_stride", type=int, default=1)
    g.add_argument("--gw_max_frames", type=int, default=200)
    g.add_argument("--gw_depth_stride", type=int, default=5)
    g.add_argument("--gw_voxel_size", type=float, default=0.01)
    g.add_argument("--gw_max_init_points", type=int, default=200000)
    g.add_argument("--gw_mask_dilation_px", type=int, default=15)
    g.add_argument("--gw_no_static_masks", action="store_true")
    g.add_argument("--gw_no_exposure_compensation", action="store_true")
    g.add_argument("--gw_target_collision_faces", type=int, default=50000)
    g.add_argument("--gw_data_device", choices=("cpu", "cuda"), default="cpu")
    g.add_argument(
        "--gw_difix_enhance",
        action="store_true",
        default=False,
        help="Enhance Gaussian Wrapping novel-view textures with DIFIX3D+ when supported.",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the reconstruction pipeline."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--video", "--video_path", dest="video", required=True, help="Input MP4 video."
    )
    p.add_argument("--object_prompt", "--prompt", dest="object_prompt", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--object_mesh", "--object_mesh_path", dest="object_mesh", default=None
    )
    p.add_argument(
        "--skip_object_scale_estimation",
        action="store_true",
        help="For --object_mesh, trust the provided mesh scale and skip Depth Pro 2-L/Point2Pose scale estimation.",
    )
    p.add_argument(
        "--hand_tracking",
        choices=("vidihand",),
        default="vidihand",
        help="3D hand tracking backend (default: vidihand).",
    )
    p.add_argument(
        "--segmentation_backend",
        choices=("sam3",),
        default="sam3",
        help="Video segmentation backend (default: sam3 using SAM 3.1 facebook/sam3.1 from ModelScope).",
    )
    p.add_argument("--vidihand_mode", default="autoregressive", choices=("autoregressive", "independent"))
    p.add_argument("--vidihand_decode", default="clip", choices=("clip", "per_window"))
    p.add_argument("--vidihand_resize", type=int, default=480)
    p.add_argument("--reference_frame", type=int, default=0)
    p.add_argument("--undistort", action="store_true")
    p.add_argument(
        "--run_slam",
        "--run_vipe4d",
        "--run_droid_slam",
        dest="run_slam",
        action="store_true",
        help="Run ViPE4D monocular SLAM (scale-aligned to Depth Pro 2-L depth on static pixels).",
    )
    p.add_argument("--run_gravity_alignment", action="store_true")
    p.add_argument("--run_gsplat_refinement", action="store_true",
                   help="Use the legacy 2DGS pipeline instead of EgoMatrix.")
    contact = p.add_mutually_exclusive_group()
    contact.add_argument("--haco_root", help="Provisioned HACO_RELEASE checkout with HaMeR checkpoint.")
    contact.add_argument("--haco_npz", help="Frame-aligned per-vertex HACO probabilities (right/left).")
    p.add_argument("--egomatrix_coarse_steps", type=int, default=45)
    p.add_argument("--egomatrix_local_steps", type=int, default=1000)
    p.add_argument(
        "--run_static_scene",
        "--run_scene_reconstruction",
        dest="run_static_scene",
        action="store_true",
        help="Reconstruct the static background scene mesh and Gaussians with Gaussian Wrapping.",
    )
    p.add_argument("--export_threejs_result", action="store_true")
    p.add_argument(
        "--export_h2s_dataset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit a unified <final_result_dir>.h2s dataset bundle via v2d_dataset when installed.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dev", action="store_true")

    p.add_argument("--min_iou", type=float, default=0.1)
    p.add_argument("--mask_min_pixels", type=int, default=256)
    p.add_argument("--interp_betas", choices=("fixed", "interp"), default="fixed")
    p.add_argument("--interp_max_gap_frames", type=int, default=15)

    p.add_argument(
        "--geocalib_weights", choices=("pinhole", "distorted"), default="pinhole"
    )
    p.add_argument(
        "--geocalib_camera_model",
        choices=("pinhole", "simple_radial", "radial", "simple_divisional"),
        default="pinhole",
    )
    p.add_argument("--geocalib_num_samples", type=int, default=8)
    p.add_argument("--use_geocalib_intrinsics", action="store_true")
    p.add_argument(
        "--gravity_align_target",
        choices=("z_up", "z_down", "y_up", "y_down", "x_up", "x_down"),
        default="z_up",
    )

    p.add_argument("--bg_init_stride", type=int, default=10)
    p.add_argument("--bg_voxel_size", type=float, default=0.005)
    p.add_argument("--bg_max_points", type=int, default=100000)

    p.add_argument("--threejs_output_dir", default=None)
    p.add_argument("--threejs_frames", default=None)
    p.add_argument("--threejs_num_frames", type=int, default=8)
    p.add_argument("--threejs_depth_stride", type=int, default=24)
    p.add_argument("--threejs_max_depth_points", type=int, default=2500)
    p.add_argument("--threejs_max_depth", type=float, default=8.0)
    p.add_argument("--threejs_max_object_faces", type=int, default=20000)
    p.add_argument("--threejs_max_scene_faces", type=int, default=40000)
    p.add_argument("--threejs_mano_assets_root", default=None)

    _add_weight_args(p)
    _add_gsplat_args(p)
    _add_gaussian_wrapping_args(p)
    return p.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.run_gsplat_refinement and (args.haco_npz or args.haco_root):
        raise ValueError("HACO requires EgoMatrix")
    if args.haco_npz and not Path(args.haco_npz).is_file():
        raise FileNotFoundError(args.haco_npz)
    if min(args.egomatrix_coarse_steps, args.egomatrix_local_steps) < 1:
        raise ValueError("EgoMatrix step counts must be positive")
    if args.object_mesh is not None:
        args.object_mesh = os.path.abspath(args.object_mesh)
        if not os.path.isfile(args.object_mesh):
            raise FileNotFoundError(f"Object mesh not found: {args.object_mesh}")
        if args.skip_object_scale_estimation:
            print("INFO: --object_mesh will use the provided mesh scale directly.")
        else:
            print(
                "INFO: --object_mesh will skip GenIA mesh generation but still run "
                "Depth Pro 2-L/Point2Pose object scale estimation. Pass "
                "--skip_object_scale_estimation to trust the provided scale directly."
            )
    elif args.skip_object_scale_estimation:
        print(
            "WARNING: --skip_object_scale_estimation has no effect without --object_mesh."
        )


def _run_vidihand(args: argparse.Namespace) -> Path:
    run_ego_wilor = _import_run_ego_wilor()
    run_ego_wilor(
        video_path=args.video,
        output_dir=args.output_dir,
        segmentation_backend=args.segmentation_backend,
        sam3_weights=args.sam3_weights,
        sam2_weights=args.sam3_weights,  # required compatibility argument in run_ego_wilor
        reference_frame=args.reference_frame,
        undistort=args.undistort,
        anycalib_weights=args.anycalib_weights,
        run_geocalib=args.run_gravity_alignment and not args.run_gsplat_refinement,
        geocalib_weights_path=args.geocalib_weights_path,
        geocalib_weights=args.geocalib_weights,
        geocalib_camera_model=args.geocalib_camera_model,
        geocalib_num_samples=args.geocalib_num_samples,
        use_geocalib_intrinsics=args.use_geocalib_intrinsics,
        gravity_align=False,
        gravity_align_target=args.gravity_align_target,
        depth_pro2_weights=args.depth_pro2_weights,
        depth_pro2_window=args.depth_pro2_window,
        depth_pro2_overlap=args.depth_pro2_overlap,
        depth_pro2_mode=args.depth_pro2_mode,
        depth_pro2_precision=args.depth_pro2_precision,
        min_iou=args.min_iou,
        mask_min_pixels=args.mask_min_pixels,
        interp_betas=args.interp_betas,
        interp_max_gap_frames=args.interp_max_gap_frames,
        object_prompt=args.object_prompt,
        object_mesh_path=args.object_mesh,
        skip_object_scale_estimation=args.skip_object_scale_estimation,
        genia_weights=args.genia_weights,
        genia_max_views=args.genia_max_views,
        genia_two_pass=not args.no_genia_two_pass,
        genia_min_view_angle_deg=args.genia_min_view_angle_deg,
        genia_static_min_angle_deg=args.genia_static_min_angle_deg,
        genia_depth_backend=args.genia_depth_backend,
        genia_low_vram=args.genia_low_vram,
        genia_icp=args.genia_icp,
        point2pose_weights=args.point2pose_weights,
        run_slam=args.run_slam,
        vipe4d_weights=args.vipe4d_weights,
        bg_init_stride=args.bg_init_stride,
        bg_voxel_size=args.bg_voxel_size,
        bg_max_points=args.bg_max_points,
        hand_pose_source="vidihand",
        run_hamer_pass=False,
        vidihand_weights=args.vidihand_weights,
        vidihand_mano_dir=args.mano_weights,
        vidihand_mode=args.vidihand_mode,
        vidihand_decode=args.vidihand_decode,
        vidihand_resize=args.vidihand_resize,
        egomatrix=not args.run_gsplat_refinement,
        haco_npz=args.haco_npz,
        haco_root=args.haco_root,
        egomatrix_coarse_steps=args.egomatrix_coarse_steps,
        egomatrix_local_steps=args.egomatrix_local_steps,
        run_refinement=False,
        run_refinement_simple=args.run_gsplat_refinement,
        simple_refinement_epochs=args.gsplat_refine_epochs,
        simple_refinement_batch_size=args.gsplat_refine_batch_size,
        simple_refinement_train_resolution_scale=args.gsplat_refine_train_resolution_scale,
        simple_refinement_lr_gaussians=args.gsplat_refine_lr_gaussians,
        simple_refinement_lr_object_pose=args.gsplat_refine_lr_object_pose,
        simple_refinement_lr_object_scale=args.gsplat_refine_lr_object_scale,
        simple_refinement_lr_hand_pose=args.gsplat_refine_lr_hand_pose,
        simple_refinement_lr_hand_articulation=args.gsplat_refine_lr_hand_articulation,
        simple_refinement_lr_hand_shape=args.gsplat_refine_lr_hand_shape,
        simple_refinement_lr_hand_scale=args.gsplat_refine_lr_hand_scale,
        simple_refinement_lr_camera_pose=args.gsplat_refine_lr_camera_pose,
        simple_refinement_lr_schedule=args.gsplat_refine_lr_schedule,
        simple_refinement_lr_cosine_min_factor=args.gsplat_refine_lr_cosine_min_factor,
        simple_refinement_w_smooth_object_rot=args.gsplat_refine_w_smooth_object_rot,
        simple_refinement_w_smooth_object_trans=args.gsplat_refine_w_smooth_object_trans,
        simple_refinement_w_smooth_hand_rot=args.gsplat_refine_w_smooth_hand_rot,
        simple_refinement_w_smooth_hand_articulation=args.gsplat_refine_w_smooth_hand_articulation,
        simple_refinement_w_smooth_hand_trans=args.gsplat_refine_w_smooth_hand_trans,
        simple_refinement_w_smooth_hand_object_relative_rot=args.gsplat_refine_w_smooth_hand_object_relative_rot,
        simple_refinement_w_smooth_hand_object_relative_trans=args.gsplat_refine_w_smooth_hand_object_relative_trans,
        simple_refinement_w_smooth_camera_rot=args.gsplat_refine_w_smooth_camera_rot,
        simple_refinement_w_smooth_camera_trans=args.gsplat_refine_w_smooth_camera_trans,
        simple_refinement_w_vertex_smoothness=args.gsplat_refine_w_vertex_smoothness,
        simple_refinement_vertex_smoothness_scale=args.gsplat_refine_vertex_smoothness_scale,
        simple_refinement_vertex_smoothness_max_vertices=args.gsplat_refine_vertex_smoothness_max_vertices,
        simple_refinement_w_mask=args.gsplat_refine_w_mask,
        simple_refinement_w_relative_depth=args.gsplat_refine_w_relative_depth,
        simple_refinement_w_perceptual=args.gsplat_refine_w_perceptual,
        simple_refinement_vgg_weights_path=args.gsplat_refine_vgg_weights_path,
        simple_refinement_perceptual_resize=args.gsplat_refine_perceptual_resize,
        simple_refinement_w_hand_object_penetration=args.gsplat_refine_w_hand_object_penetration,
        simple_refinement_hand_object_penetration_margin=args.gsplat_refine_hand_object_penetration_margin,
        simple_refinement_object_sdf_resolution=args.gsplat_refine_object_sdf_resolution,
        simple_refinement_hand_object_penetration_max_verts=args.gsplat_refine_hand_object_penetration_max_verts,
        simple_refinement_mask_background=args.gsplat_refine_mask_background,
        simple_refinement_render_every=args.gsplat_refine_render_every,
        simple_refinement_debug_frame=args.gsplat_refine_debug_frame,
        init_opacity_obj=args.gsplat_refine_init_opacity_obj,
        init_opacity_hand=args.gsplat_refine_init_opacity_hand,
        init_opacity_bg=args.gsplat_refine_init_opacity_bg,
        init_gaussian_scale_factor=args.gsplat_refine_init_gaussian_scale_factor,
        run_static_scene=args.run_static_scene,
        gw_rasterizer=args.gw_rasterizer,
        gw_iterations=args.gw_iterations,
        gw_resolution=args.gw_resolution,
        gw_max_gaussians=args.gw_max_gaussians,
        gw_isosurface_value=args.gw_isosurface_value,
        gw_postprocess=not args.gw_no_postprocess,
        gw_refine_texture=not args.gw_no_refine_texture,
        gw_texture_iterations=args.gw_texture_iterations,
        gw_use_pam=args.gw_use_pam,
        gw_pam_max_points=args.gw_pam_max_points,
        gw_pam_bounding_box_scaling=args.gw_pam_bounding_box_scaling,
        gw_pam_bounding_box_file=args.gw_pam_bounding_box_file,
        gw_frame_stride=args.gw_frame_stride,
        gw_max_frames=args.gw_max_frames,
        gw_depth_stride=args.gw_depth_stride,
        gw_voxel_size=args.gw_voxel_size,
        gw_max_init_points=args.gw_max_init_points,
        gw_mask_dilation_px=args.gw_mask_dilation_px,
        gw_use_static_masks=not args.gw_no_static_masks,
        gw_exposure_compensation=not args.gw_no_exposure_compensation,
        gw_target_collision_faces=args.gw_target_collision_faces,
        gw_data_device=args.gw_data_device,
        gw_difix_enhance=getattr(args, "gw_difix_enhance", False),
        dev=args.dev,
    )
    return _finalize_result_bundle(
        args,
        Path(args.output_dir).resolve() / "result",
    )


def run_from_args(args: argparse.Namespace) -> None:
    """Run the reconstruction pipeline from parsed arguments."""
    _validate_args(args)
    final_result_dir = _run_vidihand(args)
    _export_h2s_dataset(args, final_result_dir)
    _export_threejs_result(args, final_result_dir)
    print(f"  final_result_bundle: {final_result_dir}/")


def main() -> None:
    """Run the reconstruction command-line entrypoint."""
    run_from_args(parse_args())


if __name__ == "__main__":
    main()
