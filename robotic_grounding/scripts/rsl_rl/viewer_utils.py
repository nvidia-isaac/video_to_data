"""Shared visualizer and video-recording utilities for Isaac Lab 3.0 scripts."""

from __future__ import annotations

import os


def _all_visualizer_cfgs(env_cfg) -> list:
    """Return all configured visualizer configs on ``env_cfg.sim``."""
    sim_cfg = getattr(env_cfg, "sim", None)
    if sim_cfg is None:
        return []
    cfgs = list(getattr(sim_cfg, "visualizer_cfgs", None) or [])
    default_cfg = getattr(sim_cfg, "default_visualizer_cfg", None)
    if default_cfg is not None:
        cfgs.append(default_cfg)
    return cfgs


def set_visualizer_env_index(env_cfg, env_index: int, *, clamp: bool = False) -> None:
    """Set or clamp ``origin_env_index`` on any visualizer config that defines it."""
    for cfg in _all_visualizer_cfgs(env_cfg):
        if hasattr(cfg, "origin_env_index"):
            if clamp:
                cfg.origin_env_index = min(cfg.origin_env_index, env_index)
            else:
                cfg.origin_env_index = env_index


def configure_video_recording(
    env_cfg,
    output_dir: str,
    video_length: int,
    *,
    video_interval: int = 0,
    filename_prefix: str = "clip",
) -> list:
    """Configure Isaac Lab 3.0 ``VideoRecorderCfg`` on ``env_cfg``."""
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    os.makedirs(output_dir, exist_ok=True)
    sim_cfg = getattr(env_cfg, "sim", None)
    source = "visualizer"

    if sim_cfg is not None:
        no_capture = {"rerun", "viser"}
        concrete = [
            cfg
            for cfg in _all_visualizer_cfgs(env_cfg)
            if getattr(cfg, "visualizer_type", None) not in (None, *no_capture)
        ]
        if concrete:
            source = f"visualizer:{concrete[0].visualizer_type}"
        else:
            from isaaclab_visualizers.kit import KitVisualizerCfg

            default_cfg = getattr(sim_cfg, "default_visualizer_cfg", None)
            kit_kwargs: dict = {"headless": True}
            if default_cfg is not None:
                if hasattr(default_cfg, "eye"):
                    kit_kwargs["eye"] = default_cfg.eye
                if hasattr(default_cfg, "lookat"):
                    kit_kwargs["lookat"] = default_cfg.lookat
            if not isinstance(getattr(sim_cfg, "visualizer_cfgs", None), list):
                sim_cfg.visualizer_cfgs = []
            sim_cfg.visualizer_cfgs.append(KitVisualizerCfg(**kit_kwargs))
            source = "visualizer:kit"

    recorders = [
        VideoRecorderCfg(
            source=source,
            output_dir=output_dir,
            video_length=video_length,
            video_interval=video_interval,
            output_filename_prefix=filename_prefix,
        )
    ]
    env_cfg.video_recorders = recorders
    return recorders


def autoframe_viewer(env_cfg, motion_file: str) -> None:
    """Set visualizer eye/lookat from the motion file's actual bounding box.

    Reads object_body_position and robot_{side}_wrist_position from the parquet,
    computes the scene centroid + extent, and positions the camera at a
    135°-azimuth / ~30°-elevation offset with a 6 m minimum distance so the
    cloned env grid stays visible in training video. Falls back silently if the
    parquet is missing or the required fields are absent.
    """
    import logging

    import numpy as np
    import pyarrow.parquet as pq
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.visualizers import VisualizerCfg

    logger = logging.getLogger(__name__)

    if not isinstance(env_cfg, ManagerBasedRLEnvCfg):
        return
    try:
        data = pq.read_table(motion_file).to_pydict()
        pts = []
        obj = data.get("object_body_position", [None])[0]
        if obj:
            pts.append(np.asarray(obj).reshape(-1, 3))
        for side in ("right", "left"):
            wrist = data.get(f"robot_{side}_wrist_position", [None])[0]
            if wrist:
                pts.append(np.asarray(wrist).reshape(-1, 3))
        if not pts:
            return
        all_pts = np.concatenate(pts, axis=0)
        lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
        center = 0.5 * (lo + hi)
        extent = max(float(np.linalg.norm(hi - lo)), 0.3)
        dist = max(2.5 * extent, 6.0)
        eye = center + dist * np.array([-0.60, 0.60, 0.57])
        lookat_tuple = tuple(float(c) for c in center)
        eye_tuple = tuple(float(c) for c in eye)
        if env_cfg.sim.default_visualizer_cfg is None:
            env_cfg.sim.default_visualizer_cfg = VisualizerCfg(
                eye=eye_tuple, lookat=lookat_tuple
            )
        else:
            env_cfg.sim.default_visualizer_cfg.lookat = lookat_tuple
            env_cfg.sim.default_visualizer_cfg.eye = eye_tuple
        for cfg in getattr(env_cfg.sim, "visualizer_cfgs", None) or []:
            if hasattr(cfg, "lookat"):
                cfg.lookat = lookat_tuple
            if hasattr(cfg, "eye"):
                cfg.eye = eye_tuple
        logger.info(f"viewer autoframe: lookat={lookat_tuple}, eye={eye_tuple}")
    except Exception as e:  # noqa: BLE001
        logging.getLogger(__name__).warning(f"viewer autoframe failed: {e}")
