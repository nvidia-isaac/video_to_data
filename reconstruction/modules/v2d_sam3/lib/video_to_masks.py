# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SAM 3.1 video-to-masks processing for v2d.

Uses Meta's SAM 3.1 Object Multiplex model (``facebook/sam3.1`` from ModelScope,
``sam3.1_multiplex.pt``) via ``facebookresearch/sam3``'s
``build_sam3_multiplex_video_predictor``. Also retains read compatibility if a
legacy ``sam3.pt`` checkpoint is explicitly provided.

Supports both SAM 3.1's native Promptable Concept Segmentation (PCS: text or
exemplar box prompts) and Promptable Visual Segmentation (PVS: instance points
or binary masks with explicit ``object_id``).

Output layout matches ``v2d_sam2``:
    ``<masks_dir>/<obj_id>/<frame_idx:06d>.png`` (uint8, 0 or 255)
or ``<masks_dir>/<obj_id>.h5`` when ``mask_extension=".h5"``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from v2d.common.datatypes import Sam2Prompts
from v2d.common.video import FrameWriter

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
_H5_EXTS = {".h5", ".hdf5"}

_predictor = None
_predictors: dict[str, Any] = {}


def _resolve_prompt_mask_path(mask_path: str, prompts_path: str) -> Path:
    path = Path(mask_path)
    if not path.is_absolute():
        path = Path(prompts_path).resolve().parent / path
    return path


def _validate_prompt(prompt) -> str:
    kinds = []
    if prompt.text:
        kinds.append("text")
    if prompt.mask_path:
        kinds.append("mask")
    if prompt.box is not None:
        kinds.append("box")
    if prompt.points:
        kinds.append("points")
    if len(kinds) != 1:
        raise ValueError(
            "Each SAM 3.1 prompt must provide exactly one of text, mask_path, box, or "
            f"points. Got object_id={prompt.object_id}, frame_index={prompt.frame_index}, kinds={kinds}."
        )
    return kinds[0]


def _is_h5_source(video_path: str) -> str | None:
    ext = os.path.splitext(video_path)[-1].lower()
    if ext in _H5_EXTS and os.path.isfile(video_path):
        return video_path
    if not os.path.exists(video_path) and os.path.isfile(video_path + ".h5"):
        return video_path + ".h5"
    return None


def _prepare_resource(video_path: str) -> tuple[str | list[Image.Image], tuple[int, int]]:
    """Resolve input media (MP4, image dir, single image, or HDF5) for SAM 3.1."""
    h5_path = _is_h5_source(video_path)
    if h5_path is not None:
        from v2d.common.video import FrameSource

        source = FrameSource.from_path(h5_path)
        try:
            width, height = source.image_size
            frames = [Image.fromarray(np.asarray(frame)).convert("RGB") for frame in source.iter_frames()]
        finally:
            source.close()
        if not frames:
            raise FileNotFoundError(f"No frames in HDF5 source: {h5_path}")
        return frames, (int(width), int(height))

    if os.path.isdir(video_path):
        imgs = sorted(
            p for p in Path(video_path).iterdir()
            if p.suffix.lower() in _IMAGE_EXTS
        )
        if not imgs:
            raise FileNotFoundError(f"No frames in directory: {video_path}")
        with Image.open(imgs[0]) as im:
            return video_path, im.size  # (W, H)

    if os.path.isfile(video_path) and Path(video_path).suffix.lower() in _IMAGE_EXTS:
        with Image.open(video_path) as im:
            return video_path, im.size  # (W, H)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for {video_path}")
    return video_path, (width, height)


def _video_size(video_path: str) -> tuple[int, int]:
    _, size = _prepare_resource(video_path)
    return size


def _find_checkpoint(weights_dir: str) -> str:
    root = Path(weights_dir)
    if root.is_file() and root.suffix == ".pt":
        return str(root)
    for name in ("sam3.1_multiplex.pt", "sam3.pt"):
        candidate = root / name
        if candidate.is_file():
            return str(candidate)
    pts = sorted(root.glob("*.pt"))
    if pts:
        return str(pts[0])
    raise FileNotFoundError(
        f"No SAM 3.1 checkpoint (sam3.1_multiplex.pt) found in {weights_dir}. "
        "Download facebook/sam3.1 from https://www.modelscope.cn/models/facebook/sam3.1 "
        "via `python -m v2d.sam3.docker.run_download_weights --output_dir ...`."
    )


def _is_multiplex_checkpoint(ckpt_path: str) -> bool:
    return Path(ckpt_path).name != "sam3.pt"


def _fa3_available() -> bool:
    env_val = os.environ.get("SAM3_USE_FA3")
    if env_val is not None:
        return env_val.strip().lower() in {"1", "true", "yes"}
    try:
        import flash_attn_interface  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


def _get_predictor(weights_dir: str):
    global _predictor
    ckpt_path = str(Path(_find_checkpoint(weights_dir)).resolve())
    if _predictor is not None and ckpt_path in _predictors:
        return _predictors[ckpt_path]

    if _is_multiplex_checkpoint(ckpt_path):
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=ckpt_path,
            use_fa3=_fa3_available(),
            use_rope_real=True,
            compile=False,
            warm_up=False,
            async_loading_frames=False,
        )
    else:
        from sam3.model.sam3_video_predictor import Sam3VideoPredictor

        predictor = Sam3VideoPredictor(
            checkpoint_path=ckpt_path,
            video_loader_type="cv2",
        )

    _predictors[ckpt_path] = predictor
    _predictor = predictor
    return predictor


def _start_session(predictor, resource: str | list[Image.Image], offload_video_to_cpu: bool = False) -> str:
    """Start a SAM 3 / SAM 3.1 session safely across upstream init_state signatures."""
    model = getattr(predictor, "model", None)
    init_state = getattr(model, "init_state", None)
    if init_state is None or not hasattr(predictor, "_all_inference_states"):
        return predictor.start_session(resource_path=resource)["session_id"]

    sig = inspect.signature(init_state)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw or "offload_state_to_cpu" in params:
        return predictor.start_session(
            resource_path=resource,
            offload_video_to_cpu=offload_video_to_cpu,
        )["session_id"]

    init_kwargs: dict[str, Any] = {
        "resource_path": resource,
        "offload_video_to_cpu": offload_video_to_cpu,
    }
    if hasattr(predictor, "async_loading_frames") and "async_loading_frames" in params:
        init_kwargs["async_loading_frames"] = predictor.async_loading_frames
    if "use_cv2" in params:
        init_kwargs["use_cv2"] = True

    inference_state = init_state(**init_kwargs)
    session_id = str(uuid.uuid4())
    predictor._all_inference_states[session_id] = {
        "state": inference_state,
        "session_id": session_id,
        "start_time": time.time(),
        "last_use_time": time.time(),
    }
    return session_id


def _filter_call_kwargs(fn, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _to_numpy(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _extract_frame_masks(outputs: dict) -> tuple[list[int], np.ndarray, np.ndarray | None]:
    obj_ids = _to_numpy(outputs["out_obj_ids"]).reshape(-1).astype(int).tolist()
    masks = _to_numpy(outputs["out_binary_masks"])
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    probs = outputs.get("out_probs")
    probs_np = _to_numpy(probs).reshape(-1).astype(np.float64) if probs is not None else None
    return obj_ids, masks, probs_np


def _mask_box_iou(mask: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
    h, w = mask.shape[:2]
    ix0 = max(0, min(w, int(round(x0))))
    iy0 = max(0, min(h, int(round(y0))))
    ix1 = max(0, min(w, int(round(x1))))
    iy1 = max(0, min(h, int(round(y1))))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    m = mask > 0
    box_area = float((ix1 - ix0) * (iy1 - iy0))
    mask_area = float(m.sum())
    if mask_area <= 0.0:
        return 0.0
    inter = float(m[iy0:iy1, ix0:ix1].sum())
    union = box_area + mask_area - inter
    return inter / union if union > 0.0 else 0.0


def _cuda_autocast_dtype():
    is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
    if callable(is_bf16) and is_bf16():
        return getattr(torch, "bfloat16", getattr(torch, "float16", torch.float32))
    return getattr(torch, "float16", torch.float32)


def _get_session_num_frames(predictor, session_id: str) -> int | None:
    if not hasattr(predictor, "_get_session"):
        return None
    session = predictor._get_session(session_id)
    if not isinstance(session, dict):
        return None
    state = session.get("state")
    if isinstance(state, dict):
        num_frames = state.get("num_frames")
        if isinstance(num_frames, int) and num_frames > 0:
            return num_frames
    return None


def _resource_num_frames(resource: str | list[Image.Image]) -> int | None:
    if isinstance(resource, list):
        return len(resource)
    if os.path.isdir(resource):
        imgs = [p for p in Path(resource).iterdir() if p.suffix.lower() in _IMAGE_EXTS]
        return len(imgs) if imgs else None
    if os.path.isfile(resource) and Path(resource).suffix.lower() in _IMAGE_EXTS:
        return 1
    if os.path.isfile(resource):
        cap = cv2.VideoCapture(resource)
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        return n if n > 0 else None
    return None


def _load_prompt_mask(mask_path: Path, width: int, height: int) -> np.ndarray:
    with Image.open(mask_path) as im:
        gray = im.convert("L")
        if gray.size != (width, height):
            resample = getattr(Image, "Resampling", Image).NEAREST
            gray = gray.resize((width, height), resample=resample)
        return np.asarray(gray) > 0


def build_static_exclusion_prompts(
    reference_frame: int,
    existing_prompts: list | Sam2Prompts,
    extra_prompts: tuple[str, ...] | list[str] = ("person", "arm", "hand"),
    *,
    start_object_id: int | None = None,
):
    """Append PCS text prompts for dynamic foreground exclusion (person/arm/hand).

    Skips any text prompt already present (case-insensitive) and assigns fresh
    non-colliding ``object_id`` values. Preserves input container type
    (``Sam2Prompts`` vs ``list``).
    """
    is_container = isinstance(existing_prompts, Sam2Prompts)
    base_list = list(existing_prompts.prompts if is_container else existing_prompts)

    existing_texts = {
        str(p.text).strip().lower()
        for p in base_list
        if getattr(p, "text", None)
    }
    used_ids = {int(p.object_id) for p in base_list}
    next_id = (
        int(start_object_id)
        if start_object_id is not None
        else (max(used_ids) + 1 if used_ids else 1)
    )

    new_dicts: list[dict[str, Any]] = []
    for raw_text in extra_prompts:
        text = str(raw_text).strip()
        if not text or text.lower() in existing_texts:
            continue
        while next_id in used_ids:
            next_id += 1
        new_dicts.append({
            "frame_index": int(reference_frame),
            "object_id": int(next_id),
            "text": text,
        })
        used_ids.add(next_id)
        existing_texts.add(text.lower())
        next_id += 1

    added = Sam2Prompts.from_dict({"prompts": new_dicts}).prompts if new_dicts else []
    combined = base_list + added
    return Sam2Prompts(prompts=combined) if is_container else combined


def _add_multiplex_mask_prompt(
    predictor,
    session_id: str,
    frame_idx: int,
    obj_id: int,
    mask: np.ndarray,
) -> dict:
    """Seed one tracker object from an exact binary mask on SAM 3.1 multiplex."""
    model = predictor.model
    session = predictor._get_session(session_id)
    inference_state = session["state"]
    predictor._extend_expiration_time(session)

    tracker_metadata = inference_state["tracker_metadata"]
    if tracker_metadata == {}:
        tracker_metadata.update(model._initialize_metadata())

    obj_rank = model._get_gpu_id_by_obj_id(inference_state, obj_id)
    model._prepare_backbone_feats(inference_state, frame_idx, reverse=False)

    if obj_rank is None:
        num_prev_obj = int(np.sum(tracker_metadata["num_obj_per_gpu"]))
        if num_prev_obj >= model.max_num_objects:
            raise RuntimeError(
                f"Cannot add object {obj_id}: already tracking "
                f"{num_prev_obj} objects (limit {model.max_num_objects})."
            )
        obj_rank = model._assign_new_det_to_gpus(
            new_det_num=1,
            prev_workload_per_gpu=tracker_metadata["num_obj_per_gpu"],
        )[0]
        if model.rank == obj_rank:
            if model.tracker.per_obj_inference:
                sam2_state = inference_state["sam2_inference_states"][0]
            else:
                sam2_state = model._init_new_sam2_state(inference_state)
                inference_state["sam2_inference_states"].append(sam2_state)

        tracker_metadata["obj_ids_per_gpu"][obj_rank] = np.concatenate(
            [
                tracker_metadata["obj_ids_per_gpu"][obj_rank],
                np.array([obj_id], dtype=np.int64),
            ]
        )
        tracker_metadata["num_obj_per_gpu"][obj_rank] = len(
            tracker_metadata["obj_ids_per_gpu"][obj_rank]
        )
        tracker_metadata["obj_ids_all_gpu"] = np.concatenate(
            tracker_metadata["obj_ids_per_gpu"]
        )
        tracker_metadata["max_obj_id"] = max(tracker_metadata["max_obj_id"], obj_id)
        model.add_action_history(
            inference_state, "add", frame_idx=frame_idx, obj_ids=[obj_id]
        )
    else:
        if model.rank == obj_rank:
            tracker_states = model._get_sam2_inference_states_by_obj_ids(
                inference_state, [obj_id]
            )
            sam2_state = tracker_states[0]
        model.add_action_history(
            inference_state, "refine", frame_idx=frame_idx, obj_ids=[obj_id]
        )

    tracker_metadata["obj_id_to_score"][obj_id] = 1.0
    tracker_metadata["obj_id_to_sam2_score_frame_wise"][frame_idx][obj_id] = (
        torch.tensor(1.0, dtype=torch.float32, device=model.device)
    )

    if model.rank == 0:
        rank0_metadata = tracker_metadata.get("rank0_metadata", {})
        if "removed_obj_ids" in rank0_metadata:
            rank0_metadata["removed_obj_ids"].discard(obj_id)
        if "suppressed_obj_ids" in rank0_metadata:
            for fid in rank0_metadata["suppressed_obj_ids"]:
                rank0_metadata["suppressed_obj_ids"][fid].discard(obj_id)
        if "masklet_confirmation" in rank0_metadata:
            obj_ids_all_gpu = tracker_metadata["obj_ids_all_gpu"]
            obj_indices = np.where(obj_ids_all_gpu == obj_id)[0]
            if len(obj_indices) > 0:
                obj_idx = obj_indices[0]
                if obj_idx < len(rank0_metadata["masklet_confirmation"]["status"]):
                    rank0_metadata["masklet_confirmation"]["status"][obj_idx] = 1
                    rank0_metadata["masklet_confirmation"]["consecutive_det_num"][
                        obj_idx
                    ] = model.masklet_confirmation_consecutive_det_thresh

    mask_tensor = torch.as_tensor(mask > 0, dtype=torch.bool)
    if mask_tensor.dim() == 2:
        mask_batch = mask_tensor.unsqueeze(0)
    elif mask_tensor.dim() == 3 and mask_tensor.shape[0] == 1:
        mask_batch = mask_tensor
    else:
        raise ValueError(f"Expected 2D binary mask, got shape {tuple(mask_tensor.shape)}")

    new_mask_data = None
    with torch.autocast(device_type="cuda", dtype=_cuda_autocast_dtype()):
        if model.rank == obj_rank:
            _, obj_ids, _, video_res_masks = model.tracker.add_new_masks(
                inference_state=sam2_state,
                frame_idx=frame_idx,
                obj_ids=[obj_id],
                masks=mask_batch,
            )
            model.tracker.propagate_in_video_preflight(
                sam2_state, run_mem_encoder=True
            )
            if video_res_masks is not None and len(obj_ids) > 0:
                new_mask_data = (video_res_masks[obj_ids.index(obj_id)] > 0.0).to(
                    torch.bool
                )

    obj_id_to_mask = model._build_sam2_output(
        inference_state,
        frame_idx,
        {obj_id: new_mask_data} if new_mask_data is not None else None,
    )
    obj_id_to_score = tracker_metadata["obj_id_to_score"]
    suppressed_obj_ids = tracker_metadata["rank0_metadata"]["suppressed_obj_ids"][
        frame_idx
    ]
    obj_id_to_sam2_score = tracker_metadata["obj_id_to_sam2_score_frame_wise"][
        frame_idx
    ]
    out = {
        "obj_id_to_mask": obj_id_to_mask,
        "obj_id_to_score": obj_id_to_score,
        "obj_id_to_sam2_score": obj_id_to_sam2_score,
    }
    model._cache_frame_outputs(
        inference_state,
        frame_idx,
        obj_id_to_mask,
        suppressed_obj_ids=suppressed_obj_ids,
    )
    outputs = model._postprocess_output(
        inference_state, out, suppressed_obj_ids=suppressed_obj_ids
    )
    return {"frame_index": frame_idx, "outputs": outputs}


def _add_mask_prompt(
    predictor,
    session_id: str,
    frame_idx: int,
    obj_id: int,
    mask: np.ndarray,
) -> dict:
    model = getattr(predictor, "model", None)
    if model is None or hasattr(model, "add_tracker_new_mask"):
        return predictor.add_mask(
            session_id=session_id,
            frame_idx=frame_idx,
            obj_id=obj_id,
            mask=mask,
        )
    return _add_multiplex_mask_prompt(
        predictor=predictor,
        session_id=session_id,
        frame_idx=frame_idx,
        obj_id=obj_id,
        mask=mask,
    )


def _run_pcs_prompt(
    predictor,
    resource: str | list[Image.Image],
    prompt,
    kind: str,
    width: int,
    height: int,
    output_prob_thresh: float,
) -> dict[int, np.ndarray]:
    """Run SAM 3.1 PCS (text or box exemplar) for a single target object_id."""
    thresholds = [output_prob_thresh]
    for fallback in (0.3, 0.15):
        if fallback < thresholds[-1]:
            thresholds.append(fallback)

    for thresh in thresholds:
        session_id = _start_session(predictor, resource)
        try:
            if kind == "text":
                init_resp = predictor.add_prompt(
                    session_id=session_id,
                    frame_idx=prompt.frame_index,
                    text=prompt.text,
                    output_prob_thresh=thresh,
                )
            else:
                b = prompt.box
                bx = max(0.0, min(1.0, b.x0 / width))
                by = max(0.0, min(1.0, b.y0 / height))
                bw = max(1e-4, min(1.0 - bx, (b.x1 - b.x0) / width))
                bh = max(1e-4, min(1.0 - by, (b.y1 - b.y0) / height))
                init_resp = predictor.add_prompt(
                    session_id=session_id,
                    frame_idx=prompt.frame_index,
                    bounding_boxes=[[bx, by, bw, bh]],
                    bounding_box_labels=[1],
                    output_prob_thresh=thresh,
                )

            init_ids, init_masks, init_probs = _extract_frame_masks(init_resp["outputs"])
            if not init_ids:
                print(
                    f"  SAM 3.1 PCS ({kind}, obj_id={prompt.object_id}) found 0 instances at "
                    f"frame {prompt.frame_index} with thresh={thresh:.2f}; retrying lower..."
                )
                continue

            # Select the single best tracked instance matching this prompt.
            if kind == "box":
                b = prompt.box
                scores = [
                    _mask_box_iou(init_masks[i], b.x0, b.y0, b.x1, b.y1)
                    for i in range(len(init_ids))
                ]
                best_idx = int(np.argmax(scores))
            elif init_probs is not None and len(init_probs) == len(init_ids):
                best_idx = int(np.argmax(init_probs))
            else:
                areas = [float((init_masks[i] > 0).sum()) for i in range(len(init_ids))]
                best_idx = int(np.argmax(areas))

            selected_internal_id = init_ids[best_idx]
            seed_mask = (init_masks[best_idx] > 0).astype(np.uint8) * 255
            prob_str = f"{init_probs[best_idx]:.3f}" if init_probs is not None else "n/a"
            print(
                f"  SAM 3.1 PCS ({kind}, obj_id={prompt.object_id}, thresh={thresh:.2f}): "
                f"selected internal_id={selected_internal_id} of {len(init_ids)} (prob={prob_str})"
            )

            frames_out: dict[int, np.ndarray] = {prompt.frame_index: seed_mask}
            session_num_frames = _get_session_num_frames(predictor, session_id)

            # Run forward propagation first; SAM 3.1 Multiplex mutates tracker buckets during
            # forward VG propagation, which breaks an in-place reverse pass in the same session.
            prop_fwd_kwargs = _filter_call_kwargs(
                predictor.propagate_in_video,
                dict(
                    session_id=session_id,
                    propagation_direction="forward",
                    start_frame_idx=prompt.frame_index,
                    output_prob_thresh=thresh,
                    is_last_batch=True,
                ),
            )
            for resp in predictor.propagate_in_video(**prop_fwd_kwargs):
                fidx = int(resp["frame_index"])
                ids, masks, _ = _extract_frame_masks(resp["outputs"])
                if selected_internal_id in ids:
                    idx = ids.index(selected_internal_id)
                    frames_out[fidx] = (masks[idx] > 0).astype(np.uint8) * 255
                elif fidx not in frames_out:
                    frames_out[fidx] = np.zeros((height, width), dtype=np.uint8)
        finally:
            predictor.close_session(session_id=session_id)

        if prompt.frame_index > 0:
            bwd_session_id = _start_session(predictor, resource)
            bwd_succeeded = False
            try:
                if session_num_frames is None:
                    session_num_frames = _get_session_num_frames(predictor, bwd_session_id)
                if kind == "text":
                    bwd_resp = predictor.add_prompt(
                        session_id=bwd_session_id,
                        frame_idx=prompt.frame_index,
                        text=prompt.text,
                        output_prob_thresh=thresh,
                    )
                else:
                    b = prompt.box
                    bx = max(0.0, min(1.0, b.x0 / width))
                    by = max(0.0, min(1.0, b.y0 / height))
                    bw = max(1e-4, min(1.0 - bx, (b.x1 - b.x0) / width))
                    bh = max(1e-4, min(1.0 - by, (b.y1 - b.y0) / height))
                    bwd_resp = predictor.add_prompt(
                        session_id=bwd_session_id,
                        frame_idx=prompt.frame_index,
                        bounding_boxes=[[bx, by, bw, bh]],
                        bounding_box_labels=[1],
                        output_prob_thresh=thresh,
                    )
                bwd_ids, bwd_masks, _ = _extract_frame_masks(bwd_resp["outputs"])
                if bwd_ids:
                    seed_bool = seed_mask > 0
                    ious = [
                        float(np.logical_and(seed_bool, m > 0).sum())
                        / max(1.0, float(np.logical_or(seed_bool, m > 0).sum()))
                        for m in bwd_masks
                    ]
                    best_bwd_idx = int(np.argmax(ious))
                    if ious[best_bwd_idx] > 0.0:
                        bwd_selected_id = bwd_ids[best_bwd_idx]
                    elif selected_internal_id in bwd_ids:
                        bwd_selected_id = selected_internal_id
                    else:
                        bwd_selected_id = bwd_ids[best_bwd_idx]
                    prop_bwd_kwargs = _filter_call_kwargs(
                        predictor.propagate_in_video,
                        dict(
                            session_id=bwd_session_id,
                            propagation_direction="backward",
                            start_frame_idx=prompt.frame_index,
                            output_prob_thresh=thresh,
                            is_last_batch=True,
                        ),
                    )
                    for resp in predictor.propagate_in_video(**prop_bwd_kwargs):
                        fidx = int(resp["frame_index"])
                        if fidx == prompt.frame_index:
                            continue
                        bwd_succeeded = True
                        ids, masks, _ = _extract_frame_masks(resp["outputs"])
                        if bwd_selected_id in ids:
                            idx = ids.index(bwd_selected_id)
                            frames_out[fidx] = (masks[idx] > 0).astype(np.uint8) * 255
                        elif fidx not in frames_out:
                            frames_out[fidx] = np.zeros((height, width), dtype=np.uint8)
            finally:
                predictor.close_session(session_id=bwd_session_id)

            if not bwd_succeeded:
                for fidx in range(prompt.frame_index):
                    frames_out.setdefault(fidx, np.zeros((height, width), dtype=np.uint8))

        if session_num_frames is not None:
            for fidx in range(session_num_frames):
                frames_out.setdefault(fidx, np.zeros((height, width), dtype=np.uint8))

        return frames_out

    raise RuntimeError(
        f"SAM 3.1 found no instances for prompt object_id={prompt.object_id} "
        f"(kind={kind}, text={prompt.text!r}) at frame {prompt.frame_index}."
    )


def _ensure_cached_frame_outputs(predictor, session_id: str) -> None:
    """Pre-populate empty cached_frame_outputs slots for PVS-only SAM 3.1 Multiplex sessions.

    Upstream ``Sam3MultiplexTracking._build_sam2_output`` returns ``{}`` whenever
    ``frame_idx`` is absent from ``inference_state["cached_frame_outputs"]``,
    which silently drops tracker-only (PVS) masks outside the seed frame.
    """
    if not hasattr(predictor, "_get_session"):
        return
    state = predictor._get_session(session_id).get("state")
    if not isinstance(state, dict):
        return
    cached = state.get("cached_frame_outputs")
    num_frames = state.get("num_frames")
    if isinstance(cached, dict) and isinstance(num_frames, int) and num_frames > 0:
        for fidx in range(num_frames):
            cached.setdefault(fidx, {})


def _run_tracker_prompts(
    predictor,
    resource: str | list[Image.Image],
    prompts_path: str,
    prompts: list,
    width: int,
    height: int,
) -> dict[int, dict[int, np.ndarray]]:
    """Run SAM 3.1 instance tracker (PVS: points or masks) with explicit object_ids."""
    obj_frames: dict[int, dict[int, np.ndarray]] = {}
    # Group by seed frame so every object gets full bidirectional propagation from its seed frame.
    by_frame: dict[int, list] = defaultdict(list)
    for prompt in prompts:
        by_frame[int(prompt.frame_index)].append(prompt)

    for seed_frame, group in sorted(by_frame.items()):
        group_obj_ids = [int(p.object_id) for p in group]
        for oid in group_obj_ids:
            obj_frames.setdefault(oid, {})
        seen_frames: set[int] = {seed_frame}
        session_num_frames: int | None = None
        directions = ("forward", "backward") if seed_frame > 0 else ("forward",)
        for direction in directions:
            session_id = _start_session(predictor, resource)
            _ensure_cached_frame_outputs(predictor, session_id)
            if session_num_frames is None:
                session_num_frames = _get_session_num_frames(predictor, session_id)
            try:
                for prompt in group:
                    if prompt.mask_path:
                        mask_path = _resolve_prompt_mask_path(prompt.mask_path, prompts_path)
                        mask = _load_prompt_mask(mask_path, width=width, height=height)
                        resp = _add_mask_prompt(
                            predictor=predictor,
                            session_id=session_id,
                            frame_idx=seed_frame,
                            obj_id=int(prompt.object_id),
                            mask=mask,
                        )
                    else:
                        pts = [[p.x / width, p.y / height] for p in prompt.points]
                        labels = list(prompt.point_labels) if prompt.point_labels else [1] * len(pts)
                        resp = predictor.add_prompt(
                            session_id=session_id,
                            frame_idx=seed_frame,
                            points=pts,
                            point_labels=labels,
                            obj_id=int(prompt.object_id),
                            rel_coordinates=True,
                        )
                    if direction == "forward":
                        ids, masks, _ = _extract_frame_masks(resp["outputs"])
                        for i, oid in enumerate(ids):
                            obj_frames.setdefault(int(oid), {})[seed_frame] = (
                                (masks[i] > 0).astype(np.uint8) * 255
                            )
                        obj_frames.setdefault(int(prompt.object_id), {}).setdefault(
                            seed_frame, np.zeros((height, width), dtype=np.uint8)
                        )

                prop_kwargs = _filter_call_kwargs(
                    predictor.propagate_in_video,
                    dict(
                        session_id=session_id,
                        propagation_direction=direction,
                        start_frame_idx=seed_frame,
                        force_tracker_propagation=True,
                        is_last_batch=True,
                    ),
                )
                for resp in predictor.propagate_in_video(**prop_kwargs):
                    fidx = int(resp["frame_index"])
                    seen_frames.add(fidx)
                    if direction == "backward" and fidx == seed_frame:
                        continue
                    ids, masks, _ = _extract_frame_masks(resp["outputs"])
                    present_ids: set[int] = set()
                    for i, oid in enumerate(ids):
                        oid_int = int(oid)
                        present_ids.add(oid_int)
                        obj_frames.setdefault(oid_int, {})[fidx] = (
                            (masks[i] > 0).astype(np.uint8) * 255
                        )
                    for oid in group_obj_ids:
                        if oid not in present_ids:
                            obj_frames[oid].setdefault(
                                fidx, np.zeros((height, width), dtype=np.uint8)
                            )
            finally:
                predictor.close_session(session_id=session_id)

        fill_indices = (
            range(session_num_frames)
            if session_num_frames is not None
            else sorted(seen_frames)
        )
        for oid in group_obj_ids:
            for fidx in fill_indices:
                obj_frames[oid].setdefault(fidx, np.zeros((height, width), dtype=np.uint8))

    return obj_frames


def video_to_masks(
    video_path: str,
    prompts_path: str,
    masks_dir: str,
    weights_dir: str,
    mask_extension: str = "",
    output_prob_thresh: float = 0.5,
) -> None:
    """Process a video with SAM 3.1 prompts and save per-object masks."""
    with open(prompts_path, "r") as f:
        prompts = Sam2Prompts.from_dict(json.load(f))

    resource, (width, height) = _prepare_resource(video_path)
    predictor = _get_predictor(weights_dir)

    pcs_prompts = []
    tracker_prompts = []
    for prompt in prompts.prompts:
        kind = _validate_prompt(prompt)
        if kind in {"text", "box"}:
            pcs_prompts.append((prompt, kind))
        else:
            tracker_prompts.append(prompt)

    obj_frames: dict[int, dict[int, np.ndarray]] = {}
    with torch.inference_mode():
        for prompt, kind in pcs_prompts:
            obj_frames[int(prompt.object_id)] = _run_pcs_prompt(
                predictor=predictor,
                resource=resource,
                prompt=prompt,
                kind=kind,
                width=width,
                height=height,
                output_prob_thresh=output_prob_thresh,
            )

        if tracker_prompts:
            tracker_out = _run_tracker_prompts(
                predictor=predictor,
                resource=resource,
                prompts_path=prompts_path,
                prompts=tracker_prompts,
                width=width,
                height=height,
            )
            obj_frames.update(tracker_out)

    total_frames = _resource_num_frames(resource)
    if total_frames is None and obj_frames:
        max_fidx = max(
            (max(fd.keys()) for fd in obj_frames.values() if fd),
            default=-1,
        )
        if max_fidx >= 0:
            total_frames = max_fidx + 1

    masks_path = Path(masks_dir)
    for obj_id, frames_dict in obj_frames.items():
        if total_frames is not None:
            for fidx in range(total_frames):
                frames_dict.setdefault(fidx, np.zeros((height, width), dtype=np.uint8))
        out = masks_path / f"{obj_id}{mask_extension}"
        writer = FrameWriter.from_path(out)
        for fidx in sorted(frames_dict.keys()):
            writer.write_frame(frames_dict[fidx], stem=f"{fidx:06d}")
        writer.close()
        print(f"  Wrote {len(frames_dict)} SAM 3.1 masks -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process video to masks using SAM 3.1")
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--prompts_path", type=str, required=True)
    parser.add_argument("--masks_dir", type=str, required=True)
    parser.add_argument("--weights_dir", type=str, required=True)
    parser.add_argument("--mask_extension", type=str, default="")
    parser.add_argument("--output_prob_thresh", type=float, default=0.5)
    args = parser.parse_args()
    video_to_masks(
        video_path=args.video_path,
        prompts_path=args.prompts_path,
        masks_dir=args.masks_dir,
        weights_dir=args.weights_dir,
        mask_extension=args.mask_extension,
        output_prob_thresh=args.output_prob_thresh,
    )


if __name__ == "__main__":
    main()
