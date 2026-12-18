# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SAM 3 video-to-masks processing for v2d.

Supports both SAM 3's native Promptable Concept Segmentation (PCS: text or
exemplar box prompts) and Promptable Visual Segmentation (PVS: instance points
or binary masks with explicit ``object_id``).

Output layout matches ``v2d_sam2``:
    ``<masks_dir>/<obj_id>/<frame_idx:06d>.png`` (uint8, 0 or 255)
or ``<masks_dir>/<obj_id>.h5`` when ``mask_extension=".h5"``.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from v2d.common.datatypes import Sam2Prompts
from v2d.common.video import FrameWriter

_predictor = None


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
            "Each SAM3 prompt must provide exactly one of text, mask_path, box, or "
            f"points. Got object_id={prompt.object_id}, frame_index={prompt.frame_index}, kinds={kinds}."
        )
    return kinds[0]


def _video_size(video_path: str) -> tuple[int, int]:
    if os.path.isdir(video_path):
        imgs = sorted(
            p for p in Path(video_path).iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not imgs:
            raise FileNotFoundError(f"No frames in directory: {video_path}")
        with Image.open(imgs[0]) as im:
            return im.size  # (W, H)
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
    return width, height


def _find_checkpoint(weights_dir: str) -> str:
    root = Path(weights_dir)
    for name in ("sam3.pt", "sam3.1_multiplex.pt"):
        candidate = root / name
        if candidate.is_file():
            return str(candidate)
    pts = sorted(root.glob("*.pt"))
    if pts:
        return str(pts[0])
    raise FileNotFoundError(f"No SAM 3 checkpoint (*.pt) found in {weights_dir}")


def _get_predictor(weights_dir: str):
    global _predictor
    if _predictor is None:
        from sam3.model.sam3_video_predictor import Sam3VideoPredictor

        ckpt_path = _find_checkpoint(weights_dir)
        _predictor = Sam3VideoPredictor(
            checkpoint_path=ckpt_path,
            video_loader_type="cv2",
        )
    return _predictor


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


def _run_pcs_prompt(
    predictor,
    video_path: str,
    prompt,
    kind: str,
    width: int,
    height: int,
    output_prob_thresh: float,
) -> dict[int, np.ndarray]:
    """Run SAM 3 PCS (text or box exemplar) for a single target object_id."""
    thresholds = [output_prob_thresh]
    for fallback in (0.3, 0.15):
        if fallback < thresholds[-1]:
            thresholds.append(fallback)

    for thresh in thresholds:
        session_id = predictor.start_session(resource_path=video_path)["session_id"]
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
                    f"  SAM3 PCS ({kind}, obj_id={prompt.object_id}) found 0 instances at "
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
            prob_str = f"{init_probs[best_idx]:.3f}" if init_probs is not None else "n/a"
            print(
                f"  SAM3 PCS ({kind}, obj_id={prompt.object_id}, thresh={thresh:.2f}): "
                f"selected internal_id={selected_internal_id} of {len(init_ids)} (prob={prob_str})"
            )

            frames_out: dict[int, np.ndarray] = {}
            frames_out[prompt.frame_index] = (init_masks[best_idx] > 0).astype(np.uint8) * 255

            for resp in predictor.propagate_in_video(
                session_id=session_id,
                propagation_direction="both",
                start_frame_idx=prompt.frame_index,
                output_prob_thresh=thresh,
            ):
                fidx = int(resp["frame_index"])
                ids, masks, _ = _extract_frame_masks(resp["outputs"])
                if selected_internal_id in ids:
                    idx = ids.index(selected_internal_id)
                    frames_out[fidx] = (masks[idx] > 0).astype(np.uint8) * 255
                elif fidx not in frames_out:
                    frames_out[fidx] = np.zeros((height, width), dtype=np.uint8)
            return frames_out
        finally:
            predictor.close_session(session_id=session_id)

    raise RuntimeError(
        f"SAM 3 found no instances for prompt object_id={prompt.object_id} "
        f"(kind={kind}, text={prompt.text!r}) at frame {prompt.frame_index}."
    )


def _run_tracker_prompts(
    predictor,
    video_path: str,
    prompts_path: str,
    prompts: list,
    width: int,
    height: int,
) -> dict[int, dict[int, np.ndarray]]:
    """Run SAM 3 instance tracker (PVS: points or masks) with explicit object_ids."""
    obj_frames: dict[int, dict[int, np.ndarray]] = {}
    # Group by seed frame so every object gets full bidirectional propagation from its seed frame.
    by_frame: dict[int, list] = defaultdict(list)
    for prompt in prompts:
        by_frame[int(prompt.frame_index)].append(prompt)

    for seed_frame, group in sorted(by_frame.items()):
        session_id = predictor.start_session(resource_path=video_path)["session_id"]
        try:
            for prompt in group:
                if prompt.mask_path:
                    mask_path = _resolve_prompt_mask_path(prompt.mask_path, prompts_path)
                    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
                    resp = predictor.add_mask(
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
                ids, masks, _ = _extract_frame_masks(resp["outputs"])
                for i, oid in enumerate(ids):
                    obj_frames.setdefault(int(oid), {})[seed_frame] = (
                        (masks[i] > 0).astype(np.uint8) * 255
                    )

            for resp in predictor.propagate_in_video(
                session_id=session_id,
                propagation_direction="both",
                start_frame_idx=seed_frame,
                force_tracker_propagation=True,
            ):
                fidx = int(resp["frame_index"])
                ids, masks, _ = _extract_frame_masks(resp["outputs"])
                for i, oid in enumerate(ids):
                    obj_frames.setdefault(int(oid), {})[fidx] = (
                        (masks[i] > 0).astype(np.uint8) * 255
                    )
        finally:
            predictor.close_session(session_id=session_id)

    return obj_frames


def video_to_masks(
    video_path: str,
    prompts_path: str,
    masks_dir: str,
    weights_dir: str,
    mask_extension: str = "",
    output_prob_thresh: float = 0.5,
) -> None:
    """Process a video with SAM 3 prompts and save per-object masks."""
    with open(prompts_path, "r") as f:
        prompts = Sam2Prompts.from_dict(json.load(f))

    width, height = _video_size(video_path)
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
                video_path=video_path,
                prompt=prompt,
                kind=kind,
                width=width,
                height=height,
                output_prob_thresh=output_prob_thresh,
            )

        if tracker_prompts:
            tracker_out = _run_tracker_prompts(
                predictor=predictor,
                video_path=video_path,
                prompts_path=prompts_path,
                prompts=tracker_prompts,
                width=width,
                height=height,
            )
            obj_frames.update(tracker_out)

    masks_path = Path(masks_dir)
    for obj_id, frames_dict in obj_frames.items():
        out = masks_path / f"{obj_id}{mask_extension}"
        writer = FrameWriter.from_path(out)
        for fidx in sorted(frames_dict.keys()):
            writer.write_frame(frames_dict[fidx], stem=f"{fidx:06d}")
        writer.close()
        print(f"  Wrote {len(frames_dict)} SAM 3 masks -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process video to masks using SAM 3")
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
