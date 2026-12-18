# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-image segmentation using SAM 3.1 (facebook/sam3.1 from ModelScope).

Supports text, box, point, and mask prompts on a single image without video
propagation, using SAM 3.1's native single-image session support.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from v2d.common.datatypes import Sam2Prompts
from v2d.sam3.lib.video_to_masks import (
    _extract_frame_masks,
    _get_predictor,
    _mask_box_iou,
    _resolve_prompt_mask_path,
    _start_session,
    _validate_prompt,
)


def segment_image_prompt(
    image: str | Path | Image.Image | np.ndarray,
    prompt,
    weights_dir: str,
    prompts_path: str | None = None,
    output_prob_thresh: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Run SAM 3.1 on a single image for one ``Sam2Prompt`` and return ``(mask_bool, score)``."""
    kind = _validate_prompt(prompt)
    if kind == "mask":
        mask_path = (
            _resolve_prompt_mask_path(prompt.mask_path, prompts_path)
            if prompts_path is not None
            else Path(prompt.mask_path)
        )
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        return mask, 1.0

    if isinstance(image, (str, Path)):
        resource: str | list[Image.Image] = str(image)
        with Image.open(image) as im:
            width, height = im.size
    elif isinstance(image, Image.Image):
        rgb = image.convert("RGB")
        width, height = rgb.size
        resource = [rgb]
    else:
        rgb = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
        width, height = rgb.size
        resource = [rgb]

    predictor = _get_predictor(weights_dir)
    thresholds = [output_prob_thresh]
    if kind in {"text", "box"}:
        for fallback in (0.3, 0.15):
            if fallback < thresholds[-1]:
                thresholds.append(fallback)

    with torch.inference_mode():
        for thresh in thresholds:
            session_id = _start_session(predictor, resource)
            try:
                if kind == "text":
                    resp = predictor.add_prompt(
                        session_id=session_id,
                        frame_idx=0,
                        text=prompt.text,
                        output_prob_thresh=thresh,
                    )
                elif kind == "box":
                    b = prompt.box
                    bx = max(0.0, min(1.0, b.x0 / width))
                    by = max(0.0, min(1.0, b.y0 / height))
                    bw = max(1e-4, min(1.0 - bx, (b.x1 - b.x0) / width))
                    bh = max(1e-4, min(1.0 - by, (b.y1 - b.y0) / height))
                    resp = predictor.add_prompt(
                        session_id=session_id,
                        frame_idx=0,
                        bounding_boxes=[[bx, by, bw, bh]],
                        bounding_box_labels=[1],
                        output_prob_thresh=thresh,
                    )
                else:
                    pts = [[p.x / width, p.y / height] for p in prompt.points]
                    labels = (
                        list(prompt.point_labels)
                        if prompt.point_labels
                        else [1] * len(pts)
                    )
                    resp = predictor.add_prompt(
                        session_id=session_id,
                        frame_idx=0,
                        points=pts,
                        point_labels=labels,
                        obj_id=int(prompt.object_id),
                        rel_coordinates=True,
                    )

                ids, masks, probs = _extract_frame_masks(resp["outputs"])
                if not ids:
                    continue

                if kind == "box":
                    b = prompt.box
                    scores = [
                        _mask_box_iou(masks[i], b.x0, b.y0, b.x1, b.y1)
                        for i in range(len(ids))
                    ]
                    best_idx = int(np.argmax(scores))
                    best_score = float(
                        probs[best_idx] if probs is not None else scores[best_idx]
                    )
                elif probs is not None and len(probs) == len(ids):
                    best_idx = int(np.argmax(probs))
                    best_score = float(probs[best_idx])
                else:
                    areas = [float((masks[i] > 0).sum()) for i in range(len(ids))]
                    best_idx = int(np.argmax(areas))
                    best_score = 1.0

                return (masks[best_idx] > 0).astype(bool), best_score
            finally:
                predictor.close_session(session_id=session_id)

    raise RuntimeError(
        f"SAM 3.1 found no instances for single-image prompt object_id={prompt.object_id} (kind={kind})."
    )


def mask_reference_frame(
    image_path: str,
    prompts_path: str,
    masks_dir: str,
    weights_dir: str | None = None,
    output_prob_thresh: float = 0.5,
) -> Path:
    data_dir = os.environ.get("DATA_DIR", "/data")
    resolved_weights = weights_dir or os.environ.get(
        "CHECKPOINT_DIR",
        os.path.join(data_dir, "weights/sam3"),
    )

    with open(prompts_path) as f:
        prompts = Sam2Prompts.from_dict(json.load(f))

    prompt = prompts.prompts[0]
    mask, score = segment_image_prompt(
        image=image_path,
        prompt=prompt,
        weights_dir=resolved_weights,
        prompts_path=prompts_path,
        output_prob_thresh=output_prob_thresh,
    )

    obj_dir = Path(masks_dir) / str(prompt.object_id)
    obj_dir.mkdir(parents=True, exist_ok=True)
    out_path = obj_dir / f"{prompt.frame_index:06d}.png"
    Image.fromarray((mask * 255).astype("uint8"), mode="L").save(out_path)
    print(f"Saved SAM 3.1 mask to {out_path} (score: {score:.3f})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate reference frame mask using SAM 3.1 (facebook/sam3.1)"
    )
    parser.add_argument("--image_path", required=True, help="Path to reference frame image")
    parser.add_argument("--prompts_path", required=True, help="Path to prompts.json")
    parser.add_argument("--masks_dir", required=True, help="Output masks directory")
    parser.add_argument("--weights_dir", default=None, help="Path to SAM 3.1 weights directory")
    parser.add_argument("--output_prob_thresh", type=float, default=0.5)
    args = parser.parse_args()
    mask_reference_frame(
        image_path=args.image_path,
        prompts_path=args.prompts_path,
        masks_dir=args.masks_dir,
        weights_dir=args.weights_dir,
        output_prob_thresh=args.output_prob_thresh,
    )


if __name__ == "__main__":
    main()
