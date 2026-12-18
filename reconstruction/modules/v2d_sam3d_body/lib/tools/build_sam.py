# Copyright (c) Meta Platforms, Inc. and affiliates.

from __future__ import annotations

import inspect
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODELSCOPE_SAM31_REPO = "facebook/sam3.1"
MODELSCOPE_SAM31_CKPT = "sam3.1_multiplex.pt"


def _fa3_available() -> bool:
    env_val = os.environ.get("SAM3_USE_FA3")
    if env_val is not None:
        return env_val.strip().lower() in {"1", "true", "yes"}
    try:
        import flash_attn_interface  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


def _resolve_sam31_checkpoint(path: str = "") -> str:
    if path:
        p = Path(path)
        if p.is_file() and p.suffix == ".pt":
            return str(p)
        for candidate in (
            p / MODELSCOPE_SAM31_CKPT,
            p / "checkpoints" / MODELSCOPE_SAM31_CKPT,
            p / "sam3.pt",
        ):
            if candidate.is_file():
                return str(candidate)
    from modelscope.hub.file_download import model_file_download

    cache_dir = Path(path) if path else Path.home() / ".cache" / "modelscope" / "facebook_sam3.1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_file_download(model_id=MODELSCOPE_SAM31_REPO, file_path="config.json", local_dir=str(cache_dir))
    return str(
        model_file_download(
            model_id=MODELSCOPE_SAM31_REPO,
            file_path=MODELSCOPE_SAM31_CKPT,
            local_dir=str(cache_dir),
        )
    )


def _start_sam31_session(predictor, image_pil: Image.Image) -> str:
    model = getattr(predictor, "model", None)
    init_state = getattr(model, "init_state", None)
    if init_state is None or not hasattr(predictor, "_all_inference_states"):
        return predictor.start_session(resource_path=[image_pil])["session_id"]

    params = inspect.signature(init_state).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw or "offload_state_to_cpu" in params:
        return predictor.start_session(resource_path=[image_pil])["session_id"]

    init_kwargs = {"resource_path": [image_pil], "offload_video_to_cpu": False}
    if "async_loading_frames" in params:
        init_kwargs["async_loading_frames"] = False
    if "use_cv2" in params:
        init_kwargs["use_cv2"] = True
    state = init_state(**init_kwargs)
    session_id = str(uuid.uuid4())
    predictor._all_inference_states[session_id] = {
        "state": state,
        "session_id": session_id,
        "start_time": time.time(),
        "last_use_time": time.time(),
    }
    return session_id


def _to_numpy(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _mask_box_iou(mask: np.ndarray, box: np.ndarray) -> float:
    h, w = mask.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    ix0, iy0 = max(0, min(w, int(round(x0)))), max(0, min(h, int(round(y0))))
    ix1, iy1 = max(0, min(w, int(round(x1)))), max(0, min(h, int(round(y1))))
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


class HumanSegmentor:
    def __init__(self, name="sam3.1", device="cuda", **kwargs):
        self.device = device

        if name in ("sam3.1", "sam3", "sam2"):
            print("########### Using human segmentor: SAM 3.1 (facebook/sam3.1 via ModelScope)...")
            self.sam = load_sam3(device, **kwargs)
            self.sam_func = run_sam3
        else:
            raise NotImplementedError(f"Unsupported human segmentor: {name!r}")

    def run_sam(self, img, boxes, **kwargs):
        return self.sam_func(self.sam, img, boxes)


def load_sam3(device="cuda", path=""):
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    ckpt_path = _resolve_sam31_checkpoint(path)
    return build_sam3_multiplex_video_predictor(
        checkpoint_path=ckpt_path,
        use_fa3=_fa3_available(),
        use_rope_real=True,
        compile=False,
        warm_up=False,
        async_loading_frames=False,
    )


load_sam2 = load_sam3


def run_sam3(sam_predictor, img, boxes):
    img_rgb = Image.fromarray(img.astype("uint8"), "RGB")
    width, height = img_rgb.size
    all_masks, all_scores = [], []

    with torch.inference_mode():
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                x0, y0, x1, y1 = [float(v) for v in box[:4]]
                bx = max(0.0, min(1.0, x0 / width))
                by = max(0.0, min(1.0, y0 / height))
                bw = max(1e-4, min(1.0 - bx, (x1 - x0) / width))
                bh = max(1e-4, min(1.0 - by, (y1 - y0) / height))
                session_id = _start_sam31_session(sam_predictor, img_rgb)
                try:
                    resp = sam_predictor.add_prompt(
                        session_id=session_id,
                        frame_idx=0,
                        bounding_boxes=[[bx, by, bw, bh]],
                        bounding_box_labels=[1],
                        output_prob_thresh=0.15,
                    )
                    outputs = resp["outputs"]
                    masks = _to_numpy(outputs["out_binary_masks"])
                    if masks.ndim == 4 and masks.shape[1] == 1:
                        masks = masks[:, 0]
                    probs = outputs.get("out_probs")
                    probs_np = _to_numpy(probs).reshape(-1) if probs is not None else None
                    if len(masks) == 0:
                        all_masks.append(np.zeros((height, width), dtype=bool))
                        all_scores.append(0.0)
                    else:
                        ious = [_mask_box_iou(masks[i], box) for i in range(len(masks))]
                        best = int(np.argmax(ious))
                        all_masks.append((masks[best] > 0).astype(bool))
                        all_scores.append(
                            float(probs_np[best]) if probs_np is not None else float(ious[best])
                        )
                finally:
                    sam_predictor.close_session(session_id=session_id)
            return np.stack(all_masks), np.array(all_scores, dtype=np.float32)

        session_id = _start_sam31_session(sam_predictor, img_rgb)
        try:
            resp = sam_predictor.add_prompt(
                session_id=session_id,
                frame_idx=0,
                text="person",
                output_prob_thresh=0.5,
            )
            outputs = resp["outputs"]
            masks = _to_numpy(outputs["out_binary_masks"])
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            probs = outputs.get("out_probs")
            scores = (
                _to_numpy(probs).reshape(-1).astype(np.float32)
                if probs is not None
                else np.ones((len(masks),), dtype=np.float32)
            )
            return (masks > 0).astype(np.float32), scores
        finally:
            sam_predictor.close_session(session_id=session_id)


run_sam2 = run_sam3
