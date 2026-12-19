# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run ViDiHand2 and export canonical v2d hand-track folders.

ViDiHand2 is a whole-video model: it consumes the full clip plus per-frame
intrinsics and returns, for every frame, *both* hands as MANO parameters and 21
joints in the input camera, in metres. There is no hand detector and no
per-frame resume, so this module runs the model once and writes the canonical
per-track JSONs the rest of v2d consumes (same schema as HaMeR / WiLoR / HaWoR).

Conventions that line up with v2d and therefore need no conversion:

* ``hand_pose`` already contains the MANO mean pose, and v2d renders through
  manotorch ``ManoLayer(use_pca=False)`` whose ``flat_hand_mean`` default makes
  the added mean zero — so the rotation matrices are exported as axis-angle
  unchanged.
* The left hand is the right-hand MANO model mirrored in x, which is exactly
  what v2d's renderers do for ``is_right == false``.
* Output hands are already metric in the input camera, so no depth alignment is
  required (``camera.cam_t`` is ``cam_trans``).

Output layout::

    <hand_tracks_dir>/<track_id>/<frame:06d>.json
    <hand_tracks_dir>/_metadata.json
    <native_dir>/prediction.npz          raw model output, for debugging

Frames where a hand is invalid (or any exported value is non-finite) get no
JSON — downstream code treats missing as "hand not visible".
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import uuid

_VIDIHAND_ROOT = os.environ.get("VIDIHAND_ROOT", "/opt/vidihand")
_EXPORT_VERSION = 2
_FORMAT = "v2d_hand_track_v1"
_SOURCE = "vidihand2"
_MODES = ("autoregressive", "independent")
_DECODES = ("clip", "per_window")


def _link_or_copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src_real = os.path.realpath(src)
    if os.path.islink(dst):
        if os.path.exists(dst) and os.path.realpath(dst) == src_real:
            return
    elif os.path.exists(dst):
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass

    tmp_dst = os.path.join(
        os.path.dirname(dst),
        f".{os.path.basename(dst)}.{os.getpid()}.{uuid.uuid4().hex}.tmp",
    )
    try:
        try:
            os.symlink(src, tmp_dst)
            os.replace(tmp_dst, dst)
            return
        except OSError:
            if os.path.lexists(tmp_dst):
                os.unlink(tmp_dst)
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
    except BaseException:
        if os.path.lexists(tmp_dst):
            os.unlink(tmp_dst)
        raise


def _first_existing(candidates: list[str], label: str) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path
    formatted = "\n    ".join(candidates)
    raise FileNotFoundError(f"Missing ViDiHand2 {label}. Tried:\n    {formatted}")


def _stage_checkpoints(weights_dir: str, mano_dir: str | None = None) -> None:
    """Link the mounted weights into upstream's ``checkpoints/`` tree.

    ``utils.io.checkpoint()`` resolves ``<repo>/checkpoints/<name>`` and
    downloads from Hugging Face when a file is missing. Staging the files here
    keeps runs offline and lets MANO come from the shared v2d weights tree.
    """
    checkpoints = os.path.join(_VIDIHAND_ROOT, "checkpoints")
    os.makedirs(checkpoints, exist_ok=True)
    weights_dir = os.path.abspath(weights_dir)
    shared_weights = os.path.dirname(weights_dir)

    for name in ("vdm.safetensors", "projector.safetensors"):
        src = _first_existing([
            os.path.join(weights_dir, "vidihand_v2", name),
            os.path.join(weights_dir, name),
        ], name)
        _link_or_copy(src, os.path.join(checkpoints, "vidihand_v2", name))

    mano_candidates: list[str] = []
    if mano_dir:
        mano_candidates += [
            os.path.join(mano_dir, "MANO_RIGHT.pkl"),
            os.path.join(mano_dir, "models", "MANO_RIGHT.pkl"),
        ]
    mano_candidates += [
        os.path.join(weights_dir, "mano", "MANO_RIGHT.pkl"),
        os.path.join(weights_dir, "MANO_RIGHT.pkl"),
        os.path.join(shared_weights, "hand", "MANO_RIGHT.pkl"),
        os.path.join(shared_weights, "hand", "models", "MANO_RIGHT.pkl"),
        os.path.join(shared_weights, "hamer", "_DATA", "data", "mano", "MANO_RIGHT.pkl"),
        os.path.join(shared_weights, "hamer", "_DATA", "data", "models", "MANO_RIGHT.pkl"),
        os.path.join(shared_weights, "wilor", "pretrained_models", "MANO_RIGHT.pkl"),
        os.path.join(shared_weights, "wilor", "pretrained_models", "models", "MANO_RIGHT.pkl"),
    ]
    mano_src = _first_existing(mano_candidates, "MANO_RIGHT.pkl")
    _link_or_copy(mano_src, os.path.join(checkpoints, "mano", "MANO_RIGHT.pkl"))
    print(f"  ViDiHand2 checkpoints staged from {weights_dir} (MANO: {mano_src})")


def _load_frames(frames_dir: str):
    import numpy as np
    from PIL import Image

    files = sorted(
        glob.glob(os.path.join(frames_dir, "*.png"))
        + glob.glob(os.path.join(frames_dir, "*.jpg"))
        + glob.glob(os.path.join(frames_dir, "*.jpeg"))
    )
    if not files:
        raise FileNotFoundError(f"No frames in {frames_dir}")
    frames = np.stack(
        [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in files],
        axis=0,
    )
    return frames, files


def _intrinsics_matrix(entry: dict):
    import numpy as np

    fx = float(entry["fx"])
    fy = float(entry.get("fy", fx))
    cx = float(entry["cx"])
    cy = float(entry["cy"])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _load_intrinsics(intrinsics_path: str, num_frames: int, intrinsics_dir: str | None = None):
    """Per-frame ``[T, 3, 3]`` intrinsics.

    ``intrinsics_dir`` (MoGe's per-frame output) wins when it holds a JSON for
    every frame; otherwise the stabilised single JSON is broadcast.
    """
    import numpy as np

    if intrinsics_dir and os.path.isdir(intrinsics_dir):
        per_frame = []
        for idx in range(num_frames):
            path = os.path.join(intrinsics_dir, f"{idx:06d}.json")
            if not os.path.exists(path):
                per_frame = []
                break
            with open(path) as f:
                per_frame.append(_intrinsics_matrix(json.load(f)))
        if per_frame:
            return np.stack(per_frame, axis=0)

    with open(intrinsics_path) as f:
        entry = json.load(f)
    matrix = _intrinsics_matrix(entry)
    return np.repeat(matrix[None], num_frames, axis=0)


def _rotmat_to_axis_angle(R):
    import numpy as np
    from scipy.spatial.transform import Rotation

    R = np.asarray(R, dtype=np.float64)
    if R.ndim < 2 or R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices with shape (..., 3, 3), got {R.shape}")
    batch_shape = R.shape[:-2]
    if not batch_shape:
        return Rotation.from_matrix(R).as_rotvec()
    flat = R.reshape(-1, 3, 3)
    if flat.shape[0] == 0:
        return np.zeros((*batch_shape, 3), dtype=np.float64)
    return Rotation.from_matrix(flat).as_rotvec().reshape(*batch_shape, 3)


def _bbox_from_joints(joints, K, width: int, height: int, pad: float = 0.15):
    """Tight 2D box around the projected 21 joints, padded and clipped.

    ViDiHand2 keeps joints that fall outside the frame, so the box is clipped to
    the image; ``None`` means nothing projectable (all joints behind the camera).
    """
    import numpy as np

    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim != 2 or joints.shape[1] != 3:
        return None
    finite = np.isfinite(joints).all(axis=1)
    depth = joints[:, 2]
    ok = finite & (depth > 1e-6)
    if not ok.any():
        return None
    u = K[0, 0] * joints[ok, 0] / depth[ok] + K[0, 2]
    v = K[1, 1] * joints[ok, 1] / depth[ok] + K[1, 2]
    u = u[np.isfinite(u)]
    v = v[np.isfinite(v)]
    if u.size == 0 or v.size == 0:
        return None
    x0, x1 = float(u.min()), float(u.max())
    y0, y1 = float(v.min()), float(v.max())
    pad_px = pad * max(x1 - x0, y1 - y0)
    x0 = max(0.0, x0 - pad_px)
    y0 = max(0.0, y0 - pad_px)
    x1 = min(float(width), x1 + pad_px)
    y1 = min(float(height), y1 + pad_px)
    if x1 <= x0 or y1 <= y0:
        return None
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def _finite(values) -> bool:
    import numpy as np

    return bool(np.isfinite(np.asarray(values, dtype=np.float64)).all())


def run_vidihand(
    frames_dir: str,
    intrinsics_path: str,
    hand_tracks_dir: str,
    weights: str,
    native_dir: str | None = None,
    mano_dir: str | None = None,
    intrinsics_dir: str | None = None,
    fps: float = 30.0,
    left_id: int = 2,
    right_id: int = 3,
    mode: str = "autoregressive",
    decode: str = "clip",
    resize: int = 480,
    bbox_pad: float = 0.15,
) -> None:
    import numpy as np

    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    if decode not in _DECODES:
        raise ValueError(f"decode must be one of {_DECODES}, got {decode!r}")

    if _VIDIHAND_ROOT not in sys.path:
        sys.path.insert(0, _VIDIHAND_ROOT)
    _stage_checkpoints(os.path.abspath(weights), mano_dir)

    from utils.io import load_sample
    from vidihand_v2.inference import load_model

    frames, _files = _load_frames(frames_dir)
    num_frames, height, width = frames.shape[:3]
    if num_frames < 2:
        raise ValueError("ViDiHand2 needs at least 2 frames")

    K = _load_intrinsics(intrinsics_path, num_frames, intrinsics_dir)
    camera = dict(
        K=K,
        source_frame_ids=np.arange(num_frames, dtype=np.int64),
        fps=float(fps),
        size=(int(width), int(height)),
    )
    sample = load_sample(frames, camera)

    model = load_model()
    prediction = model(sample, mode=mode, decode=decode, fit_mano=True, resize=resize)

    mano = prediction.get("mano")
    if mano is None:
        raise RuntimeError("ViDiHand2 returned no MANO fit (fit_mano=False?)")
    joint = prediction["joint"]

    joints3d = np.asarray(joint["joints3d"], dtype=np.float64)      # [T, 2, 21, 3]
    valid = np.asarray(joint["valid"], bool) & np.asarray(mano["valid"], bool)
    global_orient = np.asarray(mano["global_orient"], dtype=np.float64)  # [T, 2, 1, 3, 3]
    hand_pose = np.asarray(mano["hand_pose"], dtype=np.float64)          # [T, 2, 15, 3, 3]
    betas = np.asarray(mano["betas"], dtype=np.float64)                  # [T, 2, 10]
    cam_trans = np.asarray(mano["cam_trans"], dtype=np.float64)          # [T, 2, 3]

    root_aa = _rotmat_to_axis_angle(global_orient).reshape(num_frames, 2, 3)
    pose_aa = _rotmat_to_axis_angle(hand_pose).reshape(num_frames, 2, 45)

    hand_tracks_dir = os.path.abspath(hand_tracks_dir)
    os.makedirs(hand_tracks_dir, exist_ok=True)
    for track_id in {int(left_id), int(right_id)}:
        track_dir = os.path.join(hand_tracks_dir, str(track_id))
        if os.path.isdir(track_dir):
            shutil.rmtree(track_dir)

    written = {int(left_id): 0, int(right_id): 0}
    for side, (is_right, track_id) in enumerate(((False, int(left_id)), (True, int(right_id)))):
        track_dir = os.path.join(hand_tracks_dir, str(track_id))
        os.makedirs(track_dir, exist_ok=True)
        for frame_idx in range(num_frames):
            if not valid[frame_idx, side]:
                continue
            bbox = _bbox_from_joints(joints3d[frame_idx, side], K[frame_idx], width, height, bbox_pad)
            if bbox is None:
                continue
            record = {
                "track_id": int(track_id),
                "frame_idx": int(frame_idx),
                "is_right": bool(is_right),
                "image_size": [int(width), int(height)],
                "bbox": bbox,
                "mano": {
                    "betas": betas[frame_idx, side].reshape(-1)[:10].tolist(),
                    "global_orient": root_aa[frame_idx, side].reshape(-1)[:3].tolist(),
                    "hand_pose": pose_aa[frame_idx, side].reshape(-1)[:45].tolist(),
                },
                "camera": {
                    "cam_t": cam_trans[frame_idx, side].reshape(3).tolist(),
                    "focal_length": float(0.5 * (K[frame_idx, 0, 0] + K[frame_idx, 1, 1])),
                },
            }
            if not _finite([
                *record["mano"]["betas"],
                *record["mano"]["global_orient"],
                *record["mano"]["hand_pose"],
                *record["camera"]["cam_t"],
            ]):
                continue
            with open(os.path.join(track_dir, f"{frame_idx:06d}.json"), "w") as f:
                json.dump(record, f, indent=2)
            written[int(track_id)] += 1

    with open(os.path.join(hand_tracks_dir, "_metadata.json"), "w") as f:
        json.dump(
            {
                "export_version": _EXPORT_VERSION,
                "format": _FORMAT,
                "source": _SOURCE,
                "left_conversion": "none",
                "focal_length": float(0.5 * (K[0, 0, 0] + K[0, 1, 1])),
                "left_id": int(left_id),
                "right_id": int(right_id),
                "num_frames": int(num_frames),
                "image_size": [int(width), int(height)],
                "fps": float(fps),
                "mode": mode,
                "decode": decode,
                "resize": int(resize) if resize else None,
                "bbox_pad": float(bbox_pad),
                "frames_written": {str(k): int(v) for k, v in written.items()},
            },
            f,
            indent=2,
        )

    if native_dir:
        native_dir = os.path.abspath(native_dir)
        os.makedirs(native_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(native_dir, "prediction.npz"),
            joints3d=joints3d,
            valid=valid,
            global_orient=global_orient,
            hand_pose=hand_pose,
            betas=betas,
            cam_trans=cam_trans,
            K=K,
        )

    print(
        f"  ViDiHand2 exported {written[int(left_id)]} left / {written[int(right_id)]} right "
        f"frames of {num_frames} -> {hand_tracks_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames_dir", required=True)
    parser.add_argument("--intrinsics_path", required=True)
    parser.add_argument("--hand_tracks_dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--native_dir", default=None)
    parser.add_argument("--mano_dir", default=None)
    parser.add_argument("--intrinsics_dir", default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--left_id", type=int, default=2)
    parser.add_argument("--right_id", type=int, default=3)
    parser.add_argument("--mode", default="autoregressive", choices=_MODES)
    parser.add_argument("--decode", default="clip", choices=_DECODES)
    parser.add_argument("--resize", type=int, default=480)
    parser.add_argument("--bbox_pad", type=float, default=0.15)
    args = parser.parse_args()
    run_vidihand(
        frames_dir=args.frames_dir,
        intrinsics_path=args.intrinsics_path,
        hand_tracks_dir=args.hand_tracks_dir,
        weights=args.weights,
        native_dir=args.native_dir,
        mano_dir=args.mano_dir,
        intrinsics_dir=args.intrinsics_dir,
        fps=args.fps,
        left_id=args.left_id,
        right_id=args.right_id,
        mode=args.mode,
        decode=args.decode,
        resize=args.resize,
        bbox_pad=args.bbox_pad,
    )


if __name__ == "__main__":
    main()
