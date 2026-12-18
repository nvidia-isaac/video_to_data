# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contact-aware warm-up prepend for noisy monocular hand-object retargeting.

Inspired by *Do as I Do* (Paliwal et al., 2026), noisy monocular 4D reconstructions often
start with hands already slightly penetrating or snapping abruptly onto the object at
frame 0, causing physics contact solvers to eject the object or fail initial grasps.

This module prepends ``num_warmup_frames`` minimum-jerk lead-in frames before frame 0:
- The object stays stationary at its frame-0 pose.
- Each hand starts from a guaranteed collision-free pre-grasp standoff pose (pulled
  outward from the object center and projected clear of the object surface via any
  :class:`~robotic_grounding.retarget.object_collision.SurfaceProjector`) and eases
  smoothly into frame 0 with zero initial and terminal velocity/acceleration.
- Contact part-IDs during the warm-up phase are suppressed (zeroed) so downstream
  contact rewards and wrench tracking activate only once the real grasp begins.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from robotic_grounding.retarget.object_collision import SurfaceProjector


def quintic_ease(num_steps: int) -> np.ndarray:
    """Minimum-jerk quintic ramp ``s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5`` in ``[0, 1)``.

    Evaluated at ``tau = k / num_steps`` for ``k = 0, ..., num_steps - 1`` so the
    subsequent frame (frame 0 of the original sequence) lands seamlessly at ``s(1) = 1``
    with zero velocity and zero acceleration at both endpoints.
    """
    if num_steps <= 0:
        return np.zeros((0,), dtype=np.float64)
    tau = np.arange(num_steps, dtype=np.float64) / float(num_steps)
    return (10.0 * tau**3) - (15.0 * tau**4) + (6.0 * tau**5)


def compute_standoff_direction(
    hand_points: np.ndarray,
    object_center: np.ndarray,
    *,
    prefer_horizontal: bool = True,
) -> np.ndarray:
    """Return a unit outward vector from ``object_center`` toward ``hand_points``."""
    pts = np.asarray(hand_points, dtype=np.float64).reshape(-1, 3)
    obj = np.asarray(object_center, dtype=np.float64).reshape(3)
    delta = pts.mean(axis=0) - obj
    if prefer_horizontal:
        horiz = np.array([delta[0], delta[1], 0.0], dtype=np.float64)
        hnorm = float(np.linalg.norm(horiz))
        if hnorm > 1e-6:
            return horiz / hnorm
    norm = float(np.linalg.norm(delta))
    if norm > 1e-6:
        return delta / norm
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def compute_collision_free_pregrasp(
    frame0_points: np.ndarray,
    obj_positions_0: np.ndarray,
    obj_wxyzs_0: np.ndarray,
    *,
    standoff_m: float = 0.03,
    projector: SurfaceProjector | None = None,
    margin: float = 0.005,
    granularity: str = "hand",
) -> np.ndarray:
    """Build a collision-free pre-grasp hand configuration from frame 0.

    First resolves any frame-0 penetration (when ``projector`` is supplied), then
    translates the hand rigidly outward from the object centroid by ``standoff_m`` and
    re-checks clearance so concave/multi-body scenes stay non-penetrating.
    """
    pts0 = np.asarray(frame0_points, dtype=np.float64).reshape(-1, 3)
    obj_pos = np.asarray(obj_positions_0, dtype=np.float64).reshape(-1, 3)
    obj_wxyz = np.asarray(obj_wxyzs_0, dtype=np.float64).reshape(-1, 4)

    cleared = pts0.copy()
    if projector is not None:
        cleared = projector.project_out(
            cleared, obj_pos, obj_wxyz, margin=margin, granularity=granularity
        )

    if standoff_m > 0.0:
        direction = compute_standoff_direction(cleared, obj_pos.mean(axis=0))
        cleared = cleared + float(standoff_m) * direction[None, :]
        if projector is not None:
            cleared = projector.project_out(
                cleared, obj_pos, obj_wxyz, margin=margin, granularity=granularity
            )
    return cleared


def prepend_hand_warmup(
    joints_pos: np.ndarray,
    joints_wxyz: np.ndarray,
    object_body_pos: np.ndarray,
    object_body_wxyz: np.ndarray,
    *,
    num_warmup_frames: int,
    standoff_m: float = 0.03,
    projector: SurfaceProjector | None = None,
    margin: float = 0.005,
    granularity: str = "hand",
) -> tuple[np.ndarray, np.ndarray]:
    """Prepend minimum-jerk warm-up frames to a single hand's keypoint trajectory.

    Args:
        joints_pos: Hand keypoint positions ``(T, J, 3)``.
        joints_wxyz: Hand keypoint orientations ``(T, J, 4)`` in wxyz layout.
        object_body_pos: Object body positions ``(T, B, 3)``.
        object_body_wxyz: Object body orientations ``(T, B, 4)``.
        num_warmup_frames: Number of lead-in frames to prepend. ``<= 0`` is a no-op.
        standoff_m: Rigid outward pre-grasp standoff distance in metres.
        projector: Optional :class:`SurfaceProjector` to guarantee collision clearance.
        margin: Clearance margin (m) passed to ``projector.project_out``.
        granularity: Group granularity passed to ``projector.project_out``.

    Returns:
        ``(new_joints_pos, new_joints_wxyz)`` with shape ``(T + W, J, 3)`` and
        ``(T + W, J, 4)``.
    """
    pos = np.asarray(joints_pos, dtype=np.float64)
    wxyz = np.asarray(joints_wxyz, dtype=np.float64)
    if num_warmup_frames <= 0 or len(pos) == 0:
        return pos.copy(), wxyz.copy()

    pregrasp = compute_collision_free_pregrasp(
        pos[0],
        object_body_pos[0],
        object_body_wxyz[0],
        standoff_m=standoff_m,
        projector=projector,
        margin=margin,
        granularity=granularity,
    )
    ramp = quintic_ease(num_warmup_frames)[:, None, None]  # (W, 1, 1)
    warm_pos = (1.0 - ramp) * pregrasp[None, :, :] + ramp * pos[0:1, :, :]
    warm_wxyz = np.repeat(wxyz[0:1, :, :], num_warmup_frames, axis=0)
    return np.concatenate([warm_pos, pos], axis=0), np.concatenate(
        [warm_wxyz, wxyz], axis=0
    )


def _zero_like_frame(frame: Any) -> Any:
    """Recursively zero numeric entries of a nested list/array frame."""
    if isinstance(frame, np.ndarray):
        return np.zeros_like(frame)
    if isinstance(frame, list):
        return [_zero_like_frame(item) for item in frame]
    if isinstance(frame, (int, np.integer)):
        return 0
    if isinstance(frame, (float, np.floating)):
        return 0.0
    return frame


def prepend_mano_sharpa_warmup(
    data: Any,
    *,
    num_warmup_frames: int,
    standoff_m: float = 0.03,
    projector: SurfaceProjector | None = None,
    margin: float = 0.005,
    granularity: str = "hand",
) -> None:
    """Prepend collision-free warm-up frames in-place on a ``ManoSharpaData`` instance.

    All populated per-frame time-series fields are extended by ``num_warmup_frames``:
    - ``mano_{side}_joints`` ease smoothly from a collision-free standoff into frame 0.
    - ``mano_{side}_trans`` shifts by the same wrist displacement delta so MANO metadata
      remains consistent.
    - ``*_contact_part_ids`` are zeroed during warm-up (no contact before grasp).
    - All other per-frame sequences (object poses, joint orientations, etc.) hold their
      frame-0 value statically across the warm-up prefix.
    """
    if num_warmup_frames <= 0:
        return
    num_frames = len(data.mano_right_joints)
    if num_frames == 0:
        return

    obj_pos = np.asarray(data.object_body_position, dtype=np.float64)
    obj_wxyz = np.asarray(data.object_body_wxyz, dtype=np.float64)

    # Compute eased trajectories for both hands before mutating other fields.
    eased_joints: dict[str, np.ndarray] = {}
    eased_wxyz: dict[str, np.ndarray] = {}
    wrist_deltas: dict[str, np.ndarray] = {}
    for side in ("right", "left"):
        j_pos = np.asarray(getattr(data, f"mano_{side}_joints"), dtype=np.float64)
        j_wxyz = np.asarray(
            getattr(data, f"mano_{side}_joints_wxyz"), dtype=np.float64
        )
        new_pos, new_wxyz = prepend_hand_warmup(
            j_pos,
            j_wxyz,
            obj_pos,
            obj_wxyz,
            num_warmup_frames=num_warmup_frames,
            standoff_m=standoff_m,
            projector=projector,
            margin=margin,
            granularity=granularity,
        )
        eased_joints[side] = new_pos
        eased_wxyz[side] = new_wxyz
        wrist_deltas[side] = new_pos[:num_warmup_frames, 0, :] - j_pos[0:1, 0, :]

    # Extend every populated per-frame attribute consistently.
    for attr_name, value in list(vars(data).items()):
        if not isinstance(value, list) or len(value) != num_frames:
            continue
        if attr_name == "mano_right_joints":
            setattr(data, attr_name, eased_joints["right"].tolist())
        elif attr_name == "mano_left_joints":
            setattr(data, attr_name, eased_joints["left"].tolist())
        elif attr_name == "mano_right_joints_wxyz":
            setattr(data, attr_name, eased_wxyz["right"].tolist())
        elif attr_name == "mano_left_joints_wxyz":
            setattr(data, attr_name, eased_wxyz["left"].tolist())
        elif attr_name in ("mano_right_trans", "mano_left_trans"):
            side = "right" if "right" in attr_name else "left"
            base = np.asarray(value[0], dtype=np.float64)[None, :]
            warm = (base + wrist_deltas[side]).tolist()
            setattr(data, attr_name, warm + value)
        elif attr_name.endswith("_contact_part_ids"):
            zero_frame = _zero_like_frame(value[0])
            setattr(
                data,
                attr_name,
                [_zero_like_frame(zero_frame) for _ in range(num_warmup_frames)]
                + value,
            )
        else:
            # Hold frame 0 statically (deep copy lists to avoid shared mutable aliases).
            frame0 = value[0]
            prefix = [
                np.asarray(frame0).copy().tolist()
                if isinstance(frame0, list)
                else frame0
                for _ in range(num_warmup_frames)
            ]
            setattr(data, attr_name, prefix + value)
