# SPDX-License-Identifier: Apache-2.0
"""Portable, frame-aligned MANO contacts in canonical object coordinates."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ContactTrack:
    active: np.ndarray
    weights: np.ndarray
    targets: np.ndarray
    normals: np.ndarray

    def in_world(self, frame: int, object_pose: np.ndarray):
        """Return stable vertex IDs, weights, points and inward object normals."""
        ids = np.flatnonzero(self.weights[frame] > 0) if self.active[frame] else np.empty(0, int)
        r = object_pose[:3, :3]
        points = self.targets[frame, ids] @ r.T + object_pose[:3, 3]
        return ids, self.weights[frame, ids], points, -self.normals[frame, ids] @ r.T


def load_contacts(path: Path, frames: int) -> dict[str, ContactTrack] | None:
    if not path.is_file():
        return None
    tracks = {}
    with np.load(path, allow_pickle=False) as data:
        for side in ("left", "right"):
            if side + "_contact" not in data:
                continue
            active = data[side + "_contact"]
            weights = data[side + "_weight"]
            targets = data[side + "_target_object"]
            normals = data[side + "_normal_object"]
            if (
                active.shape != (frames,)
                or active.dtype != bool
                or weights.ndim != 2
                or weights.shape[0] != frames
                or targets.shape != weights.shape + (3,)
                or normals.shape != targets.shape
                or (weights < 0).any()
                or weights[~active].any()
                or not all(np.isfinite(x).all() for x in (weights, targets, normals))
            ):
                raise ValueError(f"Malformed {side} contact track in {path}")
            tracks[side] = ContactTrack(active, weights, targets, normals)
    if not tracks:
        raise ValueError(f"No contacts in {path}")
    return tracks


def fill_hand_gaps(valid, translations, orientations, fingers):
    """Densify world-space robot references in place, never contact observations.

    Interpolate the wrist translation and slerp every rotation separately.
    Use the closest observation outside the sampled range. Missing tracks
    remain absent from the contact archive and from MANO optimization.
    """
    from scipy.spatial.transform import Rotation, Slerp

    known = np.flatnonzero(valid)
    missing = np.flatnonzero(~valid)
    if not len(known) or not len(missing):
        return
    sample = missing.clip(known[0], known[-1])
    for axis in translations.T:
        axis[missing] = np.interp(sample, known, axis[known])
    for angles in [orientations, *fingers.reshape(len(valid), 15, 3).transpose(1, 0, 2)]:
        if len(known) == 1:
            angles[missing] = angles[known[0]]
        else:
            interp = Slerp(known, Rotation.from_rotvec(angles[known]))
            angles[missing] = interp(sample).as_rotvec()


def object_reference(data):
    """Densify world-frame object targets for the fixed-rate retargeter only.

    Missing pose JSONs yield identity placeholders in result.npz. Keep those
    frames invalid in the original bundle and never synthesize contact labels.
    """
    from scipy.spatial.transform import Rotation, Slerp

    poses = data["object_to_world_transform"].astype(np.float64)
    valid = np.ones(len(poses), bool)
    for key in ("object_is_valid", "camera_is_valid"):
        if key in data:
            valid &= data[key]
    known = np.flatnonzero(valid)
    missing = np.flatnonzero(~valid)
    if not len(known):
        raise ValueError("No valid object and camera pose for retargeting")
    if not len(missing):
        return poses
    if len(known) == 1:
        poses[missing] = poses[known[0]]
        return poses
    sample = missing.clip(known[0], known[-1])
    for axis in range(3):
        poses[missing, axis, 3] = np.interp(sample, known, poses[known, axis, 3])
    interpolate = Slerp(known, Rotation.from_matrix(poses[known, :3, :3]))
    poses[missing, :3, :3] = interpolate(sample).as_matrix()
    return poses
