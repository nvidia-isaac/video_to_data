# SPDX-License-Identifier: Apache-2.0
"""Hand-conditioned object motion and robust sequence fitting in metric units."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .geometry import apply, array, rotation

MAX_GAP = 12


@dataclass
class Observation:
    pose: np.ndarray  # object to camera, translation in input mesh units
    xyz: np.ndarray  # canonical PnP inliers
    xy: np.ndarray  # full resolution pixels
    depth_ratio: float | None
    error: float


def grasp_motion(before, after, surface, pose):
    """ComPose-inspired robust rigid fit to MANO regions near the previous object.

    A hand contributes at most one vote per bone, even on densely tessellated
    fingers. Reweight the joints by agreement with rigid motion to reject flexion.
    """
    motions = []
    for side in before.keys() & after.keys():
        prev, labels = before[side]
        curr, _ = after[side]
        local = (prev - pose[:3, 3]) @ pose[:3, :3]
        distance = np.abs(surface.nearest(local)[0])
        joint_ids = np.unique(labels[distance < 0.035])
        if len(joint_ids) < 3:
            continue
        groups = [labels == i for i in joint_ids]
        a = np.stack([prev[g].mean(0) for g in groups])
        b = np.stack([curr[g].mean(0) for g in groups])
        near = np.array([distance[g].min() for g in groups])
        base = np.exp(-0.5 * (near / 0.018) ** 2)
        weights = base.copy()
        for _ in range(4):
            weights /= weights.sum().clip(1e-12)
            x, y = weights @ a, weights @ b
            u, singular, vt = np.linalg.svd(((a - x) * weights[:, None]).T @ (b - y))
            r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
            t = y - r @ x
            error = np.linalg.norm(a @ r.T + t - b, axis=1)
            weights = base / (1 + (error / 0.007) ** 2)
        if (
            singular[1] < 0.003**2
            or (weights > 0.25).sum() < 3
            or np.linalg.norm(x - y) > 0.15
            or Rotation.from_matrix(r).magnitude() > 0.85
        ):
            continue
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = r, t
        motions.append((weights.sum(), side, delta))
    if not motions:
        return None
    return max(motions, key=lambda row: (row[0], row[1]))[2]


def metric_scale(observations, trust):
    if not any(observations):
        raise ValueError(
            "Point2Pose found no reliable object pose. Check the mesh appearance and masks."
        )
    if trust:
        return 1.0
    ratios = [o.depth_ratio for o in observations if o and o.depth_ratio is not None]
    if not ratios:
        raise ValueError("No valid depth on the Point2Pose surface to estimate mesh scale")
    return float(np.exp(np.median(np.log(ratios))))


def initialize(observations, cameras, hands, surface, scale):
    """Reacquire from absolute map observations, and bound extrapolation during gaps."""
    n = len(observations)
    poses = np.tile(np.eye(4), (n, 1, 1))
    priors = poses.copy()
    mode = np.full(n, "missing", dtype="<U12")
    last = None
    for i, obs in enumerate(observations):
        if cameras[i] is None:
            continue
        motion = None
        if obs is None and i and mode[i - 1] != "missing":
            motion = grasp_motion(hands[i - 1], hands[i], surface, poses[i - 1])
            if motion is not None:
                priors[i] = motion
        if obs is not None:
            poses[i] = obs.pose
            poses[i, :3, 3] *= scale
            mode[i] = "reacquired" if last is not None and last < i - 1 else "visual"
            last = i
        elif last is not None and i - last <= MAX_GAP and mode[i - 1] != "missing":
            if motion is not None:
                poses[i] = motion @ poses[i - 1]
                mode[i] = "hand"
            else:
                poses[i] = np.linalg.inv(cameras[i]) @ cameras[i - 1] @ poses[i - 1]
                mode[i] = "hold"
    return poses, mode, priors


def optimize(poses, mode, priors, observations, cameras, surface, k, scale):
    """Joint SE(3) fit of reprojection, hand transport and world-frame acceleration.

    Four rigid probes represent rotation and translation without quaternion sign
    flips. Missing intervals disconnect the temporal objective.
    """
    valid = mode != "missing"
    if not valid.any():
        raise ValueError("No overlap between Point2Pose detections and camera poses")
    poses = poses.copy()
    n = len(poses)
    camera = np.stack([c if c is not None else np.eye(4) for c in cameras])
    visual = np.flatnonzero(np.isin(mode, ("visual", "reacquired")))
    count = 32
    xyz = np.empty((len(visual), count, 3))
    xy = np.empty((len(visual), count, 2))
    for j, i in enumerate(visual):
        obs = observations[i]
        pick = np.linspace(0, len(obs.xy) - 1, count, dtype=int)
        xyz[j], xy[j] = obs.xyz[pick] * scale, obs.xy[pick]
    center = (surface.v.max(0) + surface.v.min(0)) / 2
    radius = np.linalg.norm(np.ptp(surface.v, axis=0)) * 0.35
    probes = torch.tensor(np.vstack((np.zeros(3), np.eye(3) * radius)), dtype=torch.float64)
    orig = torch.tensor(poses, dtype=torch.float64)
    world = torch.tensor(camera, dtype=torch.float64)
    prior = torch.tensor(priors, dtype=torch.float64)
    mid = torch.tensor(center, dtype=torch.float64)
    points, target = torch.tensor(xyz) - mid, torch.tensor(xy)
    K = torch.tensor(k, dtype=torch.float64)
    base = orig[:, :3, :3] @ mid + orig[:, :3, 3]
    triplets = np.flatnonzero(valid[2:] & valid[1:-1] & valid[:-2]) + 1
    hand = np.flatnonzero(mode == "hand")
    held = np.flatnonzero(mode == "hold")
    delta = torch.zeros(n, 6, dtype=torch.float64, requires_grad=True)
    solver = torch.optim.LBFGS([delta], max_iter=24, line_search_fn="strong_wolfe")

    def robust(residual):
        return (torch.sqrt(1 + residual.square()) - 1).sum()

    def state():
        r = rotation(delta[:, :3]) @ orig[:, :3, :3]
        return r, base + 0.05 * delta[:, 3:]

    def closure():
        solver.zero_grad()
        r, t = state()
        projected = apply(points, r[visual], t[visual]) @ K.T
        pixels = projected[..., :2] / projected[..., 2:].clamp_min(1e-5)
        loss = robust((pixels - target) / 2) / count
        # Regularize low-parallax depth and poorly observed axes.
        loss = loss + 0.1 * robust(delta)
        cam = apply(probes, r, t)
        wp = apply(cam, world[:, :3, :3], world[:, :3, 3])
        a = wp[triplets - 1] + wp[triplets + 1] - 2 * wp[triplets]
        loss = loss + robust(a / 0.01) / 12
        transported = apply(cam[hand - 1], prior[hand, :3, :3], prior[hand, :3, 3])
        loss = loss + robust((cam[hand] - transported) / 0.004) / 4
        loss = loss + robust((wp[held] - wp[held - 1]) / 0.004) / 4
        loss.backward()
        return loss

    solver.step(closure)
    r, t = state()
    poses[valid, :3, :3] = array(r)[valid]
    poses[valid, :3, 3] = array(t - r @ mid)[valid]
    if not np.isfinite(poses).all() or (array(t)[valid, 2] <= 0).any():
        raise ValueError("Invalid Point2Pose sequence fit")
    return poses
