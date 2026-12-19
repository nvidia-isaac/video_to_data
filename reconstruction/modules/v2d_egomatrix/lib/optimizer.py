# SPDX-License-Identifier: Apache-2.0
"""Bounded, batched rigid and articulated optimization for one shared rigid object."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import radians

import numpy as np
import torch
import torch.nn.functional as F

from .contacts import diverse_starts, runs, stable_contacts, temporal_path
from .geometry import (
    Mano,
    Surface,
    apply,
    array,
    reverse_associations,
    rotation,
    vertex_normals,
)
from .observations import Views


@dataclass
class Hand:
    model: Mano
    graph: object
    center: torch.Tensor
    rot: torch.Tensor
    pose: torch.Tensor
    local: torch.Tensor
    valid: torch.Tensor
    active: torch.Tensor
    prob: torch.Tensor

    def vertices(self):
        return apply(self.local, self.rot, self.center)


@dataclass
class Scene:
    surface: Surface
    samples: torch.Tensor
    views: Views
    world: torch.Tensor
    valid: torch.Tensor
    rot: torch.Tensor
    trans: torch.Tensor
    hands: list[Hand]
    up: torch.Tensor | None
    support: float | None = None
    grounded: torch.Tensor | None = None

    def world_points(self, x, idx):
        return apply(x, self.world[idx, :3, :3], self.world[idx, :3, 3])

    def heights(self, points, idx):
        return (self.world_points(points, idx) @ self.up).amin(-1)

    def ground(self):
        if self.up is None:
            return
        idx = torch.arange(len(self.valid), device=self.valid.device)
        obj = apply(self.samples, self.rot, self.trans)
        height = self.heights(obj, idx)
        free = self.valid & ~torch.stack([h.active for h in self.hands]).any(0)
        if free.sum() < 3:
            return
        # Reject moving/unobserved outliers before fitting a shared support plane.
        median = height[free].median()
        stable = free & ((height - median).abs() < 0.02)
        if stable.sum() < 3:
            return
        self.support = float(height[stable].median())
        self.grounded = stable
        direction = self.world[:, :3, :3].transpose(1, 2) @ self.up
        self.trans += (stable * (self.support - height))[:, None] * direction


def bounded(x, limit):
    return x / (x.norm(dim=-1, keepdim=True) / limit).clamp_min(1.0)


def acceleration(x, valid):
    """Sum independent second differences. Never bridge missing observations."""
    use = valid[:-2] & valid[1:-1] & valid[2:]
    return (x[2:] - 2 * x[1:-1] + x[:-2])[use].square().sum()


def world_state(scene, idx, r, t):
    return torch.cat(
        [
            scene.world_points(t[:, None], idx)[:, 0],
            0.04 * (scene.world[idx, :3, :3] @ r).flatten(1),
        ],
        1,
    )


def align(scene, steps=25):
    """Translation-only alignment. Anchor the right wrist, or the sole hand."""
    index = torch.arange(len(scene.valid), device=scene.trans.device)
    delta = torch.zeros(
        (1 + len(scene.hands), len(index), 3), device=index.device, requires_grad=True
    )
    moving = torch.stack(
        [
            scene.valid,
            torch.zeros_like(scene.valid),
            *(h.valid & scene.hands[0].valid for h in scene.hands[1:]),
        ]
    )
    opt = torch.optim.Adam([delta], lr=0.003)

    def shifts():
        return bounded(delta, 0.10) * moving[..., None]

    base = [apply(scene.samples, scene.rot, scene.trans)] + [h.vertices() for h in scene.hands]
    for step in range(steps):
        opt.zero_grad()
        # Chunks bound the size of the projection distance matrices.
        for idx in index.split(32):
            shift = shifts()[:, idx]
            points = [x[idx] + d[:, None] for x, d in zip(base, shift)]
            loss = (scene.views.loss(points, idx) * scene.valid[idx]).sum()
            (loss + 300 * shift.square().sum()).backward()
        corrected = torch.einsum("tij,stj->sti", scene.world[:, :3, :3], shifts())
        (800 * sum(acceleration(x, ok) for x, ok in zip(corrected, moving))).backward()
        opt.step()
    shift = shifts().detach()
    scene.trans += shift[0]
    for h, d in zip(scene.hands, shift[1:]):
        h.center += d


class Collision:
    """Alternating closest-point updates with differentiable signed residuals."""

    def __init__(self, scene, hand):
        self.scene, self.hand = scene, hand

    def evaluate(self, points, refresh=True):
        # Everything is expressed in the current object's canonical frame.
        # Reverse samples keep barycentric coordinates, so their gradients
        # reach MANO pose as well as both rigid transforms.
        if refresh:
            x = array(points)
            sd, xyz, n, _ = self.scene.surface.nearest(x)
            self.xyz, self.normal = points.new_tensor(xyz), points.new_tensor(n)
            direction = (points.detach() - self.xyz) * points.new_tensor(np.sign(sd))[..., None]
            self.dir = torch.where(
                direction.norm(dim=-1, keepdim=True) > 1e-7,
                F.normalize(direction, dim=-1),
                self.normal,
            )
            samples = self.scene.samples[::4].expand(len(points), -1, -1)
            tri, w, sign = reverse_associations(x, self.hand.model.closed, array(samples))
            self.tri = torch.as_tensor(tri, device=points.device)
            self.weights = points.new_tensor(w)[..., None]
            self.batch = torch.arange(len(points), device=points.device)[:, None, None]
            self.samples = samples
            diff = samples - self.closest(points.detach())
            self.reverse_dir = F.normalize(diff * points.new_tensor(sign)[..., None], dim=-1)
        signed = ((points - self.xyz) * self.dir).sum(-1)
        reverse = ((self.samples - self.closest(points)) * self.reverse_dir).sum(-1)
        inside = F.relu(-torch.cat((signed, reverse), dim=1))
        peak = inside.amax(1)
        penalty = 1500 * inside.mean(1) + 35000 * peak.square()
        return penalty, peak

    def closest(self, points):
        return (points[self.batch, self.tri] * self.weights).sum(2)


def _rigid_batch(scene, idx, shifts, targets, steps, temporal_start=None):
    """Optimize all hands against one object transform per hypothesis."""
    anchors = torch.stack([torch.zeros_like(scene.trans[idx]), *shifts])
    delta = anchors.clone().requires_grad_()
    angles = torch.zeros_like(delta, requires_grad=True)
    opt = torch.optim.Adam([{"params": delta, "lr": 0.002}, {"params": angles, "lr": 0.009}])
    collision = [Collision(scene, h) for h in scene.hands]
    normals = [vertex_normals(h.local[idx], h.model.faces) for h in scene.hands]
    # Midpoint samples catch between-frame collisions during approach and
    # release. Never mix neighbouring entries in an unordered hypothesis batch.
    swept = []
    if temporal_start is not None:
        for h in scene.hands:
            ok, contact = h.valid[idx], h.active[idx]
            pairs = torch.where(ok[1:] & ok[:-1] & ~(contact[1:] & contact[:-1]))[0]
            swept.append((pairs, Collision(scene, h)))
    movable = torch.ones((len(idx), 1), device=idx.device)
    if temporal_start is not None:
        movable = (idx >= temporal_start)[:, None]
    for step in range(steps + 1):
        eta = 0 if temporal_start is not None else max(0.0, 1 - step / max(steps * 0.75, 1))
        r = rotation(bounded(angles[0], radians(12)) * movable) @ scene.rot[idx]
        t = scene.trans[idx] + bounded(delta[0], 0.05) * movable
        obj = apply(scene.samples, r, t)
        points = [obj]
        cost = torch.zeros(len(idx), device=idx.device)
        violation = torch.zeros_like(cost)
        state = [world_state(scene, idx, r, t)]
        relative = []
        transforms = [(r, t)]
        if scene.support is not None:
            height = scene.heights(obj, idx) - scene.support
            cost += 30000 * torch.where(scene.grounded[idx], height, F.relu(-height)).square()
        for i, h in enumerate(scene.hands):
            valid = h.valid[idx]
            active = h.active[idx]
            move_hand = valid[:, None] * movable
            hr = rotation(bounded(angles[i + 1], radians(10)) * move_hand) @ h.rot[idx]
            ht = h.center[idx] + bounded(delta[i + 1], 0.10) * move_hand
            verts = apply(h.local[idx], hr, ht)
            transforms.append((hr, ht))
            points.append(verts)
            state.append(world_state(scene, idx, hr, ht) * valid[:, None])
            rel_rot = r.transpose(-1, -2) @ hr
            rel_t = ((ht - t)[:, None] @ r)[:, 0]
            relative.append(torch.cat([rel_t, 0.04 * rel_rot.flatten(1)], 1) * valid[:, None])
            local = apply(h.local[idx], rel_rot, rel_t)
            c = collision[i]
            penalty, peak = c.evaluate(local, step % 3 == 0 or step == steps)
            cost += penalty * valid
            if temporal_start is not None and len(swept[i][0]):
                pairs, check = swept[i]
                midpoint = (local[pairs] + local[pairs + 1]) * 0.5
                mid_penalty, _ = check.evaluate(midpoint, step % 3 == 0 or step == steps)
                cost = cost.index_add(0, pairs + 1, 0.5 * mid_penalty)
            violation += F.relu(peak - 0.006) * valid
            if scene.support is not None:
                cost += 30000 * F.relu(scene.support - scene.heights(verts, idx)).square() * valid
            weight = h.prob[idx] * (h.prob[idx] > 0.8) * active[:, None]
            weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-8)
            ray = torch.where(torch.isfinite(targets[i]), targets[i], c.xyz)
            distance = (local - c.xyz).norm(dim=-1)
            opposition = ((normals[i] @ rel_rot.transpose(-1, -2)) * c.normal).sum(-1)
            surf = 18000 * distance.square() + 0.3 * (1 + opposition)
            cost += (
                (eta * 18000 * (local - ray).square().sum(-1) + (1 - eta) * surf) * weight
            ).sum(1)
            violation += F.relu((distance * weight).sum(1) - 0.012)
        cost += scene.views.loss(points, idx)
        # Common score excludes the temporary ray and anchor terms.
        cost += 300 * delta.square().sum((0, 2)) + 2 * angles.square().sum((0, 2))
        if step == steps:
            break
        loss = cost.sum() + eta * 1000 * (delta - anchors).square().sum()
        if temporal_start is not None:
            loss += 1000 * acceleration(state[0], scene.valid[idx])
            for h, x in zip(scene.hands, state[1:]):
                loss += 1000 * acceleration(x, h.valid[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (
        array(cost),
        array(violation),
        array(torch.cat(relative, 1)),
        array(torch.cat(state, 1)),
        [(a.detach(), b.detach()) for a, b in transforms],
    )


def _starts(scene, t):
    r = array(scene.rot[t])
    origin = -array(scene.trans[t]) @ r
    starts = []
    for hand in scene.hands:
        vertices = array(hand.local[t] @ hand.rot[t].T + hand.center[t])
        axis = vertices.mean(0)
        axis /= max(np.linalg.norm(axis), 1e-8)
        if hand.active[t]:
            options = diverse_starts(
                scene.surface, vertices @ r + origin, origin, array(hand.prob[t]), hand.graph
            )
        else:
            options = [(0.0, np.full_like(vertices, np.nan))]
        starts.append([(axis * d, target) for d, target in options])
    return product(*starts)


def _write_pose(scene, idx, transforms):
    scene.rot[idx], scene.trans[idx] = transforms[0]
    for h, (r, t) in zip(scene.hands, transforms[1:]):
        h.rot[idx], h.center[idx] = r, t


def coarse(scene, steps):
    """Independent candidates, geometric safety gate, then second-order DP."""
    device = scene.valid.device
    diagnostics = np.zeros((len(scene.valid), 3))
    for first, last in runs(array(scene.valid)):
        candidates = []
        # Optimize in short batches, but select the path across the entire run.
        for start in range(first, last, 16):
            hypotheses = [
                (t, choices)
                for t in range(start, min(start + 16, last))
                for choices in _starts(scene, t)
            ]
            for j in range(0, len(hypotheses), 32):
                frames, choices = zip(*hypotheses[j : j + 32])
                idx = torch.tensor(frames, device=device)
                shift, ray = [], []
                for hands in zip(*choices):
                    s, y = zip(*hands)
                    shift.append(scene.trans.new_tensor(np.stack(s)))
                    ray.append(scene.trans.new_tensor(np.stack(y)))
                cost, bad, rel, world, tf = _rigid_batch(scene, idx, shift, ray, steps)
                for k, t in enumerate(frames):
                    if not np.isfinite([cost[k], bad[k]]).all():
                        continue
                    if not candidates or candidates[-1][0] != t:
                        candidates.append((t, []))
                    candidates[-1][1].append(
                        (cost[k], bad[k], rel[k], world[k], [(r[k], x[k]) for r, x in tf])
                    )
        if len(candidates) != last - first:
            raise FloatingPointError("All rigid candidates invalid for at least one frame")
        width = max(len(items) for _, items in candidates)
        costs = np.full((last - first, width), np.inf)
        rel = np.zeros((*costs.shape, 12 * len(scene.hands)))
        world = np.zeros((*costs.shape, 12 * (1 + len(scene.hands))))
        for i, (_, items) in enumerate(candidates):
            minimum = min(item[1] for item in items)
            # 1 mm tolerance allows temporal DP to trade sub-millimeter violation
            # differences for smooth hand-object trajectories.
            for k, (score, bad, relative, state, _) in enumerate(items):
                if bad <= minimum + 1e-3:
                    costs[i, k], rel[i, k], world[i, k] = score, relative, state
        hand_valid = np.stack([array(h.valid[first:last]) for h in scene.hands], axis=1)
        path = temporal_path(costs, rel, world, hand_valid)
        for (t, items), k in zip(candidates, path):
            _write_pose(scene, t, items[k][-1])
            diagnostics[t] = [len(items), k, items[k][1]]
        for start in range(first, last, 32):
            idx = torch.arange(max(first, start - 2), min(last, start + 32), device=device)
            shifts = [torch.zeros_like(h.center[idx]) for h in scene.hands]
            targets = [torch.full_like(h.local[idx], torch.nan) for h in scene.hands]
            *_, tf = _rigid_batch(
                scene, idx, shifts, targets, max(1, steps // 3), temporal_start=start
            )
            _write_pose(scene, idx, tf)
    return diagnostics


def fine(scene, h, steps):
    rel = (h.vertices() - scene.trans[:, None]) @ scene.rot
    origins = (-scene.trans[:, None] @ scene.rot)[:, 0]
    normals = vertex_normals(rel, h.model.faces)
    target, weight = stable_contacts(
        scene.surface,
        array(rel),
        array(normals),
        array(origins),
        array(h.pose),
        array(h.prob),
        array(h.active),
        h.graph,
        h.model.regions,
    )
    target = rel.new_tensor(target)
    weight = rel.new_tensor(weight)
    # Object pose and shape are fixed throughout this solve.
    for start, end in runs(array(h.valid & scene.valid)):
        for begin in range(start, end, 64):
            # Keep the previous two refined frames fixed at the window boundary.
            idx = torch.arange(max(begin - 2, start), min(begin + 64, end), device=rel.device)
            moving = (idx >= begin)[:, None]
            dt = torch.zeros_like(h.center[idx], requires_grad=True)
            dr = torch.zeros_like(dt, requires_grad=True)
            da = torch.zeros_like(h.pose[idx], requires_grad=True)
            opt = torch.optim.Adam(
                [
                    {"params": dt, "lr": 0.001},
                    {"params": dr, "lr": 0.005},
                    {"params": da, "lr": 0.0055},
                ]
            )
            collision = Collision(scene, h)
            for step in range(steps + 1):
                r = rotation(bounded(dr, 0.35) * moving) @ h.rot[idx]
                t = h.center[idx] + bounded(dt, 0.06) * moving
                pose = h.pose[idx] + bounded(da, 0.45) * moving[:, :, None]
                if step == steps:
                    break
                verts = apply(h.model(pose), r, t)
                local = (verts - scene.trans[idx, None]) @ scene.rot[idx]
                penalty, _ = collision.evaluate(local, step % 5 == 0)
                contact = ((local - target[idx]).square().sum(-1) * weight[idx]).sum(1)
                loss = penalty + 30000 * contact
                if scene.support is not None:
                    loss += 35000 * F.relu(scene.support - scene.heights(verts, idx)).square()
                # Limit large joint excursions and emphasize the pose prior
                # on frames without stable attraction.
                loss += (
                    600 * dt.square().sum(1) + dr.square().sum(1) + 0.3 * da.square().sum((1, 2))
                )
                loss += 3 * F.relu(pose.norm(dim=-1) - 1.9).square().sum(1)
                state = world_state(scene, idx, r, t)
                total = (
                    loss.sum()
                    + 800 * acceleration(state, h.valid[idx])
                    + 0.25 * acceleration(pose, h.valid[idx])
                )
                opt.zero_grad()
                total.backward()
                opt.step()
            h.rot[idx], h.center[idx], h.pose[idx] = r.detach(), t.detach(), pose.detach()
    h.local = h.model(h.pose)
    return array(target), array(weight)
