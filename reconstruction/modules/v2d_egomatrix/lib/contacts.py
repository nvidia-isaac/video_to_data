# SPDX-License-Identifier: Apache-2.0
"""Contact intervals, ray hypotheses and canonical targets (EgoMatrix, App. A)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def contact_intervals(confidence, proximity, valid):
    """Eq. 12. Gaps need positive proximity evidence, including at the edges."""
    score = (0.65 * confidence + 0.35 * proximity) * proximity
    score = median_filter(np.where(valid, score, 0.0), size=5, mode="nearest")
    selected = np.zeros(len(valid), bool)
    for a, b in runs((score >= 0.38) & valid & (proximity > 0)):
        if (score[a:b] >= 0.68).sum() >= 3:
            selected[a:b] = True
    for a, b in runs(~selected):
        if (
            a
            and b < len(valid)
            and b - a <= 8
            and valid[a:b].all()
            and (proximity[a:b] >= 0.38).all()
        ):
            selected[a:b] = True
    return selected, score


def adjacency(faces, count):
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    return csr_matrix((np.ones(len(edges)), edges.T), shape=(count, count))


def components(graph, ids):
    if not len(ids):
        return np.empty(0, int)
    return connected_components(graph[ids][:, ids], directed=False)[1]


def diverse_starts(surface, hand, origin, prob, graph, count=5):
    """All inputs in object space. Return offsets in metres and fixed ray targets."""
    ids = np.flatnonzero(prob > 0.8)
    targets = np.full_like(hand, np.nan)
    if not len(ids):
        return [(0.0, targets)]
    labels = components(graph, ids)
    sizes = np.bincount(labels)
    offsets = np.arange(-17, 18) * 0.005
    axis = hand.mean(0) - origin
    axis /= max(np.linalg.norm(axis), 1e-8)
    scan = hand[ids][None] + offsets[:, None, None] * axis
    xyz = np.full_like(scan, np.nan)
    gap = np.full(scan.shape[:2], np.inf)
    ranks = np.zeros_like(gap, int)
    for i, rank, d, point, _ in surface.intersections(origin, scan.reshape(-1, 3)):
        k, j = divmod(i, len(ids))
        if abs(d) < gap[k, j]:
            gap[k, j], xyz[k, j], ranks[k, j] = abs(d), point, min(rank, 8)
    features = []
    for row, hit in zip(ranks, np.isfinite(gap)):
        hist = np.zeros((len(sizes), 10))
        np.add.at(hist, (labels[hit], row[hit]), 1.0)
        n = hist.sum(1)
        hist[:, :9] /= n[:, None].clip(1)
        hist[:, 9] = 0.25 * n / sizes
        features.append(hist.ravel())
    features = np.array(features)
    costs = np.where(np.isfinite(gap), gap, 0.10).mean(1)
    quality = (costs - costs.min()) / max(np.ptp(costs), 1e-8)
    keep = [17]
    while len(keep) < min(count, len(offsets)):
        pool = np.setdiff1d(np.arange(len(offsets)), keep)
        diversity = (
            cdist(features[pool], features[keep], metric="cityblock").min(1) / features.shape[1]
        )
        if diversity.max() > 1e-6:
            best = pool[np.argmax(diversity - 0.05 * quality[pool])]
        else:
            spaced = pool[np.abs(pool[:, None] - keep).min(1) >= 2]
            eligible = spaced if len(spaced) else pool
            best = eligible[np.argmin(costs[eligible])]
        keep.append(int(best))
    out = []
    for k in keep:
        t = targets.copy()
        t[ids] = xyz[k]
        out.append((float(offsets[k]), t))
    return out


def dominant_cluster(points, eps=0.005, min_samples=3):
    """DBSCAN on one vertex track. Return dominant cluster medoid and size."""
    if len(points) < min_samples:
        return None
    distance = cdist(points, points)
    near = distance <= eps
    core = np.flatnonzero(near.sum(1) >= min_samples)
    if not len(core):
        return None
    _, labels = connected_components(csr_matrix(near[core][:, core]), directed=False)
    assignment = np.full(len(points), -1)
    # Assign border points to their first reachable component, never bridge
    # two components through a non-core sample.
    for i in core:
        assignment[near[i] & (assignment < 0)] = labels[np.searchsorted(core, i)]
    label = np.bincount(assignment[assignment >= 0]).argmax()
    ids = np.flatnonzero(assignment == label)
    medoid = ids[distance[ids][:, ids].sum(1).argmin()]
    return points[medoid], len(ids)


def supplement_opposition(surface, points, normals, prob, regions, targets, weight):
    """Add a compatible thumb, pad, palm or finger-side support if unopposed."""
    active = np.flatnonzero(weight > 0)
    if not len(active):
        return
    _, _, n, _ = surface.nearest(targets[active])
    if (n @ n.T < -0.35).any():
        return
    # Dominant MANO skinning joint. 13..15 is thumb, 0 is palm.
    groups = [
        regions >= 13,
        np.isin(regions, [3, 6, 9, 12]),
        regions == 0,
        np.isin(regions, [1, 2, 4, 5, 7, 8, 10, 11]),
    ]
    support = np.average(n, axis=0, weights=weight[active])
    d, xyz, obj_n, _ = surface.nearest(points)
    ok = (np.abs(d) <= 0.015) & ((normals * obj_n).sum(1) < -0.5) & (obj_n @ support < -0.35)
    best = []
    for group in groups:
        ids = np.flatnonzero(group & ok & (prob > 0.25) & (weight == 0))
        if len(ids):
            best.append(ids[np.argmax(prob[ids] - np.abs(d[ids]) / 0.03)])
    if best:
        j = max(best, key=lambda i: prob[i] - abs(d[i]) / 0.03)
        targets[j], weight[j] = xyz[j], 0.5 * prob[j]


def stable_contacts(surface, hands, normals, origins, poses, prob, contact, graph, regions):
    """Track ray correspondences only within a locally stable grasp segment."""
    prob = median_filter(prob, size=(3, 1), mode="nearest")
    raw = np.full_like(hands, np.nan)
    for t in np.flatnonzero(contact):
        ids = np.flatnonzero(prob[t] > 0.8)
        labels = components(graph, ids)
        ids = ids[np.bincount(labels)[labels] >= 3]
        if not len(ids):
            continue
        best = np.full(len(ids), 0.5)
        for i, _, d, xyz, n in surface.intersections(origins[t], hands[t, ids]):
            match = -normals[t, ids[i]] @ n
            if abs(d) <= 0.015 and match > best[i]:
                best[i], raw[t, ids[i]] = match, xyz
    target = np.zeros_like(hands)
    weight = np.zeros(hands.shape[:2])
    for a, b in runs(contact):
        start = a
        for end in range(a + 1, b + 1):
            if end < b:
                motion = np.linalg.norm(hands[end] - hands[start], axis=-1).mean()
                angle = np.linalg.norm(poses[end] - poses[start], axis=-1).mean()
                if motion < 0.025 and angle < 0.22:
                    continue
            segment = slice(start, end)
            valid = np.isfinite(raw[segment, :, 0])
            for i in np.flatnonzero(valid.sum(0) >= 3):
                cluster = dominant_cluster(raw[segment, i][valid[:, i]])
                if cluster is None:
                    continue
                xyz, n = cluster
                target[segment, i] = xyz
                weight[segment, i] = prob[segment, i] * n / (end - start)
            start = end
    for t in np.flatnonzero(contact):
        supplement_opposition(surface, hands[t], normals[t], prob[t], regions, target[t], weight[t])
        # Normalize each connected contact patch independently (Eq. 15).
        ids = np.flatnonzero(weight[t] > 0)
        if len(ids):
            labels = components(graph, ids)
            mass = np.bincount(labels, weights=weight[t, ids])
            weight[t, ids] /= mass[labels] * len(mass)
    return target, weight


def temporal_path(unary, relative, world, hand_valid=None):
    """Second-order DP over poses. Padded or unsafe candidates have infinite cost."""
    if not np.isfinite(unary).any(axis=1).all():
        raise ValueError("No finite pose candidate for a frame")
    if len(unary) == 1:
        return np.array([unary[0].argmin()])

    def pair(i):
        delta = relative[i - 1, :, None] - relative[i, None, :]
        # A missing hand has no observed state. Its zero padding must not
        # attract a wrist to the object centre on reappearance.
        if hand_valid is not None:
            delta *= np.repeat(hand_valid[i - 1] & hand_valid[i], 12)
        return np.square(delta).sum(-1) / 0.015**2

    costs = unary[0, :, None] + unary[1, None, :] + pair(1)
    parents = []
    for t in range(2, len(unary)):
        delta = (
            world[t - 2, :, None, None] - 2 * world[t - 1, None, :, None] + world[t, None, None, :]
        )
        if hand_valid is not None:
            present = hand_valid[t - 2 : t + 1].all(axis=0)
            delta *= np.repeat(np.r_[True, present], 12)
        total = costs[:, :, None] + np.square(delta).sum(-1) / 0.012**2
        parents.append(total.argmin(0))
        costs = total.min(0) + pair(t) + unary[t, None, :]
    path = np.empty(len(unary), int)
    path[-2:] = np.unravel_index(costs.argmin(), costs.shape)
    for t in reversed(range(len(parents))):
        path[t] = parents[t][path[t + 1], path[t + 2]]
    return path
