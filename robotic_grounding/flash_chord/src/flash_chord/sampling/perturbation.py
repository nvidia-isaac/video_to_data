# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External object-wrench perturbations for robust grasp optimization and verification.

Inspired by *Do as I Do* (Paliwal et al., 2026), injecting small random forces and
torques onto manipulated objects during rollouts eliminates fragile local minima
(such as unstable fingertip balancing) and verifies force-closed grasps before
exporting trajectories or deploying to hardware.
"""

from __future__ import annotations

import numpy as np

from flash_chord.sampling.config import PerturbationConfig


def sample_object_wrenches(
    world_count: int,
    num_objects: int,
    config: PerturbationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample clipped random external forces [N] and torques [N*m] per (world, object).

    Returns:
        ``(forces, torques)`` each with shape ``(world_count * num_objects, 3)`` as
        ``float32``. Worlds/objects masked out by ``apply_probability`` receive zeros.
    """
    total = int(world_count) * int(num_objects)
    if total == 0 or not config.enabled:
        zeros = np.zeros((total, 3), dtype=np.float32)
        return zeros, zeros.copy()

    active = rng.random(total) < config.apply_probability
    forces = np.zeros((total, 3), dtype=np.float32)
    torques = np.zeros((total, 3), dtype=np.float32)
    if active.any():
        count = int(active.sum())
        if config.force_std_n > 0.0:
            raw_f = rng.normal(0.0, config.force_std_n, size=(count, 3))
            forces[active] = np.clip(raw_f, -config.max_force_n, config.max_force_n).astype(np.float32)
        if config.torque_std_nm > 0.0:
            raw_t = rng.normal(0.0, config.torque_std_nm, size=(count, 3))
            torques[active] = np.clip(raw_t, -config.max_torque_nm, config.max_torque_nm).astype(
                np.float32
            )
    return forces, torques


_ADD_WRENCHES_KERNEL = None


def _get_add_wrenches_kernel():
    """Lazily compile and cache the Warp kernel that adds external wrenches to ``body_f``."""
    global _ADD_WRENCHES_KERNEL
    if _ADD_WRENCHES_KERNEL is None:
        import warp as wp

        @wp.kernel
        def _add_body_wrenches(
            body_ids: wp.array(dtype=wp.int32),
            ext_force: wp.array(dtype=wp.vec3),
            ext_torque: wp.array(dtype=wp.vec3),
            out_body_f: wp.array(dtype=wp.spatial_vector),
        ) -> None:
            idx = wp.tid()
            bid = body_ids[idx]
            cur = out_body_f[bid]
            f = wp.spatial_top(cur) + ext_force[idx]
            t = wp.spatial_bottom(cur) + ext_torque[idx]
            out_body_f[bid] = wp.spatial_vector(f, t)

        _ADD_WRENCHES_KERNEL = _add_body_wrenches
    return _ADD_WRENCHES_KERNEL


def add_wrenches_to_body_f(
    body_f,
    object_root_body_ids,
    forces: np.ndarray,
    torques: np.ndarray,
    device=None,
) -> None:
    """Accumulate external object wrenches into Newton/Warp ``state.body_f`` in place."""
    import warp as wp

    count = len(forces)
    if count == 0:
        return
    kernel = _get_add_wrenches_kernel()
    dev = wp.get_device(device)
    f_wp = wp.array(np.ascontiguousarray(forces, dtype=np.float32), dtype=wp.vec3, device=dev)
    t_wp = wp.array(np.ascontiguousarray(torques, dtype=wp.float32), dtype=wp.vec3, device=dev)
    wp.launch(
        kernel,
        dim=count,
        inputs=[object_root_body_ids, f_wp, t_wp],
        outputs=[body_f],
        device=dev,
    )
