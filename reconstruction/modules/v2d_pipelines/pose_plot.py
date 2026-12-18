# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional gsplat checkpoint diagnostics shared by the host pipelines."""

import os

import numpy as np


def plot_pose_grad_from_checkpoint(checkpoint_path: str, output_png: str) -> None:
    """Read the gsplat refinement checkpoint and plot per-frame pose-grad RMS.

    The checkpoint's ``pose_grad_state`` block holds Adam's ``exp_avg_sq``
    (EMA of squared gradients) for each pose parameter, labeled by name.
    Per-frame RMS magnitude is ``sqrt(sum(exp_avg_sq, dim=axes_after_T))``;
    high values indicate frames whose pose was *still being actively
    updated* at the end of training — usually "uncertain" / contested.

    Pure host-side debugging utility; safe to no-op if matplotlib or the
    checkpoint isn't present.
    """
    try:
        import matplotlib.pyplot as plt
        import torch
    except ImportError as e:
        print(f"  Skipping pose-grad plot: missing dependency ({e}).")
        return
    if not os.path.exists(checkpoint_path):
        print(f"  Skipping pose-grad plot: {checkpoint_path} not found.")
        return

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    pg = ckpt.get("pose_grad_state")
    if pg is None:
        print("  Checkpoint has no pose_grad_state — refusing to plot.")
        return

    # Use actual on-disk frame indices for the x-axis when available, so
    # spikes can be matched directly to a frame in the source video. Falls
    # back to positional indices if the checkpoint didn't save them.
    frame_indices = ckpt.get("frame_indices")
    if frame_indices is not None:
        frame_indices = np.asarray(frame_indices, dtype=np.int64)
        xlabel = "frame index"
    else:
        xlabel = "frame index (positional)"

    def _rms(t):
        if t is None:
            return None
        t = t.detach().to(dtype=torch.float32)
        if t.dim() >= 2:
            t = t.reshape(t.shape[0], -1).sum(dim=-1)
        return t.sqrt().cpu().numpy()

    series: list[tuple[str, np.ndarray]] = []
    if (v := _rms(pg.get("obj_axis_angle"))) is not None:
        series.append(("object axis_angle", v))
    if (v := _rms(pg.get("obj_translation"))) is not None:
        series.append(("object translation", v))
    for hi, h in enumerate(pg.get("hands", [])):
        side = h.get("side", f"h{hi}")
        for name in ("global_orient", "hand_pose", "cam_t"):
            v = _rms(h.get(name))
            if v is not None:
                series.append((f"{side} hand {name}", v))

    if not series:
        print("  Pose-grad state is empty — nothing to plot.")
        return

    n_panels = len(series)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(10, max(2, 1.6 * n_panels)),
        sharex=True,
        squeeze=False,
    )
    for ax, (label, v) in zip(axes[:, 0], series):
        # If frame_indices length doesn't match, fall back to positional.
        if frame_indices is not None and len(frame_indices) == len(v):
            xs = frame_indices
        else:
            xs = np.arange(len(v))
        ax.plot(xs, v, lw=0.9)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel(xlabel)
    fig.suptitle("Per-frame Adam exp_avg_sq RMS (high = uncertain pose)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_png)) or ".", exist_ok=True)
    fig.savefig(output_png, dpi=120)
    plt.close(fig)
    print(f"  Wrote pose-grad plot → {output_png}")
