# SPDX-License-Identifier: Apache-2.0
"""Static-only losses shared by the pinned GW train, PatchMatch and texture scripts."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def static_mask(camera, directory, image):
    """Load on demand, including neighbours not yet drawn by the training sampler."""
    if not directory:
        return None
    h, w = image.shape[-2:]
    key = (str(directory), h, w)
    if getattr(camera, "_static_key", None) != key:
        for suffix in (".png", ".jpg", ".jpeg"):
            path = Path(directory) / (camera.image_name + suffix)
            if path.is_file():
                break
        else:
            raise FileNotFoundError(f"No static mask for {camera.image_name} in {directory}")
        with Image.open(path) as im:
            valid = torch.from_numpy(np.array(im.convert("L")) > 127)[None]
        if valid.shape[-2:] != (h, w):
            # Preserve thin occluders when downsampling.
            valid = F.adaptive_max_pool2d((~valid).float(), (h, w)) == 0
        camera._static_valid = valid
        camera._static_key = key
    return camera._static_valid.to(image.device)


def interior(mask, radius):
    if radius <= 0:
        return mask
    return F.max_pool2d((~mask).float(), radius * 2 + 1, 1, radius) == 0


def masked_mean(values, valid):
    valid = valid.expand_as(values)
    return torch.where(valid, values, 0.).sum() / valid.sum().clamp_min(1)


def masked_photometric(image, target, mask, dssim, fused_ssim, appearance=None):
    """No gradients at masked pixels, including through the exposure offset."""
    image_for_loss = image.masked_fill(~mask, 0.)
    target = target.masked_fill(~mask, 0.)
    corrected = appearance(image_for_loss) if appearance is not None else image_for_loss
    l1 = masked_mean((corrected - target).abs(), mask)
    if not dssim or min(mask.shape[-2:]) < 11:
        return l1
    # Both SSIM inputs are zero on occlusions; equal all-zero patches cost zero.
    # Compensate for lost support without amplifying nearly empty frames.
    support = interior(mask, 5)[:, 5:-5, 5:-5].float().mean()
    similarity = fused_ssim(image_for_loss[None], target[None], padding="valid")
    structural = ((1. - similarity) / support.clamp_min(0.05)).clamp(0., 1.)
    return torch.where(support > 0, (1. - dssim) * l1 + dssim * structural, l1)


def mask_correspondences(valid, reference, neighbour, points, radius):
    """Filter both ends of a patch match in their respective pixel grids."""
    directory = getattr(reference, "_static_masks_dir", None)
    if not directory:
        return valid
    src = static_mask(reference, directory, valid)
    dst = static_mask(neighbour, directory, neighbour.original_image).to(valid.device)
    x, y, z = points.unbind(-1)
    u = x * neighbour.Fx / z.clamp_min(1e-7) + neighbour.Cx
    v = y * neighbour.Fy / z.clamp_min(1e-7) + neighbour.Cy
    h, w = dst.shape[-2:]
    # Allow one extra pixel on the warped side for bilinear sampling.
    safe = interior(dst, radius + 1)[0]
    inside = (z > 0) & (u >= 0) & (v >= 0) & (u <= w-1) & (v <= h-1)
    sampled = safe[v.round().long().clamp(0, h-1), u.round().long().clamp(0, w-1)]
    return valid & interior(src, radius)[0] & inside & sampled
