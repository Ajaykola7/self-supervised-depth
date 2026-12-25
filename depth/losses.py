"""How well one image explains another, and how smooth a depth map is."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def ssim_error(a, b):
    """(1 - SSIM) / 2 per pixel, with 3 x 3 windows. 0 for identical images."""
    a, b = F.pad(a, (1, 1, 1, 1), mode="reflect"), F.pad(b, (1, 1, 1, 1), mode="reflect")
    mean = lambda x: F.avg_pool2d(x, 3, 1)                                                  # noqa: E731
    ma, mb = mean(a), mean(b)
    va, vb, cov = mean(a * a) - ma * ma, mean(b * b) - mb * mb, mean(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return ((1 - ssim) / 2).clamp(0, 1)


def photometric(predicted, target, use_ssim=True):
    """(B, 1, H, W): 0.85 SSIM + 0.15 L1, or L1 alone."""
    l1 = (predicted - target).abs().mean(1, keepdim=True)
    if not use_ssim:
        return l1
    return 0.85 * ssim_error(predicted, target).mean(1, keepdim=True) + 0.15 * l1


def smoothness(disparity, image):
    """Depth may jump where the image has an edge, and should be smooth elsewhere."""
    disparity = disparity / (disparity.mean((2, 3), keepdim=True) + 1e-7)
    dx, dy = (disparity[..., :, 1:] - disparity[..., :, :-1]).abs(), (disparity[..., 1:, :] - disparity[..., :-1, :]).abs()
    ix = (image[..., :, 1:] - image[..., :, :-1]).abs().mean(1, keepdim=True)
    iy = (image[..., 1:, :] - image[..., :-1, :]).abs().mean(1, keepdim=True)
    return (dx * torch.exp(-ix)).mean() + (dy * torch.exp(-iy)).mean()
