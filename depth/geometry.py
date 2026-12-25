"""Seeing one camera's image from another camera, given depth and the motion between them (PyTorch)."""

from __future__ import annotations

import torch

MIRROR = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0]))


def pixels(height, width, device=None, dtype=torch.float32):
    """(3, h*w) homogeneous pixel coordinates; pixel centres are whole numbers."""
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=dtype), torch.arange(width, device=device, dtype=dtype), indexing="ij")
    return torch.stack([x.reshape(-1), y.reshape(-1), torch.ones(height * width, device=device, dtype=dtype)])


def warp(source, depth, K, T):
    """Rebuild the target image from `source`.

    depth (B, 1, H, W) is the target's depth, K (B, 3, 3) the intrinsics of both, T (B, 4, 4) maps target camera
    coordinates to source camera coordinates. Returns the image (B, C, H, W) and where it is valid (B, 1, H, W).
    """
    batch, _, height, width = depth.shape
    points = torch.linalg.inv(K) @ pixels(height, width, depth.device, depth.dtype) * depth.reshape(batch, 1, -1)
    moved = T[:, :3, :3] @ points + T[:, :3, 3:]
    seen = K @ moved
    z = seen[:, 2:3].clamp_min(1e-6)
    x, y = seen[:, 0:1] / z, seen[:, 1:2] / z
    inside = (moved[:, 2:3] > 1e-3) & (x > -0.5) & (x < width - 0.5) & (y > -0.5) & (y < height - 0.5)
    image = bilinear(source, x.reshape(batch, -1), y.reshape(batch, -1)).reshape(source.shape)
    return image, inside.reshape(batch, 1, height, width).float()


def bilinear(image, x, y):
    """Sample image (B, C, H, W) at pixel positions x, y (B, N), repeating the border.

    Written with gather because PyTorch cannot train through grid_sample on Apple GPUs. Same result as
    grid_sample(..., padding_mode="border", align_corners=False).
    """
    batch, channels, height, width = image.shape
    x, y = x.clamp(0, width - 1), y.clamp(0, height - 1)
    x0, y0 = x.detach().floor().clamp(max=max(width - 2, 0)), y.detach().floor().clamp(max=max(height - 2, 0))
    fx, fy = (x - x0).unsqueeze(1), (y - y0).unsqueeze(1)
    index = (y0 * width + x0).long().unsqueeze(1).expand(batch, channels, x.shape[1])
    flat = image.reshape(batch, channels, height * width)
    right, down = min(1, width - 1), width if height > 1 else 0
    at = lambda offset: flat.gather(2, index + offset)                                    # noqa: E731
    return ((at(0) * (1 - fx) + at(right) * fx) * (1 - fy) + (at(down) * (1 - fx) + at(down + right) * fx) * fy)


def mirror(T):
    """The same motion seen in horizontally flipped images."""
    M = MIRROR.to(T)
    return M @ T @ M


def flipped_intrinsics(K, width):
    K = K.clone()
    K[..., 0, 2] = width - 1 - K[..., 0, 2]
    return K


def disparity_to_depth(disparity, near=0.1, far=100.0):
    """The network's output (0..1) to depth in metres, as in Monodepth2."""
    return 1.0 / (1.0 / far + (1.0 / near - 1.0 / far) * disparity)
