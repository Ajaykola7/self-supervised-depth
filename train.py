"""Train the depth network without depth labels.

    python3 train.py --variant stereo-and-motion

The loss asks: if this depth were right, could the left image be rebuilt from the right one (stereo), and from the
frames just before and after (motion, known from the car's GPS and IMU)? Variants switch parts of that off.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
from torch.nn import functional as F

from depth import geometry, kitti, losses
from depth.model import DepthNet, save

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets"
DRIVE = DATA / "kitti-raw/2011_09_30/2011_09_30_drive_0027_sync"
CALIB = DATA / "kitti-raw-calib/2011_09_30"
POSES = DATA / "kitti-poses/dataset/poses/07.txt"

VARIANTS = {
    "stereo-l1": dict(ssim=False, smooth=0.0, motion=False),
    "stereo-ssim": dict(ssim=True, smooth=0.0, motion=False),
    "stereo": dict(ssim=True, smooth=1e-3, motion=False),
    "stereo-and-motion-averaged": dict(ssim=True, smooth=1e-3, motion=True, minimum=False, automask=False),
    "stereo-and-motion": dict(ssim=True, smooth=1e-3, motion=True),
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def loss_function(model, target, sources, K, options, network_input=None):
    """target (B, 3, H, W); sources: list of (image, T target->source, is_neighbour_frame).

    For every pixel the best-fitting source counts (Monodepth2's minimum reprojection), so a part of the scene hidden in
    one source can be seen in another. Pixels that look the same in an unwarped neighbour frame are ignored (auto-mask):
    things moving with the car, or a car standing still, would otherwise teach infinite depth.
    """
    height, width = target.shape[-2:]
    disparities = model(target if network_input is None else network_input)
    total = 0.0
    for scale, disparity in enumerate(disparities):
        depth = geometry.disparity_to_depth(F.interpolate(disparity, (height, width), mode="bilinear", align_corners=False))
        errors = torch.cat([losses.photometric(geometry.warp(image, depth, K, T)[0], target, options["ssim"]) for image, T, _ in sources], 1)
        if options.get("minimum", True):
            if options.get("automask", True) and any(neighbour for _, _, neighbour in sources):
                still = torch.cat([losses.photometric(image, target, options["ssim"]) for image, _, neighbour in sources if neighbour], 1)
                errors = torch.cat([still + 1e-5 * torch.randn_like(still), errors], 1)
            per_pixel = errors.min(1).values
        else:
            per_pixel = errors.mean(1)
        total = total + per_pixel.mean()
        if options["smooth"]:
            small = F.interpolate(target, disparity.shape[-2:], mode="area")
            total = total + options["smooth"] * losses.smoothness(disparity, small) / 2 ** scale
    return total / len(disparities)


def jitter(images, generator):
    """Random brightness, contrast and saturation for the network's input only; the loss sees the real images."""
    b = images.shape[0]
    pick = lambda low, high: (low + (high - low) * torch.rand(b, 1, 1, 1, generator=generator)).to(images)       # noqa: E731
    grey = images.mean(1, keepdim=True)
    out = grey + (images - grey) * pick(0.8, 1.2)
    out = out.mean((1, 2, 3), keepdim=True) + (out - out.mean((1, 2, 3), keepdim=True)) * pick(0.8, 1.2)
    return (out * pick(0.8, 1.2)).clamp(0, 1)


def batches(drive, options, batch, generator, device):
    """Endless random batches from the training frames: left image, sources, intrinsics, with random mirroring."""
    images = torch.from_numpy(drive.images).to(device)                                     # uint8 (n, 2, h, w, 3)
    as_float = lambda x: x.permute(0, 3, 1, 2).float() / 255                               # noqa: E731
    K0 = torch.tensor(drive.K, dtype=torch.float32, device=device)
    stereo = torch.tensor(drive.calib.left_to_right, dtype=torch.float32, device=device)
    train = np.array(kitti.TRAIN)
    while True:
        pick = train[torch.randint(len(train), (batch,), generator=generator).numpy()]
        flip = (torch.rand(batch, generator=generator) < 0.5).to(device)
        def maybe_flip(x):
            return torch.where(flip[:, None, None, None], x.flip(3), x)
        def maybe_mirror(T):
            return torch.where(flip[:, None, None], geometry.mirror(T), T)
        target = maybe_flip(as_float(images[pick, 0]))
        sources = [(maybe_flip(as_float(images[pick, 1])), maybe_mirror(stereo.expand(batch, 4, 4)), False)]
        if options["motion"]:
            for step in (-1, 1):
                T = torch.tensor(np.stack([drive.motion(i, i + step) for i in pick]), dtype=torch.float32, device=device)
                sources.append((maybe_flip(as_float(images[pick + step, 0])), maybe_mirror(T), True))
        K = torch.where(flip[:, None, None], geometry.flipped_intrinsics(K0, drive.size[0]), K0).expand(batch, 3, 3)
        yield target, sources, K


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, default="stereo-and-motion")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    device, options = pick_device(), VARIANTS[arguments.variant]
    torch.manual_seed(arguments.seed)
    generator = torch.Generator().manual_seed(arguments.seed)
    drive = kitti.Drive(DRIVE, CALIB, POSES)
    model = DepthNet().to(device).train()
    optimiser = torch.optim.Adam(model.parameters(), arguments.lr)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimiser, [int(0.75 * arguments.steps)], 0.1)
    history, running, begin = [], None, time.time()
    for step, (target, sources, K) in zip(range(arguments.steps), batches(drive, options, arguments.batch, generator, device)):
        loss = loss_function(model, target, sources, K, options, jitter(target, generator) if torch.rand(1, generator=generator) < 0.5 else target)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if (step + 1) % 250 == 0:
            if not np.isfinite(running):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            history.append({"step": step + 1, "loss": running, "minutes": (time.time() - begin) / 60})
            print(f"{step + 1:6d}  loss {running:.4f}  {history[-1]['minutes']:.1f} min", flush=True)
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    save(model, ROOT / f"weights/{arguments.variant}.pt", variant=arguments.variant, size=list(drive.size))
    (ROOT / f"results/training_{arguments.variant}.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
