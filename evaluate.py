"""Score every trained variant, and two references, on the 250 test frames against LiDAR.

    python3 evaluate.py

Writes results/evaluation.json and prints the tables in the README.
"""

from __future__ import annotations

import json
import pathlib

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from depth import geometry, kitti, metrics
from depth.model import load
from train import CALIB, DRIVE, POSES, VARIANTS, pick_device

ROOT = pathlib.Path(__file__).resolve().parent


def lidar_truth(drive, frames):
    cache = drive.folder / "lidar_depth_test.npz"                                           # next to the data
    if cache.exists():
        stored = np.load(cache)
        if list(stored["frames"]) == list(frames):
            return list(stored["depth"])
    depth = [drive.lidar_depth(i) for i in frames]
    np.savez_compressed(cache, frames=np.array(frames), depth=np.stack(depth))
    return depth


@torch.no_grad()
def predict(model, drive, frames, device, full_size):
    width, height = full_size
    out = []
    for start in range(0, len(frames), 16):
        part = frames[start:start + 16]
        image = torch.from_numpy(drive.images[part, 0]).to(device).permute(0, 3, 1, 2).float() / 255
        disparity = F.interpolate(model(image)[0], (height, width), mode="bilinear", align_corners=False)
        out += list(geometry.disparity_to_depth(disparity)[:, 0].cpu().numpy())
    return out


def semi_global_matching(drive, frames):
    """Classic stereo matching (OpenCV SGBM) on both full-size images. Where it finds no match there is no depth."""
    matcher = cv2.StereoSGBM_create(0, 128, 5, P1=8 * 3 * 25, P2=32 * 3 * 25, uniquenessRatio=10, speckleWindowSize=100,
                                    speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    out = []
    for i in frames:
        left, right = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in drive.full_size_pair(i))
        disparity = matcher.compute(left, right).astype(np.float32) / 16
        out.append(np.where(disparity > 0, drive.calib.K[0, 0] * drive.calib.baseline / np.maximum(disparity, 1e-3), 0.0))
    return out


def average_depth(drive, full_size):
    """The mean LiDAR depth of each pixel over the training frames: what knowing nothing about this image gives."""
    total, count = np.zeros(full_size[::-1]), np.zeros(full_size[::-1])
    for i in kitti.TRAIN[::5]:
        d = drive.lidar_depth(i)
        total += d
        count += d > 0
    mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    rows = np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan for row in mean])   # pixels never hit: their row
    filled = np.where(np.isnan(mean), rows[:, None], mean)
    return np.nan_to_num(filled, nan=np.nanmedian(filled))


def score(predictions, truths, median_scaling=False, need_prediction=False):
    rows = []
    for p, t in zip(predictions, truths):
        if need_prediction:
            t = np.where(p > 0, t, 0.0)
        rows.append(metrics.scores(np.maximum(p, metrics.MIN_DEPTH), t, median_scaling))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    device = pick_device()
    drive = kitti.Drive(DRIVE, CALIB, POSES)
    frames = list(kitti.TEST)
    full_size = drive.calib.size
    truths = lidar_truth(drive, frames)
    results = {}
    results["Average depth of each pixel (uses LiDAR from training frames)"] = score([average_depth(drive, full_size)] * len(frames), truths)
    for name in VARIANTS:
        path = ROOT / f"weights/{name}.pt"
        if path.exists():
            model, _ = load(path, device)
            predictions = predict(model, drive, frames, device, full_size)
            results[name] = score(predictions, truths)
            results[name + ", scaled to the median"] = score(predictions, truths, median_scaling=True)
    sgm = semi_global_matching(drive, frames)
    results["Stereo matching, both images (SGBM)"] = score(sgm, truths, need_prediction=True)
    results["Stereo matching, both images (SGBM)"]["coverage"] = float(np.mean([((p > 0) & (t > 0) & metrics.crop(*t.shape)).sum() / ((t > 0) & metrics.crop(*t.shape)).sum()
                                                                                for p, t in zip(sgm, truths)]))
    print("| Method | Abs rel | Sq rel | RMSE (m) | RMSE log | δ < 1.25 | δ < 1.25² | δ < 1.25³ | Scale |\n|" + "---|" * 9)
    for name, r in results.items():
        print(f"| {name} | {r['abs_rel']:.3f} | {r['sq_rel']:.3f} | {r['rmse']:.2f} | {r['rmse_log']:.3f} | {r['a1']:.3f} | {r['a2']:.3f} | {r['a3']:.3f} | {r['scale']:.2f} |")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps({"test_frames": [frames[0], frames[-1]], "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
