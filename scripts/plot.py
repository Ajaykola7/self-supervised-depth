"""The figure in the README: how the error grows with distance, and predicted against measured depth.

    python3 scripts/plot.py        (after training and evaluate.py)

It holds measurements only: KITTI's photographs may not be redistributed under this repository's licence.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluate  # noqa: E402
from depth import kitti, metrics  # noqa: E402
from depth.model import load  # noqa: E402

EDGES = np.array([3, 5, 7, 10, 14, 20, 28, 40, 80])
LINES = {"Average depth of each pixel": "#9aa0a6", "One camera, trained on stereo pairs": "#1a73e8", "One camera, trained on stereo and motion": "#e8710a",
         "Two cameras, stereo matching (87% of points)": "#188038"}
BEST = "One camera, trained on stereo pairs"


def main(every=2):
    drive = kitti.Drive(evaluate.DRIVE, evaluate.CALIB, evaluate.POSES)
    frames, size = list(kitti.TEST), drive.calib.size
    truths = evaluate.lidar_truth(drive, frames)[::every]
    frames = frames[::every]
    if not (ROOT / "weights/stereo.pt").exists():
        raise SystemExit("scripts/plot.py needs weights/stereo.pt: run `python3 train.py --variant stereo` first")
    guesses = {"Average depth of each pixel": [evaluate.average_depth(drive, size)] * len(frames)}
    for label, name in ((BEST, "stereo"), ("One camera, trained on stereo and motion", "stereo-and-motion")):
        if (ROOT / f"weights/{name}.pt").exists():      # the second network is optional: its line is left out if it was not trained
            guesses[label] = evaluate.predict(load(ROOT / f"weights/{name}.pt")[0], drive, frames, "cpu", size)
    guesses["Two cameras, stereo matching (87% of points)"] = evaluate.semi_global_matching(drive, frames)
    keep = [(t > metrics.MIN_DEPTH) & (t < 80) & metrics.crop(*t.shape) for t in truths]
    truth = np.concatenate([t[k] for t, k in zip(truths, keep)])
    figure, (error, cloud) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    centres = np.sqrt(EDGES[:-1] * EDGES[1:])
    for label, colour in LINES.items():
        if label not in guesses:
            continue
        guess = np.concatenate([g[k] for g, k in zip(guesses[label], keep)])
        found = guess > 0
        values = [np.mean(np.abs(guess - truth)[found & (truth >= a) & (truth < b)] / truth[found & (truth >= a) & (truth < b)]) for a, b in zip(EDGES, EDGES[1:])]
        error.semilogx(centres, 100 * np.array(values), "o-", ms=4, color=colour, label=label)
        if label == BEST:
            image = cloud.hist2d(np.log10(truth), np.log10(np.clip(guess, 2, 90)), bins=160, range=[[np.log10(3), np.log10(80)]] * 2, norm=LogNorm(), cmap="Blues")[3]
    ticks = [3, 5, 10, 20, 40, 80]
    error.set_xticks(ticks, ticks)
    error.minorticks_off()
    error.set_xlabel("true distance (m, LiDAR)")
    error.set_ylabel("mean relative error (%)")
    error.set_ylim(0, None)
    error.grid(alpha=0.3)
    error.legend(fontsize=8)
    error.set_title("Error by distance, on road the network never saw")
    cloud.plot([0.4, 2], [0.4, 2], color="black", lw=1)
    for set_ticks in (cloud.set_xticks, cloud.set_yticks):
        set_ticks(np.log10(ticks), ticks)
    cloud.set_xlabel("true distance (m, LiDAR)")
    cloud.set_ylabel("predicted from one image (m)")
    cloud.set_title("Every LiDAR point, trained on stereo pairs")
    figure.colorbar(image, ax=cloud, label="points")
    figure.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs/error_by_distance.png", dpi=130, metadata={"Software": None})
    print("wrote docs/error_by_distance.png")


if __name__ == "__main__":
    main()
