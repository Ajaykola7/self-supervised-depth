"""The usual depth scores (Eigen et al. 2014), on the pixels where the LiDAR measured something."""

from __future__ import annotations

import numpy as np

NAMES = ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3")
MIN_DEPTH, MAX_DEPTH = 1e-3, 80.0


def crop(height, width):
    """The crop of Garg et al. (2016), used by most papers: drops the sky and the image borders."""
    mask = np.zeros((height, width), bool)
    mask[int(0.40810811 * height):int(0.99189189 * height), int(0.03594771 * width):int(0.96405229 * width)] = True
    return mask


def scores(predicted, truth, median_scaling=False):
    """predicted and truth are depth images of the same size in metres; truth is 0 where unknown."""
    valid = (truth > MIN_DEPTH) & (truth < MAX_DEPTH) & crop(*truth.shape)
    p, t = predicted[valid].astype(np.float64), truth[valid].astype(np.float64)
    ratio = np.median(t) / np.median(p)
    if median_scaling:
        p = p * ratio
    p = np.clip(p, MIN_DEPTH, MAX_DEPTH)
    within = np.maximum(t / p, p / t)
    return {"abs_rel": np.mean(np.abs(t - p) / t), "sq_rel": np.mean((t - p) ** 2 / t), "rmse": np.sqrt(np.mean((t - p) ** 2)),
            "rmse_log": np.sqrt(np.mean((np.log(t) - np.log(p)) ** 2)), "a1": np.mean(within < 1.25), "a2": np.mean(within < 1.25 ** 2),
            "a3": np.mean(within < 1.25 ** 3), "scale": ratio, "points": int(valid.sum())}
