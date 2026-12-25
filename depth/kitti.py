"""KITTI raw: rectified colour images, calibration, LiDAR depth for scoring, and camera poses."""

from __future__ import annotations

import pathlib

import numpy as np
from PIL import Image

# The drive returns to its start, so a test stretch taken from the end would show places seen in training.
# Frames 590 to 839 are at least 40 m from every training frame; 40 frames on each side are left out.
TEST = range(590, 840)
TRAIN = [*range(1, 550), *range(880, 1100)]        # each has a neighbour on both sides


def read_values(path):
    """A KITTI calibration file as {key: numbers}. Lines that are not numbers (dates) are skipped."""
    values = {}
    for line in pathlib.Path(path).read_text().splitlines():
        key, _, rest = line.partition(":")
        try:
            values[key.strip()] = np.array([float(x) for x in rest.split()])
        except ValueError:
            continue
    return values


def translation(t):
    T = np.eye(4)
    T[:3, 3] = t
    return T


class Calibration:
    """The left (2) and right (3) colour cameras, rectified, and the LiDAR.

    Rectified camera i sees a point X given in rectified camera 0 coordinates at K (X + t_i).
    """

    def __init__(self, folder):
        folder = pathlib.Path(folder)
        cam, velo = read_values(folder / "calib_cam_to_cam.txt"), read_values(folder / "calib_velo_to_cam.txt")
        P2, P3 = cam["P_rect_02"].reshape(3, 4), cam["P_rect_03"].reshape(3, 4)
        self.K = P2[:, :3].copy()
        self.size = tuple(int(v) for v in cam["S_rect_02"])                       # width, height
        self.t2, self.t3 = np.linalg.solve(self.K, P2[:, 3]), np.linalg.solve(self.K, P3[:, 3])
        rect, to_cam = np.eye(4), np.eye(4)
        rect[:3, :3] = cam["R_rect_00"].reshape(3, 3)
        to_cam[:3, :3], to_cam[:3, 3] = velo["R"].reshape(3, 3), velo["T"]
        self.velo_to_left = translation(self.t2) @ rect @ to_cam

    @property
    def left_to_right(self):
        """Left camera coordinates to right camera coordinates: a shift along x of about -0.54 m."""
        return translation(self.t3 - self.t2)

    @property
    def baseline(self):
        return float(self.t2[0] - self.t3[0])

    def lidar_depth(self, points):
        """LiDAR points (n, >=3) to a sparse depth image for the left camera; 0 where nothing was measured."""
        width, height = self.size
        X = self.velo_to_left[:3, :3] @ points[:, :3].T + self.velo_to_left[:3, 3:]
        X = X[:, X[2] > 0.1]
        u = self.K @ X
        col, row, z = np.round(u[0] / u[2]).astype(int), np.round(u[1] / u[2]).astype(int), X[2]
        inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        col, row, z = col[inside], row[inside], z[inside]
        depth = np.full((height, width), np.inf)
        np.minimum.at(depth, (row, col), z)                                                 # the nearest point wins
        depth[np.isinf(depth)] = 0.0
        return depth.astype(np.float32)


def scaled_intrinsics(K, from_size, to_size):
    """K for an image resized from (w, h) to (w', h'), with pixel centres at whole numbers."""
    sx, sy = to_size[0] / from_size[0], to_size[1] / from_size[1]
    K = K.copy()
    K[0, 0], K[1, 1] = K[0, 0] * sx, K[1, 1] * sy
    K[0, 2], K[1, 2] = (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
    return K


class Drive:
    """One raw drive, resized and held in memory: images (n, 2, h, w, 3) as uint8, left then right."""

    def __init__(self, folder, calib_folder, poses_file=None, size=(416, 128)):
        folder = pathlib.Path(folder)
        self.folder, self.calib, self.size = folder, Calibration(calib_folder), tuple(size)
        self.left_files = sorted((folder / "image_02" / "data").glob("*.png"))
        self.right_files = sorted((folder / "image_03" / "data").glob("*.png"))
        if not self.left_files or len(self.left_files) != len(self.right_files):
            raise FileNotFoundError(f"no matching colour images in {folder}/image_02 and image_03")
        self.K = scaled_intrinsics(self.calib.K, self.calib.size, self.size)
        self.poses = self._poses(poses_file) if poses_file else None
        self.images = self._load()

    def _load(self):
        cache = self.folder / f"colour_{self.size[0]}x{self.size[1]}.npy"                   # next to the data, not in the repository
        if cache.exists():
            images = np.load(cache)
            if len(images) == len(self.left_files):
                return images
        images = np.stack([[np.asarray(Image.open(path).convert("RGB").resize(self.size, Image.BICUBIC)) for path in pair]
                           for pair in zip(self.left_files, self.right_files)])
        np.save(cache, images)
        return images

    def _poses(self, path):
        """Left colour camera to world, from the odometry benchmark's poses of rectified camera 0."""
        rows = np.loadtxt(path).reshape(-1, 3, 4)
        poses = np.tile(np.eye(4), (len(rows), 1, 1))
        poses[:, :3] = rows
        return poses @ translation(-self.calib.t2)

    def motion(self, target, source):
        """Coordinates in the left camera at frame `target` to those at frame `source`."""
        return np.linalg.inv(self.poses[source]) @ self.poses[target]

    def lidar_depth(self, index):
        path = self.folder / "velodyne_points" / "data" / f"{index:010d}.bin"
        return self.calib.lidar_depth(np.fromfile(path, dtype=np.float32).reshape(-1, 4))

    def full_size_left(self, index):
        return np.asarray(Image.open(self.left_files[index]).convert("RGB"))

    def full_size_pair(self, index):
        return [np.asarray(Image.open(files[index]).convert("RGB")) for files in (self.left_files, self.right_files)]
