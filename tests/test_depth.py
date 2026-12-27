import pathlib
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from depth import geometry, kitti, losses, metrics
from depth.model import DepthNet, load, save
from train import VARIANTS, loss_function

# The calibration of the drive used here, in KITTI's file format.
CAM_TO_CAM = """calib_time: 09-Jan-2012 14:00:15
S_rect_02: 1.226000e+03 3.700000e+02
R_rect_00: 9.999280e-01 8.085985e-03 -8.866797e-03 -8.123205e-03 9.999583e-01 -4.169750e-03 8.832711e-03 4.241477e-03 9.999520e-01
P_rect_02: 7.070912e+02 0.000000e+00 6.018873e+02 4.688783e+01 0.000000e+00 7.070912e+02 1.831104e+02 1.178601e-01 0.000000e+00 0.000000e+00 1.000000e+00 6.203223e-03
P_rect_03: 7.070912e+02 0.000000e+00 6.018873e+02 -3.334597e+02 0.000000e+00 7.070912e+02 1.831104e+02 1.930130e+00 0.000000e+00 0.000000e+00 1.000000e+00 3.318498e-03
"""
VELO_TO_CAM = """calib_time: 15-Mar-2012 11:51:20
R: 0 -1 0 0 0 -1 1 0 0
T: 0 0 0
"""


def texture(height, width, seed=0):
    """A random image, blurred a little so that it can be interpolated."""
    image = torch.rand(1, 3, height, width, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return F.avg_pool2d(F.pad(image, (1, 1, 1, 1), mode="replicate"), 3, 1)


def layered(height, width, seed=0):
    """Blobs of several sizes, like a real scene: large ones give the loss a slope from far away, small ones make it exact."""
    g = torch.Generator().manual_seed(seed)
    out = 0
    for size in (16, 8, 4, 2):
        out = out + F.interpolate(torch.rand(1, 3, height // size + 2, width // size + 2, generator=g), (height, width), mode="bilinear", align_corners=False)
    return out / 4


def shift(x):
    T = torch.eye(4, dtype=torch.float64)[None]
    T[0, 0, 3] = x
    return T


K = torch.tensor([[[50.0, 0, 31.5], [0, 50.0, 15.5], [0, 0, 1]]], dtype=torch.float64)


class Geometry(unittest.TestCase):
    def test_sampling_matches_pytorch(self):
        g = torch.Generator().manual_seed(0)
        image = torch.rand(2, 3, 7, 11, generator=g, dtype=torch.float64)
        x, y = torch.rand(2, 50, generator=g, dtype=torch.float64) * 14 - 2, torch.rand(2, 50, generator=g, dtype=torch.float64) * 10 - 2
        grid = torch.stack([(2 * x + 1) / 11 - 1, (2 * y + 1) / 7 - 1], -1)[:, None]
        expected = F.grid_sample(image, grid, padding_mode="border", align_corners=False)[:, :, 0]
        np.testing.assert_allclose(geometry.bilinear(image, x, y), expected, atol=1e-12)

    def test_a_wall_seen_from_one_metre_to_the_side(self):
        """A flat wall 5 m away, camera moved 0.5 m left: the image moves by f * b / z = 5 pixels."""
        source = texture(32, 64)
        depth = torch.full((1, 1, 32, 64), 5.0, dtype=torch.float64)
        warped, valid = geometry.warp(source, depth, K, shift(-0.5))
        np.testing.assert_allclose(warped[..., 5:], source[..., :-5], atol=1e-9)
        self.assertEqual(valid[0, 0, :, :5].sum(), 0)                                   # those pixels come from outside the source
        self.assertEqual(valid[0, 0, :, 5:].min(), 1)
        same, _ = geometry.warp(source, depth, K, shift(0.0))
        np.testing.assert_allclose(same, source, atol=1e-12)

    def test_moving_forward_magnifies(self):
        """Driving 1 m towards a wall 4 m away makes everything 4/3 as large, around the image centre."""
        source = texture(31, 63)
        Kc = torch.tensor([[[40.0, 0, 31], [0, 40.0, 15], [0, 0, 1]]], dtype=torch.float64)
        T = torch.eye(4, dtype=torch.float64)[None]
        T[0, 2, 3] = -1.0
        warped, _ = geometry.warp(source, torch.full((1, 1, 31, 63), 4.0, dtype=torch.float64), Kc, T)
        y, x = torch.meshgrid(torch.arange(31.0, dtype=torch.float64), torch.arange(63.0, dtype=torch.float64), indexing="ij")
        expected = geometry.bilinear(source, (31 + (x - 31) * 4 / 3).reshape(1, -1), (15 + (y - 15) * 4 / 3).reshape(1, -1))
        np.testing.assert_allclose(warped.reshape(1, 3, -1), expected, atol=1e-9)

    def test_mirrored_images_and_motion_agree(self):
        """Flipping the images and mirroring the motion gives the flipped result."""
        g = torch.Generator().manual_seed(1)
        source, depth = texture(24, 40, 2), 3 + torch.rand(1, 1, 24, 40, generator=g, dtype=torch.float64)
        T = torch.eye(4, dtype=torch.float64)[None]
        T[0, :3, :3] = torch.tensor(np.array([[0.995, -0.0998, 0], [0.0998, 0.995, 0], [0, 0, 1]]))
        T[0, :3, 3] = torch.tensor([0.3, -0.1, 0.4])
        Kd = torch.tensor([[[30.0, 0, 18.0], [0, 30.0, 11.0], [0, 0, 1]]], dtype=torch.float64)
        straight, _ = geometry.warp(source, depth, Kd, T)
        mirrored, _ = geometry.warp(source.flip(3), depth.flip(3), geometry.flipped_intrinsics(Kd, 40), geometry.mirror(T))
        np.testing.assert_allclose(mirrored.flip(3), straight, atol=1e-9)

    def test_disparity_to_depth(self):
        d = geometry.disparity_to_depth(torch.tensor([0.0, 1.0, 0.5]))
        np.testing.assert_allclose(d[:2], [100.0, 0.1], rtol=1e-6)
        self.assertTrue(0.1 < d[2] < 100)


class Calibration(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        path = pathlib.Path(self.folder.name)
        (path / "calib_cam_to_cam.txt").write_text(CAM_TO_CAM)
        (path / "calib_velo_to_cam.txt").write_text(VELO_TO_CAM)
        self.calib = kitti.Calibration(path)

    def tearDown(self):
        self.folder.cleanup()

    def test_stereo_baseline(self):
        cx, fx = 601.8873, 707.0912                                                     # t = K^-1 p: x = (p_x - c_x p_z) / f_x
        self.assertAlmostEqual(self.calib.baseline, ((46.88783 - cx * 6.203223e-03) - (-333.4597 - cx * 3.318498e-03)) / fx, places=6)
        np.testing.assert_allclose(self.calib.left_to_right[:3, 3], self.calib.t3 - self.calib.t2)

    def test_lidar_point_lands_where_expected(self):
        """LiDAR x forward, y left, z up; with this calibration the camera looks along the LiDAR's x."""
        R = np.array([[0.999928, 0.008085985, -0.008866797], [-0.008123205, 0.9999583, -0.00416975], [0.008832711, 0.004241477, 0.999952]])
        X = R @ np.array([0.0, 0, 10]) + self.calib.t2
        u = self.calib.K @ X
        self.assertAlmostEqual(self.calib.lidar_depth(np.array([[10.0, 0, 0, 1]]))[round(u[1] / u[2]), round(u[0] / u[2])], X[2], places=4)
        to_lidar = np.linalg.inv(self.calib.velo_to_left)                                # three points on one camera ray, and one behind
        ray = np.array([to_lidar[:3, :3] @ (s * X) + to_lidar[:3, 3] for s in (2.0, 1.0, 3.0, -1.0)])
        depth = self.calib.lidar_depth(np.hstack([ray, np.ones((4, 1))]))
        rows, cols = np.nonzero(depth)
        self.assertEqual(len(rows), 1)                                                   # the nearest one wins
        self.assertAlmostEqual(depth[rows[0], cols[0]], X[2], places=4)

    def test_resized_intrinsics(self):
        """A point that projects to pixel (x, y) projects to the matching spot of the resized image."""
        K2 = kitti.scaled_intrinsics(self.calib.K, (1226, 370), (416, 128))
        X = np.array([1.5, -0.4, 12.0])
        u, v = (self.calib.K @ X)[:2] / X[2]
        u2, v2 = (K2 @ X)[:2] / X[2]
        self.assertAlmostEqual(u2, (u + 0.5) * 416 / 1226 - 0.5, places=6)
        self.assertAlmostEqual(v2, (v + 0.5) * 128 / 370 - 0.5, places=6)

    def test_split_keeps_test_frames_apart(self):
        self.assertFalse(set(kitti.TRAIN) & set(range(kitti.TEST[0] - 40, kitti.TEST[-1] + 41)))


class Losses(unittest.TestCase):
    def test_photometric(self):
        a, b = texture(20, 30, 0), texture(20, 30, 1)
        self.assertEqual(losses.photometric(a, a).abs().max(), 0)
        self.assertGreater(losses.photometric(a, b).mean(), 0.05)
        np.testing.assert_allclose(losses.photometric(a, b, use_ssim=False), (a - b).abs().mean(1, keepdim=True))
        np.testing.assert_allclose(losses.ssim_error(a, b), losses.ssim_error(b, a), atol=1e-12)

    def test_smoothness_lets_depth_jump_at_edges(self):
        disparity = torch.ones(1, 1, 8, 8, dtype=torch.float64)
        self.assertEqual(losses.smoothness(disparity, torch.rand(1, 3, 8, 8, dtype=torch.float64)), 0)
        disparity[..., 4:] = 2.0
        flat, edge = torch.full((1, 3, 8, 8), 0.5, dtype=torch.float64), torch.zeros(1, 3, 8, 8, dtype=torch.float64)
        edge[..., 4:] = 1.0
        self.assertLess(losses.smoothness(disparity, edge), 0.5 * losses.smoothness(disparity, flat))


class Scores(unittest.TestCase):
    def test_scores(self):
        truth = np.zeros((100, 200))
        truth[60:90, 20:180] = np.linspace(5, 35, 160)
        perfect = metrics.scores(truth.copy() + 1e-9 * (truth == 0), truth)
        self.assertAlmostEqual(perfect["abs_rel"], 0, places=6)
        self.assertEqual(perfect["a1"], 1.0)
        doubled = metrics.scores(2 * truth + (truth == 0), truth)
        self.assertAlmostEqual(doubled["abs_rel"], 1.0, places=6)
        self.assertEqual(doubled["a1"], 0.0)
        self.assertAlmostEqual(metrics.scores(2 * truth + (truth == 0), truth, median_scaling=True)["abs_rel"], 0, places=6)
        self.assertAlmostEqual(doubled["scale"], 0.5)
        wild = truth.copy() + (truth == 0)
        wild[truth > 30] *= 3                                                         # a few far points badly wrong: the median does not move
        self.assertAlmostEqual(metrics.scores(wild, truth)["scale"], 1.0, places=6)

    def test_crop(self):
        mask = metrics.crop(370, 1226)
        self.assertFalse(mask[:150].any())
        self.assertTrue(mask[200, 600])


class Learning(unittest.TestCase):
    def test_shapes(self):
        out = DepthNet(width=8)(torch.rand(2, 3, 64, 96))                                # sides must be multiples of 32
        self.assertEqual([tuple(d.shape) for d in out], [(2, 1, 64, 96), (2, 1, 32, 48), (2, 1, 16, 24), (2, 1, 8, 12)])
        self.assertTrue(all(((d > 0) & (d < 1)).all() for d in out))

    def test_files_keep_large_statistics(self):
        torch.manual_seed(0)
        model = DepthNet(width=8).eval()
        with torch.no_grad():
            model.stem[1].running_var.fill_(1e6)                                        # too large for half precision
        with tempfile.TemporaryDirectory() as folder:
            save(model, pathlib.Path(folder) / "m.pt")
            back, _ = load(pathlib.Path(folder) / "m.pt")
            x = torch.rand(1, 3, 64, 64)
            np.testing.assert_allclose(back(x)[0].detach(), model(x)[0].detach(), atol=2e-3)
            with torch.no_grad():
                model.heads[0][1].weight[0, 0, 0, 0] = 1e6
            self.assertRaises(ValueError, save, model, pathlib.Path(folder) / "m.pt")

    def test_learns_the_depth_of_a_wall_from_a_stereo_pair(self):
        """No depth labels: only that the left image must be rebuilt from the right one. The wall is 4 m away."""
        torch.manual_seed(0)
        right = layered(64, 96, 3)
        Kf = torch.tensor([[[50.0, 0, 47.5], [0, 50.0, 31.5], [0, 0, 1]]])
        T = shift(-0.4).float()                                                         # left to right: 0.4 m baseline
        left, _ = geometry.warp(right, torch.full((1, 1, 64, 96), 4.0), Kf, T)             # what the left camera sees
        model = DepthNet(width=8)
        optimiser = torch.optim.Adam(model.parameters(), 3e-4)                               # at 1e-3 some runs collapse to one depth
        options = dict(VARIANTS["stereo"])
        for _ in range(250):
            loss = loss_function(model, left, [(right, T, False)], Kf, options)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        model.eval()
        depth = geometry.disparity_to_depth(model(left)[0])[0, 0, 4:-4, 12:-12]             # away from the left edge, which the right camera does not see
        self.assertAlmostEqual(depth.median().item(), 4.0, delta=0.4)

    def test_still_pixels_are_masked(self):
        """A neighbour frame identical to the target (car standing still) must not teach anything: the loss is zero."""
        torch.manual_seed(0)
        image = texture(64, 64, 4).float()
        model = DepthNet(width=8)
        options = dict(VARIANTS["stereo-and-motion"], smooth=0.0)
        T = shift(1.0).float()
        loss = loss_function(model, image, [(image, T, True)], K.float(), options)
        self.assertLess(loss.item(), 1e-4)
        no_mask = loss_function(model, image, [(image, T, True)], K.float(), dict(options, automask=False))
        self.assertGreater(no_mask.item(), 0.01)


if __name__ == "__main__":
    unittest.main()
