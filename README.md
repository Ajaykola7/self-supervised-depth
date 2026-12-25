# self-supervised-depth

A network that estimates how far away everything is from a single photograph, and learned it without ever being shown a
depth. It trains on pairs of cameras (and on the car's own motion) by asking: if this depth were right, could one
picture be rebuilt from the other? Written from scratch in PyTorch, trained from random weights on one KITTI drive,
and scored against LiDAR on a stretch of road it never saw.

![Error by distance, and predicted against measured depth](docs/error_by_distance.png)

## Results

Trained on 769 stereo pairs from KITTI drive 2011_09_30_0027, tested on 250 frames of the same drive that are at least 40 m
from any training frame. Distances in metres, straight from the network; standard KITTI scores on LiDAR points up to
80 m:

| Method | Sees | Relative error | RMSE | Within 25% of the truth |
|---|---|---|---|---|
| Average depth of each pixel over the training frames | nothing (uses LiDAR) | 22.3% | 5.43 m | 67.3% |
| Stereo training, plain pixel differences | one photo | 14.4% | 4.41 m | 79.8% |
| **+ structural similarity (SSIM)** | one photo | **13.4%** | **4.19 m** | 82.0% |
| + smoothness | one photo | 13.5% | 4.30 m | **82.3%** |
| + motion between frames, averaged over views | one photo | 14.8% | 4.52 m | 80.2% |
| + motion, best view per pixel, still pixels masked | one photo | 14.7% | 4.38 m | 78.7% |
| Classic stereo matching (OpenCV SGBM) | **both** photos | 4.6% | 2.64 m | 95.5% |

- **It learns real distances with no depth labels.** The known 0.54 m between the two training cameras sets the scale:
  predictions are 6 to 10% too near on the median, and correcting that per image changes the scores very little.
- **It beats knowing the average scene**, which on this road is already a strong guess, by a wide margin below 25 m.
  Beyond about 30 m it is no better than that guess (left figure): there, one pixel of disparity is many metres.
- **The training variants are close together**: all five lie between 13.4% and 14.8%. Each was trained once, and how much
  repeated runs differ was not measured, so differences of about a point should not be read as a ranking.
- **Adding the car's motion did not help here**, although the same idea is standard in the literature (Monodepth2), nor
  did its "best view per pixel" rule clearly beat plain averaging. One possible reason is that the stereo pair already
  shows most of what the neighbouring frames do; that was not tested.
- **Two cameras are still far better than one.** Classic stereo matching needs no training and makes a third of the
  error, on the 87% of points where it finds a match. One photo is for when a second camera is not there.

## How it works

1. The network ([`depth/model.py`](depth/model.py)), a ResNet-18 encoder and a decoder with skip connections, reads the left
   photo (416 x 128) and outputs an inverse depth for every pixel at four resolutions.
2. Each pixel is lifted to a 3-D point with that depth, moved into another camera whose position is known, and
   projected ([`depth/geometry.py`](depth/geometry.py)). Sampling that camera's picture there rebuilds the left photo. The other
   camera is the right one of the stereo pair, or the same one a frame earlier or later, with the car's motion taken
   from GPS and IMU.
3. The loss ([`depth/losses.py`](depth/losses.py)) compares the rebuilt photo with the real one: structural similarity plus pixel
   differences, and a term that lets depth jump only where the picture has an edge. No depth measurement appears
   anywhere in training.

Two things that were needed to make it train at all:

- **A sensible starting depth.** With random weights the output sits in the middle of its range, which means 0.2 m. The
  other camera's view of a point that near lies far outside its picture, so no gradient points the way out: the first
  attempt settled at depths 86 times too small, with a falling loss. Starting the output at about 5 m fixed it.
- **Hand-written bilinear sampling.** PyTorch cannot train through its own `grid_sample` on Apple GPUs. The version in
  `geometry.py` can, and a test holds it to PyTorch's result to 1e-12.

## Limits

- **One drive, one camera, one day.** The test road is new to the network, but it is the same town, car and hour.
  Scores are not comparable with published KITTI results, which train on about 40,000 images and test on many
  drives. For photos from any other camera, read the output as nearer and further, not as metres.
- **Small images** (416 x 128), so thin and distant things are blurred.
- **Moving objects** break the "rebuild it from the next frame" idea; masking handles the easiest cases only.
- **Known camera motion.** The usual next step is a second network that estimates the motion too; here GPS and IMU give it.
- Trained weights are not included, because KITTI's licence (CC BY-NC-SA 3.0) limits what may be done with things made
  from it. Training the best variant takes about 20 minutes on an Apple M3 Pro.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download from the [KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php) the
synced drive 2011_09_30_drive_0027 and the calibration for 2011_09_30, and from the
[odometry page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) the ground-truth poses, and put them where the paths at the top of
[`train.py`](train.py) point (`../datasets/kitti-raw`, `../datasets/kitti-raw-calib`, `../datasets/kitti-poses`).

```bash
python3 train.py --variant stereo           # or stereo-l1, stereo-ssim, stereo-and-motion, stereo-and-motion-averaged
python3 evaluate.py                          # scores every trained variant
python3 scripts/plot.py
python3 demo.py photo.png --out depth.png    # a photo and its depth, one above the other
```

## Tests

17 tests: the sampler against PyTorch's; a wall seen from the side and approached head-on moving exactly as geometry
says; mirrored pictures with mirrored motion giving mirrored results; calibration, LiDAR projection (nearest point wins)
and intrinsics after resizing; test frames kept away from training frames; the losses; the scores on cases worked
out by hand; saving; a small network recovering a wall's distance from one stereo pair; and a car standing still
teaching nothing.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). KITTI is by Geiger, Lenz, Stiller and Urtasun, and is not included.
