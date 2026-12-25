"""Depth for one photograph: saves the picture and its depth side by side.

    python3 demo.py photo.png --out depth.png

The network learned from one drive with one camera, so distances in metres only mean something for images from that
camera. For other pictures, read the result as nearer and further.
"""

from __future__ import annotations

import argparse
import pathlib

import cv2
import numpy as np
import torch

from depth import geometry
from depth.model import load

ROOT = pathlib.Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=pathlib.Path)
    parser.add_argument("--weights", type=pathlib.Path, default=ROOT / "weights/stereo.pt")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("depth.png"))
    arguments = parser.parse_args()
    picture = cv2.imread(str(arguments.image))
    if picture is None:
        parser.error(f"cannot read an image from {arguments.image}")
    model, stored = load(arguments.weights)
    small = cv2.cvtColor(cv2.resize(picture, tuple(stored["size"]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        disparity = model(torch.from_numpy(small).permute(2, 0, 1)[None].float() / 255)[0]
    depth = geometry.disparity_to_depth(disparity)[0, 0].numpy()
    near = 1 / np.clip(cv2.resize(depth, picture.shape[1::-1]), 3, 80)
    colours = cv2.applyColorMap((255 * (near - near.min()) / max(np.ptp(near), 1e-9)).astype(np.uint8), cv2.COLORMAP_MAGMA)
    cv2.imwrite(str(arguments.out), np.vstack([picture, colours]))
    print(f"wrote {arguments.out}; distances from {depth.min():.1f} to {min(depth.max(), 80):.1f} m, median {np.median(depth):.1f} m")


if __name__ == "__main__":
    main()
