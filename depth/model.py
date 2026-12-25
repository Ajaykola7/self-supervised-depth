"""A ResNet-18 encoder and a decoder that outputs disparity at four scales, as in Monodepth2. Trained from scratch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, inside, outside, stride):
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(inside, outside, 3, stride, 1, bias=False), nn.BatchNorm2d(outside)
        self.conv2, self.norm2 = nn.Conv2d(outside, outside, 3, 1, 1, bias=False), nn.BatchNorm2d(outside)
        self.skip = nn.Identity() if stride == 1 and inside == outside else nn.Sequential(
            nn.Conv2d(inside, outside, 1, stride, bias=False), nn.BatchNorm2d(outside))

    def forward(self, x):
        return F.relu(self.skip(x) + self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x))))))


def conv3x3(inside, outside):
    return nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(inside, outside, 3))


class DepthNet(nn.Module):
    SCALES = 4

    def __init__(self, width=64):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 7, 2, 3, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.layers = nn.ModuleList()
        inside = w
        for level, outside in enumerate((w, 2 * w, 4 * w, 8 * w)):
            stride = 1 if level == 0 else 2
            self.layers.append(nn.Sequential(Block(inside, outside, stride), Block(outside, outside, 1)))
            inside = outside
        skips = (w, w, 2 * w, 4 * w, 8 * w)                                             # at 1/2, 1/4, 1/8, 1/16, 1/32
        decoder = (16, 32, 64, 128, 256)
        self.up1, self.up2, self.heads = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for level in range(4, -1, -1):
            self.up1.append(conv3x3(skips[4] if level == 4 else decoder[level + 1], decoder[level]))
            self.up2.append(conv3x3(decoder[level] + (skips[level - 1] if level > 0 else 0), decoder[level]))
            if level < self.SCALES:
                self.heads.append(conv3x3(decoder[level], 1))
                # Start with everything about 5 m away. Starting at the middle of the output range means 0.2 m: the
                # other camera's view of such a near point lies far outside its image, and nothing can be learned there.
                nn.init.constant_(self.heads[-1][1].bias, -4.0)

    def forward(self, image):
        """image (B, 3, H, W) in [0, 1], H and W multiples of 32. Returns disparities, finest first, each in (0, 1)."""
        x = self.stem((image - 0.45) / 0.225)
        features = [x]
        x = F.max_pool2d(x, 3, 2, 1)
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        x, out, head = features[4], [], 0
        for k, level in enumerate(range(4, -1, -1)):
            x = F.interpolate(F.elu(self.up1[k](x)), scale_factor=2, mode="nearest")
            if level > 0:
                x = torch.cat([x, features[level - 1]], 1)
            x = F.elu(self.up2[k](x))
            if level < self.SCALES:
                out.append(torch.sigmoid(self.heads[head](x)))
                head += 1
        return out[::-1]


def save(model, path, **extra):
    """Parameters in half precision; normalisation statistics stay in full precision, where they cannot overflow."""
    learned = {name for name, _ in model.named_parameters()}
    state = {k: (v.detach().half() if k in learned else v.detach()).cpu().clone() for k, v in model.state_dict().items()}
    broken = [k for k, v in state.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if broken:
        raise ValueError("not finite once saved: " + ", ".join(broken))
    torch.save({"state": state, "width": model.stem[0].out_channels, **extra}, path)


def load(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = DepthNet(data["width"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in data["state"].items()})
    return model.to(device).eval(), data
