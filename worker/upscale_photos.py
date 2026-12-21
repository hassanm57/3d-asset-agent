"""Sharpen small photos 4x with Real-ESRGAN before texturing.

    python -m worker.upscale_photos <out_dir> <cutout.png> [...]
Takes RGBA cut-outs, writes RGBA files with the same names. Needs models/RealESRGAN_x4plus.pth
(github.com/xinntao/Real-ESRGAN, release v0.1.0, BSD-3). Runs in tiles, about 2 GB of video memory.
The network invents plausible detail, so small lettering can change shape.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

WEIGHTS = "models/RealESRGAN_x4plus.pth"


class Dense(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i + 1}", nn.Conv2d(nf + i * gc, gc if i < 4 else nf, 3, 1, 1))

    def forward(self, x):
        feats = [x]
        for i in range(4):
            feats.append(F.leaky_relu(getattr(self, f"conv{i + 1}")(torch.cat(feats, 1)), 0.2))
        return self.conv5(torch.cat(feats, 1)) * 0.2 + x


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """The generator from ESRGAN; layer names match the released weights."""

    def __init__(self, nf=64, blocks=23):
        super().__init__()
        c = lambda a, b: nn.Conv2d(a, b, 3, 1, 1)
        self.conv_first, self.body, self.conv_body = c(3, nf), nn.Sequential(*[Block() for _ in range(blocks)]), c(nf, nf)
        self.conv_up1, self.conv_up2, self.conv_hr, self.conv_last = c(nf, nf), c(nf, nf), c(nf, nf), c(nf, 3)

    def forward(self, x):
        f = self.conv_first(x)
        f = f + self.conv_body(self.body(f))
        for up in (self.conv_up1, self.conv_up2):
            f = F.leaky_relu(up(F.interpolate(f, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(f), 0.2))


def extend_colour(rgba):
    """Carry the object's edge colours outwards, so the background cannot bleed into the edge."""
    a = (rgba[..., 3:] > 200).astype(np.float32)
    rgb = rgba[..., :3].astype(np.float32)
    out, known = rgb * a, a
    for s in (3, 9, 27, 81):
        w = cv2.GaussianBlur(a[..., 0], (0, 0), s)[..., None]
        c = cv2.GaussianBlur(rgb * a, (0, 0), s) / np.maximum(w, 1e-4)
        use = (known == 0) & (w > 0.02)
        out, known = np.where(use, c, out), np.where(use, 1, known)
    return np.where(known > 0, out, 128).astype(np.uint8)


@torch.no_grad()
def upscale(net, rgb, tile=256, pad=16):
    x = torch.tensor(rgb, device="cuda").half().permute(2, 0, 1)[None] / 255
    h, w = x.shape[2:]
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    out = torch.zeros(3, h * 4, w * 4)
    for y in range(0, h, tile):
        for c in range(0, w, tile):
            hh, ww = min(tile, h - y), min(tile, w - c)
            o = net(x[:, :, y:y + hh + 2 * pad, c:c + ww + 2 * pad])[0].float().cpu()
            out[:, y * 4:(y + hh) * 4, c * 4:(c + ww) * 4] = o[:, pad * 4:(pad + hh) * 4, pad * 4:(pad + ww) * 4]
    return (out.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    net = RRDBNet()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["params_ema"])
    net = net.half().cuda().eval()
    for p in sys.argv[2:]:
        im = np.asarray(Image.open(p).convert("RGBA"))
        big = upscale(net, extend_colour(im))
        a = cv2.resize(im[..., 3], (big.shape[1], big.shape[0]), interpolation=cv2.INTER_CUBIC)
        Image.fromarray(np.dstack([big, a])).save(out / Path(p).name)
        print(f"{Path(p).name}: {im.shape[1]}x{im.shape[0]} -> {big.shape[1]}x{big.shape[0]}", flush=True)


if __name__ == "__main__":
    main()
