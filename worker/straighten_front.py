"""Straight wheels for a car's front view: borrow the tyres from the rear view of the same model.

    python -m worker.straighten_front <straight_front.png> <straight_back.png> <out.png>
Both pictures come from texture_from_photos, so they share scale and position.
"""
import sys

import numpy as np
from PIL import Image

front, back = (np.asarray(Image.open(p).convert("RGBA")).copy() for p in sys.argv[1:3])
w = front.shape[1]
half = front[:, : w // 2]
front[:, w - w // 2:] = half[:, ::-1]  # one good half, mirrored: both sides then agree
ys = np.nonzero(back[..., 3].any(1))[0]
top, height = ys[0], ys[-1] - ys[0]
low = top + int(height * 0.50)
under = top + int(height * 0.86)
front[low:under, :, 3] = np.minimum(front[low:under, :, 3], back[low:under, :, 3])  # cut the parts that stick out
front[under:] = back[under:]
Image.fromarray(front).save(sys.argv[3])
