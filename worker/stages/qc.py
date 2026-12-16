"""Quality checks on alpha masks: is it one clean object, and do the views agree?

Single-image checks (used to pick the best reference candidate):
  - exactly one significant connected component (no stray objects / collage)
  - object does not touch the image border (not cropped)
  - object occupies a sensible fraction of the frame
  - few uncertain (semi-transparent) pixels -> clean cutout

Multi-view checks (exploit the camera geometry):
  - Cameras are orthographic at elevation 0, so the object's *height in pixels*
    must be the same in every view.
  - With orthographic projection, the silhouette seen from azimuth a+180 is the
    exact horizontal mirror of the one seen from a. So IoU(mask_0, flip(mask_180))
    and IoU(mask_90, flip(mask_270)) should be high. Low IoU = the views disagree
    about the 3D shape.
"""

import numpy as np
from PIL import Image
from scipy import ndimage


def _mask(rgba: Image.Image, thr: int = 128) -> np.ndarray:
    return np.array(rgba.getchannel("A")) > thr


def mask_stats(rgba: Image.Image) -> dict:
    a = np.array(rgba.getchannel("A"))
    m = a > 128
    total = int(m.sum())
    if total == 0:
        return {"ok": False, "reason": "empty mask", "score": 0.0}
    labels, n = ndimage.label(m)
    sizes = np.sort(np.bincount(labels.ravel())[1:])[::-1]
    significant = int((sizes > 0.01 * total).sum())
    ys, xs = np.nonzero(m)
    h, w = m.shape
    margin = 3
    touches = bool(ys.min() < margin or xs.min() < margin or ys.max() >= h - margin or xs.max() >= w - margin)
    area = total / m.size
    soft = float(((a > 25) & (a < 230)).sum() / max(1, (a > 25).sum()))
    st = {
        "area": round(area, 3),
        "components": significant,
        "main_component_frac": round(float(sizes[0] / total), 3),
        "touches_border": touches,
        "soft_edge_frac": round(soft, 3),
        "bbox_h": int(ys.max() - ys.min() + 1),
        "bbox_w": int(xs.max() - xs.min() + 1),
    }
    reasons = []
    if touches:
        reasons.append("touches border (cropped)")
    if significant > 1:
        reasons.append(f"{significant} separate objects")
    if area < 0.04:
        reasons.append("object too small")
    if area > 0.75:
        reasons.append("object fills frame")
    st["ok"] = not reasons
    st["reason"] = "; ".join(reasons) or "ok"
    # Higher is better: one solid object, clean edges, ~30% of frame.
    st["score"] = round(
        (1.0 if st["ok"] else 0.0) + st["main_component_frac"] - soft - abs(area - 0.3), 3
    )
    return st


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def multiview_consistency(views: dict[int, Image.Image]) -> dict:
    """`views`: azimuth (deg) -> RGBA view. Returns per-check values and pass/fail."""
    masks = {az: _mask(v) for az, v in views.items()}
    per_view = {az: mask_stats(v) for az, v in views.items()}
    heights = [s["bbox_h"] for s in per_view.values() if "bbox_h" in s]
    height_ratio = max(heights) / max(1, min(heights)) if heights else 99.0

    mirror = {}
    for a, b in [(0, 180), (90, 270), (45, 225), (315, 135)]:
        if a in masks and b in masks:
            mirror[f"{a}vs{b}"] = round(_iou(masks[a], np.fliplr(masks[b])), 3)

    checks = {
        "all_views_clean": all(s["ok"] for s in per_view.values()),
        "height_consistent": height_ratio <= 1.10,
        "mirror_silhouettes": all(v >= 0.80 for v in mirror.values()),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "height_ratio": round(height_ratio, 3),
        "mirror_iou": mirror,
        "per_view": {str(k): v for k, v in per_view.items()},
    }
