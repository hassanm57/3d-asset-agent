"""Tiny CPU mesh rasteriser: orthographic turntable cameras, silhouettes, face-ID buffers, shading.

No OpenGL / nvdiffrast (neither works headless on the Windows GPU box). Uses OpenCV polygon fills:
  - silhouettes: one cv2.fillPoly call over all triangles (order doesn't matter)
  - face-ID buffer: painter's algorithm, triangles drawn far -> near, each with its own ID
That's exact enough for QC and previews at ~512 px with <=200k faces.

Camera convention (ours): the object turns about +Y; azimuth a rotates the mesh by -a, then we look
down -Z (camera on +Z), x right, y up. Which of Hunyuan's axes is "front" is found by calibration.
"""

import cv2
import numpy as np


def rotate_y(v: np.ndarray, deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    return np.stack([c * x + s * z, y, -s * x + c * z], axis=1)


def view_coords(v: np.ndarray, azimuth: float, mirror: bool = False) -> np.ndarray:
    """Mesh vertices -> view space (x right, y up, z toward camera) for a camera at `azimuth`."""
    p = rotate_y(v, -azimuth)
    if mirror:
        p[:, 0] = -p[:, 0]
    return p


def auto_extent(v: np.ndarray) -> float:
    """Half-size of a frame that holds the mesh at every azimuth (turntable radius or height)."""
    return 1.05 * float(max(np.sqrt(v[:, 0] ** 2 + v[:, 2] ** 2).max(), np.abs(v[:, 1]).max()))


def to_pixels(p: np.ndarray, res: int, half_extent: float = 1.1) -> np.ndarray:
    s = res / (2 * half_extent)
    return np.stack([res / 2 + p[:, 0] * s, res / 2 - p[:, 1] * s], axis=1)


def silhouette(v: np.ndarray, f: np.ndarray, azimuth: float, res: int = 256, mirror: bool = False,
               half_extent: float | None = None) -> np.ndarray:
    px = to_pixels(view_coords(v, azimuth, mirror), res, half_extent or auto_extent(v))
    tris = np.round(px[f] * 16).astype(np.int32)  # 4 bits of sub-pixel precision
    img = np.zeros((res, res), np.uint8)
    cv2.fillPoly(img, list(tris), 255, lineType=cv2.LINE_8, shift=4)
    # sub-pixel triangles can leave pinholes; a 3x3 close removes them without moving the outline
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return img > 0


def face_id_buffer(v: np.ndarray, f: np.ndarray, azimuth: float, res: int = 512,
                   mirror: bool = False, half_extent: float | None = None) -> np.ndarray:
    """int32 image: index of the visible face per pixel, -1 for background."""
    p = view_coords(v, azimuth, mirror)
    px = to_pixels(p, res, half_extent or auto_extent(v))
    depth = p[f, 2].mean(axis=1)
    order = np.argsort(depth)  # far (small z) first, near last overwrites
    tris = np.round(px[f] * 16).astype(np.int32)
    buf = np.full((res, res), -1, np.float32)
    for i in order:
        cv2.fillConvexPoly(buf, tris[i], float(i), lineType=cv2.LINE_8, shift=4)
    return buf.astype(np.int32)


def face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def shade(v: np.ndarray, f: np.ndarray, azimuth: float, res: int = 512, mirror: bool = False,
          face_rgb: np.ndarray | None = None, bg=(40, 44, 52)) -> np.ndarray:
    """RGB preview: studio-ish lighting (key + fill + rim) on grey clay or on per-face colours."""
    ids = face_id_buffer(v, f, azimuth, res, mirror)
    n = face_normals(view_coords(v, azimuth, mirror), f)
    key = np.array([0.45, 0.55, 0.70]); key /= np.linalg.norm(key)
    fill = np.array([-0.6, 0.1, 0.5]); fill /= np.linalg.norm(fill)
    lam = 0.25 + 0.65 * np.clip(n @ key, 0, 1) + 0.20 * np.clip(n @ fill, 0, 1)
    lam += 0.25 * np.clip(1 - np.abs(n[:, 2]), 0, 1) ** 3  # rim
    base = np.full((len(f), 3), 0.72) if face_rgb is None else face_rgb / 255.0
    col = np.clip(base * lam[:, None], 0, 1)
    if face_rgb is not None:  # coloured: keep lighting gentle so the projected albedo reads
        col = np.clip(base * (0.55 + 0.45 * lam[:, None]), 0, 1)
    img = np.empty((res, res, 3), np.uint8)
    img[:] = bg
    m = ids >= 0
    img[m] = (col[ids[m]] * 255).astype(np.uint8)
    return img


def normalize_mask(mask: np.ndarray, size: int = 256, fill: float = 0.9) -> np.ndarray:
    """Crop a boolean mask to its bbox, scale by height, centre on a square canvas.

    Hunyuan3D re-centres each input view on its own, so we compare shapes, not placement.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((size, size), bool)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    s = fill * size / max(h, w)
    crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    y0, x0 = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return out > 127


class Fit:
    """Maps a mask's pixels onto a shared canvas: canvas = orig * s + (ox, oy).

    Scale comes from the vertical extent only. For cameras orbiting the vertical axis at elevation 0,
    an object's height in the image is the same from every azimuth, so height is the one invariant
    we can register on. Width (blades, capes) changes with angle; bbox centres drift with it.
    Horizontal placement starts at the mask's centroid and is refined by `register`.
    """

    WIDE = 4  # canvas is size x 4*size so wide objects (crates, swords lying down) never get clipped

    def __init__(self, mask: np.ndarray, size: int = 256, fill: float = 0.86):
        ys, xs = np.nonzero(mask)
        self.size = size
        self.s = fill * size / max(1, ys.max() + 1 - ys.min())
        self.oy = (1 - fill) / 2 * size - ys.min() * self.s
        self.ox = self.WIDE * size / 2 - xs.mean() * self.s

    def warp(self, mask: np.ndarray, dx: float = 0.0) -> np.ndarray:
        m = np.float32([[self.s, 0, self.ox + dx], [0, self.s, self.oy]])
        out = cv2.warpAffine(mask.astype(np.uint8) * 255, m, (self.WIDE * self.size, self.size),
                             flags=cv2.INTER_AREA)
        return out > 127


def register(mesh_mask: np.ndarray, image_mask: np.ndarray, size: int = 256, max_shift: float = 0.12):
    """Height-normalise both masks and find the horizontal shift of the mesh that best overlaps.

    Returns (iou, mesh_fit, image_fit, dx) with dx in canvas pixels applied to the mesh.
    """
    fm, fi = Fit(mesh_mask, size), Fit(image_mask, size)
    target = fi.warp(image_mask)
    base = fm.warp(mesh_mask)
    best = (-1.0, 0)
    lim = int(max_shift * size)
    for dx in range(-lim, lim + 1, 2):
        shifted = np.roll(base, dx, axis=1)
        if dx > 0:
            shifted[:, :dx] = False
        elif dx < 0:
            shifted[:, dx:] = False
        score = iou(shifted, target)
        if score > best[0]:
            best = (score, dx)
    return best[0], fm, fi, best[1]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0
