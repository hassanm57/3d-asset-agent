"""Colour a mesh from ordinary photos taken from unknown spots.

    python -m worker.paint_from_photos <mesh.glb> <out_dir> --photo left.png:90 --photo rear.png:180 \
        --photo q_front.png:-35:1.0 [--symmetric]

Each photo is an RGBA cut-out with a rough camera angle (0 front, 90 = object faces image-left) and an
optional priority; the first photo sets the overall tone. For each one we search the real camera (azimuth, elevation, distance, scale, shift)
whose outline of the mesh best overlaps the cut-out, then project colours. Every face takes its colour
mainly from the photo that sees it most directly. --symmetric also uses every photo flipped, at low
priority, which fills sides nobody photographed. Runs on the CPU.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.optimize import differential_evolution, minimize

from .gen_shape import fill_unseen, vertex_colors
from .stages import render as R

RES = 192  # outline matching resolution
GRAZING = 0.3  # ignore surfaces seen almost edge-on: glossy ones only show the sky there


def view(v, az, el, dist):
    """-> (x, y, depth-ordering z, unit view direction per point); perspective camera looking at the origin."""
    p = R.rotate_y(v, -az)
    e = np.deg2rad(el)
    y, z = np.cos(e) * p[:, 1] - np.sin(e) * p[:, 2], np.sin(e) * p[:, 1] + np.cos(e) * p[:, 2]
    k = dist / (dist - z)
    return p[:, 0] * k, y * k, z, np.stack([p[:, 0], y, z], 1)


def outline(x, y):
    """Filled outline from dense points (fast: no triangles)."""
    m = np.zeros((RES, RES), np.uint8)
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    ok = (xi >= 0) & (yi >= 0) & (xi < RES) & (yi < RES)
    m[yi[ok], xi[ok]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0


def fit_camera(job):
    name, v, alpha, az0 = job
    h, w = alpha.shape
    s = RES * 0.86 / max(h, w)
    pad = ((RES - w * s) / 2, (RES - h * s) / 2)
    small = cv2.warpAffine(alpha.astype(np.uint8) * 255, np.float32([[s, 0, pad[0]], [0, s, pad[1]]]), (RES, RES), flags=cv2.INTER_AREA) > 127
    ys, xs = np.nonzero(small)
    tx, ty, tw, th = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, np.ptp(xs) + 1, np.ptp(ys) + 1

    def place(q):
        az, el, logd, ds, dx, dy = q
        x, y, _, _ = view(v, az, el, np.exp(logd))
        k = ds * np.sqrt(tw * th / (np.ptp(x) * np.ptp(y)))  # start from the same bounding box
        return x * k + tx + dx - k * (x.min() + x.max()) / 2, -y * k + ty + dy + k * (y.min() + y.max()) / 2, k

    def cost(q):
        x, y, _ = place(q)
        return 1 - R.iou(outline(x, y), small)

    side = abs((az0 % 180) - 90) < 5 or az0 % 180 == 0
    span = 8 if side else 22
    bounds = [(az0 - span, az0 + span), (-3, 16), (np.log(2.2), np.log(14)), (0.94, 1.06), (-5, 5), (-5, 5)]
    r = differential_evolution(cost, bounds, popsize=10, maxiter=45, seed=0, tol=1e-6, polish=False)
    r = minimize(cost, r.x, method="Nelder-Mead", options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-5})
    q = r.x
    x, y, k = place(q)
    # full-resolution mapping: pixel = a * view + b
    vx, vy, _, _ = view(v, q[0], q[1], np.exp(q[2]))
    a = k / s
    bx, by = (x[0] - pad[0]) / s - a * vx[0], (y[0] - pad[1]) / s + a * vy[0]
    return name, {"az": q[0], "el": q[1], "dist": float(np.exp(q[2])), "scale": a, "bx": bx, "by": by, "iou": 1 - r.fun}


def match_tone(im, ref):
    """Remove a photo's colour cast: scale each channel (in linear light) so its typical colour equals the first photo's.
    Only shadows and body colour change. Highlights reflect the sky or lamps and keep their own colour."""
    def lin(a):
        return (a[..., :3] / 255.0) ** 2.2
    a, b = lin(im), lin(ref)
    gain = (np.median(b[ref[..., 3] > 200], 0) + 0.002) / (np.median(a[im[..., 3] > 200], 0) + 0.002)
    out = im.copy()
    dark = np.exp(-a.max(-1, keepdims=True) / 0.12)
    grey = a.mean(-1, keepdims=True) * 0.8 + a * 0.2
    cast = (a.argmax(-1) == 2)[..., None]  # bluish: sky light. Pull it to grey at any brightness
    a = np.where(cast, grey, a)
    gain = 1 + (np.clip(gain * np.median(lin(im)[im[..., 3] > 200], 0) / (np.median(a[im[..., 3] > 200], 0) + 1e-4), 0.3, 3) - 1) * dark
    out[..., :3] = (np.clip(a * gain, 0, 1) ** (1 / 2.2) * 255).round()
    return out


def find_front(v, photos):
    """Quarter turn that puts the object's front at azimuth 0. Hunyuan turns the model when no front photo is given."""
    def score(turn):
        t = R.rotate_y(v, turn)
        total = 0
        for alpha, az in photos:
            x, y, _, _ = view(t, az, 3, 8)
            k = RES * 0.86 / max(np.ptp(x), np.ptp(y))
            m = outline(RES / 2 + (x - (x.min() + x.max()) / 2) * k, RES / 2 - (y - (y.min() + y.max()) / 2) * k)
            total += R.iou(R.normalize_mask(m, RES, 0.86), R.normalize_mask(alpha, RES, 0.86))
        return total / len(photos)
    scores = {t: score(t) for t in (0, 90, 180, 270)}
    print("turn scores", {k: round(x, 3) for k, x in scores.items()})
    return max(scores, key=scores.get)


def flipped(cam, width):
    """The same photo in a mirror: camera on the other side."""
    return {**cam, "az": -cam["az"], "bx": width - 1 - cam["bx"]}


def skip_boxes(im, boxes):
    """Hide parts of a photo (fractions x0,y0,x1,y1) from colouring: watermarks, sky reflections."""
    h, w = im.shape[:2]
    out = im.copy()
    for x0, y0, x1, y1 in boxes:
        out[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w), 3] = 0
    return out


def project(job):
    """-> (weighted colour sum, weight) per face for one photo."""
    v, f, rgba, cam, power = job
    x, y, z, p = view(v, cam["az"], cam["el"], cam["dist"])
    up = 2  # draw larger than the photo so small faces still get pixels
    px = np.stack([(x * cam["scale"] + cam["bx"]) * up, (-y * cam["scale"] + cam["by"]) * up], 1)
    h, w = rgba.shape[:2]
    buf = np.full((h * up, w * up), -1, np.float32)
    tris = np.round(px[f] * 16).astype(np.int32)
    for i in np.argsort(z[f].mean(1)):
        cv2.fillConvexPoly(buf, tris[i], float(i), lineType=cv2.LINE_8, shift=4)
    ids = buf.astype(np.int64)
    n = R.face_normals(p, f)
    to_cam = np.array([0, 0, cam["dist"]]) - p[f].mean(1)
    facing = np.clip((n * to_cam).sum(1) / np.linalg.norm(to_cam, axis=1), 0, 1)
    big = cv2.resize(rgba, (w * up, h * up), interpolation=cv2.INTER_CUBIC)
    # stay off the cut-out's edge, where background colour bleeds in
    inside = cv2.erode((big[..., 3] > 200).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ok = (ids >= 0) & inside
    fid = ids[ok]
    cnt = np.bincount(fid, minlength=len(f))
    col = np.stack([np.bincount(fid, big[..., c][ok], minlength=len(f)) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    wt = np.where((cnt > 0) & (facing > GRAZING), facing ** power, 0)
    return col * wt[:, None], wt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--photo", action="append", required=True, metavar="FILE:ANGLE[:PRIORITY]")
    ap.add_argument("--symmetric", action="store_true")
    ap.add_argument("--skip", action="append", default=[], metavar="NAME:x0,y0,x1,y1")
    ap.add_argument("--power", type=float, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(args.mesh, force="mesh")
    photos = []
    for spec in args.photo:
        path, az, *pri = spec.rsplit(":", spec.count(":") - (1 if spec[1:2] == ":" else 0))
        photos.append((Path(path).stem, np.asarray(Image.open(path).convert("RGBA")), float(az), float(pri[0]) if pri else 1.0))
    photos = [(n, match_tone(im, photos[0][1]), az, pri) for n, im, az, pri in photos]
    turn = find_front(np.asarray(mesh.vertices, float), [(im[..., 3] > 127, az) for _, im, az, _ in photos])
    mesh.vertices = R.rotate_y(np.asarray(mesh.vertices, float), turn)
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    with ProcessPoolExecutor(min(6, len(photos) * 2)) as pool:
        cams = dict(pool.map(fit_camera, [(n, v, im[..., 3] > 127, az) for n, im, az, _ in photos]))
        for n, c in cams.items():
            print(f"{n:10s} azimuth {c['az']:7.1f}  elevation {c['el']:5.1f}  distance {c['dist']:5.1f}  outline IoU {c['iou']:.3f}", flush=True)
        jobs, pris = [], []
        for n, im, _, pri in photos:
            im = skip_boxes(im, [[float(q) for q in s.split(":")[1].split(",")] for s in args.skip if s.split(":")[0] == n])
            jobs.append((v, f, im, cams[n], args.power)); pris.append(pri)
            if args.symmetric:
                jobs.append((v, f, im[:, ::-1].copy(), flipped(cams[n], im.shape[1]), args.power)); pris.append(pri * 0.05)
        acc, ws = np.zeros((len(f), 3)), np.zeros(len(f))
        for (c, w), pri in zip(pool.map(project, jobs), pris):
            acc += c * pri; ws += w * pri
    seen = ws > 1e-9
    rgb = np.zeros((len(f), 3)); rgb[seen] = acc[seen] / ws[seen, None]
    print(f"{seen.mean():.1%} of faces coloured from a photo")
    rgb = np.clip(fill_unseen(mesh, rgb, seen, iters=200), 0, 255)
    mesh.visual.vertex_colors = vertex_colors(mesh, rgb)
    mesh.export(out / "mesh_color.glb")
    (out / "cameras.json").write_text(json.dumps(cams, indent=2))
    big = []
    for az in (-35, 90, 145, 0, 270, 180):
        big += [Image.fromarray(R.shade(v, f, az, res=640, face_rgb=c)) for c in (rgb, None)]
    sheet = Image.new("RGB", (640 * 6, 640 * 2))
    for i, im in enumerate(big):
        sheet.paste(im, (i // 2 * 640, i % 2 * 640))
    sheet.save(out / "sheet.png")


if __name__ == "__main__":
    main()
