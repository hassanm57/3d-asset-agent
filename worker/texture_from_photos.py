"""Phase 3: dense mesh + photos -> game-ready model with UVs, a 4K colour texture and a normal map.

    python -m worker.texture_from_photos <dense.glb> <out_dir> --photo left.png:90 --photo rear.png:180 \
        [--faces 40000] [--size 4096] [--symmetric] [--skip rear:0,0,1,0.13]

Photos are RGBA cut-outs with a rough angle and optional priority, as in paint_from_photos.
Writes model.glb, color.jpg, normal.png, cameras.json and sheet.jpg.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

from .paint_from_photos import find_front, fit_camera, flipped, match_tone, skip_boxes
from .stages import bake, render as R


def preview(tex, col, az, el=6, res=900, dist=6.0, cut=False):
    """Straight look at the texture, no lighting: splat the nearest texel per pixel. cut=True gives a transparent cut-out."""
    cam = {"az": az, "el": el, "dist": dist}
    p = bake.camera_points(torch.tensor(tex["pos"], dtype=torch.float32), cam)
    k = dist / (dist - p[:, 2])
    x, y = (res / 2 + p[:, 0] * k * res * 0.46).long(), (res * 0.3 - p[:, 1] * k * res * 0.46).long()
    H = int(res * 0.6)
    ok = (x >= 0) & (y >= 0) & (x < res) & (y < H)
    cell = (y * res + x)[ok]
    z = torch.full((H * res,), -9.0).scatter_reduce(0, cell, p[ok, 2], "amax")
    front = p[ok, 2] > z[cell] - 0.004
    img = torch.full((H * res, 3), 0.16)
    acc = torch.zeros(H * res, 3).index_add_(0, cell[front], torch.tensor(col, dtype=torch.float32)[ok][front])
    cnt = torch.zeros(H * res).index_add_(0, cell[front], torch.ones(int(front.sum())))
    m = cnt > 0
    img[m] = acc[m] / cnt[m, None]
    rgb = (img.view(H, res, 3).numpy() * 255).astype(np.uint8)
    if cut:
        rgb = np.dstack([rgb, m.view(H, res).numpy().astype(np.uint8) * 255])
    return Image.fromarray(rgb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--photo", action="append", required=True, metavar="FILE:ANGLE[:PRIORITY]")
    ap.add_argument("--skip", action="append", default=[], metavar="NAME:x0,y0,x1,y1")
    ap.add_argument("--symmetric", action="store_true")
    ap.add_argument("--car", action="store_true", help="unseen roof takes the body colour, unseen tyres and floor go dark")
    ap.add_argument("--faces", type=int, default=40_000)
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--roughness", type=float, default=0.85,
                    help="high by default: the photos already contain the reflections")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    mesh = trimesh.load(args.mesh, force="mesh")
    dv, df = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    photos = []
    for spec in args.photo:
        path, az, *pri = spec.split(":")
        photos.append((Path(path).stem, np.asarray(Image.open(path).convert("RGBA")), float(az), float(pri[0]) if pri else 1.0))
    photos = [(n, match_tone(im, photos[0][1]), az, p) for n, im, az, p in photos]
    dv = R.rotate_y(dv, find_front(dv, [(im[..., 3] > 127, az) for _, im, az, _ in photos]))

    with ProcessPoolExecutor(len(photos)) as pool:
        pts = dv[np.random.default_rng(0).choice(len(dv), min(90_000, len(dv)), replace=False)]
        fits = pool.map(fit_camera, [(n, pts, im[..., 3] > 127, az) for n, im, az, _ in photos])
        v, f = bake.lighten(dv, df, args.faces)
        say(f"light mesh: {len(f)} triangles from {len(df)}")
        v, n, f, uv = bake.unwrap(v, f, args.size)
        say("unwrapped")
        cams = dict(fits)
    for name, c in cams.items():
        say(f"{name:10s} azimuth {c['az']:6.1f}  elevation {c['el']:5.1f}  distance {c['dist']:5.1f}  outline match {c['iou']:.3f}")
    # xatlas may return a slightly different size; uv is already 0..1
    tex = bake.texels(v, n, f, uv, args.size)
    say(f"{len(tex['r']) / 1e6:.1f} M texels, {len(tex['r']) / args.size ** 2:.0%} of the atlas used")

    use = []
    for name, im, _, pri in photos:
        im = skip_boxes(im, [[float(q) for q in s.split(":")[1].split(",")] for s in args.skip if s.split(":")[0] == name])
        use.append((im, cams[name], pri))
        if args.symmetric:
            use.append((im[:, ::-1].copy(), flipped(cams[name], im.shape[1]), pri, True))
    col, seen, _ = bake.paint(tex, use, "cuda" if torch.cuda.is_available() else "cpu")
    say(f"painted, {(seen > 0).mean():.0%} of the surface seen in a photo")
    col = bake.fill_unseen(tex, col, seen, car=args.car)
    color = bake.to_image(tex, col, args.size)
    normal = bake.normal_map(tex, v, f, uv, dv, df, args.size)
    normal = bake.to_image(tex, normal[tex["r"], tex["c"]], args.size)
    say("filled gaps, made the normal map")
    cimg = Image.fromarray((np.clip(color, 0, 1) * 255).round().astype(np.uint8))
    nimg = Image.fromarray((np.clip(normal, 0, 1) * 255).round().astype(np.uint8))
    cimg.save(out / "color.jpg", quality=93)
    nimg.save(out / "normal.png")

    # glTF wants v=0 at the top; trimesh flips v on export, so hand it the flipped one
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(out / "color.jpg"), metallicFactor=0.0,
                                                   roughnessFactor=args.roughness,
                                                   normalTexture=nimg.resize((args.size // 2,) * 2, Image.LANCZOS))
    m = trimesh.Trimesh(v, f, vertex_normals=n, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=np.stack([uv[:, 0], 1 - uv[:, 1]], 1), material=material))
    m.export(out / "model.glb", include_normals=True)
    (out / "cameras.json").write_text(json.dumps(cams, indent=2))
    # a true straight-on front, sides and back: better input for a second shape pass than angled photos
    for side, az in (("front", 0), ("left", 90), ("back", 180), ("right", 270)):
        preview(tex, col, az, el=0, res=1000, dist=40, cut=True).save(out / f"straight_{side}.png")
    ims = [preview(tex, col, az) for az in (-30, 90, 150, 0, 180, 30)]
    w, h = ims[0].size
    sheet = Image.new("RGB", (w * 3, h * 2))
    for i, im in enumerate(ims):
        sheet.paste(im, (i % 3 * w, i // 3 * h))
    sheet.save(out / "sheet.jpg", quality=92)
    say(f"saved {out / 'model.glb'} ({(out / 'model.glb').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
