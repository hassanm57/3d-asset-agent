"""Multi-view run -> 3D mesh (Hunyuan3D-2mv) -> silhouette QC -> vertex colours from our views.

Usage (on the GPU PC, from C:\\Users\\dell\\t3d), after gen_views:
    .venv\\Scripts\\python.exe -m worker.gen_shape outputs/<run_dir>

Steps
  1. Feed 4 of our 6 views to Hunyuan3D-2mv as front / left / back / right. Hunyuan defines "left"
     as "front rotated clockwise 90 deg"; whether that is our 90 or 270 is tested, not assumed
     (--left-az auto runs both and keeps the mesh whose silhouettes match better).
  2. Calibrate: find the mesh rotation (offset, direction, mirror) whose silhouettes best match all
     6 view masks. 45 and 315 were never shown to Hunyuan, so their IoU is a held-out score.
  3. Colour: project every view back onto the mesh (orthographic, known angles). Each face takes
     the colour of the views that see it, weighted toward the view facing it most directly.
  4. Save meshes (GLB), clay + colour turntables, silhouette overlays and shape_report.json.

Outputs in <run_dir>/shape/.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .stages import render as R
from .stages.utils import free_gpu, grid, stage

AZ = [0, 45, 90, 180, 270, 315]


def load_views(run: Path) -> dict[int, Image.Image]:
    folder = run / "views_norm" if (run / "views_norm").exists() else run / "views"
    return {a: Image.open(folder / f"view_{a:03d}.png").convert("RGBA") for a in AZ}


def mesh_arrays(mesh):
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)


def calibrate(v, f, masks: dict[int, np.ndarray], step: int = 5) -> dict:
    """Search mesh yaw offset, rotation direction and mirror that best explain all 6 masks."""
    target = {a: R.normalize_mask(m) for a, m in masks.items()}
    cache: dict = {}

    def sil(angle, mirror):
        key = (angle % 360, mirror)
        if key not in cache:
            cache[key] = R.normalize_mask(R.silhouette(v, f, key[0], res=320, mirror=mirror))
        return cache[key]

    best = None
    for mirror in (False, True):
        for sign in (1, -1):
            for off in range(0, 360, step):
                ious = {a: R.iou(sil(off + sign * a, mirror), target[a]) for a in AZ}
                score = float(np.mean(list(ious.values())))
                if best is None or score > best["mean_iou"]:
                    best = {"offset": off, "sign": sign, "mirror": mirror, "mean_iou": score, "iou": ious}
    best["iou"] = {str(k): round(x, 4) for k, x in best["iou"].items()}
    best["held_out_iou"] = round(float(np.mean([best["iou"]["45"], best["iou"]["315"]])), 4)
    best["mean_iou"] = round(best["mean_iou"], 4)
    return best


def mesh_angle(cal: dict, a: int) -> float:
    return (cal["offset"] + cal["sign"] * a) % 360


def bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def project_colors(v, f, views: dict[int, Image.Image], cal: dict, res: int = 768, power: float = 4.0):
    """Per-face RGB from the views. Returns (face_rgb uint8 [F,3], seen_frac)."""
    acc = np.zeros((len(f), 3))
    wsum = np.zeros(len(f))
    for a, img in views.items():
        ang = mesh_angle(cal, a)
        ids = R.face_id_buffer(v, f, ang, res=res, mirror=cal["mirror"])
        n = R.face_normals(R.view_coords(v, ang, cal["mirror"]), f)
        facing = np.clip(n[:, 2], 0, 1) ** power  # cos(angle to camera)^p: prefer head-on views

        rgba = np.asarray(img.resize((res, res), Image.LANCZOS)).astype(np.float64)
        alpha = rgba[..., 3] > 127
        # mesh silhouette and image mask differ by scale + offset (Hunyuan re-centres views): fit bboxes
        mx0, my0, mx1, my1 = bbox(ids >= 0)
        ix0, iy0, ix1, iy1 = bbox(alpha)
        s = (iy1 - iy0) / (my1 - my0)
        cxm, cxi = (mx0 + mx1) / 2, (ix0 + ix1) / 2
        ys, xs = np.nonzero(ids >= 0)
        u = np.clip(np.round(cxi + (xs - cxm) * s).astype(int), 0, res - 1)
        w_ = np.clip(np.round(iy0 + (ys - my0) * s).astype(int), 0, res - 1)
        ok = alpha[w_, u]
        fid = ids[ys[ok], xs[ok]]
        col = rgba[w_[ok], u[ok], :3]
        wt = facing[fid]
        np.add.at(acc, fid, col * wt[:, None])
        np.add.at(wsum, fid, wt)

    seen = wsum > 1e-6
    face_rgb = np.zeros((len(f), 3))
    face_rgb[seen] = acc[seen] / wsum[seen, None]
    return face_rgb, seen


def fill_unseen(mesh, face_rgb, seen, iters: int = 50):
    """Faces no view saw (under arms, between legs): diffuse colour in from seen neighbours."""
    adj = np.asarray(mesh.face_adjacency)
    rgb, known = face_rgb.copy(), seen.copy()
    for _ in range(iters):
        if known.all():
            break
        acc = np.zeros_like(rgb); cnt = np.zeros(len(rgb))
        for a, b in ((0, 1), (1, 0)):
            src, dst = adj[:, a], adj[:, b]
            m = known[src] & ~known[dst]
            np.add.at(acc, dst[m], rgb[src[m]]); np.add.at(cnt, dst[m], 1)
        new = (cnt > 0) & ~known
        rgb[new] = acc[new] / cnt[new, None]
        known |= new
    rgb[~known] = 128
    return rgb


def vertex_colors(mesh, face_rgb):
    v_acc = np.zeros((len(mesh.vertices), 3)); v_cnt = np.zeros(len(mesh.vertices))
    f = np.asarray(mesh.faces)
    for k in range(3):
        np.add.at(v_acc, f[:, k], face_rgb); np.add.at(v_cnt, f[:, k], 1)
    rgb = v_acc / np.maximum(v_cnt, 1)[:, None]
    return np.concatenate([rgb, np.full((len(rgb), 1), 255)], 1).astype(np.uint8)


def overlay(mesh_sil: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Green = both agree, red = only in the image, blue = only in the mesh."""
    a, b = R.normalize_mask(mesh_sil, 384), R.normalize_mask(mask, 384)
    img = np.full((384, 384, 3), 28, np.uint8)
    img[a & b] = (70, 200, 110)
    img[b & ~a] = (230, 70, 70)
    img[a & ~b] = (80, 140, 255)
    return Image.fromarray(img)


def run_hunyuan(gen, views, left_az: int, seed: int):
    right_az = 270 if left_az == 90 else 90
    inp = {"front": views[0], "left": views[left_az], "back": views[180], "right": views[right_az]}
    return gen(inp, seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--left-az", default="auto", choices=["auto", "90", "270"])
    ap.add_argument("--variant", default="standard", choices=["standard", "turbo"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-faces", type=int, default=150_000)
    args = ap.parse_args()

    run = Path(args.run_dir)
    out = run / "shape"
    out.mkdir(exist_ok=True)
    views = load_views(run)
    masks = {a: np.asarray(im)[..., 3] > 127 for a, im in views.items()}
    log: dict = {"run": str(run), "variant": args.variant, "timings": {}, "mapping_trials": []}

    from .stages.shape import ShapeGen, clean

    with stage("shape_load", log["timings"]):
        gen = ShapeGen(args.variant)

    trials = [90, 270] if args.left_az == "auto" else [int(args.left_az)]
    best = None
    for left in trials:
        with stage(f"shape_generate_left{left}", log["timings"]):
            raw = run_hunyuan(gen, views, left, args.seed)
        raw.export(out / f"mesh_raw_left{left}.glb")
        with stage(f"shape_clean_left{left}", log["timings"]):
            mesh = clean(raw, args.max_faces)
        v, f = mesh_arrays(mesh)
        t0 = time.time()
        cal = calibrate(v, f, masks)
        cal["seconds"] = round(time.time() - t0, 1)
        trial = {"left_az": left, "faces": int(len(f)), "vertices": int(len(v)),
                 "watertight": bool(mesh.is_watertight), "calibration": cal}
        log["mapping_trials"].append(trial)
        print(f"left=view{left}: mean IoU {cal['mean_iou']}  held-out (45/315) {cal['held_out_iou']}  "
              f"offset {cal['offset']} sign {cal['sign']} mirror {cal['mirror']}  faces {len(f)}")
        if best is None or cal["mean_iou"] > best[2]["mean_iou"]:
            best = (left, mesh, cal)
    del gen; free_gpu()

    left, mesh, cal = best
    log["chosen_left_az"] = left
    log["calibration"] = cal
    mesh.export(out / "mesh.glb")
    v, f = mesh_arrays(mesh)

    with stage("texture_project", log["timings"]):
        face_rgb, seen = project_colors(v, f, views, cal)
        log["faces_seen_frac"] = round(float(seen.mean()), 4)
        face_rgb = fill_unseen(mesh, face_rgb, seen)
        mesh.visual.vertex_colors = vertex_colors(mesh, face_rgb)
    mesh.export(out / "mesh_color.glb")
    print(f"colour: {seen.mean():.1%} of faces seen by at least one view")

    with stage("render_previews", log["timings"]):
        clay = [Image.fromarray(R.shade(v, f, mesh_angle(cal, a), mirror=cal["mirror"])) for a in AZ]
        colr = [Image.fromarray(R.shade(v, f, mesh_angle(cal, a), mirror=cal["mirror"], face_rgb=face_rgb))
                for a in AZ]
        sils = [overlay(R.silhouette(v, f, mesh_angle(cal, a), res=512, mirror=cal["mirror"]), masks[a])
                for a in AZ]
    for name, imgs in (("clay", clay), ("color", colr), ("silhouette", sils)):
        d = out / name
        d.mkdir(exist_ok=True)
        for a, im in zip(AZ, imgs):
            im.save(d / f"az_{a:03d}.png")
    labels = [f"az {a}  IoU {cal['iou'][str(a)]:.3f}" + ("  held-out" if a in (45, 315) else "") for a in AZ]
    grid(clay + colr + sils, cols=6, labels=labels * 3).save(out / "shape_sheet.png")

    (out / "shape_report.json").write_text(json.dumps(log, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
