"""Multi-view run -> 3D mesh (Hunyuan3D-2mv) -> silhouette QC -> vertex colours from our views.

Usage (on the GPU PC, from C:\\Users\\dell\\t3d), after gen_views:
    .venv\\Scripts\\python.exe -m worker.gen_shape outputs/<run_dir>

Steps
  1. Feed 4 of our 6 views to Hunyuan3D-2mv as front / left / back / right. Hunyuan's "left" is the
     camera at the character's own left (face points to image-left), which is our MV-Adapter 90.
     Found by comparing Hunyuan's example inputs with our views; silhouettes can't decide it,
     because a 90 outline is the mirror of the 270 one (both mappings scored 0.8543 on the knight).
     --left-az auto still runs both for experiments.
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


def calibrate(v, f, masks: dict[int, np.ndarray], step: int = 5, full: bool = False) -> dict:
    """Find the mesh yaw that best explains all 6 masks.

    Default: the known convention (same rotation direction, no mirror) with a +-30 deg yaw refinement.
    full=True searches every offset, both directions and mirroring. Use that only for diagnosis:
    near-symmetric objects (the potion) fit a back-to-front flipped pose equally well, which would
    paint the front's colours on the back.
    Masks are compared after height normalisation + best horizontal shift (render.register).
    """
    cache: dict = {}

    def sil(angle, mirror):
        key = (angle % 360, mirror)
        if key not in cache:
            cache[key] = R.silhouette(v, f, key[0], res=320, mirror=mirror)
        return cache[key]

    small = {a: m[::3, ::3] for a, m in masks.items()}  # 768 -> 256, enough for the search
    best = None
    combos = ([(m, sg, o) for m in (False, True) for sg in (1, -1) for o in range(0, 360, step)] if full
              else [(False, 1, o % 360) for o in range(-30, 31, step)])
    for mirror, sign, off in combos:
        ious = {a: R.register(sil(off + sign * a, mirror), small[a], size=160)[0] for a in AZ}
        score = float(np.mean(list(ious.values())))
        if best is None or score > best["mean_iou"]:
            best = {"offset": off, "sign": sign, "mirror": mirror, "mean_iou": score}
    # final scores at full resolution
    ious = {a: R.register(R.silhouette(v, f, mesh_angle(best, a), res=512, mirror=best["mirror"]),
                          masks[a], size=384)[0] for a in AZ}
    best["iou"] = {str(k): round(x, 4) for k, x in ious.items()}
    best["mean_iou"] = round(float(np.mean(list(ious.values()))), 4)
    best["held_out_iou"] = round(float(np.mean([ious[45], ious[315]])), 4)
    return best


def mesh_angle(cal: dict, a: int) -> float:
    return (cal["offset"] + cal["sign"] * a) % 360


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
        # mesh silhouette and image mask differ by scale + offset (Hunyuan re-centres views):
        # register them (height-normalised + best x shift), then map mesh pixels -> image pixels
        _, fm, fi, dx = R.register(ids >= 0, alpha, size=512)
        ys, xs = np.nonzero(ids >= 0)
        cx, cy = xs * fm.s + fm.ox + dx, ys * fm.s + fm.oy
        u = np.clip(np.round((cx - fi.ox) / fi.s).astype(int), 0, res - 1)
        w_ = np.clip(np.round((cy - fi.oy) / fi.s).astype(int), 0, res - 1)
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
    _, fm, fi, dx = R.register(mesh_sil, mask, size=384)
    a, b = np.roll(fm.warp(mesh_sil), dx, axis=1), fi.warp(mask)
    xs = np.nonzero((a | b).any(axis=0))[0]
    w = max(384, xs.max() + 1 - xs.min() + 16)
    x0 = max(0, (xs.min() + xs.max()) // 2 - w // 2)
    a, b = a[:, x0:x0 + w], b[:, x0:x0 + w]
    img = np.full(a.shape + (3,), 28, np.uint8)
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
    ap.add_argument("run_dirs", nargs="+", help="one or more gen_views output folders")
    ap.add_argument("--left-az", default="90", choices=["auto", "90", "270"])
    ap.add_argument("--variant", default="standard", choices=["standard", "turbo"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-faces", type=int, default=150_000)
    ap.add_argument("--full-search", action="store_true",
                    help="calibrate over every yaw, both directions and mirroring (diagnostic)")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse shape/mesh_raw_left*.glb from an earlier run instead of regenerating")
    args = ap.parse_args()

    from .stages.shape import ShapeGen

    gen, load_t = None, {}
    if not args.reuse:
        with stage("shape_load", load_t):  # load once, reuse for every run
            gen = ShapeGen(args.variant)
    for i, rd in enumerate(args.run_dirs):
        print(f"=== {rd}")
        process(Path(rd), gen, args, load_t if i == 0 else {})
    del gen; free_gpu()


def process(run: Path, gen, args, load_t: dict) -> None:
    out = run / "shape"
    out.mkdir(exist_ok=True)
    views = load_views(run)
    masks = {a: np.asarray(im)[..., 3] > 127 for a, im in views.items()}
    log: dict = {"run": str(run), "variant": args.variant, "timings": dict(load_t), "mapping_trials": []}

    import trimesh

    from .stages.shape import clean

    trials = [90, 270] if args.left_az == "auto" else [int(args.left_az)]
    best = None
    for left in trials:
        raw_path = out / f"mesh_raw_left{left}.glb"
        if args.reuse:
            raw = trimesh.load(raw_path, force="mesh")
        else:
            with stage(f"shape_generate_left{left}", log["timings"]):
                raw = run_hunyuan(gen, views, left, args.seed)
            raw.export(raw_path)
        with stage(f"shape_clean_left{left}", log["timings"]):
            mesh = clean(raw, args.max_faces)
        v, f = mesh_arrays(mesh)
        t0 = time.time()
        cal = calibrate(v, f, masks, full=args.full_search)
        cal["seconds"] = round(time.time() - t0, 1)
        trial = {"left_az": left, "faces": int(len(f)), "vertices": int(len(v)),
                 "watertight": bool(mesh.is_watertight), "calibration": cal}
        log["mapping_trials"].append(trial)
        print(f"left=view{left}: mean IoU {cal['mean_iou']}  held-out (45/315) {cal['held_out_iou']}  "
              f"offset {cal['offset']} sign {cal['sign']} mirror {cal['mirror']}  faces {len(f)}")
        if best is None or cal["mean_iou"] > best[2]["mean_iou"]:
            best = (left, mesh, cal)
    if args.reuse:  # keep earlier generation timings
        old = out / "shape_report.json"
        if old.exists():
            prev = json.loads(old.read_text())["timings"]
            log["timings"] = {**{k: x for k, x in prev.items()
                                 if k == "shape_load" or k in {f"shape_generate_left{t}" for t in trials}}, **log["timings"]}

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
