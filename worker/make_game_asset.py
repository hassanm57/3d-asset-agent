"""Phase 3: textured model -> engine-ready asset folder.

    python -m worker.make_game_asset <model.glb> <dense.glb> <out_dir> --name Alto --kind vehicle \
        [--height 1.475 | --what "Suzuki Alto hatchback"] [--source "4 photos"]

Writes <name>_LOD0/1/2.glb (each with its own colour and normal textures), <name>_collision.glb (convex hulls
named UCX_<name>_NN), <name>.json (size, triangles, texel density, collision fit, checks) into out_dir.
Units are metres, +Y up, front towards +Z, pivot at the bottom centre.
"""

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .stages import post

LICENCES = {"Hunyuan3D-2mv": "Tencent Hunyuan non-commercial licence (not EU, UK, South Korea)",
            "BiRefNet": "MIT", "Real-ESRGAN": "BSD-3-Clause", "SDXL 1.0": "CreativeML Open RAIL++-M",
            "MV-Adapter": "Apache-2.0"}


def export(path, name, v, n, f, uv, color, normal, roughness):
    def img(a, fmt, half=False):
        im = Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))
        if half:  # surface detail reads fine at half size; the file shrinks four times
            im = im.resize((im.width // 2,) * 2, Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, fmt, **({"quality": 90} if fmt == "JPEG" else {"optimize": True}))
        return Image.open(io.BytesIO(buf.getvalue()))  # keeps its format, so the GLB stores JPEG / PNG
    material = trimesh.visual.material.PBRMaterial(name=f"{name}_mat", baseColorTexture=img(color, "JPEG"),
                                                   normalTexture=img(normal, "PNG", half=True),
                                                   metallicFactor=0.0, roughnessFactor=roughness)
    m = trimesh.Trimesh(v, f, vertex_normals=n, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=np.stack([uv[:, 0], 1 - uv[:, 1]], 1), material=material))
    scene = trimesh.Scene()
    scene.add_geometry(m, node_name=name, geom_name=name)
    scene.export(path, include_normals=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("dense")
    ap.add_argument("out")
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", choices=list(post.BUDGETS), default="prop")
    ap.add_argument("--height", type=float, help="real height in metres")
    ap.add_argument("--real", help="real width,length in metres, to report how far the shape is off")
    ap.add_argument("--what", help="what it is, for asking the LLM its height")
    ap.add_argument("--source", default="")
    ap.add_argument("--models", default="Hunyuan3D-2mv,BiRefNet")
    ap.add_argument("--roughness", type=float, default=0.85)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    (b0, b1, b2), hulls = post.BUDGETS[args.kind]

    v, n, f, uv, color, normal = post.load_textured(args.model)
    dense = trimesh.load(args.dense, force="mesh")
    dv, df = post.align(np.asarray(dense.vertices, float), v), np.asarray(dense.faces, np.int64)
    size = color.shape[0]
    say(f"LOD0 {len(f)} triangles, {size} px textures; dense mesh {len(df)} triangles")

    height, how = args.height, "given"
    if height is None and args.what:
        height, how = post.ask_height(args.what), "local LLM"
    if height is None:
        height, how = post.TYPICAL_HEIGHT[args.kind], f"typical {args.kind}"
    s, o = post.place(v, height)
    say(f"height {height:.3f} m ({how}), scale {s:.4f}")

    src = post.texel_cloud(v, n, f, uv, color)
    lods = [{"v": v, "n": n, "f": f, "uv": uv, "color": color, "normal": normal, "texels": src["count"]}]
    if len(f) > b0 * 1.05:  # LOD0 itself over budget
        lods[0] = post.lod(src, dv, df, b0, size)
    for faces, tsize in ((b1, size // 2), (b2, size // 4)):
        lods.append(post.lod(src, dv, df, faces, max(256, tsize)))
        say(f"LOD{len(lods) - 1}: {len(lods[-1]['f'])} triangles, {max(256, tsize)} px")

    files, info = [], []
    for i, L in enumerate(lods):
        p = out / f"{args.name}_LOD{i}.glb"
        export(p, f"{args.name}_LOD{i}", L["v"] * s + o, L["n"], L["f"], L["uv"], L["color"], L["normal"], args.roughness)
        area = trimesh.Trimesh(L["v"] * s + o, L["f"], process=False).area
        info.append({"file": p.name, "triangles": int(len(L["f"])), "vertices": int(len(L["v"])), "texture": int(L["color"].shape[0]),
                     "texel_density_px_per_m": round(float(np.sqrt(L["texels"] / area)), 1), "mb": round(p.stat().st_size / 1e6, 2)})
        files.append(p)

    hl, cover, extra = post.collision(v * s + o, f, hulls)
    scene = trimesh.Scene()
    for k, h in enumerate(hl):
        scene.add_geometry(h, node_name=f"UCX_{args.name}_{k:02d}", geom_name=f"UCX_{args.name}_{k:02d}")
    scene.export(out / f"{args.name}_collision.glb")
    say(f"collision: {len(hl)} hulls, fill {cover:.0%}, extra {extra:.0%}")

    # checks an engine import cares about
    V = lods[0]["v"] * s + o
    lo, hi = V.min(0), V.max(0)
    tri = V[lods[0]["f"]]
    degenerate = int((np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) < 1e-12).sum())
    checks = [
        ("Pivot at bottom centre", abs(lo[1]) < 1e-4 and abs(lo[0] + hi[0]) < 1e-3 and abs(lo[2] + hi[2]) < 1e-3,
         f"min y {lo[1]:+.4f} m"),
        ("Real height", abs((hi[1] - lo[1]) - height) < 0.005, f"{hi[1] - lo[1]:.3f} m ({how})"),
        ("Triangle budget per LOD", all(L["triangles"] <= b * 1.05 for L, b in zip(info, (b0, b1, b2))),
         " / ".join(f"{L['triangles']:,}" for L in info)),
        ("UVs inside 0..1", all((L["uv"] >= 0).all() and (L["uv"] <= 1).all() for L in lods), "all LODs"),
        ("Texture sizes are powers of two", all((L["texture"] & (L["texture"] - 1)) == 0 for L in info),
         " / ".join(str(L["texture"]) for L in info)),
        ("No zero-area triangles", degenerate == 0, f"{degenerate} found"),
        ("Unit-length normals", all(np.allclose(np.linalg.norm(L["n"], axis=1), 1, atol=1e-3) for L in lods), "all LODs"),
        ("Colliders convex, under 255 triangles", all(h.is_convex and len(h.faces) <= 255 for h in hl),
         f"{len(hl)} hulls, largest {max(len(h.faces) for h in hl)} triangles"),
        ("Colliders fill the shape", cover >= 0.9 and extra <= 0.35, f"fill {cover:.0%}, extra {extra:.0%}"),
    ]
    if args.real:  # the shape model guesses proportions; say how far they are from the real thing
        rw, rl = (float(x) for x in args.real.split(","))
        w, ln = hi[0] - lo[0], hi[2] - lo[2]
        checks.append(("Proportions match the real one", abs(w / rw - 1) < 0.08 and abs(ln / rl - 1) < 0.08,
                       f"width {w:.2f} m (real {rw:.2f}, {w / rw - 1:+.0%}), length {ln:.2f} m (real {rl:.2f}, {ln / rl - 1:+.0%})"))
    meta = {"name": args.name, "kind": args.kind, "source": args.source, "units": "metres", "up": "+Y", "front": "+Z",
            "pivot": "bottom centre", "size_m": [round(float(x), 3) for x in hi - lo], "height_source": how,
            "lods": info, "collision": {"file": f"{args.name}_collision.glb", "hulls": len(hl), "fill": round(cover, 3),
                                         "extra": round(extra, 3)},
            "models": {m: LICENCES.get(m, "") for m in args.models.split(",")},
            "checks": [{"name": a, "ok": bool(b), "detail": c} for a, b, c in checks], "seconds": round(time.time() - t0, 1)}
    (out / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    for c in meta["checks"]:
        say(f"{'PASS' if c['ok'] else 'FAIL'}  {c['name']}: {c['detail']}")
    say(f"saved {out}")


if __name__ == "__main__":
    main()
