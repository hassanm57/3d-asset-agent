"""Real photos of one object -> 3D shape (Hunyuan3D-2mv), no text-to-image or MV-Adapter step.

    python -m worker.gen_from_photos <run_dir> --left side.jpg --back rear.jpg --mirror-side \
        [--front front.jpg] [--extra a.jpg b.jpg] [--name A] [--low-vram]

--left is the photo where the object faces image-left; --mirror-side reuses it, flipped, as the right
side (fine for symmetric things such as cars). --extra photos are only cut out here; paint_from_photos
uses them later for colour. Cut-outs go to <run_dir>/photos, shapes to <run_dir>/mesh_<name>.glb.
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps

from .stages.utils import free_gpu, on_background, stage


def open_photo(path: str) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path))
    return on_background(im.convert("RGBA"), (255, 255, 255))  # a transparent file has junk under its alpha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    for side in ("front", "left", "back", "right"):
        ap.add_argument(f"--{side}")
    ap.add_argument("--mirror-side", action="store_true")
    ap.add_argument("--own-alpha", action="store_true", help="photos are already cut out; use their transparency")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--name", default="A")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234])
    ap.add_argument("--max-faces", type=int, default=150_000)
    ap.add_argument("--octree", type=int, default=380, help="shape resolution; 512 gives crisper small parts")
    ap.add_argument("--low-vram", action="store_true")
    args = ap.parse_args()
    out = Path(args.run_dir)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    log: dict = {"photos": {}, "timings": {}}

    from .stages.matte import Matter

    given = {s: getattr(args, s) for s in ("front", "left", "back", "right") if getattr(args, s)}
    with stage("matte", log["timings"]):
        matter, cut = None if args.own_alpha else Matter(), {}
        for p in dict.fromkeys([*given.values(), *args.extra]):
            cut[p] = Image.open(p).convert("RGBA") if args.own_alpha else matter(open_photo(p))
            cut[p].save(out / "photos" / f"{Path(p).stem}.png")
    del matter; free_gpu()
    views = {s: cut[p] for s, p in given.items()}
    if args.mirror_side:
        a, b = ("left", "right") if "left" in views else ("right", "left")
        views[b] = ImageOps.mirror(views[a])
    log["photos"] = given

    from .stages.shape import ShapeGen, clean

    with stage("shape_load", log["timings"]):
        gen = ShapeGen(low_vram=args.low_vram)
    for seed in args.seeds:
        tag = args.name if len(args.seeds) == 1 else f"{args.name}_{seed}"
        with stage(f"shape_{tag}", log["timings"]):
            raw = gen(views, seed=seed, octree_resolution=args.octree)
        raw.export(out / f"mesh_{tag}_raw.glb")
        clean(raw, args.max_faces).export(out / f"mesh_{tag}.glb")
        print(f"saved mesh_{tag}.glb", flush=True)
    (out / f"report_{args.name}.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
