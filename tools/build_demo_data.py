"""Turn recorded runs into demo data for the web app's simulated server (web/public/demo, not in git).

    python -X utf8 tools/build_demo_data.py <key>=<run_dir>=<Display name> [...]

Meshes are written as {"glb": base64} because the artifact host, used for sharing mockups, can't serve .glb.
"""
import base64, json, shutil, sys
from pathlib import Path
from PIL import Image

AZ = [0, 45, 90, 180, 270, 315]
OUT = Path(__file__).resolve().parent.parent / "web" / "public" / "demo"


def pic(src: Path, dst: Path, size: int) -> str:
    im = Image.open(src).convert("RGBA")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "WEBP", quality=84)
    return "demo/" + dst.relative_to(OUT).as_posix()


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    items = []
    for arg in sys.argv[1:]:
        key, run, name = arg.split("=")
        run, d = Path(run), OUT / key
        rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
        srep = json.loads((run / "shape/shape_report.json").read_text(encoding="utf-8"))
        t, st = rep["timings"], srep["timings"]
        sec = lambda src, *pre: round(sum(v["seconds"] for k, v in src.items() if k.startswith(pre)), 1)
        cands = [{"img": pic(run / f"candidates/cand_{c['seed']}.png", d / f"cand_{c['seed']}.webp", 560),
                  "cut": pic(run / f"candidates/cand_{c['seed']}_rgba.png", d / f"cut_{c['seed']}.webp", 560),
                  "seed": c["seed"], "ok": c["ok"], "reason": c["reason"], "suggested": c["seed"] == rep["chosen_seed"]}
                 for c in rep["candidates"]]
        glb = (run / "shape/mesh_color.glb").read_bytes()
        (d / "mesh.json").write_text(json.dumps({"glb": base64.b64encode(glb).decode()}))
        left = srep["chosen_left_az"]
        items.append({
            "key": key, "name": name, "prompt": rep["subject"], "candidates": cands,
            "views": [{"az": a, "img": pic(run / f"views_norm/view_{a:03d}.png", d / f"view_{a}.webp", 420)} for a in AZ],
            "mesh": f"demo/{key}/mesh.json", "match": srep["calibration"]["held_out_iou"],
            "attempts": max(1, len(rep.get("attempts") or [])),
            "seconds": {"paint": sec(t, "t2i"), "cut": sec(t, "matte_candidates"),
                        "views": sec(t, "multiview", "matte_views"),
                        "shape": sec(st, "shape_load", f"shape_generate_left{left}", "shape_clean"),
                        "colour": sec(st, "texture_project")}})
    (OUT / "demo.json").write_text(json.dumps(items))
    print(f"{len(items)} runs, {sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
