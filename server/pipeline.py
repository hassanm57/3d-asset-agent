"""What each stage runs, how its progress reads, and how a finished job becomes a library model.

Stages (web/src/types.ts StageId): paint -> cut -> pick -> views -> shape -> colour -> game.
paint+cut is one `gen_views --until candidates` process; views is `gen_views --pick <seed>`.
"""

import json
import random
import re
import shutil
import uuid
from pathlib import Path

# first guesses at seconds per stage on the RTX 5080; jobs.py learns the real ones as jobs finish
TYPICAL = {"paint": 40, "cut": 3, "pick": 0, "views": 95, "shape": 130, "colour": 50, "game": 45}
DETAIL = {"paint": "Painting pictures", "cut": "Removing backgrounds", "pick": "Pick the picture to turn into 3D",
          "views": "Loading the view model", "shape": "Loading the shape model", "colour": "Painting colour onto the shape",
          "game": "Making it game-ready: detail levels, collision, checks"}
MODELS = "SDXL 1.0,BiRefNet,MV-Adapter,Hunyuan3D-2mv"
ORDER = ["paint", "cut", "pick", "views", "shape", "colour", "game"]


def stages_for(request: dict) -> tuple[list[str], str]:
    """-> stages to run, and where a redo starts ('prompt' for a new job)."""
    start = request.get("from", {}).get("stage", "prompt")
    first = {"prompt": "paint", "pick": "pick", "views": "views", "shape": "shape"}[start]
    return ORDER[ORDER.index(first):], start


def title(prompt: str) -> str:
    w = " ".join(re.split(r"[,.;]", prompt.strip())[0].split()[:5])
    w = re.sub(r"(\s+(a|an|the|in|on|of|with|and|to|for|its?|long|very))+$", "", w, flags=re.I)
    return w[:1].upper() + w[1:] if w else "Untitled"


def copy_inputs(parent: Path, d: Path, start: str):
    """A redo reuses the parent's earlier files: pictures for 'pick', plus the chosen one for 'views',
    plus the views for 'shape'."""
    keep = {"pick": ["candidates", "report.json"], "views": ["candidates", "report.json"],
            "shape": ["candidates", "report.json", "reference.png", "reference_rgba.png", "views", "views_norm"]}[start]
    for name in keep:
        src = parent / name
        if src.is_dir():
            shutil.copytree(src, d / name)
        elif src.exists():
            shutil.copy2(src, d / name)


def command(run: dict, stage: str, d: Path) -> list[str]:
    r, s = run["request"], run["request"]["settings"]
    subject = r["prompt"]
    if stage == "paint":
        seed = s.get("seed")
        run["paint_seed"] = seed if seed is not None else random.randrange(1, 1_000_000)
        extra = ["--negative", s["avoid"]] if s.get("avoid") else []
        return ["worker.gen_views", subject, "--dir", str(d), "--until", "candidates",
                "--candidates", str(s.get("pictures", 4)), "--seed", str(run["paint_seed"]), *extra]
    if stage == "views" and n == run["request"]["settings"].get("viewSteps", 50):
        return ["worker.gen_views", subject, "--dir", str(d), "--pick", str(run["seed"]),
                "--mv-steps", str(s.get("viewSteps", 50))]
    if stage == "shape":
        return ["worker.gen_shape", str(d)]
    if stage == "colour":
        views = [f"--photo={d / 'views' / f'view_{a:03d}.png'}:{a if a <= 180 else a - 360}" for a in (0, 45, 90, 180, 270, 315)]
        return ["worker.texture_from_photos", str(d / "shape" / "mesh.glb"), str(d / "tex"), *views,
                "--faces", str(r.get("polygons", 20_000)), "--size", "4096" if s.get("detail") == "fine" else "2048"]
    if stage == "game":
        return ["worker.make_game_asset", str(d / "tex" / "model.glb"), str(d / "shape" / "mesh.glb"), str(d / "game"),
                "--name", safe(run["name"]), "--kind", r.get("kind", "prop"), "--what", subject,
                "--source", "prompt", "--models", MODELS]
    raise ValueError(stage)


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "Asset"


def progress(stage: str, run: dict, bars: int, k: int, n: int) -> tuple[float | None, str | None]:
    """A tqdm step line -> (progress 0..1, detail text)."""
    # other bars show up too (loading weights, decoding): only trust bars with the stage's own step count
    if stage == "paint" and n == 30:
        total = run["request"]["settings"].get("pictures", 4)
        i = min(total, max(1, bars))
        return ((i - 1) + k / n) / total * 0.9, f"Painting picture {i} of {total}"
    if stage == "views" and n == run["request"]["settings"].get("viewSteps", 50):
        return 0.3 + 0.65 * k / n, f"Drawing six views, step {k} of {n}"
    if stage == "shape":
        return 0.25 + 0.6 * k / n, "Building the shape"
    return None, None


def model(run: dict, d: Path, models: list[dict]) -> dict:
    """The finished job as a library Model (web/src/types.ts), files served under files/<job>/."""
    base = f"files/{run['id']}/"
    r = run["request"]
    meta = json.loads(next((d / "game").glob("*.json")).read_text())
    rel = lambda p: base + "game/" + p
    lods = [{"mesh": rel(L["file"]), "triangles": L["triangles"], "texture": L["texture"],
             "density": L["texel_density_px_per_m"], "mb": L["mb"]} for L in meta["lods"]]
    try:
        match = json.loads((d / "shape" / "shape_report.json").read_text())["calibration"]["mean_iou"]
    except (OSError, KeyError, ValueError):
        match = 0
    parent = next((m for m in models if m["id"] == r.get("from", {}).get("model")), None)
    family = parent["family"] if parent else run["id"]
    notes = {"pick": "Different picture", "views": "New views", "shape": "New shape", "prompt": "New prompt"}
    return {
        "id": "m" + uuid.uuid4().hex[:10], "job": run["id"], "name": run["name"], "prompt": r["prompt"],
        "mesh": lods[0]["mesh"], "thumb": (run["views"][1] if len(run["views"]) > 1 else run["candidates"][0])["img"],
        "polygons": lods[0]["triangles"], "max": lods[0]["triangles"], "textured": True, "match": match, "attempts": 1,
        "seconds": round(sum(run["seconds"].values())), "candidates": run["candidates"], "chosen": run["chosen"] or 0,
        "views": run["views"], "family": family, "version": sum(m["family"] == family for m in models) + 1,
        "note": notes[r["from"]["stage"]] if r.get("from") else "First version", "seed": run.get("seed"),
        "game": {"lods": lods, "collision": rel(meta["collision"]["file"]), "hulls": meta["collision"]["hulls"],
                 "fill": meta["collision"]["fill"], "size": meta["size_m"], "heightSource": meta["height_source"],
                 "checks": meta["checks"]},
    }
