"""Prompt -> clean reference image -> 6 consistent views -> background removed.

Runs one model at a time so each gets the full 16 GB card:
    SDXL (N candidates) -> BiRefNet (matte + score, pick best)
    -> MV-Adapter (6 views) -> BiRefNet (matte views) -> consistency QC

Usage (on the GPU PC, from C:\\Users\\dell\\t3d):
    .venv\\Scripts\\python.exe -m worker.gen_views "medieval wooden barrel with iron bands"

Outputs in outputs/<slug>/:
    candidates/cand_<seed>.png + _rgba.png   all SDXL candidates and their cutouts
    reference.png / reference_rgba.png       the chosen candidate
    views/view_<azimuth>.png                 RGBA views, background removed
    views_norm/view_<azimuth>.png            same, exposure-matched to the reference
    candidates_sheet.png, views_sheet.png    contact sheets (views: raw row + normalized row)
    report.json                              scores, QC checks, timings, VRAM
"""

import os

# Must be set before CUDA initializes. The multi-view step reserved 16.7 GiB for 13.7 GiB of
# live tensors (cache fragmentation) and spilled into system RAM. Returning cached blocks
# earlier and not splitting big blocks keeps the reserved pool closer to what's in use.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6,max_split_size_mb:256")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from .stages import qc  # noqa: E402
from .stages.utils import fit_on_canvas, free_gpu, grid, match_exposure, stage  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mv-steps", type=int, default=50)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    slug = "_".join(args.subject.lower().split())[:48]
    out = Path(args.out) / slug
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(exist_ok=True)
    log: dict = {"subject": args.subject, "timings": {}}
    seeds = [args.seed + i for i in range(args.candidates)]

    # 1) Text -> N reference candidates
    from .stages.t2i import TextToImage

    with stage("t2i", log["timings"]):
        t2i = TextToImage()
        cands = t2i(args.subject, seeds)
    del t2i; free_gpu()

    # 2) Matte candidates, score, pick the best
    from .stages.matte import Matter

    with stage("matte_candidates", log["timings"]):
        matter = Matter()
        cutouts = [matter(c) for c in cands]
    scored = []
    for s, img, cut in zip(seeds, cands, cutouts):
        img.save(out / "candidates" / f"cand_{s}.png")
        cut.save(out / "candidates" / f"cand_{s}_rgba.png")
        scored.append({"seed": s, **qc.mask_stats(cut)})
    best_i = max(range(len(scored)), key=lambda i: scored[i]["score"])
    log["candidates"] = scored
    log["chosen_seed"] = seeds[best_i]
    grid(cutouts, cols=len(cutouts),
         labels=[f"seed {c['seed']}  {c['score']:+.2f}  {c['reason']}" for c in scored]
         ).save(out / "candidates_sheet.png")
    print(f"chosen seed {seeds[best_i]}: {scored[best_i]['reason']}")
    if not scored[best_i]["ok"]:
        print("WARNING: no candidate passed all checks; continuing with the best one")

    ref_rgba = cutouts[best_i]
    cands[best_i].save(out / "reference.png")
    ref_rgba.save(out / "reference_rgba.png")
    del matter; free_gpu()

    # 3) Reference -> 6 consistent views
    from .stages.multiview import AZIMUTHS, MultiView

    # 0.8 (not MV-Adapter's 0.9): wide objects grow in the 45/315 views and got cropped.
    reference = fit_on_canvas(ref_rgba, 768, fill=0.8)
    with stage("multiview_load", log["timings"]):
        mv = MultiView()
    with stage("multiview_generate", log["timings"]):
        views = mv(reference, args.subject, seed=args.seed, steps=args.mv_steps)
    del mv; free_gpu()

    # 4) Matte views + consistency QC
    with stage("matte_views", log["timings"]):
        matter = Matter()
        view_cut = {az: matter(v) for az, v in zip(AZIMUTHS, views)}
    del matter; free_gpu()
    (out / "views_norm").mkdir(exist_ok=True)
    view_norm = {az: match_exposure(v, ref_rgba) for az, v in view_cut.items()}
    for az in AZIMUTHS:
        view_cut[az].save(out / "views" / f"view_{az:03d}.png")
        view_norm[az].save(out / "views_norm" / f"view_{az:03d}.png")
    log["multiview_qc"] = qc.multiview_consistency(view_cut, ref_rgba)
    log["multiview_qc_normalized"] = qc.color_consistency(view_norm, ref_rgba)
    ref_fit = fit_on_canvas(ref_rgba, 768, fill=0.8)
    grid([ref_fit] + list(view_cut.values()) + [ref_fit] + list(view_norm.values()), cols=7,
         labels=["reference"] + [f"raw az {a}" for a in AZIMUTHS]
         + ["reference"] + [f"exposure-matched az {a}" for a in AZIMUTHS]).save(out / "views_sheet.png")

    (out / "report.json").write_text(json.dumps(log, indent=2))
    q = log["multiview_qc"]
    print(f"multi-view QC: {'PASS' if q['pass'] else 'FAIL'} {q['checks']} "
          f"height_ratio={q['height_ratio']} mirror_iou={q['mirror_iou']} warnings={q['warnings']}")
    print("color per view (raw):       ", q["color"]["per_view"])
    print("color per view (normalized):", log["multiview_qc_normalized"]["per_view"])
    print(f"saved {out.resolve()}")


if __name__ == "__main__":
    main()
