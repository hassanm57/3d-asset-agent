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

import argparse
import json
from pathlib import Path

from .stages import qc
from .stages.utils import fit_on_canvas, free_gpu, grid, match_exposure, say, stage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mv-steps", type=int, default=50)
    ap.add_argument("--fill", type=float, default=0.7,
                    help="reference object size as a fraction of the MV-Adapter canvas (0.7: no cropping in tests)")
    ap.add_argument("--retries", type=int, default=2,
                    help="extra multi-view attempts with new seeds if QC fails")
    ap.add_argument("--view", choices=["three_quarter", "front"], default="three_quarter",
                    help="reference camera asked of SDXL; MV-Adapter expects 'front'")
    ap.add_argument("--negative", default="", help="extra SDXL negative prompt terms")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--dir", help="exact output folder (the job server sets this); overrides --out")
    ap.add_argument("--until", choices=["candidates", "views"], default="views",
                    help="'candidates': stop after painting and scoring, so a person can pick one")
    ap.add_argument("--pick", type=int, help="seed of an already painted candidate in --dir: skip painting, make views")
    args = ap.parse_args()

    slug = "_".join(args.subject.lower().split())[:48]
    out = Path(args.dir) if args.dir else Path(args.out) / (slug + (f"_fill{args.fill}" if args.fill != 0.7 else ""))
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(exist_ok=True)
    log: dict = {"subject": args.subject, "view": args.view, "negative": args.negative, "timings": {}}
    if args.pick is not None:
        return make_views(args, out, log)
    seeds = [args.seed + i for i in range(args.candidates)]

    # 1) Text -> N reference candidates
    from .stages.t2i import TextToImage

    with stage("t2i", log["timings"]):
        t2i = TextToImage()
        cands = t2i(args.subject, seeds, view=args.view, extra_negative=args.negative)
    del t2i; free_gpu()

    # 2) Matte candidates, score, pick the best
    from .stages.matte import Matter

    with stage("matte_candidates", log["timings"]):
        matter = Matter()
        cutouts = [matter(c) for c in cands]
    scored = []
    for i, (s, img, cut) in enumerate(zip(seeds, cands, cutouts)):
        img.save(out / "candidates" / f"cand_{s}.png")
        cut.save(out / "candidates" / f"cand_{s}_rgba.png")
        scored.append({"seed": s, **qc.mask_stats(cut)})
        say(candidate=i, seed=s, img=f"candidates/cand_{s}.png", cut=f"candidates/cand_{s}_rgba.png",
            ok=bool(scored[-1]["ok"]), reason=scored[-1]["reason"])
    best_i = max(range(len(scored)), key=lambda i: scored[i]["score"])
    say(suggested=best_i)
    log["candidates"] = scored
    log["chosen_seed"] = seeds[best_i]
    grid(cutouts, cols=len(cutouts),
         labels=[f"seed {c['seed']}  {c['score']:+.2f}  {c['reason']}" for c in scored]
         ).save(out / "candidates_sheet.png")
    print(f"chosen seed {seeds[best_i]}: {scored[best_i]['reason']}")
    if not scored[best_i]["ok"]:
        print("WARNING: no candidate passed all checks; continuing with the best one")

    if args.until == "candidates":
        (out / "report.json").write_text(json.dumps(log, indent=2))
        print(f"saved {out.resolve()}")
        return
    del matter; free_gpu()
    args.pick = seeds[best_i]
    make_views(args, out, log)


def make_views(args, out: Path, log: dict) -> None:
    """Chosen candidate -> 6 consistent views, retrying with a new seed if QC fails."""
    from PIL import Image

    from .stages.matte import Matter

    old = out / "report.json"
    if old.exists():
        log = {**json.loads(old.read_text()), **log, "timings": {**json.loads(old.read_text()).get("timings", {}), **log["timings"]}}
    log["chosen_seed"] = args.pick
    ref_rgba = Image.open(out / "candidates" / f"cand_{args.pick}_rgba.png")
    Image.open(out / "candidates" / f"cand_{args.pick}.png").save(out / "reference.png")
    ref_rgba.save(out / "reference_rgba.png")
    matter = Matter()
    matter.to("cpu")  # keep it loaded in RAM; it's needed again after each multi-view attempt

    # 3) Reference -> 6 consistent views, retrying with a new seed if QC fails
    from .stages.multiview import AZIMUTHS, MultiView

    # MV-Adapter picks its own output scale; with the barrel, fill 0.9 and 0.8 got the 45/315
    # views cropped while 0.7 passed (output size is not monotonic in fill). See setup-log.
    reference = fit_on_canvas(ref_rgba, 768, fill=args.fill)
    reference.save(out / "reference_mv_input.png")
    with stage("multiview_load", log["timings"]):
        mv = MultiView()

    attempts = []
    for k in range(1 + args.retries):
        mv_seed = args.seed + 1000 * k
        mv.unpark()
        with stage(f"multiview_generate_a{k}", log["timings"]):
            views = mv(reference, args.subject, seed=mv_seed, steps=args.mv_steps)
        mv.park()
        # 4) Matte views + consistency QC
        matter.to("cuda")
        with stage(f"matte_views_a{k}", log["timings"]):
            view_cut = {az: matter(v) for az, v in zip(AZIMUTHS, views)}
        matter.to("cpu")
        q = qc.multiview_consistency(view_cut, ref_rgba)
        a_dir = out / "attempts" / f"a{k}_seed{mv_seed}"
        (a_dir / "raw").mkdir(parents=True, exist_ok=True)
        for az, v in zip(AZIMUTHS, views):
            v.save(a_dir / "raw" / f"view_{az:03d}.png")  # straight from MV-Adapter, gray bg
        say(attempt=k, passed=bool(q["pass"]))
        failed = [c for c, ok in q["checks"].items() if not ok]
        print(f"attempt {k} (seed {mv_seed}): {'PASS' if q['pass'] else 'FAIL ' + str(failed)}")
        attempts.append({"seed": mv_seed, "qc": q, "views": view_cut, "dir": a_dir.name})
        if q["pass"]:
            break
    del mv, matter; free_gpu()

    # Keep the passing attempt, or the least-bad one (fewest failed checks, then best mirror IoU).
    best = min(attempts, key=lambda a: (sum(not ok for ok in a["qc"]["checks"].values()),
                                        -min(a["qc"]["mirror_iou"].values(), default=0)))
    view_cut = best["views"]
    log["attempts"] = [{"seed": a["seed"], "dir": a["dir"], "pass": a["qc"]["pass"],
                        "checks": a["qc"]["checks"]} for a in attempts]
    log["chosen_mv_seed"] = best["seed"]

    (out / "views_norm").mkdir(exist_ok=True)
    view_norm = {az: match_exposure(v, ref_rgba) for az, v in view_cut.items()}
    (out / "views").mkdir(exist_ok=True)
    for az in AZIMUTHS:
        view_cut[az].save(out / "views" / f"view_{az:03d}.png")
        view_norm[az].save(out / "views_norm" / f"view_{az:03d}.png")
        say(view=az, img=f"views/view_{az:03d}.png")
    log["multiview_qc"] = best["qc"]
    log["multiview_qc_normalized"] = qc.color_consistency(view_norm, ref_rgba)
    grid([reference] + list(view_cut.values()) + [reference] + list(view_norm.values()), cols=7,
         labels=["reference"] + [f"raw az {a}" for a in AZIMUTHS]
         + ["reference"] + [f"exposure-matched az {a}" for a in AZIMUTHS]).save(out / "views_sheet.png")

    (out / "report.json").write_text(json.dumps(log, indent=2))
    q = log["multiview_qc"]
    print(f"multi-view QC: {'PASS' if q['pass'] else 'FAIL'} (seed {best['seed']}) {q['checks']} "
          f"height_ratio={q['height_ratio']} mirror_iou={q['mirror_iou']} warnings={q['warnings']}")
    print("color per view (raw):       ", q["color"]["per_view"])
    print("color per view (normalized):", log["multiview_qc_normalized"]["per_view"])
    print(f"saved {out.resolve()}")


if __name__ == "__main__":
    main()
