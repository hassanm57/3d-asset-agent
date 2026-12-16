"""Build a visual HTML report from gen_views output folders.

Usage:
    python tools/build_report.py <runs_dir> <site_dir> [title] [notes.json]

notes.json (optional): {"summary": [...], "assets": {"<subject>": [...]}} with
hand-written observations shown on the page. Images are embedded as data URIs
so the report is a single self-contained HTML file.

<runs_dir> holds one folder per asset (copied from the GPU PC's outputs/), each with
report.json, candidates/, reference_mv_input.png, attempts/, views/, views_norm/.
Writes <site_dir>/index.html plus downscaled images in <site_dir>/img/.
"""

import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

AZ = [0, 45, 90, 180, 270, 315]


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    title = sys.argv[3] if len(sys.argv) > 3 else "Multi-view test run"
    notes = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")) if len(sys.argv) > 4 else {}
    dst.mkdir(parents=True, exist_ok=True)

    def thumb(path: Path, name: str, size: int = 360) -> str:
        im = Image.open(path)
        im.thumbnail((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        if im.mode == "RGBA":  # keep transparency so the page's checkerboard shows through
            im.save(buf, "WEBP", quality=80)
            mime = "image/webp"
        else:
            im.convert("RGB").save(buf, "JPEG", quality=82)
            mime = "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()

    assets = []
    for i, d in enumerate(sorted(p for p in src.iterdir() if (p / "report.json").exists())):
        r = json.loads((d / "report.json").read_text())
        if "attempts" not in r:
            continue  # older runs without per-attempt raw views
        k = f"a{i}"
        cands = []
        for c in r["candidates"]:
            s = c["seed"]
            cands.append({
                "rgb": thumb(d / "candidates" / f"cand_{s}.png", f"{k}_c{s}", 300),
                "cut": thumb(d / "candidates" / f"cand_{s}_rgba.png", f"{k}_c{s}_cut", 300),
                "seed": s, "score": c["score"], "reason": c["reason"], "ok": c["ok"],
                "chosen": s == r["chosen_seed"],
            })
        chosen = next(a for a in r["attempts"] if a["seed"] == r["chosen_mv_seed"])
        q, qn = r["multiview_qc"], r["multiview_qc_normalized"]
        views = []
        for az in AZ:
            pv = q["per_view"][str(az)]
            views.append({
                "az": az,
                "raw": thumb(d / "attempts" / chosen["dir"] / "raw" / f"view_{az:03d}.png", f"{k}_r{az}"),
                "cut": thumb(d / "views" / f"view_{az:03d}.png", f"{k}_v{az}"),
                "norm": thumb(d / "views_norm" / f"view_{az:03d}.png", f"{k}_n{az}"),
                "reason": pv["reason"], "h": pv.get("bbox_h"),
                "dL": q["color"]["per_view"][str(az)]["dL"],
                "dLn": qn["per_view"][str(az)]["dL"],
                "dC": q["color"]["per_view"][str(az)]["dE_chroma"],
            })
        t = r["timings"]
        assets.append({
            "id": k, "subject": r["subject"], "cands": cands,
            "notes": notes.get("assets", {}).get(r["subject"], []),
            "refin": thumb(d / "reference_mv_input.png", f"{k}_refin"),
            "views": views, "pass": q["pass"], "checks": q["checks"], "warnings": q["warnings"],
            "height_ratio": q["height_ratio"], "mirror": q["mirror_iou"],
            "attempts": r["attempts"],
            "secs": round(sum(v["seconds"] for v in t.values())),
            "mv_secs": [v["seconds"] for n, v in t.items() if n.startswith("multiview_generate")],
        })

    html = (TEMPLATE.replace("__TITLE__", title)
            .replace("__SUMMARY__", json.dumps(notes.get("summary", [])))
            .replace("__HERO__", json.dumps(notes.get("hero", "")))
            .replace("__DATA__", json.dumps(assets)))
    (dst / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {dst / 'index.html'} with {len(assets)} assets")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<meta name="claude:search" content="A visual lab report of a text-to-image-to-multi-view pipeline for game assets. Each test prompt shows its candidate images with scores, the chosen reference, six generated camera views, background-removed cutouts and exposure-matched versions, with consistency checks as bars. Looks like a dark photo contact sheet with annotations.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;600&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{color-scheme:dark;--bg:#1a0f1f;--panel:#24162b;--ink:#f6eef8;--mute:#b7a6c4;--rose:#ff8fa3;--dusk:#8f7aa8;--ok:#7fdca4;--bad:#ff8fa3;--line:#3a2a44}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
.band{padding-block:clamp(28px,4vw,56px);padding-left:max(5vw,16px);padding-right:max(5vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
h1{font:300 clamp(34px,5vw,52px)/1.05 "Inter Tight",Inter,sans-serif;margin:0 0 12px}
h2{font:600 clamp(26px,3.4vw,36px)/1.1 "Inter Tight",Inter,sans-serif;margin:0}
h3{font:600 17px/1.3 Inter,sans-serif;margin:28px 0 4px}
p{max-width:70ch;margin:6px 0}
.mute{color:var(--mute)}
img{max-width:100%;display:block}
.chk{background-color:#ddd;background-image:conic-gradient(#bbb 25%,#eee 0 50%,#bbb 0 75%,#eee 0);background-size:18px 18px;border-radius:6px}
.hero{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;margin-top:22px}
.hero figure{margin:0}.hero img{border-radius:8px;width:100%;aspect-ratio:1;object-fit:contain}
figcaption{font-size:13px;color:var(--mute);margin-top:4px}
.flow{display:flex;flex-wrap:wrap;gap:8px;margin-top:22px}
.flow div{flex:1 1 170px;background:var(--panel);border-radius:10px;padding:12px 14px}
.flow b{display:block;color:var(--rose);font-weight:600}
.flow span{font-size:14px;color:var(--mute)}
nav.scroll{display:flex;gap:10px;padding:12px max(5vw,16px);position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);z-index:2;white-space:nowrap}
nav a{color:var(--ink);text-decoration:none;border:1px solid var(--line);border-radius:99px;padding:8px 14px;font-size:14px}
nav a:hover,nav a:focus-visible{border-color:var(--rose);outline:none}
.asset{border-top:1px solid var(--line)}
.head{display:flex;flex-wrap:wrap;gap:12px 20px;align-items:baseline;justify-content:space-between}
.badge{font-weight:600;border-radius:99px;padding:4px 14px;font-size:15px}
.pass{background:var(--ok);color:#10261a}.fail{background:var(--bad);color:#2b0a12}
.row{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px}
.row4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
.tile img{width:100%;aspect-ratio:1;object-fit:contain;border-radius:6px}
.tile.rgb img{background:#000}
.cand{background:var(--panel);border-radius:10px;padding:8px;border:2px solid transparent}
.cand.on{border-color:var(--rose)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.tag{font-size:13px;margin-top:6px}.tag b{color:var(--rose)}
.why{font-size:14px;color:var(--mute);margin:0 0 10px;max-width:80ch}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:10px}
.stat{background:var(--panel);border-radius:10px;padding:12px 14px}
.stat strong{display:block;font:300 30px/1.1 "Inter Tight",sans-serif}
.stat span{font-size:13px;color:var(--mute)}
.bars{display:grid;gap:6px;margin-top:8px}
.bar{display:grid;grid-template-columns:64px minmax(0,1fr) minmax(0,1fr);gap:8px;align-items:center;font-size:13px}
.track{position:relative;height:14px;background:var(--panel);border-radius:4px}
.track::after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--mute)}
.fillb{position:absolute;top:2px;bottom:2px;border-radius:3px;background:var(--dusk)}
.fillb.big{background:var(--rose)}
.legend{display:grid;grid-template-columns:64px minmax(0,1fr) minmax(0,1fr);gap:8px;font-size:13px;color:var(--mute)}
.crop{color:var(--rose)}
.sum{margin:14px 0 0;padding-left:20px;max-width:80ch}.sum li{margin:6px 0}
.notes{background:var(--panel);border-radius:10px;padding:12px 16px 12px 34px;margin:14px 0 0}.notes li{margin:4px 0}
@media(max-width:700px){.row,.hero{grid-template-columns:repeat(3,minmax(0,1fr))}.row4{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body>
<header class="band"><div class="wrap">
<h1>__TITLE__</h1>
<p class="mute">Every stage of the text → reference → 6 views pipeline, for each test prompt. Checkerboard = transparent pixels (background removed).</p>
<ul class="sum" id="sum"></ul>
<div class="hero" id="hero"></div>
<div class="flow">
<div><b>SDXL</b><span>prompt + 4 seeds → 4 RGB images, 1024²</span></div>
<div><b>BiRefNet</b><span>image → alpha mask → cutout; scored, best = reference</span></div>
<div><b>MV-Adapter</b><span>reference + 6 camera angles → 6 views, 768²</span></div>
<div><b>BiRefNet</b><span>6 views → 6 cutouts</span></div>
<div><b>QC + exposure</b><span>shape & color checks; retry new seed if failed; brightness matched</span></div>
</div>
</div></header>
<nav class="scroll" id="nav"></nav>
<main id="assets"></main>
<script>
{
const D = __DATA__;
const S = __SUMMARY__;
const H = __HERO__;
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.getElementById('sum').innerHTML = S.map(t => `<li>${esc(t)}</li>`).join('');
const best = D.find(a => a.subject === H) || D.find(a => a.pass) || D[0];
if (best) document.getElementById('hero').innerHTML = best.views.map(v =>
  `<figure><img class="chk" src="${v.norm}" alt="${esc(best.subject)} at ${v.az} degrees"><figcaption>${v.az}°</figcaption></figure>`).join('') +
  `<figcaption style="grid-column:1/-1">“${esc(best.subject)}”: final exposure-matched views</figcaption>`;
document.getElementById('nav').innerHTML = D.map(a => `<a href="#${a.id}">${esc(a.subject.split(',')[0])} ${a.pass ? '✓' : '✗'}</a>`).join('');
const pct = x => Math.min(50, Math.abs(x) / 25 * 50);
const bar = (x, cls) => `<div class="track"><div class="fillb ${Math.abs(x) > 12 ? 'big' : ''}" style="${x < 0 ? `right:50%` : `left:50%`};width:${pct(x)}%"></div></div>`;
document.getElementById('assets').innerHTML = D.map(a => {
  const failed = Object.entries(a.checks).filter(([, ok]) => !ok).map(([k]) => k.replaceAll('_', ' '));
  const mir = Object.entries(a.mirror).map(([k, v]) => `${k.replace('vs', '° vs ')}°: ${v}`).join(' · ');
  return `<section class="band asset" id="${a.id}"><div class="wrap">
  <div class="head"><h2>“${esc(a.subject)}”</h2>
  <span class="badge ${a.pass ? 'pass' : 'fail'}">${a.pass ? 'Passed all checks' : 'Failed: ' + esc(failed.join(', '))}</span></div>
  ${a.notes.length ? `<ul class="notes">${a.notes.map(t => `<li>${esc(t)}</li>`).join('')}</ul>` : ''}
  <p class="mute">${a.attempts.length} multi-view attempt${a.attempts.length > 1 ? 's' : ''} (${a.attempts.map(t => `seed ${t.seed} ${t.pass ? '✓' : '✗'}`).join(', ')}) · total ${a.secs}s · multi-view ${a.mv_secs.map(s => Math.round(s) + 's').join(' + ')}</p>

  <h3>Steps 1–2 · SDXL candidates and their cutouts</h3>
  <p class="why">Left: what SDXL drew. Right: BiRefNet's cutout. Each cutout is scored (one object, not cropped, sensible size, clean edges); the highlighted one became the reference.</p>
  <div class="row4">${a.cands.map(c => `<div class="cand ${c.chosen ? 'on' : ''}">
    <div class="pair"><div class="tile rgb"><img src="${c.rgb}" alt="candidate seed ${c.seed}"></div><div class="tile"><img class="chk" src="${c.cut}" alt="cutout seed ${c.seed}"></div></div>
    <div class="tag">seed ${c.seed} · score <b>${c.score.toFixed(2)}</b>${c.chosen ? ' · <b>chosen</b>' : ''}<br><span class="${c.ok ? 'mute' : 'crop'}">${esc(c.reason)}</span></div></div>`).join('')}</div>

  <h3>Step 3 · MV-Adapter: input and raw output</h3>
  <p class="why">First tile: the reference as MV-Adapter receives it (object at 70% size on 50% gray). Then the 6 views it generated, straight out of the model, gray background included.</p>
  <div class="row" style="grid-template-columns:repeat(7,minmax(0,1fr))"><div class="tile"><img src="${a.refin}" alt="reference input"><figcaption>input</figcaption></div>${a.views.map(v => `<div class="tile"><img src="${v.raw}" alt="raw view ${v.az}"><figcaption>${v.az}°</figcaption></div>`).join('')}</div>

  <h3>Step 4 · BiRefNet cutouts of the views</h3>
  <p class="why">Background removed. Red text marks a view that failed its shape check (e.g. cropped at the frame edge).</p>
  <div class="row">${a.views.map(v => `<div class="tile"><img class="chk" src="${v.cut}" alt="cutout view ${v.az}"><figcaption>${v.az}° · ${v.h}px tall · <span class="${v.reason === 'ok' ? '' : 'crop'}">${esc(v.reason)}</span></figcaption></div>`).join('')}</div>

  <h3>Step 5 · Exposure-matched (final output)</h3>
  <p class="why">Each view's brightness scaled in linear light to match the reference, to undo the model's baked-in one-sided lighting.</p>
  <div class="row">${a.views.map(v => `<div class="tile"><img class="chk" src="${v.norm}" alt="exposure matched view ${v.az}"><figcaption>${v.az}°</figcaption></div>`).join('')}</div>

  <h3>Checks</h3>
  <div class="stats">
    <div class="stat"><strong>${a.height_ratio}</strong><span>height ratio, tallest ÷ shortest view (≤ 1.10 passes; same camera height means same object height)</span></div>
    <div class="stat"><strong>${Object.values(a.mirror).map(v => v.toFixed(2)).join(' / ')}</strong><span>mirror overlap of opposite views (${esc(mir)}); ≥ 0.80 passes</span></div>
    <div class="stat"><strong>${Math.max(...a.views.map(v => v.dC)).toFixed(1)}</strong><span>largest color (hue) shift vs reference; ≤ 8 = same material</span></div>
  </div>
  <div class="bars">
    <div class="legend"><span></span><span>lightness vs reference, raw (darker ← → lighter)</span><span>after exposure matching</span></div>
    ${a.views.map(v => `<div class="bar"><span>${v.az}° ${v.dL > 0 ? '+' : ''}${v.dL}</span>${bar(v.dL)}${bar(v.dLn)}</div>`).join('')}
  </div>
  </div></section>`;
}).join('');
}
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
