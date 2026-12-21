"""Step-by-step learning page: every stage of text -> views -> 3D, with the real images of each run.

    python -X utf8 tools/build_learn_page.py <site_dir> <notes.json> <key>=<run_dir> [<key>=<run_dir> ...]

notes.json: {"names": {key: "Display name"}, "notes": {key: ["bullet", ...]}}
Writes <site_dir>/index.html (images inlined) and <site_dir>/a/<key>/mesh.json per asset.
Publish the folder with publish_files (the page loads its images and meshes by relative path).
"""

import json
import shutil
import sys
from pathlib import Path

from PIL import Image

AZ = [0, 45, 90, 180, 270, 315]
TEMPLATE = ("product photo of a single {subject}, one object only, isolated, centered, entire object visible "
            "with margin, {view}, plain white background, soft even studio lighting, highly detailed")
VIEWS = {"three_quarter": "three-quarter view",
         "front": "straight-on front view, facing the camera, eye level, symmetrical"}


def save(src: Path, dst: Path, size: int = 380) -> str:
    im = Image.open(src)
    im.thumbnail((size * 2, size))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if im.mode == "RGBA":
        dst = dst.with_suffix(".webp")
        im.save(dst, "WEBP", quality=86)
    else:
        dst = dst.with_suffix(".jpg")
        im.convert("RGB").save(dst, "JPEG", quality=84)
    return dst.as_posix()


def glb_to_json(glb: Path, dst: Path) -> None:
    """Wrap a .glb as {"glb": "<base64>"}: the artifact host serves .json but not .glb.

    The page decodes it and calls GLTFLoader.parse on the bytes. Don't use glTF JSON with an embedded
    data: buffer instead: the loader fetch()es that URI and the artifact's CSP blocks it.
    """
    import base64
    b = glb.read_bytes()
    assert b[:4] == b"glTF", "not a GLB file"
    dst.write_text(json.dumps({"glb": base64.b64encode(b).decode()}), encoding="utf-8")


def asset(key: str, run: Path, site: Path) -> dict:
    rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
    srep = json.loads((run / "shape" / "shape_report.json").read_text(encoding="utf-8"))
    out = site / "a" / key
    rel = lambda p: Path(p).relative_to(site).as_posix()

    cands = []
    for c in rep["candidates"]:
        s = c["seed"]
        cands.append({
            "img": rel(save(run / "candidates" / f"cand_{s}.png", out / f"cand_{s}")),
            "cut": rel(save(run / "candidates" / f"cand_{s}_rgba.png", out / f"cut_{s}")),
            "seed": s, "score": c["score"], "reason": c["reason"], "chosen": s == rep["chosen_seed"]})
    # runs from before the retry loop have no attempts/: fall back to the matted views
    atts = rep.get("attempts") or []
    att = next((a for a in atts if a["seed"] == rep.get("chosen_mv_seed")), None)
    raw_dir = run / "attempts" / Path(att["dir"]).name / "raw" if att else run / "views"
    mv_in = run / "reference_mv_input.png"
    if not mv_in.exists():
        mv_in = run / "reference_rgba.png"
    qc = rep["multiview_qc"]
    cal = srep["calibration"]
    left = srep["chosen_left_az"]
    trial = next(t for t in srep["mapping_trials"] if t["left_az"] == left)
    out.mkdir(parents=True, exist_ok=True)
    glb_to_json(run / "shape" / "mesh_color.glb", out / "mesh.json")
    secs = sum(v["seconds"] for v in rep["timings"].values()) + \
        sum(v["seconds"] for k, v in srep["timings"].items() if k != "render_previews")

    return {
        "key": key,
        "subject": rep["subject"],
        "prompt": TEMPLATE.format(subject=rep["subject"], view=VIEWS[rep.get("view", "three_quarter")]),
        "cands": cands,
        "mvin": rel(save(mv_in, out / "mv_input")),
        "raw": [rel(save(raw_dir / f"view_{a:03d}.png", out / f"raw_{a}")) for a in AZ],
        "cut": [rel(save(run / "views" / f"view_{a:03d}.png", out / f"vcut_{a}")) for a in AZ],
        "norm": [rel(save(run / "views_norm" / f"view_{a:03d}.png", out / f"norm_{a}")) for a in AZ],
        "clay": [rel(save(run / "shape" / "clay" / f"az_{a:03d}.png", out / f"clay_{a}")) for a in AZ],
        "color": [rel(save(run / "shape" / "color" / f"az_{a:03d}.png", out / f"color_{a}")) for a in AZ],
        "sil": [rel(save(run / "shape" / "silhouette" / f"az_{a:03d}.png", out / f"sil_{a}")) for a in AZ],
        "iou": [cal["iou"][str(a)] for a in AZ],
        "left": left,
        "mesh": f"a/{key}/mesh.json",
        "attempts": max(1, len(atts)),
        "height_ratio": qc["height_ratio"],
        "mirror": qc["mirror_iou"],
        "views_pass": qc["pass"],
        "held_out": cal["held_out_iou"],
        "mean_iou": cal["mean_iou"],
        "faces": trial["faces"],
        "watertight": trial["watertight"],
        "seen": srep["faces_seen_frac"],
        "seconds": round(secs),
        "t_shape": round(srep["timings"].get(f"shape_generate_left{left}", {}).get("seconds", 0)),
        "vram_shape": srep["timings"].get(f"shape_generate_left{left}", {}).get("peak_vram_gib", 0),
    }


def main() -> None:
    site, notes_path = Path(sys.argv[1]), Path(sys.argv[2])
    notes = json.loads(notes_path.read_text(encoding="utf-8"))
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True)
    data = []
    for arg in sys.argv[3:]:
        key, run = arg.split("=", 1)
        a = asset(key, Path(run), site)
        a["name"] = notes["names"].get(key, key)
        a["notes"] = notes["notes"].get(key, [])
        data.append(a)
    # inline the small images as data: URIs so the page publishes as index.html + one .glb per asset
    import base64, re
    def inline(m):
        f = site / m.group(1)
        mime = "image/webp" if f.suffix == ".webp" else "image/jpeg"
        return '"data:' + mime + ';base64,' + base64.b64encode(f.read_bytes()).decode() + '"'
    blob = re.sub(r'"(a/[^"]+\.(?:jpg|webp))"', inline, json.dumps(data))
    for f in list(site.rglob("*.jpg")) + list(site.rglob("*.webp")):
        f.unlink()
    page = PAGE.replace("__DATA__", blob.replace("</", "<\\/"))
    (site / "index.html").write_text(page, encoding="utf-8")
    n = sum(1 for _ in site.rglob("*") if _.is_file())
    mb = sum(p.stat().st_size for p in site.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {site} : {n} files, {mb:.1f} MB")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Text to 3D, step by step</title>
<meta name="claude:search" content="A step-by-step picture walkthrough of a text-to-3D game asset pipeline. Pick an asset, spin its 3D model, then scroll through each stage from the written prompt to candidate images, cut-outs, six camera views, the generated mesh, the shape check and the painted colours. Dark page with a large 3D viewer at the top.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;600&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{color-scheme:dark;--bg:#1a0f1f;--panel:#24162b;--ink:#f6f0f8;--mut:#bcaec8;--rose:#ff8fa3;--dusk:#8f7aa8;--line:#3a2843}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
main{max-width:1240px;margin:0 auto;padding:0 18px 90px}
h1{font:300 clamp(32px,5vw,52px)/1.05 "Inter Tight",sans-serif;margin:28px 0 10px}
h2{font:600 clamp(22px,3vw,28px)/1.2 "Inter Tight",sans-serif;margin:0 0 8px}
p{margin:0 0 12px;color:var(--mut);max-width:70ch}
.pick{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
.pick button{font:600 15px Inter,sans-serif;min-height:44px;padding:0 18px;border-radius:22px;border:1px solid var(--dusk);background:transparent;color:var(--ink);cursor:pointer}
.pick button[aria-pressed=true]{background:var(--rose);border-color:var(--rose);color:#1a0f1f}
button:focus-visible{outline:2px solid #fff;outline-offset:2px}
.hero{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:18px;align-items:stretch}
#viewer{position:relative;min-height:440px;border-radius:16px;overflow:hidden;background:radial-gradient(circle at 50% 38%,#33223b,#120a16)}
#viewer canvas{display:block;width:100%;height:100%;position:absolute;inset:0}
#status{position:absolute;inset:0;display:grid;place-items:center;color:var(--mut)}
.vb{position:absolute;left:12px;bottom:12px;display:flex;gap:8px;flex-wrap:wrap}
.vb button{font:600 14px Inter,sans-serif;min-height:44px;padding:0 14px;border-radius:22px;border:1px solid var(--dusk);background:#1a0f1fcc;color:var(--ink);cursor:pointer}
.vb button[aria-pressed=true]{background:var(--ink);color:#1a0f1f}
.facts{display:grid;gap:12px;align-content:start}
.facts div{background:var(--panel);border-radius:12px;padding:12px 14px}
.facts b{display:block;font:300 34px/1.1 "Inter Tight",sans-serif}
.facts b.hi{color:var(--rose)}
.facts span{font-size:14px;color:var(--mut)}
.flow{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:22px 0 6px;font-size:14px;color:var(--mut)}
.flow a{color:var(--ink);text-decoration:none;background:var(--panel);border-radius:8px;padding:6px 10px}
.flow a:hover{background:var(--line)}
.step{display:grid;grid-template-columns:minmax(0,320px) minmax(0,1fr);gap:22px;padding:34px 0;border-top:1px solid var(--line)}
.num{font:300 44px/1 "Inter Tight",sans-serif;color:var(--rose);margin-bottom:6px}
.step ul{margin:8px 0 0;padding-left:18px}
.step li{margin:5px 0}
.step li b{color:var(--ink)}
.tag{display:inline-block;font-size:13px;background:var(--line);border-radius:6px;padding:1px 7px;margin-right:4px;color:var(--ink)}
.prompt{font:15px/1.5 ui-monospace,Consolas,monospace;background:var(--panel);border-left:3px solid var(--rose);border-radius:8px;padding:14px 16px;color:var(--ink);overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(200px,45%),1fr));gap:10px}
.grid.c3{grid-template-columns:minmax(0,380px)}
figure{margin:0}
figure img{width:100%;aspect-ratio:1;object-fit:contain;border-radius:10px;background:#120a16;display:block}
figure.chk img{background:repeating-conic-gradient(#2d1f34 0 25%,#231729 0 50%) 0 0/18px 18px}
figure.on img{outline:3px solid var(--rose);outline-offset:-3px}
figure.ho img{outline:2px dashed var(--rose);outline-offset:-2px}
figcaption{font-size:13px;color:var(--mut);margin-top:5px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:14px;color:var(--mut);margin:4px 0 10px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.notes{background:var(--panel);border-radius:14px;padding:16px 20px;margin-top:26px}
.notes li{margin:6px 0}
.models{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:10px}
.models div{background:var(--panel);border-radius:12px;padding:14px}
.models b{display:block;font-size:17px;margin-bottom:4px}
.models span{font-size:14px;color:var(--mut)}
@media(max-width:820px){.hero,.step{grid-template-columns:minmax(0,1fr)}#viewer{min-height:360px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style></head><body><main>
<h1 id="title">From one sentence to a 3D model</h1>
<p>Pick an asset. Spin the model. Then scroll down to see every step that made it, with the real pictures from that run.</p>
<div class="pick" id="pick"></div>
<div class="hero">
  <div id="viewer"><div id="status">Loading 3D model…</div>
    <div class="vb"><button id="b-col" aria-pressed="true">Colour</button><button id="b-clay" aria-pressed="false">Clay</button><button id="b-wire" aria-pressed="false">Wireframe</button><button id="b-spin" aria-pressed="true">Spin</button></div>
  </div>
  <div class="facts" id="facts"></div>
</div>
<div class="flow" id="flow"></div>
<div class="notes" id="notes"></div>
<div id="steps"></div>
<section class="step" style="display:block"><h2>The models, in one place</h2>
<div class="models">
<div><b>Stable Diffusion XL 1.0</b><span>Text → picture. Paints images from a sentence by removing noise step by step. Steps 1–2.</span></div>
<div><b>SDXL VAE fp16-fix</b><span>Turns SDXL's small hidden image into real pixels, in half precision so it's fast. Step 2.</span></div>
<div><b>BiRefNet</b><span>Background remover. Gives each pixel a value from 0 (background) to 1 (object). Steps 3 and 6.</span></div>
<div><b>MV-Adapter (on SDXL)</b><span>One picture → 6 views. Told the exact camera for each view, so the views agree. Step 5.</span></div>
<div><b>Hunyuan3D-2mv</b><span>4 views → 3D shape. Reads the views with DINOv2, builds a 3D shape with a diffusion transformer, then marching cubes turns it into triangles. Step 8.</span></div>
<div><b>Our own code</b><span>Scoring, retries, brightness matching, the shape check and colour painting. Steps 3, 6, 7, 9, 10.</span></div>
</div></section>
</main>
<script>
{
const DATA = __DATA__;
const AZ = [0, 45, 90, 180, 270, 315];
const NAMES = {0: 'front', 45: '45°', 90: 'side 90°', 180: 'back', 270: 'side 270°', 315: '315°'};
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const fig = (src, cap, cls = '') => `<figure class="${cls}"><img loading="lazy" src="${esc(src)}" alt="${esc(cap)}"><figcaption>${esc(cap)}</figcaption></figure>`;
const f2 = x => Number(x).toFixed(2), f3 = x => Number(x).toFixed(3);

const STEPS = [
  {id: 'prompt', t: 'Write the prompt', b: a => [
    '<b>In:</b> your few words, e.g. “' + esc(a.subject) + '”',
    '<b>Done by:</b> a fixed template in our code',
    '<b>Out:</b> a long, careful prompt plus a list of things to avoid',
    '<b>Why:</b> SDXL loves busy scenes. The template asks for one object, centred, on white, with soft light, so it is easy to cut out later.'],
    p: a => `<div class="prompt">${esc(a.prompt)}</div>`},
  {id: 'sdxl', t: 'SDXL paints a few options', b: a => [
    '<b>In:</b> the prompt + a seed number (each seed gives a different picture)',
    '<b>Model:</b> Stable Diffusion XL 1.0, 30 denoising steps, 1024×1024',
    `<b>Out:</b> ${a.cands.length} candidate pictures`,
    '<b>Why several:</b> some come out with extra objects or cut off. Making a few and picking the best is cheap (about 6 s each).'],
    p: a => `<div class="grid">${a.cands.map(c => fig(c.img, 'seed ' + c.seed)).join('')}</div>`},
  {id: 'pick', t: 'Cut out and pick the best', b: a => [
    '<b>In:</b> each candidate picture',
    '<b>Model:</b> BiRefNet makes a mask: which pixels are the object',
    '<b>Out:</b> cut-outs (checkerboard = see-through) and a score for each',
    '<b>Score checks:</b> one piece only, not touching the edge, not too small or big, clean edges. The highest score wins (pink outline).'],
    p: a => `<div class="grid">${a.cands.map(c => fig(c.cut, `${c.score >= 0 ? '+' : ''}${f2(c.score)} · ${c.reason}`, 'chk' + (c.chosen ? ' on' : ''))).join('')}</div>`},
  {id: 'prep', t: 'Get the picture ready for MV-Adapter', b: a => [
    '<b>In:</b> the winning cut-out',
    '<b>Done by:</b> our code',
    '<b>Out:</b> the object centred on grey, filling 70% of a 768×768 square',
    '<b>Why 70%:</b> at 80–90%, the 45° views came out cut off at the edges. 70% left room in every test.'],
    p: a => `<div class="grid c3">${fig(a.mvin, 'what MV-Adapter receives')}</div>`},
  {id: 'mv', t: 'MV-Adapter draws 6 views', b: a => [
    '<b>In:</b> the prepared picture, the prompt, and 6 camera positions around the object',
    '<b>Model:</b> MV-Adapter on SDXL, 50 steps. Each camera is given as a “ray map”: for every pixel, the direction a light ray travels.',
    '<b>Out:</b> 6 pictures of the same object from 0°, 45°, 90°, 180°, 270°, 315°',
    `<b>This run:</b> ${a.attempts === 1 ? 'passed on the first try' : `needed ${a.attempts} tries (a failed try is redone with a new seed)`}`],
    p: a => `<div class="grid">${a.raw.map((s, i) => fig(s, NAMES[AZ[i]])).join('')}</div>`},
  {id: 'check', t: 'Cut out the views and check they agree', b: a => [
    '<b>Model:</b> BiRefNet again, on each view',
    `<b>Same height in every view?</b> tallest ÷ shortest = ${f3(a.height_ratio)} (pass if ≤ 1.10)`,
    `<b>Front matches back, left matches right?</b> mirrored outlines overlap ${Object.values(a.mirror).map(f3).join(' and ')} (pass if ≥ 0.80)`,
    '<b>Same colours?</b> compared with the reference in a colour space that matches human eyes (CIELAB)'],
    p: a => `<div class="grid">${a.cut.map((s, i) => fig(s, NAMES[AZ[i]], 'chk')).join('')}</div>`},
  {id: 'light', t: 'Even out the brightness', b: a => [
    '<b>In:</b> the 6 cut-outs',
    '<b>Done by:</b> our code. Each view gets one brightness gain, so its middle brightness matches the reference.',
    '<b>Out:</b> 6 views with matching brightness',
    '<b>Why:</b> MV-Adapter bakes in light from one side. Without this, one side of the 3D model would look darker.'],
    p: a => `<div class="grid">${a.norm.map((s, i) => fig(s, NAMES[AZ[i]], 'chk')).join('')}</div>`},
  {id: 'shape', t: 'Hunyuan3D-2mv builds the 3D shape', b: a => [
    `<b>In:</b> 4 views: front (0°), left (${a.left}°), back (180°), right (${a.left === 90 ? 270 : 90}°)`,
    '<b>Model:</b> Hunyuan3D-2mv. It turns the views into features, generates a 3D shape code, then samples a grid of points to find the surface (marching cubes).',
    `<b>Out:</b> a mesh of ${a.faces.toLocaleString()} triangles${a.watertight ? ', closed with no holes' : ''}`,
    `<b>Cost:</b> ${a.t_shape} s on the GPU, peak ${f2(a.vram_shape)} GB of video memory`,
    '<b>Clay render:</b> plain grey, so you see only the shape'],
    p: a => `<div class="grid">${a.clay.map((s, i) => fig(s, NAMES[AZ[i]])).join('')}</div>`},
  {id: 'sil', t: 'Check the shape against the views', b: a => [
    '<b>How:</b> draw the mesh outline from each camera and lay it over the view’s cut-out',
    '<b>Score:</b> overlap ÷ total area (IoU). 1.0 = a perfect match.',
    `<b>Honest test:</b> the 45° and 315° views (dashed) were never shown to Hunyuan. They score ${f3(a.held_out)}.`,
    '<b>Lined up by height:</b> an object is the same height from every side, so both outlines are scaled to the same height first'],
    p: a => `<div class="legend"><span><i style="background:#46c86e"></i>both agree</span><span><i style="background:#e64646"></i>only in the picture</span><span><i style="background:#508cff"></i>only in the mesh</span></div>
      <div class="grid">${a.sil.map((s, i) => fig(s, `${NAMES[AZ[i]]} · ${f3(a.iou[i])}`, (AZ[i] === 45 || AZ[i] === 315) ? 'ho' : '')).join('')}</div>`},
  {id: 'paint', t: 'Paint the colours back on', b: a => [
    '<b>In:</b> the mesh + all 6 brightness-matched views',
    '<b>Done by:</b> our code. Each triangle looks at the views that can see it, and takes most of its colour from the view facing it most directly.',
    `<b>Out:</b> a coloured mesh (.glb). ${Math.round(a.seen * 100)}% of triangles were seen by a view; hidden ones copy their neighbours.`,
    '<b>Limit:</b> shine and shadows from the pictures get painted on too. Real game textures come in the next phase.'],
    p: a => `<div class="grid">${a.color.map((s, i) => fig(s, NAMES[AZ[i]])).join('')}</div>`},
];

let cur = DATA[0];
const $ = id => document.getElementById(id);
$('pick').innerHTML = DATA.map((a, i) => `<button data-i="${i}" aria-pressed="${i === 0}">${esc(a.name)}</button>`).join('');
$('flow').innerHTML = STEPS.map((s, i) => `<a href="#${s.id}">${i + 1}. ${esc(s.t)}</a>`).join('');

function render() {
  const a = cur;
  $('facts').innerHTML = [
    ['hi', `${Math.round(a.seconds / 60 * 10) / 10} min`, 'total time, sentence to 3D model'],
    ['', f3(a.held_out), 'shape match on views it never saw (1.0 = perfect)'],
    ['', a.faces.toLocaleString(), 'triangles in the mesh'],
    ['', `${a.attempts}`, a.attempts === 1 ? 'try for 6 good views' : 'tries for 6 good views'],
  ].map(([c, b, s]) => `<div><b class="${c}">${esc(b)}</b><span>${esc(s)}</span></div>`).join('');
  $('notes').innerHTML = `<h2>What I notice in this one</h2><ul>${a.notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul>`;
  $('steps').innerHTML = STEPS.map((s, i) => `<section class="step" id="${s.id}"><div><div class="num">${i + 1}</div><h2>${esc(s.t)}</h2><ul>${s.b(a).map(x => `<li>${x}</li>`).join('')}</ul></div><div>${s.p(a)}</div></section>`).join('');
  document.querySelectorAll('#pick button').forEach(b => b.setAttribute('aria-pressed', DATA[b.dataset.i] === a));
  window.asset = a;
  if (window.showMesh) window.showMesh(a);
}
$('pick').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { cur = DATA[b.dataset.i]; render(); } });

render();
}
</script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/loaders/GLTFLoader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/controls/OrbitControls.js"></script>
<script>
if (!window.THREE || !THREE.GLTFLoader || !THREE.OrbitControls) {
  document.getElementById('status').textContent = 'The 3D library did not load. Reload the page to try again.';
} else {
// 3D viewer (separate script, so the steps above show even if the 3D library is slow or blocked)
const $ = id => document.getElementById(id);
const box = $('viewer'), status = $('status');
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputEncoding = THREE.sRGBEncoding;
box.prepend(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
cam.position.set(0, 0.5, 5.4);
const ctl = new THREE.OrbitControls(cam, renderer.domElement);
ctl.enableDamping = true;
ctl.autoRotate = !matchMedia('(prefers-reduced-motion: reduce)').matches;
ctl.autoRotateSpeed = 1.5;
scene.add(new THREE.HemisphereLight(0xffffff, 0x2a1a30, 0.95));
const key = new THREE.DirectionalLight(0xffffff, 0.75); key.position.set(2, 3, 4); scene.add(key);
const rim = new THREE.DirectionalLight(0xff8fa3, 0.45); rim.position.set(-3, 2, -3); scene.add(rim);
const clay = new THREE.MeshStandardMaterial({color: 0x77707e, roughness: 0.75});
const cache = {};
let root = null, mode = 'col', wire = false;
function size() { const w = box.clientWidth, h = box.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
const ro = new ResizeObserver(size); ro.observe(box); size();
function apply() {
  if (!root) return;
  root.traverse(o => { if (o.isMesh) { o.material = mode === 'clay' ? clay : o.userData.col; o.material.wireframe = wire; } });
}
function show(r) { if (root) scene.remove(root); root = r; scene.add(r); apply(); status.style.display = 'none'; }
// Our GLBs carry no normals (unlit = black) and store sRGB bytes, while three.js expects linear colours.
function prepare(g) {
  if (!g.attributes.normal) g.computeVertexNormals();
  const c = g.attributes.color, out = new Float32Array(c.count * 3), k = c.array instanceof Uint8Array ? 1 / 255 : 1;
  const lin = v => v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  for (let i = 0; i < c.count; i++) for (let j = 0; j < 3; j++) out[i * 3 + j] = lin(c.array[i * c.itemSize + j] * k);
  g.setAttribute('color', new THREE.BufferAttribute(out, 3));
}
function load(a) {
  if (cache[a.key]) return show(cache[a.key]);
  status.style.display = 'grid'; status.textContent = 'Loading 3D model…';
  fetch(a.mesh).then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }).then(j => {
    const bytes = Uint8Array.from(atob(j.glb), c => c.charCodeAt(0));
    return new Promise((ok, bad) => new THREE.GLTFLoader().parse(bytes.buffer, '', ok, bad));
  }).then(g => {
    const r = g.scene;
    const bb = new THREE.Box3().setFromObject(r), c = bb.getCenter(new THREE.Vector3()), s = bb.getSize(new THREE.Vector3());
    r.position.sub(c.multiplyScalar(2 / Math.max(s.x, s.y, s.z))); r.scale.setScalar(2 / Math.max(s.x, s.y, s.z));
    r.traverse(o => { if (o.isMesh) { prepare(o.geometry); o.userData.col = new THREE.MeshStandardMaterial({vertexColors: true, roughness: 0.6, metalness: 0.05}); } });
    cache[a.key] = r;
    if (window.asset === a) show(r);
  }).catch(e => { console.error('mesh load failed', e); if (window.asset === a) status.textContent = 'Could not load the 3D model.'; });
}
const tog = (id, on) => $(id).setAttribute('aria-pressed', on);
$('b-col').onclick = () => { mode = 'col'; tog('b-col', true); tog('b-clay', false); apply(); };
$('b-clay').onclick = () => { mode = 'clay'; tog('b-col', false); tog('b-clay', true); apply(); };
$('b-wire').onclick = () => { wire = !wire; tog('b-wire', wire); apply(); };
$('b-spin').onclick = () => { ctl.autoRotate = !ctl.autoRotate; tog('b-spin', ctl.autoRotate); };
tog('b-spin', ctl.autoRotate);
(function loop() { requestAnimationFrame(loop); ctl.update(); renderer.render(scene, cam); })();
window.showMesh = load;
load(window.asset);
}
</script></body></html>"""

if __name__ == "__main__":
    main()
