"""Visual progress page for Phase 3 (engine-ready assets): a 3D viewer with LODs and collision, the steps in
pictures, before/after fixes, and the numbers from each asset's metadata.

    python -X utf8 tools/build_phase3_page.py <site_dir> <page.json>

page.json: {"assets": [{"key", "name", "from", "game": dir, "before": img, "after": img}],
            "steps": [{"title", "img", "bullets": []}], "fixes": [{"title", "before", "after", "note"}],
            "limits": [], "next": []}
Writes <site_dir>/index.html, images under img/ and meshes under a/<key>/ (GLBs wrapped as base64 JSON,
because the artifact host serves .json but not .glb). Publish the folder with publish_files.
"""

import base64
import html
import json
import shutil
import sys
from pathlib import Path

from PIL import Image


def pic(src, site, name, width=900):
    im = Image.open(src)
    im.thumbnail((width, width * 2))
    dst = site / "img" / f"{name}.webp"
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "WEBP", quality=84)
    return dst.relative_to(site).as_posix()


def wrap(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"glb": base64.b64encode(Path(src).read_bytes()).decode()}))


def main():
    site, page = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    site.mkdir(parents=True, exist_ok=True)
    for old in site.iterdir():  # empty it, keep the folder (a local preview server may be serving it)
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    assets = []
    for a in page["assets"]:
        g = Path(a["game"])
        meta = json.loads(next(g.glob("*.json")).read_text())
        for i, L in enumerate(meta["lods"]):
            wrap(g / L["file"], site / "a" / a["key"] / f"lod{i}.json")
        wrap(g / meta["collision"]["file"], site / "a" / a["key"] / "collision.json")
        assets.append({"key": a["key"], "name": a["name"], "from": a["from"], "size": meta["size_m"], "kind": meta["kind"],
                       "height_source": meta["height_source"], "lods": meta["lods"], "collision": meta["collision"],
                       "checks": meta["checks"], "seconds": meta["seconds"],
                       "before": pic(a["before"], site, f"{a['key']}_before", 520),
                       "after": pic(a["after"], site, f"{a['key']}_after", 520)})
    steps = [{**s, "img": pic(s["img"], site, f"step{i}", 1000)} for i, s in enumerate(page["steps"])]
    fixes = [{**f, "before": pic(f["before"], site, f"fix{i}_b", 640), "after": pic(f["after"], site, f"fix{i}_a", 640)}
             for i, f in enumerate(page["fixes"])]
    data = json.dumps({"assets": assets}).replace("</", "<\\/")
    e = html.escape
    step_html = "".join(
        f'<li><figure><img src="{s["img"]}" alt=""></figure><div><h3><span>{i + 1}</span>{e(s["title"])}</h3>'
        f'<ul>{"".join(f"<li>{e(b)}</li>" for b in s["bullets"])}</ul></div></li>' for i, s in enumerate(steps))
    fix_html = "".join(
        f'<article><h3>{e(f["title"])}</h3><div class="pair"><figure><img src="{f["before"]}" alt="Before">'
        f'<figcaption>Before</figcaption></figure><figure><img src="{f["after"]}" alt="After">'
        f'<figcaption>After</figcaption></figure></div><p>{e(f["note"])}</p></article>' for f in fixes)
    prop_html = "".join(
        f'<article><h3>{e(a["name"])}</h3><div class="pair"><figure><img src="{a["before"]}" alt="Before">'
        f'<figcaption>Colour on points</figcaption></figure><figure><img src="{a["after"]}" alt="After">'
        f'<figcaption>Real texture</figcaption></figure></div></article>' for a in assets if a["from"].startswith("prompt"))

    def row(a):
        L, c = a["lods"], a["collision"]
        ok = sum(x["ok"] for x in a["checks"])
        return (f'<tr><td class="name">{e(a["name"])}</td><td>{" / ".join(f"{x["triangles"]:,}" for x in L)}</td>'
                f'<td>{L[0]["texture"]} px</td><td>{round(L[0]["texel_density_px_per_m"])}</td>'
                f'<td>{" × ".join(f"{s:.2f}" for s in a["size"])}</td><td>{c["hulls"]}, {c["fill"]:.0%} / {c["extra"]:.0%}</td>'
                f'<td class="{"good" if ok == len(a["checks"]) else "warn"}">{ok} of {len(a["checks"])}</td></tr>')
    table = "".join(row(a) for a in assets)
    lim = "".join(f"<li>{e(x)}</li>" for x in page["limits"])
    nxt = "".join(f"<li>{e(x)}</li>" for x in page["next"])
    (site / "index.html").write_text(TEMPLATE.replace("{{STEPS}}", step_html).replace("{{FIXES}}", fix_html)
                                     .replace("{{PROPS}}", prop_html).replace("{{TABLE}}", table).replace("{{LIMITS}}", lim)
                                     .replace("{{NEXT}}", nxt).replace("{{DATA}}", data), encoding="utf-8")
    print(f"{len(assets)} assets, {sum(f.stat().st_size for f in site.rglob('*') if f.is_file()) / 1e6:.1f} MB")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 3: engine-ready models</title>
<meta name="claude:search" content="A progress report for a text and photo to 3D game asset generator. A 3D viewer shows each model at three levels of detail with its collision hulls, followed by the pipeline steps in pictures, before and after fixes, and a table of triangle counts, sizes and engine checks. Dark studio look with an amber accent.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:dark;--bg:#262626;--panel:#1b1b1b;--raised:#303030;--line:#3a3a3a;--ink:#f1f0ee;--soft:#b5b3af;--lamp:#f0cb5d;--good:#8fc98f;--warn:#f09a78}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Instrument Sans","Segoe UI",system-ui,sans-serif;overflow-x:clip;-webkit-font-smoothing:antialiased}
h1,h2,h3,p,ul,ol,figure{margin:0;padding:0}ul,ol{list-style:none}
.scroll{overflow-x:auto}html{scroll-padding-top:24px}
main{max-width:1240px;margin:0 auto;padding:0 20px 80px}
header{padding:40px 0 22px;display:grid;gap:10px}
header p.kicker{color:var(--lamp);font-weight:600}
h1{font-size:clamp(32px,5vw,50px);line-height:1.05;font-weight:700;max-width:22ch}
header p.lede{color:var(--soft);max-width:68ch}
h2{font-size:28px;line-height:1.1;margin:64px 0 8px}
h2+p{color:var(--soft);max-width:68ch;margin-bottom:22px}
[data-theme=light]{--bg:#f3f2ef;--panel:#fff;--ink:#1d1c1a;--soft:#5d5b57}
h3{font-size:17px;font-weight:600}
button{font:inherit;color:inherit;border:0;background:none;cursor:pointer;padding:0}
:focus-visible{outline:2px solid var(--lamp);outline-offset:2px}
/* viewer */
.stage{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:12px;height:min(78vh,680px)}
.view{position:relative;background:radial-gradient(ellipse at 50% 40%,#363636,#1e1e1e 75%);border-radius:16px;overflow:hidden;min-height:420px}
.view canvas{display:block;width:100%;height:100%;position:absolute;inset:0}
#status{position:absolute;inset:0;display:grid;place-items:center;color:var(--soft);pointer-events:none}
.tools{position:absolute;left:12px;right:12px;bottom:12px;display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
.seg{display:flex;background:rgba(20,20,20,.82);border-radius:10px;padding:3px;backdrop-filter:blur(6px)}
.seg button{min-height:38px;padding:0 13px;border-radius:7px;color:var(--soft);font-size:14px}
.seg button[aria-pressed=true]{background:#4a4a4a;color:var(--ink)}
.seg button.on[aria-pressed=true]{background:var(--lamp);color:#201a08}
.picker{display:flex;flex-wrap:wrap;gap:6px;position:absolute;left:12px;top:12px;right:12px}
.picker button{min-height:38px;padding:0 13px;border-radius:9px;background:rgba(20,20,20,.82);color:var(--soft);font-size:14px}
.picker button[aria-pressed=true]{color:#201a08;background:var(--lamp)}
aside{background:var(--panel);border-radius:16px;padding:20px;display:grid;gap:18px;align-content:start;overflow-y:auto}
aside h3{font-size:22px}
aside .from{color:var(--soft);font-size:14px;margin-top:-12px}
dl{display:grid;gap:6px;margin:0}
dl div{display:flex;justify-content:space-between;gap:12px;font-size:14px;border-bottom:1px solid #2a2a2a;padding-bottom:6px}
dt{color:var(--soft)}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.big{display:flex;gap:18px}.big b{display:block;font-size:30px;line-height:1.1;font-variant-numeric:tabular-nums}.big span{color:var(--soft);font-size:13px}
.checks{display:grid;gap:6px;font-size:13px}
.checks li{display:grid;grid-template-columns:16px 1fr;gap:6px}
.checks li::before{content:"✓";color:var(--good);font-weight:700}
.checks li.bad::before{content:"✕";color:var(--warn)}
.checks span{color:var(--soft);display:block}
/* steps */
.steps{display:grid;gap:14px}
.steps>li{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:22px;align-items:center;background:var(--panel);border-radius:16px;padding:14px}
.steps figure{background:#141414;border-radius:12px;overflow:hidden}
.steps img{display:block;width:100%;height:auto;max-height:440px;object-fit:contain}
.steps h3{display:flex;gap:12px;align-items:center;margin-bottom:10px;font-size:20px}
.steps h3 span{flex:none;width:32px;height:32px;border-radius:50%;background:var(--lamp);color:#201a08;display:grid;place-items:center;font-size:15px}
.steps ul{display:grid;gap:6px;color:var(--soft)}
.steps ul li{padding-left:16px;position:relative}
.steps ul li::before{content:"";position:absolute;left:0;top:.7em;width:6px;height:6px;border-radius:50%;background:#6a6a6a}
/* pairs */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,380px),1fr));gap:14px}
.grid article{background:var(--panel);border-radius:16px;padding:16px;display:grid;gap:10px;align-content:start}
.grid p{color:var(--soft);font-size:15px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.pair figure{background:#141414;border-radius:10px;overflow:hidden;position:relative}
.pair img{display:block;width:100%;aspect-ratio:1/1;object-fit:contain}
.pair figcaption{position:absolute;left:8px;top:8px;font-size:13px;background:rgba(0,0,0,.6);padding:2px 8px;border-radius:6px}
.pair figure+figure figcaption{background:var(--lamp);color:#201a08}
/* table */
table{width:100%;border-collapse:collapse;font-size:15px;background:var(--panel);border-radius:16px;overflow:hidden}
th,td{padding:12px 14px;text-align:right;border-bottom:1px solid #2c2c2c;white-space:nowrap;font-variant-numeric:tabular-nums}
th{color:var(--soft);font-weight:500;font-size:13px}
th:first-child,td:first-child{text-align:left}
td.good{color:var(--good)}td.warn{color:var(--warn)}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.cols section{background:var(--panel);border-radius:16px;padding:20px}
.cols h2{margin:0 0 12px;font-size:22px}
.cols ul{display:grid;gap:8px;color:var(--soft)}
.cols li{padding-left:16px;position:relative}.cols li::before{content:"";position:absolute;left:0;top:.7em;width:6px;height:6px;border-radius:50%;background:var(--lamp)}
footer{color:var(--soft);font-size:13px;margin-top:40px}
@media(max-width:900px){.stage{grid-template-columns:1fr;height:auto}.view{height:62vh}.steps>li{grid-template-columns:1fr}.cols{grid-template-columns:1fr}}
@media(max-width:600px){table{font-size:13px}.scroll .name{position:sticky;inset-inline-start:0;background:var(--panel)}h2{font-size:24px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style></head><body><main>
<header>
<p class="kicker">Phase 3, part 2</p>
<h1>Every model now comes out ready for Unity and Unreal</h1>
<p class="lede">Real size in metres, three detail levels with their own textures, collision shapes and up to ten automatic checks. Pick a model, switch levels and turn on collision.</p>
</header>
<div class="stage">
  <div class="view" id="view">
    <div class="picker" id="picker" role="group" aria-label="Model"></div>
    <p id="status">Loading the 3D library…</p>
    <div class="tools">
      <div class="seg" id="lods" role="group" aria-label="Detail level"></div>
      <div class="seg" role="group" aria-label="Surface"><button id="b-col" aria-pressed="true">Colour</button><button id="b-clay" aria-pressed="false">Clay</button><button id="b-wire" aria-pressed="false">Wireframe</button></div>
      <div class="seg"><button id="b-hull" class="on" aria-pressed="false">Collision</button><button id="b-spin" aria-pressed="false">Turn</button></div>
    </div>
  </div>
  <aside id="facts" aria-live="polite"></aside>
</div>

<h2>What happens to every model</h2>
<p>The same steps run for photo models and prompt models. Shown here for the Suzuki Alto.</p>
<ol class="steps">{{STEPS}}</ol>

<h2>Fixes in this round</h2>
<p>Problems you spotted, or I found close up, and what each looks like now.</p>
<div class="grid">{{FIXES}}</div>

<h2>Prompt models got real textures</h2>
<p>Barrel, crate, potion and knight were coloured per point before. Now they get the same texture baking as the cars, using their six generated views as the "photos".</p>
<div class="grid">{{PROPS}}</div>

<h2>The numbers</h2>
<p>Straight from each asset's metadata file. Triangles for LOD0 / LOD1 / LOD2; collision is hull count, then how much of the shape they fill and how much they add outside it.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Triangles</th><th>Texture</th><th>px per m</th><th>Size (m)</th><th>Collision</th><th>Checks</th></tr></thead><tbody>{{TABLE}}</tbody></table></div>

<div class="cols" style="margin-top:64px">
<section><h2>Still not right</h2><ul>{{LIMITS}}</ul></section>
<section><h2>Next: Phase 4</h2><ul>{{NEXT}}</ul></section>
</div>
<footer>Made on one RTX 5080 (16 GB) on the home network. Hunyuan3D-2 is for non-commercial use only.</footer>
</main>
<script>window.DATA = {{DATA}};</script>
<script>
{
const D = window.DATA, $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let cur = D.assets[0], lod = 0;
window.pick = {cur: () => cur, lod: () => lod};
function facts() {
  const L = cur.lods[lod], c = cur.collision, ok = cur.checks.filter(x => x.ok).length;
  $('facts').innerHTML = `<h3>${esc(cur.name)}</h3><p class="from">${esc(cur.from)}</p>
    <div class="big"><div><b>${L.triangles.toLocaleString()}</b><span>triangles, LOD${lod}</span></div><div><b>${esc(cur.size[1].toFixed(2))} m</b><span>tall, ${esc(cur.height_source)}</span></div></div>
    <dl><div><dt>Texture</dt><dd>${L.texture} px</dd></div><div><dt>Texture detail</dt><dd>${Math.round(L.texel_density_px_per_m)} px per metre</dd></div>
    <div><dt>File</dt><dd>${L.mb.toFixed(1)} MB</dd></div><div><dt>Width × height × length</dt><dd>${cur.size.map(s => s.toFixed(2)).join(' × ')} m</dd></div>
    <div><dt>Collision</dt><dd>${c.hulls} hulls, fill ${Math.round(c.fill * 100)}%</dd></div><div><dt>Engine checks</dt><dd>${ok} of ${cur.checks.length} pass</dd></div></dl>
    <ul class="checks">${cur.checks.map(x => `<li class="${x.ok ? '' : 'bad'}"><div>${esc(x.name)}<span>${esc(x.detail)}</span></div></li>`).join('')}</ul>`;
}
function buttons() {
  $('picker').innerHTML = D.assets.map((a, i) => `<button data-i="${i}" aria-pressed="${a === cur}">${esc(a.name)}</button>`).join('');
  $('lods').innerHTML = cur.lods.map((_, i) => `<button data-l="${i}" aria-pressed="${i === lod}">LOD${i}</button>`).join('');
}
$('picker').onclick = e => { const b = e.target.closest('button'); if (!b) return; cur = D.assets[+b.dataset.i]; lod = 0; buttons(); facts(); window.show3d?.(); };
$('lods').onclick = e => { const b = e.target.closest('button'); if (!b) return; lod = +b.dataset.l; buttons(); facts(); window.show3d?.(); };
buttons(); facts();
}
</script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/loaders/GLTFLoader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/controls/OrbitControls.js"></script>
<script>
{
const $ = id => document.getElementById(id), box = $('view'), status = $('status');
if (!window.THREE || !THREE.GLTFLoader || !THREE.OrbitControls) { status.textContent = 'The 3D library did not load. Reload the page to try again.'; }
else {
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
box.prepend(renderer.domElement);
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
cam.position.set(4.4, 2.3, 5.8);
const ctl = new THREE.OrbitControls(cam, renderer.domElement);
ctl.enableDamping = true; ctl.target.set(0, 0.45, 0); ctl.autoRotateSpeed = 1.2; ctl.minDistance = 1.5; ctl.maxDistance = 12;
scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(3, 5, 4); scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.5); fill.position.set(-4, 2, 3); scene.add(fill);
const rim = new THREE.DirectionalLight(0xffffff, 0.8); rim.position.set(-2, 4, -5); scene.add(rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(2.4, 64), new THREE.MeshBasicMaterial({color: 0x000000, transparent: true, opacity: 0.22}));
floor.rotation.x = -Math.PI / 2; scene.add(floor);
const clay = new THREE.MeshStandardMaterial({color: 0xa9a7a3, roughness: 0.8});
const wireMat = new THREE.MeshBasicMaterial({color: 0x161616, wireframe: true, transparent: true, opacity: 0.55});
const hullFill = new THREE.MeshBasicMaterial({color: 0xf2b134, transparent: true, opacity: 0.16, depthWrite: false});
const hullLine = new THREE.LineBasicMaterial({color: 0xf2b134});
const cache = {};
let model = null, hulls = null, mode = 'col', wire = false, showHull = false, want = '';
function size() { const w = box.clientWidth, h = box.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
const ro = new ResizeObserver(size); ro.observe(box); size();
const fetchGlb = url => cache[url] ||= fetch(url).then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
  .then(j => new Promise((ok, bad) => new THREE.GLTFLoader().parse(Uint8Array.from(atob(j.glb), c => c.charCodeAt(0)).buffer, '', g => ok(g.scene), bad)));
// files are in metres with the pivot at the bottom centre: scale so the longest side is 2 units
const fit = (o, a) => { const s = 2 / Math.max(...a.size); o.scale.setScalar(s); return o; };
function apply() {
  if (!model) return;
  model.traverse(o => {
    if (!o.isMesh) return;
    o.userData.col ||= o.material;
    o.material = mode === 'clay' ? clay : o.userData.col;
    if (o.userData.wire) o.userData.wire.visible = wire;
    else if (wire) { const w = new THREE.Mesh(o.geometry, wireMat); o.add(w); o.userData.wire = w; }
  });
  if (hulls) hulls.visible = showHull;
}
async function show() {
  const a = window.pick.cur(), l = window.pick.lod(), tag = a.key + l;
  want = tag; status.style.display = 'grid'; status.textContent = 'Loading model…';
  try {
    const m = await fetchGlb(`a/${a.key}/lod${l}.json`);
    if (want !== tag) return;
    if (model) scene.remove(model);
    model = fit(m, a); scene.add(model);
    if (hulls) scene.remove(hulls);
    hulls = null;
    const h = await fetchGlb(`a/${a.key}/collision.json`);
    if (want !== tag) return;
    if (!h.userData.ready) {
      const parts = [];
      h.traverse(o => { if (o.isMesh) parts.push(o); });
      parts.forEach(o => { o.material = hullFill; o.renderOrder = 2; o.add(new THREE.LineSegments(new THREE.EdgesGeometry(o.geometry, 20), hullLine)); });
      h.userData.ready = true;
    }
    hulls = fit(h, a); scene.add(hulls);
    const s = 2 / Math.max(...a.size); ctl.target.set(0, a.size[1] * s * 0.5, 0);
    apply(); status.style.display = 'none';
  } catch (e) { console.error(e); if (want === tag) status.textContent = 'Could not load the 3D model.'; }
}
const tog = (id, on) => $(id).setAttribute('aria-pressed', on);
$('b-col').onclick = () => { mode = 'col'; tog('b-col', true); tog('b-clay', false); apply(); };
$('b-clay').onclick = () => { mode = 'clay'; tog('b-col', false); tog('b-clay', true); apply(); };
$('b-wire').onclick = () => { wire = !wire; tog('b-wire', wire); apply(); };
$('b-hull').onclick = () => { showHull = !showHull; tog('b-hull', showHull); apply(); };
$('b-spin').onclick = () => { ctl.autoRotate = !ctl.autoRotate; tog('b-spin', ctl.autoRotate); };
(function loop() { requestAnimationFrame(loop); ctl.update(); renderer.render(scene, cam); })();
window.show3d = show; show();
}
}
</script></body></html>"""

if __name__ == "__main__":
    main()
