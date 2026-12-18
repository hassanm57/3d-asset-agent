"""Build a visual page for one gen_shape run: interactive 3D viewer + every intermediate image.

    python -X utf8 tools/build_shape_report.py <run_dir> <site_dir> "<title>" [notes.json]

Writes <site_dir>/index.html plus <site_dir>/mesh.glb (loaded by the page with fetch, so the
page stays small). notes.json: {"headline": str, "notes": [str, ...]} written after looking.
"""

import base64
import html
import io
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

AZ = [0, 45, 90, 180, 270, 315]


def data_uri(path: Path, size: int = 360) -> str:
    im = Image.open(path)
    im.thumbnail((size, size))
    buf = io.BytesIO()
    if im.mode == "RGBA":
        im.save(buf, "WEBP", quality=88)
        mime = "image/webp"
    else:
        im.convert("RGB").save(buf, "JPEG", quality=86)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def figs(items) -> str:
    return "".join(
        f'<figure class="{cls}"><img src="{src}" alt="{html.escape(cap)}"><figcaption>{cap}</figcaption></figure>'
        for src, cap, cls in items)


def main() -> None:
    run, site, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    notes = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")) if len(sys.argv) > 4 else {}
    shape = run / "shape"
    rep = json.loads((shape / "shape_report.json").read_text(encoding="utf-8"))
    vrep = json.loads((run / "report.json").read_text(encoding="utf-8"))
    site.mkdir(parents=True, exist_ok=True)
    shutil.copy(shape / "mesh_color.glb", site / "mesh.glb")

    cal = rep["calibration"]
    left = rep["chosen_left_az"]
    right = 270 if left == 90 else 90
    views = run / ("views_norm" if (run / "views_norm").exists() else "views")
    given = {0: "front", left: "left", 180: "back", right: "right"}

    inputs = figs([(data_uri(views / f"view_{a:03d}.png"), f'{given[a]} = our {a}°', "chk") for a in (0, left, 180, right)])
    held = figs([(data_uri(views / f"view_{a:03d}.png"), f"{a}° (not given)", "chk dim") for a in (45, 315)])
    sil = figs([(data_uri(shape / "silhouette" / f"az_{a:03d}.png"),
                 f"{a}°  IoU {cal['iou'][str(a)]:.3f}" + ("  held-out" if a in (45, 315) else ""),
                 "held" if a in (45, 315) else "") for a in AZ])
    clay = figs([(data_uri(shape / "clay" / f"az_{a:03d}.png"), f"{a}°", "") for a in AZ])
    color = figs([(data_uri(shape / "color" / f"az_{a:03d}.png"), f"{a}°", "") for a in AZ])
    ref = data_uri(run / "reference_rgba.png")

    trials = "".join(
        f'<div class="bar"><span>"left" = our {t["left_az"]}°</span>'
        f'<i style="width:{t["calibration"]["mean_iou"] * 100:.1f}%"></i>'
        f'<b>{t["calibration"]["mean_iou"]:.3f}</b>{" ✓ kept" if t["left_az"] == left else ""}</div>'
        for t in rep["mapping_trials"])
    tm = rep["timings"]
    timing_rows = "".join(
        f'<tr><td>{html.escape(k)}</td><td>{v["seconds"]:.1f} s</td><td>{v.get("peak_vram_gib", 0):.2f} GiB</td></tr>'
        for k, v in tm.items())
    chosen = next(t for t in rep["mapping_trials"] if t["left_az"] == left)
    note_html = "".join(f"<li>{n}</li>" for n in notes.get("notes", []))
    headline = notes.get("headline", title)

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="claude:search" content="A visual report of one text-to-3D run: an orbitable 3D viewer of the generated mesh, the four input views, silhouette checks against six camera angles, and clay and colour renders. Dark page with a large interactive model at the top.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;600&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:dark;--bg:#1a0f1f;--ink:#f4eef6;--mut:#b5a6c2;--rose:#ff8fa3;--dusk:#8f7aa8;--line:#33233b}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}}
main{{max-width:1240px;margin:0 auto;padding:0 20px 80px}}
h1{{font:300 clamp(32px,5vw,52px)/1.05 "Inter Tight",sans-serif;margin:28px 0 8px}}
h2{{font:600 24px/1.2 "Inter Tight",sans-serif;margin:56px 0 6px}}
p.lead,section>p{{color:var(--mut);max-width:70ch;margin:0 0 18px}}
#viewer{{position:relative;height:min(68vh,640px);border-radius:14px;overflow:hidden;background:radial-gradient(circle at 50% 40%,#2c1d33,#120a16)}}
#viewer canvas{{display:block;width:100%;height:100%}}
#hud{{position:absolute;left:14px;bottom:14px;display:flex;gap:8px;flex-wrap:wrap}}
#hud button{{font:600 14px Inter,sans-serif;min-height:44px;padding:0 16px;border-radius:22px;border:1px solid var(--dusk);background:#1a0f1fcc;color:var(--ink);cursor:pointer}}
#hud button[aria-pressed=true]{{background:var(--rose);color:#1a0f1f;border-color:var(--rose)}}
#hud button:focus-visible{{outline:2px solid #fff;outline-offset:2px}}
#status{{position:absolute;inset:0;display:grid;place-items:center;color:var(--mut)}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin:22px 0}}
.stats div{{border-top:1px solid var(--line);padding-top:10px}}
.stats b{{display:block;font:300 34px/1.1 "Inter Tight",sans-serif;color:var(--ink)}}
.stats b.hi{{color:var(--rose)}}
.stats span{{color:var(--mut);font-size:14px}}
.row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}
figure{{margin:0}}
figure img{{width:100%;aspect-ratio:1;object-fit:contain;border-radius:10px;background:#120a16;display:block}}
figure.chk img{{background:repeating-conic-gradient(#2a1d30 0 25%,#21162a 0 50%) 0 0/20px 20px}}
figure.dim img{{opacity:.55}}
figure.held img{{outline:2px solid var(--rose);outline-offset:-2px}}
figcaption{{font-size:14px;color:var(--mut);margin-top:6px}}
.flow{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:14px 0 4px;color:var(--mut);font-size:15px}}
.flow b{{color:var(--ink);font-weight:600;background:#2a1d30;border-radius:8px;padding:6px 10px}}
.bar{{display:grid;grid-template-columns:150px 1fr 60px auto;gap:10px;align-items:center;margin:8px 0}}
.bar i{{display:block;height:14px;border-radius:7px;background:var(--rose)}}
.bar span,.bar b{{font-size:15px}}
.legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;color:var(--mut);margin-bottom:12px}}
.legend i{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}}
ul.notes li{{margin:8px 0;max-width:80ch}}
table{{border-collapse:collapse;font-size:15px}}td{{padding:6px 18px 6px 0;border-bottom:1px solid var(--line)}}
.scroll{{overflow-x:auto}}
@media(max-width:600px){{.bar{{grid-template-columns:110px 1fr 50px}}}}
</style></head><body><main>
<h1>{html.escape(headline)}</h1>
<p class="lead">{html.escape(vrep.get("subject", ""))}</p>
<div id="viewer"><div id="status">Loading 3D model…</div>
<div id="hud"><button id="b-color" aria-pressed="true">Colour</button><button id="b-clay" aria-pressed="false">Clay</button><button id="b-wire" aria-pressed="false">Wireframe</button><button id="b-spin" aria-pressed="true">Auto-rotate</button></div></div>
<div class="stats">
<div><b class="hi">{cal["held_out_iou"]:.3f}</b><span>held-out silhouette IoU (45°, 315°)</span></div>
<div><b>{cal["mean_iou"]:.3f}</b><span>mean IoU, all 6 views</span></div>
<div><b>{chosen["faces"]:,}</b><span>triangles · {"watertight" if chosen["watertight"] else "not watertight"}</span></div>
<div><b>{rep["faces_seen_frac"] * 100:.0f}%</b><span>faces coloured directly from a view</span></div>
</div>
<div class="flow"><b>4 views</b>→<b>Hunyuan3D-2mv</b>→<b>marching cubes</b>→<b>clean + cap faces</b>→<b>silhouette check</b>→<b>colour projection</b>→<b>GLB</b></div>

<section><h2>What I see</h2><ul class="notes">{note_html}</ul></section>

<section><h2>1 · What went in</h2>
<p>Hunyuan3D-2mv takes up to four cut-out views. It was given the four below. The two faded ones (45°, 315°) were held back so they can test the mesh honestly.</p>
<div class="row"><figure class="chk"><img src="{ref}" alt="reference"><figcaption>SDXL reference</figcaption></figure>{inputs}{held}</div></section>

<section><h2>2 · Which side is "left"?</h2>
<p>Hunyuan calls "left" the front turned clockwise by 90°. Rather than guess which of our views that is, both were tried and the mesh whose outline matched all six views best was kept.</p>
{trials}</section>

<section><h2>3 · Does the mesh's outline match the views?</h2>
<p>Each tile overlays the mesh's rendered outline on the view's mask, both scaled to the same height. Outlined tiles are held-out angles the model never saw.</p>
<div class="legend"><span><i style="background:#46c86e"></i>both agree</span><span><i style="background:#e64646"></i>only in the image (mesh is missing it)</span><span><i style="background:#508cff"></i>only in the mesh (extra geometry)</span></div>
<div class="row">{sil}</div></section>

<section><h2>4 · Shape only (clay render)</h2>
<p>The raw geometry with flat grey material, same six angles. This is what the 3D model actually understood.</p>
<div class="row">{clay}</div></section>

<section><h2>5 · Colour projected back from the views</h2>
<p>Each triangle takes its colour from the views that see it, weighted toward the one facing it most directly. Hidden triangles borrow from their neighbours. Stored as vertex colours for now; UV textures come in the game-asset phase.</p>
<div class="row">{color}</div></section>

<section><h2>Time and memory</h2><div class="scroll"><table><tr><td>stage</td><td>time</td><td>peak VRAM</td></tr>{timing_rows}</table></div></section>
</main>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/loaders/GLTFLoader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/controls/OrbitControls.js"></script>
<script>
{{
const box = document.getElementById('viewer'), status = document.getElementById('status');
const renderer = new THREE.WebGLRenderer({{antialias: true, alpha: true}});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputEncoding = THREE.sRGBEncoding;
box.prepend(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
cam.position.set(0, 0.3, 4.2);
const ctl = new THREE.OrbitControls(cam, renderer.domElement);
ctl.enableDamping = true;
ctl.autoRotate = !matchMedia('(prefers-reduced-motion: reduce)').matches;
ctl.autoRotateSpeed = 1.6;
scene.add(new THREE.HemisphereLight(0xffffff, 0x302030, 0.9));
const key = new THREE.DirectionalLight(0xffffff, 0.8); key.position.set(2, 3, 4); scene.add(key);
const rim = new THREE.DirectionalLight(0xff8fa3, 0.5); rim.position.set(-3, 2, -3); scene.add(rim);
let colourMats = [], clayMat = new THREE.MeshStandardMaterial({{color: 0xbdb6c4, roughness: 0.7}}), meshes = [];
function size() {{ const w = box.clientWidth, h = box.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }}
const ro = new ResizeObserver(size); ro.observe(box); size();
new THREE.GLTFLoader().load('mesh.glb', g => {{
  const root = g.scene;
  const bb = new THREE.Box3().setFromObject(root), c = bb.getCenter(new THREE.Vector3()), s = bb.getSize(new THREE.Vector3());
  root.position.sub(c); root.scale.setScalar(2 / Math.max(s.x, s.y, s.z));
  root.traverse(o => {{ if (o.isMesh) {{
    const m = new THREE.MeshStandardMaterial({{vertexColors: true, roughness: 0.6, metalness: 0.1}});
    o.material = m; colourMats.push(m); meshes.push(o);
  }} }});
  scene.add(root); status.remove();
}}, e => {{ if (e.total) status.textContent = 'Loading 3D model… ' + Math.round(e.loaded / e.total * 100) + '%'; else status.textContent = 'Loading 3D model… ' + (e.loaded / 1048576).toFixed(1) + ' MB'; }},
   () => {{ status.textContent = 'Could not load the 3D model.'; }});
const btn = id => document.getElementById(id);
function mode(m) {{
  meshes.forEach((o, i) => {{ o.material = m === 'clay' ? clayMat : colourMats[i]; }});
  btn('b-color').setAttribute('aria-pressed', m === 'color'); btn('b-clay').setAttribute('aria-pressed', m === 'clay');
}}
btn('b-color').onclick = () => mode('color');
btn('b-clay').onclick = () => mode('clay');
btn('b-wire').onclick = e => {{ const on = e.currentTarget.getAttribute('aria-pressed') !== 'true';
  e.currentTarget.setAttribute('aria-pressed', on); [...colourMats, clayMat].forEach(m => m.wireframe = on); }};
btn('b-spin').onclick = e => {{ ctl.autoRotate = !ctl.autoRotate; e.currentTarget.setAttribute('aria-pressed', ctl.autoRotate); }};
btn('b-spin').setAttribute('aria-pressed', ctl.autoRotate);
(function loop() {{ requestAnimationFrame(loop); ctl.update(); renderer.render(scene, cam); }})();
}}
</script></body></html>"""
    (site / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {site / 'index.html'} ({len(page) / 1e6:.2f} MB) + mesh.glb ({(site / 'mesh.glb').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
