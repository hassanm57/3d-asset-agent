# GPU PC setup log

Changes made on the GPU PC (`ssh gpubox`). It runs native Windows 11, with no WSL or Docker by choice.

## 2026-12-14
- Enabled key-only SSH access from the dev PC (host alias `gpubox`, user `dell`).
- Hardware: RTX 5080 16 GB (Blackwell, `sm_120`), driver 610.88, ~3.5 TB free on C:.
- llama.cpp `llama-server` is installed via winget. VRAM use varies: 11.7 GB with a model loaded, 14.6 GiB free when it's not.
- Installed **uv 0.13.15** via winget (`astral-sh.uv`).
- Created a project environment at `C:\Users\dell\t3d\.venv` with **Python 3.12.16**, managed by uv. The system default Python 3.14 is untouched.
- Installed **torch 2.11.0+cu128** and **torchvision 0.26.0+cu128**.
- `worker/check_gpu.py` passed: CUDA available, sm_120, bf16 matmul runs at ~29 TFLOPS (no warm-up).

### Hello-world text-to-image (`worker/hello_t2i.py`, SDXL base 1.0, 1024², 30 steps)
| Run | Load | Generate | Peak VRAM | Result |
|---|---|---|---|---|
| v1: stock VAE, prompt says "game asset" | 257 s (first download) | 29.9 s | 10.49 GiB | Many barrels (sprite-sheet look) ❌ |
| v2: fp16-fix VAE, "single object" prompt + negatives, seed 42 | 35 s | **6.6 s** | **8.95 GiB** | One clean, centered barrel ✅ |
| v2, seed 7 | 13 s | 6.6 s | 8.95 GiB | Cropped, collage-like ❌ |

Lessons:
- The stock SDXL VAE gets upcast to fp32 for decoding, which cost ~20 s and ~1.5 GiB. The fp16-fix VAE removes that.
- The phrase "game asset" pushes SDXL toward sprite sheets. Asking for a product photo of a single object works better.
- Even with a good prompt, some seeds give unusable framings. The image stage should produce **several candidates and auto-filter** them, e.g. one connected foreground blob that doesn't touch the image border.

## 2026-12-16: Multi-view stage (`worker/gen_views.py`)
Pipeline: SDXL (4 candidates) → BiRefNet matte + score → MV-Adapter I2MV SDXL (6 views at 0/45/90/180/270/315°, 768²) → BiRefNet → QC → exposure matching.

Install on the GPU PC (no nvdiffrast/triton/open3d):
```bat
git clone https://github.com/huanngzh/MV-Adapter third_party\MV-Adapter   :: commit 4277e00
set "PYTHONUTF8=1"   :: its setup.py reads README with the Windows default codepage otherwise
uv pip install --python .venv\Scripts\python.exe --no-deps -e third_party\MV-Adapter
uv pip install --python .venv\Scripts\python.exe -r worker\requirements.txt
```
BiRefNet is pinned to revision `e2bf8e4` because it runs remote code.

### Speed and memory: multi-view generation step
| Change | Time | Peak alloc / reserved | Note |
|---|---|---|---|
| First run: fp32 weights downloaded and cast, all on GPU | 3080 s | 15.2 GiB / – | Spilled into system RAM (Windows sysmem fallback) |
| fp16 weights, text encoders kept on CPU | 335 s | 13.7 / 16.7 GiB | Still spilling |
| + `PYTORCH_CUDA_ALLOC_CONF` tuning | 841 s | 13.7 / 17.4 GiB | Worse, so reverted |
| **+ sequential CFG (UNet batch of 12 run as 2×6)** | **65 s** | 13.8 / 16.0 GiB | Output identical (mean pixel diff < 0.5/255) |

Pitfalls:
- `enable_model_cpu_offload()` breaks MV-Adapter. accelerate copies call kwargs, so its reference-feature cache dict stays empty, which raises a KeyError.
- `init_custom_adapter` creates fp32 layers after an fp16 load, so call `pipe.to(dtype)` afterwards.

### Quality (barrel, seed 42)
| Reference fill | Cropped views | Height ratio | Mirror IoU 0/180, 90/270 | Result |
|---|---|---|---|---|
| 0.9 | 315 | 1.05 | 0.991, 0.989 | FAIL |
| 0.8 | 45, 315 | 1.009 | 0.993, 0.986 | FAIL |
| **0.7** | none | 1.012 | 0.994, 0.989 | **PASS** (now the default) |

- MV-Adapter chooses its own output scale, and output size is not monotonic in reference fill.
- **Baked-in lighting:** per-view median CIELAB lightness ranged from −20 to +21 vs the reference, while chroma stayed within 5. One side comes out lit and the other in shadow. Exposure matching in linear light reduces this to within ±6.4 (`views_norm/`).
- **Known gap:** the stand design differs between the front/back views (thin trestle) and the side views (rocker cradle). Silhouette checks compare only opposite pairs, so they don't catch disagreement *between* pairs.

### Test A: 4 different prompts (retry on QC fail, up to 2 extra seeds)
| Prompt | Attempts | Height ratio | Mirror IoU | What we saw |
|---|---|---|---|---|
| sci-fi metal cargo crate | 3 (first 2 cropped) | 1.010 | 0.992 / 0.994 | Box shape consistent; **panel layout swaps between views** |
| fantasy steel longsword | 2 (first cropped) | 1.013 | 0.984 / 0.976 | SDXL added a crossed scabbard; the sword lies diagonally |
| glass potion bottle | 1 | 1.003 | 0.993 / 0.993 | Most consistent set; grey background baked into the glass |
| stylized knight, A-pose | 1 | 1.004 | 0.971 / 0.965 | Good front/back agreement; SDXL added a pedestal; arms not in A-pose |

Findings:
- **Reference camera angle matters most.** The SDXL prompt asks for a three-quarter view, but MV-Adapter assumes the reference is the 0° front view at eye level. Front-facing references (potion, knight) gave consistent views; three-quarter ones (crate, sword) were reinterpreted.
- The QC checks (silhouettes and average colour) pass sets where details sit in the wrong place.
- The visual report is built with `tools/build_report.py` and published as the "Multi-view test A" artifact.

### Reproduce
```bat
winget install --id astral-sh.uv -e
mkdir C:\Users\dell\t3d && cd /d C:\Users\dell\t3d
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe check_gpu.py
```

## 2026-12-18: Phase 2, multi-view images → 3D mesh (`worker/gen_shape.py`)

**Model:** Hunyuan3D-2mv (`tencent/Hunyuan3D-2mv`, `hunyuan3d-dit-v2-mv`, fp16). It takes front/left/back/right cut-outs, encodes them with DINOv2, runs a flow-matching DiT to produce shape latents, and extracts the mesh with marching cubes on an octree grid.
**Licence:** Tencent Hunyuan non-commercial / community licence, which excludes the EU, UK and South Korea. It's fine for learning, but swap the backend before any commercial use.

**Install (native Windows, no compiling):**
- Clone `Tencent/Hunyuan3D-2` (f8db630) into `third_party/`.
- Run `uv pip install pymeshlab pygltflib xatlas`.
- Install the package with `uv pip install --no-deps -e third_party\Hunyuan3D-2`.

**Problems hit and fixes:**
- **Hunyuan's DINOv2 weights don't load with transformers 5.27.** The newer transformers renamed the attention layers and split the SwiGLU `weights_in` into `gate_proj`/`up_proj`. `shape.py` remaps the keys at load time, using the same rules as transformers' own `conversion_mapping["Dinov2Model"]`.
- **An SSH drop killed a long run.** Jobs now start detached through WMI (`tools/gpujob.sh`) and log to `logs\<name>.log`.
- **"left" is our 90° view.** Hunyuan's "left" puts the camera at the object's own left, so the face points to image-left. This was checked against Hunyuan's example inputs. Silhouettes can't decide it, because the 90° and 270° outlines are mirror images (both mappings scored 0.8543).

**Shape check:**
- The mesh outline from each of our 6 cameras is compared with the view's mask (IoU).
- Outlines are lined up by height, which stays the same from every angle at elevation 0, plus the best sideways shift.
- The 45° and 315° views are never given to Hunyuan, so they act as a held-out test.
- The yaw search is limited to ±30° around the known direction. A full search flipped the nearly symmetric potion back to front.

**Colour:** each triangle takes its colour from the views that see it, weighted by cos⁴ of the angle to the camera. Triangles no view sees copy their neighbours. Colours are stored as vertex colours in a GLB.

| Asset | Mean IoU (6 views) | Held-out IoU (45/315) | Triangles seen by a view |
|---|---|---|---|
| Crate | 0.946 | 0.968 | 53% |
| Barrel | 0.898 | 0.939 | 74% |
| Potion | 0.897 | 0.840 | 86% |
| Knight | 0.860 | 0.819 | 66% |

**Time and memory:**
- Model load: about 30 s.
- Generation: about 74 s at 50 steps with octree resolution 380, peaking at 5.68 GiB VRAM.
- Cleanup (floaters, degenerate faces, cap at 150k faces): 15–60 s on the CPU.
- Colour and renders: about 15 s on the CPU.
- A full run from sentence to coloured mesh took 3.8–7.9 min (the crate was slowest: 3 multi-view attempts).

**Things seen:**
- Thin parts score lowest (the blade, the coat tips).
- Hunyuan cut the crate's grille as real holes.
- The barrel's two different stands were merged into one shape.
- Shine and baked lighting from the views get painted on as colour.

**Reproduce:** `tools/gpujob.sh start shape worker.gen_shape outputs\<run> [more runs]`. Use `--reuse` to re-measure saved meshes and `--left-az auto` to try both mappings.

## Models from real photos (2026-12-21)

- New path with no SDXL or MV-Adapter: `worker/gen_from_photos.py` (BiRefNet cut-outs -> Hunyuan3D-2mv), then
  `worker/paint_from_photos.py` (finds each photo's camera by outline matching, then projects colour; CPU only).
- `ShapeGen(low_vram=True)` keeps one part on the GPU at a time: peak 2.7-2.8 GiB instead of 5.7, about the same
  speed (70-78 s). It ran next to a llama-server holding about 11 GB.
- Test: Peugeot 2008 from 5 web photos (side, rear, three angled fronts); right side = mirrored left.
  Using the most frontal angled photo as "front" gave a real grille and bumper; leaving front out gave a flat panel.
  Without a front view Hunyuan turns the model 90 degrees, so the paint step now detects the facing.
  Outline match with the photos after camera fitting: 0.96-0.98.
- Limits: front wheels come out steered (as in the photo), fine text and wheel spokes are soft (vertex colours),
  reflections in the photos are baked into the paint.

## Phase 3b: engine-ready assets (2026-12-31)

- `worker/make_game_asset.py` turns a textured model into `<name>_LOD0/1/2.glb`, `<name>_collision.glb` (UCX_ hulls) and `<name>.json`.
- Size in metres, pivot at the bottom centre, +Y up, front +Z. Height is given or a typical estimate (the local LLM estimate is used when llama-server runs).
- LODs: each level is reduced from the dense mesh, re-unwrapped, colour copied from LOD0, normal map re-baked. Textures 4096/2048/1024 for cars.
- Collision: solid voxels (holes closed, flood from outside), k-means into 24 blobs, convex hull per blob, at most 48 points (92 triangles).
- Prompt props now get real textures from their 6 views (`texture_from_photos`).
- Results: Alto 10/10 checks, Peugeot 9/10 (8% short), barrel 9/9, potion 9/9, crate 8/9 and knight 8/9 (collision adds 68% / 40% outside: thin bars, cape).
- Progress page: `tools/build_phase3_page.py` (artifact "Phase 3: engine-ready models").
