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
