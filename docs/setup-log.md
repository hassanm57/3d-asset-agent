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

### Reproduce
```bat
winget install --id astral-sh.uv -e
mkdir C:\Users\dell\t3d && cd /d C:\Users\dell\t3d
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe check_gpu.py
```
