# Text → 3D Game Asset Generator — Project Plan

## 0. Constraints and goals (from kickoff, 2026-12-14)

| Topic | Decision |
|---|---|
| Goal | Learn the techniques in depth **and** end up with a working tool. Reuse strong open models for production quality, and implement the core ideas from scratch at small scale to understand them. |
| Compute | One NVIDIA GPU with **16 GB VRAM** on a LAN machine. It already runs `llama.cpp`. Full Python/CUDA access is available. |
| Assets | **Static props** first, then **rigged characters**. |
| Targets | **Unity + Unreal** (GLB and FBX), PBR materials. |
| Interface | **Web UI** with a 3D preview, plus an **engine plugin** (Unity Editor window first). |
| Skills | Comfortable with Python; some PyTorch/ML. |

### Three consequences of these constraints
1. **The 16 GB card is shared, so models must be swapped in and out.** An LLM, a text-to-image model, a 3D shape model and a texture model can't all stay in VRAM together. The GPU worker therefore runs **one stage at a time**, unloads that model, then loads the next. `llama.cpp` also needs managing: run a small LLM (3–8B at Q4), offload part of it to the CPU, or stop the server while 3D jobs run.
2. **The GPU box runs native Windows, with no WSL or Docker (user's choice).** The GPU is an RTX 5080, so PyTorch must be a **cu128+** build. Use `uv` with Python 3.11/3.12 and one venv per backend. Install **Visual Studio 2022 Build Tools + CUDA Toolkit 12.8** to compile CUDA extensions (nvdiffrast, the Hunyuan3D rasterizer, TRELLIS deps), or use community prebuilt Windows wheels. Fallback for any stage that won't build: the portable Windows ComfyUI with the Hunyuan3D/TRELLIS node packs, called through its HTTP API.
3. **Go through an image first.** The best open pipelines run text → image → 3D, not text → 3D directly. This also gives you an easy checkpoint: if the reference image is bad, discard it before spending GPU time on 3D.

---

## 1. System architecture

```
 ┌──────────────┐  HTTP   ┌─────────────────────────────┐        ┌──────────────────────────────┐
 │  Web UI      │────────▶│  API server (FastAPI)       │  queue │  GPU worker (LAN box, Linux)  │
 │  React +     │◀──WS────│  jobs, assets, presets      │───────▶│  one stage loaded at a time   │
 │  three.js    │         │  SQLite → Postgres later    │ (Redis)│                               │
 └──────────────┘         └─────────────────────────────┘        │  1 prompt LLM   (llama.cpp)   │
 ┌──────────────┐                     ▲                          │  2 text→image   (FLUX/SDXL)   │
 │ Unity Editor │─────────────────────┘                          │  3 bg removal   (BiRefNet)    │
 │ window / UE  │  same REST API                                 │  4 image→shape  (Hunyuan/TRELLIS)
 └──────────────┘                                                │  5 texturing    (PBR paint)   │
                                                                 │  6 post-process (CPU+Blender) │
                                                                 │  7 rigging      (UniRig)      │
                                                                 │  8 export       (GLB/FBX)     │
                                                                 └──────────────────────────────┘
```

### The pipeline stages
| # | Stage | What it does | Starting tools (swap freely) |
|---|---|---|---|
| 1 | **Prompt spec** | LLM turns "rusty sci-fi crate" into structured JSON: category, style, poly budget, PBR hints, and an optimized image prompt ("single object, centered, plain background, 3/4 view, …"). For characters it adds "A-pose, full body, front view". | Your `llama.cpp` server (OpenAI-compatible `/v1/chat/completions`) with JSON-schema / grammar-constrained output |
| 2 | **Text → image** | Generate 2–4 candidate reference images; the user or an auto-scorer picks one. | FLUX.1-schnell (Apache-2.0) in fp8/GGUF, or SDXL (+ lightning LoRA). Both fit in 16 GB. |
| 3 | **Background removal** | Clean alpha mask | BiRefNet / rembg |
| 4 | **Image → 3D shape** | Untextured mesh | Hunyuan3D-2.x shape (use the mini/low-VRAM variants if needed), TRELLIS/TRELLIS.2, TripoSG. Benchmark them yourself (Phase 2). |
| 5 | **Texturing** | Multi-view-consistent PBR maps (albedo, normal, roughness, metallic) | Hunyuan3D-Paint (2.1 adds PBR), or TRELLIS's built-in texture output |
| 6 | **Post-processing** | Make it a *game* asset: repair, decimate to a polygon budget, UV unwrap, bake textures, generate LODs, set pivot/scale (meters, Y-up/Z-up), build collision | trimesh, pymeshlab, xatlas, Blender headless (`bpy`), Instant Meshes/QuadriFlow for quad retopology, CoACD for convex collision |
| 7 | **Rigging** (characters) | Skeleton + skin weights, mapped onto Unity Humanoid / UE Mannequin bone names | UniRig (or similar open auto-riggers); Blender for retargeting and fixes |
| 8 | **Export** | GLB (Unity glTFast, Unreal Interchange) and FBX (via Blender), thumbnail renders, metadata JSON | Blender `bpy`, pygltflib |

> **Licensing:** check every model's license before any commercial use. FLUX.1-dev is non-commercial while schnell is Apache-2.0. Hunyuan3D's community license excludes some regions and has scale limits. TRELLIS is MIT. Record each license in `docs/licenses.md` as you adopt the model.

---

## 2. Repository layout

```
text-to-3d-asset/
├── PLAN.md
├── docs/                  # learning notes, licenses, benchmark results
├── learn/                 # from-scratch learning notebooks/scripts (Track B)
│   ├── 01_mesh_basics/  02_diffusion_ddpm/  03_latent_cfg/  04_nerf_tiny/
│   ├── 05_sds/  06_marching_cubes/  07_shape_vae_flow/  08_lbs_skinning/
├── worker/                # GPU box: stage implementations + model manager
│   ├── stages/  (spec.py, t2i.py, matte.py, shape.py, texture.py, post.py, rig.py, export.py)
│   ├── model_manager.py   # load/unload, VRAM accounting, LRU
│   └── docker/            # CUDA base image, per-model envs if deps conflict
├── server/                # FastAPI: jobs, assets, websocket progress
├── web/                   # React + react-three-fiber viewer
├── plugins/
│   ├── unity/             # Editor window (C#) → REST API → import GLB via glTFast
│   └── unreal/            # Editor Utility Widget / Python → Interchange import
├── eval/                  # prompt suite, metrics, regression renders
└── tests/
```

---

## 3. Phased roadmap

There are two tracks. **Track A** builds the product and **Track B** is from-scratch learning. Each phase pairs some A work with the B topic that explains it. Times assume roughly 10 hrs/week, so adjust to your pace.

### Phase 0: Foundations and environment (1–2 weeks)
**A:**
- Set up the GPU box on native Windows: `uv`, Python 3.12, PyTorch cu128, VS 2022 Build Tools, CUDA Toolkit 12.8. Reach it from the dev PC with `ssh gpubox`.
- Decide how `llama.cpp` shares VRAM. Measure free VRAM while it's idle.
- Write a hello-world worker that loads an SDXL/FLUX pipeline, generates one image and reports peak VRAM.
- Install Blender 4.x and run it headless (`blender -b -P script.py`).

**B (`learn/01_mesh_basics`):**
- Mesh fundamentals: vertices, faces, normals, UVs, tangents, manifold and watertight meshes.
- PBR (metallic-roughness), the glTF 2.0 spec, and the difference between FBX and GLB.
- Exercise: build a cube by hand with trimesh, UV it, give it a texture, export it as GLB and open it in Unity and Unreal.

**Milestone:** A hand-made GLB with a PBR material imports cleanly into both engines.

### Phase 1: Text → image, the first half of the pipeline (2 weeks)
**A:**
- `stages/spec.py`: llama.cpp with a JSON schema producing an `AssetSpec` pydantic model.
- `stages/t2i.py`: FLUX-schnell/SDXL generating N candidates.
- `stages/matte.py`: BiRefNet background removal.
- Write the prompt templates for props vs. characters, using A-pose for characters.

**B (`learn/02_diffusion_ddpm`, `03_latent_cfg`):**
- Implement **DDPM from scratch** on a 2D toy dataset, then MNIST: forward noising, noise prediction, sampling.
- Add **classifier-free guidance** and a text/class condition.
- Read about latent diffusion and see where the VAE fits. Learn what CLIP/T5 text encoders do, and what flow matching (FLUX) changes.

**Milestone:** `python -m worker.cli "medieval wooden barrel"` produces clean, centered images with a transparent background.

### Phase 2: Image → 3D for static props, the MVP (3 weeks)
**A:**
- `stages/shape.py`: wrap **two** backends behind one interface, e.g. Hunyuan3D-2.x and TRELLIS.
- `stages/texture.py`: PBR texturing.
- `model_manager.py`: load a stage, run it, unload it, and clear the CUDA cache. Log peak VRAM per stage.
- **Benchmark:** run 30 prompts × 2 backends and record quality, time, VRAM and failure modes in `docs/benchmarks.md`.

**B (`learn/04_nerf_tiny`, `05_sds`, `06_marching_cubes`). This is the history of text-to-3D and why today's models look the way they do:**
- Write a **tiny NeRF**: volume rendering, positional encoding. Learn 3D Gaussian Splatting conceptually.
- **Score Distillation Sampling** (DreamFusion): optimize a small NeRF/mesh against your diffusion model's gradient. See for yourself why it's slow and why it produces the "Janus" (multi-face) problem.
- Multi-view diffusion (Zero123++, MVDream) and Large Reconstruction Models (LRM, InstantMesh) show how the field moved to feed-forward generation.
- Implement **marching cubes** yourself: SDF/occupancy grid → mesh. Compare your output with `skimage`'s.

**Milestone:** text → textured GLB prop in under about 2 minutes, viewable in a quick Gradio page.

### Phase 3: Make it a game asset (2–3 weeks)
**A, `stages/post.py`, the main engineering work:**
- Cleanup: remove floaters (small disconnected components), fill holes, merge vertices, fix normals.
- Decimate to a polygon budget set by category, e.g. prop_small 2k, prop_large 10k, hero 30k tris.
- UV unwrap with xatlas and **bake** the high-poly textures and normals onto the low-poly mesh in Blender.
- LOD0–LOD2, pivot at the bottom center, real-world scale (the LLM estimates "barrel ≈ 0.9 m tall"), correct axis convention per engine.
- Collision: a convex hull or CoACD decomposition, exported as `UCX_` meshes for UE and a separate mesh for Unity.
- Export GLB and FBX, render 4-angle thumbnails, and write a metadata JSON (prompt, seed, models, licenses, poly counts).

**B:** retopology concepts (quad vs. tri meshes, edge flow), texture baking, mipmaps, texel density, draw calls and LODs.

**Milestone:** generated props drop into a Unity and a UE scene with correct scale, materials, LODs and collision, with no manual fixing.

### Phase 4: Service, web UI and Unity plugin (3 weeks)
**A:**
- **Server:** FastAPI, a Redis-backed queue (arq or RQ), SQLite, an asset store on disk, WebSocket progress updates per stage.
- **Web:**
  - prompt box with presets (style, poly budget, category)
  - candidate image picker
  - react-three-fiber viewer with wireframe, UV and normals views
  - regenerate-stage buttons ("keep shape, retexture")
  - asset library and downloads
- **Unity plugin:** an Editor window to type a prompt, poll the job, then auto-import into `Assets/Generated/` via glTFast/FBX and create a prefab with colliders and LODGroup.
- **Unreal (lighter):** an Editor Utility Widget or Python script using the same REST calls and the Interchange import.

**B:** async job systems, GPU worker scheduling, caching intermediate artifacts so a single stage can be re-run.

**Milestone:** an end-to-end prop workflow from inside the Unity Editor.

### Phase 5: Rigged characters (4 weeks, the hardest part)
**A:**
- Spec and image: force a full-body, A-pose, front-facing, symmetric character with no props in hand. Optionally generate a back view too.
- Shape: use the same backends. Characters fail more often (fused limbs, fingers), so add automatic checks: symmetry, limb separation, height-to-width ratio.
- `stages/rig.py`: auto-rig with UniRig (or the best open option available then). Map its output onto the **Unity Humanoid** and **UE5 Mannequin** bone hierarchies.
- Retarget a test animation (a Mixamo walk or UE mannequin anims) in Blender to verify the rig. Render a turntable GIF of the walk cycle as a QA artifact.
- Export a skinned FBX. Unity: set the Avatar to Humanoid automatically. UE: Skeletal Mesh with an IK Retargeter preset.

**B (`learn/08_lbs_skinning`):**
- Implement **linear blend skinning** yourself: bones, bind pose, weight painting via heat diffusion, then dual quaternion skinning.
- Read the RigNet/UniRig papers: skeleton prediction as a graph or sequence, and skin weight prediction.

**Milestone:** text → character that walks in Unity using a standard Humanoid animation.

### Phase 6: Deep dive, train your own small 3D generator (4+ weeks, optional but very instructive)
**B (`learn/07_shape_vae_flow`)** reproduces modern 3D latent generation (Hunyuan3D/TRELLIS-style) at toy scale:
1. Dataset: a few thousand meshes from a single category (chairs or props) from Objaverse/ShapeNet, with licenses checked. Normalize them and sample points plus SDF/occupancy.
2. Train a **shape VAE**: point cloud → latent tokens → occupancy decoder. The marching-cubes code from Phase 2 extracts the mesh.
3. Train a **flow-matching transformer** on those latents, conditioned on CLIP/DINO image embeddings.
4. Compare your outputs with Hunyuan3D's. You'll understand exactly what scale buys.

All of this fits in 16 GB with small latents, bf16 and gradient checkpointing. Optional extra: a LoRA fine-tune of the text-to-image model on your game's art style, so every generated asset shares a consistent look.

### Phase 7: Quality, evaluation and polish (ongoing)
- `eval/`: a fixed suite of about 100 prompts across categories, run nightly or on every model swap.
- Metrics:
  - CLIP/VLM score of the renders vs. the prompt
  - watertightness and non-manifold edge count
  - triangle count vs. budget
  - texture resolution
  - time per stage and peak VRAM
  - import success in both engines
- Use your local LLM (a VLM via llama.cpp if you add one) as an auto-judge for "does this render match the prompt?", then sample it by hand to check the judge.
- Possible extras:
  - style presets per project
  - batch generation from a CSV of asset names
  - "variations" of an existing asset
  - part segmentation (separating doors and wheels)
  - text-based material edits

---

## 4. Learning reading list (in phase order)
1. glTF 2.0 spec overview; *Physically Based Rendering* (chapters on materials). Learn OpenGL's PBR section.
2. DDPM (Ho et al. 2020); Classifier-Free Guidance (Ho & Salimans); Latent Diffusion (Rombach et al.); Flow Matching (Lipman et al.) / Rectified Flow.
3. NeRF (Mildenhall et al.); 3D Gaussian Splatting (Kerbl et al.).
4. DreamFusion / SDS; Magic3D; ProlificDreamer (VSD).
5. Zero-1-to-3, Zero123++, MVDream; LRM, InstantMesh.
6. 3DShape2VecSet; CLAY; TRELLIS (Structured 3D Latents); Hunyuan3D 2.0/2.1 tech reports; TripoSG.
7. Marching Cubes, FlexiCubes; xatlas; Instant Meshes.
8. Linear Blend Skinning / Dual Quaternion Skinning; RigNet; UniRig.

Write a short note per paper in `docs/notes/` covering the problem, the key idea, what it fixes from earlier work, and its limitations.

---

## 5. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Out-of-memory errors on 16 GB | Run one stage at a time, use fp16/bf16 or fp8 weights, CPU offload, low-VRAM model variants, keep the LLM small or paused |
| CUDA extension build failures (native Windows, Blackwell GPU) | MSVC Build Tools + CUDA 12.8, prebuilt Windows wheels, pinned versions; fall back to ComfyUI nodes for that stage |
| Dependency conflicts between models | A separate `uv` venv per backend, with stages communicating through files and a small RPC |
| Characters with fused limbs or bad rigs | Strict A-pose prompting, automatic QA checks, retry with a new seed, manual fix-up in Blender as a fallback |
| The open-model landscape changes every few months | `shape`/`texture`/`rig` sit behind interfaces, and the eval suite makes swapping a measured decision |
| License surprises | Track every model's license in `docs/licenses.md` and in each asset's metadata |

---

## 6. Immediate next steps
1. Report the GPU box's OS, GPU model and the VRAM llama.cpp uses at idle.
2. Phase 0 setup: Docker + CUDA on the GPU box, plus a VRAM-measuring hello-world.
3. Scaffold the repo layout above and write the `AssetSpec` schema.
4. Start `learn/01_mesh_basics` alongside the setup.
