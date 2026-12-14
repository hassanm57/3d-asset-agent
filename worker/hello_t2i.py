"""Hello-world text-to-image stage (Phase 0).

Generates one image and reports timing + peak VRAM, so we learn what fits
on the 16 GB card next to llama-server.

Usage (on the GPU PC):
    .venv\\Scripts\\python.exe hello_t2i.py "a medieval wooden barrel" --model sdxl
    .venv\\Scripts\\python.exe hello_t2i.py "a sci-fi crate" --model flux-schnell
"""

import argparse
import time
from pathlib import Path

import torch

MODELS = {
    # OpenRAIL++ license; ~7 GB fp16 weights; fits fully in VRAM.
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    # Apache-2.0; ~12B transformer + T5 encoder; needs CPU offload on 16 GB.
    "flux-schnell": "black-forest-labs/FLUX.1-schnell",
}

# Asset-friendly prompt wrapper: isolated object, clean background, good for image->3D.
# Note: the phrase "game asset" pulled SDXL toward sprite sheets (many copies), so we avoid it.
PROMPT_TEMPLATE = (
    "product photo of a single {subject}, one object only, isolated, centered, "
    "entire object visible with margin, three-quarter view, "
    "plain white background, soft even studio lighting, highly detailed"
)
NEGATIVE = (
    "multiple objects, many, group, collection, pattern, tiled, sprite sheet, "
    "cropped, cut off, text, watermark, busy background, shadows on background"
)


def load(model: str):
    from diffusers import DiffusionPipeline

    if model == "sdxl":
        from diffusers import AutoencoderKL

        # The stock SDXL VAE overflows in fp16, so diffusers upcasts it to fp32 for decoding
        # (slow, +VRAM). This community fix stays numerically stable in fp16.
        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
        pipe = DiffusionPipeline.from_pretrained(
            MODELS[model], vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
        )
        pipe.to("cuda")
        settings = dict(num_inference_steps=30, guidance_scale=6.0, negative_prompt=NEGATIVE)
    else:
        pipe = DiffusionPipeline.from_pretrained(MODELS[model], torch_dtype=torch.bfloat16)
        # Moves each sub-model to GPU only while it runs -> fits in 16 GB.
        pipe.enable_model_cpu_offload()
        settings = dict(num_inference_steps=4, guidance_scale=0.0, max_sequence_length=256)
    return pipe, settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--model", choices=MODELS, default="sdxl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free before load: {free / 2**30:.1f} / {total / 2**30:.1f} GiB")

    t0 = time.perf_counter()
    pipe, settings = load(args.model)
    t_load = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    prompt = PROMPT_TEMPLATE.format(subject=args.subject)
    gen = torch.Generator("cuda").manual_seed(args.seed)
    t0 = time.perf_counter()
    image = pipe(prompt=prompt, generator=gen, width=1024, height=1024, **settings).images[0]
    t_gen = time.perf_counter() - t0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "_".join(args.subject.lower().split())[:40]
    path = out_dir / f"{args.model}_{slug}_s{args.seed}.png"
    image.save(path)

    print(f"model={args.model} load={t_load:.1f}s generate={t_gen:.1f}s")
    print(f"peak VRAM (torch): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"saved {path.resolve()}")


if __name__ == "__main__":
    main()
