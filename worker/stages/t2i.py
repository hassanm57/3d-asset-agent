"""Stage 2: text -> reference image candidates (SDXL)."""

import torch
from PIL import Image

# "game asset" pulled SDXL toward sprite sheets, so we ask for a product photo of one object.
PROMPT_TEMPLATE = (
    "product photo of a single {subject}, one object only, isolated, centered, "
    "entire object visible with margin, {view}, "
    "plain white background, soft even studio lighting, highly detailed"
)
NEGATIVE = (
    "multiple objects, many, group, collection, pattern, tiled, sprite sheet, "
    "cropped, cut off, text, watermark, busy background, shadows on background"
)
# MV-Adapter assumes the reference is a front, eye-level view (test A finding), so "front" is
# usually the better choice; "three_quarter" is kept as the original behaviour.
VIEWS = {
    "three_quarter": "three-quarter view",
    "front": "straight-on front view, facing the camera, eye level, symmetrical",
}


class TextToImage:
    def __init__(self, device: str = "cuda"):
        from diffusers import AutoencoderKL, DiffusionPipeline

        # fp16-safe VAE: the stock SDXL VAE is upcast to fp32 to decode (slow, more VRAM).
        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
        self.pipe = DiffusionPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
        ).to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, subject: str, seeds: list[int], steps: int = 30, guidance: float = 6.0,
                 view: str = "three_quarter", extra_negative: str = "") -> list[Image.Image]:
        prompt = PROMPT_TEMPLATE.format(subject=subject, view=VIEWS[view])
        negative = NEGATIVE + (", " + extra_negative if extra_negative else "")
        out = []
        for s in seeds:
            g = torch.Generator(self.device).manual_seed(s)
            out.append(self.pipe(prompt=prompt, negative_prompt=negative, generator=g,
                                 num_inference_steps=steps, guidance_scale=guidance,
                                 width=1024, height=1024).images[0])
        return out
