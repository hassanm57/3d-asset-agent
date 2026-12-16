"""Stage 3b: reference image -> 6 consistent views (MV-Adapter, image-to-multiview, SDXL).

MV-Adapter adds multi-view attention layers to SDXL so all views are denoised
*together* and can attend to each other (that is what makes them consistent).
Each view is told its camera through Plucker ray embeddings (a per-pixel
encoding of the ray origin/direction), and the reference image is injected
through a separate condition encoder.

Cameras are orthographic, elevation 0, at these azimuths (degrees, 0 = front).
Mirrors the official scripts/inference_i2mv_sdxl.py.
"""

import torch
from PIL import Image

AZIMUTHS = [0, 45, 90, 180, 270, 315]
NEGATIVE = "watermark, ugly, deformed, noisy, blurry, low contrast"


class MultiView:
    def __init__(self, device: str = "cuda", dtype=torch.float16):
        from diffusers import AutoencoderKL
        from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
        from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler

        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix")
        pipe = MVAdapterI2MVSDXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", vae=vae)
        # Shift the noise schedule toward high noise: multi-view generation needs more
        # "global structure" steps, since 6 images must agree on one 3D shape.
        pipe.scheduler = ShiftSNRScheduler.from_scheduler(
            pipe.scheduler, shift_mode="interpolated", shift_scale=8.0, scheduler_class=None
        )
        pipe.init_custom_adapter(num_views=len(AZIMUTHS))
        pipe.load_custom_adapter("huanngzh/mv-adapter", weight_name="mvadapter_i2mv_sdxl.safetensors")
        pipe.to(device=device, dtype=dtype)
        pipe.cond_encoder.to(device=device, dtype=dtype)
        pipe.enable_vae_slicing()
        self.pipe, self.device = pipe, device

    @torch.no_grad()
    def __call__(self, reference: Image.Image, prompt: str, seed: int,
                 steps: int = 50, guidance: float = 3.0, size: int = 768) -> list[Image.Image]:
        """`reference`: RGB, object centered on 50% gray at `size`x`size` (utils.fit_on_canvas)."""
        from mvadapter.utils import get_orthogonal_camera, get_plucker_embeds_from_cameras_ortho

        n = len(AZIMUTHS)
        cameras = get_orthogonal_camera(
            elevation_deg=[0] * n, distance=[1.8] * n,
            left=-0.55, right=0.55, bottom=-0.55, top=0.55,
            azimuth_deg=[a - 90 for a in AZIMUTHS], device=self.device,
        )
        plucker = get_plucker_embeds_from_cameras_ortho(cameras.c2w, [1.1] * n, size)
        control = ((plucker + 1.0) / 2.0).clamp(0, 1)

        return self.pipe(
            prompt, height=size, width=size,
            num_inference_steps=steps, guidance_scale=guidance,
            num_images_per_prompt=n,
            control_image=control, control_conditioning_scale=1.0,
            reference_image=reference, reference_conditioning_scale=1.0,
            negative_prompt=NEGATIVE,
            generator=torch.Generator(self.device).manual_seed(seed),
        ).images
