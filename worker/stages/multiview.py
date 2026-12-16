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


def _stub_nvdiffrast() -> None:
    """`mvadapter.utils` eagerly imports its mesh renderer, nvdiffrast (a compiled CUDA
    extension we don't build on Windows), although image->multiview never renders a mesh.
    Register a placeholder so the camera helpers import; any real use raises clearly."""
    import importlib.util
    import sys
    import types

    if "nvdiffrast" in sys.modules or importlib.util.find_spec("nvdiffrast") is not None:
        return

    class _Missing:
        def __init__(self, *a, **k):
            raise ImportError("nvdiffrast is not installed (only needed for mesh rendering/texturing)")

    def _getattr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Missing

    pkg, sub = types.ModuleType("nvdiffrast"), types.ModuleType("nvdiffrast.torch")
    sub.__getattr__ = _getattr
    pkg.torch = sub
    sys.modules["nvdiffrast"], sys.modules["nvdiffrast.torch"] = pkg, sub


def _camera_helpers():
    """Import only mvadapter/utils/geometry.py and mesh_utils/camera.py.

    The `mvadapter.utils` package __init__ files import the whole texturing toolkit
    (nvdiffrast, triton, ...). We register those two packages as bare namespaces so
    their __init__ never runs, then import just the modules we need (pure PyTorch)."""
    import importlib
    import os
    import sys
    import types

    import mvadapter

    _stub_nvdiffrast()  # camera.py -> mesh_utils/utils.py still does `import nvdiffrast.torch`
    utils_dir = os.path.join(os.path.dirname(mvadapter.__file__), "utils")
    for name, path in [("mvadapter.utils", utils_dir),
                       ("mvadapter.utils.mesh_utils", os.path.join(utils_dir, "mesh_utils"))]:
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [path]
            sys.modules[name] = pkg
    camera = importlib.import_module("mvadapter.utils.mesh_utils.camera")
    geometry = importlib.import_module("mvadapter.utils.geometry")
    return camera.get_orthogonal_camera, geometry.get_plucker_embeds_from_cameras_ortho


def _split_batch(obj, sl: slice, full: int):
    """Slice every tensor whose first dim is the full CFG batch; recurse into dicts/lists."""
    if torch.is_tensor(obj):
        return obj[sl] if obj.dim() > 0 and obj.shape[0] == full else obj
    if isinstance(obj, dict):
        return {k: _split_batch(v, sl, full) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_split_batch(v, sl, full) for v in obj)
    return obj


def _sequential_cfg(unet, num_views: int) -> None:
    """Run the UNet's classifier-free-guidance batch in two halves.

    With CFG the pipeline stacks [6 unconditional views, 6 conditional views] into one
    batch of 12. Activation memory scales with batch size, so 12 at once peaked at
    13.7 GiB and (with PyTorch's cache) overflowed the 16 GB card into system RAM.
    Running the halves one after another gives identical math (each half still holds
    all 6 views, so multi-view attention sees the full set) at roughly half the
    activation memory. Compute is the same; only parallelism is lost."""
    original = unet.forward
    full = 2 * num_views

    def forward(sample, *args, **kwargs):
        if sample.shape[0] != full:
            return original(sample, *args, **kwargs)  # e.g. the 1-image reference pass
        outs = []
        for sl in (slice(0, num_views), slice(num_views, full)):
            out = original(sample[sl], *_split_batch(args, sl, full), **_split_batch(kwargs, sl, full))
            outs.append(out[0] if isinstance(out, tuple) else out.sample)
        merged = torch.cat(outs)
        if kwargs.get("return_dict", True):
            from diffusers.models.unets.unet_2d_condition import UNet2DConditionOutput
            return UNet2DConditionOutput(sample=merged)
        return (merged,)

    unet.forward = forward


class MultiView:
    def __init__(self, device: str = "cuda", dtype=torch.float16):
        from diffusers import AutoencoderKL
        from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
        from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler

        # Load the fp16 weight files directly (without variant/dtype it fetches and loads fp32).
        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)
        pipe = MVAdapterI2MVSDXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0", vae=vae, torch_dtype=dtype, variant="fp16"
        )
        # Shift the noise schedule toward high noise: multi-view generation needs more
        # "global structure" steps, since 6 images must agree on one 3D shape.
        pipe.scheduler = ShiftSNRScheduler.from_scheduler(
            pipe.scheduler, shift_mode="interpolated", shift_scale=8.0, scheduler_class=None
        )
        pipe.init_custom_adapter(num_views=len(AZIMUTHS))
        pipe.load_custom_adapter("huanngzh/mv-adapter", weight_name="mvadapter_i2mv_sdxl.safetensors")
        # The adapter's new multi-view attention layers are created in fp32 after the fp16 load.
        pipe.to(dtype=dtype)
        # Memory: 6 views x CFG = a batch of 12 through the UNet, ~15 GB with everything on the
        # GPU, which on Windows silently spills into system RAM (51 min instead of ~1-2).
        # We can't use enable_model_cpu_offload: accelerate's hooks copy call kwargs, which
        # breaks MV-Adapter's reference-feature cache (a dict filled during a UNet pass).
        # Instead the two text encoders (~1.6 GB) live on the CPU and are only moved to the
        # GPU briefly to encode the prompt; the UNet/VAE/adapter stay on the GPU.
        pipe.unet.to(device)
        pipe.vae.to(device)
        pipe.cond_encoder.to(device=device, dtype=dtype)
        pipe.vae.enable_slicing()  # decode the 6 views one at a time (less VRAM)
        _sequential_cfg(pipe.unet, len(AZIMUTHS))
        self.pipe, self.device = pipe, device

    def park(self) -> None:
        """Move the GPU-resident parts to system RAM so another model (BiRefNet) can use
        the card, without paying the ~28 s reload on the next retry."""
        for m in (self.pipe.unet, self.pipe.vae, self.pipe.cond_encoder):
            m.to("cpu")
        torch.cuda.empty_cache()

    def unpark(self) -> None:
        for m in (self.pipe.unet, self.pipe.vae, self.pipe.cond_encoder):
            m.to(self.device)

    def _encode_prompt(self, prompt: str):
        p = self.pipe
        p.text_encoder.to(self.device)
        p.text_encoder_2.to(self.device)
        embeds = p.encode_prompt(
            prompt=prompt, device=self.device, num_images_per_prompt=1,
            do_classifier_free_guidance=True, negative_prompt=NEGATIVE,
        )
        p.text_encoder.to("cpu")
        p.text_encoder_2.to("cpu")
        torch.cuda.empty_cache()
        return embeds  # (prompt, negative, pooled, negative_pooled)

    @torch.no_grad()
    def __call__(self, reference: Image.Image, prompt: str, seed: int,
                 steps: int = 50, guidance: float = 3.0, size: int = 768) -> list[Image.Image]:
        """`reference`: RGB, object centered on 50% gray at `size`x`size` (utils.fit_on_canvas)."""
        get_orthogonal_camera, get_plucker_embeds_from_cameras_ortho = _camera_helpers()

        n = len(AZIMUTHS)
        cameras = get_orthogonal_camera(
            elevation_deg=[0] * n, distance=[1.8] * n,
            left=-0.55, right=0.55, bottom=-0.55, top=0.55,
            azimuth_deg=[a - 90 for a in AZIMUTHS], device=self.device,
        )
        plucker = get_plucker_embeds_from_cameras_ortho(cameras.c2w, [1.1] * n, size)
        control = ((plucker + 1.0) / 2.0).clamp(0, 1)

        pe, npe, ppe, nppe = self._encode_prompt(prompt)
        # Detach the (CPU-resident) text encoders during generation so the pipeline infers
        # its execution device from the GPU modules and never touches the encoders.
        p = self.pipe
        te1, te2 = p.text_encoder, p.text_encoder_2
        p.text_encoder = p.text_encoder_2 = None
        try:
            return p(
                prompt=None, height=size, width=size,
                prompt_embeds=pe, negative_prompt_embeds=npe,
                pooled_prompt_embeds=ppe, negative_pooled_prompt_embeds=nppe,
                num_inference_steps=steps, guidance_scale=guidance,
                num_images_per_prompt=n,
                control_image=control, control_conditioning_scale=1.0,
                reference_image=reference, reference_conditioning_scale=1.0,
                generator=torch.Generator(self.device).manual_seed(seed),
            ).images
        finally:
            p.text_encoder, p.text_encoder_2 = te1, te2
