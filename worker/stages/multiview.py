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
        # 6 views x CFG = a batch of 12 through the UNet: ~15 GB if everything sits on the GPU,
        # which on Windows silently spills into system RAM (very slow). Model CPU offload keeps
        # only the component currently running on the GPU (text encoders -> UNet -> VAE).
        # The adapter's new multi-view attention layers are created in fp32 after the fp16 load:
        # cast everything to fp16 (still on CPU) before offloading takes over.
        pipe.to(dtype=dtype)
        pipe.enable_model_cpu_offload(device=device)
        # cond_encoder (reference/camera adapter) is a plain attribute, not a registered
        # pipeline component, so offload hooks don't manage it: keep it on the GPU (small).
        pipe.cond_encoder.to(device=device, dtype=dtype)
        pipe.vae.enable_slicing()  # decode the 6 views one at a time (less VRAM)
        self.pipe, self.device = pipe, device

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

        return self.pipe(
            prompt, height=size, width=size,
            num_inference_steps=steps, guidance_scale=guidance,
            num_images_per_prompt=n,
            control_image=control, control_conditioning_scale=1.0,
            reference_image=reference, reference_conditioning_scale=1.0,
            negative_prompt=NEGATIVE,
            generator=torch.Generator(self.device).manual_seed(seed),
        ).images
