"""Stage 4: multi-view images -> untextured mesh (Hunyuan3D-2mv).

Hunyuan3D-2 is a two-stage "latent 3D diffusion" model:
  1. ShapeVAE: a 3D shape is encoded as a set of latent tokens (from surface point samples);
     its decoder maps tokens + any 3D query point -> occupancy/SDF value.
  2. A flow-matching DiT (diffusion transformer) generates those tokens, conditioned on DINOv2
     image features. The -mv variant takes up to 4 views (front/left/back/right), each with a
     learned view embedding, so it doesn't have to guess the unseen sides.
Mesh extraction: query the decoder on an octree grid -> marching cubes at the 0 level set.

LICENSE: Tencent Hunyuan 3D non-commercial / community licence (excludes EU, UK, South Korea).
Fine for learning; swap the backend before any commercial use.
"""

import torch
from PIL import Image

MODEL = "tencent/Hunyuan3D-2mv"
SUBFOLDERS = {"standard": "hunyuan3d-dit-v2-mv", "turbo": "hunyuan3d-dit-v2-mv-turbo"}


def _remap_dinov2_keys(sd: dict) -> dict:
    """Hunyuan's checkpoint stores DINOv2 in transformers-4 layout; transformers 5 renamed it.

    Same rules as transformers' own conversion_mapping["Dinov2Model"]: attention q/k/v/o renames,
    and the fused SwiGLU input matrix `weights_in` is split in half (dim 0) into gate, then up.
    """
    if not any(".attention.attention.query." in k or ".mlp.weights_in." in k for k in sd):
        return sd
    out = {}
    for k, v in sd.items():
        if ".mlp.weights_in." in k:
            gate, up = v.chunk(2, dim=0)
            out[k.replace("mlp.weights_in.", "mlp.gate_proj.")] = gate
            out[k.replace("mlp.weights_in.", "mlp.up_proj.")] = up
            continue
        k = (k.replace("attention.attention.query", "attention.q_proj")
              .replace("attention.attention.key", "attention.k_proj")
              .replace("attention.attention.value", "attention.v_proj")
              .replace("attention.output.dense", "attention.o_proj")
              .replace("mlp.weights_out", "mlp.down_proj"))
        out[k] = v
    return out


def _patch_conditioner_loading() -> None:
    import hy3dgen.shapegen.models.conditioner as cond

    for name in ("SingleImageEncoder", "DualImageEncoder"):
        cls = getattr(cond, name, None)
        if cls is None or getattr(cls, "_t3d_patched", False):
            continue
        orig = cls.load_state_dict
        cls.load_state_dict = lambda self, sd, *a, _o=orig, **kw: _o(self, _remap_dinov2_keys(sd), *a, **kw)
        cls._t3d_patched = True


class ShapeGen:
    def __init__(self, variant: str = "standard", device: str = "cuda", low_vram: bool = False):
        """low_vram: keep only the part that is working (image encoder, then DiT, then VAE) on the GPU.
        For when another program (llama-server) already holds most of the card."""
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        _patch_conditioner_loading()

        self.pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            MODEL, subfolder=SUBFOLDERS[variant], variant="fp16", device="cpu" if low_vram else device,
        )
        if low_vram:
            self._one_part_at_a_time(device)
        self.variant = variant

    def _one_part_at_a_time(self, device: str) -> None:
        p = self.pipe
        p.device = torch.device(device)

        def swapped(fn, module):
            def run(*a, **kw):
                module.to(device)
                try:
                    return fn(*a, **kw)
                finally:
                    module.to("cpu")
                    torch.cuda.empty_cache()
            return run

        encode, export = swapped(p.encode_cond, p.conditioner), swapped(p._export, p.vae)

        def encode_then_load_dit(*a, **kw):
            cond = encode(*a, **kw)
            p.model.to(device)
            return cond

        def drop_dit_then_export(*a, **kw):
            p.model.to("cpu")
            torch.cuda.empty_cache()
            return export(*a, **kw)

        p.encode_cond, p._export = encode_then_load_dit, drop_dit_then_export

    @torch.no_grad()
    def __call__(self, views: dict[str, Image.Image], seed: int = 1234, steps: int | None = None,
                 octree_resolution: int = 380, guidance: float = 5.0):
        """views: {"front"|"left"|"back"|"right": RGBA cutout}. Returns a trimesh.Trimesh."""
        steps = steps or (50 if self.variant == "standard" else 10)
        return self.pipe(
            image=views, num_inference_steps=steps, octree_resolution=octree_resolution,
            num_chunks=20000, guidance_scale=guidance,
            generator=torch.manual_seed(seed), output_type="trimesh",
        )[0]


def clean(mesh, max_faces: int = 150_000):
    """Remove disconnected floaters and degenerate faces, then cap the face count."""
    from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    return FaceReducer()(mesh, max_facenum=max_faces)
