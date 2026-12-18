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


class ShapeGen:
    def __init__(self, variant: str = "standard", device: str = "cuda"):
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        self.pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            MODEL, subfolder=SUBFOLDERS[variant], variant="fp16", device=device,
        )
        self.variant = variant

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
