"""Stage 6: textured model -> engine-ready asset.

  size       real height in metres: given, asked from the local LLM, or a typical value for the category
  place      pivot at the bottom centre, +Y up, front towards +Z (the glTF convention)
  lods       lighter copies. Each gets its own UV layout; colour is copied from LOD0's texture and the
             normal map is baked again from the dense mesh, so every LOD keeps the surface detail
  collision  a few convex hulls that together fill the shape (Unity MeshCollider convex, Unreal UCX_)
  checks     the things an engine import trips over, each with pass/fail and the measured value
"""

import json
import re
import urllib.request

import numpy as np
import trimesh
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from . import bake
from .render import rotate_y

# triangles for LOD0, LOD1, LOD2 and number of collision hulls
BUDGETS = {"vehicle": ((80_000, 25_000, 6_000), 24), "prop": ((20_000, 6_000, 1_500), 8),
           "character": ((30_000, 10_000, 3_000), 16)}
TYPICAL_HEIGHT = {"vehicle": 1.5, "prop": 0.9, "character": 1.8}


def ask_height(what: str, url: str = "http://127.0.0.1:8000/v1/chat/completions"):
    """Typical real height of `what` from the local llama.cpp server, or None if it isn't running."""
    body = {"messages": [{"role": "user", "content": f"How tall is a real {what}, in metres, from the ground to its "
                                                      "highest point? Reply with only the number."}],
            "temperature": 0, "max_tokens": 20, "chat_template_kwargs": {"enable_thinking": False}}
    try:
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        text = json.loads(urllib.request.urlopen(req, timeout=20).read())["choices"][0]["message"]["content"]
        num = re.search(r"\d+(\.\d+)?", text)
        return float(num.group()) if num else None
    except OSError:
        return None


def load_textured(path):
    """model.glb from texture_from_photos -> v, n, f, uv (xatlas convention: v grows downwards), colour, normal map."""
    m = trimesh.load(path, force="mesh", process=False)
    uv = np.asarray(m.visual.uv, float).copy()
    uv[:, 1] = 1 - uv[:, 1]  # trimesh flips v on load
    mat = m.visual.material
    col = np.asarray(mat.baseColorTexture.convert("RGB"), np.float32) / 255
    nrm = np.asarray(mat.normalTexture.convert("RGB"), np.float32) / 255 if mat.normalTexture is not None else None
    return np.asarray(m.vertices, float), np.asarray(m.vertex_normals, float), np.asarray(m.faces, np.int64), uv, col, nrm


def align(dense_v, v):
    """The dense mesh may be a quarter turn away from the textured one: pick the turn that fits best."""
    pts = v[np.random.default_rng(0).choice(len(v), min(5000, len(v)), replace=False)]
    best = min((0, 90, 180, 270), key=lambda t: cKDTree(rotate_y(dense_v, t)).query(pts)[0].mean())
    return rotate_y(dense_v, best)


def lod(src, dense_v, dense_f, faces: int, size: int):
    """A lighter mesh with its own atlas. src = LOD0 as a texel cloud {pos, nor, rgb}."""
    v, f = bake.lighten(dense_v, dense_f, faces)
    v, n, f, uv = bake.unwrap(v, f, size, padding=max(2, size // 680))
    tex = bake.texels(v, n, f, uv, size)
    # nearest LOD0 texel that faces the same way (so thin parts don't take the other side's colour)
    key = lambda p, q: np.concatenate([p, q * 0.02], 1)
    _, j = cKDTree(key(src["pos"], src["nor"])).query(key(tex["pos"], tex["nor"]), k=4, workers=-1)
    rgb = src["rgb"][j].mean(1)
    color = bake.to_image(tex, rgb, size, spread=6)
    normal = bake.to_image(tex, bake.normal_map(tex, v, f, uv, dense_v, dense_f, size)[tex["r"], tex["c"]], size, spread=6)
    return {"v": v, "n": n, "f": f, "uv": uv, "color": color, "normal": normal, "texels": len(tex["r"])}


def texel_cloud(v, n, f, uv, color, sample: int = 3_000_000):
    size = color.shape[0]
    tex = bake.texels(v, n, f, uv, size)
    i = np.random.default_rng(0).choice(len(tex["r"]), min(sample, len(tex["r"])), replace=False)
    return {"pos": tex["pos"][i], "nor": tex["nor"][i], "rgb": color[tex["r"][i], tex["c"][i]], "count": len(tex["r"])}


def place(v, height):
    """Scale to the real height and move the pivot to the bottom centre. -> (scale, offset) so v' = v * s + o."""
    lo, hi = v.min(0), v.max(0)
    s = height / (hi[1] - lo[1])
    o = -np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) * s
    return s, o


def collision(v, f, hulls: int, max_points: int = 48):
    """Approximate convex decomposition: fill the shape with voxels, split them into k blobs, wrap each blob."""
    mesh = trimesh.Trimesh(v, f, process=False)
    pitch = np.ptp(v, 0).max() / 56
    vox = mesh.voxelized(pitch).fill()
    pts = vox.points
    _, lab = kmeans2(pts, hulls, minit="++", seed=0)
    near = cKDTree(pts).query(v)[1]  # surface points join the blob they touch, so hulls hug the skin
    out = []
    for k in range(hulls):
        p = np.concatenate([pts[lab == k], v[lab[near] == k]])
        if len(p) < 8:
            continue
        h = trimesh.convex.convex_hull(p)
        if len(h.vertices) > max_points:  # engines limit convex colliders (Unity: 255 triangles)
            q = np.asarray(h.vertices)
            keep = [int(np.argmax(np.linalg.norm(q - q.mean(0), axis=1)))]
            d = np.linalg.norm(q - q[keep[0]], axis=1)
            for _ in range(max_points - 1):
                keep.append(int(np.argmax(d)))
                d = np.minimum(d, np.linalg.norm(q - q[keep[-1]], axis=1))
            h = trimesh.convex.convex_hull(q[keep])
        out.append(h)
    # how well the hulls fill the shape, measured on a voxel grid around it
    grid = trimesh.voxel.creation.voxelize(trimesh.convex.convex_hull(v), pitch).points
    inside_mesh = vox.is_filled(grid)
    inside_hull = np.zeros(len(grid), bool)
    for h in out:
        inside_hull |= (((grid[:, None] - h.triangles[:, 0][None]) * h.face_normals[None]).sum(-1) <= 1e-6).all(1)
    cover = (inside_mesh & inside_hull).sum() / max(1, inside_mesh.sum())
    extra = (~inside_mesh & inside_hull).sum() / max(1, inside_mesh.sum())
    return out, float(cover), float(extra)
