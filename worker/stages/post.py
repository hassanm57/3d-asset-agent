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
BUDGETS = {"vehicle": ((80_000, 25_000, 6_000), 24), "prop": ((20_000, 6_000, 1_500), 24),
           "character": ((30_000, 10_000, 3_000), 24)}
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
    if len(f) > faces * 1.05:  # keeping the topology can stop short on thin parts: allow it to change there
        import pymeshlab as ml
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(v, f))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, qualitythr=0.3, preservenormal=True,
                                                    preservetopology=False, planarquadric=True, autoclean=True)
        v, f = ms.current_mesh().vertex_matrix().astype(np.float64), ms.current_mesh().face_matrix().astype(np.int64)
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


def solid_voxels(v, f, res: int = 64):
    """Inside of the shape as voxels, even when the surface has small holes: thicken the skin to close them,
    flood the empty space from outside, take what the flood can't reach, then thin the skin back."""
    from scipy import ndimage
    mesh = trimesh.Trimesh(v, f, process=False)
    pitch = np.ptp(v, 0).max() / res
    shell = mesh.voxelized(pitch)
    m = np.pad(shell.matrix, 4)
    thick = ndimage.binary_dilation(m, iterations=2)
    lab, _ = ndimage.label(~thick)
    outside = lab == lab[0, 0, 0]
    solid = ndimage.binary_erosion(~outside, iterations=2) | m
    idx = np.argwhere(solid) - 4
    pts = trimesh.transform_points(idx.astype(float), shell.transform)
    return pts, pitch


def collision(v, f, hulls: int, max_points: int = 48):
    """Approximate convex decomposition: split the solid voxels into k blobs and wrap each blob, corners included,
    so the hulls cover the voxels fully. -> hulls, share of the shape they fill, extra volume outside it."""
    pts, pitch = solid_voxels(v, f)
    _, lab = kmeans2(pts, hulls, minit="++", seed=0)
    off = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * pitch * 0.5
    out = []
    for k in range(hulls):
        p = pts[lab == k]
        if len(p) < 2:
            continue
        h = trimesh.convex.convex_hull((p[:, None] + off[None]).reshape(-1, 3))
        if len(h.vertices) > max_points:  # engines limit convex colliders (Unity: 255 triangles)
            q = np.asarray(h.vertices)
            keep = [int(np.argmax(np.linalg.norm(q - q.mean(0), axis=1)))]
            d = np.linalg.norm(q - q[keep[0]], axis=1)
            for _ in range(max_points - 1):
                keep.append(int(np.argmax(d)))
                d = np.minimum(d, np.linalg.norm(q - q[keep[-1]], axis=1))
            h = trimesh.convex.convex_hull(q[keep])
        out.append(h)
    # measure on the voxel grid, offset by half a voxel so points fall between centres
    lo, hi = v.min(0) - pitch, v.max(0) + pitch
    axes = [np.arange(a, b, pitch) + pitch * 0.25 for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    inside_mesh = cKDTree(pts).query(grid, distance_upper_bound=pitch * 0.5, p=np.inf)[0] < np.inf
    inside_hull = np.zeros(len(grid), bool)
    for h in out:
        planes = np.concatenate([h.face_normals, -(h.face_normals * h.triangles[:, 0]).sum(1, keepdims=True)], 1)
        for i in range(0, len(grid), 100_000):  # in chunks: points x faces would not fit in memory at once
            g = grid[i:i + 100_000]
            inside_hull[i:i + 100_000] |= (g @ planes[:, :3].T + planes[:, 3] <= 1e-6).all(1)
    cover = (inside_mesh & inside_hull).sum() / max(1, inside_mesh.sum())
    extra = (~inside_mesh & inside_hull).sum() / max(1, inside_mesh.sum())
    return out, float(cover), float(extra)
