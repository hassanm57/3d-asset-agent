"""Stage 5: dense mesh -> light mesh with UVs, a colour texture painted from photos, and a normal map.

  unwrap     xatlas cuts the light mesh into flat pieces and packs them into one square (the UV atlas)
  texels     for every atlas pixel: which point of the 3D surface is it, and which way does it face
  paint      project each photo onto those points. Visibility is a depth buffer made from the points
             themselves. Broad colour is blended softly between photos (no visible seams); fine detail
             comes almost only from the photo with the best view (no ghosting)
  normals    direction of the dense surface next to each point, stored relative to the light mesh
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


def lighten(v, f, faces: int):
    """Quadric edge collapse that keeps the overall shape."""
    import pymeshlab as ml

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(v, f))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, qualitythr=0.4, preservenormal=True,
                                                preservetopology=True, planarquadric=True)
    m = ms.current_mesh()
    return m.vertex_matrix().astype(np.float64), m.face_matrix().astype(np.int64)


def smooth_normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def unwrap(v, f, size: int, padding: int = 6):
    """-> vertices, normals, faces, uv; vertices on a cut are doubled, their normals stay shared so it shades smoothly."""
    import xatlas

    atlas = xatlas.Atlas()
    n = smooth_normals(v, f)
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32), n.astype(np.float32))
    chart, pack = xatlas.ChartOptions(), xatlas.PackOptions()
    chart.max_iterations = 2
    pack.resolution, pack.padding, pack.bilinear = size, padding, True
    atlas.generate(chart, pack)
    remap, faces, uv = atlas[0]
    return v[remap], n[remap], faces.astype(np.int64), uv.astype(np.float64)


def texels(v, n, f, uv, size: int):
    """Atlas pixels covered by the mesh -> dict of (rows, cols, position, normal, face)."""
    px = uv * size  # xatlas: v grows downwards here, glTF uses the same top-left origin
    ids = np.full((size, size), -1, np.float32)
    tri = np.round((px[f] - 0.5) * 16).astype(np.int32)
    for i in range(len(f)):
        cv2.fillConvexPoly(ids, tri[i], float(i), lineType=cv2.LINE_8, shift=4)
    r, c = np.nonzero(ids >= 0)
    fi = ids[r, c].astype(np.int64)
    a, b, d = (px[f[fi, k]] for k in range(3))
    p = np.stack([c + 0.5, r + 0.5], 1)
    den = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (d[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    w1 = ((p[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (d[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1])) / den
    w2 = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (p[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / den
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    w /= w.sum(1, keepdims=True)
    pos = sum(w[:, k:k + 1] * v[f[fi, k]] for k in range(3))
    nor = sum(w[:, k:k + 1] * n[f[fi, k]] for k in range(3))
    return {"r": r, "c": c, "face": fi, "pos": pos, "nor": nor / (np.linalg.norm(nor, axis=1, keepdims=True) + 1e-12)}


def broad_normals(tex, radius: float = 0.07, sample: int = 40_000):
    """Which way each area faces overall, ignoring slats and ridges. Used to pick one photo per area: with the
    exact normals, every grille bar would choose its own photo and the badge would appear twice."""
    rng = np.random.default_rng(0)
    i = rng.choice(len(tex["pos"]), min(sample, len(tex["pos"])), replace=False)
    p, n = tex["pos"][i], tex["nor"][i]
    tree = cKDTree(p)
    out = np.zeros_like(n)
    for j, near in enumerate(tree.query_ball_point(p, radius, workers=-1)):
        m = n[near]
        out[j] = m[m @ n[j] > 0].sum(0)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    _, k = tree.query(tex["pos"], k=4, workers=-1)
    b = (out[k] * ((n[k] * tex["nor"][:, None]).sum(-1, keepdims=True) > 0)).sum(1) + tex["nor"] * 1e-3
    return b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)


def camera_points(pos, cam):
    """World points -> camera frame of a fitted photo (see paint_from_photos.view)."""
    t, e = -torch.deg2rad(torch.tensor(cam["az"])), torch.deg2rad(torch.tensor(cam["el"]))
    x = torch.cos(t) * pos[:, 0] + torch.sin(t) * pos[:, 2]
    z0 = -torch.sin(t) * pos[:, 0] + torch.cos(t) * pos[:, 2]
    return torch.stack([x, torch.cos(e) * pos[:, 1] - torch.sin(e) * z0, torch.sin(e) * pos[:, 1] + torch.cos(e) * z0], 1)


def paint(tex, photos, device: str = "cuda", grazing: float = 0.25, sharp: float = 24, soft: float = 3):
    """photos: list of (rgba uint8 HxWx4, camera, priority[, mirrored]). Mirrored photos only paint
    where no real photo sees the surface (so writing never reads backwards). -> colour per texel (0..1), how well it was seen (0..1), best photo index."""
    pos = torch.tensor(tex["pos"], dtype=torch.float32, device=device)
    nor = torch.tensor(tex["nor"], dtype=torch.float32, device=device)
    broad = torch.tensor(broad_normals(tex), dtype=torch.float32, device=device)
    N = len(pos)
    lo, lo_w = torch.zeros(N, 3, device=device), torch.zeros(N, device=device)
    hi, hi_w = torch.zeros(N, 3, device=device), torch.zeros(N, device=device)
    best, best_w = torch.full((N,), -1, device=device), torch.zeros(N, device=device)
    sure = torch.zeros(N, device=device)
    order = sorted(range(len(photos)), key=lambda i: len(photos[i]) > 3 and photos[i][3])  # real photos first
    real = None
    for i in order:
        rgba, cam, pri = photos[i][:3]
        if len(photos[i]) > 3 and photos[i][3] and real is None:
            real = (sure == 0).float()  # surface no real photo saw
        h, w = rgba.shape[:2]
        p = camera_points(pos, cam)
        q, qb = camera_points(nor, cam), camera_points(broad, cam)
        k = cam["dist"] / (cam["dist"] - p[:, 2])
        u, t = p[:, 0] * k * cam["scale"] + cam["bx"], -p[:, 1] * k * cam["scale"] + cam["by"]
        to = torch.stack([-p[:, 0], -p[:, 1], cam["dist"] - p[:, 2]], 1)
        away = to.norm(dim=1)
        exact = ((q * to).sum(1) / away).clamp(0, 1)
        facing = ((qb * to).sum(1) / away).clamp(0, 1)

        # depth buffer at a fixed fine size, whatever the photo's size
        g = 900 / max(h, w)
        gw, gh = int(w * g) + 1, int(h * g) + 1
        gx, gy = (u * g).long(), (t * g).long()
        ok = (gx >= 0) & (gy >= 0) & (gx < gw) & (gy < gh)
        cell = torch.where(ok, gy * gw + gx, 0)
        z = torch.full((gw * gh,), 1e9, device=device).scatter_reduce(0, cell[ok], away[ok], "amin")
        near = -F.max_pool2d(-z.view(1, 1, gh, gw), 3, 1, 1)[0, 0].flatten()
        # a point counts as visible only if nothing sits in front of it, or right beside its line of sight
        vis = ok & (away < near[cell] + 0.02)
        # fade out near places where something in front starts to hide the surface, so photos hand over softly
        zz = z.view(1, 1, gh, gw)
        far = F.max_pool2d(torch.where(zz > 1e8, -1.0, zz), 3, 1, 1)
        jump = ((far - near.view(1, 1, gh, gw)) > 0.06).float()
        fade = 1 - F.avg_pool2d(F.max_pool2d(jump, 9, 1, 4), 15, 1, 7, count_include_pad=False)
        fade = torch.where(vis, fade.flatten()[cell], 0).clamp(0.002, 1)

        img = torch.tensor(rgba, device=device).float().permute(2, 0, 1)[None] / 255
        solid = (img[:, 3:] > 0.8).float()
        solid = -F.max_pool2d(-solid, 2 * max(1, round(max(h, w) / 260)) + 1, 1, max(1, round(max(h, w) / 260)))
        # photo without its fine detail: blur that ignores the background
        s = max(h, w) / 60
        r = int(3 * s)
        kern = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=device).float() / s) ** 2)
        kern /= kern.sum()

        def blur(x):
            ch = x.shape[1]
            x = F.conv2d(F.pad(x, (r, r, 0, 0)), kern.view(1, 1, 1, -1).expand(ch, 1, 1, -1), groups=ch)
            return F.conv2d(F.pad(x, (0, 0, r, r)), kern.view(1, 1, -1, 1).expand(ch, 1, -1, 1), groups=ch)

        low = blur(img[:, :3] * solid) / blur(solid).clamp(min=1e-3)
        grid = torch.stack([(u + 0.5) / w * 2 - 1, (t + 0.5) / h * 2 - 1], 1)[None, None]
        full = F.grid_sample(img[:, :3], grid, mode="bicubic", padding_mode="border", align_corners=False)[0, :, 0].T.clamp(0, 1)
        base = F.grid_sample(low, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
        inside = F.grid_sample(solid, grid, mode="bilinear", align_corners=False)[0, 0, 0]
        use = vis & (facing > grazing) & (exact > 0.08) & (inside > 0.5)
        edge = ((facing - grazing) / 0.3).clamp(0, 1) ** 2 * inside * fade ** 2
        if real is not None:
            use = use & (real > 0)
        ws = torch.where(use, facing ** sharp * edge * pri, 0) + torch.where(use, 1e-12 * pri, 0)
        wl = torch.where(use, facing ** soft * edge * pri ** 0.25, 0) + torch.where(use, 1e-12 * pri, 0)
        hi += (full - base) * ws[:, None]; hi_w += ws
        lo += base * wl[:, None]; lo_w += wl
        sure = torch.maximum(sure, torch.where(use, ((facing - grazing - 0.05) / 0.25).clamp(0.01, 1) * inside, 0))
        better = ws > best_w
        best[better], best_w[better] = i, ws[better]
    col = lo / lo_w.clamp(min=1e-20)[:, None] + hi / hi_w.clamp(min=1e-20)[:, None]
    return col.clamp(0, 1).cpu().numpy(), sure.cpu().numpy(), best.cpu().numpy()


def fill_unseen(tex, col, seen, ref: int = 12_000, car: bool = False):
    """Points no photo saw take a smooth average of nearby painted points that face the same way.
    Points seen only at a steep angle are mixed towards that average, so the painted area has no hard edge."""
    if (seen >= 1).all():
        return col
    rng = np.random.default_rng(0)
    src = np.nonzero(seen > 0.9)[0]  # only what a photo saw well
    if len(src) < 300:
        src = np.nonzero(seen > 0)[0]
    src = rng.choice(src, min(ref, len(src)), replace=False)
    key = lambda i: np.concatenate([tex["pos"][i], tex["nor"][i] * 0.25], 1)
    dst = np.nonzero(seen < 1)[0]
    some = rng.choice(dst, min(80_000, len(dst)), replace=False)  # solve a sample, spread it to the rest
    _, j = cKDTree(key(src)).query(key(some), k=min(300, len(src)), workers=-1)  # wide enough that a small lamp cannot tint a panel
    val = np.median(col[src][j], axis=1)
    near = cKDTree(key(some))
    _, j = near.query(key(some), k=min(200, len(some)), workers=-1)
    val = val[j].mean(1)  # no steps between neighbouring guesses
    d, j = near.query(key(dst), k=8, workers=-1)
    w = 1 / (d ** 2 + 1e-4)
    out = col.copy()
    a = seen[dst, None]
    guess = (val[j] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    if car:  # flat tops are body colour (never window black); tyres, arches and the floor are dark
        ramp = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0, 1)[:, None]
        up, y = broad_normals(tex)[dst, 1], tex["pos"][dst, 1]
        y0, y1 = np.percentile(tex["pos"][:, 1], [0.1, 99.9])
        h = (y - y0) / (y1 - y0)
        top = ramp(up, 0.86, 0.93) * ramp(h, 0.35, 0.45)
        guess = guess * (1 - top) + np.median(col[src], 0) * top
        low = 1 - ramp(h, 0.2, 0.32)
        guess = guess * (1 - low) + 0.035 * low
    out[dst] = a * col[dst] + (1 - a) * guess
    return out


def normal_map(tex, v, f, uv, dense_v, dense_f, size: int):
    """Tangent-space normal map (OpenGL / glTF style: green points up)."""
    dn = smooth_normals(dense_v, dense_f)
    d, j = cKDTree(dense_v).query(tex["pos"], k=4, workers=-1)
    w = 1 / (d + 1e-5)
    # ignore surface on the other side of thin parts
    w = w * ((dn[j] * tex["nor"][:, None]).sum(-1) > 0.2)
    n = (dn[j] * w[..., None]).sum(1)
    bad = np.linalg.norm(n, axis=1) < 1e-6
    n[bad] = tex["nor"][bad]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    # tangent = direction of growing u on the surface, per face
    e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    t1, t2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    det = t1[:, 0] * t2[:, 1] - t2[:, 0] * t1[:, 1]
    T = (e1 * t2[:, 1:2] - e2 * t1[:, 1:2]) * np.sign(det)[:, None]
    N = tex["nor"]
    T = T[tex["face"]]
    T -= N * (T * N).sum(1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    B = np.cross(N, T) * -np.sign(det)[tex["face"]][:, None]  # texture v grows downwards; green must point up
    local = np.stack([(n * T).sum(1), (n * B).sum(1), (n * N).sum(1)], 1)
    img = np.zeros((size, size, 3), np.float32)
    img[...] = (0.5, 0.5, 1)
    img[tex["r"], tex["c"]] = local * 0.5 + 0.5
    return img


def to_image(tex, values, size: int, spread: int = 12):
    """Texel values -> image, grown past the piece borders so no gap colour shows at the cuts."""
    img = np.zeros((size, size, values.shape[1]), np.float32)
    have = np.zeros((size, size), np.uint8)
    img[tex["r"], tex["c"]] = values
    have[tex["r"], tex["c"]] = 1
    k = np.ones((3, 3), np.float32)
    for _ in range(spread):
        cnt = cv2.filter2D(have.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
        tot = cv2.filter2D(img * have[..., None], -1, k, borderType=cv2.BORDER_CONSTANT)
        new = (have == 0) & (cnt > 0)
        img[new] = tot[new] / cnt[new][:, None]
        have[new] = 1
    img[have == 0] = values.mean(0)
    return img
