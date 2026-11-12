"""Tiny numpy software rasterizer for PES face meshes.

render(): textured orthographic front view, plus per-pixel triangle id and barycentrics so a
2D point on the render (e.g. a MediaPipe landmark) can be traced back to the mesh surface.
Camera sits on +z looking at -z (the face looks toward +z), so image x == world x.
uv_bake(): rasterize in texture space, giving each texel its triangle + barycentrics.
"""
import numpy as np


def rasterize(px, py, depth, tris, size, keep=None):
    """Z-buffered scan of 2D triangles -> tri_id (-1 = empty) and barycentrics per pixel."""
    zbuf = np.full((size, size), -np.inf)
    tri_id = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    for t, (a, b, c) in enumerate(tris):
        if keep is not None and not keep[t]:
            continue
        x0, x1 = int(max(min(px[[a, b, c]]), 0)), int(min(max(px[[a, b, c]]) + 1, size - 1))
        y0, y1 = int(max(min(py[[a, b, c]]), 0)), int(min(max(py[[a, b, c]]) + 1, size - 1))
        if x1 < x0 or y1 < y0:
            continue
        d = (py[b] - py[c]) * (px[a] - px[c]) + (px[c] - px[b]) * (py[a] - py[c])
        if abs(d) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((py[b] - py[c]) * (gx - px[c]) + (px[c] - px[b]) * (gy - py[c])) / d
        w1 = ((py[c] - py[a]) * (gx - px[c]) + (px[a] - px[c]) * (gy - py[c])) / d
        w2 = 1 - w0 - w1
        ys, xs = np.nonzero((w0 >= 0) & (w1 >= 0) & (w2 >= 0))
        if not len(ys):
            continue
        z = (w0 * depth[a] + w1 * depth[b] + w2 * depth[c])[ys, xs]
        yi, xi = ys + y0, xs + x0
        closer = z > zbuf[yi, xi]
        ys, xs, yi, xi = ys[closer], xs[closer], yi[closer], xi[closer]
        zbuf[yi, xi] = z[closer]
        tri_id[yi, xi] = t
        bary[yi, xi] = np.stack([w0[ys, xs], w1[ys, xs], w2[ys, xs]], -1)
    return tri_id, bary


def tri_normals(v, tris):
    n = np.cross(v[tris[:, 2]] - v[tris[:, 0]], v[tris[:, 1]] - v[tris[:, 0]])  # FMDL winds clockwise
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def sample(tex, uv):
    th, tw = tex.shape[:2]
    tu = np.clip((uv[:, 0] % 1) * tw, 0, tw - 1).astype(int)
    tv = np.clip((uv[:, 1] % 1) * th, 0, th - 1).astype(int)
    return tex[tv, tu, :3].astype(np.float64)


def render(verts, uvs, tris, tex, size=1024, margin=0.08):
    """verts (N,3) m, uvs (N,2), tris (T,3) int, tex HxWx3 uint8 -> dict of buffers."""
    v, uvs = np.asarray(verts, np.float64), np.asarray(uvs, np.float64)
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    scale = size * (1 - 2 * margin) / (hi - lo).max()
    center = (lo + hi) / 2
    px = (v[:, 0] - center[0]) * scale + size / 2
    py = size / 2 - (v[:, 1] - center[1]) * scale
    n = tri_normals(v, tris)
    tri_id, bary = rasterize(px, py, v[:, 2], tris, size, keep=n[:, 2] > 0)

    img = np.full((size, size, 3), 96, np.uint8)
    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    W = bary[ys, xs][:, :, None]
    uv = (W * uvs[tris[t]]).sum(1)
    light = np.array([0.3, 0.4, 1.0]) / np.linalg.norm([0.3, 0.4, 1.0])
    shade = 0.55 + 0.45 * np.clip(n[t] @ light, 0, None)
    img[ys, xs] = np.clip(sample(tex, uv) * shade[:, None], 0, 255).astype(np.uint8)
    return {'img': img, 'tri_id': tri_id, 'bary': bary, 'scale': scale, 'center': center, 'size': size}


def uv_bake(uvs, tris, size):
    """Texel -> (triangle, barycentrics) map of the mesh's UV layout."""
    uvs = np.asarray(uvs, np.float64)
    return rasterize(uvs[:, 0] % 1 * size, uvs[:, 1] % 1 * size, np.zeros(len(uvs)), tris, size)
