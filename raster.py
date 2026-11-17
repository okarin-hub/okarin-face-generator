"""Tiny numpy software rasterizer for PES face meshes.

render(): textured orthographic front view, plus per-pixel triangle id and barycentrics so a
2D point on the render (e.g. a MediaPipe landmark) can be traced back to the mesh surface.
Camera sits on +z looking at -z (the face looks toward +z), so image x == world x.
uv_bake(): rasterize in texture space, giving each texel its triangle + barycentrics.

rasterize() is exact (per-pixel z-buffer) and slow (Python loop, ~0.4 s per face at 768 px); it
makes everything that ends up in the game (textures, mesh fit). rasterize_fast() is ~4x faster
(OpenCV fill, far-to-near order) and is only used to index the base library.
"""
import cv2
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


def rasterize_fast(px, py, depth, tris, size, keep=None):
    """Same outputs as rasterize(), for library indexing only: triangles filled by OpenCV from far
    to near (painter's order by mean depth instead of a per-pixel z test), barycentrics computed
    for all pixels at once. Differs from rasterize() only on pixels along triangle edges and where
    triangles cross in depth (measured: ~0.2 mm on back-projected landmarks)."""
    tris = np.asarray(tris)
    idx = np.arange(len(tris)) if keep is None else np.nonzero(keep)[0]
    order = idx[np.argsort(np.asarray(depth)[tris[idx]].mean(1), kind='stable')]
    # rasterize() covers a pixel when its centre (x + 0.5) is inside; OpenCV tests the integer
    # coordinate, so shift by half a pixel; 4 bits of subpixel precision
    pts = np.round((np.stack([px, py], 1)[tris] - 0.5) * 16).astype(np.int32)
    tri_id = np.full((size, size), -1, np.int32)
    for t in order:
        cv2.fillConvexPoly(tri_id, pts[t], int(t), lineType=cv2.LINE_8, shift=4)
    bary = np.zeros((size, size, 3), np.float32)
    ys, xs = np.nonzero(tri_id >= 0)
    a, b, c = tris[tri_id[ys, xs]].T
    gx, gy = xs + 0.5, ys + 0.5
    d = (py[b] - py[c]) * (px[a] - px[c]) + (px[c] - px[b]) * (py[a] - py[c])
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    w0 = ((py[b] - py[c]) * (gx - px[c]) + (px[c] - px[b]) * (gy - py[c])) / d
    w1 = ((py[c] - py[a]) * (gx - px[c]) + (px[a] - px[c]) * (gy - py[c])) / d
    w = np.clip(np.stack([w0, w1, 1 - w0 - w1], 1), 0, 1)  # edge pixels sit a hair outside
    bary[ys, xs] = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    return tri_id, bary


def tri_normals(v, tris):
    n = np.cross(v[tris[:, 2]] - v[tris[:, 0]], v[tris[:, 1]] - v[tris[:, 0]])  # FMDL winds clockwise
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def sample(tex, uv):
    th, tw = tex.shape[:2]
    tu = np.clip((uv[:, 0] % 1) * tw, 0, tw - 1).astype(int)
    tv = np.clip((uv[:, 1] % 1) * th, 0, th - 1).astype(int)
    return tex[tv, tu, :3].astype(np.float64)


def render(verts, uvs, tris, tex, size=1024, margin=0.08, fast=False, eyes=()):
    """verts (N,3) m, uvs (N,2), tris (T,3) int, tex HxWx3 uint8 -> dict of buffers.
    fast=True: rasterize_fast (library indexing only). eyes: [(verts, tris, rgb per vertex)] drawn into the image
    where in front of the face (stand-in eyeballs, so MediaPipe sees open eyes, not dark sockets); tri_id / bary
    stay the face's own."""
    v, uvs = np.asarray(verts, np.float64), np.asarray(uvs, np.float64)
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    scale = size * (1 - 2 * margin) / (hi - lo).max()
    center = (lo + hi) / 2
    px = (v[:, 0] - center[0]) * scale + size / 2
    py = size / 2 - (v[:, 1] - center[1]) * scale
    n = tri_normals(v, tris)
    tri_id, bary = (rasterize_fast if fast else rasterize)(px, py, v[:, 2], tris, size, keep=n[:, 2] > 0)

    img =np.full((size, size, 3), 96, np.uint8)
    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    W = bary[ys, xs][:, :, None]
    uv = (W * uvs[tris[t]]).sum(1)
    light = np.array([0.3, 0.4, 1.0]) / np.linalg.norm([0.3, 0.4, 1.0])
    shade = 0.55 + 0.45 * np.clip(n[t] @ light, 0, None)
    img[ys, xs] = np.clip(sample(tex, uv) * shade[:, None], 0, 255).astype(np.uint8)
    if len(eyes):
        depth = np.full((size, size), -np.inf)
        depth[ys, xs] = (bary[ys, xs] * v[tris[t], 2]).sum(1)
    for ev, et, ec in eyes:
        ev = np.asarray(ev, np.float64)
        ex, ey = (ev[:, 0] - center[0]) * scale + size / 2, size / 2 - (ev[:, 1] - center[1]) * scale
        en = tri_normals(ev, et)
        eid, eb = rasterize(ex, ey, ev[:, 2], et, size, keep=en[:, 2] > 0)
        qy, qx = np.nonzero(eid >= 0)
        q = eid[qy, qx]
        z = (eb[qy, qx] * ev[et[q], 2]).sum(1)
        front = z > depth[qy, qx]
        col = (eb[qy, qx][:, :, None] * np.asarray(ec, np.float64)[et[q]]).sum(1)
        sh = 0.55 + 0.45 * np.clip(en[q] @ light, 0, None)
        img[qy[front], qx[front]] = np.clip(col[front] * sh[front, None], 0, 255).astype(np.uint8)
    return {'img': img, 'tri_id': tri_id, 'bary': bary, 'scale': scale, 'center': center, 'size': size}


def uv_bake(uvs, tris, size):
    """Texel -> (triangle, barycentrics) map of the mesh's UV layout."""
    uvs = np.asarray(uvs, np.float64)
    return rasterize(uvs[:, 0] % 1 * size, uvs[:, 1] % 1 * size, np.zeros(len(uvs)), tris, size)


if __name__ == '__main__':  # self-check: rasterize_fast matches rasterize on a jittered grid mesh
    rng = np.random.default_rng(0)
    g = np.stack(np.meshgrid(np.arange(13), np.arange(13)), -1).reshape(-1, 2) * 20.0 + 6
    g += rng.uniform(-4, 4, g.shape)
    q = np.arange(169).reshape(13, 13)[:-1, :-1].ravel()
    tris = np.concatenate([np.stack([q, q + 1, q + 13], 1), np.stack([q + 1, q + 14, q + 13], 1)])
    z = rng.uniform(0, 1, len(g))
    a, ba = rasterize(g[:, 0], g[:, 1], z, tris, 256)
    b, bb = rasterize_fast(g[:, 0], g[:, 1], z, tris, 256)
    same = (a == b) & (a >= 0)
    # every pixel rasterize() covers is covered; OpenCV adds a thin rim of edge-touching pixels
    assert not ((a >= 0) & (b < 0)).any(), 'fast rasterizer misses pixels'
    assert ((b >= 0) & (a < 0)).sum() < 0.015 * (a >= 0).sum(), 'fast rasterizer rim too wide'
    assert np.abs(ba[same] - bb[same]).max() < 1e-4, 'barycentrics differ'
    # on shared edges either triangle is right: compare the surface point each pixel maps to
    ys, xs = np.nonzero(a >= 0)
    hit = (bb[ys, xs][:, :, None] * g[tris[b[ys, xs]]]).sum(1) - np.stack([xs + 0.5, ys + 0.5], 1)
    assert np.abs(hit).mean() < 0.05 and np.abs(hit).max() < 1.5, 'surface points differ'
    print('raster self-check ok')
