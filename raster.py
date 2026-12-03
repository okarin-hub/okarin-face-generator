"""Tiny numpy software rasterizer for PES face meshes.

render(): textured orthographic front view, plus per-pixel triangle id and barycentrics so a
2D point on the render (e.g. a MediaPipe landmark) can be traced back to the mesh surface.
Camera sits on +z looking at -z (the face looks toward +z), so image x == world x.
uv_bake(): rasterize in texture space, giving each texel its triangle + barycentrics.

rasterize() is exact (per-pixel z-buffer) and slow (Python loop, ~0.4 s per face at 768 px); it
makes everything that ends up in the game (textures, mesh fit). rasterize_fast() is ~4x faster
(OpenCV fill, far-to-near order) and is only used to index the base library.
"""
import threading
import cv2
import numpy as np

_UV_BAKE_CACHE = {}  # key -> (tri_id, bary) read-only cached arrays (max 8 entries)
_UV_BAKE_LOCK = threading.Lock()


def rasterize(px, py, depth, tris, size, keep=None):
    """Exact z-buffered scan of 2D triangles -> tri_id (-1 = empty) and barycentrics per pixel.
    Vectorized chunked bounding-box evaluation: ~10-25x faster than the per-triangle Python meshgrid loop
    while remaining 100% mathematically identical (pixel centres x+0.5/y+0.5, exact per-pixel z-test,
    and smallest-triangle-index tie-breaking on equal depth)."""
    px = np.asarray(px, np.float64)
    py = np.asarray(py, np.float64)
    depth = np.asarray(depth, np.float64)
    tris = np.asarray(tris, np.int64)
    zbuf = np.full((size, size), -np.inf, np.float64)
    tri_id = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    if len(tris) == 0:
        return tri_id, bary

    idx = np.arange(len(tris), dtype=np.int32) if keep is None else np.nonzero(keep)[0].astype(np.int32)
    if len(idx) == 0:
        return tri_id, bary

    a, b, c = tris[idx, 0], tris[idx, 1], tris[idx, 2]
    ax, ay = px[a], py[a]
    bx, by = px[b], py[b]
    cx, cy = px[c], py[c]

    x0 = np.maximum(np.floor(np.minimum(np.minimum(ax, bx), cx)).astype(np.int64), 0)
    x1 = np.minimum(np.floor(np.maximum(np.maximum(ax, bx), cx) + 1.0).astype(np.int64), size - 1)
    y0 = np.maximum(np.floor(np.minimum(np.minimum(ay, by), cy)).astype(np.int64), 0)
    y1 = np.minimum(np.floor(np.maximum(np.maximum(ay, by), cy) + 1.0).astype(np.int64), size - 1)

    d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    ok = (x1 >= x0) & (y1 >= y0) & (np.abs(d) >= 1e-12)
    if not ok.any():
        return tri_id, bary

    idx, a, b, c = idx[ok], a[ok], b[ok], c[ok]
    ax, ay, bx, by, cx, cy = ax[ok], ay[ok], bx[ok], by[ok], cx[ok], cy[ok]
    x0, x1, y0, y1, inv_d = x0[ok], x1[ok], y0[ok], y1[ok], 1.0 / d[ok]
    da, db, dc = depth[a], depth[b], depth[c]

    w_box = x1 - x0 + 1
    h_box = y1 - y0 + 1
    areas = w_box * h_box
    total_px = int(areas.sum())
    if total_px == 0:
        return tri_id, bary

    # Chunk candidate pixels so peak RAM stays modest even on 2048px meshes with huge triangles
    CHUNK = 1_500_000
    n_tri = len(idx)
    start = 0
    while start < n_tri:
        # Take at least 1 triangle per chunk
        end = start + 1
        acc = int(areas[start])
        while end < n_tri and acc + int(areas[end]) <= CHUNK:
            acc += int(areas[end])
            end += 1

        sl = slice(start, end)
        ar = areas[sl]
        n_pix = int(ar.sum())
        ti = np.repeat(np.arange(start, end, dtype=np.int32), ar)
        # Local index inside each triangle's bounding box: 0..area-1
        starts = np.cumsum(ar) - ar
        loc = np.arange(n_pix, dtype=np.int64) - np.repeat(starts, ar)
        wb = w_box[ti]
        yi = y0[ti] + (loc // wb)
        xi = x0[ti] + (loc % wb)

        gx = xi + 0.5
        gy = yi + 0.5
        c_x, c_y, idv = cx[ti], cy[ti], inv_d[ti]
        w0 = ((by[ti] - c_y) * (gx - c_x) + (c_x - bx[ti]) * (gy - c_y)) * idv
        w1 = ((c_y - ay[ti]) * (gx - c_x) + (ax[ti] - c_x) * (gy - c_y)) * idv
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if inside.any():
            ti_in = ti[inside]
            yi_in = yi[inside]
            xi_in = xi[inside]
            w0_in, w1_in, w2_in = w0[inside], w1[inside], w2[inside]
            z_in = w0_in * da[ti_in] + w1_in * db[ti_in] + w2_in * dc[ti_in]
            closer = z_in > zbuf[yi_in, xi_in]
            if closer.any():
                ti_c = ti_in[closer]
                yi_c = yi_in[closer]
                xi_c = xi_in[closer]
                z_c = z_in[closer]
                t_c = idx[ti_c]
                # Exact tie-break matching the original loop: highest z wins; on exact z tie, smallest t wins!
                # Sorting ascending by (z, -t) makes the winner land LAST in flat scatter assignment.
                order = np.lexsort((-t_c, z_c))
                yo, xo = yi_c[order], xi_c[order]
                zbuf[yo, xo] = z_c[order]
                tri_id[yo, xo] = t_c[order]
                bary[yo, xo, 0] = w0_in[closer][order]
                bary[yo, xo, 1] = w1_in[closer][order]
                bary[yo, xo, 2] = w2_in[closer][order]
        start = end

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
    """Texel -> (triangle, barycentrics) map of the mesh's UV layout (cached in-memory per UV/tri/size)."""
    uvs = np.ascontiguousarray(uvs, np.float64)
    tris = np.ascontiguousarray(tris, np.int64)
    key = (uvs.shape, tris.shape, int(size), hash(uvs.tobytes()), hash(tris.tobytes()))
    with _UV_BAKE_LOCK:
        cached = _UV_BAKE_CACHE.get(key)
    if cached is not None:
        return cached
    tri_id, bary = rasterize(uvs[:, 0] % 1 * size, uvs[:, 1] % 1 * size, np.zeros(len(uvs)), tris, size)
    tri_id.flags.writeable = False
    bary.flags.writeable = False
    with _UV_BAKE_LOCK:
        if len(_UV_BAKE_CACHE) >= 8:
            _UV_BAKE_CACHE.pop(next(iter(_UV_BAKE_CACHE)))
        _UV_BAKE_CACHE[key] = (tri_id, bary)
    return tri_id, bary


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
