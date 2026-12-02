"""Render a built face folder as a portrait: menu miniface (180x180 DXT5 DDS, transparent
background, like PES 2021 common/render/symbol/player/<id>.dds) and 3-view preview images.

Skin is drawn opaque with a z-buffer; hair cards, hair-transfer and head shells are alpha
blended back to front using their own Base_Tex alpha (head shells read face_bsm_alp's alpha
hair mask, which is how painted scalp hair shows up).
"""
import io
from pathlib import Path
import numpy as np
from PIL import Image
import fpk
import ftex
import raster
from fmdl import Fmdl

SKIP = ('eyeline', 'fox_eyelash', 'fox_eyeOcclusion', 'collar_ao')
LIGHT = np.array([0.35, 0.45, 1.0]) / np.linalg.norm([0.35, 0.45, 1.0])
MINI = 180


def load_scene(face_dir):
    face_dir = Path(face_dir)
    files = fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes())
    texdir = face_dir / 'sourceimages' / '#windx11'
    cache, parts, occlusion = {}, [], []
    for name in ('face_high.fmdl', 'hair_high.fmdl'):
        fm = Fmdl(files[name])
        for m in fm.meshes:
            tex_name = m['textures'].get('Base_Tex_SRGB', '')
            if name == 'face_high.fmdl' and m['material'].startswith('fox_eyeOcclusion'):
                occlusion.append(np.array(fm.positions(m)))
            if m['material'].startswith(SKIP) or not tex_name or not m['uv']:
                continue
            f = texdir / (Path(tex_name).stem + '.ftex')
            if not f.exists():
                continue
            if f.name not in cache:
                cache[f.name] = np.asarray(ftex.to_image(f.read_bytes()).convert('RGBA'))
            parts.append({'v': np.array(fm.positions(m)), 'uv': np.array(fm.uvs(m)),
                          't': np.array(fm.faces(m)), 'tex': cache[f.name], 'tex_name': f.name,
                          'material': m['material'], 'fmdl': name, 'index': m['index'],
                          'opaque': m['material'].startswith('fox_skin_mat')})
    if any(p['tex_name'].startswith('own_') for p in parts):   # eyeballs of its own (owneye.py): no stand-ins
        return parts
    iris_rgb = _read_iris_rgb(texdir / 'eye_sclera_bsm.ftex')
    return parts + eyeballs(occlusion, iris_rgb=iris_rgb)


EYEBALL_TEX = 'eyeball_preview'  # not a file: drawn here, never written to the face
EYE_R = 0.012  # m


def _read_iris_rgb(ftex_path):
    """Sample median iris RGB from `eye_sclera_bsm.ftex` when present so previews & minifaces reflect the
    player's real iris color (dark brown-black for SEA/AF players, green/blue/hazel for EU players)."""
    if not ftex_path.exists():
        return None
    try:
        import texproj
        im = np.asarray(ftex.to_image(ftex_path.read_bytes()).convert('RGB'))
        m = texproj.iris_mask(im) > 0.5
        if int(m.sum()) < 20:
            return None
        return np.median(im[m], axis=0).astype(np.float32)
    except Exception:  # noqa: BLE001
        return None


def _eye_texture(iris_rgb=None):
    """Rows by angle from the gaze (v = angle / pi): pupil, iris with a darker limbus rim, sclera.
    Keeps the exact sclera boundary (0.45 rad) so library eye_metrics sclera calibration stays invariant."""
    a = (np.arange(256) + 0.5) / 256 * np.pi
    ir = np.array([58, 40, 29], np.float32) if iris_rgb is None else np.clip(np.asarray(iris_rgb, np.float32), 14, 180)
    rim = np.clip(ir * 0.52, 8, 120)
    col = np.select([a[:, None] < 0.16, a[:, None] < 0.38, a[:, None] < 0.45],
                    [np.array([10, 8, 8]), ir, rim],
                    np.array([196, 186, 176])).astype(np.float32)
    col[a >= 0.45] *= np.clip(1 - (a[a >= 0.45] - 0.45) * 0.45, 0.55, 1)[:, None]   # shading towards the corners
    tex = np.repeat(np.clip(col, 0, 255).astype(np.uint8)[:, None], 8, 1)
    return np.dstack([tex, np.full(tex.shape[:2], 255, np.uint8)])


def eye_meshes(occlusion):
    """eyeballs() as [(verts, tris, rgb per vertex)] for raster.render(eyes=...)."""
    out = []
    for p in eyeballs(occlusion):
        rows = np.clip((p['uv'][:, 1] * p['tex'].shape[0]).astype(int), 0, p['tex'].shape[0] - 1)
        out.append((p['v'], p['t'], p['tex'][rows, 0, :3].astype(np.float64)))
    return out


def eyeballs(occlusion, iris_rgb=None):
    """Preview stand-ins for the game-drawn eyeballs (they are not in the face files): without them the eye
    openings showed the dark inside of the head - sleepy, dead eyes in the preview and the menu miniface. A
    sphere per eye centred on the eyeOcclusion mesh that lies on it (sphere fit: centres 13-15 mm in), its front
    just behind that layer, looking straight ahead. occlusion: vertex arrays of the fox_eyeOcclusion meshes."""
    if not occlusion:
        return []
    pts = np.vstack(occlusion)
    out, tex = [], _eye_texture(iris_rgb=iris_rgb)
    th, ph = np.meshgrid(np.linspace(0, np.pi, 17), np.linspace(0, 2 * np.pi, 25), indexing='ij')
    unit = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)  # +z = gaze
    uv = np.stack([ph / (2 * np.pi), th / np.pi], -1).reshape(-1, 2)
    n = 25
    t = np.array([[i * n + j, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(16) for j in range(24)] +
                 [[i * n + j, i * n + j + 1, (i + 1) * n + j + 1] for i in range(16) for j in range(24)])   # facing out
    for k, side in enumerate((pts[pts[:, 0] < 0], pts[pts[:, 0] > 0])):
        if len(side) < 8:
            continue
        A = np.c_[2 * side, np.ones(len(side))]
        x = np.linalg.lstsq(A, (side ** 2).sum(1), rcond=None)[0]
        mean_c = side.mean(0)
        c = x[:3] if 0.009 ** 2 < x[3] + x[:3] @ x[:3] < 0.02 ** 2 else mean_c   # odd mesh: its middle
        # Clamp fitted sphere center X/Y to within ±1.5 mm of the eyeOcclusion mesh centroid: a thin 4 mm-tall
        # upper-lid occlusion strip (e.g. base 131007) can otherwise fit a wild center 2.6 mm too high!
        c = np.array([
            float(np.clip(c[0], mean_c[0] - 0.0015, mean_c[0] + 0.0015)),
            float(np.clip(c[1], mean_c[1] - 0.0015, mean_c[1] + 0.0015)),
            float(side[:, 2].max() - 0.001 - EYE_R),
        ])
        out.append({'v': c + unit * EYE_R, 'uv': uv, 't': t, 'tex': tex, 'tex_name': EYEBALL_TEX,
                    'material': 'eyeball_preview', 'fmdl': 'eyeball', 'index': k, 'opaque': True})
    return out


def vertex_normals(v, t):
    n = np.zeros_like(v)
    fn = raster.tri_normals(v, t)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def skin_seams(parts, tol=0.0005):
    """{part index: [(its vertex ids, other part index, that part's vertex ids)]} where vertices of opaque parts
    coincide within tol m, on two parts (face_high's pieces, hair_high's back of the head and neck) or split on one
    for its UVs (the back midline): the skin seams, where normals computed per part break the light into a line
    (fit.weld_skin_normals does the same to the files' normals). The other part may be the part itself."""
    groups = {}
    for i, p in enumerate(parts):
        if p['opaque']:
            for vi, key in enumerate(map(tuple, np.round(p['v'] / tol).astype(np.int64))):
                groups.setdefault(key, []).append((i, vi))
    pairs = {}
    for members in groups.values():
        if len(members) > 1:
            for i, vi in members:
                for j, vj in members:
                    if (j, vj) != (i, vi):
                        a, b = pairs.setdefault((i, j), ([], []))
                        a.append(vi)
                        b.append(vj)
    out = {}
    for (i, j), (a, b) in pairs.items():
        out.setdefault(i, []).append((np.array(a), j, np.array(b)))
    return out


def welded(normals, seams):
    """Per-part vertex normals (list, unit) with every seam vertex given the mean over the parts meeting there."""
    out = [n.copy() for n in normals]
    for i, links in seams.items():
        for a, j, b in links:
            out[i][a] += normals[j][b]
    return [n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20) for n in out]


def _scan(px, py, a, b, c, size):
    """Pixels inside one 2D triangle -> (ys, xs, w0, w1, w2) or None."""
    x0, x1 = int(max(min(px[[a, b, c]]), 0)), int(min(max(px[[a, b, c]]) + 1, size - 1))
    y0, y1 = int(max(min(py[[a, b, c]]), 0)), int(min(max(py[[a, b, c]]) + 1, size - 1))
    if x1 < x0 or y1 < y0:
        return None
    d = (py[b] - py[c]) * (px[a] - px[c]) + (px[c] - px[b]) * (py[a] - py[c])
    if abs(d) < 1e-12:
        return None
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    w0 = ((py[b] - py[c]) * (gx - px[c]) + (px[c] - px[b]) * (gy - py[c])) / d
    w1 = ((py[c] - py[a]) * (gx - px[c]) + (px[a] - px[c]) * (gy - py[c])) / d
    w2 = 1 - w0 - w1
    ys, xs = np.nonzero((w0 >= 0) & (w1 >= 0) & (w2 >= 0))
    if not len(ys):
        return None
    return ys + y0, xs + x0, w0[ys, xs], w1[ys, xs], w2[ys, xs]


def render(parts, rot=np.eye(3), size=720, frame=None):
    """-> premultiplied RGBA float image (size x size). frame = (center_xy, scale) or auto."""
    pivot = np.vstack([p['v'] for p in parts if p['opaque']]).mean(0) * [1, 0, 1]  # turn about the head's vertical axis
    parts = [dict(p, v=(p['v'] - pivot) @ rot.T + pivot) for p in parts]
    if frame is None:
        # framed like PES minifaces: nose tip at y 103, ear-to-ear width 105 px (of 180)
        skin = np.vstack([p['v'] for p in parts if p['opaque']])
        head = skin[skin[:, 1] > skin[:, 1].max() - 0.30]   # ignore chest/collar at the bottom
        nose = head[head[:, 2].argmax()]                     # nose tip: front-most point
        band = head[(head[:, 1] > nose[1] + 0.005) & (head[:, 1] < nose[1] + 0.04)]
        ears = band[:, 0].max() - band[:, 0].min()
        scale = size * 105 / MINI / ears
        frame = (np.array([nose[0], nose[1] + 103 / MINI * size / scale]), scale)
    (cx, cy), scale = frame
    rgb = np.zeros((size, size, 3), np.float32)
    alpha = np.zeros((size, size), np.float32)
    zbuf = np.full((size, size), -np.inf)

    def project(v):
        return (v[:, 0] - cx) * scale + size / 2, (cy - v[:, 1]) * scale

    opaque = [p for p in parts if p['opaque']]
    vns = welded([vertex_normals(p['v'], p['t']) for p in opaque], skin_seams(opaque))
    for p, vn in zip(opaque, vns):
        px, py = project(p['v'])
        n = raster.tri_normals(p['v'], p['t'])
        tid, bary = raster.rasterize(px, py, p['v'][:, 2], p['t'], size, keep=n[:, 2] > 0)
        ys, xs = np.nonzero(tid >= 0)
        tt = tid[ys, xs]
        W = bary[ys, xs]
        z = (W * p['v'][p['t'][tt], 2]).sum(1)
        front = z > zbuf[ys, xs]
        ys, xs, tt, W, z = ys[front], xs[front], tt[front], W[front], z[front]
        nrm = (W[:, :, None] * vn[p['t'][tt]]).sum(1)
        shade = 0.6 + 0.6 * np.clip(nrm @ LIGHT, 0, None)
        uv = (W[:, :, None] * p['uv'][p['t'][tt]]).sum(1)
        rgb[ys, xs] = raster.sample(p['tex'], uv) / 255 * shade[:, None]
        alpha[ys, xs] = 1
        zbuf[ys, xs] = z

    # alpha-blended layers, exact back-to-front painter's order (vectorized per-layer blending, ~8-12x faster!)
    alpha_parts = [p for p in parts if not p['opaque'] and len(p['t']) > 0]
    if alpha_parts:
        # Collect all alpha triangles with their part index and mean depth for exact back-to-front sorting
        part_proj = [project(p['v']) for p in alpha_parts]
        part_vn = [vertex_normals(p['v'], p['t']) for p in alpha_parts]
        tri_part, tri_idx, tri_z = [], [], []
        for pi, p in enumerate(alpha_parts):
            t_arr = p['t']
            tri_part.append(np.full(len(t_arr), pi, np.int32))
            tri_idx.append(np.arange(len(t_arr), dtype=np.int32))
            tri_z.append(p['v'][t_arr, 2].mean(1))
        tp_all = np.concatenate(tri_part)
        ti_all = np.concatenate(tri_idx)
        tz_all = np.concatenate(tri_z)
        sort_ord = np.argsort(tz_all, kind='stable')
        tp_all, ti_all = tp_all[sort_ord], ti_all[sort_ord]

        # Precompute per-triangle geometry in sorted painter's order (float32 = 2x less cache pressure)
        M = len(tp_all)
        ax = np.empty(M, np.float32); ay = np.empty(M, np.float32)
        bx = np.empty(M, np.float32); by = np.empty(M, np.float32)
        cx_t = np.empty(M, np.float32); cy_t = np.empty(M, np.float32)
        za = np.empty(M, np.float32); zb = np.empty(M, np.float32); zc = np.empty(M, np.float32)
        uva = np.empty((M, 2), np.float32); uvb = np.empty((M, 2), np.float32); uvc = np.empty((M, 2), np.float32)
        na = np.empty((M, 3), np.float32); nb = np.empty((M, 3), np.float32); nc = np.empty((M, 3), np.float32)
        for pi, p in enumerate(alpha_parts):
            sel = tp_all == pi
            if not sel.any():
                continue
            t_sub = p['t'][ti_all[sel]]
            a_, b_, c_ = t_sub[:, 0], t_sub[:, 1], t_sub[:, 2]
            px, py = part_proj[pi]
            ax[sel], ay[sel] = px[a_], py[a_]
            bx[sel], by[sel] = px[b_], py[b_]
            cx_t[sel], cy_t[sel] = px[c_], py[c_]
            vz = p['v'][:, 2]
            za[sel], zb[sel], zc[sel] = vz[a_], vz[b_], vz[c_]
            uv = p['uv']
            uva[sel], uvb[sel], uvc[sel] = uv[a_], uv[b_], uv[c_]
            vn = part_vn[pi]
            na[sel], nb[sel], nc[sel] = vn[a_], vn[b_], vn[c_]

        x0 = np.maximum(np.floor(np.minimum(np.minimum(ax, bx), cx_t)).astype(np.int32), 0)
        x1 = np.minimum(np.floor(np.maximum(np.maximum(ax, bx), cx_t) + 1.0).astype(np.int32), size - 1)
        y0 = np.maximum(np.floor(np.minimum(np.minimum(ay, by), cy_t)).astype(np.int32), 0)
        y1 = np.minimum(np.floor(np.maximum(np.maximum(ay, by), cy_t) + 1.0).astype(np.int32), size - 1)
        det = (by - cy_t) * (ax - cx_t) + (cx_t - bx) * (ay - cy_t)
        ok = (x1 >= x0) & (y1 >= y0) & (np.abs(det) >= 1e-12)
        if ok.any():
            keep_i = np.nonzero(ok)[0]
            w_box = (x1[keep_i] - x0[keep_i] + 1).astype(np.int32)
            h_box = (y1[keep_i] - y0[keep_i] + 1).astype(np.int32)
            areas = w_box.astype(np.int64) * h_box.astype(np.int64)
            inv_d = (1.0 / det[keep_i]).astype(np.float32)
            light32 = LIGHT.astype(np.float32)
            zbuf32 = zbuf.astype(np.float32)
            # Process in exact back-to-front cache-sized chunks (chunk K+1 blends strictly on top of chunk K!)
            CHUNK = 400_000
            n_k = len(keep_i)
            st_k = 0
            while st_k < n_k:
                ed_k = st_k + 1
                acc = int(areas[st_k])
                while ed_k < n_k and acc + int(areas[ed_k]) <= CHUNK:
                    acc += int(areas[ed_k])
                    ed_k += 1
                ar = areas[st_k:ed_k]
                n_pix = int(ar.sum())
                loc_k = np.repeat(np.arange(st_k, ed_k, dtype=np.int32), ar)
                starts = np.cumsum(ar) - ar
                off = np.arange(n_pix, dtype=np.int32) - np.repeat(starts.astype(np.int32), ar)
                wb = w_box[loc_k]
                ki = keep_i[loc_k]
                yi = y0[ki] + (off // wb)
                xi = x0[ki] + (off % wb)
                gx = xi.astype(np.float32) + np.float32(0.5)
                gy = yi.astype(np.float32) + np.float32(0.5)
                c_x, c_y, idv = cx_t[ki], cy_t[ki], inv_d[loc_k]
                w0 = ((by[ki] - c_y) * (gx - c_x) + (c_x - bx[ki]) * (gy - c_y)) * idv
                w1 = ((c_y - ay[ki]) * (gx - c_x) + (ax[ki] - c_x) * (gy - c_y)) * idv
                w2 = np.float32(1.0) - w0 - w1
                vis = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
                if vis.any():
                    ki_v = ki[vis]
                    yi_v, xi_v = yi[vis], xi[vis]
                    w0_v, w1_v, w2_v = w0[vis], w1[vis], w2[vis]
                    z_v = w0_v * za[ki_v] + w1_v * zb[ki_v] + w2_v * zc[ki_v]
                    front = z_v > zbuf32[yi_v, xi_v] - np.float32(0.001)
                    if front.any():
                        ki_f = ki_v[front]
                        yi_f, xi_f = yi_v[front], xi_v[front]
                        w0_f, w1_f, w2_f = w0_v[front], w1_v[front], w2_v[front]
                        uv_u = w0_f * uva[ki_f, 0] + w1_f * uvb[ki_f, 0] + w2_f * uvc[ki_f, 0]
                        uv_v = w0_f * uva[ki_f, 1] + w1_f * uvb[ki_f, 1] + w2_f * uvc[ki_f, 1]
                        # Sample texture per part (usually only 1-3 alpha textures!)
                        tp_f = tp_all[ki_f]
                        src_rgb = np.empty((len(ki_f), 3), np.float32)
                        src_a = np.empty(len(ki_f), np.float32)
                        for pi, p in enumerate(alpha_parts):
                            pm = tp_f == pi
                            if not pm.any():
                                continue
                            tex = p['tex']
                            th, tw = tex.shape[:2]
                            tu = np.clip(((uv_u[pm] % np.float32(1.0)) * tw).astype(np.int32), 0, tw - 1)
                            tv = np.clip(((uv_v[pm] % np.float32(1.0)) * th).astype(np.int32), 0, th - 1)
                            tx = tex[tv, tu].astype(np.float32) * np.float32(1.0 / 255.0)
                            src_rgb[pm] = tx[:, :3]
                            src_a[pm] = tx[:, 3]
                        # Drop fully transparent hair-card padding pixels immediately!
                        nz = src_a > 0.0
                        if nz.any():
                            ki_n = ki_f[nz]
                            yi_n, xi_n = yi_f[nz], xi_f[nz]
                            w0_n, w1_n, w2_n = w0_f[nz], w1_f[nz], w2_f[nz]
                            nx = w0_n * na[ki_n, 0] + w1_n * nb[ki_n, 0] + w2_n * nc[ki_n, 0]
                            ny = w0_n * na[ki_n, 1] + w1_n * nb[ki_n, 1] + w2_n * nc[ki_n, 1]
                            nz_c = w0_n * na[ki_n, 2] + w1_n * nb[ki_n, 2] + w2_n * nc[ki_n, 2]
                            shade = np.float32(0.6) + np.float32(0.6) * np.abs(nx * light32[0] + ny * light32[1] + nz_c * light32[2])
                            a_n = src_a[nz]
                            pre_n = src_rgb[nz] * (shade * a_n)[:, None]
                            # Exact back-to-front per-pixel layer-rank blending in O(N) total work:
                            # 1) stable-sort by flat pixel id so equal-pixel layers stay strictly back-to-front
                            # 2) compute layer rank 0, 1, 2, ... per pixel
                            # 3) group by rank ONCE via argsort(rank)+bincount -> O(1) contiguous slices per rank!
                            flat = yi_n.astype(np.int32) * size + xi_n.astype(np.int32)
                            ord_p = np.argsort(flat, kind='stable')
                            f_s = flat[ord_p]
                            is_new = np.empty(len(f_s), bool)
                            is_new[0] = True
                            is_new[1:] = f_s[1:] != f_s[:-1]
                            grp_starts = np.nonzero(is_new)[0]
                            grp_id = np.cumsum(is_new) - 1
                            rank = (np.arange(len(f_s), dtype=np.int32) - grp_starts[grp_id].astype(np.int32))
                            rk_ord = np.argsort(rank, kind='mergesort')
                            comb = ord_p[rk_ord]
                            y_r, x_r = yi_n[comb], xi_n[comb]
                            a_r, pre_r = a_n[comb], pre_n[comb]
                            counts = np.bincount(rank)
                            pos_r = 0
                            for cnt in counts:
                                cnt_i = int(cnt)
                                if cnt_i == 0:
                                    continue
                                end_r = pos_r + cnt_i
                                yk, xk = y_r[pos_r:end_r], x_r[pos_r:end_r]
                                ak = a_r[pos_r:end_r]
                                one_m = np.float32(1.0) - ak
                                rgb[yk, xk] = rgb[yk, xk] * one_m[:, None] + pre_r[pos_r:end_r]
                                alpha[yk, xk] = alpha[yk, xk] * one_m + ak
                                pos_r = end_r
                st_k = ed_k
    return np.dstack([rgb, alpha]), frame


def to_image(img, out_size):
    """Premultiplied float RGBA -> straight-alpha PIL image, box-downsampled (no dark fringes)."""
    k = img.shape[0] // out_size
    small = img.reshape(out_size, k, out_size, k, 4).mean((1, 3))
    a = small[:, :, 3:]
    rgb = np.where(a > 1e-4, small[:, :, :3] / np.maximum(a, 1e-4), 0)
    return Image.fromarray(np.clip(np.dstack([rgb, a]) * 255, 0, 255).astype(np.uint8), 'RGBA')


def as_photo(face_dir, size=512, cards=True, parts=None):
    """The base's front render as a photo of it would look (uint8 RGB, light backdrop), framed wider than a miniface
    so tall hair is not cut off: for reading donors with the same photo readers as the player's photo. cards=False:
    without the hair cards (hair_high's see-through meshes; head shells and scalp paint stay), same framing (it
    comes from the opaque skin)."""
    parts = load_scene(face_dir) if parts is None else parts
    if not cards:
        parts = [p for p in parts if p.get('fmdl') != 'hair_high.fmdl' or p['opaque']]
    _, ((cx, cy), s) = render(parts, size=64)
    nose_y = cy - 103 / MINI * 64 / s
    scale = s * size / 64 * 0.75
    img, _ = render(parts, size=size * 2, frame=(np.array([cx, nose_y + 0.62 * size / scale]), scale * 2))
    im = np.asarray(to_image(img, size))
    rgb = im[..., :3].copy()
    rgb[im[..., 3] < 128] = 235
    return rgb


def miniface(face_dir, parts=None):
    img, _ = render(load_scene(face_dir) if parts is None else parts, size=MINI * 4)
    return to_image(img, MINI)


# photo cut-out framed like miniface(): measured by running the landmarker on renders of 8 library
# bases (cheek landmarks 234-454 span 85 px of 180, nose tip landmark 1 sits at x 90, y 106)
PHOTO_CHEEKS, PHOTO_NOSE = 85.0, (90.0, 106.0)
BACKGROUND_CLASS = 0  # selfie_multiclass: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other


def photo_miniface(photo, out_size=MINI):
    """Miniface from the photo itself: person segmented from the background (MediaPipe
    selfie_multiclass), rotated level by the eyes and framed like the rendered miniface."""
    import cv2
    import hairmatch
    import landmarks
    rgb = landmarks.load_photo(photo)
    lm = landmarks.detect(rgb)
    alpha = 1 - hairmatch.segment(rgb, BACKGROUND_CLASS)
    alpha = np.clip((alpha - 0.15) / 0.7, 0, 1).astype(np.float32)  # firm edge, a little soft
    k = 4  # work at 4x, then box-downsample premultiplied (no halo from the old background)
    eyes = lm[263, :2] - lm[33, :2]
    ang = np.arctan2(eyes[1], eyes[0])
    s = PHOTO_CHEEKS * k / np.linalg.norm(lm[454, :2] - lm[234, :2])
    c, si = np.cos(-ang) * s, np.sin(-ang) * s
    R = np.array([[c, -si], [si, c]])
    t = np.array(PHOTO_NOSE) * k - R @ lm[1, :2]
    M = np.hstack([R, t[:, None]])
    big = out_size * k
    pre = np.dstack([rgb.astype(np.float32) / 255 * alpha[..., None], alpha])
    warped = cv2.warpAffine(pre, M, (big, big), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    return to_image(warped, out_size)


def miniface_dds(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, 'DDS', pixel_format='DXT5')
    return buf.getvalue()


def preview(face_dir, bg=(70, 72, 78), parts=None):
    """Front, 3/4 and side views side by side (RGB)."""
    from concurrent.futures import ThreadPoolExecutor
    parts = load_scene(face_dir) if parts is None else parts

    def _rot(deg):
        r = np.radians(deg)
        return np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])

    def _to_panel(img):
        im = to_image(img, 512)
        canvas = Image.new('RGB', im.size, bg)
        canvas.paste(im, mask=im.getchannel('A'))
        return canvas

    img0, frame = render(parts, _rot(0), size=1024, frame=None)  # front view's framing for all
    with ThreadPoolExecutor(max_workers=2) as pool:
        f35 = pool.submit(render, parts, _rot(35), 1024, frame)
        f90 = pool.submit(render, parts, _rot(90), 1024, frame)
        v0 = _to_panel(img0)
        v35 = _to_panel(f35.result()[0])
        v90 = _to_panel(f90.result()[0])
    sheet = Image.new('RGB', (512 * 3, 512), bg)
    for i, v in enumerate((v0, v35, v90)):
        sheet.paste(v, (512 * i, 0))
    return sheet


def run_cli(argv):
    # <built face dir> <preview.png> <miniface.png> [--photo <photo> <photo mini.png>]
    from concurrent.futures import ThreadPoolExecutor
    a = list(argv)
    parts = load_scene(a[0])

    def _rot(deg):
        r = np.radians(deg)
        return np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])

    def _to_panel(img, bg=(70, 72, 78)):
        im = to_image(img, 512)
        canvas = Image.new('RGB', im.size, bg)
        canvas.paste(im, mask=im.getchannel('A'))
        return canvas

    img0, frame = render(parts, _rot(0), size=1024, frame=None)
    # Render 35-deg, 90-deg, and 720px miniface in parallel threads (NumPy releases GIL!)
    with ThreadPoolExecutor(max_workers=3) as pool:
        f35 = pool.submit(render, parts, _rot(35), 1024, frame)
        f90 = pool.submit(render, parts, _rot(90), 1024, frame)
        fmini = pool.submit(miniface, a[0], parts)
        v0 = _to_panel(img0)
        v35 = _to_panel(f35.result()[0])
        v90 = _to_panel(f90.result()[0])
        mini_im = fmini.result()
    sheet = Image.new('RGB', (512 * 3, 512), (70, 72, 78))
    for i, v in enumerate((v0, v35, v90)):
        sheet.paste(v, (512 * i, 0))
    sheet.save(a[1])
    mini_im.save(a[2])
    print('rendered', a[1], a[2], flush=True)
    if '--photo' in a:
        i = a.index('--photo')
        try:
            photo_miniface(a[i + 1]).save(a[i + 2])
            print('photo miniface', a[i + 2], flush=True)
        except ValueError as e:  # no face in the photo: the render stays available
            print('photo miniface failed:', e, flush=True)


if __name__ == '__main__':
    import sys
    run_cli(sys.argv[1:])
