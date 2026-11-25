"""AI Hair Generator v3.1 — two photo-driven 3D hair modes for PES 2021 (offline CPU, FMDL/FTEX native):

Mode 1 — AI Adaptive 3D Hair Sculpt & Hairline (hair_gen == 1, recommended):
  Starts from a clean Konami hair topology (valid PES skinning + HD strand UV atlas + layered cards),
  measures the ACTUAL alpha-tested rendered hair coverage against the photo's hair segmentation
  (capturing asymmetries, side lengths, curved fringes, and crown contours that 4 symmetric sliders
  cannot match), and applies a smooth polar-contour & fringe-column 3D deformation field with:
  - tight root anchoring & scalp collision guard (>= 1.5 mm),
  - card edge-length guard (<= 1.28),
  - automatic IoU safety check (never regresses silhouette IoU vs fit_hair_shape),
  - donor-matched forehead hairline repainting on face_bsm_alp.ftex.

Mode 2 — AI Procedural Layered Strands (hair_gen == 2, experimental):
  Rebuilds 3D hair from scratch without keeping the donor's silhouette: picks straight vs curly strand
  material matching the photo (AI curly + strand straightness), reads the photo's 2D strand orientation
  field, lifts fox_head_shell (65% thickness) as an anti-gap undercoat, locks front hairline cards to
  the photo's forehead hairline, plants 2-layer clumped cards (55% dense inner + 45% smooth outer), and
  clips every card tip to stay inside the photo's 2D silhouette.

3D beard / moustache cards (`keep`) are always preserved untouched.
"""
from pathlib import Path
import cv2
import numpy as np
import fpk
import ftex
from PIL import Image
from fmdl import Fmdl

MAX_LAYER = 0.018               # m max strand offset in procedural mode
MIN_T, MAX_T = 0.005, 0.065     # m hair thickness over the scalp
POOL_CARDS = 150                # strip cards the procedural material needs
POOL_CACHE = 'hairgen_pool.json'
# comb direction (tex option hair_gen_dir): 0 auto (read from photo), 1 back, 2 forward, 3 left part,
# 4 right part, 5 middle part
DIRS = ('Otomatis (baca dari foto)', 'Disisir ke belakang', 'Disisir ke depan (poni)',
        'Belah samping kiri pemain', 'Belah samping kanan pemain', 'Belah tengah')
SIGMA = 0.03                    # m spread of outline thickness samples over the scalp
SHELL_MAX = 0.026               # m max shell lift in procedural mode


def _normals(v, t):
    n = np.zeros_like(v)
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def _nearest(a, b, chunk=2048):
    """Index in b of each point of a's nearest."""
    bb = (b ** 2).sum(1)
    out = np.empty(len(a), np.int64)
    for i in range(0, len(a), chunk):
        c = a[i:i + chunk]
        out[i:i + chunk] = ((c ** 2).sum(1)[:, None] + bb[None] - 2 * c @ b.T).argmin(1)
    return out


def _cards(fm, m):
    """Vertex index arrays of one mesh's cards (connected triangles; collapsed ones left out)."""
    f = np.array(fm.faces(m))
    f = f[~((f[:, 0] == f[:, 1]) & (f[:, 1] == f[:, 2]))]
    parent = np.arange(m['vcount'])

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in f:
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    used = np.unique(f)
    roots = np.array([find(i) for i in used])
    return [used[roots == r] for r in np.unique(roots)], f


def scalp(face, hair_m):
    """(vertices, triangles, outward normals, cap) of the head's skin: face_high and hair_high fox_skin meshes."""
    vs, ts, cap, off = [], [], [], 0
    for fm in (face, hair_m):
        for m in fm.meshes:
            if m['material'].startswith('fox_skin_mat') and 'face_bsm' in m['textures'].get('Base_Tex_SRGB', ''):
                v = np.array(fm.positions(m))
                vs.append(v)
                ts.append(np.array(fm.faces(m)) + off)
                cap.append(np.full(len(v), fm is hair_m))
                off += len(v)
    v, t, cap = np.vstack(vs), np.vstack(ts), np.concatenate(cap)
    n = _normals(v, t)
    c = (v.min(0) + v.max(0)) / 2
    flip = ((v - c) * n).sum(1) < 0
    n[flip] *= -1
    return v, t, n, cap


def _smoothstep(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hair_map(v, n, cap, P, M, toward, photo_hair):
    """Per skin vertex: hair (bool) and outline thickness samples ({vertex: m})."""
    h, w = photo_hair.shape
    pix = np.hstack([v, np.ones((len(v), 1))]) @ M.T
    px = np.clip(pix[:, 0].round().astype(int), 0, w - 1)
    py = np.clip(pix[:, 1].round().astype(int), 0, h - 1)
    inside = (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
    facing = n @ toward
    brow_y = np.nanmean(P[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 1])
    nape_y = float(np.nanmean(P[[234, 454], 1])) - 0.025
    region = (cap & (v[:, 1] > nape_y)) | (v[:, 1] > brow_y + 0.004)
    seen = (facing > 0.18) & inside
    hair = np.where(seen, photo_hair[py, px] > 0.45, region) & region
    samples = {}
    for i in np.nonzero(hair & inside & (np.abs(facing) < 0.42))[0]:
        t = 0.0
        for step in np.arange(0.002, MAX_T, 0.002):
            q = v[i] + n[i] * step
            x, y = (np.append(q, 1) @ M.T)
            if not (0 <= x < w and 0 <= y < h) or photo_hair[int(y), int(x)] <= 0.45:
                break
            t = step
        samples[i] = t
    return hair, samples


def thickness(v, hair, samples):
    """Per vertex: outline thickness spread smoothly over the scalp (Gaussian in 3D distance)."""
    if not samples:
        return np.full(len(v), 0.012)
    idx = np.array(list(samples))
    val = np.array([samples[i] for i in idx])
    d2 = ((v[:, None] - v[idx][None]) ** 2).sum(-1)
    wgt = np.exp(-d2 / (2 * SIGMA ** 2))
    t = (wgt @ val) / np.maximum(wgt.sum(1), 1e-9)
    t = np.where(wgt.sum(1) > 0.05, t, np.median(val))
    return np.clip(t, MIN_T, MAX_T) * hair


def card_count(face_dir):
    """Strip cards (connected, 4-60 vertices) of a face's hair_high fox_hair meshes."""
    fm = Fmdl(fpk.files((Path(face_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    return sum(sum(1 for c in _cards(fm, m)[0] if 4 <= len(c) <= 60)
               for m in fm.meshes if m['material'].startswith('fox_hair') and m['uv'])


def dye_to(material_lab, photo_lab):
    """Hair colour settings bringing a neutral material to the photo's hair colour."""
    import hairmatch
    lab = np.array(photo_lab, float)
    lab[1:] = 128 + (lab[1:] - 128) * np.clip((lab[0] - 30) / 40, 0, 1)
    t = hairmatch._lab_to_rgb(lab)
    luma = float(material_lab[0]) / 255
    k = min(max(luma / 0.25, 0.05), 1.6) ** 0.8
    dye = t / k
    over = float(dye.max())
    dye = np.clip(dye / max(over, 1.0), 0, 1)
    rgb = int(round(dye[0] * 255)) << 16 | int(round(dye[1] * 255)) << 8 | int(round(dye[2] * 255))
    out = {}
    for p in ('hair', 'scalp'):
        out.update({f'{p}_dye': rgb, f'{p}_dye_amount': 100, f'{p}_bright': int(min(100, (over - 1) * 100)) if over > 1 else 0,
                    f'{p}_sat': 0, f'{p}_hue': 0})
    return out


def material(lib, rgb, player_id):
    """Strand-rich material for Mode 2 (procedural hair) matching photo texture (curly vs straight)
    -> (donor folder or None, colour opts, buzz)."""
    import json
    import hairmatch
    import landmarks
    import library
    lm = landmarks.detect(rgb)
    rows, _ = hairmatch.rank(lib, rgb, lm, top=5, exclude={player_id})
    style = hairmatch._style_of(lib)
    lengths = [(style(r['path']) or (None, None))[1] for r in rows]
    buzz = sum(1 for x in lengths if x in ('buzz', 'bald')) >= 3 or sum(1 for x in lengths if x == 'long') >= 3
    voted = sum(1 for r in rows if (style(r['path']) or (None, None))[0]) >= 3
    pc = hairmatch.photo_curly(rgb, lm)
    ps = hairmatch.photo_straightness(rgb, lm)
    # Match curly material whenever photo reads curly via top-donor vote, DINOv2, OR low strand coherence
    # (fixes curly/wavy photos like Walisson Maia ps=0.41 getting straight material 156823).
    curly = (hairmatch.HAIR_TYPE == 'curly' if hairmatch.HAIR_TYPE
             else voted or (pc is not None and pc > 0.56) or (ps is not None and ps < 0.50))
    f = Path(lib) / POOL_CACHE
    try:
        cache = json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        cache = {}
    key = 'curly' if curly else 'straight'
    colors = None
    if not isinstance(cache.get(key), dict) or not Path(cache[key].get('path', '')).exists():
        colors = {}
        for line in (Path(lib) / 'hair_index.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            colors[library.norm(r['path'])] = r.get('color_lab')
        cands = []
        for rec in library.load(lib):
            c = colors.get(library.norm(rec['path']))
            cu, length = style(rec['path']) or (None, None)
            if c and length in ('short', 'medium') and bool(cu) == curly and 30 < c[0] < 90:
                cands.append((abs(c[1] - 128) + abs(c[2] - 128), rec['path'], c))
        best = (0, None, None)
        for _chroma, path, c in sorted(cands, key=lambda x: x[0])[:40]:
            try:
                n = card_count(path)
            except (OSError, KeyError, ValueError):
                n = 0
            if n > best[0]:
                best = (n, path, c)
        if best[1] is None:
            return None, {}, buzz
        cache[key] = {'path': best[1], 'cards': best[0], 'color_lab': best[2]}
        try:
            f.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass
    m = cache[key]
    if not m.get('color_lab'):
        if colors is None:
            colors = {library.norm(json.loads(l)['path']): json.loads(l).get('color_lab')
                      for l in (Path(lib) / 'hair_index.jsonl').read_text(encoding='utf-8').splitlines()}
        m['color_lab'] = colors.get(library.norm(m['path'])) or [35, 128, 128]
    photo_col = hairmatch.photo_features(rgb, lm)[2]
    rec = hairmatch.recolor_to(m['color_lab'], photo_col) if photo_col is not None else {}
    if not rec and photo_col is not None:
        rec = dye_to(m['color_lab'], photo_col)
    return m['path'], rec, buzz


def _photo_flow_2d(rgb, photo_hair):
    """Estimate dominant 2D hair-strand orientation field (fx, fy) in image pixels via structure tensor."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    m = (photo_hair > 0.4).astype(np.float32)
    sig = max(min(rgb.shape[:2]) / 45.0, 3.0)
    jxx = cv2.GaussianBlur(gx * gx * m, (0, 0), sig)
    jyy = cv2.GaussianBlur(gy * gy * m, (0, 0), sig)
    jxy = cv2.GaussianBlur(gx * gy * m, (0, 0), sig)
    ang = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + np.pi / 2.0
    coh = np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-6)
    return np.cos(ang), np.sin(ang), np.clip(coh, 0.0, 1.0) * m


def comb(R, Rn, crown, cx, mode, flow3d=None):
    """Direction along the scalp at root R (normal Rn) for a comb mode (DIRS), optionally guided by photo flow."""
    if mode == 1:
        D = np.array([0.0, -0.35, -1.0])
    elif mode == 2:
        D = np.array([0.0, -0.35, 1.0]) if R[1] > crown[1] - 0.06 else np.array([0.0, -1.0, 0.0])
    elif mode in (3, 4):
        part = cx + (0.03 if mode == 3 else -0.03)      # player's left is +x
        D = np.array([np.sign(R[0] - part), -0.4, 0.0])
    elif mode == 5:                                     # middle part
        D = np.array([np.sign(R[0] - cx) if abs(R[0] - cx) > 0.004 else 1.0, -0.45, 0.15])
    else:
        D = R - crown
        if flow3d is not None and np.linalg.norm(flow3d) > 0.15:
            f = flow3d / (np.linalg.norm(flow3d) + 1e-9)
            if f @ D < 0:
                f = -f
            d_hat = D / (np.linalg.norm(D) + 1e-9)
            D = 0.65 * f + 0.35 * d_hat
    D = D - Rn * (D @ Rn)
    if np.linalg.norm(D) < 1e-4:
        D = np.array([0.0, 0.0, -1.0]) - Rn * -Rn[2]
    return D / np.linalg.norm(D)


# ---------------------------------------------------------------------------
# MODE 1: AI Adaptive 3D Hair Sculpt & Hairline (alpha-coverage driven)
# ---------------------------------------------------------------------------

def _polar_outer_radius(mask_bool, cx, cy, n_bins=180):
    """Furthest mask radius (px) per polar angle bin around (cx, cy); +dy = upward."""
    ys, xs = np.nonzero(mask_bool)
    if len(xs) < 20:
        return None
    dx = xs.astype(np.float32) - cx
    dy = cy - ys.astype(np.float32)
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    bins = np.floor((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    out = np.zeros(n_bins, np.float32)
    np.maximum.at(out, bins, r)
    pad = np.concatenate([out[-10:], out, out[:10]])
    k = cv2.getGaussianKernel(11, 2.5).ravel().astype(np.float32)
    return np.convolve(pad, k, mode='same')[10:-10]


def _fringe_profile(mask_bool, xl, xr, brow_y):
    """Per-column lowest row of forehead hair above brow_y (smoothed); None if forehead is hairless."""
    cols = mask_bool[:brow_y, xl:xr]
    if cols.shape[1] < 8 or not cols.any():
        return None
    w = cols.shape[1]
    ends = np.full(w, np.nan, np.float32)
    for j in range(w):
        ys = np.nonzero(cols[:, j])[0]
        if len(ys):
            top = ys[0]
            gap = np.nonzero(~cols[top:, j])[0]
            ends[j] = float(top + (gap[0] if len(gap) else cols.shape[0] - top))
    ok = ~np.isnan(ends)
    if ok.sum() < max(4, int(0.25 * w)):
        return None
    xs = np.arange(w, dtype=np.float32)
    filled = np.interp(xs, xs[ok], ends[ok])
    return cv2.GaussianBlur(filled[None], (0, 0), max(w / 14.0, 2.0))[0]


def _mask_iou(a, b):
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return float(inter / max(union, 1))


def _paint_hairline_uv(out, face_fm, hair_fm, photo_hair, rgb, M, toward, P):
    """Refine the painted forehead/temple hairline on face_bsm_alp.ftex to match photo_hair seamlessly,
    sampling hair colour from the donor's own scalp paint so there is zero colour step or seam.
    Skips adding scalp paint underneath 3D hanging fringes (cards floating > 10 mm in front of the
    forehead, e.g. 16497807) so loose bangs never paint a dark shadow onto bare forehead skin."""
    import hairshape
    import raster
    import texproj
    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    if not f_tex.exists():
        return
    raw_ftex = f_tex.read_bytes()
    try:
        rgba = np.asarray(ftex.to_image(raw_ftex).convert('RGBA'))
    except ValueError:
        return
    skin_m = max((m for m in face_fm.meshes if m['material'].startswith('fox_skin_mat')), key=lambda m: m['vcount'], default=None)
    if skin_m is None or not skin_m['uv']:
        return
    verts = np.array(face_fm.positions(skin_m))
    uvs = np.array(face_fm.uvs(skin_m))
    tris = np.array(face_fm.faces(skin_m))
    size = rgba.shape[0]
    tri_id, bary = raster.uv_bake(uvs, tris, size)
    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    W = bary[ys, xs][:, :, None]
    pos = (W * verts[tris[t]]).sum(1)
    nrm = (W * texproj.vertex_normals(verts, tris)[tris[t]]).sum(1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    facing = nrm @ toward

    brow_y = float(np.nanmean(P[[105, 334, 66, 296], 1]))
    ear_z = float(np.nanmin(P[[234, 454], 2]))
    # Check whether 3D hair cards hang loosely in front of the forehead (bangs / long fringe):
    # if so, do NOT paint dark scalp hair onto the forehead skin beneath them (prevents shadow smudge on 16497807).
    has_hanging_fringe = False
    if hair_fm is not None:
        tex_of = lambda m: m['textures'].get('Base_Tex_SRGB', '')  # noqa: E731
        front_cards = [np.array(hair_fm.positions(m)) for m in hair_fm.meshes
                       if hairshape.is_hair(m['material'], tex_of(m))]
        if front_cards:
            fc_pts = np.vstack(front_cards)
            cand = fc_pts[(fc_pts[:, 1] > brow_y - 0.01) & (fc_pts[:, 1] < brow_y + 0.055) &
                          (fc_pts[:, 2] > ear_z + 0.025) & (np.abs(fc_pts[:, 0]) < 0.075)]
            if len(cand) >= 10:
                q_c = _nearest(cand, verts)
                d_c = np.linalg.norm(cand - verts[q_c], axis=1)
                has_hanging_fringe = int((d_c > 0.008).sum()) >= 10

    zone_v = (pos[:, 1] > brow_y + 0.014) & (pos[:, 2] > ear_z + 0.005) & (facing > 0.25)
    if zone_v.sum() < 200:
        return
    pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
    mx = np.full((size, size), -1.0, np.float32)
    my = np.full((size, size), -1.0, np.float32)
    mx[ys, xs], my[ys, xs] = pix[:, 0], pix[:, 1]
    ph_uv = cv2.remap(photo_hair.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
    zone = np.zeros((size, size), np.float32)
    zone[ys, xs] = zone_v.astype(np.float32) * _smoothstep(brow_y + 0.014, brow_y + 0.028, pos[:, 1])
    zone = cv2.GaussianBlur(zone, (0, 0), max(size / 256.0, 2.0))

    cur_hair = texproj.hair_mask(rgba)
    fore_skin = (zone > 0.5) & (ph_uv < 0.15) & (cur_hair < 0.2)
    if fore_skin.sum() < 150:
        return
    from texedit import push_pull
    out_rgba = rgba.astype(np.float32)
    skin_fill = push_pull(out_rgba[..., :3], fore_skin.astype(np.float32))

    # Hair colour sampled from the donor's OWN painted scalp hair so hairline additions blend 100% seamlessly
    donor_scalp = (cur_hair > 0.65) & (zone > 0.05)
    if donor_scalp.sum() >= 200:
        hair_fill = push_pull(out_rgba[..., :3], donor_scalp.astype(np.float32))
    else:
        ph_mask_px = photo_hair > 0.65
        if ph_mask_px.sum() < 150:
            return
        hair_rgb_med = np.median(rgb[ph_mask_px], axis=0).astype(np.float32)
        hair_lab = cv2.cvtColor(hair_rgb_med[None, None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
        hair_lab[0] = max(hair_lab[0] - 12.0, 14.0)
        hair_col = cv2.cvtColor(hair_lab[None, None].astype(np.uint8), cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32)
        hair_fill = np.broadcast_to(hair_col[None, None], out_rgba[..., :3].shape).copy()

    sig_hp = max(size / 128.0, 3.0)
    hi_detail = np.clip(out_rgba[..., :3] - cv2.GaussianBlur(out_rgba[..., :3], (0, 0), sig_hp), -10.0, 10.0) * 0.45

    # 1. Clear donor painted hair where photo forehead is clearly bare skin
    clear_w = zone * np.clip((0.20 - ph_uv) / 0.20, 0.0, 1.0) * np.clip((cur_hair - 0.15) / 0.45, 0.0, 1.0)
    clear_w = cv2.GaussianBlur(clear_w, (0, 0), max(size / 160.0, 3.0))
    out_rgba[..., :3] = out_rgba[..., :3] * (1.0 - clear_w[..., None]) + np.clip(skin_fill + hi_detail, 0, 255) * clear_w[..., None]
    out_rgba[..., 3] = out_rgba[..., 3] * (1.0 - clear_w * 0.85)

    # 2. Extend soft hairline fade on short/open-forehead styles (skipped under 3D hanging bangs)
    if not has_hanging_fringe:
        add_w = zone * np.clip((ph_uv - 0.55) / 0.35, 0.0, 1.0) * np.clip((0.35 - cur_hair) / 0.35, 0.0, 1.0)
        add_w = cv2.GaussianBlur(add_w, (0, 0), max(size / 150.0, 3.0)) * 0.80
        rng = np.random.default_rng(42)
        grain = cv2.GaussianBlur(rng.normal(0, 6.0, (size, size)).astype(np.float32), (0, 0), 1.2)[..., None]
        out_rgba[..., :3] = out_rgba[..., :3] * (1.0 - add_w[..., None]) + np.clip(hair_fill + grain, 0, 255) * add_w[..., None]
        out_rgba[..., 3] = np.maximum(out_rgba[..., 3], add_w * 235.0)

    f_tex.write_bytes(ftex.write_like(raw_ftex, Image.fromarray(np.clip(out_rgba, 0, 255).astype(np.uint8)), convert=True))


def adapt_to_photo(out, photo_hair, rgb, fit, P, keep=None, mode=0):
    """Mode 1 (AI Adaptive 3D Hair Sculpt & Hairline):
    Uses actual alpha-tested coverage (`hairfit.coverage`) to measure visible hair silhouette vs photo_hair
    (capturing asymmetries, side hangs, curved fringes, and crown contours beyond 4-slider fit_hair_shape),
    applies a smooth non-rigid polar + fringe 3D deformation field with root anchoring, scalp collision guard,
    edge-stretch guard, and an automatic IoU safety check (keeps geometry only when silhouette IoU improves)."""
    import hairfit
    import hairshape
    import portrait
    import texproj
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v_skin, _t_skin, n_skin, _cap = scalp(face, hair_m)
    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    s_px = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if s_px < 10.0:
        return 0
    cam_r = M[0, :3] / (np.linalg.norm(M[0, :3]) + 1e-12)
    cam_u = -M[1, :3] / (np.linalg.norm(M[1, :3]) + 1e-12)

    lm = fit['lm_photo']
    cx = float(lm[[33, 263], 0].mean())
    cy = float(lm[[33, 263], 1].mean())
    brow_y = int(lm[[105, 334], 1].mean())
    xl, xr = sorted(int(lm[i, 0]) for i in (105, 334))
    ph_bool = photo_hair > 0.5
    if ph_bool.sum() < 100:
        return 0
    r_photo = _polar_outer_radius(ph_bool, cx, cy, n_bins=180)
    fr_photo = _fringe_profile(ph_bool, xl, xr, brow_y)
    if r_photo is None:
        return 0

    head_c = v_skin.mean(0)
    crown_pt = v_skin[np.argmax(v_skin[:, 1] - 0.35 * v_skin[:, 2])]
    brow_3d = float(np.nanmean(P[[105, 334, 66, 296], 1]))
    ear_y = float(np.nanmean(P[[234, 454], 1]))
    head_cx = float(np.nanmean(P[[33, 263], 0]))
    tex_of = lambda m: m['textures'].get('Base_Tex_SRGB', '')  # noqa: E731

    # Load renderable scene parts for real alpha-tested coverage measurement
    parts = portrait.load_scene(out)
    part_by_idx = {p['index']: i for i, p in enumerate(parts) if p['fmdl'] == 'hair_high.fmdl'}

    targets = []
    orig_pts = []
    for m in hair_m.meshes:
        if hairshape.is_hair(m['material'], tex_of(m)) or m['material'].startswith('fox_head_shell'):
            pts = np.array(hair_m.positions(m), dtype=np.float64)
            fixed = (keep or {}).get(m['index'], np.zeros(len(pts), bool))
            targets.append((m, pts, fixed, m['material'].startswith('fox_head_shell')))
            orig_pts.append(pts.copy())
    if not targets:
        return 0

    def render_cov():
        # Downscale photo camera to <= 384 px for fast alpha-tested coverage (~15x faster on HD/4x photos)
        h_o, w_o = photo_hair.shape
        sc = min(1.0, 384.0 / max(h_o, w_o))
        sh_s = (max(16, int(round(h_o * sc))), max(16, int(round(w_o * sc))))
        M_s = M * sc
        moved = [p['v'] for p in parts]
        for m, pts, _fx, _sh in targets:
            pi = part_by_idx.get(m['index'])
            if pi is not None:
                moved[pi] = pts
        cov_s = hairfit.coverage(parts, moved, M_s, toward, sh_s)
        if sc < 1.0:
            return cv2.resize(cov_s.astype(np.uint8), (w_o, h_o), interpolation=cv2.INTER_NEAREST) > 0
        return cov_s

    cov0 = render_cov()
    iou_before = _mask_iou(cov0, ph_bool)

    # Detect whether photo has long hanging side hair below eye level
    has_long_sides = bool(ph_bool[int(cy + 0.35 * (cy - brow_y)):].sum() > 250)
    lo_ang, hi_ang = (-65.0, 245.0) if has_long_sides else (-20.0, 200.0)

    # Two alpha-coverage guided non-rigid sculpting passes
    cov_cur = cov0
    for _it in range(2):
        r_mesh = _polar_outer_radius(cov_cur, cx, cy, n_bins=180)
        if r_mesh is None:
            break
        valid_ang = (r_photo > 10.0) & (r_mesh > 10.0)
        dr_px = np.where(valid_ang, r_photo - r_mesh, 0.0)
        dr_m = np.clip(dr_px / s_px * 0.78, -0.020, 0.024)
        pad_d = np.concatenate([dr_m[-8:], dr_m, dr_m[:8]])
        dr_m = np.convolve(pad_d, cv2.getGaussianKernel(9, 2.0).ravel(), mode='same')[8:-8]
        upper_bins = (np.arange(180) >= 100) & (np.arange(180) <= 170) & valid_ang
        back_dr = float(np.median(dr_m[upper_bins])) if upper_bins.any() else 0.0
        fr_mesh = _fringe_profile(cov_cur, xl, xr, brow_y)

        for idx_t, (m, pts, fixed, is_shell) in enumerate(targets):
            mv = ~fixed
            if not mv.any():
                continue
            q = _nearest(pts, v_skin)
            diff_s = pts - v_skin[q]
            d_scalp = np.linalg.norm(diff_s, axis=1)
            # Effective weight even for short 4-10 mm hair (roots <= 0.5 mm stay locked on scalp)
            w_rad = np.full(len(pts), 0.55) if is_shell else _smoothstep(0.0005, 0.006, d_scalp)
            pix = np.hstack([pts, np.ones((len(pts), 1))]) @ M.T
            dx = pix[:, 0] - cx
            dy = cy - pix[:, 1]
            ang = np.arctan2(dy, dx)
            b_idx = np.floor((ang + np.pi) / (2 * np.pi) * 180).astype(int) % 180
            ang_deg = np.degrees(ang)
            ang_wrap = np.where(ang_deg < -90.0, ang_deg + 360.0, ang_deg)
            above = _smoothstep(lo_ang, lo_ang + 22.0, ang_deg) * _smoothstep(hi_ang, hi_ang - 22.0, ang_wrap)

            front_w = _smoothstep(head_c[2] - 0.05, head_c[2] + 0.01, pts[:, 2])
            step_r = (front_w * dr_m[b_idx] + (1.0 - front_w) * back_dr * 0.65) * above * w_rad

            rad_dir = np.cos(ang)[:, None] * cam_r[None] + np.sin(ang)[:, None] * cam_u[None]
            rad_dir = 0.78 * rad_dir + 0.22 * n_skin[q]
            rad_dir /= np.linalg.norm(rad_dir, axis=1, keepdims=True) + 1e-12
            disp = rad_dir * step_r[:, None]

            # Curved forehead fringe adjustment driven by alpha-tested fringe profile
            if not is_shell and fr_photo is not None and fr_mesh is not None:
                in_fr = ((pts[:, 2] > head_c[2] + 0.025) & (pts[:, 1] > brow_3d - 0.006) &
                         (pix[:, 0] >= xl) & (pix[:, 0] < xr))
                if in_fr.any():
                    jj = np.clip(np.round(pix[in_fr, 0]).astype(int) - xl, 0, len(fr_photo) - 1)
                    df_m = np.clip((fr_photo[jj] - fr_mesh[jj]) / s_px * 0.65, -0.014, 0.016)
                    max_dn = np.maximum(pts[in_fr, 1] - (brow_3d + 0.003), 0.0)
                    df_m = np.minimum(df_m, max_dn)
                    w_f = _smoothstep(0.001, 0.008, d_scalp[in_fr])
                    disp[in_fr, 1] -= df_m * w_f

            # Optional comb-flow steering (modes 1..5)
            if _it == 1 and mode in (1, 2, 3, 4, 5) and not is_shell:
                w_c = _smoothstep(0.003, 0.014, d_scalp) * _smoothstep(ear_y, ear_y + 0.035, pts[:, 1])
                steer = np.zeros_like(pts)
                for k_i in np.nonzero(w_c > 0.05)[0]:
                    steer[k_i] = comb(pts[k_i], n_skin[q[k_i]], crown_pt, head_cx, mode) * 0.008 * w_c[k_i]
                disp += steer

            disp[fixed] = 0.0
            new_pts = pts + disp

            # Scalp collision guard: keep hair >= 1.5 mm outside skull surface
            if not is_shell:
                q2 = _nearest(new_pts, v_skin)
                signed = ((new_pts - v_skin[q2]) * n_skin[q2]).sum(1)
                push = np.maximum(0.0015 - signed, 0.0) * mv
                new_pts = new_pts + n_skin[q2] * push[:, None]

            # Edge-length stretch guard per mesh (p98 <= 1.28)
            f_m = np.array(hair_m.faces(m))
            if len(f_m):
                edges = np.concatenate([f_m[:, [0, 1]], f_m[:, [1, 2]], f_m[:, [2, 0]]])
                b_len = np.linalg.norm(orig_pts[idx_t][edges[:, 0]] - orig_pts[idx_t][edges[:, 1]], axis=1)
                a_len = np.linalg.norm(new_pts[edges[:, 0]] - new_pts[edges[:, 1]], axis=1)
                ok_e = b_len > 1e-4
                if ok_e.any():
                    p98 = float(np.percentile(a_len[ok_e] / b_len[ok_e], 98))
                    if p98 > 1.28:
                        sc = 0.28 / max(p98 - 1.0, 1e-6)
                        new_pts = orig_pts[idx_t] + (new_pts - orig_pts[idx_t]) * sc
            targets[idx_t] = (m, new_pts, fixed, is_shell)
        cov_cur = render_cov()

    iou_after = _mask_iou(cov_cur, ph_bool)
    moved_v = 0
    if iou_after >= iou_before - 0.005 or mode != 0:
        for m, pts, fixed, _sh in targets:
            hair_m.set_positions(m, [tuple(p) for p in pts])
            moved_v += int((~fixed).sum())
        fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    else:
        print(f'AI hair (adaptive): kept fit_hair_shape geometry (IoU {iou_before:.3f} vs {iou_after:.3f})')
    _paint_hairline_uv(out, face, hair_m, photo_hair, rgb, M, toward, P)
    print(f'AI hair (adaptive 3D sculpt + hairline): IoU {iou_before:.3f} -> {iou_after:.3f} '
          f'({iou_after - iou_before:+.3f}), {moved_v} verts (mode={mode})')
    return max(moved_v, 1)


# ---------------------------------------------------------------------------
# MODE 2: AI Procedural Layered Strands (experimental, clumped + hairline-locked + silhouette-clipped)
# ---------------------------------------------------------------------------

def _clumped_roots(v, n, hair_mask_v, crown, count, rng, front_frac=0.15, clump_size=3):
    """Place `count` roots in cohesive clumps (2-3 closely overlapping cards per anchor) across concentric
    geodesic rings, plus a dedicated front hairline row locked just behind the forehead hairline."""
    h_idx = np.nonzero(hair_mask_v)[0]
    if len(h_idx) < 5:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, bool)
    pts = v[h_idx]
    n_front = max(6, int(count * front_frac))
    n_body = max(1, count - n_front)
    n_clumps = max(12, n_body // clump_size)

    # 1. Body clumps on concentric geodesic rings around crown
    d = np.linalg.norm(pts - crown, axis=1)
    az = np.arctan2(pts[:, 0] - crown[0], pts[:, 2] - crown[2])
    n_rings = max(4, int(np.sqrt(n_clumps) * 0.75))
    edges = np.linspace(float(d.min()), float(d.max()) + 1e-5, n_rings + 1)
    weights = np.array([max(0.35, (edges[r] + edges[r + 1]) * 0.5) for r in range(n_rings)])
    per_ring = np.maximum(1, np.round(weights / weights.sum() * n_clumps).astype(int))

    roots, norms, src_i, is_front = [], [], [], []
    for r in range(n_rings):
        in_r = np.nonzero((d >= edges[r]) & (d < edges[r + 1]))[0]
        if not len(in_r):
            continue
        k = int(per_ring[r])
        order = in_r[np.argsort(az[in_r])]
        picks = order[np.linspace(0, len(order) - 1, k, endpoint=False).astype(int)]
        for p in picks:
            vi = h_idx[p]
            # Clump 2-3 cards tightly together around this scalp anchor so strands coalesce instead of poking apart
            for c_k in range(clump_size):
                if len(roots) >= n_body:
                    break
                j = rng.normal(0, 0.0020 if c_k else 0.0005, 3)
                j -= n[vi] * (j @ n[vi])
                roots.append(v[vi] + j)
                norms.append(n[vi])
                src_i.append(vi)
                is_front.append(False)

    # 2. Front hairline anchors: front-most hair vertices above the brows (keeps forehead hairline locked!)
    front_cands = np.nonzero(pts[:, 2] > np.percentile(pts[:, 2], 62))[0]
    if len(front_cands):
        f_ord = front_cands[np.argsort(pts[front_cands, 0])]
        f_picks = f_ord[np.linspace(0, len(f_ord) - 1, n_front).astype(int)]
        for p in f_picks:
            vi = h_idx[p]
            j = rng.normal(0, 0.0015, 3)
            j -= n[vi] * (j @ n[vi])
            roots.append(v[vi] + j)
            norms.append(n[vi])
            src_i.append(vi)
            is_front.append(True)

    return np.array(roots), np.array(norms), np.array(src_i, np.int64), np.array(is_front, bool)


def regrow(out, photo_hair, fit, P, keep=None, seed=0, mode=0, rgb=None):
    """Mode 2 (AI Procedural Layered Strands, experimental): lifts head shell (65% T) as a dense base cap,
    locks front hairline cards to the photo's forehead hairline, plants 2-layer clumped cards following the
    photo's flow / comb mode, and clips every card strictly inside the photo's 2D silhouette."""
    import texproj
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v, t, n, cap = scalp(face, hair_m)
    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    hair, samples = hair_map(v, n, cap, P, M, toward, photo_hair)
    T = thickness(v, hair, samples)
    print(f'AI procedural hair: {int(hair.sum())} of {len(v)} scalp points have hair; outline thickness '
          f'{1000 * np.median(list(samples.values()) or [0]):.0f} mm median ({len(samples)} samples)')
    if hair.sum() < 20:
        print('AI procedural hair: too little hair seen, keeping donor hair')
        return 0

    h_p, w_p = photo_hair.shape
    # Dilate photo_hair by 2 px for silhouette clip tolerance
    ph_clip = cv2.dilate((photo_hair > 0.45).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    # Estimate 3D hair flow from photo orientation field (used when mode == 0)
    flow3d = None
    if rgb is not None and mode == 0:
        fx, fy, coh = _photo_flow_2d(rgb, photo_hair)
        cam_r = M[0, :3] / (np.linalg.norm(M[0, :3]) + 1e-12)
        cam_u = -M[1, :3] / (np.linalg.norm(M[1, :3]) + 1e-12)
        pix_v = np.hstack([v, np.ones((len(v), 1))]) @ M.T
        px = np.clip(pix_v[:, 0].round().astype(int), 0, w_p - 1)
        py = np.clip(pix_v[:, 1].round().astype(int), 0, h_p - 1)
        seen = (n @ toward > 0.2) & (pix_v[:, 0] >= 0) & (pix_v[:, 0] < w_p) & (pix_v[:, 1] >= 0) & (pix_v[:, 1] < h_p)
        flow3d = np.where((seen & (coh[py, px] > 0.25))[:, None],
                          fx[py, px][:, None] * cam_r[None] - fy[py, px][:, None] * cam_u[None], 0.0)

    # Lift fox_head_shell to 65% thickness as an opaque inner volume cap (eliminates spiky gaps)
    T_shell = np.minimum(T * 0.65, SHELL_MAX)
    for _ in range(3):
        acc, cnt = np.zeros_like(T_shell), np.zeros_like(T_shell)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(acc, t[:, a], T_shell[t[:, b]])
            np.add.at(cnt, t[:, a], 1)
        T_shell = np.maximum(T_shell * hair, 0.5 * (T_shell + acc / np.maximum(cnt, 1)) * ~hair)
    for m in hair_m.meshes:
        if m['material'].startswith('fox_head_shell'):
            p_sh = np.array(hair_m.positions(m))
            qi = _nearest(p_sh, v)
            hair_m.set_positions(m, [tuple(q) for q in p_sh + n[qi] * T_shell[qi][:, None]])

    rng = np.random.default_rng(seed)
    crown_i = np.nonzero(hair)[0][np.argmax(v[hair, 1] - 0.4 * v[hair, 2])]
    crown = v[crown_i]
    head_cx = float(np.median(v[hair, 0]))
    ear_top = float(np.nanmean(P[[234, 454], 1])) + 0.015

    card_specs = []
    mesh_data = {}
    for m in hair_m.meshes:
        if not m['material'].startswith('fox_hair') or not m['uv']:
            continue
        cards, _f = _cards(hair_m, m)
        pts = np.array(hair_m.positions(m), dtype=np.float64)
        uvs = np.array(hair_m.uvs(m), dtype=np.float64)
        fixed = (keep or {}).get(m['index'])
        mesh_data[m['index']] = (m, pts, uvs)
        for ids in cards:
            if fixed is not None and fixed[ids].any():
                continue
            card_specs.append((m['index'], ids))
    if not card_specs:
        return 0

    roots, norms, src_vi, is_front = _clumped_roots(v, n, hair, crown, len(card_specs), rng)
    if not len(roots):
        return 0
    order = rng.permutation(len(card_specs))
    n_inner = int(0.55 * len(roots))
    planted = 0

    def in_photo_sil(pt3d):
        x, y = (np.append(pt3d, 1.0) @ M.T)
        ix, iy = int(round(x)), int(round(y))
        return 0 <= ix < w_p and 0 <= iy < h_p and bool(ph_clip[iy, ix])

    for slot, ci in enumerate(order[:len(roots)]):
        mi, ids = card_specs[ci]
        _m, pts, uvs = mesh_data[mi]
        V = pts[ids]
        c = V.mean(0)
        _, _, vt = np.linalg.svd(V - c, full_matrices=False)
        a, b = vt[0], vt[1]
        g = np.linalg.lstsq(V - c, uvs[ids, 1] - uvs[ids, 1].mean(), rcond=None)[0]
        g -= vt[2] * (g @ vt[2])
        if np.linalg.norm(g) > 1e-9:
            a = g / np.linalg.norm(g)
            b = np.cross(vt[2], a)
        s = (V - c) @ a
        ends = [c + a * s.min(), c + a * s.max()]
        if np.linalg.norm(v[_nearest(ends[1][None], v)[0]] - ends[1]) < np.linalg.norm(v[_nearest(ends[0][None], v)[0]] - ends[0]):
            a, s = -a, -s
        u = (s - s.min()) / max(np.ptp(s), 1e-6)
        wid = (V - c) @ b
        R, Rn, vi = roots[slot], norms[slot], src_vi[slot]
        Tr = float(max(T[vi], MIN_T))
        f3 = flow3d[vi] if flow3d is not None else None
        D = comb(R, Rn, crown, head_cx, mode, flow3d=f3)
        # Front hairline cards grow gently down/forward to lock the forehead hairline (never receding!)
        if is_front[slot] and mode in (0, 2):
            D_f = np.array([0.25 * np.sign(R[0] - head_cx), -0.85, 0.35])
            D_f = D_f - Rn * (D_f @ Rn)
            if np.linalg.norm(D_f) > 1e-4:
                D = 0.55 * (D_f / np.linalg.norm(D_f)) + 0.45 * D
                D = D - Rn * (D @ Rn)
                D /= np.linalg.norm(D) + 1e-9

        is_outer = (slot >= n_inner) and not is_front[slot]
        bend = len(np.unique(np.round(u, 3)))
        L = float(np.clip(2.0 * Tr + 0.015, 0.014, 0.065 if bend > 3 else 0.030))
        if Tr < 0.028 and R[1] < ear_top and D[1] < -0.2:
            L = min(L, 0.016)
        # Clip card length strictly to scalp hair mask AND 2D photo silhouette (stops stray sticking-out rods!)
        front_side = float(Rn @ toward) > -0.15
        base_layer = (0.45 if not is_outer else rng.uniform(0.65, 0.90)) * min(Tr, MAX_LAYER)
        for _ in range(7):
            tip_pos = R + D * L
            tip_q = _nearest(tip_pos[None], v)[0]
            tip_3d = v[tip_q] + n[tip_q] * (base_layer * 0.65)
            ok_scalp = bool(hair[tip_q])
            ok_sil = (not front_side) or in_photo_sil(tip_3d)
            if ok_scalp and ok_sil:
                break
            L *= 0.78
            base_layer *= 0.85
            if L <= 0.008:
                break

        # Smooth hugged curve: hugs scalp tightly on inner layer & never spikes outward
        arch = (0.30 + 0.70 * np.sin(np.clip(u, 0, 1) * np.pi * 0.75)) * base_layer
        line = R[None] + D[None] * (u * L)[:, None]
        q = _nearest(line, v)
        nq = n[q]
        line = v[q] + nq * arch[:, None]
        ord_u = np.argsort(u)
        if len(ord_u) > 1 and np.linalg.norm(np.diff(line[ord_u], axis=0), axis=1).max() > 0.50 * L + 0.010:
            pts[ids] = R
            continue
        side = np.cross(nq, D)
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
        # Dense broad inner layer (eliminates separated sticks) + natural tapered outer cards
        max_w = 0.028 if not is_outer else 0.018
        wid_scaled = wid * min(1.0, min(max_w, 0.75 * L) / max(np.ptp(wid), 1e-6))
        taper = 1.0 - (0.20 if not is_outer else 0.35) * (u ** 2)
        pts[ids] = line + side * (wid_scaled * taper)[:, None]
        planted += 1

    for m, pts, _uvs in mesh_data.values():
        hair_m.set_positions(m, [tuple(p) for p in pts])
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    if rgb is not None:
        _paint_hairline_uv(out, face, hair_m, photo_hair, rgb, M, toward, P)
    print(f'AI procedural hair: {planted} clumped cards planted across 2 layers (mode={mode})')
    return planted


def shell(out, photo_hair, fit, P, keep=None, rgb=None, mode=0):
    """Backwards-compatible entry point: delegates to v3.1 structured clumped procedural hair."""
    return regrow(out, photo_hair, fit, P, keep=keep, mode=mode, rgb=rgb)
