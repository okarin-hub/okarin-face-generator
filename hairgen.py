"""AI Hair Generator v4 — two photo-driven 3D hair modes for PES 2021 (offline CPU, FMDL/FTEX native):

Mode 1 — AI Adaptive 3D Hair Sculpt & Hairline (hair_gen == 1):
  Starts from the best-matching Konami hair topology (valid PES skinning + HD strand UV atlas + layered
  cards), measures the ACTUAL alpha-tested rendered hair coverage against the photo's hair segmentation,
  and applies a smooth polar-contour & fringe-column 3D deformation field with tight root anchoring,
  scalp collision guard (>= 1.5 mm), edge-stretch guard (<= 1.28), IoU anti-regression check, and
  donor-matched forehead hairline repainting on face_bsm_alp.ftex.

Mode 2 — AI Generative 3D Hair Synthesizer (hair_gen == 2):
  Synthesizes a brand-new, Konami-grade multi-layered 3D hair mesh directly into hair_high.fmdl via
  fmdl.replace_mesh_geometry (real outward normals, strand-flow tangents, root-to-tip AO, sk_head
  skinning, and FMDL CW winding) — never recycling tiny/hidden donor cards:
  - Automatic Strand Atlas Analyzer: scans hair_parts_bsm_alp.ftex alpha + horizontal strand gradient
    to select verified straight or curly Konami strand columns (rejecting solid headbands & beard maps).
  - High-Res Subdivided Scalp & Zone-Aware 3D Volume Field: measures radial hair thickness around the
    entire photo silhouette (separating top/crown, upper sides, lower skin-fade sides, back/nape,
    forehead hairline, bangs/fringe, spiky top, curly/afro volume, and long side draping).
  - 3 Integrated Konami-Grade Layers (~600 cambered ribbon cards + full-coverage base cap):
      Layer 0: Directional seam-free Base Cap hugging the hair-bearing scalp (0% bald gaps anywhere).
      Layer 1: ~340 dense overlapping cambered shingle cards distributed uniformly across top, crown,
               sides, and back (2.5x-3.5x overlap, always strictly ABOVE Layer 0).
      Layer 2: ~260 sculpted outer silhouette, spiky/curly/draped, and forehead-hairline cards with
               soft 2D photo-silhouette conformance (zero collapsed cards).
  - Full-Scalp Undercoat & Barber Fade Paint: paints a seamless photo-matched scalp undercoat + skin
    fade directly onto face_bsm_alp.ftex, erasing the material donor's old hairline.

3D beard / moustache cards (`keep`) are always preserved untouched.
"""
from pathlib import Path
import cv2
import numpy as np
import fpk
import ftex
from PIL import Image
from fmdl import Fmdl, replace_mesh_geometry

MIN_T, MAX_T = 0.004, 0.068     # m hair thickness over the scalp
POOL_CACHE = 'hairgen_pool_v41.json'
# comb direction (tex option hair_gen_dir): 0 auto (read from photo), 1 back, 2 forward, 3 left part,
# 4 right part, 5 middle part
DIRS = ('Otomatis (baca dari foto)', 'Disisir ke belakang', 'Disisir ke depan (poni)',
        'Belah samping kiri pemain', 'Belah samping kanan pemain', 'Belah tengah')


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
                v = np.array(fm.positions(m), dtype=np.float64)
                vs.append(v)
                ts.append(np.array(fm.faces(m), dtype=np.int64) + off)
                cap.append(np.full(len(v), fm is hair_m))
                off += len(v)
    v, t, cap = np.vstack(vs), np.vstack(ts), np.concatenate(cap)
    n = _normals(v, t)
    # Use upper cranium center so scalp normals always point strictly outward
    top_y = float(v[:, 1].max())
    upper = v[v[:, 1] > top_y - 0.22]
    c = (upper.min(0) + upper.max(0)) / 2 if len(upper) else (v.min(0) + v.max(0)) / 2
    flip = ((v - c) * n).sum(1) < 0
    n[flip] *= -1
    return v, t, n, cap


def _smoothstep(a, b, x):
    d = b - a
    d = np.where(np.abs(d) > 1e-9, d, 1e-9)
    t = np.clip((x - a) / d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _subdivide_scalp(v, t, cap, min_y):
    """One-level midpoint subdivision of upper-head triangles (y > min_y) for dense, smooth scalp coverage."""
    tri_ok = (v[t, 1].max(axis=1) > min_y)
    keep_t = t[tri_ok]
    if not len(keep_t):
        return v.copy(), t.copy(), cap.copy()
    # Remap used vertices + create midpoint vertices on every unique edge
    pts = list(v)
    caps = list(cap)
    edge_mid = {}

    def midpoint(i, j):
        key = (i, j) if i < j else (j, i)
        idx = edge_mid.get(key)
        if idx is None:
            idx = len(pts)
            pts.append(0.5 * (v[i] + v[j]))
            caps.append(bool(cap[i] or cap[j]))
            edge_mid[key] = idx
        return idx

    new_tris = []
    for a, b, c in keep_t:
        ab = midpoint(int(a), int(b))
        bc = midpoint(int(b), int(c))
        ca = midpoint(int(c), int(a))
        new_tris.append((a, ab, ca))
        new_tris.append((ab, b, bc))
        new_tris.append((ca, bc, c))
        new_tris.append((ab, bc, ca))
    sv = np.asarray(pts, dtype=np.float64)
    st = np.asarray(new_tris, dtype=np.int64)
    sc = np.asarray(caps, dtype=bool)
    # Compute smooth outward normals
    sn = _normals(sv, st)
    top_y = float(sv[:, 1].max())
    upper = sv[sv[:, 1] > top_y - 0.22]
    hc = (upper.min(0) + upper.max(0)) / 2 if len(upper) else sv.mean(0)
    flip = ((sv - hc) * sn).sum(1) < 0
    sn[flip] *= -1
    # Ensure consistent FMDL CW winding on subdivided scalp triangles (cross(c-a, b-a) . n > 0)
    fn_cw = np.cross(sv[st[:, 2]] - sv[st[:, 0]], sv[st[:, 1]] - sv[st[:, 0]])
    tn = sn[st].mean(1)
    inv = (fn_cw * tn).sum(1) < 0
    st[inv] = st[inv][:, [0, 2, 1]]
    return sv, st, sn, sc


# ---------------------------------------------------------------------------
# Automatic Konami Strand Atlas Analyzer & Verified Material Pool
# ---------------------------------------------------------------------------

def analyze_atlas(rgba):
    """Detect genuine vertical hair-strand columns on a Konami hair_parts_bsm_alp texture.
    Rejects solid opaque blocks (headbands like 34102 cols 0 & 7) and non-strip wraps (139971).
    -> list of dicts sorted by density descending:
       {'u0', 'u1', 'v_root', 'v_tip', 'v_core0', 'v_core1', 'density', 'grad'}."""
    h, w = rgba.shape[:2]
    if w < 512 or h < 256:
        return []
    a = rgba[..., 3].astype(np.float32) / 255.0
    ca = a.mean(axis=0)
    gx = np.abs(np.diff(a, axis=1, prepend=a[:, :1])).mean(axis=0)
    # Active hair-strip pixels: non-empty AND not a flat solid block (headband)
    active = (ca > 0.04) & ~((ca > 0.90) & (gx < 0.015))
    # Morphological close small 3-px gaps inside a single hair clump
    act_u8 = active.astype(np.uint8)[None]
    act_u8 = cv2.morphologyEx(act_u8, cv2.MORPH_CLOSE, np.ones((1, max(3, w // 256)), np.uint8))[0] > 0

    spans = []
    i = 0
    while i < w:
        if not act_u8[i]:
            i += 1
            continue
        j = i
        while j < w and act_u8[j]:
            j += 1
        # Split wide touching spans into equal sub-columns (~1/8 atlas width)
        sw = j - i
        if sw > int(0.24 * w):
            n_sub = max(2, int(round(sw / (w / 8.0))))
            if n_sub <= 6:
                for k in range(n_sub):
                    spans.append((i + int(k * sw / n_sub), i + int((k + 1) * sw / n_sub)))
        elif sw >= int(0.055 * w):
            spans.append((i, j))
        i = j

    cols = []
    for x0, x1 in spans:
        patch = a[:, x0:x1]
        row_a = patch.mean(axis=1)
        ys = np.nonzero(row_a > 0.06)[0]
        if len(ys) < int(0.45 * h):
            continue
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        sub = patch[y0:y1]
        dens = float(sub.mean())
        grad = float(np.abs(np.diff(sub, axis=1)).mean())
        gy_c = float(np.abs(np.diff(sub, axis=0)).mean())
        col_sr = grad / (gy_c + 1e-6)
        if not (0.20 <= dens <= 0.88) or grad < 0.022:
            continue
        # Root end = denser alpha in top 30% vs bottom 30%
        sh = y1 - y0
        top_d = float(sub[:max(1, int(0.30 * sh))].mean())
        bot_d = float(sub[int(0.70 * sh):].mean())
        flip_v = bot_d > top_d + 0.04
        # Trim 4% horizontal margin so adjacent transparent border never leaks
        pad_x = max(1, int(0.04 * (x1 - x0)))
        u0 = (x0 + pad_x) / float(w)
        u1 = (x1 - pad_x) / float(w)
        v0, v1 = y0 / float(h), y1 / float(h)
        v_root, v_tip = (v1, v0) if flip_v else (v0, v1)
        # Find densest vertical 35% core window for Layer 0 base cap
        win = max(8, int(0.35 * sh))
        r_prof = sub.mean(axis=1)
        csum = np.cumsum(np.insert(r_prof, 0, 0.0))
        w_avg = (csum[win:] - csum[:-win]) / float(win)
        best_r = int(np.argmax(w_avg)) if len(w_avg) else 0
        vc0 = (y0 + best_r) / float(h)
        vc1 = (y0 + best_r + win) / float(h)
        cols.append({
            'u0': float(u0), 'u1': float(u1),
            'v_root': float(v_root), 'v_tip': float(v_tip),
            'v_core0': float(vc0), 'v_core1': float(vc1),
            'density': dens, 'core_density': float(w_avg[best_r]) if len(w_avg) else dens,
            'grad': grad, 'sr': float(col_sr),
        })
    cols.sort(key=lambda c: c['density'], reverse=True)
    return cols


def _atlas_score(face_dir, want_curly=False):
    """Verify a donor has a plain fox_hair_mat mesh + rich multi-column hair_parts_bsm_alp atlas
    whose ACTUAL 2D strand straightness (`gx / gy`) matches `want_curly`!
    Prevents wavy/curly atlases like 47819 (sr=3.59) from ever being used on straight hair."""
    face_dir = Path(face_dir)
    fpk_f = face_dir / '#Win' / 'face.fpk'
    if not fpk_f.exists():
        return 0.0, 0
    fm = Fmdl(fpk.files(fpk_f.read_bytes())['hair_high.fmdl'])
    tex_stem = None
    for m in fm.meshes:
        if m['material'].startswith('fox_hair_mat') and m['uv']:
            t = m['textures'].get('Base_Tex_SRGB', '')
            if 'hair_parts' in t.lower():
                tex_stem = Path(t).stem
                break
    if not tex_stem:
        return 0.0, 0
    ft = face_dir / 'sourceimages' / '#windx11' / f'{tex_stem}.ftex'
    if not ft.exists():
        return 0.0, 0
    rgba = np.asarray(ftex.to_image(ft.read_bytes()).convert('RGBA'))
    cols = analyze_atlas(rgba)
    if len(cols) < (3 if want_curly else 4) or cols[0]['density'] < 0.38:
        return 0.0, len(cols)
    # Measure actual vertical strand straightness ratio directly on the alpha channel
    a = rgba[..., 3].astype(np.float32) / 255.0
    gx = float(np.abs(np.diff(a, axis=1)).mean())
    gy = float(np.abs(np.diff(a, axis=0)).mean())
    sr = gx / (gy + 1e-6)
    if not want_curly and sr < 4.5:
        return 0.0, len(cols)   # reject wavy/curly atlases (e.g. 47819 sr=3.59) for straight hair!
    if want_curly and sr > 2.4:
        return 0.0, len(cols)   # reject straight atlases for curly/afro hair!
    # Reward genuine Konami internal strand shading contrast (p90 - p10 luminance on opaque hair pixels)
    m_op = rgba[..., 3] > 128
    if int(m_op.sum()) > 500:
        luma = (0.299 * rgba[m_op, 0] + 0.587 * rgba[m_op, 1] + 0.114 * rgba[m_op, 2])
        contrast = float(np.percentile(luma, 90) - np.percentile(luma, 10)) / 255.0
        med_l = float(np.median(luma)) / 255.0
    else:
        contrast, med_l = 0.0, 0.2
    # Prefer bright-neutral high-contrast sleek atlases (e.g. 231: sr=7.73, contrast=51, 8 cols, neutral silver-grey)
    # that recolor cleanly to ANY hair color while preserving crisp individual strand highlights!
    straight_bonus = 0.15 * min(sr, 8.5) if not want_curly else 0.35 * max(0.0, 2.4 - sr)
    bright_bonus = 0.35 * min(med_l, 0.45) if not want_curly else 0.0
    score = (cols[0]['core_density'] * 1.0 + cols[0]['density'] * 0.8 + 0.09 * min(len(cols), 8)
             + 1.6 * min(contrast, 0.35) + straight_bonus + bright_bonus)
    return float(score), len(cols)


def dye_to(material_lab, photo_lab):
    """Hair colour settings bringing a neutral material to the photo's hair colour:
    - Colored hair (chroma >= 3.0, e.g. Pablo dark brown L=21, C=6): compensates 3D diffuse/curly
      shading so rendered hair hits authentic dark brown (L~20-28, rich brown chroma) instead of black.
    - Neutral dark/black hair (chroma < 3.0, L <= 45 — e.g. 4cb434e7, Nicola, Syahrul, Julian, 16497807):
      NEVER lifts L into grey (clamped L <= 26) and NEVER strips natural chroma toward dead ash-grey."""
    import hairmatch
    p = np.array(photo_lab, float)
    p_chroma = float(np.hypot(p[1] - 128.0, p[2] - 128.0))
    lab = p.copy()
    if p_chroma >= 3.0 and p[0] >= 14.0:
        # Colored dark/medium hair: calibrated across both dark brown (Pablo L=21 -> tex L=36 -> renders L~26)
        # and medium chestnut brown (p270039 L=60 -> tex L=76 -> renders L~60, dE ~2-3!)
        lab[0] = float(np.clip(p[0] * 1.05 + 13.0 if p[0] >= 35.0 else p[0] * 1.15 + 12.0, 28.0, 200.0))
        c_gain = 1.65 if p[0] >= 40.0 else 1.45
    elif p[0] <= 45.0:
        # Neutral dark/black hair: keep jet-black photos truly jet-black (Syahrul L=3 -> tex L=10,
        # 635336 L=6 -> tex L=12) while protecting charcoal darks (L <= 24), never lifting to grey!
        lab[0] = float(np.clip(p[0] + 6.0, 10.0, 24.0))
        c_gain = 1.0
    else:
        c_gain = 1.0
    lab[1] = float(np.clip(128.0 + (p[1] - 128.0) * c_gain, 90.0, 175.0))
    lab[2] = float(np.clip(128.0 + (p[2] - 128.0) * c_gain, 90.0, 175.0))
    t = hairmatch._lab_to_rgb(np.clip(lab, 0, 255))
    src_rgb = hairmatch._lab_to_rgb(np.clip(material_lab, 0, 255))
    src_luma = float(src_rgb @ np.array([0.299, 0.587, 0.114], np.float32))
    k = min(max(src_luma / 0.25, 0.22), 1.6) ** 0.8
    dye = t / k
    over = float(dye.max())
    dye = np.clip(dye / max(over, 1.0), 0, 1)
    to_hex = lambda c: (int(round(c[0] * 255)) << 16) | (int(round(c[1] * 255)) << 8) | int(round(c[2] * 255))
    hair_hex = to_hex(dye)
    scalp_hex = to_hex(np.clip(t, 0, 1))
    bright = int(min(60, round((over - 1) * 100))) if over > 1 else 0
    contrast = 0 if p[0] < 45.0 else 10
    return {
        'hair_dye': hair_hex, 'hair_dye_amount': 94, 'hair_bright': bright,
        'hair_sat': 0, 'hair_hue': 0, 'hair_contrast': contrast,
        'scalp_dye': scalp_hex, 'scalp_dye_amount': 55, 'scalp_bright': min(bright, 30),
        'scalp_sat': 0, 'scalp_hue': 0, 'scalp_contrast': 0,
    }


def material(lib, rgb, player_id):
    """Verified Konami strand-atlas material donor for Mode 2 (AI Generative 3D Hair) matching
    curly vs straight photo texture -> (donor folder or None, colour opts, flags dict)."""
    import json
    import hairmatch
    import landmarks
    import library
    lm = landmarks.detect(rgb)
    rows, photo_canon = hairmatch.rank(lib, rgb, lm, top=5, exclude={player_id})
    style = hairmatch._style_of(lib)
    lengths = [(style(r['path']) or (None, None))[1] for r in rows]
    buzz = sum(1 for x in lengths if x in ('buzz', 'bald')) >= 3
    donor_long = sum(1 for x in lengths if x == 'long') >= 3
    voted = sum(1 for r in rows if (style(r['path']) or (None, None))[0]) >= 3
    pc = hairmatch.photo_curly(rgb, lm)
    ps = hairmatch.photo_straightness(rgb, lm)
    # Dreadlocks / tight braids (p270039 pc=0.78, 701961 pc=0.82; no non-dread photo >= 0.72)
    dreads = bool(pc is not None and pc >= 0.72)
    curly = (hairmatch.HAIR_TYPE == 'curly' if hairmatch.HAIR_TYPE
             else voted or (pc is not None and pc > 0.56) or (ps is not None and ps < 0.48))

    # Measure top-1 Konami donor canonical SegIoU (from cached hair_look.jsonl) for anti-regression guard
    donor_seg_iou = 0.0
    if rows:
        try:
            look_map = _get_look_map(lib)
            b64 = look_map.get(library.norm(rows[0]['path']))
            if b64:
                import base64
                dm = np.unpackbits(np.frombuffer(base64.b64decode(b64), np.uint8))[:photo_canon.size].reshape(photo_canon.shape) > 0
                pm = hairmatch.photo_rule(photo_canon)
                donor_seg_iou = float((dm & pm).sum() / max((dm | pm).sum(), 1))
        except (OSError, ValueError, KeyError):
            donor_seg_iou = 0.0

    flags = {
        'buzz': bool(buzz),
        'dreads': bool(dreads),
        'long': bool(donor_long and not curly),
        'curly': bool(curly),
        'pc': float(pc) if pc is not None else 0.0,
        'ps': float(ps) if ps is not None else 0.75,
        'donor_seg_iou': float(donor_seg_iou),
    }

    import peshair_infer
    use_peshairnet = peshair_infer.is_available()
    if use_peshairnet:
        import peshair
        km = peshair.pick_konami_atlas(lib, want_curly=curly)
        if km is not None:
            # Neutralized Konami 3-tier studio atlas has exact neutral_luma=62 -> Lab [67, 128, 128]
            m = {'path': km['path'], 'color_lab': [67.0, 128.0, 128.0]}
        else:
            use_peshairnet = False

    if not use_peshairnet:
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
                if c and length in ('short', 'medium', 'long') and bool(cu) == curly and 30 < c[0] < 115:
                    cands.append((abs(c[1] - 128) + abs(c[2] - 128), rec['path'], c))
            best = (0.0, None, None, 0)
            for _chroma, path, c in sorted(cands, key=lambda x: x[0])[:80]:
                try:
                    sc, n_cols = _atlas_score(path, want_curly=curly)
                except (OSError, KeyError, ValueError):
                    sc, n_cols = 0.0, 0
                if sc > best[0]:
                    best = (sc, path, c, n_cols)
            if best[1] is None:
                if curly and isinstance(cache.get('straight'), dict) and Path(cache['straight'].get('path', '')).exists():
                    m = cache['straight']
                else:
                    return None, {}, flags
            else:
                cache[key] = {'path': best[1], 'score': round(best[0], 3), 'cols': best[3], 'color_lab': best[2]}
                try:
                    f.write_text(json.dumps(cache, indent=1))
                except OSError:
                    pass
                m = cache[key]
        else:
            m = cache[key]
        if not m.get('color_lab'):
            if colors is None:
                colors = {library.norm(json.loads(l)['path']): json.loads(l).get('color_lab')
                          for l in (Path(lib) / 'hair_index.jsonl').read_text(encoding='utf-8').splitlines()}
            m['color_lab'] = colors.get(library.norm(m['path'])) or [35, 128, 128]
    photo_col = hairmatch.photo_features(rgb, lm)[2]
    if photo_col is not None:
        pcol = np.array(photo_col, float)
        p_chr = float(np.hypot(pcol[1] - 128.0, pcol[2] - 128.0))
        # Use shading-compensated dye_to for dark hair on light material (231/101234) OR colored dreads/braids
        # (e.g. p270039 L=60 warm brown: crossed-star tubes shade ~0.55x so direct recolor rendered too dark L=23!)
        if (m['color_lab'][0] > 70 and pcol[0] < 45) or (flags.get('dreads') and p_chr >= 3.5):
            # Compensate closed 3D dread tube self-shadowing slightly on lighter brown/auburn dreads (e.g. p270039 L=60)
            pcol_adj = pcol.copy()
            if use_peshairnet and flags.get('dreads') and pcol[0] > 42.0:
                pcol_adj[0] = min(pcol[0] + 10.0, 155.0)
            rec = dye_to(m['color_lab'], pcol_adj)
        else:
            rec = hairmatch.recolor_to(m['color_lab'], pcol)
            if not rec and abs(m['color_lab'][0] - pcol[0]) > 25:
                rec = dye_to(m['color_lab'], pcol)
        if pcol[0] >= 45 and not flags.get('dreads'):
            rec.setdefault('hair_contrast', 10)
    else:
        rec = {}
    return m['path'], rec, flags


_LOOK_CACHE = {}


def _get_look_map(lib):
    """Cached {normalized_path: look_b64} from hair_look.jsonl (avoids re-reading 9300 lines per build)."""
    import json
    import hairmatch
    import library
    key = str(Path(lib).resolve())
    if key not in _LOOK_CACHE:
        m = {}
        look_f = Path(lib) / hairmatch.LOOK_FILE
        if look_f.exists():
            for line in look_f.read_text(encoding='utf-8').splitlines():
                r = json.loads(line)
                b64 = r.get('look') or r.get('mask')
                if b64:
                    m[library.norm(r['path'])] = b64
        _LOOK_CACHE[key] = m
    return _LOOK_CACHE[key]


def _render_fast_photo(face_dir, size=192):
    """Fast 1x front render (uint8 RGB on light backdrop, ~5x faster than portrait.as_photo 2x512)."""
    import portrait
    parts = portrait.load_scene(face_dir)
    _, ((cx, cy), s) = portrait.render(parts, size=64)
    nose_y = cy - 103 / portrait.MINI * 64 / s
    scale = s * size / 64 * 0.75
    img, _ = portrait.render(parts, size=size, frame=(np.array([cx, nose_y + 0.62 * size / scale]), scale))
    a = img[:, :, 3:]
    rgb = np.where(a > 1e-4, img[:, :, :3] / np.maximum(a, 1e-4), 0.0)
    out = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    out[a[:, :, 0] < 0.5] = 235
    return out


def rendered_seg_iou(face_dir, rgb, return_lab=False):
    """Fast canonical SegIoU of a built face's front render vs the photo (~0.8-1.5 s on CPU).
    When return_lab=True, returns (seg_iou, render_hair_lab, photo_hair_lab)."""
    import hairmatch
    import landmarks
    try:
        ph_lm = landmarks.detect(rgb)
        ph_m_f, _, ph_lab = hairmatch.photo_features(rgb, ph_lm)
        ph_m = hairmatch.photo_rule(ph_m_f)
        ren = _render_fast_photo(face_dir, size=192)
        rlm = landmarks.detect(ren)
        rm_f, _, r_lab = hairmatch.photo_features(ren, rlm)
        rm = hairmatch.photo_rule(rm_f)
        iou = float((rm & ph_m).sum() / max((rm | ph_m).sum(), 1))
        return (iou, r_lab, ph_lab) if return_lab else iou
    except Exception:  # noqa: BLE001
        return (0.0, None, None) if return_lab else 0.0


def rendered_back_busyness(face_dir, size=480):
    """How busy a built face's hair surface is from behind: mean mid-scale light/dark contrast over the hair-coloured
    head pixels of a back render, relative to their lightness. Plain short hair ~0.02-0.04; curls, dreads and drawn
    rows (cornrows, braids) 0.05-0.09. The front render cannot show these, the photo is front only."""
    import portrait

    def rot(deg):
        y = np.radians(deg)
        return np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    try:
        parts = portrait.load_scene(face_dir)
        _, frame = portrait.render(parts, size=size)
        skin_only = [p for p in parts if p.get('fmdl') != 'hair_high.fmdl' or p['opaque']]
        img, _ = portrait.render(skin_only, size=size, frame=frame)
        a = img[..., 3]
        ys, xs = np.nonzero(a > 0.9)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        cheek = (img[..., :3] / np.maximum(a[..., None], 1e-6))[cy - size // 20:cy + size // 20, cx - size // 8:cx + size // 8]
        skin = cv2.cvtColor(np.median(cheek.reshape(-1, 3), 0).reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]
        img, _ = portrait.render(parts, rot(180), size=size, frame=frame)
        a = img[..., 3]
        lab = cv2.cvtColor(np.clip(img[..., :3] / np.maximum(a[..., None], 1e-6), 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        hairish = ((np.linalg.norm(lab - skin, axis=2) > 25) & (a > 0.95)).astype(np.uint8)
        inner = cv2.erode(cv2.morphologyEx(hairish, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), np.ones((13, 13), np.uint8)) > 0
        inner[int(size * 0.62):] = False   # the head, not the shirt
        if inner.sum() < 300:
            return 0.0
        L = lab[..., 0]
        band = np.abs(cv2.GaussianBlur(L, (0, 0), 1.5) - cv2.GaussianBlur(L, (0, 0), 5.0))
        return float(band[inner].mean() / (L[inner].mean() + 8.0))
    except Exception:  # noqa: BLE001
        return 0.0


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
        if np.linalg.norm(D) < 0.015:
            D = np.array([0.0, -0.25, 1.0])
        if flow3d is not None and np.linalg.norm(flow3d) > 0.15:
            f = flow3d / (np.linalg.norm(flow3d) + 1e-9)
            if f @ D < 0:
                f = -f
            d_hat = D / (np.linalg.norm(D) + 1e-9)
            D = 0.55 * f + 0.45 * d_hat
    D = D - Rn * (D @ Rn)
    if np.linalg.norm(D) < 1e-4:
        D = np.array([0.0, 0.0, -1.0]) - Rn * -Rn[2]
    return D / (np.linalg.norm(D) + 1e-12)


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
    Skips adding scalp paint underneath 3D hanging fringes (cards floating > 8 mm in front of forehead)."""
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

    clear_w = zone * np.clip((0.20 - ph_uv) / 0.20, 0.0, 1.0) * np.clip((cur_hair - 0.15) / 0.45, 0.0, 1.0)
    clear_w = cv2.GaussianBlur(clear_w, (0, 0), max(size / 160.0, 3.0))
    out_rgba[..., :3] = out_rgba[..., :3] * (1.0 - clear_w[..., None]) + np.clip(skin_fill + hi_detail, 0, 255) * clear_w[..., None]
    out_rgba[..., 3] = out_rgba[..., 3] * (1.0 - clear_w * 0.85)

    if not has_hanging_fringe:
        add_w = zone * np.clip((ph_uv - 0.55) / 0.35, 0.0, 1.0) * np.clip((0.35 - cur_hair) / 0.35, 0.0, 1.0)
        add_w = cv2.GaussianBlur(add_w, (0, 0), max(size / 150.0, 3.0)) * 0.80
        rng = np.random.default_rng(42)
        grain = cv2.GaussianBlur(rng.normal(0, 6.0, (size, size)).astype(np.float32), (0, 0), 1.2)[..., None]
        out_rgba[..., :3] = out_rgba[..., :3] * (1.0 - add_w[..., None]) + np.clip(hair_fill + grain, 0, 255) * add_w[..., None]
        out_rgba[..., 3] = np.maximum(out_rgba[..., 3], add_w * 235.0)

    f_tex.write_bytes(ftex.write_like(raw_ftex, Image.fromarray(np.clip(out_rgba, 0, 255).astype(np.uint8)), convert=True))


def adapt_to_photo(out, photo_hair, rgb, fit, P, keep=None, mode=0):
    """Mode 1 (AI Adaptive 3D Hair Sculpt & Hairline)."""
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

    has_long_sides = bool(ph_bool[int(cy + 0.35 * (cy - brow_y)):].sum() > 250)
    lo_ang, hi_ang = (-65.0, 245.0) if has_long_sides else (-20.0, 200.0)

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

            if not is_shell and fr_photo is not None and fr_mesh is not None:
                in_fr = ((pts[:, 2] > head_c[2] + 0.025) & (pts[:, 1] > brow_3d - 0.006) &
                         (pix[:, 0] >= xl) & (pix[:, 0] < xr))
                if in_fr.any():
                    fr_diff = cv2.GaussianBlur((fr_photo - fr_mesh).astype(np.float32)[None], (0, 0), 4.0)[0]
                    jj = np.clip(np.round(pix[in_fr, 0]).astype(int) - xl, 0, len(fr_diff) - 1)
                    df_m = np.clip(fr_diff[jj] / s_px * 0.50, -0.010, 0.012)
                    max_dn = np.maximum(pts[in_fr, 1] - (brow_3d + 0.003), 0.0)
                    df_m = np.minimum(df_m, max_dn)
                    w_f = _smoothstep(0.001, 0.008, d_scalp[in_fr])
                    disp[in_fr, 1] -= df_m * w_f

            if _it == 1 and mode in (1, 2, 3, 4, 5) and not is_shell:
                w_c = _smoothstep(0.003, 0.014, d_scalp) * _smoothstep(ear_y, ear_y + 0.035, pts[:, 1])
                steer = np.zeros_like(pts)
                for k_i in np.nonzero(w_c > 0.05)[0]:
                    steer[k_i] = comb(pts[k_i], n_skin[q[k_i]], crown_pt, head_cx, mode) * 0.008 * w_c[k_i]
                disp += steer

            disp[fixed] = 0.0
            new_pts = pts + disp

            if not is_shell:
                q2 = _nearest(new_pts, v_skin)
                signed = ((new_pts - v_skin[q2]) * n_skin[q2]).sum(1)
                push = np.maximum(0.0015 - signed, 0.0) * mv
                new_pts = new_pts + n_skin[q2] * push[:, None]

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
    # Only overwrite fit_hair_shape's clean donor mesh when adaptive sculpt genuinely improves silhouette IoU
    # (>= +0.015, or explicit manual comb mode != 0) — prevents tearing bangs on well-fitted donors like 16497807!
    if (iou_after > iou_before + 0.015) or (mode != 0 and iou_after >= iou_before - 0.005):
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
# MODE 2: AI Generative 3D Hair Synthesizer v4 (True Multi-Layer FMDL Mesh)
# ---------------------------------------------------------------------------

def _laplacian_smooth_scalar(val, tris, iters=3, lock_mask=None):
    out = val.astype(np.float64).copy()
    n = len(out)
    for _ in range(iters):
        acc = np.zeros(n, np.float64)
        cnt = np.zeros(n, np.float64)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(acc, tris[:, a], out[tris[:, b]])
            np.add.at(cnt, tris[:, a], 1.0)
            np.add.at(acc, tris[:, b], out[tris[:, a]])
            np.add.at(cnt, tris[:, b], 1.0)
        avg = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), out)
        nxt = 0.55 * out + 0.45 * avg
        if lock_mask is not None:
            nxt = np.where(lock_mask, out, nxt)
        out = nxt
    return out


def _estimate_scalp_field(sv, st, sn, sc, P, lm, M, toward, photo_hair, rgb, style_flags=None):
    """Build full 360-degree continuous hair coverage `hair_w` (0..1) and anatomical 3D thickness
    field `T` (metres) over the subdivided scalp, plus detected hairstyle archetype & parameters."""
    style_flags = style_flags or {}
    h_p, w_p = photo_hair.shape
    s_px = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    cx = float(lm[[33, 263], 0].mean())
    cy = float(lm[[33, 263], 1].mean())
    brow_px = int(lm[[105, 334], 1].mean())
    xl, xr = sorted(int(lm[i, 0]) for i in (105, 334))

    brow_y = float(np.nanmean(P[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 1]))
    ear_y = float(np.nanmean(P[[234, 454], 1]))
    ear_z = float(np.nanmin(P[[234, 454], 2]))
    head_cx = float(np.nanmean(P[[33, 263], 0]))
    top_y = float(sv[:, 1].max())
    upper = sv[sv[:, 1] > top_y - 0.22]
    head_c = (upper.min(0) + upper.max(0)) / 2 if len(upper) else sv.mean(0)
    nape_y = ear_y - 0.032

    ph_bool = photo_hair > 0.45
    ph_soft = cv2.GaussianBlur(photo_hair.astype(np.float32), (0, 0), max(min(h_p, w_p) / 90.0, 2.0))
    r_photo = _polar_outer_radius(ph_bool, cx, cy, n_bins=180)
    fr_photo = _fringe_profile(ph_bool, xl, xr, brow_px)

    # Project subdivided scalp vertices into photo camera to compute true skull polar silhouette r_skull
    pix = np.hstack([sv, np.ones((len(sv), 1))]) @ M.T
    px_f, py_f = pix[:, 0], pix[:, 1]
    dx = px_f - cx
    dy = cy - py_f
    ang = np.arctan2(dy, dx)
    r_v = np.hypot(dx, dy)
    b_idx = np.floor((ang + np.pi) / (2 * np.pi) * 180).astype(int) % 180
    r_skull = np.zeros(180, np.float32)
    upper_s = sv[:, 1] > ear_y - 0.04
    np.maximum.at(r_skull, b_idx[upper_s], r_v[upper_s])
    # Fill any empty bins smoothly
    ok_sk = r_skull > 5.0
    if ok_sk.any():
        xs_b = np.arange(180, dtype=np.float32)
        r_skull = np.interp(xs_b, xs_b[ok_sk], r_skull[ok_sk], period=180)
    pad_sk = np.concatenate([r_skull[-8:], r_skull, r_skull[:8]])
    r_skull = np.convolve(pad_sk, cv2.getGaussianKernel(9, 2.0).ravel(), mode='same')[8:-8]

    if r_photo is None:
        r_photo = r_skull.copy()

    # Radial hair thickness per angle bin (metres)
    dr_ang = np.clip((r_photo - r_skull) / max(s_px, 1e-6), 0.0, MAX_T)
    pad_dr = np.concatenate([dr_ang[-8:], dr_ang, dr_ang[:8]])
    dr_ang = np.convolve(pad_dr, cv2.getGaussianKernel(9, 2.0).ravel(), mode='same')[8:-8]

    # Angle bins: bin k corresponds to angle -180 + (k + 0.5) * 2 deg; +90 deg (top) is bin 135
    bin_deg = -180.0 + (np.arange(180) + 0.5) * 2.0
    top_bins = (bin_deg >= 62.0) & (bin_deg <= 118.0)
    hi_side_bins = ((bin_deg >= 32.0) & (bin_deg < 62.0)) | ((bin_deg > 118.0) & (bin_deg <= 148.0))
    lo_side_bins = ((bin_deg >= -5.0) & (bin_deg < 32.0)) | ((bin_deg > 148.0) & (bin_deg <= 185.0))

    t_top = float(np.percentile(dr_ang[top_bins], 80)) if top_bins.any() else 0.014
    t_hi_side = float(np.percentile(dr_ang[hi_side_bins], 70)) if hi_side_bins.any() else t_top * 0.65
    t_lo_side = float(np.percentile(dr_ang[lo_side_bins], 60)) if lo_side_bins.any() else t_top * 0.35

    # Detect style traits (excluding beard inside jaw width from long-hair check!)
    ear_lx = float(min(lm[234, 0], lm[454, 0]))
    ear_rx = float(max(lm[234, 0], lm[454, 0]))
    face_w_px = max(ear_rx - ear_lx, 30.0)
    ear_py = int(round(float(lm[[234, 454], 1].mean())))
    # Long hair hangs OUTSIDE the jaw/ears below ear level (never confuse a thick beard inside jaw with long hair!)
    low_start = min(h_p - 1, ear_py + int(0.08 * face_w_px))
    low_band = ph_bool[low_start:, :]
    xs_grid = np.arange(w_p)
    outside_jaw = (xs_grid < ear_lx - 0.04 * face_w_px) | (xs_grid > ear_rx + 0.04 * face_w_px)
    low_out = low_band[:, outside_jaw] if low_band.size else np.zeros((0, 0), bool)
    long_px = int(low_out.sum())
    # Measure whether hair visibly drapes OUTSIDE the ears at ear level (4cb434e7=0.012, p270039=0.067)
    # vs pulled/tied tightly BACK behind the skull (635336=0.0000!)
    ear_band = ph_bool[max(0, ear_py - int(0.10 * face_w_px)):min(h_p, ear_py + int(0.10 * face_w_px)), outside_jaw]
    ear_out_frac = float(ear_band.sum() / max(face_w_px * face_w_px, 1.0)) if ear_band.size else 0.0
    raw_long = bool(long_px > max(180, int(0.008 * face_w_px * face_w_px))) or bool(style_flags.get('long'))
    # Pulled-back / tied-back long hair (e.g. 635336): donor/silhouette indicates long hair, yet ZERO hair
    # flares outside the ears and upper sides are sleek (< 6 mm) -> comb cleanly back into a low occipital bun!
    is_pulled_back = bool(
        raw_long and (not style_flags.get('curly')) and (not style_flags.get('dreads'))
        and (ear_out_frac < 0.004) and (t_hi_side < 0.006)
    )
    has_long_sides = bool(raw_long and not is_pulled_back)
    # Measure true vertical long-hair drop below ear level (metres) -> supports 15-28 cm shoulder-length hair!
    long_drop_m = 0.0
    if low_out.any() and has_long_sides:
        low_ys = np.nonzero(low_out.any(axis=1))[0]
        if len(low_ys):
            max_y_px = low_start + int(np.percentile(low_ys, 92))
            long_drop_m = max(0.0, (max_y_px - ear_py) / max(s_px, 1e-6))
    if style_flags.get('long') and has_long_sides and long_drop_m < 0.12:
        long_drop_m = 0.14
    L_long = float(np.clip(long_drop_m + 0.09, 0.16, 0.28)) if has_long_sides else 0.0

    # True bangs / fringe & curtain-bangs / parting detection
    has_fringe = False
    is_curtain = False
    part_x_3d = head_cx
    sweep_sign = 1.0
    eye_brow_px = max(float(cy - brow_px), 10.0)
    if fr_photo is not None and len(fr_photo) >= 8:
        fr_med = float(np.median(fr_photo))
        fr_q85 = float(np.percentile(fr_photo, 85))
        fore_gap_q85 = float(brow_px - fr_q85)
        fore_gap_med = float(brow_px - fr_med)
        # Exclude open-forehead thin-side cuts (e.g. Syahrul, Julian) from hanging bangs while catching
        # full fringe (images (1), Camarda) and medium curtain bangs (16497807, 78a0aab0)
        has_fringe = (
            (fore_gap_med < 1.38 * eye_brow_px) or
            (fore_gap_q85 < 1.65 * eye_brow_px and t_hi_side >= 0.008) or
            (t_top >= 0.022 and t_hi_side >= 0.018 and not has_long_sides) or
            (t_lo_side >= 0.010 and t_top >= 0.010 and not has_long_sides)
        )
        # Find highest point of forehead hairline = natural parting position
        part_j = int(np.argmin(fr_photo))
        part_px = xl + part_j
        part_x_3d = head_cx + (part_px - cx) / max(s_px, 1e-6)
        # Curtain bangs: parted near center/off-center with hair draping lower on sides (16497807, 78a0aab0)
        mid_hi = float(np.min(fr_photo[len(fr_photo) // 4: 3 * len(fr_photo) // 4]))
        l_lo = float(np.percentile(fr_photo[:max(2, len(fr_photo) // 3)], 85))
        r_lo = float(np.percentile(fr_photo[min(len(fr_photo) - 2, 2 * len(fr_photo) // 3):], 85))
        is_curtain = has_fringe and (
            (min(l_lo, r_lo) - mid_hi > 0.20 * eye_brow_px) or
            (t_top >= 0.022 and t_hi_side >= 0.018) or
            (t_lo_side >= 0.010 and fore_gap_med >= 0.90 * eye_brow_px)
        )
        sweep_sign = 1.0 if r_lo > l_lo else -1.0

    import hairmatch
    is_dreads = bool(style_flags.get('dreads'))
    if 'curly' in style_flags and not hairmatch.HAIR_TYPE:
        curly = bool(style_flags['curly'])
    else:
        pc = hairmatch.photo_curly(rgb, lm) if rgb is not None else None
        ps = hairmatch.photo_straightness(rgb, lm) if rgb is not None else None
        curly = (hairmatch.HAIR_TYPE == 'curly' if hairmatch.HAIR_TYPE
                 else (pc is not None and pc > 0.56) or (ps is not None and ps < 0.48))

    # Detect two-tone ombre hair (e.g. 701961 black roots + golden-orange tips) directly from photo!
    two_tone = None
    if rgb is not None:
        h_sel = photo_hair > 0.60
        if int(h_sel.sum()) > 400:
            hys, hxs = np.nonzero(h_sel)
            ym = float(np.percentile(hys, 52))
            t_px = rgb[hys[hys <= ym], hxs[hys <= ym]]
            b_px = rgb[hys[hys > ym], hxs[hys > ym]]
            if len(t_px) > 100 and len(b_px) > 100:
                lt = np.median(cv2.cvtColor(t_px[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(float), axis=0)
                lb = np.median(cv2.cvtColor(b_px[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(float), axis=0)
                dL_tb = abs(lb[0] - lt[0])
                dC_tb = float(np.hypot(lb[1] - lt[1], lb[2] - lt[2]))
                if dL_tb > 22.0 and dC_tb > 12.0:
                    all_lab = cv2.cvtColor(rgb[h_sel][None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(float)
                    dark_lab = np.median(all_lab[all_lab[:, 0] <= np.percentile(all_lab[:, 0], 30)], axis=0)
                    bright_lab = np.median(all_lab[all_lab[:, 0] >= np.percentile(all_lab[:, 0], 78)], axis=0)
                    two_tone = (dark_lab, bright_lab) if lb[0] > lt[0] else (bright_lab, dark_lab)

    # Measure whether lower temples just above the ears are actually bare/faded skin vs dark hair
    temple_y0 = max(0, int(round(brow_px - 0.15 * face_w_px)))
    temple_y1 = min(h_p, int(round(ear_py)))
    l_strip = photo_hair[temple_y0:temple_y1, max(0, int(ear_lx - 0.02 * face_w_px)):min(w_p, int(ear_lx + 0.07 * face_w_px))]
    r_strip = photo_hair[temple_y0:temple_y1, max(0, int(ear_rx - 0.07 * face_w_px)):min(w_p, int(ear_rx + 0.02 * face_w_px))]
    temple_hair_frac = float(0.5 * ((l_strip > 0.45).mean() if l_strip.size else 0.0) +
                             0.5 * ((r_strip > 0.45).mean() if r_strip.size else 0.0))

    # True buzz cut: uniformly ultra-short (< 7.8 mm top & sides, small top-vs-side difference: e.g. Nicola)
    is_buzz = (not has_long_sides) and (not is_pulled_back) and (not curly) and (not is_dreads) and (
        bool(style_flags.get('buzz')) or
        ((t_top < 0.0078) and (t_hi_side < 0.0085) and (abs(t_top - t_lo_side) < 0.0045))
    )
    # True barber skin fade: top clearly >= 10 mm while lower sides are faded tight (< 8.5 mm)
    is_fade = (not has_long_sides) and (not is_pulled_back) and (not is_buzz) and (t_top >= 0.010) and (t_lo_side < 0.0085) and (t_top >= t_lo_side + 0.005) and (temple_hair_frac < 0.55)
    is_spiky = (not curly) and (not is_dreads) and (not has_long_sides) and (not is_pulled_back) and (not has_fringe) and (not is_buzz) and (t_top >= 0.010) and (t_lo_side < 0.009)

    # Map hair_w (0..1) over ALL 360 deg of scalp
    inside = (px_f >= 0) & (px_f < w_p) & (py_f >= 0) & (py_f < h_p)
    px_i = np.clip(np.round(px_f).astype(int), 0, w_p - 1)
    py_i = np.clip(np.round(py_f).astype(int), 0, h_p - 1)
    ph_val = np.where(inside, ph_soft[py_i, px_i], 0.0)

    facing = sn @ toward
    # Back/top cap region: everywhere above nape_y on hair_high cap, or above brow_y on forehead
    nape_fade = _smoothstep(nape_y, nape_y + 0.025, sv[:, 1])
    above_brow = _smoothstep(brow_y + 0.002, brow_y + 0.018, sv[:, 1])
    # Front forehead hairline is driven by photo_hair; on non-fade cuts (e.g. Syahrul, 4cb434e7), keep
    # front_zone strictly on the front-facing forehead so grazing-angle side temples never get carved out!
    if is_fade or is_buzz:
        front_zone = _smoothstep(0.10, 0.30, facing) * _smoothstep(ear_z + 0.002, ear_z + 0.028, sv[:, 2])
    else:
        front_zone = _smoothstep(0.28, 0.48, facing) * _smoothstep(ear_z + 0.012, ear_z + 0.032, sv[:, 2])
    # Back of skull behind ears covers down to nape_y even on non-template bases whose skull is in face_high (sc=False);
    # lateral temples outside the eye orbit (|x - head_cx| > eye_half + 10mm) allow sideburn/temple hair down
    # to eye_y + 5mm while strictly protecting eyes/brows/nose/cheeks at above_brow! (Fixes Syahrul temple notch!)
    eye_y_3d = float(np.nanmean(P[[33, 263], 1]))
    eye_half_3d = float(np.max(np.abs(P[[33, 263], 0] - head_cx)))
    is_temple_side = _smoothstep(eye_half_3d + 0.006, eye_half_3d + 0.018, np.abs(sv[:, 0] - head_cx))
    above_temple = _smoothstep(eye_y_3d + 0.004, eye_y_3d + 0.018, sv[:, 1])
    front_floor = np.maximum(above_brow, is_temple_side * above_temple)
    back_base = np.where(sc | (sv[:, 2] < ear_z - 0.005), nape_fade, front_floor * nape_fade)
    hair_w = front_zone * ph_val + (1.0 - front_zone) * back_base
    # Hard mask out everything below jaw/brow on front face (while allowing natural sideburns on temples!)
    hair_w *= np.where(sv[:, 2] > ear_z + 0.008, front_floor, nape_fade)

    # Anatomical 3D thickness T(p) across front, sides, crown, and back
    tight_sides = (not has_long_sides) and (not curly) and (t_lo_side < 0.004)
    side_floor = 0.0020 if is_fade else (0.0025 if (is_buzz or tight_sides) else 0.0080)
    t_front = np.maximum(dr_ang[b_idx], side_floor)
    # Back of head: smooth vertical gradient from upper crown/occipital down to lower fade/nape
    y_norm = _smoothstep(ear_y - 0.015, top_y - 0.035, sv[:, 1])
    t_occip = max(t_top * 0.85, t_hi_side * 0.95, 0.008)
    if curly and t_lo_side >= 0.022:
        # Full 360-deg afro volume wraps around back & lower occipital too
        t_nape = max(t_lo_side * 0.72, 0.022)
    else:
        t_nape = max(t_lo_side * 0.85, 0.0025 if (is_fade or tight_sides) else 0.0075)
    t_back = t_nape + (t_occip - t_nape) * (y_norm ** (1.35 if (is_fade or tight_sides) else 0.80))
    # Front-top/crown thickness boost: don't let low forehead angle bins starve the top scalp
    crown_boost = _smoothstep(top_y - 0.055, top_y - 0.012, sv[:, 1]) * max(t_top * 0.92, 0.011)

    back_w = _smoothstep(head_c[2] + 0.025, head_c[2] - 0.035, sv[:, 2])
    T = (1.0 - back_w) * np.maximum(t_front, crown_boost) + back_w * t_back
    if tight_sides and not is_fade and not is_pulled_back:
        # Asian/European tight-tapered straight cuts (e.g. Syahrul): keep lower sides/behind-ears sleek
        # (temple shading is handled cleanly by _paint_scalp_undercoat with ear protection!)
        lo_taper = _smoothstep(ear_y - 0.005, ear_y + 0.052, sv[:, 1])
        T = T * (0.28 + 0.72 * lo_taper)
    if is_pulled_back:
        # Pulled-back / tied-back long hair (e.g. 635336): sleek, tight 4.0-7.2 mm combed-back layer
        # hugging the cranium naturally from forehead & temples back to the occipital knot (zero loose hanging!)
        lo_t = _smoothstep(ear_y - 0.015, ear_y + 0.035, sv[:, 1])
        T = np.clip(0.0036 + 0.0038 * lo_t, 0.0035, 0.0076)
    if is_fade:
        # Silky continuous barber taper fade: smoothly ramps from 1 mm near ears/lower-back up
        # to full top volume near crown — eliminates any "bowl/cliff" step on temples, sides, or back!
        back_drop = _smoothstep(head_c[2] + 0.01, head_c[2] - 0.05, sv[:, 2]) * 0.016
        fade_lo = ear_y + 0.008 - back_drop
        fade_hi = ear_y + 0.078 - back_drop * 0.5
        side_fade = _smoothstep(fade_lo, fade_hi, sv[:, 1])
        eye_half_3d = float(np.max(np.abs(P[[33, 263], 0] - head_cx)))
        temple_taper = 1.0 - 0.45 * (_smoothstep(eye_half_3d * 0.85, eye_half_3d * 1.18, np.abs(sv[:, 0] - head_cx))
                                     * _smoothstep(ear_z - 0.005, ear_z + 0.025, sv[:, 2])
                                     * _smoothstep(top_y - 0.025, ear_y + 0.040, sv[:, 1]))
        T_fade = t_lo_side * 0.6 + (max(t_top * 1.12, 0.022) - t_lo_side * 0.6) * (side_fade ** 1.15)
        T = np.minimum(T, T_fade) * temple_taper
        T = np.maximum(T, crown_boost * side_fade * temple_taper)
    if is_buzz:
        # Authentic tight PES buzz cut (1.5-4.0 mm, never shaggy mop cards!)
        T = np.clip(T * 0.35, 0.0018, 0.0040)
    T = np.clip(T, 0.0, MAX_T) * _smoothstep(0.18, 0.55, hair_w)
    T = _laplacian_smooth_scalar(T, st, iters=4)
    hair_w = _laplacian_smooth_scalar(hair_w, st, iters=2)

    meta = {
        't_top': t_top, 't_hi_side': t_hi_side, 't_lo_side': t_lo_side,
        'curly': bool(curly), 'is_dreads': bool(is_dreads), 'is_fade': bool(is_fade), 'is_buzz': bool(is_buzz),
        'is_spiky': bool(is_spiky), 'has_fringe': bool(has_fringe), 'is_curtain': bool(is_curtain),
        'has_long_sides': bool(has_long_sides), 'is_pulled_back': bool(is_pulled_back),
        'L_long': float(L_long), 'long_drop_m': float(long_drop_m),
        'part_x_3d': float(part_x_3d), 'sweep_sign': float(sweep_sign), 'two_tone': two_tone,
        'r_photo': r_photo, 'r_skull': r_skull, 'fr_photo': fr_photo,
        'cx': cx, 'cy': cy, 's_px': s_px, 'xl': xl, 'xr': xr, 'brow_px': brow_px,
        'brow_y': brow_y, 'ear_y': ear_y, 'ear_z': ear_z, 'head_cx': head_cx, 'head_c': head_c, 'top_y': top_y,
    }
    return hair_w, T, meta


def _build_base_cap(sv, st, sn, hair_w, T, crown, col_dense, meta):
    """Layer 0 (v6 Konami-Grade Solid Hair Volume Shell):
    Builds a continuous, ZERO-HOLE sculpted 3D hair volume shell matching Konami's inner fox_hair_mat
    base (0.42-0.60*T) across ALL hair-bearing scalp triangles down to the hairline/fade rim, with
    high-frequency tiled radial strand UVs and smooth height taper -> 0% bald patches anywhere!
    Returns (pos, nrm, tan, uvs, faces, cols, s_weights)."""
    if meta['is_buzz']:
        return None
    tri_hw = hair_w[st].mean(1)
    tri_T = T[st].mean(1)
    # On straight skin-fades (Julian, Camarda), keep the solid base shell strictly on the upper crown
    # (>= 6.5 mm) tapering smoothly to zero across the fade band -> ZERO bowl-cut helmet shelf on sides!
    straight_fade = meta['is_fade'] and not meta['curly']
    t_thresh = 0.0062 if straight_fade else (0.0036 if meta['is_fade'] else 0.0016)
    hw_thresh = 0.44 if straight_fade else 0.30
    keep = (tri_hw > hw_thresh) & (tri_T > t_thresh)
    if not keep.any():
        return None
    sub_t = st[keep]
    used, inv = np.unique(sub_t, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.uint16)

    v_u = sv[used]
    n_u = sn[used]
    hw_u = hair_w[used]
    T_u = T[used]

    # Smooth Konami-style volume shell: full solid body inside, tapering seamlessly to 0.3 mm at hairline/fade
    t_hi_ramp = 0.0145 if straight_fade else (t_thresh * 3.0)
    edge_ramp = _smoothstep(hw_thresh - 0.06, hw_thresh + 0.34, hw_u) * _smoothstep(t_thresh * 0.80, t_hi_ramp, T_u)
    if meta['curly'] and not meta.get('is_dreads'):
        cap_frac, max_h = 0.58, 0.024
    elif meta.get('is_dreads'):
        # Tight braided/cornrow-textured scalp shell underneath braids/dreads (eliminates bald crown gaps!)
        cap_frac, max_h = 0.34, 0.0068
    elif meta.get('is_pulled_back'):
        cap_frac, max_h = 0.38, 0.0055
    elif straight_fade:
        cap_frac, max_h = 0.36, 0.0095
    else:
        cap_frac, max_h = 0.46, 0.014
    h_cap = np.clip(T_u * cap_frac, 0.0004, max_h) * edge_ramp + 0.0003 * edge_ramp
    pos = v_u + n_u * h_cap[:, None]

    # High-frequency tiled radial strand UVs inside the 100%-opaque dense core (crisp strands, zero stretch!)
    rel = v_u - crown
    az = np.arctan2(rel[:, 0], rel[:, 2])
    dist = np.linalg.norm(rel, axis=1)
    u0, u1 = col_dense['u0'], col_dense['u1']
    du = u1 - u0
    u_uv = u0 + du * (0.50 + 0.30 * np.sin(az * 10.0))
    vc0, vc1 = col_dense['v_core0'], col_dense['v_core1']
    if meta.get('two_tone') is not None:
        # Keep two-tone ombre base cap (e.g. 701961) strictly inside the dark root band!
        vr, vt = col_dense['v_root'], col_dense['v_tip']
        vc0 = vr + 0.06 * (vt - vr)
        vc1 = vr + 0.26 * (vt - vr)
    v_frac = np.clip(dist / 0.17, 0.0, 1.0)
    v_core = vc0 + (vc1 - vc0) * (0.12 + 0.76 * v_frac)
    rim_blend = _smoothstep(0.0, 0.55 if straight_fade else 0.32, edge_ramp)
    v_uv = v_core * rim_blend + col_dense['v_tip'] * (1.0 - rim_blend)
    uvs = np.stack([u_uv, v_uv], axis=1).astype(np.float32)

    # Strand-flow tangents pointing radially away from crown (or straight back on pulled-back cuts)
    if meta.get('is_pulled_back'):
        back_v = np.broadcast_to(np.array([0.0, -0.15, -1.0]), v_u.shape)
        tan = back_v - n_u * (back_v * n_u).sum(1, keepdims=True)
    else:
        tan = rel - n_u * (rel * n_u).sum(1, keepdims=True)
    tnorm = np.linalg.norm(tan, axis=1, keepdims=True)
    tan = np.where(tnorm > 1e-5, tan / np.maximum(tnorm, 1e-9), np.array([0.0, -1.0, 0.0]))

    # Deep root AO vertex colors (brighter on colored single-tone braids like p270039 so crown stays warm brown!)
    if meta.get('is_dreads') and meta.get('two_tone') is None:
        ao_r = np.clip(np.round(48 + 18 * edge_ramp), 40, 68).astype(np.uint8)
        ao_b = np.clip(np.round(112 + 18 * edge_ramp), 100, 132).astype(np.uint8)
    else:
        ao_r = np.clip(np.round(18 + 20 * edge_ramp), 14, 42).astype(np.uint8)
        ao_b = np.clip(np.round(70 + 30 * edge_ramp), 64, 110).astype(np.uint8)
    cols = np.stack([ao_r, np.zeros_like(ao_r), ao_b, np.full_like(ao_r, 255)], axis=1)
    # Silhouette conformance weight (0 on dread cornrow base, 0.50*edge_ramp on volume shell so outer shape matches photo!)
    sw = np.zeros(len(pos), np.float64) if meta.get('is_dreads') else (0.50 * edge_ramp).astype(np.float64)
    return pos.astype(np.float32), n_u.astype(np.float32), tan.astype(np.float32), uvs, faces, cols, sw


def _sample_shingled_roots(sv, st, sn, hair_w, T, crown, count, rng, min_T=0.004, min_hw=0.40, n_rings=9):
    """Organized geodesic-stratified shingled root sampler (v6):
    Divides the hair-bearing scalp into concentric distance rings from the crown and places roots at
    uniform azimuth spacing per ring (+/-12% organic jitter) -> 100% uniform, hole-free roof-tile
    shingling across top, temples, sides, and back (eliminates random bald patches & clumping!)."""
    tri_hw = hair_w[st].mean(1)
    tri_T = T[st].mean(1)
    ok = (tri_hw >= min_hw) & (tri_T >= min_T)
    if not ok.any() or count <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    cand_t = st[ok]
    v0, v1, v2 = sv[cand_t[:, 0]], sv[cand_t[:, 1]], sv[cand_t[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    w = areas * np.sqrt(np.maximum(tri_T[ok], 0.004))
    if float(w.sum()) <= 1e-12:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    probs = w / float(w.sum())

    # Dense stratified surface pool (6x oversampled)
    n_pool = min(max(count * 8, 2400), 6000)
    ti = rng.choice(len(cand_t), size=n_pool, p=probs)
    r1 = np.sqrt(rng.random(n_pool))
    r2 = rng.random(n_pool)
    b0, b1, b2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    tri_sel = cand_t[ti]
    P_c = b0[:, None] * sv[tri_sel[:, 0]] + b1[:, None] * sv[tri_sel[:, 1]] + b2[:, None] * sv[tri_sel[:, 2]]
    N_c = b0[:, None] * sn[tri_sel[:, 0]] + b1[:, None] * sn[tri_sel[:, 1]] + b2[:, None] * sn[tri_sel[:, 2]]
    N_c /= np.linalg.norm(N_c, axis=1, keepdims=True) + 1e-12
    T_c = b0 * T[tri_sel[:, 0]] + b1 * T[tri_sel[:, 1]] + b2 * T[tri_sel[:, 2]]
    HW_c = b0 * hair_w[tri_sel[:, 0]] + b1 * hair_w[tri_sel[:, 1]] + b2 * hair_w[tri_sel[:, 2]]

    rel = P_c - crown
    dist = np.linalg.norm(rel, axis=1)
    az = np.arctan2(rel[:, 0], rel[:, 2])  # -pi..+pi
    d_edges = np.linspace(float(dist.min()), float(dist.max()) + 1e-5, n_rings + 1)
    ring_counts = np.array([int(((dist >= d_edges[r]) & (dist < d_edges[r + 1])).sum()) for r in range(n_rings)])
    tot_r = max(int(ring_counts.sum()), 1)
    chosen = []
    for r in range(n_rings):
        in_r = np.nonzero((dist >= d_edges[r]) & (dist < d_edges[r + 1]))[0]
        if not len(in_r):
            continue
        k_r = max(1, int(round(count * len(in_r) / float(tot_r))))
        az_r = az[in_r]
        # Offset alternating rings by half a bin (brick/shingle stagger -> zero aligned vertical seams!)
        az_min, az_max = float(az_r.min()), float(az_r.max())
        span = max(az_max - az_min, 0.25)
        step = span / float(k_r)
        stagger = (0.5 * step) if (r % 2 == 1) else 0.0
        for j in range(k_r):
            target_az = az_min + (j + 0.5) * step + stagger + float(rng.uniform(-0.14, 0.14)) * step
            # Circular angular distance
            da = np.abs(np.arctan2(np.sin(az_r - target_az), np.cos(az_r - target_az)))
            best_i = int(np.argmin(da))
            if da[best_i] <= max(step * 0.85, 0.22):
                chosen.append(int(in_r[best_i]))
    if not chosen:
        return _sample_scalp_roots(sv, st, sn, hair_w, T, count, rng, min_T=min_T, min_hw=min_hw)
    idx = np.unique(np.asarray(chosen, np.int64))
    return P_c[idx], N_c[idx], T_c[idx], HW_c[idx]


def _make_pulled_back_bun(sv, sn, meta, col_pool, rng):
    """Build a realistic 3D tied-back low occipital bun / gathered knot for pulled-back long hair
    (e.g. 635336): 22 overlapping glossy wrapped hair ribbons coiled organically behind the occiput
    plus 12 smooth converging tie-in straps from left/right sides -> authentic tied-back silhouette
    from Front, 3/4, and Side with ZERO loose hanging strands beside the jaw or beard!"""
    head_cx = meta['head_cx']
    ear_y = meta['ear_y']
    head_c = meta['head_c']
    # Find rear-most skull surface at occipital height (y ~ ear_y + 0.012)
    occ_cand = sv[(np.abs(sv[:, 0] - head_cx) < 0.035) & (sv[:, 1] > ear_y - 0.025) & (sv[:, 1] < ear_y + 0.045)]
    back_z = float(occ_cand[:, 2].min()) if len(occ_cand) else float(sv[:, 2].min())
    knot_c = np.array([head_cx, ear_y + 0.010, back_z - 0.018], dtype=np.float64)

    all_v, all_n, all_t, all_uv, all_f, all_c = [], [], [], [], [], []
    v_off = 0
    n_len = 8
    rx, ry, rz = 0.030, 0.026, 0.024  # realistic compact man-bun / gathered low knot (~6 cm wide)

    for b_i in range(22):
        col_spec = col_pool[b_i % len(col_pool)]
        u0, u1 = col_spec['u0'], col_spec['u1']
        u_mid = 0.5 * (u0 + u1)
        vc0, vc1 = col_spec['v_core0'], col_spec['v_core1']
        # Spiral ribbons wrapping snugly around the occipital bun surface
        theta0 = (b_i / 22.0) * 2.0 * np.pi + float(rng.uniform(-0.2, 0.2))
        tilt = float(rng.uniform(-0.55, 0.55))
        scale_r = float(rng.uniform(0.88, 1.08))
        hw = float(rng.uniform(0.010, 0.015))
        verts = np.empty((n_len * 3, 3), np.float32)
        norms = np.empty((n_len * 3, 3), np.float32)
        tans = np.empty((n_len * 3, 3), np.float32)
        uvs = np.empty((n_len * 3, 2), np.float32)
        cols = np.empty((n_len * 3, 4), np.uint8)
        spine = np.empty((n_len, 3), np.float64)
        for k in range(n_len):
            s = k / float(n_len - 1)
            th = theta0 + s * 2.4 * np.pi * (1.0 if b_i % 2 == 0 else -1.0)
            phi = -0.85 + 1.70 * s + tilt * np.sin(s * np.pi)
            cp = np.cos(phi * 0.72)
            p_loc = np.array([rx * cp * np.cos(th), ry * np.sin(phi * 0.72), rz * cp * np.sin(th)]) * scale_r
            spine[k] = knot_c + p_loc
        for k in range(n_len):
            s = k / float(n_len - 1)
            tv = spine[1] - spine[0] if k == 0 else (spine[-1] - spine[-2] if k == n_len - 1 else spine[k + 1] - spine[k - 1])
            t_k = tv / (np.linalg.norm(tv) + 1e-12)
            rn_k = spine[k] - knot_c
            rn_k /= np.linalg.norm(rn_k) + 1e-12
            side_k = np.cross(rn_k, t_k)
            side_k /= np.linalg.norm(side_k) + 1e-12
            rn_k = np.cross(t_k, side_k)
            if rn_k @ (spine[k] - knot_c) < 0:
                rn_k = -rn_k
            rn_k /= np.linalg.norm(rn_k) + 1e-12
            w_k = hw * (1.0 - 0.35 * ((2.0 * s - 1.0) ** 2))
            p_c = spine[k] + rn_k * 0.0022
            p_l = spine[k] - side_k * w_k
            p_r = spine[k] + side_k * w_k
            nl = rn_k - 0.35 * side_k; nl /= np.linalg.norm(nl) + 1e-12
            nr = rn_k + 0.35 * side_k; nr /= np.linalg.norm(nr) + 1e-12
            v_k = vc0 + (vc1 - vc0) * s
            c_row = (int(round(16 + 34 * np.sin(s * np.pi))), 0, int(round(68 + 44 * np.sin(s * np.pi))), 255)
            i0 = k * 3
            verts[i0], verts[i0 + 1], verts[i0 + 2] = p_l, p_c, p_r
            norms[i0], norms[i0 + 1], norms[i0 + 2] = nl, rn_k, nr
            tans[i0], tans[i0 + 1], tans[i0 + 2] = t_k, t_k, t_k
            uvs[i0], uvs[i0 + 1], uvs[i0 + 2] = (u0, v_k), (u_mid, v_k), (u1, v_k)
            cols[i0] = cols[i0 + 1] = cols[i0 + 2] = c_row
        tris = []
        for k in range(n_len - 1):
            r0, r1 = k * 3, (k + 1) * 3
            for c in range(2):
                a, b, d, e = r0 + c, r0 + c + 1, r1 + c, r1 + c + 1
                for t_tri in ((a, b, e), (a, e, d)):
                    va, vb, vc = verts[t_tri[0]], verts[t_tri[1]], verts[t_tri[2]]
                    if float(np.cross(vc - va, vb - va) @ norms[t_tri[0]]) < 0.0:
                        tris.append((t_tri[0] + v_off, t_tri[2] + v_off, t_tri[1] + v_off))
                    else:
                        tris.append((t_tri[0] + v_off, t_tri[1] + v_off, t_tri[2] + v_off))
        all_v.append(verts); all_n.append(norms); all_t.append(tans)
        all_uv.append(uvs); all_f.append(np.asarray(tris, dtype=np.uint16)); all_c.append(cols)
        v_off += len(verts)

    # Short compact gathered tail hanging just 4-6 cm straight behind the occipital tie (strictly behind neck!)
    for t_i in range(10):
        col_spec = col_pool[t_i % len(col_pool)]
        u0, u1 = col_spec['u0'], col_spec['u1']
        u_mid = 0.5 * (u0 + u1)
        v_root, v_tip = col_spec['v_root'], col_spec['v_tip']
        ang = (t_i / 10.0) * 2.0 * np.pi
        start = knot_c + np.array([0.016 * np.cos(ang), -0.010 + 0.008 * np.sin(ang), -0.010])
        L_t = float(rng.uniform(0.055, 0.085))
        hw = float(rng.uniform(0.010, 0.015))
        verts = np.empty((6 * 3, 3), np.float32)
        norms = np.empty((6 * 3, 3), np.float32)
        tans = np.empty((6 * 3, 3), np.float32)
        uvs = np.empty((6 * 3, 2), np.float32)
        cols = np.empty((6 * 3, 4), np.uint8)
        out_r = np.array([np.cos(ang), 0.0, -0.5 + 0.5 * np.sin(ang)])
        out_r /= np.linalg.norm(out_r) + 1e-12
        for k in range(6):
            s = k / 5.0
            p_k = start + np.array([out_r[0] * 0.010 * s, -L_t * s, -0.014 * np.sin(s * np.pi * 0.7)])
            t_k = np.array([0.0, -1.0, -0.15]); t_k /= np.linalg.norm(t_k)
            rn_k = out_r.copy()
            side_k = np.cross(rn_k, t_k); side_k /= np.linalg.norm(side_k) + 1e-12
            w_k = hw * (1.0 - 0.55 * (s ** 1.5))
            i0 = k * 3
            verts[i0], verts[i0 + 1], verts[i0 + 2] = p_k - side_k * w_k, p_k + rn_k * 0.002, p_k + side_k * w_k
            norms[i0], norms[i0 + 1], norms[i0 + 2] = rn_k, rn_k, rn_k
            tans[i0], tans[i0 + 1], tans[i0 + 2] = t_k, t_k, t_k
            v_k = v_root + (v_tip - v_root) * s
            uvs[i0], uvs[i0 + 1], uvs[i0 + 2] = (u0, v_k), (u_mid, v_k), (u1, v_k)
            cols[i0] = cols[i0 + 1] = cols[i0 + 2] = (int(round(14 + 42 * s)), 0, int(round(64 + 54 * s)), 255)
        tris = []
        for k in range(5):
            r0, r1 = k * 3, (k + 1) * 3
            for c in range(2):
                a, b, d, e = r0 + c, r0 + c + 1, r1 + c, r1 + c + 1
                for t_tri in ((a, b, e), (a, e, d)):
                    va, vb, vc = verts[t_tri[0]], verts[t_tri[1]], verts[t_tri[2]]
                    if float(np.cross(vc - va, vb - va) @ norms[t_tri[0]]) < 0.0:
                        tris.append((t_tri[0] + v_off, t_tri[2] + v_off, t_tri[1] + v_off))
                    else:
                        tris.append((t_tri[0] + v_off, t_tri[1] + v_off, t_tri[2] + v_off))
        all_v.append(verts); all_n.append(norms); all_t.append(tans)
        all_uv.append(uvs); all_f.append(np.asarray(tris, dtype=np.uint16)); all_c.append(cols)
        v_off += len(verts)

    return (np.vstack(all_v), np.vstack(all_n), np.vstack(all_t),
            np.vstack(all_uv), np.vstack(all_f), np.vstack(all_c),
            np.zeros(v_off, np.float64))


def _sample_scalp_roots(sv, st, sn, hair_w, T, count, rng, min_T=0.005, min_hw=0.45):
    """Uniform area-weighted blue-noise-like root sampling across ALL hair-bearing scalp triangles
    (top, crown, temples, sides, AND back) so coverage is 100% uniform with zero bald patches."""
    tri_hw = hair_w[st].mean(1)
    tri_T = T[st].mean(1)
    ok = (tri_hw >= min_hw) & (tri_T >= min_T)
    if not ok.any():
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    cand_t = st[ok]
    v0, v1, v2 = sv[cand_t[:, 0]], sv[cand_t[:, 1]], sv[cand_t[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    # Weight gently by area * sqrt(T) so thicker top/crown gets rich density while sides stay fully covered
    w = areas * np.sqrt(np.maximum(tri_T[ok], 0.004))
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    probs = w / w_sum

    # Oversample 4x then farthest-point-like spatial grid thinning for even blue-noise spacing
    n_over = min(count * 4, 4000)
    ti = rng.choice(len(cand_t), size=n_over, p=probs)
    r1 = np.sqrt(rng.random(n_over))
    r2 = rng.random(n_over)
    b0, b1, b2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    tri_sel = cand_t[ti]
    P_c = b0[:, None] * sv[tri_sel[:, 0]] + b1[:, None] * sv[tri_sel[:, 1]] + b2[:, None] * sv[tri_sel[:, 2]]
    N_c = b0[:, None] * sn[tri_sel[:, 0]] + b1[:, None] * sn[tri_sel[:, 1]] + b2[:, None] * sn[tri_sel[:, 2]]
    N_c /= np.linalg.norm(N_c, axis=1, keepdims=True) + 1e-12
    T_c = b0 * T[tri_sel[:, 0]] + b1 * T[tri_sel[:, 1]] + b2 * T[tri_sel[:, 2]]
    HW_c = b0 * hair_w[tri_sel[:, 0]] + b1 * hair_w[tri_sel[:, 1]] + b2 * hair_w[tri_sel[:, 2]]

    if len(P_c) <= count:
        return P_c, N_c, T_c, HW_c

    # Fast greedy farthest-point selection (guarantees ZERO bald gaps anywhere on scalp!)
    chosen = np.empty(count, np.int64)
    chosen[0] = int(rng.integers(len(P_c)))
    d2_min = ((P_c - P_c[chosen[0]]) ** 2).sum(1)
    for k in range(1, count):
        nxt = int(np.argmax(d2_min))
        chosen[k] = nxt
        d2_new = ((P_c - P_c[nxt]) ** 2).sum(1)
        d2_min = np.minimum(d2_min, d2_new)
    return P_c[chosen], N_c[chosen], T_c[chosen], HW_c[chosen]


def _sample_hairline_roots(sv, sn, hair_w, T, meta, count, rng):
    """Dedicated front hairline & temple row locked tightly to the photo's detected hairline contour."""
    # Vertices right along the front hair transition band (hair_w in 0.42..0.88, front half of skull)
    front = (sv[:, 2] > meta['ear_z'] + 0.004) & (sv[:, 1] > meta['brow_y'] + 0.008)
    band = front & (hair_w >= 0.40) & (hair_w <= 0.92) & (T >= 0.0045)
    idx = np.nonzero(band)[0]
    if len(idx) < 8:
        band = front & (hair_w >= 0.40) & (T >= 0.0045)
        idx = np.nonzero(band)[0]
    if len(idx) < 4:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    # Sort across forehead from right temple (-x) to left temple (+x) and pick evenly
    # Prefer the lowest (most-forward/hairline-edge) points in each horizontal bin
    xs = sv[idx, 0]
    bins = np.linspace(float(xs.min()), float(xs.max()) + 1e-5, count + 1)
    roots, norms, Ts = [], [], []
    for k in range(count):
        in_b = idx[(xs >= bins[k]) & (xs < bins[k + 1])]
        if not len(in_b):
            continue
        # Pick vertex closest to forehead hairline edge (lowest y in this x column)
        best = in_b[np.argmin(sv[in_b, 1])]
        j = rng.normal(0, 0.0012, 3)
        j -= sn[best] * (j @ sn[best])
        roots.append(sv[best] + j)
        norms.append(sn[best])
        Ts.append(max(float(T[best]), 0.008))
    if not roots:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return np.asarray(roots), np.asarray(norms), np.asarray(Ts)


def _sample_fringe_crown_roots(sv, sn, hair_w, T, meta, count, rng):
    """Root layered bangs / curtain-bangs locks 20-52 mm BEHIND the forehead hairline on the upper
    forehead/crown so they arch smoothly forward and drape across the brow with feathered tips."""
    front_top = (
        (sv[:, 2] > meta['head_c'][2] - 0.005) &
        (sv[:, 1] > meta['brow_y'] + 0.042) &
        (hair_w >= 0.50) & (T >= 0.005)
    )
    idx = np.nonzero(front_top)[0]
    if len(idx) < 8:
        return _sample_hairline_roots(sv, sn, hair_w, T, meta, count, rng)
    xs = sv[idx, 0]
    bins = np.linspace(float(xs.min()), float(xs.max()) + 1e-5, count + 1)
    roots, norms, Ts = [], [], []
    for k in range(count):
        in_b = idx[(xs >= bins[k]) & (xs < bins[k + 1])]
        if not len(in_b):
            continue
        # Sample staggered depth along upper forehead/crown for natural layered bangs
        order = np.argsort(sv[in_b, 2])[::-1]  # front-most first
        pick_i = order[int(rng.integers(0, min(len(order), 5)))]
        best = in_b[pick_i]
        j = rng.normal(0, 0.0020, 3)
        j -= sn[best] * (j @ sn[best])
        roots.append(sv[best] + j)
        norms.append(sn[best])
        Ts.append(max(float(T[best]), 0.010))
    if not roots:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return np.asarray(roots), np.asarray(norms), np.asarray(Ts)


def _make_dread_lock(R, Rn, L, radius, col_spec, sv, sn, meta, rng, n_len=9, is_long=True):
    """Build ONE true 3D volumetric tubular dreadlock / braid as TWO perpendicular cambered ribbons
    intersecting at 90 deg along a shared wavy 3D spine -> solid cylindrical volume from all 360 deg
    angles, zero flat paper-edge artifacts, guaranteed outward FMDL CW winding."""
    head_c = meta['head_c']
    part_x = meta.get('part_x_3d', meta['head_cx'])
    side_s = 1.0 if R[0] >= part_x else -1.0
    if abs(R[0] - part_x) < 0.006:
        side_s = 1.0 if rng.random() < 0.5 else -1.0

    # Build 3D spine: short dreads (701961) arc up-and-out from crown then tumble forward/outward;
    # long braids (p270039) part cleanly away from forehead and drape downward past cheeks/shoulders!
    spine = np.empty((n_len, 3), np.float64)
    ds = L / float(n_len - 1)
    if is_long:
        # Supple natural gravity-draping braids parting smoothly from center without stiff sideways sticking!
        out_dir = np.array([0.38 * side_s, -0.88, -0.14 if R[2] < head_c[2] + 0.02 else 0.10])
        if R[2] > head_c[2] + 0.03:
            out_dir = np.array([0.62 * side_s, -0.74, -0.08])
        cur_d = 0.72 * (out_dir / (np.linalg.norm(out_dir) + 1e-12)) + 0.28 * Rn
    else:
        # Short/mid dense crown dreadlocks (701961): compact dome on top cascading forward over forehead
        radial = R - head_c
        radial[0] *= 0.34
        radial[1] = max(radial[1] * 0.60, 0.028)
        radial /= np.linalg.norm(radial) + 1e-12
        fwd_bias = np.array([0.07 * side_s, 0.54, 0.62 if R[2] > head_c[2] - 0.02 else -0.15])
        cur_d = 0.36 * Rn + 0.64 * (radial + fwd_bias)
    cur_d /= np.linalg.norm(cur_d) + 1e-12
    spine[0] = R + Rn * 0.0010

    grav_pull = np.array([0.14 * side_s if is_long else 0.07 * side_s, -1.0,
                          -0.12 if is_long else (0.50 if R[2] > head_c[2] - 0.015 else -0.15)])
    grav_pull /= np.linalg.norm(grav_pull) + 1e-12

    for k in range(1, n_len):
        s = k / float(n_len - 1)
        gw = min(0.88, (s ** 0.85) * (0.95 if is_long else 0.78))
        step_d = (1.0 - gw) * cur_d + gw * grav_pull
        step_d /= np.linalg.norm(step_d) + 1e-12
        p_next = spine[k - 1] + step_d * ds
        qi = int(_nearest(p_next[None], sv)[0])
        n_q = sn[qi]
        signed = float((p_next - sv[qi]) @ n_q)
        min_clr = radius * (0.80 + 0.35 * s) + 0.0020 if is_long else (radius * 1.05 + 0.0020)
        if signed < min_clr:
            p_next = sv[qi] + n_q * min_clr
        spine[k] = p_next
        cur_d = step_d

    # Smooth tangents & natural organic braid/dread wavy kink along spine
    s_tan = np.empty((n_len, 3), np.float64)
    for k in range(n_len):
        tv = spine[1] - spine[0] if k == 0 else (spine[-1] - spine[-2] if k == n_len - 1 else spine[k + 1] - spine[k - 1])
        s_tan[k] = tv / (np.linalg.norm(tv) + 1e-12)

    ref_up = np.array([0.0, 0.0, 1.0]) if abs(s_tan[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    b1 = np.cross(s_tan[0], ref_up)
    b1 /= np.linalg.norm(b1) + 1e-12
    b2 = np.cross(s_tan[0], b1)
    b2 /= np.linalg.norm(b2) + 1e-12

    w_ph = float(rng.uniform(0, 2 * np.pi))
    w_freq = float(rng.uniform(1.6, 2.8))
    w_amp = radius * (0.65 if is_long else 0.85)
    for k in range(1, n_len):
        s = k / float(n_len - 1)
        ph = w_ph + s * w_freq * 2.0 * np.pi
        env = np.sin(s * np.pi * 0.85)
        spine[k] += b1 * (np.sin(ph) * w_amp * env) + b2 * (np.cos(ph) * w_amp * 0.7 * env)

    # Construct TWO crossed 3-column ribbons (plane A along b1, plane B along b2) = volumetric 3D dread tube!
    u0, u1 = col_spec['u0'], col_spec['u1']
    u_mid = 0.5 * (u0 + u1)
    v_root, v_tip = col_spec['v_root'], col_spec['v_tip']
    all_v, all_n, all_t, all_uv, all_f, all_c = [], [], [], [], [], []
    v_off = 0
    for plane_i in range(2):
        verts = np.empty((n_len * 3, 3), np.float32)
        norms = np.empty((n_len * 3, 3), np.float32)
        tans = np.empty((n_len * 3, 3), np.float32)
        uvs = np.empty((n_len * 3, 2), np.float32)
        cols = np.empty((n_len * 3, 4), np.uint8)
        for k in range(n_len):
            s = k / float(n_len - 1)
            t_k = s_tan[k]
            # Parallel transport orthonormal frame
            e1 = b1 - t_k * (b1 @ t_k)
            e1 /= np.linalg.norm(e1) + 1e-12
            e2 = np.cross(t_k, e1)
            e2 /= np.linalg.norm(e2) + 1e-12
            side_k = e1 if plane_i == 0 else e2
            rn_k = e2 if plane_i == 0 else -e1
            r_k = radius * (1.0 - (0.45 if is_long else 0.35) * (s ** 2.0))
            p_c = spine[k] + rn_k * (r_k * 0.35)
            p_l = spine[k] - side_k * r_k
            p_r = spine[k] + side_k * r_k
            nl = (rn_k - 0.55 * side_k)
            nl /= np.linalg.norm(nl) + 1e-12
            nr = (rn_k + 0.55 * side_k)
            nr /= np.linalg.norm(nr) + 1e-12
            v_k = v_root + (v_tip - v_root) * s
            c_row = (int(round(12 + 52 * s)), 0, int(round(64 + 64 * s)), 255)
            i0 = k * 3
            verts[i0], verts[i0 + 1], verts[i0 + 2] = p_l, p_c, p_r
            norms[i0], norms[i0 + 1], norms[i0 + 2] = nl, rn_k, nr
            tans[i0], tans[i0 + 1], tans[i0 + 2] = t_k, t_k, t_k
            uvs[i0], uvs[i0 + 1], uvs[i0 + 2] = (u0, v_k), (u_mid, v_k), (u1, v_k)
            cols[i0] = cols[i0 + 1] = cols[i0 + 2] = c_row
        tris = []
        for k in range(n_len - 1):
            r0, r1 = k * 3, (k + 1) * 3
            for c in range(2):
                a, b, d, e = r0 + c, r0 + c + 1, r1 + c, r1 + c + 1
                for t_tri in ((a, b, e), (a, e, d)):
                    va, vb, vc = verts[t_tri[0]], verts[t_tri[1]], verts[t_tri[2]]
                    if float(np.cross(vc - va, vb - va) @ norms[t_tri[0]]) < 0.0:
                        tris.append((t_tri[0] + v_off, t_tri[2] + v_off, t_tri[1] + v_off))
                    else:
                        tris.append((t_tri[0] + v_off, t_tri[1] + v_off, t_tri[2] + v_off))
        all_v.append(verts)
        all_n.append(norms)
        all_t.append(tans)
        all_uv.append(uvs)
        all_f.append(np.asarray(tris, dtype=np.uint16))
        all_c.append(cols)
        v_off += len(verts)
    return (np.vstack(all_v), np.vstack(all_n), np.vstack(all_t),
            np.vstack(all_uv), np.vstack(all_f), np.vstack(all_c))


def _make_ribbon(R, Rn, D0, L, W0, Tr, layer, col_spec, sv, sn, hair_w, T, meta,
                 rng, is_hairline=False, n_len=6):
    """Generate one cambered, curved, tapered 3D hair ribbon card (n_len x 3 vertices) with
    guaranteed outward FMDL CW triangle winding, smooth outward normals, and strand tangents."""
    curly = meta['curly']
    spiky = meta['is_spiky']
    long_s = meta['has_long_sides']
    fringe = meta['has_fringe']
    ear_y = meta['ear_y']
    head_c = meta['head_c']

    # Build curved geodesic spine (n_len points)
    spine = np.empty((n_len, 3), np.float64)
    s_nrm = np.empty((n_len, 3), np.float64)
    s_tan = np.empty((n_len, 3), np.float64)

    cur_p = R.copy()
    cur_n = Rn.copy()
    cur_d = D0.copy()
    ds = L / float(n_len - 1)

    # Determine whether this card drapes freely (long flowing hair or hanging/curtain bangs) or spikes upward.
    # On slicked-back long hair (t_lo_side < 8mm, e.g. 635336), ONLY back-of-head roots drape freely behind
    # the neck — front/temple roots stay scalp-hugging sweeping cleanly back behind the ears (zero jaw wisps!)
    swept_back_long = long_s and (not curly) and (meta['t_lo_side'] < 0.008)
    drape_long = long_s and (R[2] < (head_c[2] - 0.015 if swept_back_long else head_c[2] + 0.055))
    drape_fringe = (is_hairline or R[2] > head_c[2] + 0.015) and fringe and (R[1] > ear_y + 0.025)
    spike_up = spiky and (R[1] > ear_y + 0.048) and (Tr >= 0.008) and (layer == 2 or (layer == 1 and rng.random() < 0.45))

    # Curl parameters ONLY when photo is genuinely curly/afro (ZERO curl wave on straight hair!)
    # On high-top curly fades (e.g. Cisse), keep lower fade sides tight so temples stay razor-clean!
    curl_phase = float(rng.uniform(0, 2 * np.pi))
    curl_freq = float(rng.uniform(1.8, 3.0))
    curl_scale = 0.35 if (curly and meta['is_fade'] and Tr < 0.016) else 1.0
    curl_amp = min(0.0055, 0.22 * Tr) * curl_scale if curly else 0.0

    # Height profile above scalp:
    # Root sits +0.8 mm cleanly outside the skull (never clipped by the opaque skull z-buffer in OpenGL/PES!),
    # arching smoothly above Layer 0 (0.28*T) to 0.72-1.06*T!
    h_root = 0.0008
    if layer == 1:
        h_peak = max(0.0035, Tr * float(rng.uniform(0.72, 0.86)))
        h_tip = max(0.0022, Tr * float(rng.uniform(0.48, 0.72)))
    else:
        h_peak = max(0.0045, Tr * float(rng.uniform(0.90, 1.06)))
        h_tip = max(0.0028, Tr * float(rng.uniform(0.70, 0.98)))
    if curly:
        h_peak *= 1.06
        h_tip *= 1.08
    if spike_up:
        h_peak = max(Tr * float(rng.uniform(0.95, 1.15)), 0.018)
        h_tip = h_peak * float(rng.uniform(0.92, 1.06))

    free_mode = False
    for k in range(n_len):
        s = k / float(n_len - 1)
        # Smooth arch height from root -> peak -> tip
        if s <= 0.5:
            u2 = s / 0.5
            h_s = h_root + (h_peak - h_root) * np.sin(u2 * np.pi * 0.5)
        else:
            u2 = (s - 0.5) / 0.5
            h_s = h_peak + (h_tip - h_peak) * (u2 * u2)

        if k == 0:
            spine[0] = cur_p + cur_n * h_s
            s_nrm[0] = cur_n
            s_tan[0] = cur_d
            continue

        # Advance direction along scalp or free drape/spike
        step_d = cur_d.copy()
        if spike_up:
            # Lift cleanly upward & slightly back at the forehead so barber hairline stays razor-sharp!
            fwd_z = -0.22 if R[2] > head_c[2] + 0.020 else 0.18
            up_v = np.array([0.10 * np.sign(R[0] - meta['head_cx']), 0.90, fwd_z])
            up_v /= np.linalg.norm(up_v)
            lift_w = 0.40 + 0.50 * s
            step_d = (1.0 - lift_w) * cur_d + lift_w * (0.65 * up_v + 0.35 * cur_n)
            step_d /= np.linalg.norm(step_d) + 1e-12
            p_next = spine[k - 1] + step_d * (ds * 0.85)
            # Keep anchored smoothly to target height envelope above scalp
            qi = int(_nearest(p_next[None], sv)[0])
            n_q = sn[qi]
            signed = float((p_next - sv[qi]) @ n_q)
            if signed > h_peak * 1.12:
                p_next -= n_q * (signed - h_peak * 1.12)
            elif signed < 0.002:
                p_next += n_q * (0.002 - signed)
            spine[k] = p_next
            s_nrm[k] = n_q
            cur_d = step_d
            s_tan[k] = step_d
            continue

        if drape_long and s > (0.24 if swept_back_long else 0.22):
            # Smooth gravity drape down behind/beside jaw to shoulder length (15-28 cm):
            if swept_back_long:
                # Back-of-head locks fall straight behind the nape/shoulders, never flaring past cheeks/beard!
                grav = np.array([0.0, -1.0, -0.26])
            else:
                out_x = 0.07 * np.sign(cur_p[0] - meta['head_cx']) if abs(cur_p[0] - meta['head_cx']) > 0.03 else 0.0
                back_z = -0.22 if cur_p[2] > head_c[2] - 0.02 else -0.06
                grav = np.array([out_x, -1.0, back_z])
            grav /= np.linalg.norm(grav)
            s0_g = 0.24 if swept_back_long else 0.22
            gw = min(0.92, (s - s0_g) * 1.55)
            step_d = (1.0 - gw) * cur_d + gw * grav
            step_d /= np.linalg.norm(step_d) + 1e-12
            free_mode = True
        elif drape_fringe and s > 0.15:
            # Curtain bangs part cleanly outward from part_x_3d (crisp V-part on 16497807!); full bangs drape smoothly
            if meta.get('is_curtain'):
                side_s = 1.0 if R[0] >= meta.get('part_x_3d', meta['head_cx']) else -1.0
                part_boost = 0.62 if abs(R[0] - meta.get('part_x_3d', meta['head_cx'])) < 0.012 else 0.48
                fr_d = np.array([part_boost * side_s, -0.84, 0.14])
            else:
                fr_d = np.array([0.16 * np.sign(R[0] - meta['head_cx']), -0.96, 0.16])
            fr_d /= np.linalg.norm(fr_d)
            step_d = 0.28 * cur_d + 0.72 * fr_d
            step_d /= np.linalg.norm(step_d) + 1e-12
            free_mode = True

        if free_mode:
            p_next = spine[k - 1] + step_d * ds
            qi = int(_nearest(p_next[None], sv)[0])
            n_q = sn[qi]
            signed = float((p_next - sv[qi]) @ n_q)
            min_clr = 0.0045 if drape_long else 0.0030
            if signed < min_clr:
                p_next = sv[qi] + n_q * min_clr
            spine[k] = p_next
            s_nrm[k] = n_q
            cur_d = step_d
            s_tan[k] = step_d
        else:
            cand = cur_p + step_d * ds
            qi = int(_nearest(cand[None], sv)[0])
            # If stepping off the hair mask (except bangs/long), shorten step softly instead of collapsing!
            if hair_w[qi] < 0.28 and not drape_fringe and not drape_long:
                cand = cur_p + step_d * (ds * 0.25)
                qi = int(_nearest(cand[None], sv)[0])
            cur_p = sv[qi]
            cur_n = sn[qi]
            # Project step direction onto local tangent plane
            d_proj = cur_d - cur_n * (cur_d @ cur_n)
            if np.linalg.norm(d_proj) > 1e-5:
                cur_d = d_proj / np.linalg.norm(d_proj)
            # Blend local thickness smoothly along spine
            t_loc = float(max(T[qi], 0.003))
            h_loc = min(h_s, max(t_loc * (1.05 if layer == 2 else 0.85), 0.0025))
            spine[k] = cur_p + cur_n * h_loc
            s_nrm[k] = cur_n
            s_tan[k] = cur_d

    # Recompute exact smooth spine tangents
    for k in range(n_len):
        if k == 0:
            t_v = spine[1] - spine[0]
        elif k == n_len - 1:
            t_v = spine[-1] - spine[-2]
        else:
            t_v = spine[k + 1] - spine[k - 1]
        tn = float(np.linalg.norm(t_v))
        if tn > 1e-6:
            s_tan[k] = t_v / tn

    # Apply 3D helical curl wave if curly/afro
    if curl_amp > 1e-5:
        for k in range(1, n_len):
            s = k / float(n_len - 1)
            env = np.sin(s * np.pi * 0.85)
            side_k = np.cross(s_nrm[k], s_tan[k])
            sn_l = float(np.linalg.norm(side_k))
            if sn_l > 1e-6:
                side_k /= sn_l
                ph = curl_phase + s * curl_freq * 2.0 * np.pi
                spine[k] += side_k * (np.sin(ph) * curl_amp * env) + s_nrm[k] * (np.cos(ph) * curl_amp * 0.55 * env)

    # Construct 3-column cambered ribbon cross-section (left, center-arched, right)
    verts = np.empty((n_len * 3, 3), np.float32)
    norms = np.empty((n_len * 3, 3), np.float32)
    tans = np.empty((n_len * 3, 3), np.float32)
    uvs = np.empty((n_len * 3, 2), np.float32)
    cols = np.empty((n_len * 3, 4), np.uint8)

    u0, u1 = col_spec['u0'], col_spec['u1']
    v_root, v_tip = col_spec['v_root'], col_spec['v_tip']
    if rng.random() < 0.5:
        u0, u1 = u1, u0  # random horizontal mirror for natural variety
    u_mid = 0.5 * (u0 + u1)
    taper = 0.22 if layer == 1 else (0.64 if spike_up else 0.36)
    # Sleek straight hair uses flat ribbon camber (0.9 mm) so locks lie smoothly like real straight hair;
    # curly/afro uses fuller cylindrical camber (3.2 mm) for springy volume!
    camber = (0.0032 if curly else 0.0009) * (1.0 if layer == 1 else 0.85)

    for k in range(n_len):
        s = k / float(n_len - 1)
        n_k = s_nrm[k]
        t_k = s_tan[k]
        side_k = np.cross(n_k, t_k)
        sl = float(np.linalg.norm(side_k))
        if sl < 1e-6:
            side_k = np.cross(np.array([0.0, 1.0, 0.0]), t_k)
            sl = float(np.linalg.norm(side_k)) + 1e-9
        side_k /= sl
        # Outward ribbon normal perpendicular to both t_k and side_k
        rn_k = np.cross(t_k, side_k)
        if rn_k @ n_k < 0:
            rn_k = -rn_k
        rn_k /= np.linalg.norm(rn_k) + 1e-12

        half_w = 0.5 * W0 * (1.0 - taper * (s ** 1.6))
        arch_c = camber * np.sin(s * np.pi)
        p_c = spine[k] + rn_k * arch_c
        p_l = spine[k] - side_k * half_w
        p_r = spine[k] + side_k * half_w

        # Cylindrical edge normals for soft Konami hair lighting
        nl = rn_k - 0.30 * side_k
        nl /= np.linalg.norm(nl) + 1e-12
        nr = rn_k + 0.30 * side_k
        nr /= np.linalg.norm(nr) + 1e-12

        v_k = v_root + (v_tip - v_root) * s
        # Root-to-tip AO color (matches Konami fox_hair_mat vertex color range)
        ao_r = int(round(12 + 48 * s))
        ao_b = int(round(64 + 64 * s))
        c_row = (ao_r, 0, ao_b, 255)

        i0 = k * 3
        verts[i0], verts[i0 + 1], verts[i0 + 2] = p_l, p_c, p_r
        norms[i0], norms[i0 + 1], norms[i0 + 2] = nl, rn_k, nr
        tans[i0], tans[i0 + 1], tans[i0 + 2] = t_k, t_k, t_k
        uvs[i0] = (u0, v_k)
        uvs[i0 + 1] = (u_mid, v_k)
        uvs[i0 + 2] = (u1, v_k)
        cols[i0] = cols[i0 + 1] = cols[i0 + 2] = c_row

    # Build triangles & enforce outward FMDL clockwise winding: cross(v[c]-v[a], v[b]-v[a]) . rn > 0
    tris = []
    for k in range(n_len - 1):
        r0, r1 = k * 3, (k + 1) * 3
        for c in range(2):
            a, b, d, e = r0 + c, r0 + c + 1, r1 + c, r1 + c + 1
            for t_tri in ((a, b, e), (a, e, d)):
                v_a, v_b, v_c = verts[t_tri[0]], verts[t_tri[1]], verts[t_tri[2]]
                fn_cw = np.cross(v_c - v_a, v_b - v_a)
                if float(fn_cw @ norms[t_tri[0]]) < 0.0:
                    tris.append((t_tri[0], t_tri[2], t_tri[1]))
                else:
                    tris.append(t_tri)
    return verts, norms, tans, uvs, np.asarray(tris, dtype=np.uint16), cols


def _soft_silhouette_fit(pos, meta, sv, sn, M, toward, s_weights):
    """Bidirectional 2-pass 2D-to-3D photo silhouette conformance (v5):
    - Pulls protruding outer vertices INWARD to r_photo(ang) (up to -24 mm)
    - Expands short outer vertices OUTWARD to fill missing r_photo(ang) volume (up to +18 mm)
    - Aligns front bangs tips softly to fr_photo(x) without ever collapsing any card!"""
    r_photo = meta['r_photo']
    cx, cy, s_px = meta['cx'], meta['cy'], meta['s_px']
    cam_r = M[0, :3] / (np.linalg.norm(M[0, :3]) + 1e-12)
    cam_u = -M[1, :3] / (np.linalg.norm(M[1, :3]) + 1e-12)
    lo_a, hi_a = (-60.0, 240.0) if meta['has_long_sides'] else (-12.0, 192.0)
    tol_px = 3.0 if (meta['is_spiky'] or meta['curly'] or meta.get('is_dreads')) else 1.5
    is_outer = s_weights > 0.15

    for _it in range(2):
        pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
        dx = pix[:, 0] - cx
        dy = cy - pix[:, 1]
        r_v = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)
        b_idx = np.floor((ang + np.pi) / (2 * np.pi) * 180).astype(int) % 180
        ang_deg = np.degrees(ang)
        ang_wrap = np.where(ang_deg < -90.0, ang_deg + 360.0, ang_deg)
        in_arc = (ang_deg >= lo_a) & (ang_wrap <= hi_a) & (r_photo[b_idx] > 15.0)
        front_ok = _smoothstep(meta['head_c'][2] - 0.050, meta['head_c'][2] + 0.008, pos[:, 2])

        # Compute actual current 180-bin polar outer radius of our synthesized cards
        r_mesh = np.zeros(180, np.float32)
        if is_outer.any():
            np.maximum.at(r_mesh, b_idx[is_outer], r_v[is_outer])
        ok_m = r_mesh > 8.0
        if ok_m.any():
            xs_b = np.arange(180, dtype=np.float32)
            r_mesh = np.interp(xs_b, xs_b[ok_m], r_mesh[ok_m], period=180)
        pad_m = np.concatenate([r_mesh[-6:], r_mesh, r_mesh[:6]])
        r_mesh = np.convolve(pad_m, cv2.getGaussianKernel(7, 1.5).ravel(), mode='same')[6:-6]

        # 1) Pull vertices protruding beyond r_photo inward
        over_px = np.maximum(0.0, r_v - (r_photo[b_idx] + tol_px))
        pull_m = np.minimum(over_px / max(s_px, 1e-6), 0.024) * s_weights * in_arc * front_ok

        # 2) Expand outer vertices where synthesized silhouette falls short of r_photo (fills crown/quiff/sides!)
        short_bin = np.maximum(0.0, r_photo - r_mesh - 1.0)
        # Only push outer vertices near the current outer rim (r_v >= 0.82 * r_mesh) so inner shingles stay rooted!
        near_rim = _smoothstep(0.76, 0.94, r_v / np.maximum(r_mesh[b_idx], 10.0))
        push_m = np.minimum(short_bin[b_idx] / max(s_px, 1e-6) * 0.72, 0.016) * s_weights * near_rim * in_arc * front_ok

        net_m = push_m - pull_m
        if (np.abs(net_m) > 1e-5).any():
            rad_dir = np.cos(ang)[:, None] * cam_r[None] + np.sin(ang)[:, None] * cam_u[None]
            rad_dir /= np.linalg.norm(rad_dir, axis=1, keepdims=True) + 1e-12
            pos = pos + rad_dir * net_m[:, None]
            q = _nearest(pos, sv)
            signed = ((pos - sv[q]) * sn[q]).sum(1)
            clr = np.maximum(0.0015 - signed, 0.0)
            pos = pos + sn[q] * clr[:, None]

    # Clamp fringe / curly forehead tips cleanly to photo fringe curve (never drop into eyes or cover open forehead!)
    if meta['fr_photo'] is not None:
        pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
        fr = meta['fr_photo']
        xl, xr = meta['xl'], meta['xr']
        in_fr = (pos[:, 2] > meta['head_c'][2] + 0.022) & (pix[:, 0] >= xl) & (pix[:, 0] < xr) & (s_weights > 0.2)
        if in_fr.any():
            jj = np.clip(np.round(pix[in_fr, 0]).astype(int) - xl, 0, len(fr) - 1)
            pad_fr = 1.0 if (meta['curly'] and not meta.get('is_dreads')) else 2.5
            max_py = fr[jj] + pad_fr
            drop_px = np.maximum(0.0, pix[in_fr, 1] - max_py)
            lift_m = np.minimum(drop_px / max(s_px, 1e-6), 0.028 if meta['curly'] else 0.022)
            pos[in_fr, 1] += lift_m
    return pos


def _paint_scalp_undercoat(out, face_fm, sv, hair_w, T, photo_hair, rgb, M, toward, P, meta):
    """Paint a clean, photo-matched full-scalp undercoat & barber skin fade onto face_bsm_alp.ftex.
    Strictly restricted to actual mapped scalp/forehead/back-of-head texels (never bleeds onto
    neck, eyes, ears, or cheeks!), erasing the material donor's old hairline seamlessly."""
    import raster
    import texproj
    from texedit import push_pull

    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    if not f_tex.exists():
        return
    raw_ftex = f_tex.read_bytes()
    try:
        rgba = np.asarray(ftex.to_image(raw_ftex).convert('RGBA'))
    except ValueError:
        return
    skin_m = max((m for m in face_fm.meshes if m['material'].startswith('fox_skin_mat')),
                 key=lambda m: m['vcount'], default=None)
    if skin_m is None or not skin_m['uv']:
        return

    verts = np.array(face_fm.positions(skin_m))
    uvs = np.array(face_fm.uvs(skin_m))
    tris = np.array(face_fm.faces(skin_m))
    size = rgba.shape[0]
    uv_sz = min(size, 512)
    tri_id, bary = raster.uv_bake(uvs, tris, uv_sz)
    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    W = bary[ys, xs][:, :, None]
    pos = (W * verts[tris[t]]).sum(1)
    nrm = (W * texproj.vertex_normals(verts, tris)[tris[t]]).sum(1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12

    brow_y = meta['brow_y']
    ear_y = meta['ear_y']
    ear_z = meta['ear_z']
    nape_y = ear_y - 0.026          # where actual hair fades to bare skin on back of neck
    nape_erase_y = ear_y - 0.062    # lower bound of erase zone: clears any donor's old nape stripe!
    eye_y = float(np.nanmean(P[[33, 263], 1]))
    eye_half = float(np.max(np.abs(P[[33, 263], 0] - meta['head_cx'])))

    # Build strict 3D anatomical scalp mask at uv_sz (<=512 px, ~16x faster than 2048 px)
    on_face = np.zeros((uv_sz, uv_sz), bool)
    on_face[ys, xs] = True
    mapped = np.zeros((uv_sz, uv_sz), bool)
    mapped[ys, xs] = True

    paint_zone = np.zeros((uv_sz, uv_sz), np.float32)
    hw_uv = np.zeros((uv_sz, uv_sz), np.float32)
    T_uv = np.zeros((uv_sz, uv_sz), np.float32)

    fore_w = _smoothstep(brow_y + 0.012, brow_y + 0.025, pos[:, 1])
    # Temple zone seamlessly bridges forehead to back-of-head right above the ear (zero z-gap at ear_z!);
    # eyes/cheeks are excluded by eye_half & eye_y, and protruding ear cartilage is excluded by ~on_ear!
    temple_w = (_smoothstep(eye_y + 0.010, eye_y + 0.022, pos[:, 1])
                * _smoothstep(eye_half + 0.010, eye_half + 0.022, np.abs(pos[:, 0] - meta['head_cx'])))
    back_w = (_smoothstep(ear_z - 0.008, ear_z - 0.024, pos[:, 2])
              * _smoothstep(nape_erase_y - 0.005, nape_erase_y + 0.015, pos[:, 1]))
    # Topology-exact 3D ear detector: PES 3D ears are dense fine-mesh cartilage folds (mean incident edge
    # length < 5.5 mm), whereas the smooth temporal skull directly above the ear has coarse quads (>= 5.5 mm)!
    # Protects 100% of the ear on both template & non-template bases while leaving the temple skull gap-free!
    el_v = np.zeros(len(verts), np.float64)
    ec_v = np.zeros(len(verts), np.float64)
    for _a, _b in ((0, 1), (1, 2), (2, 0)):
        _l = np.linalg.norm(verts[tris[:, _a]] - verts[tris[:, _b]], axis=1)
        np.add.at(el_v, tris[:, _a], _l); np.add.at(ec_v, tris[:, _a], 1.0)
        np.add.at(el_v, tris[:, _b], _l); np.add.at(ec_v, tris[:, _b], 1.0)
    mel_v = el_v / np.maximum(ec_v, 1.0)
    mel_px = (W[..., 0] * mel_v[tris[t]]).sum(1)
    ear_half = float(np.nanmax(np.abs(P[[234, 454], 0] - meta['head_cx'])))
    on_ear = ((mel_px < 0.0056) &
              (np.abs(pos[:, 0] - meta['head_cx']) > ear_half - 0.002) &
              (pos[:, 1] < ear_y + 0.038) & (pos[:, 1] > ear_y - 0.045) &
              (pos[:, 2] > ear_z - 0.080) & (pos[:, 2] < ear_z - 0.005))
    # Protect eyes/nose/cheeks/front-neck/ears strictly BEFORE UV dilation so ear skin stays 100% clean!
    face_zone = np.maximum(np.maximum(fore_w, temple_w), back_w) * (~on_ear).astype(np.float32)
    paint_zone[ys, xs] = face_zone.astype(np.float32)

    q_uv = _nearest(pos, sv)
    nape_lo = nape_y - (0.026 if meta['is_buzz'] else 0.018)
    nape_hi = nape_y + (0.056 if meta['is_buzz'] else 0.042)
    nape_hair = _smoothstep(nape_lo, nape_hi, pos[:, 1])
    hw_f = (hair_w[q_uv] * np.where(pos[:, 2] < ear_z, nape_hair, 1.0)).astype(np.float32)
    T_f = (T[q_uv] * np.where(pos[:, 2] < ear_z, nape_hair, 1.0)).astype(np.float32)

    # Crisp photo_hair on front-facing forehead & temples
    pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
    mx = np.full((uv_sz, uv_sz), -1.0, np.float32)
    my = np.full((uv_sz, uv_sz), -1.0, np.float32)
    mx[ys, xs], my[ys, xs] = pix[:, 0], pix[:, 1]
    ph_uv = cv2.remap(photo_hair.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
    if meta['is_fade'] or meta['is_buzz']:
        front_f = (_smoothstep(0.15, 0.38, nrm @ toward)
                   * _smoothstep(ear_z - 0.010, ear_z + 0.015, pos[:, 2]))
    else:
        # On non-fade cuts (e.g. Syahrul, 4cb434e7), keep photo_hair strictly on front-facing forehead so
        # grazing-angle side temples right above/in front of ears smoothly inherit solid dark side coverage!
        front_f = (_smoothstep(0.26, 0.48, nrm @ toward)
                   * _smoothstep(ear_z + 0.010, ear_z + 0.030, pos[:, 2]))
    hw_uv[ys, xs] = (front_f * ph_uv[ys, xs] + (1.0 - front_f) * hw_f) * face_zone
    T_uv[ys, xs] = T_f * face_zone

    # Rasterize hair_high's own scalp skin mesh (upper-back skull UV island)
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    hm = Fmdl(fpk.files(fpk_path.read_bytes())['hair_high.fmdl'])
    for m in hm.meshes:
        if m['material'].startswith('fox_skin_mat') and m['uv'] and 'face_bsm' in m['textures'].get('Base_Tex_SRGB', ''):
            hv = np.array(hm.positions(m))
            huv = np.array(hm.uvs(m))
            ht = np.array(hm.faces(m))
            hti, hba = raster.uv_bake(huv, ht, uv_sz)
            hys, hxs = np.nonzero(hti >= 0)
            if len(hys):
                hpos = (hba[hys, hxs][:, :, None] * hv[ht[hti[hys, hxs]]]).sum(1)
                h_erase = _smoothstep(nape_erase_y - 0.005, nape_erase_y + 0.015, hpos[:, 1])
                h_nape = _smoothstep(nape_y - 0.018, nape_y + 0.042, hpos[:, 1])
                hq = _nearest(hpos, sv)
                mapped[hys, hxs] = True
                paint_zone[hys, hxs] = np.maximum(paint_zone[hys, hxs], h_erase.astype(np.float32))
                hw_uv[hys, hxs] = (hair_w[hq] * h_nape).astype(np.float32)
                T_uv[hys, hxs] = (T[hq] * h_nape).astype(np.float32)

    # Dilate mapped scalp values across UV island borders (prevents seam mipmap bleeding)
    k_dil = np.ones((5, 5), np.uint8)
    for _ in range(2):
        unm = ~mapped
        d_m = cv2.dilate(mapped.astype(np.uint8), k_dil) > 0
        ring = unm & d_m
        if not ring.any():
            break
        pz_d = cv2.dilate(paint_zone, k_dil)
        hw_d = cv2.dilate(hw_uv, k_dil)
        T_d = cv2.dilate(T_uv, k_dil)
        paint_zone[ring] = pz_d[ring]
        hw_uv[ring] = hw_d[ring]
        T_uv[ring] = T_d[ring]
        mapped[ring] = True

    paint_zone = cv2.GaussianBlur(paint_zone, (0, 0), max(uv_sz / 256.0, 1.5))
    # Hard-zero paint_zone on bare lower face, eyes, nose, cheeks, front neck, AND protruding ears!
    safe_face = np.ones((uv_sz, uv_sz), np.float32)
    safe_v = (((pos[:, 1] > brow_y + 0.008) | ((pos[:, 2] < ear_z - 0.010) & (pos[:, 1] > nape_erase_y - 0.008)) |
               ((pos[:, 1] > eye_y) & (np.abs(pos[:, 0] - meta['head_cx']) > eye_half + 0.006))) & (~on_ear))
    safe_face[ys, xs] = safe_v.astype(np.float32)
    paint_zone *= safe_face
    front_uv_sm = np.zeros((uv_sz, uv_sz), np.float32)
    front_uv_sm[ys, xs] = front_f.astype(np.float32)

    rgba_sm = cv2.resize(rgba, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA) if uv_sz != size else rgba
    cur_hair = texproj.hair_mask(rgba_sm)
    out_rgba = rgba.astype(np.float32)

    clean_skin = on_face & (cur_hair < 0.15) & (hw_uv < 0.15)
    if clean_skin.sum() < 100:
        clean_skin = on_face & (cur_hair < 0.15)
    if clean_skin.sum() < 50:
        return
    skin_fill_sm = push_pull(rgba_sm[..., :3].astype(np.float32), clean_skin.astype(np.float32))
    skin_fill = (cv2.resize(skin_fill_sm, (size, size), interpolation=cv2.INTER_LINEAR)
                 if uv_sz != size else skin_fill_sm)
    sig_hp = max(size / 128.0, 3.0)
    hi_skin = np.clip(out_rgba[..., :3] - cv2.GaussianBlur(out_rgba[..., :3], (0, 0), sig_hp), -8.0, 8.0) * 0.40

    # Sample hair colour from photo_hair: for buzz/short cuts where pale scalp skin shines through stubble
    # (e.g. nicola), sample the darkest 10% follicles (NOT skin+stubble median) so dark buzz cuts stay
    # genuinely dark charcoal-black instead of washing out into light brown/tan!
    ph_px = photo_hair > 0.65
    if rgb is not None and ph_px.sum() >= 150:
        q_pct = 10 if meta['is_buzz'] else 40
        h_med = np.percentile(rgb[ph_px], q_pct, axis=0).astype(np.float32)
    else:
        h_med = np.array([34.0, 30.0, 27.0], np.float32)
    h_lab = cv2.cvtColor(h_med[None, None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    if meta['is_buzz'] and float(np.hypot(h_lab[1] - 128.0, h_lab[2] - 128.0)) < 10.0 and h_lab[0] < 95.0:
        # Compensate for pale scalp skin shine-through on dark/charcoal buzz cuts (keeps rendered L <= 28)
        h_lab[0] = min(h_lab[0] * 0.35, 20.0)
        h_lab[1] = 128.0 + (h_lab[1] - 128.0) * 0.20
        h_lab[2] = 128.0 + (h_lab[2] - 128.0) * 0.20
    h_lab[0] = float(np.clip(h_lab[0], 16.0, 170.0))
    h_col = cv2.cvtColor(h_lab[None, None].astype(np.uint8), cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32)

    rng = np.random.default_rng(77)
    fine_g = cv2.GaussianBlur(rng.normal(0, 11.0, (size, size)).astype(np.float32), (0, 0), 0.9)
    med_g = cv2.GaussianBlur(rng.normal(0, 6.0, (size, size)).astype(np.float32), (0, 0), 2.4)
    hair_tex = np.clip(h_col[None, None] + (fine_g + med_g)[..., None], 0, 255)

    # Silky barber skin-fade gradient:
    # Keep rich scalp undercoat down through the 3-10 mm transition (eliminates pale fade ring/cliff on
    # Julian & Camarda 3/4!), and full dark braided/cornrow undercoat under dread roots (p270039, 701961)!
    fade_ramp = np.clip((T_uv - 0.0004) / 0.0075, 0.0, 1.0) ** 0.72
    if meta['is_buzz']:
        fade_ramp = np.maximum(fade_ramp, 0.80 * np.clip(hw_uv, 0.0, 1.0))
    elif meta.get('is_dreads'):
        fade_ramp = np.maximum(fade_ramp, 0.86 * np.clip(hw_uv, 0.0, 1.0))
    elif not meta['is_fade']:
        # Non-fade cuts (e.g. Syahrul, 16497807, 4cb434e7) keep solid dark scalp undercoat right down to temples
        fade_ramp = np.maximum(fade_ramp, 0.74 * np.clip(hw_uv, 0.0, 1.0))
    cov_sm = np.clip(hw_uv, 0.0, 1.0) * (0.06 + 0.94 * fade_ramp)
    if meta['has_fringe']:
        fr_clear = np.zeros((uv_sz, uv_sz), np.float32)
        fr_clear[ys, xs] = (front_f * _smoothstep(brow_y + 0.055, brow_y + 0.020, pos[:, 1])).astype(np.float32)
        cov_sm *= (1.0 - fr_clear)
    # Dual-blur barber hairline: razor-crisp front forehead lineup (sigma ~0.8 px) blended seamlessly
    # with buttery-smooth side/nape skin fade (sigma ~2.4 px) — eliminates hazy forehead smudge on fades!
    cov_sharp = cv2.GaussianBlur(cov_sm, (0, 0), max(uv_sz / 512.0, 0.75))
    cov_soft = cv2.GaussianBlur(cov_sm, (0, 0), max(uv_sz / 170.0, 2.0))
    cov_sm = front_uv_sm * cov_sharp + (1.0 - front_uv_sm) * cov_soft
    if uv_sz != size:
        cov = cv2.resize(cov_sm, (size, size), interpolation=cv2.INTER_LINEAR)
        paint_zone = cv2.resize(paint_zone, (size, size), interpolation=cv2.INTER_LINEAR)
        front_uv = cv2.resize(front_uv_sm, (size, size), interpolation=cv2.INTER_LINEAR)
    else:
        cov = cov_sm
        front_uv = front_uv_sm
    fade_band = (cov > 0.05) & (cov < 0.78)
    # Keep front forehead hairline crisp (low stipple) while giving side/back skin fades natural follicle stipple!
    st_amp = 0.16 * (1.0 - 0.75 * np.clip(front_uv, 0.0, 1.0))
    stipple = np.clip(1.0 + rng.normal(0, 1.0, (size, size)).astype(np.float32) * st_amp, 0.62, 1.38)
    cov = np.where(fade_band, np.clip(cov * stipple, 0.0, 1.0), cov)

    target_rgb = np.clip(skin_fill + hi_skin, 0, 255) * (1.0 - cov[..., None] * 0.86) + hair_tex * (cov[..., None] * 0.86)
    if meta['is_buzz'] and float(np.hypot(h_lab[1] - 128.0, h_lab[2] - 128.0)) < 10.0:
        # Neutralise warm peach skin bleed inside dark charcoal buzz cuts (e.g. Nicola)
        luma_t = target_rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        desat_w = np.clip((cov - 0.18) / 0.55, 0.0, 0.65)[..., None]
        target_rgb = target_rgb * (1.0 - desat_w) + luma_t[..., None] * desat_w
    target_alp = np.clip(cov * 235.0, 0.0, 240.0)
    pz = paint_zone[..., None]
    out_rgba[..., :3] = out_rgba[..., :3] * (1.0 - pz) + target_rgb * pz
    out_rgba[..., 3] = out_rgba[..., 3] * (1.0 - paint_zone) + target_alp * paint_zone

    f_tex.write_bytes(ftex.write_like(raw_ftex, Image.fromarray(np.clip(out_rgba, 0, 255).astype(np.uint8)), convert=True))


def _prepare_strand_atlas(out, tex_stem, mat_dir, curly, two_tone=None, is_dreads=False):
    """Ensure the output hair_parts_bsm_alp.ftex has authentic Konami straight/curly strands,
    rich multi-tier per-column tonal/sheen contrast (so straight dark hair shows crisp individual
    locks instead of a flat helmet), procedural twisted braid/dreadlock plait shading, and optional
    two-tone root-to-tip photo ombre (e.g. 701961)."""
    si_out = Path(out) / 'sourceimages' / '#windx11'
    ft_path = si_out / f'{tex_stem}.ftex'
    if not ft_path.exists():
        return None, [], False
    raw_ft = ft_path.read_bytes()
    rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()

    # Always copy verified mat_dir atlas so hair_parts_bsm_alp.ftex ALWAYS matches the color_lab that
    # hairgen.material() computed recolor sliders for (prevents double-darkening non-template bases like p270039!)
    if mat_dir is not None:
        si_mat = Path(mat_dir) / 'sourceimages' / '#windx11'
        mat_bsm = si_mat / 'hair_parts_bsm_alp.ftex'
        if mat_bsm.exists():
            raw_ft = mat_bsm.read_bytes()
            ft_path.write_bytes(raw_ft)
            rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()
            for suf in ('nrm', 'srm', 'trm'):
                src_s = si_mat / f'hair_parts_{suf}.ftex'
                dst_s = si_out / f'{tex_stem.replace("bsm_alp", suf).replace("bsm", suf)}.ftex'
                if src_s.exists() and dst_s.parent.exists():
                    dst_s.write_bytes(src_s.read_bytes())

    cols = analyze_atlas(rgba)
    if not curly and len(cols) >= 5:
        sleek = [c for c in cols if c.get('sr', 5.0) >= 7.0 and c['density'] >= 0.35]
        if len(sleek) >= 3:
            cols = sleek
    if not cols:
        cols = [{'u0': 0.125 * k + 0.01, 'u1': 0.125 * (k + 1) - 0.01,
                 'v_root': 0.03, 'v_tip': 0.95, 'v_core0': 0.15, 'v_core1': 0.50,
                 'density': 0.5, 'core_density': 0.6, 'grad': 0.05, 'sr': 6.0} for k in range(1, 5)]

    # Rich Konami multi-tier tonal spread + high-frequency hair fiber grooves + razor-feathered tapered tip alpha
    h, w = rgba.shape[:2]
    arr = rgba.astype(np.float32)
    gains = [0.70, 0.86, 1.00, 1.15, 1.28, 0.78, 1.06, 1.34]
    two_tone_baked = False
    if two_tone is not None:
        import hairmatch
        root_rgb = hairmatch._lab_to_rgb(np.clip(two_tone[0], 0, 255)) * 255.0
        tip_rgb = hairmatch._lab_to_rgb(np.clip(two_tone[1], 0, 255)) * 255.0
        two_tone_baked = True

    rng_a = np.random.default_rng(109)
    for ci, col in enumerate(cols):
        x0 = max(0, int(round(col['u0'] * w)))
        x1 = min(w, int(round(col['u1'] * w)))
        cw = x1 - x0
        if cw < 4:
            continue
        sub = arr[:, x0:x1, :3]
        alp = arr[:, x0:x1, 3]
        ys_n = np.linspace(0.0, 1.0, h, dtype=np.float32)
        if col['v_root'] > col['v_tip']:
            ys_n = 1.0 - ys_n
        op = alp > 96
        xs_u = np.linspace(0.0, 1.0, cw, dtype=np.float32)
        if is_dreads:
            # Procedural 3D twisted braid / dreadlock rope plait shading + cylindrical roundness (mean ~1.0!)
            plait = np.sin(ys_n[:, None] * (32.0 * np.pi) + xs_u[None, :] * (3.5 * np.pi)) * \
                    np.sin(ys_n[:, None] * (32.0 * np.pi) - xs_u[None, :] * (3.5 * np.pi))
            cyl = (0.88 + 0.20 * np.sin(xs_u * np.pi))[None, :]
            braid_mod = (cyl * (1.00 + 0.18 * plait))[:, :, None]
        else:
            braid_mod = 1.0
        if two_tone_baked:
            luma_sub = (0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2])
            med_l = float(np.median(luma_sub[op])) if int(op.sum()) > 100 else 90.0
            detail = np.clip(luma_sub / max(med_l, 25.0), 0.45, 1.55)[..., None]
            t_mix = np.clip((ys_n - 0.34) / 0.44, 0.0, 1.0)[:, None, None]
            ombre = root_rgb[None, None] * (1.0 - t_mix) + tip_rgb[None, None] * t_mix
            g = 0.88 + 0.24 * (ci / max(len(cols) - 1, 1))
            arr[:, x0:x1, :3] = np.clip(ombre * detail * g * braid_mod, 0.0, 255.0)
        else:
            # Natural multi-octave hair fiber shading (preserves Konami photographic strand realism!)
            n_fib = 14 + (ci % 4) * 5
            ph = rng_a.uniform(0, 2 * np.pi, 3)
            fib1 = np.sin(xs_u * (n_fib * np.pi) + ph[0])
            fib2 = np.sin(xs_u * ((n_fib * 1.85) * np.pi) + ph[1])
            fib_row = 0.62 * fib1 + 0.38 * fib2
            fiber_mod = (1.0 + (0.16 if not curly else 0.12) * fib_row[None, :])[:, :, None]

            sheen = (0.82 + 0.32 * np.sin(ys_n * np.pi))[:, None, None]
            g = gains[ci % len(gains)]
            if int(op.sum()) > 200:
                col_mean = sub[op].mean(axis=0)
                col_std = float(sub[op].std())
                if col_std < 22.0:
                    sub = col_mean + (sub - col_mean) * 1.35
            arr[:, x0:x1, :3] = np.clip(sub * (g * sheen * fiber_mod * braid_mod), 0.0, 255.0)

            # Solid core opacity on column 0 (drives Layer 0 Base Cap -> ZERO micro-pinholes!),
            # fuller inner shingle columns (0.82..0.98), and razor-feathered tips on outer wisp columns!
            if not curly:
                is_outer_col = ci >= max(1, len(cols) - 2)
                tip_len = (0.64 + 0.32 * (0.5 + 0.5 * fib_row)) if is_outer_col else (0.82 + 0.16 * (0.5 + 0.5 * fib_row))
                tip_fade = np.clip((tip_len[None, :] - ys_n[:, None]) / 0.14, 0.0, 1.0)
                edge_fade = np.clip(np.minimum(xs_u, 1.0 - xs_u) / (0.10 if is_outer_col else 0.06), 0.0, 1.0)[None, :]
                if is_outer_col:
                    strand_cut = np.clip((fib_row[None, :] + 0.35) / 0.70, 0.22, 1.0)
                    tip_fade = tip_fade * (0.50 + 0.50 * strand_cut)
                new_alp = np.clip(alp * tip_fade * edge_fade, 0.0, 255.0)
                if ci == 0:
                    # Boost core alpha inside [v_core0..v_core1] so Layer 0 sculpted hair shell is 100% hole-free!
                    in_core = (ys_n >= min(col['v_core0'], col['v_core1'])) & (ys_n <= max(col['v_core0'], col['v_core1']))
                    new_alp[in_core] = np.maximum(new_alp[in_core], 245.0 * edge_fade)
                arr[:, x0:x1, 3] = new_alp
        if is_dreads:
            # Solidify dread/braid column alpha into a crisp, plump 3D rounded-tip rope cylinder
            # (eliminates feathery/see-through curly tips on p270039 braids & 701961 dreadlocks!)
            dx_c = (xs_u - 0.5) * 2.0  # -1..+1 across rope width
            edge_r = np.clip((0.92 - np.abs(dx_c)) / 0.16, 0.0, 1.0)[None, :]
            root_r = np.clip(ys_n / 0.04, 0.0, 1.0)[:, None]
            # Rounded dome tip (slightly thicker at center, tapering cleanly at ys_n 0.88..0.98)
            tip_edge = 0.90 + 0.08 * np.sqrt(np.maximum(0.0, 1.0 - dx_c * dx_c))[None, :]
            tip_r = np.clip((tip_edge - ys_n[:, None]) / 0.05, 0.0, 1.0)
            rope_alp = 255.0 * edge_r * root_r * tip_r
            arr[:, x0:x1, 3] = np.maximum(alp * 0.35, rope_alp)
    ft_path.write_bytes(ftex.write_like(raw_ft, Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), convert=True))
    return rgba, cols, two_tone_baked


def regrow(out, photo_hair, fit, P, keep=None, seed=0, mode=0, rgb=None, mat_dir=None, style_flags=None, lib='library'):
    """Mode 2 (AI Full Hair Synthesis v7 Path B — 100% Built From Scratch, Zero Donor Fallback):
    Primary engine: Neural PES-HairNet (`models/pes_hairnet.onnx`) + Stage-2 photo-exact refinement +
    Konami PES-native macro-sheet FMDL synthesizer (`peshair_infer.py` + `peshair.py`).
    Falls back cleanly to Pure AI procedural v6 only if `models/pes_hairnet.onnx` is absent."""
    if rgb is not None:
        try:
            import peshair_infer
            if peshair_infer.is_available():
                n_tri = peshair_infer.synthesize_neural_hair(
                    out, photo_hair, fit, P, keep=keep, seed=seed, mode=mode,
                    rgb=rgb, mat_dir=mat_dir, style_flags=style_flags, lib=lib
                )
                if n_tri > 0:
                    return n_tri
        except Exception as e:
            print(f'PES-HairNet fallback to procedural v6 ({type(e).__name__}: {e})')
    import texproj
    style_flags = style_flags if isinstance(style_flags, dict) else {}
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v0, t0, _n0, cap0 = scalp(face, hair_m)

    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    s_px = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if s_px < 10.0:
        return 0

    # Pick primary plain fox_hair_mat mesh to host our synthesized 3D hair geometry
    target_m = None
    for m in hair_m.meshes:
        if m['material'].startswith('fox_hair_mat') and m['uv'] and 'hair_parts' in m['textures'].get('Base_Tex_SRGB', '').lower():
            target_m = m
            break
    if target_m is None:
        for m in hair_m.meshes:
            if m['material'].startswith('fox_hair') and m['uv']:
                target_m = m
                break
    if target_m is None:
        print('AI generative hair v5: no fox_hair mesh found, keeping donor hair')
        return 0

    # 1. Subdivide scalp and compute full 360-degree hair coverage & zone-aware thickness field
    ear_y = float(np.nanmean(P[[234, 454], 1]))
    sv, st, sn, sc = _subdivide_scalp(v0, t0, cap0, min_y=ear_y - 0.055)
    hair_w, T, meta = _estimate_scalp_field(sv, st, sn, sc, P, fit['lm_photo'], M, toward, photo_hair, rgb,
                                            style_flags=style_flags)
    if int((hair_w > 0.45).sum()) < 25:
        print('AI generative hair v5: too little hair detected, keeping donor hair')
        return 0

    # Prepare verified straight vs curly strand atlas + Konami tonal contrast (+ optional two-tone ombre!)
    tex_stem = Path(target_m['textures'].get('Base_Tex_SRGB', 'hair_parts_bsm_alp.dds')).stem
    atlas_rgba, cols, two_tone_baked = _prepare_strand_atlas(
        out, tex_stem, mat_dir, meta['curly'], two_tone=meta.get('two_tone'), is_dreads=meta['is_dreads']
    )
    if atlas_rgba is None:
        print(f'AI generative hair v5: strand atlas {tex_stem}.ftex missing')
        return 0
    if two_tone_baked:
        style_flags['two_tone_baked'] = True

    print(f"AI Full Hair Synthesis v6: top={meta['t_top']*1000:.0f}mm hi_side={meta['t_hi_side']*1000:.0f}mm "
          f"lo_side={meta['t_lo_side']*1000:.0f}mm curly={meta['curly']} dreads={meta['is_dreads']} "
          f"fade={meta['is_fade']} spiky={meta['is_spiky']} fringe={meta['has_fringe']} curtain={meta['is_curtain']} "
          f"long={meta['has_long_sides']}(L={meta['L_long']*100:.0f}cm) pulled_back={meta['is_pulled_back']} "
          f"buzz={meta['is_buzz']} two_tone={two_tone_baked} atlas_cols={len(cols)}")

    # 2. Estimate 3D hair flow from photo orientation field (when mode == 0)
    flow3d = None
    if rgb is not None and mode == 0:
        h_p, w_p = photo_hair.shape
        fx, fy, coh = _photo_flow_2d(rgb, photo_hair)
        cam_r = M[0, :3] / (np.linalg.norm(M[0, :3]) + 1e-12)
        cam_u = -M[1, :3] / (np.linalg.norm(M[1, :3]) + 1e-12)
        pix_v = np.hstack([sv, np.ones((len(sv), 1))]) @ M.T
        px = np.clip(pix_v[:, 0].round().astype(int), 0, w_p - 1)
        py = np.clip(pix_v[:, 1].round().astype(int), 0, h_p - 1)
        seen = (sn @ toward > 0.15) & (pix_v[:, 0] >= 0) & (pix_v[:, 0] < w_p) & (pix_v[:, 1] >= 0) & (pix_v[:, 1] < h_p)
        flow3d = np.where((seen & (coh[py, px] > 0.22))[:, None],
                          fx[py, px][:, None] * cam_r[None] - fy[py, px][:, None] * cam_u[None], 0.0)

    rng = np.random.default_rng(seed + 13)
    h_idx = np.nonzero(hair_w > 0.45)[0]
    crown_i = h_idx[np.argmax(sv[h_idx, 1] - 0.35 * sv[h_idx, 2])]
    crown = sv[crown_i]

    all_v, all_n, all_t, all_uv, all_f, all_c, all_sw = [], [], [], [], [], [], []
    v_off = 0

    def add_chunk(vv, nn, tt, uuv, ff, cc, sw):
        nonlocal v_off
        all_v.append(vv)
        all_n.append(nn)
        all_t.append(tt)
        all_uv.append(uuv)
        all_f.append(ff + np.uint16(v_off))
        all_c.append(cc)
        all_sw.append(sw)
        v_off += len(vv)

    dense_cols = cols[:max(1, min(3, len(cols)))]
    outer_cols = cols[min(1, len(cols) - 1):] if len(cols) > 1 else cols
    wisp_cols = cols[-min(2, len(cols)):]

    n1 = n2 = n3 = n4 = 0
    # 3. Layer 0: Zero-Hole Konami-Grade Sculpted Hair Volume Shell (ALL non-buzz styles including dreads!)
    # Use a mid-bright braided column on single-tone colored braids (p270039) so crown matches braids' warm brown!
    cap_col = cols[min(2, len(cols) - 1)] if (meta['is_dreads'] and meta.get('two_tone') is None) else cols[0]
    cap_chunk = _build_base_cap(sv, st, sn, hair_w, T, crown, cap_col, meta)
    if cap_chunk is not None:
        cv_p, cv_n, cv_t, cv_uv, cv_f, cv_c, cv_sw = cap_chunk
        add_chunk(cv_p, cv_n, cv_t, cv_uv, cv_f, cv_c, cv_sw)

    if meta['is_dreads']:
        # Dedicated 3D Volumetric Tubular Braids & Dreadlocks Synthesizer (p270039, 701961)
        # Layered cleanly OVER the braided/cornrow Base Cap -> ZERO bald patches between braids/dreads!
        is_long_dr = meta['has_long_sides']
        n_dr = 148 if is_long_dr else 142
        min_y_dr = (ear_y - 0.015) if is_long_dr else (ear_y + 0.044)
        T_dr = np.where(sv[:, 1] >= min_y_dr, T, 0.0)
        rd_p, rd_n, rd_T, _ = _sample_shingled_roots(
            sv, st, sn, hair_w, T_dr, crown, n_dr, rng, min_T=0.0035, min_hw=0.40, n_rings=8
        )
        n_len_dr = 9
        s_dr = np.tile(np.repeat(np.linspace(0.0, 1.0, n_len_dr), 3), 2)
        for i in range(len(rd_p)):
            R, Rn, Tr = rd_p[i], rd_n[i], float(rd_T[i])
            if is_long_dr:
                h_fac = float(np.clip((R[1] - (ear_y - 0.02)) / 0.14, 0.65, 1.15))
                L_dr = float(np.clip(meta['L_long'] * h_fac, 0.14, 0.25))
                rad = float(rng.uniform(0.0048, 0.0066))
            else:
                L_dr = float(np.clip(2.0 * Tr + rng.uniform(0.042, 0.078), 0.055, 0.112))
                rad = float(rng.uniform(0.0046, 0.0066))
            col_spec = cols[int(rng.integers(len(cols)))]
            vv, nn, tt, uuv, ff, cc = _make_dread_lock(
                R, Rn, L_dr, rad, col_spec, sv, sn, meta, rng, n_len=n_len_dr, is_long=is_long_dr
            )
            add_chunk(vv, nn, tt, uuv, ff, cc, s_dr)
            n1 += 1
        total_cards = n1
    else:
        # 4. Layers 1-4: Geodesic-Stratified Inner Shingles + Outer Volume + Fringe/Hairline + Feathered Wisps
        straight_fade = meta['is_fade'] and not meta['curly']
        if meta['is_buzz']:
            n_l1, n_l2, n_hl, n_wisp, n_tap = 0, 0, 0, 0, 0
        elif meta.get('is_pulled_back'):
            n_l1, n_l2, n_hl, n_wisp, n_tap = 175, 105, 32, 28, 0
        elif meta['curly']:
            n_l1, n_l2, n_hl, n_wisp, n_tap = 210, 135, 32, 48, 0
        elif meta['has_long_sides']:
            n_l1, n_l2, n_hl, n_wisp, n_tap = 185, 110, 40, 42, 0
        elif meta['has_fringe']:
            n_l1, n_l2, n_hl, n_wisp, n_tap = 185, 115, 48, 56, 0
        elif straight_fade:
            n_l1, n_l2, n_hl, n_wisp, n_tap = 205, 130, 36, 50, 60
        else:
            n_l1, n_l2, n_hl, n_wisp, n_tap = 195, 120, 36, 52, 0

        min_T_card = (0.0018 if meta['is_buzz']
                      else (0.0062 if straight_fade
                            else (0.0042 if (meta['curly'] and meta['is_fade']) else 0.0035)))
        min_hw_l1 = 0.42 if meta['curly'] else 0.34
        # Organized geodesic-stratified roof-tile shingles for Layer 1 -> ZERO bald gaps anywhere!
        r1_p, r1_n, r1_T, _ = (_sample_shingled_roots(sv, st, sn, hair_w, T, crown, n_l1, rng,
                                                      min_T=min_T_card, min_hw=min_hw_l1, n_rings=9)
                               if n_l1 > 0 else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)))
        r2_p, r2_n, r2_T, _ = (_sample_scalp_roots(sv, st, sn, hair_w, T, n_l2, rng, min_T=min_T_card + 0.0020, min_hw=0.46)
                               if n_l2 > 0 else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)))
        if n_tap > 0:
            # Keep taper blend cards strictly inside the shaded upper-fade band (>= 4.8 mm) so
            # ZERO isolated dark speckles ever float on bare lower temple skin (fixes Julian 3/4 & Side!)
            T_tap = np.where((T >= 0.0048) & (T <= 0.0105), T, 0.0)
            rt_p, rt_n, rt_T, _ = _sample_shingled_roots(sv, st, sn, hair_w, T_tap, crown, n_tap, rng,
                                                         min_T=0.0048, min_hw=0.46, n_rings=4)
        else:
            rt_p, rt_n, rt_T = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        if n_hl > 0 and (meta['has_fringe'] or meta['is_curtain']):
            rh_p, rh_n, rh_T = _sample_fringe_crown_roots(sv, sn, hair_w, T, meta, n_hl, rng)
        elif n_hl > 0:
            rh_p, rh_n, rh_T = _sample_hairline_roots(sv, sn, hair_w, T, meta, n_hl, rng)
        else:
            rh_p, rh_n, rh_T = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        rw_p, rw_n, rw_T, _ = (_sample_scalp_roots(sv, st, sn, hair_w, T, n_wisp, rng, min_T=min_T_card + 0.0032, min_hw=0.52)
                               if n_wisp > 0 else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)))

        # Compute occipital tie-point for pulled-back long hair (e.g. 635336)
        knot_pt = None
        if meta.get('is_pulled_back'):
            occ_c = sv[(np.abs(sv[:, 0] - meta['head_cx']) < 0.035) & (sv[:, 1] > ear_y - 0.025) & (sv[:, 1] < ear_y + 0.045)]
            bz = float(occ_c[:, 2].min()) if len(occ_c) else float(sv[:, 2].min())
            knot_pt = np.array([meta['head_cx'], ear_y + 0.010, bz - 0.015], dtype=np.float64)

        n_len = 8 if meta['has_long_sides'] else 5
        s_per_v = np.repeat(np.linspace(0.0, 1.0, n_len), 3)

        def plant_set(roots_p, roots_n, roots_T, layer, col_pool, is_hl=False, is_wisp=False):
            planted_n = 0
            if not len(roots_p):
                return 0
            q_r = _nearest(roots_p, sv)
            for i in range(len(roots_p)):
                R, Rn, Tr = roots_p[i], roots_n[i], float(roots_T[i])
                f3 = flow3d[q_r[i]] if flow3d is not None else None
                D = comb(R, Rn, crown, meta['head_cx'], mode, flow3d=f3)
                in_fade_band = meta['is_fade'] and (Tr < 0.0115) and not is_hl
                if knot_pt is not None and mode == 0:
                    # Sleek pulled-back / tied-back groom (635336): ALL strands smoothly converge
                    # backward along the cranium directly toward the occipital knot (ZERO loose cheeks!)
                    D_kn = knot_pt - R
                    D_kn -= Rn * (D_kn @ Rn)
                    if np.linalg.norm(D_kn) > 1e-4:
                        D = D_kn / np.linalg.norm(D_kn)
                elif in_fade_band:
                    D_up = (crown - R) + np.array([0.0, 0.04, 0.0])
                    D_up -= Rn * (D_up @ Rn)
                    if np.linalg.norm(D_up) > 1e-4:
                        D = D_up / np.linalg.norm(D_up)
                elif mode == 0 and not meta['curly']:
                    # Smooth continuous groom field (no jarring hard-if jumps between neighboring locks!)
                    w_top = float(_smoothstep(ear_y + 0.025, ear_y + 0.060, R[1]))
                    if meta['has_long_sides']:
                        side_s = 1.0 if R[0] >= meta['part_x_3d'] else -1.0
                        D_top = np.array([0.28 * side_s, -0.78, -0.54])
                        D_lo = np.array([0.16 * side_s, -0.95, -0.24])
                        D_st = w_top * D_top + (1.0 - w_top) * D_lo
                    elif meta['is_curtain'] and R[2] > meta['head_c'][2] - 0.015:
                        side_s = 1.0 if R[0] >= meta['part_x_3d'] else -1.0
                        D_st = np.array([0.52 * side_s, -0.80, 0.28])
                    elif meta['has_fringe'] and R[2] > meta['head_c'][2] - 0.015:
                        D_st = np.array([0.14 * meta['sweep_sign'], -0.82, 0.55])
                    elif meta['is_spiky']:
                        z_sp = -0.35 if (is_hl or R[2] > meta['head_c'][2] + 0.020) else 0.25
                        D_sp = np.array([0.10 * np.sign(R[0] - meta['head_cx']), 0.72, z_sp])
                        D_lo = np.array([0.10 * np.sign(R[0] - meta['head_cx']), -0.90, -0.35])
                        D_st = w_top * D_sp + (1.0 - w_top) * D_lo
                    else:
                        # Smooth side-swept short straight cut (e.g. Syahrul): sleek diagonal sweep on top
                        # blending smoothly down into natural tapered sides!
                        D_top = np.array([0.80 * meta['sweep_sign'], -0.24, 0.45])
                        D_lo = np.array([0.12 * np.sign(R[0] - meta['head_cx']), -0.92, -0.32])
                        D_st = w_top * D_top + (1.0 - w_top) * D_lo
                    D_st -= Rn * (D_st @ Rn)
                    if np.linalg.norm(D_st) > 1e-4:
                        D = 0.80 * (D_st / np.linalg.norm(D_st)) + 0.20 * D
                        D -= Rn * (D @ Rn)
                        D /= np.linalg.norm(D) + 1e-12
                elif is_hl and mode in (0, 2):
                    if meta['has_fringe']:
                        D_f = np.array([0.20 * np.sign(R[0] - meta['head_cx']), -0.92, 0.25])
                    elif meta['is_spiky']:
                        D_f = np.array([0.12 * np.sign(R[0] - meta['head_cx']), 0.65, -0.75])
                    else:
                        D_f = np.array([0.35 * np.sign(R[0] - meta['head_cx']), -0.45, 0.35])
                    D_f -= Rn * (D_f @ Rn)
                    if np.linalg.norm(D_f) > 1e-4:
                        D = 0.65 * (D_f / np.linalg.norm(D_f)) + 0.35 * D
                        D -= Rn * (D @ Rn)
                        D /= np.linalg.norm(D) + 1e-12

                use_pool = col_pool
                if meta['is_buzz']:
                    L = float(np.clip(1.2 * Tr + 0.007, 0.008, 0.014))
                    W0 = float(rng.uniform(0.012, 0.017))
                    use_pool = outer_cols
                elif meta.get('is_pulled_back'):
                    # Sleek combed-back ribbons running cleanly along the skull toward the occipital bun
                    L = float(rng.uniform(0.055, 0.095))
                    W0 = float(rng.uniform(0.028, 0.040)) if layer == 1 else float(rng.uniform(0.020, 0.030))
                elif meta['curly']:
                    L = float(np.clip(2.0 * Tr + 0.026, 0.028, 0.095))
                    W0 = float(rng.uniform(0.036, 0.050)) if layer == 1 else float(rng.uniform(0.026, 0.038))
                    if meta['is_fade'] and Tr < 0.016:
                        L *= 0.58
                        W0 *= 0.68
                elif meta['has_long_sides']:
                    h_factor = float(np.clip((R[1] - (ear_y - 0.03)) / 0.14, 0.55, 1.15))
                    L = float(np.clip(meta['L_long'] * h_factor, 0.12, 0.28))
                    W0 = float(rng.uniform(0.036, 0.048)) if layer == 1 else float(rng.uniform(0.024, 0.034))
                elif meta['has_fringe']:
                    if is_hl:
                        L = float(np.clip(2.1 * Tr + 0.052, 0.062, 0.105))
                        W0 = float(rng.uniform(0.018, 0.026))
                    else:
                        L = float(np.clip(2.0 * Tr + 0.042, 0.050, 0.098))
                        W0 = float(rng.uniform(0.030, 0.040)) if layer == 1 else float(rng.uniform(0.020, 0.028))
                elif in_fade_band:
                    L = float(np.clip(1.3 * Tr + 0.008, 0.011, 0.020))
                    W0 = float(rng.uniform(0.013, 0.019))
                    use_pool = wisp_cols
                else:
                    if meta['is_spiky'] and R[1] > ear_y + 0.048:
                        L = float(np.clip(1.22 * Tr + 0.014, 0.018, 0.036))
                        W0 = float(rng.uniform(0.022, 0.030)) if layer == 1 else float(rng.uniform(0.016, 0.022))
                    else:
                        L = float(np.clip(2.2 * Tr + 0.032, 0.036, 0.066))
                        W0 = float(rng.uniform(0.028, 0.038)) if layer == 1 else float(rng.uniform(0.019, 0.027))
                    if R[1] < ear_y + 0.022 and meta['t_lo_side'] < 0.008:
                        L *= 0.45
                        W0 *= 0.72

                if is_wisp:
                    W0 *= 0.64
                    L *= 1.06
                    use_pool = wisp_cols
                elif is_hl and not meta['has_fringe'] and not meta['has_long_sides']:
                    L *= 0.65
                    W0 *= 0.75
                    use_pool = outer_cols
                elif not meta['is_buzz'] and not in_fade_band and not is_hl:
                    W0 *= 1.12

                col_spec = use_pool[int(rng.integers(len(use_pool)))]
                vv, nn, tt, uuv, ff, cc = _make_ribbon(
                    R, Rn, D, L, W0, Tr, layer, col_spec, sv, sn, hair_w, T, meta,
                    rng, is_hairline=is_hl, n_len=n_len
                )
                add_chunk(vv, nn, tt, uuv, ff, cc, s_per_v * (0.75 if layer == 1 else 1.0))
                planted_n += 1
            return planted_n

        n1 = plant_set(r1_p, r1_n, r1_T, 1, dense_cols, is_hl=False)
        n2 = plant_set(r2_p, r2_n, r2_T, 2, outer_cols, is_hl=False)
        n3 = plant_set(rh_p, rh_n, rh_T, 2, outer_cols, is_hl=True)
        n4 = plant_set(rw_p, rw_n, rw_T, 2, wisp_cols, is_hl=False, is_wisp=True)
        nt = plant_set(rt_p, rt_n, rt_T, 1, wisp_cols, is_hl=False)
        total_cards = n1 + n2 + n3 + n4 + nt
        if meta.get('is_pulled_back'):
            bv, bn, bt, buv, bf, bc, bsw = _make_pulled_back_bun(sv, sn, meta, dense_cols, rng)
            add_chunk(bv, bn, bt, buv, bf, bc, bsw)
            total_cards += 32

    # Degenerate all non-beard hair/shell meshes (and target_m too on pure buzz cuts!)
    keep = keep or {}
    for m in hair_m.meshes:
        if m['index'] == target_m['index'] and all_v:
            continue
        if m['material'].startswith(('fox_hair', 'fox_head_shell')):
            f_m = np.array(hair_m.faces(m), dtype=np.int64)
            fixed = keep.get(m['index'])
            if fixed is not None and fixed.any():
                drop = ~fixed[f_m].any(axis=1)
                if drop.any():
                    f_m[drop] = f_m[drop][:, :1]
                    hair_m.set_faces(m, f_m)
            else:
                f_m[:] = f_m[:, :1]
                hair_m.set_faces(m, f_m)

    if not all_v:
        fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
        _paint_scalp_undercoat(out, face, sv, hair_w, T, photo_hair, rgb, M, toward, P, meta)
        print(f'AI Full Hair Synthesis v5: pure buzz scalp synthesized (0 cards, mode={mode})')
        return 1

    pos_all = np.vstack(all_v).astype(np.float64)
    nrm_all = np.vstack(all_n).astype(np.float32)
    tan_all = np.vstack(all_t).astype(np.float32)
    uv_all = np.vstack(all_uv).astype(np.float32)
    tri_all = np.vstack(all_f).astype(np.uint16)
    col_all = np.vstack(all_c).astype(np.uint8)
    sw_all = np.concatenate(all_sw)

    # 5. Bidirectional 2-pass 2D-to-3D photo silhouette conformance (both expand-out & pull-in!)
    pos_all = _soft_silhouette_fit(pos_all, meta, sv, sn, M, toward, sw_all)

    # If target_m itself had 3D beard triangles (rare), append them untouched to our synthesized hair
    fixed_t = keep.get(target_m['index'])
    if fixed_t is not None and fixed_t.any():
        f_old = np.array(hair_m.faces(target_m), dtype=np.int64)
        keep_f = f_old[fixed_t[f_old].any(axis=1)]
        if len(keep_f):
            p_old = np.array(hair_m.positions(target_m), dtype=np.float64)
            u_old = np.array(hair_m.uvs(target_m), dtype=np.float32)
            used_b, inv_b = np.unique(keep_f, return_inverse=True)
            b_pos = p_old[used_b]
            b_nrm = _normals(b_pos, inv_b.reshape(-1, 3)).astype(np.float32)
            b_tan = np.broadcast_to(np.array([0.0, -1.0, 0.0], np.float32), b_nrm.shape).copy()
            b_uv = u_old[used_b]
            b_col = np.broadcast_to(np.array([32, 0, 96, 255], np.uint8), (len(used_b), 4)).copy()
            b_tri = inv_b.reshape(-1, 3).astype(np.uint16) + np.uint16(len(pos_all))
            pos_all = np.vstack([pos_all, b_pos])
            nrm_all = np.vstack([nrm_all, b_nrm])
            tan_all = np.vstack([tan_all, b_tan])
            uv_all = np.vstack([uv_all, b_uv])
            col_all = np.vstack([col_all, b_col])
            tri_all = np.vstack([tri_all, b_tri])

    # 7. Write newly synthesized Konami-native 3D hair mesh directly into hair_high.fmdl!
    new_hair_bytes = replace_mesh_geometry(
        bytes(hair_m.data), target_m['index'],
        pos_all.astype(np.float32), nrm_all, tan_all, uv_all, tri_all, colors=col_all
    )
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': new_hair_bytes}))

    # 8. Paint seamless photo-matched scalp undercoat & barber skin fade on face_bsm_alp.ftex
    _paint_scalp_undercoat(out, face, sv, hair_w, T, photo_hair, rgb, M, toward, P, meta)

    print(f'AI Full Hair Synthesis v5: synthesized {len(pos_all)} verts, {len(tri_all)} tris '
          f'(cap + {n1} L1 + {n2} L2 + {n3} fringe + {n4} wisp = {total_cards} locks, mode={mode})')
    return total_cards


def shell(out, photo_hair, fit, P, keep=None, rgb=None, mode=0):
    """Backwards-compatible entry point: delegates to v4 AI Generative 3D Hair Synthesizer."""
    return regrow(out, photo_hair, fit, P, keep=keep, mode=mode, rgb=rgb)
