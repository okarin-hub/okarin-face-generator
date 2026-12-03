"""Anatomical facial aging & wrinkles synthesizer for PES 2021 Konami template UV textures.

Synthesizes photorealistic age creases, skin-adaptive crevice shading, raised dermal cushions,
mature micro-pore weathering, and matching 3D tangent-space normal-map relief (`face_bsm_alp` +
`face_nrm`) directly on standard PES 2021 Konami face UV layout — working cleanly even when the
source photo is a completely smooth young face.

Pure NumPy + OpenCV only (zero heavy ML/matplotlib imports, safe in GUI & frozen exe).
"""
import threading
import cv2
import numpy as np

_CACHE = {}
_CACHE_LOCK = threading.Lock()


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fbm_noise(h, w, seed=71):
    """Deterministic multi-octave zero-mean organic skin noise (0..1 -> -1..+1) at (h, w)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp = 0.55
    for grid in (16, 32, 64, 128):
        g = rng.standard_normal((grid, grid)).astype(np.float32)
        up = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += amp * up
        amp *= 0.52
    acc -= float(acc.mean())
    acc /= max(float(acc.std()), 1e-4)
    return acc


def _micro_skin_grain(h, w, seed=137):
    """Fine mature dermal cross-hatch & weathered pore grain (zero-mean, std~1)."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((max(128, h // 2), max(128, w // 2))).astype(np.float32)
    fine = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    sc = max(h / 1024.0, 0.5)
    # Subtle anisotropic criss-cross dermal grain (horizontal + diagonal micro-lines)
    gx = cv2.GaussianBlur(fine, (0, 0), sigmaX=1.6 * sc, sigmaY=0.55 * sc)
    gy = cv2.GaussianBlur(fine, (0, 0), sigmaX=0.65 * sc, sigmaY=1.35 * sc)
    hp = (0.60 * gx + 0.40 * gy) - cv2.GaussianBlur(fine, (0, 0), 4.5 * sc)
    hp /= max(float(hp.std()), 1e-4)
    return hp.astype(np.float32)


def _draw_crease_curve(pts_uv, width_uv, strength, h, w, uu, vv, n_low, n_hi,
                       taper_ends=True, ridge_dir=None, ridge_gain=0.0):
    """Evaluate a smooth organic wrinkle trough (and optional adjacent dermal cushion ridge)
    along a polyline `pts_uv` [(u, v), ...] in normalized UV space.
    Returns `(trough, ridge)` float32 arrays of shape `(h, w)`."""
    pts = np.asarray(pts_uv, np.float32)
    # Dense arc-length parameterization (64 samples) for smooth sub-pixel curves
    seg_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_in = np.concatenate([[0.0], np.cumsum(seg_d)])
    total = float(s_in[-1])
    if total < 1e-5:
        return np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    s_out = np.linspace(0.0, total, 48, dtype=np.float32)
    cu = np.interp(s_out, s_in, pts[:, 0])
    cv = np.interp(s_out, s_in, pts[:, 1])
    t_norm = s_out / total

    # Bounding box optimization: only evaluate pixels near the curve!
    pad = width_uv * 5.0 + 0.015
    u0, u1 = max(0.0, float(cu.min()) - pad), min(1.0, float(cu.max()) + pad)
    v0, v1 = max(0.0, float(cv.min()) - pad), min(1.0, float(cv.max()) + pad)
    x0, x1 = max(0, int(np.floor(u0 * w))), min(w, int(np.ceil(u1 * w)))
    y0, y1 = max(0, int(np.floor(v0 * h))), min(h, int(np.ceil(v1 * h)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)

    sub_u = uu[y0:y1, x0:x1]
    sub_v = vv[y0:y1, x0:x1]
    # Organic micro-wobble on coordinates so wrinkles undulate like real skin, never compass arcs
    wob = width_uv * 0.65
    wu = sub_u + n_low[y0:y1, x0:x1] * wob
    wv = sub_v + n_hi[y0:y1, x0:x1] * wob

    # Vectorized nearest-segment signed distance & along-curve parameter `t`
    ax, ay = cu[:-1], cv[:-1]
    bx, by = cu[1:], cv[1:]
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy + 1e-12

    best_d2 = np.full(sub_u.shape, 1e9, np.float32)
    best_t = np.zeros(sub_u.shape, np.float32)
    best_s = np.zeros(sub_u.shape, np.float32)  # signed perpendicular offset

    for i in range(len(ax)):
        px = wu - ax[i]
        py = wv - ay[i]
        proj = np.clip((px * dx[i] + py * dy[i]) / seg_len2[i], 0.0, 1.0)
        rx = px - proj * dx[i]
        ry = py - proj * dy[i]
        d2 = rx * rx + ry * ry
        closer = d2 < best_d2
        if closer.any():
            best_d2[closer] = d2[closer]
            best_t[closer] = t_norm[i] + proj[closer] * (t_norm[i + 1] - t_norm[i])
            if ridge_dir is not None:
                # Signed dot product with desired ridge direction (ru, rv)
                best_s[closer] = rx[closer] * ridge_dir[0] + ry[closer] * ridge_dir[1]

    dist = np.sqrt(best_d2)
    # Natural depth modulation along the crease (organic breaks/fades so it never looks drawn with a pen)
    mod = np.clip(0.84 + 0.24 * n_hi[y0:y1, x0:x1], 0.42, 1.18)
    end_w = (np.maximum(np.sin(np.pi * np.clip(best_t, 0.0, 1.0)), 0.0) ** 0.55) if taper_ends else np.ones_like(best_t)
    # Sharp V-U skin fold profile (sharp center crease + soft outer shoulder)
    w_loc = width_uv * (0.85 + 0.25 * end_w)
    tr_sub = np.exp(-0.5 * (dist / np.maximum(w_loc, 1e-5)) ** 1.65) * end_w * mod * float(strength)

    trough = np.zeros((h, w), np.float32)
    trough[y0:y1, x0:x1] = tr_sub
    ridge = np.zeros((h, w), np.float32)
    if ridge_dir is not None and ridge_gain > 0.0:
        # Raised skin puff/cushion offset gently along `ridge_dir` next to deep creases (nasolabial / eye-bag)
        off_c = width_uv * 2.05
        rd_sub = (np.exp(-0.5 * ((best_s - off_c) / max(width_uv * 1.45, 1e-5)) ** 2)
                  * np.exp(-0.5 * (dist / max(width_uv * 3.8, 1e-5)) ** 2)
                  * end_w * float(ridge_gain))
        ridge[y0:y1, x0:x1] = rd_sub
    return trough, ridge


def _build_maps(h, w):
    """Precompute deterministic Konami-UV anatomical aging relief maps at `(h, w)` (cached)."""
    key = (int(h), int(w))
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit

    vv, uu = np.mgrid[0:h, 0:w].astype(np.float32)
    uu = (uu + 0.5) / float(w)
    vv = (vv + 0.5) / float(h)

    n_low = _fbm_noise(h, w, seed=71)
    n_hi = _fbm_noise(h, w, seed=113)
    grain = _micro_skin_grain(h, w, seed=137)

    deep = np.zeros((h, w), np.float32)
    fine = np.zeros((h, w), np.float32)
    ridge = np.zeros((h, w), np.float32)

    def add_line(pts, width, str_d, str_f=0.0, rdir=None, rgain=0.0, mirror=False):
        tr, rg = _draw_crease_curve(pts, width, 1.0, h, w, uu, vv, n_low, n_hi,
                                    taper_ends=True, ridge_dir=rdir, ridge_gain=rgain)
        if str_d > 0.0:
            np.maximum(deep, tr * str_d, out=deep)
        if str_f > 0.0:
            np.maximum(fine, tr * str_f, out=fine)
        if rgain > 0.0:
            np.maximum(ridge, rg, out=ridge)
        if mirror:
            mpts = [(1.0 - u, v) for (u, v) in pts]
            mrdir = (-rdir[0], rdir[1]) if rdir is not None else None
            tr2, rg2 = _draw_crease_curve(mpts, width, 1.0, h, w, uu, vv, n_low, n_hi,
                                          taper_ends=True, ridge_dir=mrdir, ridge_gain=rgain)
            if str_d > 0.0:
                np.maximum(deep, tr2 * str_d, out=deep)
            if str_f > 0.0:
                np.maximum(fine, tr2 * str_f, out=fine)
            if rgain > 0.0:
                np.maximum(ridge, rg2, out=ridge)

    # 1. FOREHEAD EXPRESSION LINES (v = 0.20..0.265, gentle organic brow-arch M-wave, softly broken across temples)
    #    Centered on Konami forehead UV (forehead_top=0.217, forehead_mid=0.245, brow=0.288)
    for v_base, span, wd, sd, sf, rg in (
        (0.204, 0.155, 0.0023, 0.48, 0.38, 0.16),
        (0.223, 0.180, 0.0026, 0.76, 0.48, 0.24),
        (0.244, 0.186, 0.0027, 0.82, 0.54, 0.25),
        (0.263, 0.140, 0.0022, 0.52, 0.40, 0.14),
    ):
        us = np.linspace(0.5 - span, 0.5 + span, 11)
        # Subtle anatomical M-arch: gently rises over brow arches (u ~ 0.40 / 0.60), dips slightly at glabella (0.50)
        vs = v_base - 0.0050 * np.cos((us - 0.5) / max(span, 0.05) * np.pi * 1.15) ** 2 + 0.0035 * np.exp(-((us - 0.5) / 0.055) ** 2)
        add_line(list(zip(us, vs)), wd, sd, sf, rdir=(0.0, -1.0), rgain=rg)

    # 2. GLABELLA "11" FROWN CREASES (compact strictly between inner brows, v = 0.280..0.318)
    add_line([(0.489, 0.280), (0.490, 0.299), (0.492, 0.317)], 0.0020, 0.62, 0.38, rdir=(-1.0, 0.0), rgain=0.14, mirror=True)
    # Subtle horizontal nasal-bridge crease (procerus line)
    add_line([(0.484, 0.330), (0.500, 0.333), (0.516, 0.330)], 0.0018, 0.36, 0.28, rdir=(0.0, -1.0), rgain=0.08)

    # 3. CROW'S FEET (radiating delicate laugh-line fans from outer eye corners u=0.354 / 0.646, v=0.376)
    for dy_end, dx_len, wd, sd, sf in (
        (-0.024, 0.058, 0.0015, 0.46, 0.72),
        (-0.006, 0.068, 0.0017, 0.64, 0.90),
        (+0.015, 0.064, 0.0017, 0.62, 0.86),
        (+0.034, 0.050, 0.0014, 0.42, 0.66),
    ):
        u0, v0 = 0.352, 0.376
        u_mid = u0 - dx_len * 0.52
        v_mid = v0 + dy_end * 0.42
        u_end = u0 - dx_len
        v_end = v0 + dy_end
        add_line([(u0, v0), (u_mid, v_mid), (u_end, v_end)], wd, sd, sf, mirror=True)

    # 4. UNDER-EYE TEAR TROUGHS (EYE BAGS) + FINE LOWER-LID CREASES
    #    Main tear-trough groove below lower eyelid (0.436, 0.402 -> 0.356, 0.420), with soft upper bag cushion
    add_line([(0.436, 0.402), (0.410, 0.418), (0.382, 0.424), (0.354, 0.418)],
             0.0044, 0.80, 0.46, rdir=(0.0, -1.0), rgain=0.36, mirror=True)
    #    Fine lower-eyelid creases right beneath the lash line (v ~ 0.394..0.408)
    add_line([(0.428, 0.395), (0.396, 0.401), (0.362, 0.396)], 0.0014, 0.35, 0.68, mirror=True)
    add_line([(0.424, 0.404), (0.394, 0.411), (0.360, 0.406)], 0.0015, 0.42, 0.74, mirror=True)

    # 5. NASOLABIAL FOLDS (SMILE LINES — anchor of mature face realism!)
    #    Sweeps from outer nostril wing (0.448, 0.494) around upper cheek (0.406, 0.562) to below mouth corner (0.404, 0.642)
    add_line([(0.448, 0.495), (0.423, 0.526), (0.407, 0.566), (0.403, 0.606), (0.408, 0.646)],
             0.0052, 1.00, 0.58, rdir=(-0.92, -0.38), rgain=0.46, mirror=True)
    #    Sharper inner dermal crease core inside the upper nasolabial groove
    add_line([(0.449, 0.496), (0.426, 0.528), (0.411, 0.568), (0.408, 0.604)],
             0.0021, 0.86, 0.62, mirror=True)

    # 6. MARIONETTE LINES & CHEEK-HOLLOW CREASES (cleanly lateral of mouth corners, never cutting lip edge)
    add_line([(0.414, 0.630), (0.408, 0.660), (0.406, 0.692)],
             0.0034, 0.54, 0.26, rdir=(-0.95, -0.25), rgain=0.20, mirror=True)
    #    Subtle secondary lateral cheek-smile crease
    add_line([(0.374, 0.552), (0.370, 0.592), (0.376, 0.630)],
             0.0024, 0.46, 0.40, mirror=True)
    #    Subtle chin labiomental crease below lower lip (v ~ 0.684)
    add_line([(0.462, 0.684), (0.500, 0.680), (0.538, 0.684)],
             0.0030, 0.44, 0.22, rdir=(0.0, 1.0), rgain=0.14)

    # 7. SUBTLE UPPER-NECK HORIZONTAL COLLAR CREASES (natural aged neck continuity, v ~ 0.80..0.86)
    for v_nk, sd in ((0.812, 0.36), (0.848, 0.32)):
        us = np.linspace(0.32, 0.68, 9)
        vs = v_nk + 0.008 * np.cos((us - 0.5) / 0.18 * np.pi * 0.5)
        add_line(list(zip(us, vs)), 0.0030, sd, 0.20, rdir=(0.0, -1.0), rgain=0.10)

    # ---- ANATOMICAL EXCLUSION MASK (keep eyes, lips, nostrils, ears 100% untouched!) ----
    protect = np.ones((h, w), np.float32)
    # Eye sockets (right u=0.394, left u=0.606, v=0.374)
    for eu in (0.395, 0.605):
        re = np.hypot((uu - eu) / 0.044, (vv - 0.373) / 0.022)
        protect *= _smoothstep(0.75, 1.25, re)
    # Lips & mouth interior (u=0.500, v=0.625)
    rm = np.hypot((uu - 0.500) / 0.076, (vv - 0.624) / 0.036)
    protect *= _smoothstep(0.80, 1.25, rm)
    # Nostril openings (u=0.474 / 0.526, v=0.512)
    for nu in (0.474, 0.526):
        rn = np.hypot((uu - nu) / 0.018, (vv - 0.512) / 0.016)
        protect *= _smoothstep(0.70, 1.25, rn)
    # Fade smoothly outside central face + front neck (never crease scalp/ears/back of neck)
    face_zone = _smoothstep(0.155, 0.195, vv) * (1.0 - _smoothstep(0.86, 0.93, vv))
    face_zone *= _smoothstep(0.18, 0.25, uu) * (1.0 - _smoothstep(0.75, 0.82, uu))
    protect *= face_zone

    # Skin pore weathering zone (cheeks, forehead, temples, chin, front neck)
    pore_zone = _smoothstep(0.18, 0.23, vv) * (1.0 - _smoothstep(0.78, 0.86, vv))
    pore_zone *= _smoothstep(0.24, 0.31, uu) * (1.0 - _smoothstep(0.69, 0.76, uu)) * protect

    deep *= protect
    fine *= protect
    ridge *= protect

    # Analytical relief heightfield for 3D normal map (negative = recessed crease trough, positive = raised ridge)
    height = (0.35 * ridge - 0.88 * deep - 0.52 * fine + 0.08 * grain * pore_zone).astype(np.float32)

    res = {
        'deep': deep.astype(np.float32),
        'fine': fine.astype(np.float32),
        'ridge': ridge.astype(np.float32),
        'grain': (grain * pore_zone).astype(np.float32),
        'pore_zone': pore_zone.astype(np.float32),
        'height': height,
    }
    with _CACHE_LOCK:
        if len(_CACHE) >= 4:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = res
    return res


def apply_albedo(tex_rgba, amount, masks=None):
    """Apply anatomical aging / wrinkles to `face_bsm_alp` RGBA uint8 (`amount`: 0..100%).
    Skin-tone adaptive in CIELAB: darkens wrinkle crevices naturally across light, tan, and dark skin,
    adds subtle dermal cushion highlights & weathered micro-pores, and excludes hair/brows/beard/eyes/lips."""
    amt = float(np.clip(amount or 0.0, 0.0, 100.0)) / 100.0
    if amt <= 1e-4:
        return tex_rgba
    h, w = tex_rgba.shape[:2]
    m = _build_maps(h, w)

    # Exclude painted scalp hair, eyebrows, and beard cleanly using texproj.region_weights
    try:
        import texproj
        parts = texproj.region_weights(tex_rgba, masks)
        hw = np.clip(sum(parts.values()), 0.0, 1.0).astype(np.float32)
        if hw.shape != (h, w):
            hw = cv2.resize(hw, (w, h), interpolation=cv2.INTER_LINEAR)
        skin_w = 1.0 - np.clip(hw * 1.4, 0.0, 1.0)
    except Exception:  # noqa: BLE001
        skin_w = np.ones((h, w), np.float32)

    # Progressive age curve:
    #   - 0..40%: fine crow's feet, soft nasolabial & subtle forehead expression lines (age ~32-40)
    #   - 40..100%: deepening forehead furrows, glabella 11, under-eye bags, marionette lines & mature pores (age ~45-62)
    k_fine = amt ** 0.78
    k_deep = np.clip((amt - 0.06) / 0.94, 0.0, 1.0) ** 1.12
    k_mature = np.clip((amt - 0.25) / 0.75, 0.0, 1.0)

    trough = np.clip(m['deep'] * k_deep * 0.90 + m['fine'] * k_fine * 0.56, 0.0, 1.25) * skin_w
    crest = m['ridge'] * k_deep * skin_w
    pore = m['grain'] * (0.35 * k_fine + 0.65 * k_mature) * skin_w

    # Skin-adaptive CIELAB shading (OpenCV Lab: L 0..255, a/b centered at 128)
    lab = cv2.cvtColor(tex_rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    # Scale darkening proportionally to local skin brightness so both pale EU (L~175) and dark AF (L~80) look natural!
    l_scale = np.clip(L / 155.0, 0.42, 1.18)

    # Deep anatomical crevice shadow + warm dermal subsurface scattering inside folds (+a/+b tiny warmth, never grey!)
    dL_trough = -24.5 * trough * l_scale
    dL_crest = +6.5 * crest * l_scale
    dL_pore = 2.6 * pore * l_scale
    lab[..., 0] = np.clip(L + dL_trough + dL_crest + dL_pore, 0.0, 255.0)
    # Subtle warm blood-tone / shadow tint inside creases + gentle mature desaturation on weathered skin
    lab[..., 1] = np.clip(lab[..., 1] + 2.2 * trough - (lab[..., 1] - 128.0) * (0.07 * k_mature * m['pore_zone'] * skin_w), 0.0, 255.0)
    lab[..., 2] = np.clip(lab[..., 2] + 1.6 * trough + 0.8 * k_mature * m['pore_zone'] * skin_w, 0.0, 255.0)

    out = tex_rgba.copy()
    out[:, :, :3] = cv2.cvtColor(np.clip(lab + 0.5, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out


def apply_normal(nrm_rgba, amount, tex_rgba=None, masks=None):
    """Inject matching 3D tangent-space wrinkle relief into `face_nrm` RGBA uint8 (`amount`: 0..100%).
    Automatically detects Fox Engine normal channels (R/G vs A/G) via `texproj.nrm_channels`."""
    amt = float(np.clip(amount or 0.0, 0.0, 100.0)) / 100.0
    if amt <= 1e-4 or nrm_rgba is None:
        return nrm_rgba
    h, w = nrm_rgba.shape[:2]
    m = _build_maps(h, w)

    import texproj
    xc, yc = texproj.nrm_channels(nrm_rgba)
    if tex_rgba is not None:
        try:
            parts = texproj.region_weights(tex_rgba, masks)
            hw = np.clip(sum(parts.values()), 0.0, 1.0).astype(np.float32)
            if hw.shape != (h, w):
                hw = cv2.resize(hw, (w, h), interpolation=cv2.INTER_LINEAR)
            skin_w = 1.0 - np.clip(hw * 1.4, 0.0, 1.0)
        except Exception:  # noqa: BLE001
            skin_w = np.ones((h, w), np.float32)
    else:
        skin_w = np.ones((h, w), np.float32)

    # Analytical Sobel gradient of anatomical wrinkle heightfield (scaled cleanly to resolution)
    sc = max(h / 1024.0, 0.5)
    H_map = cv2.GaussianBlur(m['height'], (0, 0), 0.65 * sc)
    gx = cv2.Sobel(H_map, cv2.CV_32F, 1, 0, ksize=3) * sc
    gy = cv2.Sobel(H_map, cv2.CV_32F, 0, 1, ksize=3) * sc

    # Progressive 3D normal strength (subtle crisp creases at 30%, deeply sculpted mature relief at 90-100%)
    gain = 42.0 * (amt ** 0.90)
    dx = np.clip(-gx * gain, -46.0, 46.0) * skin_w
    dy = np.clip(+gy * gain, -46.0, 46.0) * skin_w

    out = nrm_rgba.astype(np.float32)
    out[..., xc] = np.clip(out[..., xc] + dx, 0.0, 255.0)
    out[..., yc] = np.clip(out[..., yc] + dy, 0.0, 255.0)
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)
