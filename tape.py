"""3D-mapped procedural sports tape, cohesive hand bandages & kinesio tape for PES 2021 arms & thighs.

Generates non-destructive Tab 04 texture layers (`arm_bsm.ftex`, `thigh_bsm.ftex`) directly in the real
3D surface space of the bundled/Sider PES meshes (`arm.fmdl`, `hand_l.fmdl`, `hand_r.fmdl`,
`thigh_short.fmdl`), so bandages wrap seamlessly across UV seams with:
  - authentic directional woven cotton / cohesive / kinesio twill grain;
  - helical overlapping wrap ridges & soft crease shadows on bandages;
  - layered strip-over-strip drop shadows & crisp rounded ends on kinesio tape;
  - subtle contact shadows onto the underlying skin;
  - full custom color support (white, cream, black, blue, yellow, red, pink, green, or any RGB).

Zero heavy ML/matplotlib imports: safe in pure GUI Python and frozen PyInstaller builds.
"""
import math
from pathlib import Path
import cv2
import numpy as np
import body

COLORS = (
    ('Putih',  (232, 229, 222)),
    ('Krem',   (220, 208, 182)),
    ('Hitam',  (36, 38, 42)),
    ('Biru',   (36, 98, 186)),
    ('Kuning', (224, 190, 44)),
    ('Merah',  (176, 36, 38)),
    ('Pink',   (206, 62, 134)),
    ('Hijau',  (34, 140, 82)),
)

ARM_PRESETS = (
    ('wrist',      'Wrist Tape (Pergelangan)'),
    ('hand_thumb', 'Hand & Thumb Wrap (Benzema)'),
    ('palm_boxer', 'Full Palm / Boxer Wrap'),
    ('fingers',    'Finger Tape (Perban Jari)'),
)

THIGH_PRESETS = (
    ('knee_x',     'Knee X-Wrap (Kinesio Lutut)'),
    ('thigh_y',    'Thigh Y-Strip (Kinesio Paha)'),
    ('dual_strip', 'Dual Vertical Strip (2 Pita)'),
)

FINGERS = (
    ('thumb',  'Jempol'),
    ('index',  'Telunjuk'),
    ('middle', 'Tengah'),
    ('ring',   'Manis'),
    ('pinky',  'Kelingking'),
)

SIDES = (
    ('right', 'Kanan pemain'),
    ('left',  'Kiri pemain'),
    ('both',  'Keduanya'),
)

_WORK_RES = 1024
_GEOM_CACHE = {}  # (lib_key, part) -> cached 3D texel map + anatomy


def _lib_key(lib):
    return str(Path(lib).resolve()).lower() if lib else ''


def _dilate_pos(pos, valid, px=4):
    """Expand 3D surface positions by `px` texels into adjacent unused UV margin so DX11 mipmaps
    never pull bare skin / black background across UV island seams."""
    out = pos.copy()
    v = valid.copy()
    for _ in range(px):
        # 4-neighbor shift fill into newly reached boundary pixels
        grow = cv2.dilate(v.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        edge = grow & ~v
        if not edge.any():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(v.shape, np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(v, dy, axis=0), dx, axis=1)
            sp = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            if dy == -1:
                sv[-1, :] = False
            elif dy == 1:
                sv[0, :] = False
            if dx == -1:
                sv[:, -1] = False
            elif dx == 1:
                sv[:, 0] = False
            m = edge & sv
            acc[m] += sp[m]
            cnt[m] += 1.0
        hit = cnt > 0
        out[hit] = acc[hit] / cnt[hit, None]
        v[hit] = True
    return out, v


def _connected_components(n_verts, tris, mask):
    adj = [set() for _ in range(n_verts)]
    for a, b, c in tris:
        a, b, c = int(a), int(b), int(c)
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    rem = set(np.nonzero(mask)[0].tolist())
    comps = []
    while rem:
        st = next(iter(rem))
        rem.remove(st)
        q, comp = [st], []
        while q:
            u = q.pop()
            comp.append(u)
            for nb in adj[u]:
                if nb in rem:
                    rem.remove(nb)
                    q.append(nb)
        if len(comp) >= 15:
            comps.append(np.array(comp, dtype=np.int64))
    return comps


def _fit_arm_anatomy(lib):
    """Derive canonical left-side (`|X|`) wrist origin, forearm axis, hand frame, and exact 5 finger
    3D bone segments directly from the active PES `arm.fmdl` + `hand_l.fmdl` meshes."""
    hand_parts = body.model_parts(lib, 'arm', only='hand_l.fmdl')
    arm_parts = body.model_parts(lib, 'arm', only='arm.fmdl')
    if not hand_parts or not arm_parts:
        return None
    v_hl, _uv_hl, t_hl = hand_parts[0]
    v_arm, _uv_arm, _t_arm = arm_parts[0]

    # Wrist origin right at proximal ring of hand_l
    wrist_m = (v_hl[:, 0] < v_hl[:, 0].min() + 0.025) & (v_hl[:, 1] > v_hl[:, 1].max() - 0.030)
    origin = v_hl[wrist_m].mean(0).astype(np.float32)

    dists = np.linalg.norm(v_hl - origin, axis=1)
    tip_c = v_hl[dists > np.percentile(dists, 85)].mean(0)
    ha = tip_c - origin
    ha = (ha / (np.linalg.norm(ha) + 1e-12)).astype(np.float32)

    wa = np.array([0.0, 0.0, 1.0], np.float32)
    wa = wa - float(wa @ ha) * ha
    wa /= float(np.linalg.norm(wa) + 1e-12)
    da = np.cross(ha, wa)
    da /= float(np.linalg.norm(da) + 1e-12)
    if da[1] < 0:
        da = -da

    # Forearm axis from mid-forearm/elbow to wrist (canonical left arm X > 0.15)
    va = v_arm[v_arm[:, 0] > 0.15]
    elbow_m = np.abs(va[:, 0] - (origin[0] - 0.18)) < 0.025
    elbow = va[elbow_m].mean(0) if elbow_m.any() else origin + np.array([-0.18, 0.18, -0.04])
    fa = origin - elbow
    fa = (fa / (np.linalg.norm(fa) + 1e-12)).astype(np.float32)

    rel = v_hl - origin
    s = rel @ ha
    w = rel @ wa

    # Segment 4 main fingers (index..pinky) via connected components distal to finger webs
    fingers = {}
    comps4 = _connected_components(len(v_hl), t_hl, s > 0.130)
    comps4.sort(key=lambda c: -float(w[c].mean()))
    for name, comp in zip(('index', 'middle', 'ring', 'pinky'), comps4[:4]):
        pts = v_hl[comp]
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        ax = vt[0]
        if float(ax @ ha) < 0:
            ax = -ax
        proj = (pts - c) @ ax
        p0 = c + float(proj.min()) * ax
        p1 = c + float(proj.max()) * ax
        perp = np.linalg.norm((pts - c) - proj[:, None] * ax[None, :], axis=1)
        fingers[name] = {
            'p0': p0.astype(np.float32),
            'p1': p1.astype(np.float32),
            'ax': ax.astype(np.float32),
            'len': float(proj.max() - proj.min()),
            'rad': float(max(np.percentile(perp, 95), 0.011)),
        }

    # Segment thumb via connected component along +width_ax
    comps_t = _connected_components(len(v_hl), t_hl, w > 0.052)
    if comps_t:
        comp = max(comps_t, key=len)
        pts = v_hl[comp]
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        ax = vt[0]
        if float(ax @ wa) < 0:
            ax = -ax
        proj = (pts - c) @ ax
        p0 = c + float(proj.min()) * ax
        p1 = c + float(proj.max()) * ax
        perp = np.linalg.norm((pts - c) - proj[:, None] * ax[None, :], axis=1)
        fingers['thumb'] = {
            'p0': p0.astype(np.float32),
            'p1': p1.astype(np.float32),
            'ax': ax.astype(np.float32),
            'len': float(proj.max() - proj.min()),
            'rad': float(max(np.percentile(perp, 95), 0.016)),
        }

    return {
        'origin': origin,
        'ha': ha,
        'wa': wa,
        'da': da,
        'fa': fa,
        'fingers': fingers,
    }


def _fit_thigh_anatomy(meshes):
    """Derive canonical left-leg (`|X|`) centerline `(cx(y), cz(y))`, surface radius `R(y)`, and patella
    center height `y_knee` directly from the full thigh+knee+shin mesh."""
    v = np.vstack([m[0] for m in meshes])
    vl = np.stack([np.abs(v[:, 0]), v[:, 1], v[:, 2]], axis=1)
    y_min, y_max = float(vl[:, 1].min()), float(vl[:, 1].max())
    ys = np.linspace(y_min, y_max, 25)
    cxs, czs, rs, y_ok = [], [], [], []
    for y0 in ys:
        band = vl[np.abs(vl[:, 1] - y0) < 0.022]
        if len(band) < 10:
            continue
        cx = float(band[:, 0].mean())
        cz = float(band[:, 2].mean())
        r = float(np.median(np.hypot(band[:, 0] - cx, band[:, 2] - cz)))
        y_ok.append(float(y0))
        cxs.append(cx)
        czs.append(cz)
        rs.append(max(r, 0.04))
    y_arr = np.array(y_ok, np.float32)
    # Fit smooth degree-2 curves to centerline (cx, cz) and radius R(y) so slice-to-slice mesh jitter
    # never causes wavy edges on vertical kinesio tape strips!
    deg = min(2, max(1, len(y_arr) - 1))
    cx_poly = np.poly1d(np.polyfit(y_arr, cxs, deg))
    cz_poly = np.poly1d(np.polyfit(y_arr, czs, deg))
    r_poly = np.poly1d(np.polyfit(y_arr, rs, deg))
    ys_dense = np.linspace(y_min, y_max, 64).astype(np.float32)
    # Patella center in PES 2021 adult skeleton sits at Y ≈ 0.542 m (right between thigh_middle cutoff 0.489
    # and thigh_long cutoff 0.580; adaptively clamped if custom mesh uses slightly different scale).
    y_knee = 0.542 if (y_min < 0.52 and y_max > 0.72) else float(y_min + 0.42 * (y_max - y_min))
    return {
        'ys': ys_dense,
        'cxs': cx_poly(ys_dense).astype(np.float32),
        'czs': cz_poly(ys_dense).astype(np.float32),
        'rs': np.maximum(r_poly(ys_dense), 0.04).astype(np.float32),
        'y_knee': float(y_knee),
        'y_min': y_min,
        'y_max': y_max,
    }


def _get_geom(lib, part):
    """Cached 3D texel map (`_WORK_RES x _WORK_RES`) + fitted anatomy for `arm` or `thigh`."""
    key = (_lib_key(lib), part)
    if key in _GEOM_CACHE:
        return _GEOM_CACHE[key]
    meshes = body.model_parts(lib, part)
    if not meshes:
        return None
    surf = body.surface(meshes, part) if part == 'thigh' else meshes
    pos, nrm = body.texel_map(surf, _WORK_RES, _WORK_RES)
    valid = ~np.isnan(pos[..., 0])
    pos_d, valid_d = _dilate_pos(pos, valid, px=4)
    nrm_d, _ = _dilate_pos(nrm, valid, px=4)
    anat = _fit_arm_anatomy(lib) if part == 'arm' else _fit_thigh_anatomy(surf)
    if anat is None:
        return None
    data = {
        'pos': pos_d,
        'nrm': nrm_d,
        'valid': valid_d,
        'strict_valid': valid,
        'anat': anat,
    }
    _GEOM_CACHE[key] = data
    return data


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _dist_polyline_2d(u, v, pts):
    """Exact 2D Euclidean distance + local arc-length parameter `(dist, along, across)` from grid `(u, v)`
    to a polyline `pts` (`[(u0, v0), (u1, v1), ...]`) — yields crisp capsule-ended kinesio tape strips."""
    best_d2 = np.full(u.shape, np.inf, np.float32)
    best_along = np.zeros(u.shape, np.float32)
    best_across = np.zeros(u.shape, np.float32)
    cum = 0.0
    for i in range(len(pts) - 1):
        ax, ay = float(pts[i][0]), float(pts[i][1])
        bx, by = float(pts[i + 1][0]), float(pts[i + 1][1])
        vx, vy = bx - ax, by - ay
        seg_len2 = vx * vx + vy * vy
        seg_len = math.sqrt(max(seg_len2, 1e-12))
        px, py = u - ax, v - ay
        t = np.clip((px * vx + py * vy) / max(seg_len2, 1e-12), 0.0, 1.0)
        qx = px - t * vx
        qy = py - t * vy
        d2 = qx * qx + qy * qy
        better = d2 < best_d2
        if better.any():
            best_d2[better] = d2[better]
            best_along[better] = cum + t[better] * seg_len
            # Signed perpendicular distance for local across-strip weave coordinate
            best_across[better] = (px[better] * (-vy) + py[better] * vx) / seg_len
        cum += seg_len
    return np.sqrt(best_d2), best_along, best_across


def _arm_masks(P, anat, preset, width=1.0, fingers=('ring', 'pinky'), finger_rings=1):
    """Evaluate 3D arm/hand sports bandage mask + local fabric wrap coordinates `(along, across, wrap_phase)`
    on canonical left-side 3D points `P = (|x|, y, z)`."""
    O = anat['origin']
    ha, wa, da, fa = anat['ha'], anat['wa'], anat['da'], anat['fa']
    rel = P - O[None, None, :]
    s = rel[..., 0] * ha[0] + rel[..., 1] * ha[1] + rel[..., 2] * ha[2]
    w = rel[..., 0] * wa[0] + rel[..., 1] * wa[1] + rel[..., 2] * wa[2]
    d = rel[..., 0] * da[0] + rel[..., 1] * da[1] + rel[..., 2] * da[2]
    # Forearm axial coord (perpendicular to forearm bone, continuous across wrist seam)
    sf = rel[..., 0] * fa[0] + rel[..., 1] * fa[1] + rel[..., 2] * fa[2]
    # Circumferential angle around limb (continuous 360 deg wrap without UV seam jumps!)
    phi = np.arctan2(d, w)

    # Subtle cohesive cloth torn-edge organic micro-waviness (~0.45 mm)
    edge_wav = (0.00055 * np.sin(phi * 7.0 + s * 45.0)
                + 0.00035 * np.sin(phi * 13.0 - s * 80.0))

    ws = float(np.clip(width, 0.65, 1.45))
    # Default outputs
    cov = np.zeros(s.shape, np.float32)
    along = (phi * 0.032).astype(np.float32)    # circumferential meters (along tape wrap!)
    across = s.astype(np.float32)               # axial meters (across tape width)
    wrap_pitch = 0.0145                         # ~14.5 mm per overlapping spiral turn
    wrap_phase = (s / wrap_pitch + phi / (2.0 * np.pi)).astype(np.float32)

    if preset == 'wrist':
        # Snug athletic wrist cuff wrapping cleanly around distal forearm & wrist joint
        s0 = -0.068 * ws + edge_wav
        s1 = 0.012 + 0.004 * ws + edge_wav
        m_lo = _smoothstep(s0 - 0.0018, s0 + 0.0018, sf)
        m_hi = 1.0 - _smoothstep(s1 - 0.0018, s1 + 0.0018, sf)
        cov = m_lo * m_hi
        across = sf.astype(np.float32)
        wrap_phase = (sf / 0.014 + phi / (2.0 * np.pi)).astype(np.float32)

    elif preset == 'hand_thumb':
        # Benzema / Suarez cohesive wrap (Photos 1 & 3 + Benzema real arm_bsm reference):
        # 1) Wrist cuff from distal forearm up to wrist crease
        s_lo = -0.072 * ws + edge_wav
        m_lo = _smoothstep(s_lo - 0.0018, s_lo + 0.0018, sf)
        # 2) Diagonal spica line across back-of-hand & palm from ulnar wrist (w=-0.035, s=0.018)
        #    rising diagonally to the thumb-index web (w=+0.052, s=0.095)!
        s_diag = 0.044 + 0.78 * w + 0.004 * (ws - 1.0) + edge_wav
        # Keep the diagonal top crisp, stopping before index/middle/ring/pinky knuckles
        s_max_palm = np.minimum(s_diag, 0.098 + edge_wav)
        m_wrist_palm = m_lo * (1.0 - _smoothstep(s_max_palm - 0.0020, s_max_palm + 0.0020, s))

        # 3) Thumb spica sleeve wrapping cleanly around thumb metacarpal + proximal phalanx
        m_thumb = np.zeros_like(cov)
        th = anat['fingers'].get('thumb')
        if th is not None:
            rt = P - th['p0'][None, None, :]
            ax = th['ax']
            t_proj = rt[..., 0] * ax[0] + rt[..., 1] * ax[1] + rt[..., 2] * ax[2]
            t_perp = np.sqrt(np.maximum(0.0, (rt ** 2).sum(-1) - t_proj ** 2))
            t_norm = t_proj / max(th['len'], 1e-4)
            # Extend down slightly into thumb base (t_norm >= -0.35) and stop cleanly before thumb nail (0.74)!
            t_end = 0.72 + 0.05 * (ws - 1.0) + edge_wav * 8.0
            m_t_lo = _smoothstep(-0.38, -0.25, t_norm)
            m_t_hi = 1.0 - _smoothstep(t_end - 0.035, t_end + 0.035, t_norm)
            m_t_r = 1.0 - _smoothstep(th['rad'] * 1.15, th['rad'] * 1.45, t_perp)
            m_thumb = m_t_lo * m_t_hi * m_t_r

        cov = np.maximum(m_wrist_palm, m_thumb)
        # Helical wrap coordinate angled slightly to follow the thumb spica diagonal!
        diag_s = s - 0.32 * w
        across = diag_s.astype(np.float32)
        wrap_phase = (diag_s / 0.0145 + phi / (2.0 * np.pi)).astype(np.float32)

    elif preset == 'palm_boxer':
        # Full palm / boxer hand wrap (Photo 2 top-left):
        # Wraps lower forearm + wrist + full palm & back of hand right up to knuckles (4 fingers free),
        # with a clean opening for the thumb!
        s_lo = -0.088 * ws + edge_wav
        # Slight anatomical curve across knuckles (middle slightly higher than pinky)
        s_knuckle = 0.114 - 0.12 * np.abs(w - 0.005) - 0.004 * (w < -0.03) + edge_wav
        m_lo = _smoothstep(s_lo - 0.0018, s_lo + 0.0018, sf)
        m_hi = 1.0 - _smoothstep(s_knuckle - 0.0020, s_knuckle + 0.0020, s)
        cov = m_lo * m_hi

        # Exclude thumb shaft so thumb emerges cleanly out of the side opening!
        th = anat['fingers'].get('thumb')
        if th is not None:
            rt = P - th['p0'][None, None, :]
            ax = th['ax']
            t_proj = rt[..., 0] * ax[0] + rt[..., 1] * ax[1] + rt[..., 2] * ax[2]
            t_perp = np.sqrt(np.maximum(0.0, (rt ** 2).sum(-1) - t_proj ** 2))
            t_norm = t_proj / max(th['len'], 1e-4)
            # Carve thumb out starting near thumb MCP crease (t_norm > -0.10)
            in_thumb = _smoothstep(-0.14, -0.02, t_norm) * (1.0 - _smoothstep(th['rad'] * 1.05, th['rad'] * 1.35, t_perp))
            cov = cov * (1.0 - in_thumb)

        across = s.astype(np.float32)
        wrap_phase = ((s + 0.12 * w) / 0.0155 + phi / (2.0 * np.pi)).astype(np.float32)

    elif preset == 'fingers':
        # Individual finger athletic tape rings (Photo 1 cream 2-ring & Photo 2 black 4-finger rings)
        sel = [f for f in (fingers or ()) if f in anat['fingers']]
        if not sel:
            sel = ['ring', 'pinky']
        rings = 2 if int(finger_rings) >= 2 else 1
        along = np.zeros_like(cov)
        across = np.zeros_like(cov)
        wrap_phase = np.zeros_like(cov)

        for fname in sel:
            fg = anat['fingers'][fname]
            rt = P - fg['p0'][None, None, :]
            ax = fg['ax']
            t_proj = rt[..., 0] * ax[0] + rt[..., 1] * ax[1] + rt[..., 2] * ax[2]
            perp_vec = rt - t_proj[..., None] * ax[None, None, :]
            t_perp = np.sqrt(np.maximum(0.0, (perp_vec ** 2).sum(-1)))
            t_norm = t_proj / max(fg['len'], 1e-4)
            # Tight radial mask so tape NEVER bleeds onto neighboring fingers!
            r_lim = fg['rad'] * (1.18 if fname != 'thumb' else 1.15)
            m_r = 1.0 - _smoothstep(r_lim * 0.92, r_lim * 1.16, t_perp)

            # Local circumferential angle around this specific finger
            u1 = np.cross(ax, da)
            u1_n = float(np.linalg.norm(u1))
            u1 = (u1 / u1_n) if u1_n > 1e-4 else wa
            u2 = np.cross(ax, u1)
            f_phi = np.arctan2(
                perp_vec[..., 0] * u2[0] + perp_vec[..., 1] * u2[1] + perp_vec[..., 2] * u2[2],
                perp_vec[..., 0] * u1[0] + perp_vec[..., 1] * u1[1] + perp_vec[..., 2] * u1[2],
            )
            f_wav = 0.008 * np.sin(f_phi * 6.0)

            if rings == 1:
                # Single snug athletic ring centered on proximal-middle phalanx
                half_span = 0.19 * ws
                center = 0.40 if fname != 'thumb' else 0.44
                t0, t1 = center - half_span + f_wav, center + half_span + f_wav
                m_t = _smoothstep(t0 - 0.025, t0 + 0.025, t_norm) * (1.0 - _smoothstep(t1 - 0.025, t1 + 0.025, t_norm))
            else:
                # Two-ring athletic tape (like Photo 1) with clean exposed joint crease in between
                hw = 0.135 * ws
                r1 = _smoothstep(0.24 - hw + f_wav - 0.022, 0.24 - hw + f_wav + 0.022, t_norm) * (
                    1.0 - _smoothstep(0.24 + hw + f_wav - 0.022, 0.24 + hw + f_wav + 0.022, t_norm)
                )
                r2 = _smoothstep(0.66 - hw + f_wav - 0.022, 0.66 - hw + f_wav + 0.022, t_norm) * (
                    1.0 - _smoothstep(0.66 + hw + f_wav - 0.022, 0.66 + hw + f_wav + 0.022, t_norm)
                )
                m_t = np.maximum(r1, r2)

            fm = m_t * m_r
            upd = fm > cov
            cov = np.maximum(cov, fm)
            along[upd] = (f_phi[upd] * 0.011).astype(np.float32)
            across[upd] = t_proj[upd].astype(np.float32)
            wrap_phase[upd] = (t_proj[upd] / 0.009 + f_phi[upd] / (2.0 * np.pi)).astype(np.float32)

    return cov, along, across, wrap_phase


def _thigh_strips(P, anat, preset, width=1.0):
    """Evaluate 3D thigh/knee kinesio tape strips on canonical left-leg 3D points `P = (|x|, y, z)`.
    Returns `(cov, along, across, overlap_shadow)` where each strip has crisp rounded capsule ends and
    upper strips cast subtle physical drop shadows onto lower strips where they cross."""
    y = P[..., 1]
    cx = np.interp(y, anat['ys'], anat['cxs']).astype(np.float32)
    cz = np.interp(y, anat['ys'], anat['czs']).astype(np.float32)
    rad = np.interp(y, anat['ys'], anat['rs']).astype(np.float32)

    dx = P[..., 0] - cx
    dz = P[..., 2] - cz
    # theta = 0 at dead front of thigh/kneecap (+Z), >0 outer/lateral (+|X|), <0 inner/medial
    theta = np.arctan2(dx, dz)
    u_arc = (theta * rad).astype(np.float32)        # metric surface arc-length from front center (m)
    v_y = (y - anat['y_knee']).astype(np.float32)   # metric height relative to patella center (m)

    # Half-width of standard 5 cm KT Tape strip (~2.1 cm half-width scaled by width slider)
    ws = float(np.clip(width, 0.65, 1.45))
    hw = 0.0175 * ws

    # Each entry: (polyline_pts_in_(u_arc, v_y), strip_half_width)
    strips = []
    if preset == 'knee_x':
        # Athletic patella-cradle X-wrap (Photos 4 & 6):
        # 1) Lateral outer-shin -> curves around outer patella -> crosses above knee to medial lower quad
        strips.append(([(0.000, -0.108), (0.022, -0.064), (0.046, -0.018), (0.046, 0.024),
                        (0.020, 0.068), (-0.014, 0.108), (-0.040, 0.146)], hw * 0.86))
        # 2) Medial inner-shin -> curves around inner patella -> crosses above knee to lateral lower quad
        strips.append(([(0.000, -0.108), (-0.022, -0.064), (-0.046, -0.018), (-0.046, 0.024),
                        (-0.020, 0.068), (0.014, 0.108), (0.040, 0.146)], hw * 0.86))
        # 3) Clean curved patellar-tendon anchor strap right beneath the kneecap (like Photo 4 & 6)
        strips.append(([(-0.046, -0.058), (-0.018, -0.052), (0.018, -0.052), (0.046, -0.058)], hw * 0.82))
        # 4) Outer lateral support strip curving cleanly beside the upper X arm with a crisp skin gap (Photo 4)
        strips.append(([(0.058, 0.138), (0.072, 0.088), (0.074, 0.036)], hw * 0.72))

    elif preset == 'thigh_y':
        # Sculpted Y / V quadriceps kinesio tape (Photo 5):
        # Smooth anchor stem above outer-front knee, forking cleanly up front & outer quad
        strips.append(([(0.016, 0.018), (0.013, 0.056), (0.004, 0.098), (-0.014, 0.146),
                        (-0.022, 0.194), (-0.018, 0.234)], hw * 0.80))
        strips.append(([(0.016, 0.018), (0.020, 0.056), (0.034, 0.098), (0.056, 0.144),
                        (0.066, 0.192), (0.060, 0.232)], hw * 0.80))

    elif preset == 'dual_strip':
        # Pro-footballer dual parallel vertical kinesio strips along front-outer quadriceps & knee flanks
        strips.append(([(-0.028, -0.038), (-0.030, 0.025), (-0.028, 0.098), (-0.024, 0.172),
                        (-0.020, 0.234)], hw * 0.82))
        strips.append(([(0.032, -0.038), (0.034, 0.025), (0.034, 0.098), (0.032, 0.172),
                        (0.030, 0.234)], hw * 0.82))

    cov = np.zeros(u_arc.shape, np.float32)
    along = np.zeros(u_arc.shape, np.float32)
    across = np.zeros(u_arc.shape, np.float32)
    overlap_sh = np.zeros(u_arc.shape, np.float32)
    front_ok = np.abs(theta) < 2.25  # never wrap erroneously across the back-of-leg branch cut

    aa = 0.0014  # crisp ~1.4 mm anti-aliased edge
    for pts, shw in strips:
        dist, s_along, s_across = _dist_polyline_2d(u_arc, v_y, pts)
        m = (1.0 - _smoothstep(shw - aa, shw + aa, dist)) * front_ok
        # Upper strip casts subtle 2.5 mm drop shadow onto already-laid lower strips
        halo = (1.0 - _smoothstep(shw, shw + 0.0055, dist)) * (1.0 - m) * front_ok
        overlap_sh = np.maximum(overlap_sh, halo * (cov > 0.3))
        top = m > 0.5
        along = np.where(top, s_along, along)
        across = np.where(top, s_across, across)
        # Keep existing overlap shadow ONLY where not overwritten by the new top strip
        overlap_sh = np.where(top, 0.0, overlap_sh)
        cov = np.maximum(cov, m)

    return cov, along, across, overlap_sh


def _aniso_wrinkles(along, across):
    """Multi-octave stretched fabric tension wrinkles & irregular overlapping pleats aligned along the
    bandage wrap direction — reproduces the authentic 3D cloth folds seen in real hand bandages."""
    # Warp coordinate smoothly so pleats bend organically rather than looking like synthetic parallel stripes
    warp = (0.0022 * np.sin(along * 42.0 + across * 35.0)
            + 0.0014 * np.cos(along * 78.0 - across * 55.0))
    ac_w = across + warp
    # Sharp pinched cloth folds (1 - |sin| creates narrow shadowed creases + broad rounded cloth ridges!)
    p1 = 1.0 - np.abs(np.sin(ac_w * (np.pi / 0.0052) + 0.55 * np.sin(along * 26.0)))
    p2 = 1.0 - np.abs(np.sin((ac_w + 0.0019) * (np.pi / 0.0031) - 0.70 * np.sin(along * 44.0 + 1.1)))
    p3 = np.sin(ac_w * (2.0 * np.pi / 0.0095) + 0.9 * np.sin(along * 18.0 + 2.3))
    # Combine into a realistic cloth wrinkle heightfield (-1..+1, narrower deep crevices!)
    h_wr = (0.50 * (p1 ** 1.4 - 0.45) + 0.32 * (p2 ** 1.6 - 0.42) + 0.18 * p3).astype(np.float32)
    return h_wr


def _shade_fabric(base_rgb, cov, along, across, wrap_phase, overlap_sh, is_bandage=True):
    """True 3D heightfield cloth & athletic bandage material shader.
    Synthesizes physical cloth thickness bevels, irregular crisscrossed overlapping bandage steps,
    stretched fabric tension pleats, fine woven cotton gauze micro-texture, directional top-down
    normal lighting (dH/dx, dH/dy), deep crevice AO, and matte cotton fiber scatter — so textures
    read as genuine 3D wrapped fabric under Fox Engine lighting instead of flat body paint."""
    h, w = along.shape
    c_raw = np.asarray(base_rgb, np.float32).reshape(1, 1, 3)
    # Soft matte-cotton saturation/headroom guard: prevents neon custom colors (e.g. #FF0000) from
    # blowing out highlights and losing 3D fold contrast under Fox Engine's bright stadium tone curve.
    c_gray = 0.299 * c_raw[..., 0:1] + 0.587 * c_raw[..., 1:2] + 0.114 * c_raw[..., 2:3]
    c = c_gray + (c_raw - c_gray) * 0.88
    c = np.minimum(c, 232.0)
    lum = float(0.299 * c[0, 0, 0] + 0.587 * c[0, 0, 1] + 0.114 * c[0, 0, 2]) / 255.0

    # Deterministic fine textile fiber micro-grain
    rng = np.random.default_rng(2026)
    noise_hi = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    noise_md = cv2.resize(rng.normal(0.0, 1.0, (max(2, h // 4), max(2, w // 4))).astype(np.float32),
                          (w, h), interpolation=cv2.INTER_LINEAR)

    # Physical 3D border bevel (raised cloth thickness at outer edge of tape/bandage!)
    # Smoothly ramps from 0 at cov=0 to 1.0 inside core, creating a crisp 3D rounded fabric edge!
    k_bev = max(5, (min(h, w) // 90) | 1)
    edge_h = np.clip(cv2.GaussianBlur(cov, (k_bev, k_bev), max(1.2, k_bev * 0.35)), 0.0, 1.0)
    # Border AO darkens the extreme outer 1-2 px lip slightly to separate cloth from skin
    lip_ao = np.clip(1.0 - cov, 0.0, 1.0) * cov * 4.0

    if is_bandage:
        # 1. Multi-layer irregular crisscrossed wrapped bandage steps (just like real hand-wrapped cloth!)
        # Layer A: primary diagonal wrap; Layer B: slight counter-angled cross-wrap with organic phase wobble
        wobble_a = 0.16 * np.sin(along * 22.0 + across * 48.0) + 0.09 * np.cos(along * 49.0)
        wobble_b = 0.18 * np.cos(along * 27.0 - across * 52.0)
        ph_a = wrap_phase + wobble_a
        ph_b = wrap_phase * 0.78 - along * 11.5 + wobble_b + 0.37

        fa = ph_a - np.floor(ph_a)  # 0..1 within each primary strip turn
        fb = ph_b - np.floor(ph_b)  # 0..1 within secondary cross-wrapped turn

        # Sawtooth 3D physical cloth thickness step (sharp drop at overlap edge, gentle rounded cloth dome)
        step_a = np.power(np.clip(fa, 0.0, 1.0), 0.55) * 0.80 + 0.20 * np.sin(fa * np.pi)
        step_b = np.power(np.clip(fb, 0.0, 1.0), 0.60) * 0.80 + 0.20 * np.sin(fb * np.pi)
        # Blend primary & secondary crisscrossed strip layers organically across the bandage
        cross_w = 0.28 + 0.22 * np.sin(across * 62.0 + along * 15.0)
        step_h = (1.0 - cross_w) * step_a + cross_w * step_b

        # Deep physical undercut shadow right beneath each overlapping folded strip edge + bright folded lip!
        seam_ao_a = np.exp(-((fa / 0.115) ** 2))
        seam_ao_b = np.exp(-((fb / 0.105) ** 2))
        seam_ao = np.clip(seam_ao_a * 0.92 + seam_ao_b * 0.48 * cross_w * 2.2, 0.0, 1.15)
        ridge_hi = np.clip(
            np.exp(-(((1.0 - fa) / 0.085) ** 2)) * 0.85
            + np.exp(-(((1.0 - fb) / 0.085) ** 2)) * 0.35 * cross_w * 2.0,
            0.0, 1.0,
        )

        # 2. Longitudinal stretched cloth tension pleats / wrinkles
        wr_h = _aniso_wrinkles(along, across)
        wr_crevice = np.clip(-wr_h, 0.0, 1.0) ** 1.35

        # 3. Crisp woven cohesive cotton-gauze micro-texture
        rib = np.sin(along * (2.0 * np.pi / 0.0017) + 0.38 * np.sin(across * (2.0 * np.pi / 0.006)))
        cross_th = np.sin(across * (2.0 * np.pi / 0.00115))
        weave = 0.54 * rib + 0.28 * cross_th + 0.18 * (rib * cross_th)

        # 4. Assemble physical 3D cloth heightfield & compute directional top-down normal shading!
        height = (1.35 * step_h + 0.65 * wr_h + 0.55 * edge_h + 0.14 * weave + 0.10 * noise_md).astype(np.float32)
        gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        # Top-front studio/stadium lighting direction (-0.25, -0.78, +0.58) in UV/image space (top-lit!)
        inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + 0.35 * 0.35)
        ndotl = np.clip((-gx * 0.28 - gy * 0.82 + 0.35 * 0.50) * inv_len, -0.65, 0.85)

        # Combine directional 3D relief + deep crevice/overlap AO + cotton weave + bevel highlight
        ao = 1.0 - np.clip(0.38 * seam_ao + 0.24 * wr_crevice + 0.14 * lip_ao, 0.0, 0.58)
        rel = 0.24 * ndotl + 0.13 * ridge_hi + 0.055 * weave + 0.022 * noise_hi + 0.030 * noise_md
        # Matte cotton micro-fiber scatter on sunlit fold crests (gives fabric tactile chalkiness, never plastic!)
        crest_sheen = np.clip(0.55 * ridge_hi + 0.45 * np.maximum(ndotl, 0.0) + 0.20 * np.maximum(weave, 0.0), 0.0, 1.0)
    else:
        # Kinesio tape (KT Tape): embossed 3D die-cut strip bevel + matte cotton-twill weave +
        # subtle stretched tension waves + deep strip-over-strip drop shadow!
        twill = np.sin((along + across) * (2.0 * np.pi / 0.0016))
        fine_y = np.sin(along * (2.0 * np.pi / 0.0010))
        wave = 0.35 * np.sin(along * (2.0 * np.pi / 0.015) + 0.45 * np.sin(across * 90.0))
        weave = 0.55 * twill + 0.45 * fine_y

        height = (1.25 * edge_h + 0.22 * wave + 0.10 * weave + 0.08 * noise_md).astype(np.float32)
        gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + 0.38 * 0.38)
        ndotl = np.clip((-gx * 0.30 - gy * 0.80 + 0.38 * 0.52) * inv_len, -0.60, 0.80)

        ao = 1.0 - np.clip(0.36 * overlap_sh + 0.16 * lip_ao, 0.0, 0.52)
        rel = 0.22 * ndotl + 0.040 * weave + 0.020 * noise_hi + 0.024 * noise_md
        crest_sheen = np.clip(0.55 * np.maximum(ndotl, 0.0) + 0.18 * np.maximum(weave, 0.0), 0.0, 1.0)

    # Color-preserving 3D cloth shading across full luminance range (White -> Red/Blue -> Jet Black!):
    # 1. Multiply base cloth by crevice AO & directional relief
    rgb = c * (ao * (1.0 + rel))[..., None]
    # 2. Add subtle neutral-warm matte cotton fiber highlight on crests (makes red/black/blue look like
    #    real fibrous cloth instead of glossy painted skin!)
    sheen_amt = (16.0 + 18.0 * (1.0 - lum)) if is_bandage else (11.0 + 14.0 * (1.0 - lum))
    sheen_col = np.array([[[1.0, 0.99, 0.97]]], np.float32)
    rgb = rgb + (crest_sheen * ao)[..., None] * sheen_amt * sheen_col
    # 3. Keep dark fabrics (e.g. jet black) readable in creases & ridges
    dark_boost = max(0.0, 1.0 - lum * 2.4)
    if dark_boost > 0.01:
        rgb = rgb + (rel * ao)[..., None] * (22.0 * dark_boost)
    return np.clip(np.nan_to_num(rgb, nan=0.0), 0.0, 248.0).astype(np.uint8)


def render_layer(lib, part, shape, preset, side='right', color=(240, 238, 232),
                 width=1.0, fingers=('ring', 'pinky'), finger_rings=1, name=None):
    """Render a realistic 3D-mapped sports tape / kinesio tape layer ready for Tab 04's layer stack.

    Args:
        lib: Library path (for `body.model_parts`, auto-uses bundled `library/skin/common_package.fpk`).
        part: `'arm'` or `'thigh'`.
        shape: Target texture `(H, W)` (e.g. `(2048, 2048)`).
        preset: Preset ID (`'wrist'`, `'hand_thumb'`, `'palm_boxer'`, `'fingers'` for arm;
                `'knee_x'`, `'thigh_y'`, `'dual_strip'` for thigh).
        side: `'right'`, `'left'`, or `'both'` (player's anatomical left/right).
        color: `(R, G, B)` uint8 tuple.
        width: Width / coverage scale (`0.7 .. 1.4`, default `1.0`).
        fingers: Tuple/list of finger keys for `'fingers'` preset.
        finger_rings: `1` or `2` rings per finger for `'fingers'` preset.
        name: Optional layer name for Tab 04 Layers Panel.

    Returns:
        Tab 04 layer dict `{'rgb': (H,W,3) uint8, 'mask': (H,W) uint8, 'name': str, 'visible': True, 'opacity': 1.0}`,
        or `None` if 3D body models are unavailable.
    """
    H, W = int(shape[0]), int(shape[1])
    geom = _get_geom(lib, part)
    if geom is None:
        return None

    pos = geom['pos']
    valid = geom['valid']
    anat = geom['anat']

    # Select anatomical side (PES player faces +Z -> X > 0 is player's LEFT, X < 0 is player's RIGHT)
    if side == 'left':
        side_ok = valid & (pos[..., 0] >= -0.002)
    elif side == 'right':
        side_ok = valid & (pos[..., 0] <= 0.002)
    else:
        side_ok = valid

    # Canonical left-side 3D points `(|x|, y, z)` (sanitize NaN off-UV pixels so no runtime warnings!)
    pos_clean = np.nan_to_num(pos, nan=0.0)
    P = np.stack([np.abs(pos_clean[..., 0]), pos_clean[..., 1], pos_clean[..., 2]], axis=-1).astype(np.float32)

    if part == 'arm':
        cov, along, across, wrap_phase = _arm_masks(
            P, anat, preset, width=width, fingers=fingers, finger_rings=finger_rings)
        overlap_sh = np.zeros_like(cov)
        is_bandage = True
    else:
        cov, along, across, overlap_sh = _thigh_strips(P, anat, preset, width=width)
        wrap_phase = np.zeros_like(cov)
        is_bandage = False

    cov = np.where(side_ok, cov, 0.0).astype(np.float32)

    out_rgb = np.zeros((H, W, 3), np.uint8)
    out_mask = np.zeros((H, W), np.uint8)

    # Process ONLY the active tape bounding box at target resolution (~4-5x faster at 2048x2048!)
    ys_nz, xs_nz = np.nonzero(cov > 0.005)
    if len(ys_nz):
        wh, ww = cov.shape
        pad = 6
        y0_lo = max(0, int(ys_nz.min()) - pad)
        y1_lo = min(wh, int(ys_nz.max()) + pad + 1)
        x0_lo = max(0, int(xs_nz.min()) - pad)
        x1_lo = min(ww, int(xs_nz.max()) + pad + 1)

        y0 = max(0, int(round(y0_lo * H / wh)))
        y1 = min(H, int(round(y1_lo * H / wh)))
        x0 = max(0, int(round(x0_lo * W / ww)))
        x1 = min(W, int(round(x1_lo * W / ww)))
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)

        sl = (slice(y0_lo, y1_lo), slice(x0_lo, x1_lo))
        if (bh, bw) != (y1_lo - y0_lo, x1_lo - x0_lo):
            cov_hi = cv2.resize(cov[sl], (bw, bh), interpolation=cv2.INTER_LINEAR)
            along_hi = cv2.resize(along[sl], (bw, bh), interpolation=cv2.INTER_LINEAR)
            across_hi = cv2.resize(across[sl], (bw, bh), interpolation=cv2.INTER_LINEAR)
            wrap_hi = cv2.resize(wrap_phase[sl], (bw, bh), interpolation=cv2.INTER_LINEAR)
            ov_hi = cv2.resize(overlap_sh[sl], (bw, bh), interpolation=cv2.INTER_LINEAR)
            val_hi = cv2.resize(valid[sl].astype(np.uint8), (bw, bh), interpolation=cv2.INTER_NEAREST) > 0
        else:
            cov_hi, along_hi, across_hi = cov[sl], along[sl], across[sl]
            wrap_hi, ov_hi, val_hi = wrap_phase[sl], overlap_sh[sl], valid[sl]

        fabric_rgb = _shade_fabric(color, cov_hi, along_hi, across_hi, wrap_hi, ov_hi, is_bandage=is_bandage)

        # Bold 3D physical cast shadow onto the skin immediately outside the tape edge (sharp dark undercut +
        # soft ambient shadow) so the tape visibly sits ON TOP of the skin with real physical thickness!
        k_tight = max(5, (W // 320) | 1)
        k_wide = max(9, (W // 140) | 1)
        sh_tight = cv2.GaussianBlur(cov_hi, (k_tight, k_tight), max(1.0, W / 850.0))
        sh_wide = cv2.GaussianBlur(cov_hi, (k_wide, k_wide), max(2.2, W / 380.0))
        sh_alpha = np.clip((sh_tight - cov_hi) * 0.72 + (sh_wide - cov_hi) * 0.48, 0.0, 0.46) * val_hi
        total_alpha = np.clip(cov_hi + sh_alpha * (1.0 - cov_hi), 0.0, 1.0)

        w_fab = np.where(total_alpha > 1e-4, cov_hi / np.maximum(total_alpha, 1e-4), 1.0)[..., None]
        sh_col = np.array([[[14.0, 10.0, 8.0]]], np.float32)
        out_rgb[y0:y1, x0:x1] = np.clip(
            fabric_rgb.astype(np.float32) * w_fab + sh_col * (1.0 - w_fab) + 0.5, 0, 255
        ).astype(np.uint8)
        out_mask[y0:y1, x0:x1] = np.clip(total_alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)

    if name is None:
        p_map = dict(ARM_PRESETS + THIGH_PRESETS)
        s_map = dict(SIDES)
        name = f"Tape: {p_map.get(preset, preset).split(' (')[0]} ({s_map.get(side, side).split()[0]})"

    return {
        'rgb': out_rgb,
        'mask': out_mask,
        'name': name,
        'visible': True,
        'opacity': 1.0,
    }


def merge_into_layer(dst, src):
    """Composite a newly rendered tape layer `src` over an existing Tab 04 layer `dst` (for additive mode)."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in dst.items()}
    a_s = src['mask'].astype(np.float32) / 255.0
    a_d = out['mask'].astype(np.float32) / 255.0
    a_o = a_s + a_d * (1.0 - a_s)
    num = src['rgb'].astype(np.float32) * a_s[..., None] + out['rgb'].astype(np.float32) * (a_d * (1.0 - a_s))[..., None]
    out['rgb'] = np.where(a_o[..., None] > 1e-4, np.clip(num / np.maximum(a_o[..., None], 1e-4) + 0.5, 0, 255),
                          out['rgb']).astype(np.uint8)
    out['mask'] = np.clip(a_o * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out
