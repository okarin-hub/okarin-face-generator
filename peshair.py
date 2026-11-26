"""PES-Native 3D Hair Representation (GroomField3D) & Konami Macro-Sheet FMDL Engine (v7 / Milestone 1).

Reverse-engineered directly from real Konami PES 2021 FMDL hair assets:
- Canonical 32x32 Lambert Azimuthal Equal-Area Scalp UV Tensor (`GroomField3D`, 25 channels):
    ch 0      : occ        (0..1 scalp hair coverage / fade density)
    ch 1      : h_inner    (m, continuous inner volume shell height above scalp)
    ch 2      : h_outer    (m, outer 3D silhouette envelope height above scalp)
    ch 3..20  : curve[1..6](6 x 3 normalized 3D displacement spline control points from root / head_r)
    ch 21     : sheet_w    (normalized Konami macro-sheet width / head_r, typically 0.25..0.85 = 25..85 mm)
    ch 22     : curl_amp   (0..1 local 3D helix/wave energy)
    ch 23     : tier_wisp  (0..1 dense base clump vs outer feathered flyaway)
    ch 24     : root_lift  (normalized root height above scalp / head_r)
  Plus global style vector `style` (4 floats): [is_curly, is_dreads, is_buzz, has_bun].

- Konami PES-Native FMDL Synthesizer (`synthesize_groom_fmdl`):
    1. True Konami MikkTSpace Tangents: Tangent = +dP/dU (across card width, w=+1.0), so Fox Engine
       anisotropic hair sheen and hair_parts_nrm.ftex decode at the exact native orientation.
    2. True Konami Sphere-Blended Outward Normals: n = norm(0.75 * radial_out + 0.25 * sheet_nrm),
       guaranteeing n.radial ~ 0.90 (100% > 0) for seamless continuous lighting without dark card seams.
    3. True Konami Fox Engine RGBA Vertex Colors: R = root-to-tip wind sway (4..62), G = 0,
       B = Konami AO (52..72), A = 255.
    4. True Konami Wide Sculpted Macro-Sheets: 45-140 curved 5-column sheets (30-80 mm wide) +
       zero-hole inner volume dome + outer feathered flyaway accents + volumetric 3D braided ropes.
    5. Synchronized Konami 3-Tier Atlas & Tangent-Space Normal Map (`hair_parts_nrm.ftex`, Fox RG0 format).
"""
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image
import fpk
import ftex
from fmdl import Fmdl, replace_mesh_geometry
import hairgen

GRID = 32
N_CTRL = 6          # 6 3D spline points from root -> tip
N_CH = 25           # occ, h_inner, h_outer, 6*3 curve, sheet_w, curl_amp, tier_wisp, root_lift
COS_MIN = -0.62     # Lambert projection reaches polar angle ~128 deg (down to lower nape & sideburns)
DISK_R = 0.48       # inscribed radius in [0, 1]^2 UV map
ATLAS_CACHE = 'peshair_atlas_v7.json'


# ---------------------------------------------------------------------------
# 1. Canonical PES Head Frame & Lambert Azimuthal Equal-Area Scalp UV
# ---------------------------------------------------------------------------

def head_frame(v_skin):
    """Canonical (head_c, head_r, top_y) of a PES 2021 head skin mesh (face_high + hair_high)."""
    top_y = float(v_skin[:, 1].max())
    upper = v_skin[v_skin[:, 1] > top_y - 0.21]
    if len(upper) < 30:
        upper = v_skin
    head_c = 0.5 * (upper.min(0) + upper.max(0))
    head_r = float(np.percentile(np.linalg.norm(upper - head_c, axis=1), 75))
    head_r = max(head_r, 0.080)
    return head_c.astype(np.float64), float(head_r), top_y


def xyz_to_scalp_uv(pts, head_c):
    """Map 3D points around the PES head to canonical Lambert Azimuthal Equal-Area UV in [0, 1]^2.
    Center (0.5, 0.5) = crown (+Y); v > 0.5 = front forehead (+Z); v < 0.5 = back occiput (-Z);
    u > 0.5 = player's left (+X); u < 0.5 = player's right (-X).
    Returns (u, v, inside_disk_mask)."""
    d = np.asarray(pts, dtype=np.float64) - head_c[None]
    ln = np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    u_dir = d / ln
    cos_t = np.clip(u_dir[:, 1], -1.0, 1.0)
    rho = np.sqrt(np.maximum(0.0, 1.0 - cos_t) / (1.0 - COS_MIN)) * DISK_R
    h_xz = np.hypot(u_dir[:, 0], u_dir[:, 2])
    sx = np.where(h_xz > 1e-6, u_dir[:, 0] / np.maximum(h_xz, 1e-6), 0.0)
    sz = np.where(h_xz > 1e-6, u_dir[:, 2] / np.maximum(h_xz, 1e-6), 1.0)
    u = 0.5 + rho * sx
    v = 0.5 + rho * sz
    inside = (cos_t >= COS_MIN) & (rho <= DISK_R + 1e-4)
    return u, v, inside


def scalp_uv_to_dir(u, v):
    """Inverse Lambert Azimuthal Equal-Area: UV in [0, 1]^2 -> unit 3D ray (dx, dy, dz) from head_c."""
    du = u - 0.5
    dv = v - 0.5
    rho = np.hypot(du, dv)
    inside = rho <= DISK_R + 1e-4
    t = np.clip(rho / DISK_R, 0.0, 1.0)
    cos_t = 1.0 - (t * t) * (1.0 - COS_MIN)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    sx = np.where(rho > 1e-6, du / np.maximum(rho, 1e-6), 0.0)
    sz = np.where(rho > 1e-6, dv / np.maximum(rho, 1e-6), 0.0)
    dirs = np.stack([sin_t * sx, cos_t, sin_t * sz], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    return dirs, inside


def build_scalp_grid(sv, sn, head_c, grid=GRID):
    """Map every (i, j) cell of the canonical 32x32 Lambert scalp UV grid to its exact 3D skull
    position P_grid (32,32,3), outward normal N_grid (32,32,3), and valid mask (32,32)."""
    xs = (np.arange(grid, dtype=np.float64) + 0.5) / grid
    uu, vv = np.meshgrid(xs, xs)  # uu = col (x), vv = row (y)
    dirs, inside = scalp_uv_to_dir(uu, vv)  # (G, G, 3)

    sv_dir = sv - head_c[None]
    sv_dir /= np.linalg.norm(sv_dir, axis=1, keepdims=True) + 1e-12
    # Match each grid ray to nearest skull direction (fast dot-product argmax)
    q_dirs = dirs.reshape(-1, 3)
    dots = q_dirs @ sv_dir.T  # (1024, N_sv)
    # Soft top-3 average for ultra-smooth skull surface without facet jitter
    top_k = np.argpartition(dots, -3, axis=1)[:, -3:]
    rows = np.arange(len(q_dirs))[:, None]
    w = np.maximum(dots[rows, top_k], 0.0) ** 8 + 1e-9
    w /= w.sum(axis=1, keepdims=True)
    P_flat = (w[:, :, None] * sv[top_k]).sum(1)
    N_flat = (w[:, :, None] * sn[top_k]).sum(1)
    N_flat /= np.linalg.norm(N_flat, axis=1, keepdims=True) + 1e-12
    return P_flat.reshape(grid, grid, 3), N_flat.reshape(grid, grid, 3), inside


def sample_grid_bilinear(field, u, v):
    """Bilinear sample (G, G, ...) float array at normalized (u, v) in [0, 1]."""
    g = field.shape[0]
    fx = np.clip(u * g - 0.5, 0.0, g - 1.001)
    fy = np.clip(v * g - 0.5, 0.0, g - 1.001)
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    x1 = np.minimum(x0 + 1, g - 1)
    y1 = np.minimum(y0 + 1, g - 1)
    wx = (fx - x0)
    wy = (fy - y0)
    if field.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]
    v00 = field[y0, x0]
    v10 = field[y0, x1]
    v01 = field[y1, x0]
    v11 = field[y1, x1]
    return (v00 * (1 - wx) * (1 - wy) + v10 * wx * (1 - wy) +
            v01 * (1 - wx) * wy + v11 * wx * wy)


# ---------------------------------------------------------------------------
# 2. Konami FMDL -> GroomField3D Extractor (Round-Trip & 9,300 Dataset Builder)
# ---------------------------------------------------------------------------

def _is_beard_mesh(m, pos, head_c, top_y):
    """Reject 3D beard/moustache meshes so GroomField3D strictly captures scalp hair."""
    tex = m['textures'].get('Base_Tex_SRGB', '').lower()
    if any(k in tex for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
        return True
    # Geometric check: all vertices strictly in lower front face (below nose/cheek level)
    if len(pos) and float(np.percentile(pos[:, 1], 90)) < top_y - 0.145 and float(np.median(pos[:, 2])) > head_c[2] + 0.03:
        return True
    return False


def _extract_card_spline(pc, uvc, vs, ns, head_c, v_root_is_low=None):
    """Extract a 7-point (root + 6 ctrl) 3D spline, physical width, curl energy, and root height
    from one connected Konami hair card/sheet component."""
    n = len(pc)
    if n < 4:
        return None
    # Height above scalp for every vertex in this card
    q = hairgen._nearest(pc, vs)
    h = ((pc - vs[q]) * ns[q]).sum(1)
    if uvc is not None and (uvc[:, 1].max() - uvc[:, 1].min()) > 0.05:
        v_coord = uvc[:, 1]
        v_lo, v_hi = float(v_coord.min()), float(v_coord.max())
        s_raw = (v_coord - v_lo) / max(v_hi - v_lo, 1e-6)
        if v_root_is_low is not None:
            # Trust mesh-wide Konami UV atlas root direction (100% consistent on slicked-back & hanging hair!)
            if not v_root_is_low:
                s_raw = 1.0 - s_raw
        else:
            m0 = s_raw <= 0.28
            m1 = s_raw >= 0.72
            if m0.any() and m1.any():
                h0, h1 = float(np.median(h[m0])), float(np.median(h[m1]))
                y0, y1 = float(np.median(pc[m0, 1])), float(np.median(pc[m1, 1]))
                z0, z1 = float(np.median(pc[m0, 2])), float(np.median(pc[m1, 2]))
                # Flip if high-V end is clearly closer to scalp, OR tied on hanging back/side hair (not swept-back forehead)
                if (h1 < h0 - 0.0012) or (abs(h1 - h0) <= 0.0012 and y1 > y0 and not (z0 > head_c[2] + 0.025 and z1 < z0)):
                    s_raw = 1.0 - s_raw
    else:
        # Fallback: project along principal axis with root = closest to scalp
        pc0 = pc - pc.mean(0)
        _, _, vt = np.linalg.svd(pc0, full_matrices=False)
        proj = pc0 @ vt[0]
        s_raw = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-6)
        m0, m1 = s_raw <= 0.28, s_raw >= 0.72
        if m0.any() and m1.any() and float(np.median(h[m1])) < float(np.median(h[m0])):
            s_raw = 1.0 - s_raw

    # Sample 7 spine points along s in [0, 1] via Gaussian-weighted local mean
    s_grid = np.linspace(0.0, 1.0, N_CTRL + 1)
    spine = np.empty((N_CTRL + 1, 3), np.float64)
    widths = []
    for k, sk in enumerate(s_grid):
        w = np.exp(-0.5 * ((s_raw - sk) / 0.14) ** 2) + 1e-6
        w /= w.sum()
        pk = (w[:, None] * pc).sum(0)
        spine[k] = pk
        if 0.12 <= sk <= 0.72:
            # Measure cross-width perpendicular to local spine tangent
            near = np.abs(s_raw - sk) < 0.20
            if near.sum() >= 2:
                d_pts = pc[near] - pk[None]
                if k > 0:
                    tv = pk - spine[k - 1]
                    tn = np.linalg.norm(tv)
                    if tn > 1e-5:
                        tv /= tn
                        d_pts = d_pts - (d_pts @ tv)[:, None] * tv[None]
                if len(d_pts) >= 2:
                    _, _, vt_w = np.linalg.svd(d_pts, full_matrices=False)
                    pr_w = d_pts @ vt_w[0]
                    widths.append(float(pr_w.max() - pr_w.min()))

    card_len = float(np.linalg.norm(np.diff(spine, axis=0), axis=1).sum())
    if card_len < 0.005:
        return None
    card_w = float(np.median(widths)) if widths else max(0.015, card_len * 0.45)
    card_w = float(np.clip(card_w, 0.006, 0.095))

    # Measure local curliness: deviation of intermediate spine points from smooth quadratic fit
    t_fit = np.linspace(0.0, 1.0, N_CTRL + 1)
    A = np.stack([np.ones_like(t_fit), t_fit, t_fit * t_fit], axis=1)
    coef, *_ = np.linalg.lstsq(A, spine, rcond=None)
    resid = np.linalg.norm(spine - A @ coef, axis=1).mean()
    curl_amp = float(np.clip(resid / max(card_len * 0.075, 0.002), 0.0, 1.0))

    # Root projection onto scalp
    q0 = int(hairgen._nearest(spine[0:1], vs)[0])
    root_s = vs[q0]
    root_h = float(np.clip((spine[0] - root_s) @ ns[q0], 0.0, 0.045))
    return spine, root_s, root_h, card_w, curl_amp, card_len, s_raw


def _diffuse_field_on_disk(grid_vals, weights, valid_mask, iters=12):
    """Smooth weighted inpainting/diffusion of sparse card attributes across the 32x32 scalp disk
    so every occupied cell holds a clean, continuous 3D Konami hair curve."""
    g = grid_vals.shape[0]
    has = weights > 1e-4
    if not has.any():
        return np.zeros_like(grid_vals)
    out = np.where(has[..., None] if grid_vals.ndim == 3 else has,
                   grid_vals / np.maximum(weights[..., None] if grid_vals.ndim == 3 else weights, 1e-6),
                   0.0)
    known = has.astype(np.float32)
    # Normalized convolution pyramid-like iterative fill
    k3 = np.array([[0.5, 1.0, 0.5], [1.0, 2.0, 1.0], [0.5, 1.0, 0.5]], np.float32)
    k3 /= k3.sum()
    cur = out.astype(np.float32).copy()
    cur_w = known.copy()
    for _ in range(iters):
        num = cv2.filter2D(cur * (cur_w[..., None] if cur.ndim == 3 else cur_w), -1, k3, borderType=cv2.BORDER_REPLICATE)
        den = cv2.filter2D(cur_w, -1, k3, borderType=cv2.BORDER_REPLICATE)
        filled = np.where((den[..., None] if cur.ndim == 3 else den) > 1e-5,
                          num / np.maximum(den[..., None] if cur.ndim == 3 else den, 1e-5), cur)
        # Keep observed cells anchored strongly while smoothly blending empty neighbors
        keep = (has[..., None] if cur.ndim == 3 else has)
        cur = np.where(keep, 0.72 * out + 0.28 * filled, filled)
        cur_w = np.clip(np.maximum(known, den * 1.4), 0.0, 1.0)
    if cur.ndim == 3:
        cur[~valid_mask] = 0.0
    else:
        cur[~valid_mask] = 0.0
    return cur


def extract_groom_fmdl(face_fm, hair_fm, is_curly_hint=None, is_dreads_hint=None):
    """Extract canonical GroomField3D (`G`: 32x32x25 float32, `style`: 4 floats) directly from
    any real Konami PES 2021 face_high.fmdl + hair_high.fmdl pair."""
    vs, ts, ns, _ = hairgen.scalp(face_fm, hair_fm)
    head_c, head_r, top_y = head_frame(vs)
    P_grid, N_grid, valid = build_scalp_grid(vs, ns, head_c, grid=GRID)

    # Accumulators on 32x32 grid
    h_bins = [[[] for _ in range(GRID)] for _ in range(GRID)]
    root_hits = np.zeros((GRID, GRID), np.float32)
    cap_h_sum = np.zeros((GRID, GRID), np.float64)
    cap_h_cnt = np.zeros((GRID, GRID), np.float64)
    curve_sum = np.zeros((GRID, GRID, N_CTRL * 3), np.float64)
    w_sum = np.zeros((GRID, GRID), np.float64)
    sw_sum = np.zeros((GRID, GRID), np.float64)
    curl_sum = np.zeros((GRID, GRID), np.float64)
    wisp_sum = np.zeros((GRID, GRID), np.float64)
    rlift_sum = np.zeros((GRID, GRID), np.float64)

    all_hair_pts = []
    n_cards = 0
    n_dread_like = 0
    card_lens = []
    card_wids = []
    card_curls = []

    for m in hair_fm.meshes:
        mat = m['material']
        if not mat.startswith('fox_hair'):
            continue
        pos = np.array(hair_fm.positions(m), dtype=np.float64)
        if not len(pos) or _is_beard_mesh(m, pos, head_c, top_y):
            continue
        uvs = np.array(hair_fm.uvs(m), dtype=np.float64) if m['uv'] else None
        comps, clean_f = hairgen._cards(hair_fm, m)
        if not len(clean_f):
            continue
        tex = m['textures'].get('Base_Tex_SRGB', '').lower()
        is_haircap_mesh = 'haircap' in tex

        # Filter out degenerate collapsed vertices & beard verts in lower-front face
        used_v = np.unique(clean_f)
        p_used = pos[used_v]
        not_beard = ~((p_used[:, 1] < top_y - 0.145) & (p_used[:, 2] > head_c[2] + 0.025))
        p_used = p_used[not_beard]
        if not len(p_used):
            continue
        all_hair_pts.append(p_used)

        # Splat hair surface heights onto 32x32 grid (for h_outer envelope)
        q_u = hairgen._nearest(p_used, vs)
        h_u = np.clip(((p_used - vs[q_u]) * ns[q_u]).sum(1), -0.005, 0.11)
        u_v, v_v, ok_v = xyz_to_scalp_uv(p_used, head_c)
        ix = np.clip((u_v * GRID).astype(int), 0, GRID - 1)
        iy = np.clip((v_v * GRID).astype(int), 0, GRID - 1)
        for k_i in np.nonzero(ok_v)[0]:
            h_bins[iy[k_i]][ix[k_i]].append(float(h_u[k_i]))
            if is_haircap_mesh:
                cap_h_sum[iy[k_i], ix[k_i]] += max(0.0, float(h_u[k_i]))
                cap_h_cnt[iy[k_i], ix[k_i]] += 1.0
                root_hits[iy[k_i], ix[k_i]] += 0.6

        # Determine mesh-wide Konami UV root direction (v_low vs v_high closer to scalp across ALL cards!)
        v_root_is_low = None
        if uvs is not None and not is_haircap_mesh and len(comps) >= 4:
            lo_hs, hi_hs = [], []
            for c in comps:
                if len(c) < 4 or len(c) > 220:
                    continue
                pc_t = pos[c]
                uvc_t = uvs[c, 1]
                vrng = float(uvc_t.max() - uvc_t.min())
                if vrng < 0.08:
                    continue
                qt = hairgen._nearest(pc_t, vs)
                ht = ((pc_t - vs[qt]) * ns[qt]).sum(1)
                sn_t = (uvc_t - uvc_t.min()) / vrng
                m0, m1 = sn_t <= 0.25, sn_t >= 0.75
                if m0.any() and m1.any():
                    lo_hs.append(float(np.median(ht[m0])))
                    hi_hs.append(float(np.median(ht[m1])))
            if len(lo_hs) >= 4:
                d_lh = float(np.median(hi_hs) - np.median(lo_hs))
                if abs(d_lh) > 0.0006:
                    v_root_is_low = (d_lh > 0.0)

        # Extract 3D spline curves from each card component (skip single-piece haircap dome)
        for c in comps:
            if len(c) < 4:
                continue
            pc = pos[c]
            # Skip beard components
            if float(np.percentile(pc[:, 1], 90)) < top_y - 0.145 and float(np.median(pc[:, 2])) > head_c[2] + 0.025:
                continue
            # Detect single-piece scalp dome / haircap (huge component spanning > 140mm in both axes)
            span_xz = np.hypot(pc[:, 0].max() - pc[:, 0].min(), pc[:, 2].max() - pc[:, 2].min())
            if is_haircap_mesh or (len(c) > 220 and span_xz > 0.15):
                qc = hairgen._nearest(pc, vs)
                hc_v = np.clip(((pc - vs[qc]) * ns[qc]).sum(1), 0.0, 0.05)
                uc, vc, okc = xyz_to_scalp_uv(pc, head_c)
                icx = np.clip((uc * GRID).astype(int), 0, GRID - 1)
                icy = np.clip((vc * GRID).astype(int), 0, GRID - 1)
                for j_i in np.nonzero(okc)[0]:
                    cap_h_sum[icy[j_i], icx[j_i]] += float(hc_v[j_i])
                    cap_h_cnt[icy[j_i], icx[j_i]] += 1.0
                    root_hits[icy[j_i], icx[j_i]] += 0.6
                continue

            uvc = uvs[c] if uvs is not None else None
            res = _extract_card_spline(pc, uvc, vs, ns, head_c, v_root_is_low=v_root_is_low)
            if res is None:
                continue
            spine, root_s, root_h, cw, curl, clen, s_raw = res
            n_cards += 1
            card_lens.append(clen)
            card_wids.append(cw)
            card_curls.append(curl)
            if cw < 0.0155 and clen > 0.025:
                n_dread_like += 1

            # Mark scalp occupancy strictly from root + basal 65% of card (prevents hanging tips bleeding onto bare forehead!)
            basal = pc[s_raw <= 0.65]
            if len(basal):
                ub, vb, okb = xyz_to_scalp_uv(basal, head_c)
                ibx = np.clip((ub * GRID).astype(int), 0, GRID - 1)
                iby = np.clip((vb * GRID).astype(int), 0, GRID - 1)
                for b_i in np.nonzero(okb)[0]:
                    root_hits[iby[b_i], ibx[b_i]] += 1.0

            # Splat curve into tight neighborhood around root UV cell (Gaussian kernel)
            ur, vr, okr = xyz_to_scalp_uv(root_s[None], head_c)
            if not okr[0]:
                continue
            rel_curve = ((spine[1:] - root_s[None]) / head_r).reshape(-1)  # (18,)
            wisp_v = float(np.clip((0.032 - cw) / 0.020, 0.0, 1.0))
            if uvc is not None and float(np.median(uvc[:, 0])) > 0.72:
                wisp_v = max(wisp_v, 0.75)

            gx = ur[0] * GRID - 0.5
            gy = vr[0] * GRID - 0.5
            ix0, iy0 = int(round(gx)), int(round(gy))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = iy0 + dy, ix0 + dx
                    if 0 <= yy < GRID and 0 <= xx < GRID and valid[yy, xx]:
                        wt = float(np.exp(-0.5 * ((xx - gx) ** 2 + (yy - gy) ** 2) / 0.65))
                        curve_sum[yy, xx] += wt * rel_curve
                        sw_sum[yy, xx] += wt * (cw / head_r)
                        curl_sum[yy, xx] += wt * curl
                        wisp_sum[yy, xx] += wt * wisp_v
                        rlift_sum[yy, xx] += wt * (root_h / head_r)
                        w_sum[yy, xx] += wt

    # Assemble sharp occupancy (from basal roots & haircap), h_inner, and h_outer on 32x32 grid
    occ = np.zeros((GRID, GRID), np.float32)
    h_inner = np.zeros((GRID, GRID), np.float32)
    h_outer = np.zeros((GRID, GRID), np.float32)
    for y in range(GRID):
        for x in range(GRID):
            if not valid[y, x]:
                continue
            hb = h_bins[y][x]
            rh = float(root_hits[y, x])
            if rh > 0.1 or len(hb) >= 2:
                occ[y, x] = float(np.clip(rh / 3.5, 0.0, 1.0)) if rh > 0.1 else float(np.clip(len(hb) / 10.0, 0.0, 0.35))
            if len(hb) >= 1:
                arr = np.asarray(hb, np.float32)
                h_outer[y, x] = float(np.percentile(arr, 90))
                if cap_h_cnt[y, x] > 0:
                    h_inner[y, x] = float(cap_h_sum[y, x] / cap_h_cnt[y, x])
                else:
                    h_inner[y, x] = float(np.clip(np.percentile(arr, 35), 0.001, h_outer[y, x] * 0.78))

    # Crisp hairline preservation: light 0.45 sigma smoothing without bleeding onto bare forehead!
    occ = cv2.GaussianBlur(occ, (3, 3), 0.45) * valid.astype(np.float32)
    if occ.max() > 0.15:
        occ = np.clip(occ / max(float(np.percentile(occ[occ > 0.15], 80)), 0.55), 0.0, 1.0)
    h_inner = cv2.GaussianBlur(np.maximum(h_inner, 0.0), (3, 3), 0.65) * valid.astype(np.float32)
    h_outer = cv2.GaussianBlur(np.maximum(h_outer, h_inner), (3, 3), 0.65) * valid.astype(np.float32)

    curve_f = _diffuse_field_on_disk(curve_sum, w_sum, valid, iters=10)
    sw_f = _diffuse_field_on_disk(sw_sum, w_sum, valid, iters=8)
    curl_f = _diffuse_field_on_disk(curl_sum, w_sum, valid, iters=8)
    wisp_f = _diffuse_field_on_disk(wisp_sum, w_sum, valid, iters=8)
    rlift_f = _diffuse_field_on_disk(rlift_sum, w_sum, valid, iters=8)

    # Default sensible sheet width if buzz/empty
    sw_f = np.where(sw_f > 0.05, np.clip(sw_f, 0.08, 0.95), 0.35).astype(np.float32)

    G = np.zeros((GRID, GRID, N_CH), np.float32)
    G[:, :, 0] = occ
    G[:, :, 1] = np.clip(h_inner, 0.0, 0.075)
    G[:, :, 2] = np.clip(h_outer, 0.0, 0.11)
    G[:, :, 3:21] = np.clip(curve_f, -3.2, 3.2)
    G[:, :, 21] = sw_f
    G[:, :, 22] = np.clip(curl_f, 0.0, 1.0)
    G[:, :, 23] = np.clip(wisp_f, 0.0, 1.0)
    G[:, :, 24] = np.clip(rlift_f, 0.0, 0.45)

    # Global style vector: [is_curly, is_dreads, is_buzz, has_bun]
    ho_max = float(h_outer[valid].max()) if valid.any() else 0.0
    is_buzz = 1.0 if (n_cards < 6 or (ho_max < 0.0018 and n_cards < 12)) else 0.0
    is_dreads = (1.0 if is_dreads_hint else 0.0) if is_dreads_hint is not None else (
        1.0 if (n_cards >= 35 and n_dread_like / max(n_cards, 1) > 0.36) else 0.0
    )
    med_curl = float(np.median(card_curls)) if card_curls else 0.0
    is_curly = (1.0 if is_curly_hint else 0.0) if is_curly_hint is not None else float(np.clip((med_curl - 0.32) / 0.35, 0.0, 1.0))
    # Detect localized bun/ponytail behind occiput (must be protruding locally at back while top/sides stay sleek!)
    has_bun = 0.0
    if all_hair_pts:
        hp = np.vstack(all_hair_pts)
        back_z = float(vs[:, 2].min())
        protr = hp[(hp[:, 2] < back_z - 0.022) & (np.abs(hp[:, 0] - head_c[0]) < 0.048) & (hp[:, 1] > head_c[1] - 0.08)]
        top_p90 = float(np.percentile(h_outer[12:20, 12:20], 90))
        if len(protr) >= 35 and top_p90 < 0.022 and float(np.percentile(hp[:, 1], 10)) > head_c[1] - 0.10:
            has_bun = 1.0
    style = np.array([is_curly, is_dreads, is_buzz, has_bun], np.float32)
    return G, style


def extract_groom(face_dir, is_curly_hint=None, is_dreads_hint=None):
    """Extract GroomField3D from a PES 2021 face folder containing #Win/face.fpk."""
    fpk_path = Path(face_dir) / '#Win' / 'face.fpk'
    fs = fpk.files(fpk_path.read_bytes())
    return extract_groom_fmdl(Fmdl(fs['face_high.fmdl']), Fmdl(fs['hair_high.fmdl']),
                              is_curly_hint=is_curly_hint, is_dreads_hint=is_dreads_hint)


# ---------------------------------------------------------------------------
# 3. Konami 3-Tier Atlas Selector & Synchronized Tangent-Space Normal Map
# ---------------------------------------------------------------------------

def _classify_atlas_tiers(rgba):
    """Analyze a Konami hair_parts_bsm_alp RGBA atlas into 3 Konami tiers:
    - solid_col : densest high-opacity column (for inner volume dome / macro base sheets)
    - clump_cols: thick sculpted macro-clump columns (density 0.45..0.88)
    - wisp_cols : fine feathered flyaway columns (density 0.18..0.52)"""
    cols = hairgen.analyze_atlas(rgba)
    if not cols:
        cols = [{'u0': 0.125 * k + 0.01, 'u1': 0.125 * (k + 1) - 0.01,
                 'v_root': 0.02, 'v_tip': 0.96, 'v_core0': 0.15, 'v_core1': 0.55,
                 'density': 0.55, 'core_density': 0.75, 'grad': 0.05, 'sr': 5.0} for k in range(1, 7)]
    # Sort by core_density descending
    cols_s = sorted(cols, key=lambda c: (c['core_density'], c['density']), reverse=True)
    solid_col = cols_s[0]
    n = len(cols_s)
    # Exclude the flat solid base block (cols_s[0]) from sculpted outer clumps when >= 3 columns exist
    # so curly atlases (34102) put crisp interlocking ringlets on cards instead of flat base blocks!
    if n >= 3:
        clump_cols = cols_s[1:max(2, min(5, (n + 1) // 2 + 1))]
    else:
        clump_cols = cols_s[:max(1, n)]
    wisp_cols = cols_s[max(0, n - min(3, max(1, n // 2))):]
    return {'all': cols_s, 'solid': solid_col, 'clumps': clump_cols, 'wisps': wisp_cols}


def synthesize_hair_normal_map(rgba, strength=2.2):
    """Generate a Fox Engine Konami-native tangent-space hair normal map (`hair_parts_nrm.ftex`)
    strictly aligned with MikkTSpace +dU / +dV tangents (Konami RG0 format: R=nx, G=ny, B=0, A=255)."""
    h, w = rgba.shape[:2]
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    alp = rgba[..., 3].astype(np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Height field combines individual strand ridges (luma) + clump thickness (alpha)
    hf = cv2.GaussianBlur(luma * 0.65 + alp * 0.35, (3, 3), 0.7)
    gx = cv2.Sobel(hf, cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(hf, cv2.CV_32F, 0, 1, ksize=3) * (strength * 0.55)
    nz = np.ones_like(gx)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz + 1e-8)
    nx = -gx * inv
    ny = -gy * inv
    nrm = np.zeros((h, w, 4), np.uint8)
    nrm[..., 0] = np.clip(np.round(128.0 + nx * 127.0), 0, 255).astype(np.uint8)
    nrm[..., 1] = np.clip(np.round(128.0 + ny * 127.0), 0, 255).astype(np.uint8)
    nrm[..., 2] = 0
    nrm[..., 3] = 255
    return nrm


def pick_konami_atlas(lib, want_curly=False):
    """Select verified Konami 3-tier hair atlas donor from library (prefers rich curved clumps +
    real curly ringlets like 34102 over wooly cotton-ball atlases like 101234!)."""
    lib = Path(lib)
    cache_f = lib / ATLAS_CACHE
    try:
        cache = json.loads(cache_f.read_text(encoding='utf-8')) if cache_f.exists() else {}
    except ValueError:
        cache = {}
    key = 'curly' if want_curly else 'straight'
    if isinstance(cache.get(key), dict) and Path(cache[key].get('path', '')).exists():
        return cache[key]

    import library
    recs = {Path(r['path']).name: r['path'] for r in library.load(str(lib))}
    # Curated verified Konami studio 3-tier atlases (inspected directly in konami_atlas_anatomy.jpg):
    # Straight: 134859 / 59840 (solid opaque base + curved clumps + fine flyaways!) -> fallback 231
    # Curly: 34102 (real sharp interlocking curly ringlets + solid base block!) -> fallback 101234
    prefs = ('34102', '101234') if want_curly else ('59840', '134859', '231')
    chosen = None
    for pid in prefs:
        p = recs.get(pid)
        if p and (Path(p) / 'sourceimages' / '#windx11' / 'hair_parts_bsm_alp.ftex').exists():
            chosen = p
            break
    if chosen is None:
        return None
    # Read actual mean Lab color of opaque pixels for accurate neutral recoloring
    ft = Path(chosen) / 'sourceimages' / '#windx11' / 'hair_parts_bsm_alp.ftex'
    im = np.asarray(ftex.to_image(ft.read_bytes()).convert('RGBA'))
    op = im[..., 3] > 128
    med_rgb = np.median(im[op, :3], axis=0).astype(np.uint8) if op.sum() > 200 else np.array([45, 42, 40], np.uint8)
    med_lab = cv2.cvtColor(med_rgb[None, None], cv2.COLOR_RGB2LAB)[0, 0].astype(float).tolist()
    entry = {'path': chosen, 'color_lab': med_lab}
    cache[key] = entry
    try:
        cache_f.write_text(json.dumps(cache, indent=1), encoding='utf-8')
    except OSError:
        pass
    return entry


def _synthesize_haircap_quadrant(G_cap, strand_ref_rgb, cap_w, cap_h, is_fade=False, is_curly=False,
                                 is_dreads=False, neutral_luma=62.0, root_rgb=None):
    """Synthesize a high-resolution Konami-style Lambert-UV `haircap` RGBA texture (`512x512`, 0.45 mm/px)
    inspired directly by Konami `142619` `haircap_parts_bsm_alp.ftex`:
      - Smooth anatomical M/U-shaped back nape hairline + clean ear-arch cutouts (0% ear smudge!)
      - Multi-frequency radial feathered individual strand tips along the entire nape, temples, & fade rim
      - Photographic swirling crown strand texture + synchronized color tone (matches macro-sheets 1:1!)."""
    xs = (np.arange(cap_w, dtype=np.float32) + 0.5) / cap_w
    ys = (np.arange(cap_h, dtype=np.float32) + 0.5) / cap_h
    uu, vv = np.meshgrid(xs, ys)  # vv=0 -> back nape (-Z); vv=1 -> front forehead (+Z)
    du = uu - 0.5
    dv = vv - 0.5
    rho = np.hypot(du, dv)
    az = np.arctan2(du, dv)       # 0=front, +-pi/2=temples/ears, +-pi=center back nape
    abs_az = np.abs(az)

    # 1. Upsample GroomField3D occ smoothly to 512x512
    occ_hi = cv2.resize(G_cap[:, :, 0].astype(np.float32), (cap_w, cap_h), interpolation=cv2.INTER_CUBIC)
    occ_hi = cv2.GaussianBlur(np.clip(occ_hi, 0.0, 1.0), (0, 0), 5.5)

    # 2. Micro-Fine Organic Hair-Tip Feathering (0.5-1.5mm natural wisps — ZERO low-freq barcode/comb spikes!)
    # Strictly integer angular harmonics -> C-infinity continuous across az = +-pi (ZERO back midline seam!)
    rng_c = np.random.default_rng(142619)
    streak = np.zeros_like(az)
    for freq, amp in ((170.0, 0.24), (257.0, 0.22), (367.0, 0.18)):
        ph = float(rng_c.uniform(0.0, 2.0 * np.pi))
        streak += amp * np.cos(az * freq + ph + rho * 5.0 * np.sin(az * 2.0))
    # Fine radial strand grain stretched gently along radial direction (wrapped periodically across +-pi)
    noise_p = rng_c.normal(0.0, 0.28, (64, 512)).astype(np.float32)
    noise_p = cv2.GaussianBlur(noise_p, (3, 7), 0.7)
    a_idx = (((az + np.pi) / (2.0 * np.pi)) * 512.0).astype(np.float32) % 512.0
    r_idx = np.clip((rho / 0.50 * 63.0).astype(np.float32), 0, 63)
    rad_grain = cv2.remap(noise_p, a_idx, r_idx, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    streak = np.clip(streak + 0.48 * rad_grain, -1.0, 1.0)

    # 3. Anatomical Barber Back-Neckline & Ear-Arch Profile (natural Konami 142619 contour, ZERO barcode teeth!)
    deg = np.degrees(abs_az)
    ear_arch = np.exp(-0.5 * ((deg - 102.0) / 23.0) ** 2)
    sideburn_bump = 0.016 * np.exp(-0.5 * ((deg - 68.0) / 11.0) ** 2)
    nape_wave = -0.010 * np.exp(-0.5 * ((deg - 180.0) / 20.0) ** 2) + 0.008 * np.exp(-0.5 * ((deg - 148.0) / 18.0) ** 2)

    if is_dreads:
        # Full dark braided/cornrow under-cap covering crown + entire mid/lower occiput (ZERO bald pink band behind dreads!)
        r_lim = 0.425 - 0.062 * ear_arch + sideburn_bump * 0.6 + nape_wave + 0.008 * streak
        anat = np.clip((r_lim - rho) / 0.065, 0.0, 1.0)
        anat = anat * anat * (3.0 - 2.0 * anat)
        is_bs = np.clip((deg - 58.0) / 24.0, 0.0, 1.0)
        front_a = np.clip((occ_hi - 0.20 + 0.08 * streak) / 0.38, 0.0, 1.0)
        back_a = np.minimum(anat, np.clip((occ_hi + 0.45) * 1.4, 0.0, 1.0))
        alpha_f = front_a * (1.0 - is_bs) + back_a * is_bs
    elif is_fade:
        # True barber 0 -> 1 -> 2 -> 3 graduated Konami 142619 skin-fade (micro-feathered, ZERO barcode teeth!)
        r_fade_out = 0.426 - 0.052 * ear_arch + sideburn_bump * 0.7 + nape_wave * 0.5 + 0.008 * streak
        r_fade_in = 0.306 - 0.036 * ear_arch + 0.005 * streak
        fade_lin = np.clip((r_fade_out - rho) / np.maximum(r_fade_out - r_fade_in, 0.07), 0.0, 1.0)
        fade_env = (fade_lin ** 1.75) * (0.88 + 0.12 * fade_lin)
        fol = rng_c.normal(0.0, 0.13, (cap_h, cap_w)).astype(np.float32)
        fol = cv2.GaussianBlur(fol, (3, 3), 0.6)
        in_fade = (fade_env > 0.03) & (fade_env < 0.85)
        fade_env = np.where(in_fade, np.clip(fade_env * (1.0 + fol), 0.0, 1.0), fade_env)
        is_back_side = np.clip((deg - 56.0) / 24.0, 0.0, 1.0)
        front_alp = np.clip((occ_hi - 0.22 + 0.08 * streak) / 0.40, 0.0, 1.0)
        back_alp = np.minimum(fade_env, np.clip((occ_hi + 0.48) * 1.25, 0.0, 1.0))
        alpha_f = front_alp * (1.0 - is_back_side) + back_alp * is_back_side
    else:
        # Classic tapered / medium / long / afro cut: smooth silky barber nape taper (ZERO vertical comb spikes!)
        r_nape_out = 0.438 - 0.064 * ear_arch + sideburn_bump + nape_wave + 0.009 * streak
        r_nape_in = r_nape_out - (0.082 if not is_curly else 0.072)
        nape_lin = np.clip((r_nape_out - rho) / np.maximum(r_nape_out - r_nape_in, 0.045), 0.0, 1.0)
        nape_env = (nape_lin ** 1.35) * (0.85 + 0.15 * nape_lin)
        is_back_side = np.clip((deg - 58.0) / 24.0, 0.0, 1.0)
        front_alp = np.clip((occ_hi - 0.22 + 0.08 * streak) / 0.40, 0.0, 1.0)
        back_alp = np.minimum(nape_env, np.clip((occ_hi + 0.48) * 1.35, 0.0, 1.0))
        alpha_f = front_alp * (1.0 - is_back_side) + back_alp * is_back_side

    # Guarantee strictly zero alpha outside the Lambert disk (rho > 0.475)
    disk_fade = np.clip((0.475 - rho) / 0.025, 0.0, 1.0)
    alpha_f = np.clip(alpha_f * disk_fade, 0.0, 1.0)

    # 4. Photographic Crown-Swirl Strand RGB Texture (sampled from Konami's real solid strand column!)
    # Map radial distance -> V along strand, swirled azimuth -> tiled U across strand fibers!
    sh_h, sh_w = strand_ref_rgb.shape[:2]
    swirl_az = az + 0.38 * rho
    tile_u = ((swirl_az / (2.0 * np.pi) * (10.0 if not is_curly else 14.0)) % 1.0) * (sh_w - 1)
    tile_v = np.clip((0.15 + 0.72 * (rho / 0.46)) * (sh_h - 1), 0, sh_h - 1)
    cap_rgb = cv2.remap(strand_ref_rgb.astype(np.float32), tile_u.astype(np.float32),
                        tile_v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    # Subtle multi-scale strand contrast & crown-to-nape shading (darker inner core, slightly lifted tips)
    strand_mod = np.clip(0.92 + 0.14 * streak + 0.06 * np.sin(rho * 14.0), 0.72, 1.18)
    cap_rgb = cap_rgb * strand_mod[:, :, None]
    if root_rgb is not None:
        # Match two-tone dark roots seamlessly on the haircap
        luma_c = np.clip((cap_rgb[..., 0:1] / max(neutral_luma, 30.0)), 0.55, 1.45)
        cap_rgb = root_rgb[None, None] * luma_c
    cap_rgba = np.empty((cap_h, cap_w, 4), np.uint8)
    cap_rgba[..., :3] = np.clip(cap_rgb, 0.0, 255.0).astype(np.uint8)
    cap_rgba[..., 3] = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    return cap_rgba


def prepare_konami_atlas(out, tex_stem, atlas_dir, is_dreads=False, two_tone=None, neutral_luma=62.0,
                         G_cap=None, is_fade=False, is_curly=False):
    """Copy verified Konami 3-tier atlas into output, normalize cleanly to neutral grayscale,
    pack a dedicated high-res `512x512` Konami feathered `haircap` quadrant into `u in [0.75, 1.0]`
    when `G_cap` is provided, and write synchronized Fox Engine RG0 `hair_parts_nrm.ftex`."""
    si_out = Path(out) / 'sourceimages' / '#windx11'
    ft_path = si_out / f'{tex_stem}.ftex'
    if not ft_path.exists():
        return None, None, False
    raw_ft = ft_path.read_bytes()
    if atlas_dir is not None:
        si_mat = Path(atlas_dir) / 'sourceimages' / '#windx11'
        mat_bsm = si_mat / 'hair_parts_bsm_alp.ftex'
        if mat_bsm.exists():
            raw_ft = mat_bsm.read_bytes()
            for suf in ('srm', 'trm'):
                src_s = si_mat / f'hair_parts_{suf}.ftex'
                dst_s = si_out / f'{tex_stem.replace("bsm_alp", suf).replace("bsm", suf)}.ftex'
                if src_s.exists() and dst_s.parent.exists():
                    dst_s.write_bytes(src_s.read_bytes())
    rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()
    tiers = _classify_atlas_tiers(rgba)
    h, w = rgba.shape[:2]
    arr = rgba.astype(np.float32)

    # Neutralize Konami atlas to balanced neutral-grey preserving 100% of Konami's photographic strand contrast
    op_all = arr[..., 3] > 96
    luma_all = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    med_l = float(np.median(luma_all[op_all])) if int(op_all.sum()) > 500 else 60.0
    scale_l = float(np.clip(neutral_luma / max(med_l, 18.0), 0.75, 3.8))
    luma_norm = np.clip((luma_all - med_l) * min(scale_l, 2.2) + neutral_luma, 14.0, 235.0)
    arr[..., 0] = luma_norm
    arr[..., 1] = luma_norm
    arr[..., 2] = luma_norm

    two_tone_baked = False
    root_rgb = tip_rgb = None
    if two_tone is not None:
        import hairmatch
        root_rgb = hairmatch._lab_to_rgb(np.clip(two_tone[0], 0, 255)) * 255.0
        tip_rgb = hairmatch._lab_to_rgb(np.clip(two_tone[1], 0, 255)) * 255.0
        two_tone_baked = True

    # Extract clean reference strand texture patch from solid column for our 512x512 Konami haircap!
    scol = tiers['solid']
    sx0, sx1 = max(0, int(round(scol['u0'] * w))), min(w, int(round(scol['u1'] * w)))
    strand_ref_rgb = arr[:, sx0:max(sx0 + 8, sx1), :3].copy()

    gains = [0.84, 0.94, 1.02, 1.12, 0.90, 1.06, 1.16, 0.96]
    for ci, col in enumerate(tiers['all']):
        x0 = max(0, int(round(col['u0'] * w)))
        x1 = min(w, int(round(col['u1'] * w)))
        cw = x1 - x0
        if cw < 4:
            continue
        ys_n = np.linspace(0.0, 1.0, h, dtype=np.float32)
        if col['v_root'] > col['v_tip']:
            ys_n = 1.0 - ys_n
        xs_u = np.linspace(0.0, 1.0, cw, dtype=np.float32)
        sub = arr[:, x0:x1, :3]
        alp = arr[:, x0:x1, 3]
        if is_dreads:
            plait = (np.sin(ys_n[:, None] * (32.0 * np.pi) + xs_u[None, :] * (3.5 * np.pi)) *
                     np.sin(ys_n[:, None] * (32.0 * np.pi) - xs_u[None, :] * (3.5 * np.pi)))
            cyl = (0.88 + 0.20 * np.sin(xs_u * np.pi))[None, :]
            braid_mod = (cyl * (1.00 + 0.18 * plait))[:, :, None]
        else:
            braid_mod = 1.0
        if two_tone_baked:
            detail = np.clip(sub[..., 0:1] / max(neutral_luma, 30.0), 0.45, 1.55)
            t_mix = np.clip((ys_n - 0.34) / 0.44, 0.0, 1.0)[:, None, None]
            ombre = root_rgb[None, None] * (1.0 - t_mix) + tip_rgb[None, None] * t_mix
            g = 0.90 + 0.20 * (ci / max(len(tiers['all']) - 1, 1))
            arr[:, x0:x1, :3] = np.clip(ombre * detail * g * braid_mod, 0.0, 255.0)
        else:
            sheen = (0.88 + 0.22 * np.sin(ys_n * np.pi))[:, None, None]
            g = gains[ci % len(gains)]
            if is_curly and (not is_dreads):
                # Boost Konami 34102 curly ringlet micro-contrast so individual coils read clearly!
                sub_m = sub.mean(axis=(0, 1), keepdims=True)
                sub = np.clip(sub_m + (sub - sub_m) * 1.28, 8.0, 240.0)
            arr[:, x0:x1, :3] = np.clip(sub * (g * sheen * braid_mod), 0.0, 255.0)
        if is_dreads:
            root_r = np.clip(ys_n / 0.03, 0.0, 1.0)[:, None]
            tip_r = np.clip((0.97 - ys_n[:, None]) / 0.04, 0.0, 1.0)
            arr[:, x0:x1, 3] = np.clip(255.0 * root_r * tip_r, 0.0, 255.0)
        elif col is tiers['solid']:
            in_core = (ys_n >= min(col['v_core0'], col['v_core1'])) & (ys_n <= max(col['v_core0'], col['v_core1']))
            edge_f = np.clip(np.minimum(xs_u, 1.0 - xs_u) / 0.05, 0.0, 1.0)[None, :]
            arr[:, x0:x1, 3][in_core] = np.maximum(alp[in_core], 248.0 * edge_f)

    out_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    # Pack dedicated high-res Konami feathered `haircap` into right 25% of atlas (`u in [0.75, 1.0]` -> 512x512 on 2048x512!)
    if G_cap is not None and w >= 512 and h >= 256:
        x_split = int(round(w * 0.745))
        cap_w = w - x_split
        strands_res = cv2.resize(out_u8, (x_split, h), interpolation=cv2.INTER_AREA)
        cap_rgba = _synthesize_haircap_quadrant(
            G_cap, strand_ref_rgb, cap_w, h,
            is_fade=is_fade, is_curly=is_curly, is_dreads=is_dreads,
            neutral_luma=neutral_luma, root_rgb=root_rgb if two_tone_baked else None
        )
        packed = np.empty((h, w, 4), np.uint8)
        packed[:, :x_split] = strands_res
        packed[:, x_split:] = cap_rgba
        out_u8 = packed
        # Scale all strand column u coordinates cleanly into [0, x_split / w]
        u_sc = float(x_split) / float(w)
        for col in tiers['all']:
            col['u0'] *= u_sc
            col['u1'] *= u_sc
        tiers['cap_rect'] = (float(x_split) / float(w) + 0.003, 0.997, 0.003, 0.997)

    ft_path.write_bytes(ftex.write_like(raw_ft, Image.fromarray(out_u8), convert=True))

    # Write synchronized Konami Fox Engine tangent-space normal map (covers BOTH strands & 512x512 haircap!)
    nrm_stem = tex_stem.replace('bsm_alp', 'nrm').replace('bsm', 'nrm')
    nrm_path = si_out / f'{nrm_stem}.ftex'
    if nrm_path.exists():
        raw_nrm = nrm_path.read_bytes()
        nrm_u8 = synthesize_hair_normal_map(out_u8)
        nrm_img = Image.fromarray(nrm_u8)
        try:
            ref_sz = ftex.to_image(raw_nrm).size
            if nrm_img.size != ref_sz:
                nrm_img = nrm_img.resize(ref_sz, Image.LANCZOS)
            nrm_path.write_bytes(ftex.write_like(raw_nrm, nrm_img, convert=True))
        except ValueError:
            pass
    return out_u8, tiers, two_tone_baked


# ---------------------------------------------------------------------------
# 4. Konami PES-Native Macro-Sheet FMDL Synthesizer (GroomField3D -> FMDL!)
# ---------------------------------------------------------------------------

def _catmull_rom_resample(pts, n_out):
    """Smooth Catmull-Rom spline evaluation through 3D control points `pts` (M, 3) -> (n_out, 3)."""
    m = len(pts)
    if m < 2:
        return np.repeat(pts[:1], n_out, axis=0)
    # Pad endpoints by linear reflection
    p = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    ts = np.linspace(0.0, m - 1 - 1e-6, n_out)
    out = np.empty((n_out, 3), np.float64)
    for i, t_val in enumerate(ts):
        seg = min(int(t_val), m - 2)
        u = t_val - seg
        p0, p1, p2, p3 = p[seg], p[seg + 1], p[seg + 2], p[seg + 3]
        u2, u3 = u * u, u * u * u
        out[i] = 0.5 * ((2 * p1) + (-p0 + p2) * u +
                        (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
                        (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
    return out


def _build_konami_macro_sheet(ctrl_pts, W0, col_spec, head_c, sv, sn, n_cols=5, n_len=10,
                              curl_amp=0.0, rng=None, is_outer=False, swirl_phase=0.0):
    """Build ONE Konami PES-native wide sculpted macro-sheet (n_len x n_cols curved 3D strip):
    - 5-column arched cross-section smoothly hugging the 3D head curvature (30-80 mm wide!)
    - TRUE Konami Sphere-Blended Outward Normals (n.radial ~ 0.90, 100% > 0 -> zero dark seams!)
    - TRUE Konami MikkTSpace Tangents (+dP/dU across card width, w=+1.0!)
    - TRUE Konami Fox Engine Vertex Colors (R=wind sway 4..62, G=0, B=AO 52..72, A=255)
    - Guaranteed outward FMDL CW triangle winding."""
    spine = _catmull_rom_resample(ctrl_pts, n_len)
    # Enforce gentle scalp clearance so no inner segment clips inside skull
    q_s = hairgen._nearest(spine, sv)
    signed = ((spine - sv[q_s]) * sn[q_s]).sum(1)
    push = np.maximum(0.0014 - signed, 0.0)
    spine = spine + sn[q_s] * push[:, None]

    # Spine tangents (along V, root -> tip)
    s_tan = np.empty((n_len, 3), np.float64)
    for k in range(n_len):
        tv = spine[1] - spine[0] if k == 0 else (spine[-1] - spine[-2] if k == n_len - 1 else spine[k + 1] - spine[k - 1])
        s_tan[k] = tv / (np.linalg.norm(tv) + 1e-12)

    # Optional 3D helical curl modulation along spine (true bouncy 3D springy ringlets for afro/curly!)
    if curl_amp > 0.08:
        card_len = float(np.linalg.norm(np.diff(spine, axis=0), axis=1).sum())
        amp_m = min(0.0140, max(0.0052 * curl_amp, card_len * 0.115 * curl_amp))
        freq = 2.4 + 1.55 * curl_amp
        for k in range(1, n_len):
            s = k / float(n_len - 1)
            rad_k = spine[k] - head_c
            rad_k /= np.linalg.norm(rad_k) + 1e-12
            side_k = np.cross(rad_k, s_tan[k])
            sl = np.linalg.norm(side_k)
            if sl > 1e-5:
                side_k /= sl
                ph = swirl_phase + s * freq * 2.0 * np.pi
                env = np.sin(s * np.pi * 0.92) ** 0.85
                spine[k] += side_k * (np.sin(ph) * amp_m * env) + rad_k * (np.cos(ph) * amp_m * 0.65 * env)
        # Recompute smooth spine tangents
        for k in range(n_len):
            tv = spine[1] - spine[0] if k == 0 else (spine[-1] - spine[-2] if k == n_len - 1 else spine[k + 1] - spine[k - 1])
            s_tan[k] = tv / (np.linalg.norm(tv) + 1e-12)

    verts = np.empty((n_len * n_cols, 3), np.float32)
    norms = np.empty((n_len * n_cols, 3), np.float32)
    tans = np.empty((n_len * n_cols, 3), np.float32)
    uvs = np.empty((n_len * n_cols, 2), np.float32)
    cols = np.empty((n_len * n_cols, 4), np.uint8)

    u0, u1 = col_spec['u0'], col_spec['u1']
    v_root, v_tip = col_spec['v_root'], col_spec['v_tip']
    if rng is not None and rng.random() < 0.5:
        u0, u1 = u1, u0
    du_sign = 1.0 if u1 >= u0 else -1.0
    xs_c = np.linspace(-1.0, 1.0, n_cols)
    us_c = np.linspace(u0, u1, n_cols)

    # Konami sheet camber: curves smoothly around the head radius (proportional to W0^2 / (2*R))
    # so wide 60 mm sheets hug the skull naturally instead of poking out like flat boards!
    taper = 0.42 if is_outer else 0.24
    for k in range(n_len):
        s = k / float(n_len - 1)
        t_k = s_tan[k]
        rad_k = spine[k] - head_c
        r_dist = float(np.linalg.norm(rad_k)) + 1e-12
        rad_k /= r_dist

        # Orthonormal frame: side_k (+dP/dU), rn_k (outward surface normal)
        side_k = np.cross(rad_k, t_k)
        sl = float(np.linalg.norm(side_k))
        if sl < 1e-5:
            side_k = np.cross(np.array([0.0, 1.0, 0.0]), t_k)
            sl = float(np.linalg.norm(side_k)) + 1e-9
        side_k /= sl
        rn_k = np.cross(t_k, side_k)
        if rn_k @ rad_k < 0:
            rn_k = -rn_k
        rn_k /= np.linalg.norm(rn_k) + 1e-12

        half_w = 0.5 * W0 * (1.0 - taper * (s ** 1.5))
        # Natural cylindrical arch wrapping around the head contour!
        arch_depth = min(0.012, (half_w * half_w) / max(1.6 * r_dist, 0.14)) * (0.4 + 0.6 * np.sin(s * np.pi))
        v_k = v_root + (v_tip - v_root) * s

        # Konami Fox Engine Vertex Color: R = wind sway (4..62), G = 0, B = AO (52..72), A = 255
        sway_r = int(round(4 + (58 if is_outer else 38) * (s ** 1.4)))
        ao_b = int(round(52 + 20 * s))
        c_row = (sway_r, 0, ao_b, 255)

        # TRUE Konami MikkTSpace Tangent: points along +dP/dU (across sheet width)!
        tan_u = side_k * du_sign

        for c_i in range(n_cols):
            xc = xs_c[c_i]  # -1..+1
            # Curved cross-section wrapping edges smoothly inward around the head dome while keeping spine exact!
            off_n = -arch_depth * (xc * xc)
            p_v = spine[k] + side_k * (xc * half_w) + rn_k * off_n
            # TRUE Konami Sphere-Blended Outward Normal (n.radial ~ 0.90, 100% > 0!)
            rad_v = p_v - head_c
            rad_v /= np.linalg.norm(rad_v) + 1e-12
            n_v = 0.74 * rad_v + 0.26 * rn_k
            n_v /= np.linalg.norm(n_v) + 1e-12
            # Orthogonalize +dP/dU tangent to n_v
            tu = tan_u - n_v * (tan_u @ n_v)
            tu /= np.linalg.norm(tu) + 1e-12

            idx = k * n_cols + c_i
            verts[idx] = p_v
            norms[idx] = n_v
            tans[idx] = tu
            uvs[idx] = (us_c[c_i], v_k)
            cols[idx] = c_row

    # Build FMDL CW outward triangles
    tris = []
    for k in range(n_len - 1):
        r0, r1 = k * n_cols, (k + 1) * n_cols
        for c_i in range(n_cols - 1):
            a, b, d, e = r0 + c_i, r0 + c_i + 1, r1 + c_i, r1 + c_i + 1
            for t_tri in ((a, b, e), (a, e, d)):
                va, vb, vc = verts[t_tri[0]], verts[t_tri[1]], verts[t_tri[2]]
                if float(np.cross(vc - va, vb - va) @ norms[t_tri[0]]) < 0.0:
                    tris.append((t_tri[0], t_tri[2], t_tri[1]))
                else:
                    tris.append(t_tri)
    return verts, norms, tans, uvs, np.asarray(tris, dtype=np.uint16), cols


def _build_konami_dread_rope(ctrl_pts, radius, col_spec, head_c, sv, sn, n_len=11):
    """Build ONE Konami PES-native closed 4-sided cylindrical 3D braided/dreadlock tube along `ctrl_pts`,
    using a twist-free Parallel Transport frame, sphere-blended outward normals, & +dP/dU tangents."""
    spine = _catmull_rom_resample(ctrl_pts, n_len)
    q_s = hairgen._nearest(spine, sv)
    signed = ((spine - sv[q_s]) * sn[q_s]).sum(1)
    push = np.maximum(radius * 1.35 + 0.0025 - signed, 0.0)
    spine = spine + sn[q_s] * push[:, None]

    s_tan = np.empty((n_len, 3), np.float64)
    for k in range(n_len):
        tv = spine[1] - spine[0] if k == 0 else (spine[-1] - spine[-2] if k == n_len - 1 else spine[k + 1] - spine[k - 1])
        s_tan[k] = tv / (np.linalg.norm(tv) + 1e-12)

    # Twist-free Parallel Transport frame (e1, e2) along the braid spine
    ref = np.array([0.0, 0.0, 1.0]) if abs(s_tan[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1_arr = np.empty((n_len, 3), np.float64)
    e2_arr = np.empty((n_len, 3), np.float64)
    e1 = np.cross(s_tan[0], ref); e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(s_tan[0], e1); e2 /= np.linalg.norm(e2) + 1e-12
    e1_arr[0], e2_arr[0] = e1, e2
    for k in range(1, n_len):
        t_k = s_tan[k]
        e1 = e1 - t_k * (e1 @ t_k)
        nl = np.linalg.norm(e1)
        if nl < 1e-5:
            r_fb = np.array([0.0, 0.0, 1.0]) if abs(t_k[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(t_k, r_fb)
            nl = np.linalg.norm(e1) + 1e-12
        e1 /= nl
        e2 = np.cross(t_k, e1); e2 /= np.linalg.norm(e2) + 1e-12
        e1_arr[k], e2_arr[k] = e1, e2

    # Closed 4-sided tube (5 columns around perimeter, inset strictly inside column opaque band)
    n_ring = 5
    angs = np.linspace(0.0, 2.0 * np.pi, n_ring)
    u0, u1 = col_spec['u0'], col_spec['u1']
    du_pad = 0.12 * (u1 - u0)
    v_root, v_tip = col_spec['v_root'], col_spec['v_tip']
    us_c = np.linspace(u0 + du_pad, u1 - du_pad, n_ring)

    verts = np.empty((n_len * n_ring, 3), np.float32)
    norms = np.empty((n_len * n_ring, 3), np.float32)
    tans = np.empty((n_len * n_ring, 3), np.float32)
    uvs = np.empty((n_len * n_ring, 2), np.float32)
    cols = np.empty((n_len * n_ring, 4), np.uint8)

    for k in range(n_len):
        s = k / float(n_len - 1)
        r_k = radius * (1.0 - 0.42 * (s ** 2.2))
        v_k = v_root + (v_tip - v_root) * s
        rad_k = spine[k] - head_c; rad_k /= np.linalg.norm(rad_k) + 1e-12
        c_row = (int(round(6 + 52 * (s ** 1.4))), 0, int(round(56 + 18 * s)), 255)
        for c_i in range(n_ring):
            ca, sa = np.cos(angs[c_i]), np.sin(angs[c_i])
            out_d = ca * e1_arr[k] + sa * e2_arr[k]
            tan_d = -sa * e1_arr[k] + ca * e2_arr[k]  # +dP/dU around circumference
            p_v = spine[k] + out_d * r_k
            # Blend cylindrical normal with radial outward normal so braids stay luminous without black cracks
            n_v = 0.55 * out_d + 0.45 * rad_k
            n_v /= np.linalg.norm(n_v) + 1e-12
            tu = tan_d - n_v * (tan_d @ n_v); tu /= np.linalg.norm(tu) + 1e-12
            idx = k * n_ring + c_i
            verts[idx] = p_v
            norms[idx] = n_v
            tans[idx] = tu
            uvs[idx] = (us_c[c_i], v_k)
            cols[idx] = c_row

    tris = []
    for k in range(n_len - 1):
        r0, r1 = k * n_ring, (k + 1) * n_ring
        for c_i in range(n_ring - 1):
            a, b, d, e = r0 + c_i, r0 + c_i + 1, r1 + c_i, r1 + c_i + 1
            for t_tri in ((a, b, e), (a, e, d)):
                va, vb, vc = verts[t_tri[0]], verts[t_tri[1]], verts[t_tri[2]]
                # Winding strictly outward from braid axis (`verts - spine`)!
                out_ref = verts[t_tri[0]] - spine[k].astype(np.float32)
                if float(np.cross(vc - va, vb - va) @ out_ref) < 0.0:
                    tris.append((t_tri[0], t_tri[2], t_tri[1]))
                else:
                    tris.append(t_tri)
    return verts, norms, tans, uvs, np.asarray(tris, dtype=np.uint16), cols


def _build_konami_inner_shell(sv, st, sn, head_c, G, col_solid, is_fade=False, is_curly=False,
                              is_buzz=False, is_dreads=False, two_tone=False, cap_rect=None):
    """Konami Layer 0: Smooth continuous inner volume shell (`haircap`).
    When `cap_rect` is provided (v8 high-res 512x512 Konami haircap quadrant!), keeps the ENTIRE smooth
    scalp dome (`rho <= 0.455`) WITHOUT coarse 32x32 triangle cutting and maps exact Lambert UV directly
    into the 512x512 feathered barber hairline & skin-fade alpha — 0% polygon staircase, 0% bald holes!"""
    u_v, v_v, ok_v = xyz_to_scalp_uv(sv, head_c)
    rho_v = np.hypot(u_v - 0.5, v_v - 0.5)
    occ_v = np.where(ok_v, sample_grid_bilinear(G[:, :, 0], u_v, v_v), 0.0)
    hin_v = np.where(ok_v, sample_grid_bilinear(G[:, :, 1], u_v, v_v), 0.0)
    hou_v = np.where(ok_v, sample_grid_bilinear(G[:, :, 2], u_v, v_v), 0.0)

    tri_occ = occ_v[st].mean(1)
    tri_h = np.maximum(hin_v, hou_v * 0.45)[st].mean(1)
    tri_rho = rho_v[st].max(1)
    tri_ok = ok_v[st].all(1)

    if cap_rect is not None:
        if is_dreads:
            # Full braided/cornrow occiput dome (rho <= 0.455) -> ZERO bare pink scalp band behind dreads!
            keep = tri_ok & (tri_rho <= 0.455) & ((tri_occ > 0.05) | (sv[st, 2].mean(1) < head_c[2] + 0.01))
        else:
            # Keep full continuous scalp dome so 512x512 feathered alpha controls the exact hairline & nape!
            keep = tri_ok & (tri_rho <= 0.465) & ((tri_occ > 0.02) | (sv[st, 2].mean(1) < head_c[2] + 0.02))
    elif is_buzz:
        occ_th = 0.34
        keep = tri_occ > occ_th
    elif is_dreads:
        tri_y = sv[st, 1].mean(1)
        occ_th = 0.46
        keep = (tri_occ > occ_th) & (tri_y > head_c[1] + 0.015)
    else:
        occ_th = 0.30 if is_fade else 0.24
        h_th = 0.0020 if is_fade else 0.0010
        keep = (tri_occ > occ_th) & (tri_h > h_th)
    if not keep.any():
        return None
    sub_t = st[keep]
    used, inv = np.unique(sub_t, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.uint16)

    v_u = sv[used].copy()
    n_u = sn[used].copy()
    u_u = u_v[used]
    v_uv_s = v_v[used]
    occ_u = occ_v[used]
    hin_u = hin_v[used]
    hou_u = hou_v[used]

    # CRITICAL SEAM-WELDING FIX: PES face_high/hair_high have 41 duplicate unwelded UV-seam vertices along
    # the exact back midline x=0 with differing normals (up to 2.0 diff -> tore open a 3.7-24mm vertical crack!).
    # Unify coincident 3D vertices' positions, outward normals, and loft heights -> LITERALLY 0.000mm midline crack!
    rad_raw = v_u - head_c[None]
    rad_raw /= np.linalg.norm(rad_raw, axis=1, keepdims=True) + 1e-12
    n_u = np.where((n_u * rad_raw).sum(1, keepdims=True) < 0.0, -n_u, n_u)
    if is_dreads:
        edge = hairgen._smoothstep(0.14, 0.55, occ_u)
        h_cap = 0.0024 * edge + 0.0008
    elif cap_rect is not None:
        edge = hairgen._smoothstep(0.10, 0.55, occ_u)
        if is_curly and (not is_fade):
            # Fuller inner afro dome volume so Pablo & full afros NEVER look hollow/flat!
            h_eff = np.minimum(np.maximum(hin_u, hou_u * 0.66), hou_u * 0.84)
            h_cap = 0.0008 + np.clip(h_eff, 0.0, 0.048) * edge
        else:
            h_eff = np.minimum(np.maximum(hin_u, hou_u * (0.58 if is_curly else 0.42)), hou_u * (0.78 if is_curly else 0.70))
            h_cap = 0.0006 + np.clip(h_eff, 0.0, 0.044 if is_curly else 0.024) * edge
    else:
        h_th = 0.0020 if is_fade else 0.0010
        occ_th = 0.30 if is_fade else 0.24
        edge = hairgen._smoothstep(occ_th - 0.06, occ_th + 0.34, occ_u) * hairgen._smoothstep(h_th * 0.60, h_th * 2.4, np.maximum(hin_u, hou_u * 0.45))
        h_eff = np.minimum(np.maximum(hin_u, hou_u * (0.58 if is_curly else 0.42)), hou_u * (0.78 if is_curly else 0.72))
        h_cap = np.clip(h_eff, 0.0006, 0.048 if is_curly else 0.026) * edge + 0.0004 * edge

    # Weld coincident seam vertices (0.4mm spatial bucket) so left & right back UV halves meet with 0.000mm gap!
    q_keys = np.round(v_u * 2500.0).astype(np.int64)
    _, g_inv, g_cnt = np.unique(q_keys, axis=0, return_inverse=True, return_counts=True)
    if (g_cnt > 1).any():
        ng = len(g_cnt)
        v_sum = np.zeros((ng, 3), np.float64)
        n_sum = np.zeros((ng, 3), np.float64)
        h_sum = np.zeros(ng, np.float64)
        np.add.at(v_sum, g_inv, v_u)
        np.add.at(n_sum, g_inv, n_u)
        np.add.at(h_sum, g_inv, h_cap)
        v_avg = v_sum / g_cnt[:, None]
        n_avg = n_sum / (np.linalg.norm(n_sum, axis=1, keepdims=True) + 1e-12)
        h_avg = h_sum / g_cnt
        v_u = v_avg[g_inv]
        n_u = n_avg[g_inv]
        h_cap = h_avg[g_inv]

    pos = v_u + n_u * h_cap[:, None]

    crown = np.array([head_c[0], float(sv[:, 1].max()), head_c[2]])
    rel = v_u - crown
    if cap_rect is not None:
        uc0, uc1, vc0, vc1 = cap_rect
        u_uv = uc0 + (uc1 - uc0) * np.clip(u_u, 0.0, 1.0)
        v_uv = vc0 + (vc1 - vc0) * np.clip(v_uv_s, 0.0, 1.0)
        uvs = np.stack([u_uv, v_uv], axis=1).astype(np.float32)
    else:
        az = np.arctan2(rel[:, 0], rel[:, 2])
        dist = np.linalg.norm(rel, axis=1)
        u0, u1 = col_solid['u0'], col_solid['u1']
        du = u1 - u0
        u_uv = u0 + du * (0.50 + 0.30 * np.sin(az * 10.0))
        vc0, vc1 = col_solid['v_core0'], col_solid['v_core1']
        if two_tone:
            vr, vt = col_solid['v_root'], col_solid['v_tip']
            vc0, vc1 = vr + 0.06 * (vt - vr), vr + 0.25 * (vt - vr)
        v_core = vc0 + (vc1 - vc0) * (0.12 + 0.76 * np.clip(dist / 0.17, 0.0, 1.0))
        rim = hairgen._smoothstep(0.0, 0.50 if is_fade else 0.30, edge)
        v_uv = v_core * rim + col_solid['v_tip'] * (1.0 - rim)
        uvs = np.stack([u_uv, v_uv], axis=1).astype(np.float32)

    # Sphere-blended outward normals & exact MikkTSpace +dP/dU tangents
    rad = pos - head_c[None]
    rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-12
    nrm = 0.72 * rad + 0.28 * n_u
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    if cap_rect is not None:
        # Exact Lambert +dP/dU tangent via centered finite difference on scalp_uv_to_dir
        d_p, _ = scalp_uv_to_dir(np.clip(u_u + 0.005, 0.0, 1.0), v_uv_s)
        d_m, _ = scalp_uv_to_dir(np.clip(u_u - 0.005, 0.0, 1.0), v_uv_s)
        tan = d_p - d_m
        tan = tan - nrm * (tan * nrm).sum(1, keepdims=True)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12
    else:
        flow = rel - nrm * (rel * nrm).sum(1, keepdims=True)
        flow /= np.linalg.norm(flow, axis=1, keepdims=True) + 1e-12
        tan = np.cross(nrm, flow)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12

    ao_b = np.clip(np.round(48 + 16 * edge), 44, 68).astype(np.uint8)
    cols = np.stack([np.full_like(ao_b, 4), np.zeros_like(ao_b), ao_b, np.full_like(ao_b, 255)], axis=1)
    return pos.astype(np.float32), nrm.astype(np.float32), tan.astype(np.float32), uvs, faces, cols


def _synthesize_pulled_back_sheets(G, sv, sn, head_c, head_r, tiers, rng, meta=None):
    """Pillar 2A — True Konami Geodesic Pulled-Back Long Hair + Sculpted 3D Low Bun & Subtle Rear Waves:
    Eliminates spiky porcupine bristles completely! Every macro-sheet hugs the skull strictly within
    [3mm, 9mm] along smooth geodesic streamlines converging to ONE occipital knot + sculpted low bun."""
    P_grid, N_grid, valid = build_scalp_grid(sv, sn, head_c, grid=GRID)
    occ_map = G[:, :, 0]
    ear_y = float((meta or {}).get('ear_y', head_c[1] - 0.012))
    back_z = float(sv[:, 2].min())
    knot = np.array([head_c[0], ear_y - 0.016, back_z - 0.014], np.float64)

    all_v, all_n, all_t, all_uv, all_f, all_c = [], [], [], [], [], []

    def add(vv, nn, tt, uuv, ff, cc):
        all_v.append(vv); all_n.append(nn); all_t.append(tt)
        all_uv.append(uuv); all_f.append(ff); all_c.append(cc)

    # Precompute unit skull directions for fast exact spherical geodesic projection
    sv_dir = sv - head_c[None]
    sv_dir /= np.linalg.norm(sv_dir, axis=1, keepdims=True) + 1e-12

    def trace_geodesic_to_knot(R_start, h_base, h_tip, n_pts=7, jitter_knot=0.014):
        """Trace an EXACT skull-hugging spherical geodesic arc from scalp root `R_start` straight into `knot`
        (glides cleanly over the crown or around the temples — NEVER cuts inside skull or spikes outward!)."""
        k_tgt = knot + np.array([rng.uniform(-jitter_knot, jitter_knot),
                                 rng.uniform(-jitter_knot * 0.7, jitter_knot * 0.8),
                                 rng.uniform(-0.005, 0.004)], np.float64)
        u0 = R_start - head_c; u0 /= np.linalg.norm(u0) + 1e-12
        u1 = k_tgt - head_c; u1 /= np.linalg.norm(u1) + 1e-12
        # Midpoint direction guides front/crown roots OVER the top (+Y) and temple/side roots AROUND the side (+-X)
        side_off = R_start[0] - head_c[0]
        if abs(side_off) > 0.052 and R_start[1] < head_c[1] + 0.042:
            mid_bias = np.array([np.sign(side_off) * 0.85, 0.28, -0.10], np.float64)
        else:
            mid_bias = np.array([side_off * 1.4, 0.95, -0.05], np.float64)
        u_mid = u0 + u1 + mid_bias
        u_mid /= np.linalg.norm(u_mid) + 1e-12

        ctrl = np.empty((n_pts, 3), np.float64)
        for k in range(n_pts):
            s = k / float(n_pts - 1)
            # Quadratic spherical Bezier direction smoothly hugging the cranium from u0 -> u_mid -> u1
            d_k = ((1.0 - s) ** 2) * u0 + 2.0 * (1.0 - s) * s * u_mid + (s ** 2) * u1
            d_k /= np.linalg.norm(d_k) + 1e-12
            # Smoothly evaluate exact skull surface point & normal along ray `d_k`
            dots = sv_dir @ d_k
            top3 = np.argpartition(dots, -3)[-3:]
            w3 = np.maximum(dots[top3], 0.0) ** 8 + 1e-9
            w3 /= w3.sum()
            sk_p = (w3[:, None] * sv[top3]).sum(0)
            sk_n = (w3[:, None] * sn[top3]).sum(0)
            sk_n /= np.linalg.norm(sk_n) + 1e-12
            h_k = h_base * (1.0 - s) + h_tip * s
            p_sk = sk_p + sk_n * h_k
            if s <= 0.78:
                ctrl[k] = p_sk
            else:
                # Final 22% converges cleanly into the occipital knot tie
                w_k = ((s - 0.78) / 0.22) ** 1.3
                ctrl[k] = p_sk * (1.0 - w_k) + k_tgt * w_k
        return ctrl

    # Sample sleek swept-back roots evenly across front hairline, temples, crown, and upper sides (rho <= 0.40)
    xs_g = (np.arange(GRID, dtype=np.float64) + 0.5) / GRID
    uu_g, vv_g = np.meshgrid(xs_g, xs_g)
    rho_g = np.hypot(uu_g - 0.5, vv_g - 0.5)
    ys, xs = np.nonzero(valid & (occ_map >= 0.36) & (rho_g <= 0.40))
    if len(ys) >= 8:
        us = (xs + 0.5) / GRID
        vs_u = (ys + 0.5) / GRID
        # Layer 1: 72 wide sleek skull-hugging swept sheets (36-50mm) with natural fuller crown/occiput volume
        idx_l1 = rng.choice(len(ys), size=min(72, len(ys)), replace=False) if len(ys) >= 72 else np.arange(len(ys))
        for ii in idx_l1:
            ju = float(np.clip(us[ii] + rng.uniform(-0.25, 0.25) / GRID, 0.03, 0.97))
            jv = float(np.clip(vs_u[ii] + rng.uniform(-0.25, 0.25) / GRID, 0.03, 0.97))
            R0 = sample_grid_bilinear(P_grid, np.array([ju]), np.array([jv]))[0]
            if float(np.linalg.norm(knot - R0)) < 0.032:
                continue
            ctrl = trace_geodesic_to_knot(R0, h_base=0.0045, h_tip=0.0115, n_pts=7, jitter_knot=0.011)
            col_s = tiers['clumps'][int(rng.integers(len(tiers['clumps'])))]
            add(*_build_konami_macro_sheet(
                ctrl, float(rng.uniform(0.038, 0.052)), col_s, head_c, sv, sn,
                n_cols=5, n_len=11, curl_amp=0.0, rng=rng, is_outer=False
            ))
        # Layer 2: 32 outer glossy sleek accent locks (20-28mm)
        idx_l2 = rng.choice(len(ys), size=min(32, len(ys)), replace=True)
        for ii in idx_l2:
            ju = float(np.clip(us[ii] + rng.uniform(-0.25, 0.25) / GRID, 0.03, 0.97))
            jv = float(np.clip(vs_u[ii] + rng.uniform(-0.25, 0.25) / GRID, 0.03, 0.97))
            R0 = sample_grid_bilinear(P_grid, np.array([ju]), np.array([jv]))[0]
            if float(np.linalg.norm(knot - R0)) < 0.038:
                continue
            ctrl = trace_geodesic_to_knot(R0, h_base=0.0070, h_tip=0.0135, n_pts=7, jitter_knot=0.010)
            pool = tiers['wisps'] if rng.random() < 0.55 else tiers['clumps']
            col_s = pool[int(rng.integers(len(pool)))]
            add(*_build_konami_macro_sheet(
                ctrl, float(rng.uniform(0.020, 0.028)), col_s, head_c, sv, sn,
                n_cols=3, n_len=11, curl_amp=0.0, rng=rng, is_outer=True
            ))

    # Layer 3A: Sculpted Konami 3D Low Bun wrapped cohesively around `knot` (30 overlapping arched bands)
    bun_c = knot + np.array([0.0, 0.003, -0.016], np.float64)
    for bi in range(30):
        phi0 = (bi / 30.0) * 2.0 * np.pi + float(rng.uniform(-0.10, 0.10))
        tilt = float(rng.uniform(-0.52, 0.52))
        r_bun = float(rng.uniform(0.022, 0.032))
        ctrl_b = np.empty((7, 3), np.float64)
        for k in range(7):
            s = k / 6.0
            ang = phi0 + s * 1.50 * np.pi
            cx = np.cos(ang) * r_bun * 1.12
            cy = np.sin(ang) * r_bun * np.cos(tilt)
            cz = np.sin(ang) * r_bun * np.sin(tilt) * 0.74 - 0.010 * np.sin(s * np.pi)
            ctrl_b[k] = bun_c + np.array([cx, cy, cz])
        col_s = tiers['clumps'][int(rng.integers(len(tiers['clumps'])))]
        add(*_build_konami_macro_sheet(
            ctrl_b, float(rng.uniform(0.028, 0.038)), col_s, bun_c, sv, sn,
            n_cols=4, n_len=9, curl_amp=0.0, rng=rng, is_outer=False
        ))

    # Layer 3B: Cohesive Unified Tapered Ponytail emerging cleanly from beneath the low bun (26 smooth locks)
    # Gathered tightly at the knot & tapering gracefully together -> ZERO split ragged broom legs!
    for ti in range(26):
        frac = (ti / 25.0) * 2.0 - 1.0  # -1 .. +1 across unified ponytail core
        x_base = frac * 0.022 + float(rng.uniform(-0.002, 0.002))
        L_tail = float(0.072 - 0.012 * abs(frac) + rng.uniform(-0.005, 0.005))
        ctrl_t = np.empty((7, 3), np.float64)
        # Synchronized gentle S-wave across the ponytail so strands flow in harmony!
        w_ph = 0.6 + frac * 0.55 + float(rng.uniform(-0.20, 0.20))
        for k in range(7):
            s = k / 6.0
            # Swells gently at mid-tail then tapers smoothly inward toward unified tip
            taper_x = 0.55 + 0.60 * np.sin(s * np.pi * 0.85) + 0.15 * (1.0 - s)
            sx = x_base * taper_x + 0.004 * np.sin(w_ph + s * 1.8 * np.pi) * s
            sy = -L_tail * (s ** 1.08)
            sz = -0.012 - 0.015 * np.sin(min(s * 1.15, 1.0) * np.pi * 0.72) + 0.003 * np.cos(w_ph + s * 1.6 * np.pi)
            ctrl_t[k] = knot + np.array([sx, sy, sz])
        pool = tiers['clumps'] if (ti % 4 != 3) else tiers['wisps']
        col_s = pool[int(rng.integers(len(pool)))]
        add(*_build_konami_macro_sheet(
            ctrl_t, float(rng.uniform(0.030, 0.042)), col_s, head_c, sv, sn,
            n_cols=4, n_len=10, curl_amp=0.0, rng=rng, is_outer=(ti % 4 == 3)
        ))
    return all_v, all_n, all_t, all_uv, all_f, all_c


def _synthesize_long_layered_sheets(G, sv, sn, head_c, head_r, tiers, rng, meta=None):
    """Pillar 2B — True 3-Tier Konami Loose Long Hair Sculptor (replaces boxy uniform 32x32 drape!):
      - Tier A: 54 wide 5-col inner shoulder/nape foundation sheets with natural U/V back length profile & S-wave
      - Tier B: 46 crown-parted arched outer macro-clumps lifting cleanly over the parting & framing temples
      - Tier C: 42 slender tapered 3-col face-framing curtain wisps & feathered outer tips."""
    P_grid, N_grid, valid = build_scalp_grid(sv, sn, head_c, grid=GRID)
    occ_map = G[:, :, 0]
    top_y = float(sv[:, 1].max())
    L_base = float(np.clip((meta or {}).get('L_long', 0.19), 0.145, 0.24))
    part_x = float(np.clip((meta or {}).get('part_x_3d', head_c[0]), head_c[0] - 0.030, head_c[0] + 0.030))

    all_v, all_n, all_t, all_uv, all_f, all_c = [], [], [], [], [], []

    def add(vv, nn, tt, uuv, ff, cc):
        all_v.append(vv); all_n.append(nn); all_t.append(tt)
        all_uv.append(uuv); all_f.append(ff); all_c.append(cc)

    def make_long_spline(R0, Rn0, L_lock, side_sgn, arch_out, wave_amp, wave_ph,
                         lift_crown=0.0, sweep_back=0.0, tip_curl_in=0.008):
        """Build a silky 7-point 3D Konami long-hair curve that sweeps front-half roots cleanly sideways
        around the forehead/temples (NEVER blocking the eyes!) and cascades naturally down cheeks/shoulders."""
        rel0 = R0 - head_c
        # Front-of-ear locks MUST sweep sideways past the temple/cheekbone before falling vertically!
        is_front_root = float(np.clip((rel0[2] - 0.005) / 0.075, 0.0, 1.0))
        out_xz = np.array([rel0[0], 0.0, rel0[2]], np.float64)
        # Blend out_xz sideways (+-X) and slightly back for front roots so they frame cheeks instead of poking over eyes
        if is_front_root > 0.05:
            frame_xz = np.array([side_sgn * 0.96, 0.0, -0.22 - 0.25 * sweep_back], np.float64)
            out_xz = out_xz * (1.0 - 0.82 * is_front_root) + frame_xz * (0.09 * is_front_root)
        on = float(np.linalg.norm(out_xz))
        if on > 1e-4:
            out_xz /= on
        else:
            out_xz = np.array([side_sgn, 0.0, -0.30], np.float64)
            out_xz /= np.linalg.norm(out_xz)
        lat_dir = np.cross(np.array([0.0, 1.0, 0.0]), out_xz)
        ll = float(np.linalg.norm(lat_dir))
        lat_dir = (lat_dir / ll) if ll > 1e-4 else np.array([1.0, 0.0, 0.0])

        # Target lateral cheek clearance X strictly on FRONT-HALF roots (is_front_root**1.4 -> ZERO back-center split!)
        cur_x_abs = abs(rel0[0])
        min_side_x = 0.083 + arch_out * 0.70
        need_lat_x = max(0.0, min_side_x - cur_x_abs) * (is_front_root ** 1.4)
        # Pull front forehead roots gently back toward cheekbone plane (z <= head_c[2] + 0.036)
        z_excess = max(0.0, rel0[2] - (0.032 - 0.022 * sweep_back)) * is_front_root

        ctrl = np.empty((7, 3), np.float64)
        for k in range(7):
            s = k / 6.0
            # Crown parting lift arch (rises smoothly up & outward before cascading down!)
            lift_y = lift_crown * np.sin(min(s * 2.4, 1.0) * np.pi) * (1.0 - 0.65 * s)
            # Smooth lateral sweep away from center parting around forehead/temples (faster near root for open V-part!)
            s_sweep = np.sin(min(s * 2.15, 1.0) * np.pi * 0.5)
            dx_part = side_sgn * need_lat_x * s_sweep
            dz_part = -z_excess * s_sweep
            # Smooth outward clearance over temples/ears/shoulders, curling gently inward near tip
            arch = arch_out * np.sin(min(s * 1.15, 1.0) * np.pi * 0.72) - tip_curl_in * (s ** 2.6)
            drop_y = -L_lock * (s ** 1.18) + lift_y
            # Organic Konami S-wave along the hanging cascade
            swave = wave_amp * np.sin(wave_ph + s * 2.1 * np.pi) * np.sin(s * np.pi)
            rwave = (wave_amp * 0.45) * np.cos(wave_ph + s * 1.8 * np.pi) * (s ** 0.8)
            p_k = R0 + Rn0 * 0.002 + out_xz * (arch * (1.0 - 0.55 * is_front_root) + rwave) + lat_dir * swave
            p_k[0] += dx_part
            p_k[1] += drop_y
            p_k[2] += dz_part
            # Keep every segment cleanly outside the face/ear/neck skin mesh
            q_i = int(hairgen._nearest(p_k[None], sv)[0])
            sd = float((p_k - sv[q_i]) @ sn[q_i])
            min_clr = 0.0035 + 0.0065 * np.sin(s * np.pi)
            if sd < min_clr:
                p_k = p_k + sn[q_i] * (min_clr - sd)
            ctrl[k] = p_k
        return ctrl

    # --- Tier A: 54 Wide Inner Shoulder & Nape Foundation Sheets (U/V back length profile!) ---
    ys_a, xs_a = np.nonzero(valid & (occ_map >= 0.34))
    if len(ys_a) >= 12:
        us_a = (xs_a + 0.5) / GRID
        vs_a = (ys_a + 0.5) / GRID
        # Stratified around mid/outer rings (sides + back occiput)
        rhos_a = np.hypot(us_a - 0.5, vs_a - 0.5)
        angs_a = np.arctan2(vs_a - 0.5, us_a - 0.5)
        n_a = 54
        for j in range(n_a):
            ta = -np.pi + (j + 0.5) * (2.0 * np.pi / n_a) + float(rng.uniform(-0.04, 0.04))
            # Prefer mid-ring (0.14..0.38) roots
            r_want = float(rng.uniform(0.14, 0.37))
            score = np.abs(np.arctan2(np.sin(angs_a - ta), np.cos(angs_a - ta))) * 2.0 + np.abs(rhos_a - r_want) * 3.0
            bi = int(np.argmin(score))
            ju = float(np.clip(us_a[bi] + rng.uniform(-0.25, 0.25) / GRID, 0.04, 0.96))
            jv = float(np.clip(vs_a[bi] + rng.uniform(-0.25, 0.25) / GRID, 0.04, 0.96))
            R0 = sample_grid_bilinear(P_grid, np.array([ju]), np.array([jv]))[0]
            Rn0 = sample_grid_bilinear(N_grid, np.array([ju]), np.array([jv]))[0]
            Rn0 /= np.linalg.norm(Rn0) + 1e-12
            # Natural Konami U/V length profile: back center longest (1.04x), sides smoothly layered (0.84-0.96x)
            is_front = max(0.0, (jv - 0.45) / 0.45)
            L_lock = L_base * (1.04 - 0.20 * is_front) * float(rng.uniform(0.95, 1.04))
            side_sgn = 1.0 if R0[0] >= part_x else -1.0
            # Azimuth-coherent wave phase so neighboring sheets flow in silky harmony (not messy!)
            az_r = float(np.arctan2(ju - 0.5, jv - 0.5))
            ctrl = make_long_spline(
                R0, Rn0, L_lock, side_sgn,
                arch_out=float(rng.uniform(0.018, 0.026)),
                wave_amp=float(rng.uniform(0.004, 0.0065)),
                wave_ph=az_r * 1.4 + float(rng.uniform(-0.35, 0.35)),
                lift_crown=(0.007 if R0[1] > top_y - 0.045 else 0.0),
                sweep_back=0.35 * is_front,
            )
            col_s = tiers['clumps'][int(rng.integers(len(tiers['clumps'])))]
            add(*_build_konami_macro_sheet(
                ctrl, float(rng.uniform(0.054, 0.070)), col_s, head_c, sv, sn,
                n_cols=5, n_len=13, curl_amp=0.0, rng=rng, is_outer=False
            ))

    # --- Tier A1: 28 Continuous Center-Back Cascade Sheets (ZERO triangular back-neck hole!) ---
    for k_b in range(28):
        row_b = k_b // 7  # 4 overlapping vertical rows from upper crown (v=0.44) down to nape (v=0.14)
        col_b = k_b % 7   # 7 evenly spaced columns across center-back u in [0.28, 0.72]
        ju = float(0.29 + (col_b / 6.0) * 0.42 + rng.uniform(-0.015, 0.015))
        jv = float(0.43 - row_b * 0.092 + rng.uniform(-0.015, 0.015))
        R0 = sample_grid_bilinear(P_grid, np.array([ju]), np.array([jv]))[0]
        Rn0 = sample_grid_bilinear(N_grid, np.array([ju]), np.array([jv]))[0]
        Rn0 /= np.linalg.norm(Rn0) + 1e-12
        # Lower rows need shorter drop so ALL back sheets terminate in ONE clean natural U-shaped hem!
        y_drop_bias = max(0.0, (top_y - 0.03) - R0[1])
        L_lock = max(0.085, L_base * (1.05 - 0.14 * abs(ju - 0.5)) - 0.55 * y_drop_bias) * float(rng.uniform(0.96, 1.03))
        az_b = float(np.arctan2(ju - 0.5, jv - 0.5))
        ctrl = make_long_spline(
            R0, Rn0, L_lock, 1.0 if ju >= 0.5 else -1.0,
            arch_out=float(rng.uniform(0.018, 0.026)),
            wave_amp=float(rng.uniform(0.0035, 0.006)),
            wave_ph=az_b * 1.4 + float(rng.uniform(-0.25, 0.25)),
            lift_crown=(0.006 if row_b == 0 else 0.0), sweep_back=0.0,
            tip_curl_in=float(rng.uniform(0.006, 0.011)),
        )
        col_s = tiers['clumps'][int(rng.integers(len(tiers['clumps'])))]
        add(*_build_konami_macro_sheet(
            ctrl, float(rng.uniform(0.056, 0.072)), col_s, head_c, sv, sn,
            n_cols=5, n_len=13, curl_amp=0.0, rng=rng, is_outer=False
        ))

    # --- Tier A2: 12 Mid-Temple Bridge Sheets above ears (closes any side-view ear parting slit!) ---
    for side_sgn in (-1.0, 1.0):
        for k_m in range(6):
            jv = float(rng.uniform(0.45, 0.58))
            ju = float(np.clip(0.5 + side_sgn * rng.uniform(0.20, 0.34), 0.12, 0.88))
            R0 = sample_grid_bilinear(P_grid, np.array([ju]), np.array([jv]))[0]
            Rn0 = sample_grid_bilinear(N_grid, np.array([ju]), np.array([jv]))[0]
            Rn0 /= np.linalg.norm(Rn0) + 1e-12
            L_lock = L_base * float(rng.uniform(0.88, 0.97))
            az_m = float(np.arctan2(ju - 0.5, jv - 0.5))
            ctrl = make_long_spline(
                R0, Rn0, L_lock, side_sgn,
                arch_out=float(rng.uniform(0.018, 0.025)),
                wave_amp=float(rng.uniform(0.004, 0.0065)),
                wave_ph=az_m * 1.4 + float(rng.uniform(-0.30, 0.30)),
                lift_crown=0.006, sweep_back=0.10,
            )
            col_s = tiers['clumps'][int(rng.integers(len(tiers['clumps'])))]
            add(*_build_konami_macro_sheet(
                ctrl, float(rng.uniform(0.044, 0.056)), col_s, head_c, sv, sn,
                n_cols=5, n_len=13, curl_amp=0.0, rng=rng, is_outer=False
            ))

    # --- Tier B: 46 Sculpted Crown-Parted Outer Clumps (parting arch framing forehead & temples!) ---
    for side_sgn in (-1.0, 1.0):
        for k_p in range(23):
            s_fb = k_p / 22.0
            jv = float(np.clip(0.69 - 0.39 * s_fb + rng.uniform(-0.012, 0.012), 0.24, 0.72))
            u_part = 0.5 + (part_x - head_c[0]) / max(head_r * 2.2, 0.16)
            ju = float(np.clip(u_part + side_sgn * float(rng.uniform(0.032, 0.165)), 0.08, 0.92))
            R0 = sample_grid_bilinear(P_grid, np.array([ju]), np.array([jv]))[0]
            Rn0 = sample_grid_bilinear(N_grid, np.array([ju]), np.array([jv]))[0]
            Rn0 /= np.linalg.norm(Rn0) + 1e-12
            L_lock = L_base * (0.76 + 0.24 * s_fb) * float(rng.uniform(0.94, 1.02))
            az_b = float(np.arctan2(ju - 0.5, jv - 0.5))
            ctrl = make_long_spline(
                R0, Rn0, L_lock, side_sgn,
                arch_out=float(rng.uniform(0.022, 0.030)),
                wave_amp=float(rng.uniform(0.004, 0.007)),
                wave_ph=az_b * 1.4 + float(rng.uniform(-0.35, 0.35)),
                lift_crown=float(rng.uniform(0.014, 0.021) if s_fb < 0.40 else rng.uniform(0.010, 0.016)),
                sweep_back=0.22 + 0.35 * s_fb,
                tip_curl_in=float(rng.uniform(0.006, 0.012)),
            )
            col_s = tiers['clumps'][int(rng.integers(len(tiers['clumps'])))]
            add(*_build_konami_macro_sheet(
                ctrl, float(rng.uniform(0.038, 0.050)), col_s, head_c, sv, sn,
                n_cols=5, n_len=13, curl_amp=0.0, rng=rng, is_outer=False
            ))

    # --- Tier C: 36 Neat Tapered Outer Silhouette & Face-Framing Wisps (strictly <= 0.96*L_base -> zero ragged tips!) ---
    for j in range(36):
        side_sgn = 1.0 if (j % 2 == 0) else -1.0
        s_fb = (j // 2) / 17.0
        jv = float(np.clip(0.70 - 0.50 * s_fb + rng.uniform(-0.015, 0.015), 0.16, 0.72))
        u_part = 0.5 + (part_x - head_c[0]) / max(head_r * 2.2, 0.16)
        ju = float(np.clip(u_part + side_sgn * float(rng.uniform(0.035, 0.28)), 0.07, 0.93))
        R0 = sample_grid_bilinear(P_grid, np.array([ju]), np.array([jv]))[0]
        Rn0 = sample_grid_bilinear(N_grid, np.array([ju]), np.array([jv]))[0]
        Rn0 /= np.linalg.norm(Rn0) + 1e-12
        L_lock = L_base * (0.68 + 0.28 * s_fb) * float(rng.uniform(0.92, 0.99))
        az_c = float(np.arctan2(ju - 0.5, jv - 0.5))
        ctrl = make_long_spline(
            R0, Rn0, L_lock, side_sgn,
            arch_out=float(rng.uniform(0.024, 0.032)),
            wave_amp=float(rng.uniform(0.0045, 0.0075)),
            wave_ph=az_c * 1.4 + float(rng.uniform(-0.35, 0.35)),
            lift_crown=float(rng.uniform(0.012, 0.018) if s_fb < 0.35 else rng.uniform(0.008, 0.013)),
            sweep_back=0.18 + 0.30 * s_fb,
            tip_curl_in=float(rng.uniform(0.004, 0.011)),
        )
        col_s = tiers['wisps'][int(rng.integers(len(tiers['wisps'])))]
        add(*_build_konami_macro_sheet(
            ctrl, float(rng.uniform(0.018, 0.026)), col_s, head_c, sv, sn,
            n_cols=3, n_len=13, curl_amp=0.0, rng=rng, is_outer=True
        ))
    return all_v, all_n, all_t, all_uv, all_f, all_c


def _synthesize_curly_afro_sheets(G, sv, sn, head_c, head_r, tiers, rng, is_fade=False, meta=None):
    """Dedicated True 3D Afro & Coily Ringlet Sculptor (v8.5):
      - Full Afro (`Pablo`, is_fade=False): boosts rounded 360-deg afro halo volume + 115 interlocking inner puffs
        + 145 prominent tight helical 3D ringlet loops bursting around the entire silhouette (top, sides & back)!
      - Curly High-Top / Coily Fade (`Cisse`, `238282`, is_fade=True): preserves silky 512x512 skin-fade below
        while sculpting 95 inner coiled puffs + 125 dense tight 3D springy coils strictly on the upper dome!"""
    P_grid, N_grid, valid = build_scalp_grid(sv, sn, head_c, grid=GRID)
    occ_map = G[:, :, 0]
    hou_map = G[:, :, 2]
    all_v, all_n, all_t, all_uv, all_f, all_c = [], [], [], [], [], []

    def add(vv, nn, tt, uuv, ff, cc):
        all_v.append(vv); all_n.append(nn); all_t.append(tt)
        all_uv.append(uuv); all_f.append(ff); all_c.append(cc)

    active = valid & (occ_map > 0.35)
    h_p90 = float(np.percentile(hou_map[active], 90)) if active.any() else 0.025
    t_top = float((meta or {}).get('t_top', h_p90))
    if is_fade:
        # Curly high-top (Cisse ~26-32mm) vs tight short coily fade (238282 ~13-16mm): crisp curls matching photo volume!
        if h_p90 <= 0.012 and t_top < 0.022:
            h_floor_top = float(np.clip(max(h_p90 * 1.45, t_top * 0.90, 0.0125), 0.0125, 0.0165))
        else:
            h_floor_top = float(np.clip(max(h_p90 * 1.15, t_top * 0.92, 0.020), 0.020, 0.036))
        max_rho_l1, max_rho_l2 = 0.302, 0.288
        n_l1, n_l2 = 95, 125
    else:
        # Full round 360-deg afro halo (Pablo): lush bouncy volume across crown, temples, AND full back occiput!
        h_floor_top = float(np.clip(max(h_p90 * 1.25, t_top * 1.10, 0.040), 0.038, 0.062))
        max_rho_l1, max_rho_l2 = 0.435, 0.425
        n_l1, n_l2 = 115, 145

    def sample_rings(max_r, n_tgt, n_rings=8, min_occ=0.40):
        ys, xs = np.nonzero(valid & (occ_map >= min_occ))
        if not len(ys):
            return []
        us = (xs + 0.5) / GRID
        vs_u = (ys + 0.5) / GRID
        rhos = np.hypot(us - 0.5, vs_u - 0.5)
        keep_r = rhos <= max_r
        if not keep_r.any():
            return []
        us, vs_u, rhos = us[keep_r], vs_u[keep_r], rhos[keep_r]
        angs = np.arctan2(vs_u - 0.5, us - 0.5)
        r_edges = np.linspace(float(rhos.min()), float(rhos.max()) + 1e-5, n_rings + 1)
        counts = np.array([int(((rhos >= r_edges[r]) & (rhos < r_edges[r + 1])).sum()) for r in range(n_rings)])
        tot = max(int(counts.sum()), 1)
        pts = []
        for r in range(n_rings):
            in_r = np.nonzero((rhos >= r_edges[r]) & (rhos < r_edges[r + 1]))[0]
            if not len(in_r):
                continue
            k_r = max(1, int(round(n_tgt * len(in_r) / float(tot))))
            a_r = angs[in_r]
            a_min, a_max = float(a_r.min()), float(a_r.max())
            if (a_max - a_min) > 4.2:
                a_min, span = -np.pi, 2.0 * np.pi
            else:
                span = max(a_max - a_min, 0.35)
            step = span / float(k_r)
            stag = float(rng.uniform(0.0, step))
            for j in range(k_r):
                ta = a_min + (j + 0.5) * step + stag + float(rng.uniform(-0.18, 0.18)) * step
                da = np.abs(np.arctan2(np.sin(a_r - ta), np.cos(a_r - ta)))
                bi = int(np.argmin(da))
                if da[bi] <= max(step * 0.90, 0.28):
                    ic = in_r[bi]
                    pts.append((float(np.clip(us[ic] + rng.uniform(-0.35, 0.35) / GRID, 0.03, 0.97)),
                                float(np.clip(vs_u[ic] + rng.uniform(-0.35, 0.35) / GRID, 0.03, 0.97))))
        return pts

    def make_curly_arch(ju, jv, is_outer):
        u_a, v_a = np.array([ju], np.float64), np.array([jv], np.float64)
        R = sample_grid_bilinear(P_grid, u_a, v_a)[0]
        Rn = sample_grid_bilinear(N_grid, u_a, v_a)[0]
        Rn /= np.linalg.norm(Rn) + 1e-12
        ho_local = float(sample_grid_bilinear(hou_map, u_a, v_a)[0])
        rho_p = float(np.hypot(ju - 0.5, jv - 0.5))
        az_deg = float(np.degrees(abs(np.arctan2(ju - 0.5, jv - 0.5))))
        ear_a = float(np.exp(-0.5 * ((az_deg - 102.0) / 21.0) ** 2))
        if is_fade:
            # Keep full bouncy curl height on top crown (rho <= 0.25), taper cleanly ONLY at outer fade rim!
            is_sb = float(np.clip((az_deg - 52.0) / 26.0, 0.0, 1.0))
            rim = 0.305 - 0.034 * ear_a
            taper_rim = (1.0 - is_sb) + is_sb * (0.28 + 0.72 * float(hairgen._smoothstep(rim, 0.235, rho_p)))
            h_tgt = max(ho_local, h_floor_top * (0.85 + 0.20 * (1.0 - rho_p / 0.32))) * taper_rim
        else:
            # Full round afro silhouette: lush thick halo around top, sides, AND back occiput, gently rounded at nape!
            nape_taper = float(hairgen._smoothstep(0.455, 0.355, rho_p))
            h_tgt = max(ho_local * 1.18, h_floor_top * (0.72 + 0.32 * nape_taper))
        # Build springy arched coil loop: lifts radially outward to h_tgt then curls sideways/downward!
        t1 = np.cross(Rn, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(t1) < 1e-4:
            t1 = np.array([1.0, 0.0, 0.0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(Rn, t1); t2 /= np.linalg.norm(t2)
        ang_c = float(rng.uniform(0.0, 2.0 * np.pi))
        tang_d = np.cos(ang_c) * t1 + np.sin(ang_c) * t2
        if is_fade and jv > 0.55:
            # Keep curly fade front forehead lineup crisp (spring curls gently UP/BACK, never drooping over brow!)
            up_b = np.array([0.0, 0.55, -0.55])
            up_b = up_b - Rn * (up_b @ Rn)
            un = float(np.linalg.norm(up_b))
            if un > 1e-4:
                tang_d = 0.52 * tang_d + 0.48 * (up_b / un)
                tang_d /= np.linalg.norm(tang_d) + 1e-12
        else:
            # Slight downward gravity bias on sides & back so afro silhouette feels organically weighted
            down_t = np.array([0.0, -1.0, 0.0]) - Rn * (-Rn[1])
            dn = float(np.linalg.norm(down_t))
            if dn > 1e-4:
                down_t /= dn
                tang_d = 0.62 * tang_d + 0.38 * down_t
                tang_d /= np.linalg.norm(tang_d) + 1e-12

        L_arc = float(np.clip(h_tgt * (1.30 if is_fade else (1.45 if is_outer else 1.25)) + rng.uniform(0.006, 0.015), 0.018, 0.070))
        h_peak = h_tgt * (float(rng.uniform(1.04, 1.18)) if is_outer else float(rng.uniform(0.76, 0.96)))
        ctrl = np.empty((7, 3), np.float64)
        for k in range(7):
            s = k / 6.0
            # Bouncy rounded dome arch (springs out quickly, curves around into a coil tip!)
            h_k = (0.002 + h_peak * (0.42 + 0.58 * np.sin(min(s * 1.15, 1.0) * np.pi * 0.68))) if is_outer else (0.0015 + h_peak * np.sin(min(s * 1.05, 1.0) * np.pi * 0.62))
            ctrl[k] = R + Rn * h_k + tang_d * (L_arc * (s ** 1.05))
        # On curly fades, keep side/back tips cleanly above the translucent skin-fade band!
        if is_fade:
            u_ck, v_ck, _ = xyz_to_scalp_uv(ctrl, head_c)
            rho_ck = np.hypot(u_ck - 0.5, v_ck - 0.5)
            az_ck = np.degrees(np.abs(np.arctan2(u_ck - 0.5, v_ck - 0.5)))
            ear_ck = np.exp(-0.5 * ((az_ck - 102.0) / 21.0) ** 2)
            rim_ck = 0.312 - 0.036 * ear_ck
            over = (rho_ck > rim_ck) & (az_ck > 54.0)
            if over.any():
                for k in range(1, 7):
                    if over[k]:
                        fac = float(np.clip((rim_ck[k] - rho_ck[0]) / max(rho_ck[k] - rho_ck[0], 1e-4), 0.15, 0.92))
                        ctrl[k] = ctrl[0] + (ctrl[k] - ctrl[0]) * fac
        return ctrl

    # Layer 1: Dense interlocking inner afro/curly foundation puffs (ZERO bald gaps!)
    for ju, jv in sample_rings(max_rho_l1, n_l1, n_rings=8, min_occ=(0.42 if is_fade else 0.34)):
        ctrl = make_curly_arch(ju, jv, is_outer=False)
        col_s = tiers['clumps'][int(rng.integers(len(tiers['clumps'])))]
        w_l1 = float(rng.uniform(0.036, 0.054) if not is_fade else rng.uniform(0.026, 0.040))
        add(*_build_konami_macro_sheet(
            ctrl, w_l1, col_s, head_c, sv, sn, n_cols=4, n_len=10,
            curl_amp=float(rng.uniform(1.05, 1.40)), rng=rng, is_outer=False,
            swirl_phase=float(rng.uniform(0.0, 2.0 * np.pi))
        ))

    # Layer 2: Prominent bouncy outer 3D helical afro ringlet loops (crisp visible curls everywhere!)
    for ju, jv in sample_rings(max_rho_l2, n_l2, n_rings=8, min_occ=(0.45 if is_fade else 0.36)):
        ctrl = make_curly_arch(ju, jv, is_outer=True)
        pool = tiers['wisps'] if rng.random() < 0.65 else tiers['clumps']
        col_s = pool[int(rng.integers(len(pool)))]
        w_l2 = float(rng.uniform(0.022, 0.034) if not is_fade else rng.uniform(0.017, 0.026))
        add(*_build_konami_macro_sheet(
            ctrl, w_l2, col_s, head_c, sv, sn, n_cols=4, n_len=11,
            curl_amp=float(rng.uniform(1.30, 1.75)), rng=rng, is_outer=True,
            swirl_phase=float(rng.uniform(0.0, 2.0 * np.pi))
        ))
    return all_v, all_n, all_t, all_uv, all_f, all_c


def _synthesize_dread_ropes_v8(G, sv, sn, head_c, head_r, tiers, rng, meta=None):
    """Dedicated 2-Layer Volumetric 3D Dreadlocks & Braids Sculptor (v8.5):
      - Eliminates sparse kopong back scalp & 90-deg horizontal antenna spikes!
      - 90 plump inner foundation ropes (rad 5.0-6.4mm) across ALL occiput rings (rho <= 0.42)
      - 115 sculpted outer gravity-draped ropes (rad 4.4-5.6mm) matching photo length & parting!"""
    P_grid, N_grid, valid = build_scalp_grid(sv, sn, head_c, grid=GRID)
    occ_map = G[:, :, 0]
    hou_map = G[:, :, 2]
    part_x = float(np.clip((meta or {}).get('part_x_3d', head_c[0]), head_c[0] - 0.025, head_c[0] + 0.025))
    L_long_m = float((meta or {}).get('L_long', 0.0))
    tip_p85 = float(np.percentile(np.linalg.norm(G[:, :, 18:21], axis=-1)[occ_map > 0.35] * head_r, 85)) if (occ_map > 0.35).any() else 0.06
    is_long_dreads = (tip_p85 > 0.090) or (L_long_m >= 0.115) or bool((meta or {}).get('has_long_sides'))
    L_base = float(np.clip(max(L_long_m * 0.94, tip_p85 * 1.15), 0.145, 0.215)) if is_long_dreads else float(np.clip(max(tip_p85 * 1.15, 0.088), 0.085, 0.125))

    all_v, all_n, all_t, all_uv, all_f, all_c = [], [], [], [], [], []

    def add(vv, nn, tt, uuv, ff, cc):
        all_v.append(vv); all_n.append(nn); all_t.append(tt)
        all_uv.append(uuv); all_f.append(ff); all_c.append(cc)

    def sample_dread_roots(n_tgt, max_r, n_rings=8):
        ys, xs = np.nonzero(valid & (occ_map >= 0.34))
        if not len(ys):
            return []
        us = (xs + 0.5) / GRID
        vs_u = (ys + 0.5) / GRID
        rhos = np.hypot(us - 0.5, vs_u - 0.5)
        keep_r = rhos <= max_r
        if not keep_r.any():
            return []
        us, vs_u, rhos = us[keep_r], vs_u[keep_r], rhos[keep_r]
        angs = np.arctan2(vs_u - 0.5, us - 0.5)
        r_edges = np.linspace(float(rhos.min()), float(rhos.max()) + 1e-5, n_rings + 1)
        counts = np.array([int(((rhos >= r_edges[r]) & (rhos < r_edges[r + 1])).sum()) for r in range(n_rings)])
        tot = max(int(counts.sum()), 1)
        pts = []
        for r in range(n_rings):
            in_r = np.nonzero((rhos >= r_edges[r]) & (rhos < r_edges[r + 1]))[0]
            if not len(in_r):
                continue
            k_r = max(1, int(round(n_tgt * len(in_r) / float(tot))))
            a_r = angs[in_r]
            a_min, a_max = float(a_r.min()), float(a_r.max())
            if (a_max - a_min) > 4.2:
                a_min, span = -np.pi, 2.0 * np.pi
            else:
                span = max(a_max - a_min, 0.35)
            step = span / float(k_r)
            stag = float(rng.uniform(0.0, step))
            for j in range(k_r):
                ta = a_min + (j + 0.5) * step + stag + float(rng.uniform(-0.18, 0.18)) * step
                da = np.abs(np.arctan2(np.sin(a_r - ta), np.cos(a_r - ta)))
                bi = int(np.argmin(da))
                if da[bi] <= max(step * 0.90, 0.28):
                    ic = in_r[bi]
                    pts.append((float(np.clip(us[ic] + rng.uniform(-0.32, 0.32) / GRID, 0.03, 0.97)),
                                float(np.clip(vs_u[ic] + rng.uniform(-0.32, 0.32) / GRID, 0.03, 0.97))))
        return pts

    def make_gravity_dread(ju, jv, is_outer):
        # On long parted braids (p270039), shift front-center hairline roots gently off exact midline so eyes stay 100% clear!
        u_part = 0.5 + (part_x - head_c[0]) / max(head_r * 2.2, 0.16)
        if is_long_dreads and jv > 0.56 and abs(ju - u_part) < 0.070:
            ju = float(np.clip(u_part + (0.072 if ju >= u_part else -0.072), 0.06, 0.94))
        u_a, v_a = np.array([ju], np.float64), np.array([jv], np.float64)
        R = sample_grid_bilinear(P_grid, u_a, v_a)[0]
        Rn = sample_grid_bilinear(N_grid, u_a, v_a)[0]
        Rn /= np.linalg.norm(Rn) + 1e-12
        rel = R - head_c
        side_sgn = 1.0 if R[0] >= part_x else -1.0
        is_front_c = float(np.clip((rel[2] - 0.004) / 0.065, 0.0, 1.0))

        # Horizontal outward direction: front-center long braids (p270039) part cleanly sideways; short dreads (701961) tumble forward/around!
        out_xz = np.array([rel[0], 0.0, rel[2]], np.float64)
        if is_long_dreads and is_front_c > 0.10:
            part_v = np.array([side_sgn * 0.98, 0.0, -0.08], np.float64)
            out_xz = out_xz * (1.0 - 0.85 * is_front_c) + part_v * (0.09 * is_front_c)
        on = float(np.linalg.norm(out_xz))
        if on > 1e-4:
            out_xz /= on
        else:
            out_xz = np.array([side_sgn * 0.8, 0.0, 0.6 if not is_long_dreads else -0.4], np.float64)
            out_xz /= np.linalg.norm(out_xz)
        lat_d = np.cross(np.array([0.0, 1.0, 0.0]), out_xz)
        ll = float(np.linalg.norm(lat_d))
        lat_d = (lat_d / ll) if ll > 1e-4 else np.array([1.0, 0.0, 0.0])

        # Lower-back roots get slightly shorter drop so the back hem stays even and lush!
        rho_p = float(np.hypot(ju - 0.5, jv - 0.5))
        if is_long_dreads:
            L_rope = L_base * (1.06 - 0.34 * max(0.0, rho_p - 0.16)) * float(rng.uniform(0.88, 1.06))
            arch_out = float(rng.uniform(0.020, 0.032) if is_outer else rng.uniform(0.010, 0.020))
            crown_lift = float(rng.uniform(0.014, 0.022) if (is_outer and rho_p < 0.25) else rng.uniform(0.005, 0.012))
        else:
            # Short thick volumetric dreads (701961): front bangs stop cleanly AT eyebrows (ZERO eye occlusion!)
            # while side & back dreads stay lush and full down to nape!
            front_bang = float(np.clip((jv - 0.50) / 0.24, 0.0, 1.0))
            L_rope = L_base * (1.10 - 0.26 * rho_p) * (1.0 - 0.42 * front_bang) * float(rng.uniform(0.86, 1.06))
            arch_out = float(rng.uniform(0.024, 0.036) if is_outer else rng.uniform(0.011, 0.020))
            crown_lift = float(rng.uniform(0.020, 0.032) if (is_outer and rho_p < 0.28) else rng.uniform(0.008, 0.016))

        need_lat_x = max(0.0, 0.088 - abs(rel[0])) * (is_front_c ** 1.1) if is_long_dreads else 0.0
        z_pull = max(0.0, rel[2] - 0.038) * is_front_c if is_long_dreads else 0.0
        w_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        w_amp = float(rng.uniform(0.0035, 0.0068))

        ctrl = np.empty((7, 3), np.float64)
        for k in range(7):
            s = k / 6.0
            lift_y = crown_lift * np.sin(min(s * 2.2, 1.0) * np.pi) * (1.0 - 0.55 * s)
            # Smooth outward arch early, then falls naturally with gravity (ZERO horizontal 90-deg antennae!)
            out_r = arch_out * np.sin(min(s * 1.35, 1.0) * np.pi * 0.62)
            drop_y = -L_rope * (s ** 1.28) + lift_y
            sw = w_amp * np.sin(w_ph + s * 2.4 * np.pi) * np.sin(s * np.pi)
            p_k = R + Rn * (0.004 * (1.0 - 0.5 * s)) + out_xz * out_r + lat_d * sw
            s_sw = np.sin(min(s * 2.7, 1.0) * np.pi * 0.5)
            p_k[0] += side_sgn * need_lat_x * s_sw
            p_k[1] += drop_y
            p_k[2] -= z_pull * s_sw
            # Keep every dread strictly outside face/neck/skull skin
            q_i = int(hairgen._nearest(p_k[None], sv)[0])
            sd = float((p_k - sv[q_i]) @ sn[q_i])
            min_c = 0.0065 if is_outer else 0.0045
            if sd < min_c:
                p_k = p_k + sn[q_i] * (min_c - sd)
            ctrl[k] = p_k
        return ctrl

    # Layer 1: 90 plump inner foundation ropes covering full 360-deg occiput (ZERO bald/kopong back!)
    for ju, jv in sample_dread_roots(90, max_r=0.415, n_rings=8):
        ctrl = make_gravity_dread(ju, jv, is_outer=False)
        rad = float(rng.uniform(0.0048, 0.0062) if is_long_dreads else rng.uniform(0.0046, 0.0060))
        col_s = tiers['all'][int(rng.integers(len(tiers['all'])))]
        add(*_build_konami_dread_rope(ctrl, rad, col_s, head_c, sv, sn, n_len=(13 if is_long_dreads else 11)))

    # Layer 2: 115 outer sculpted gravity-draped ropes for full lush volumetric 3D dread silhouette!
    for ju, jv in sample_dread_roots(115, max_r=0.390, n_rings=8):
        ctrl = make_gravity_dread(ju, jv, is_outer=True)
        rad = float(rng.uniform(0.0044, 0.0056) if is_long_dreads else rng.uniform(0.0042, 0.0055))
        col_s = tiers['all'][int(rng.integers(len(tiers['all'])))]
        add(*_build_konami_dread_rope(ctrl, rad, col_s, head_c, sv, sn, n_len=(13 if is_long_dreads else 11)))
    return all_v, all_n, all_t, all_uv, all_f, all_c


def synthesize_groom_fmdl(G, style, sv, st, sn, head_c, head_r, tiers, seed=0, two_tone=False, meta=None):
    """Synthesize a complete Konami PES-native 3D hair geometry tuple
    `(pos, nrm, tan, uv, tris, cols)` directly from a canonical `GroomField3D` (`32x32x25`)!
    v8 Option A upgrades:
      - High-res 512x512 Konami `haircap` quadrant (`tiers['cap_rect']`) for silky 0.45mm back neckline & fade
      - Dedicated geodesic pulled-back + sculpted 3D low bun synthesizer (`has_bun`)
      - Dedicated 3-tier Konami layered long-hair sculptor (`L_long >= 13.5 cm`)."""
    rng = np.random.default_rng(seed + 42)
    is_curly = float(style[0]) > 0.5
    is_dreads = float(style[1]) > 0.5
    is_buzz = float(style[2]) > 0.5
    has_bun = float(style[3]) > 0.5

    if is_buzz:
        return None

    occ_map = G[:, :, 0]
    hou_map = G[:, :, 2]
    sw_map = G[:, :, 21]
    active = occ_map > 0.25
    is_fade = bool((meta or {}).get('is_fade_eff', (meta or {}).get('is_fade', False)))
    if not is_fade and active.sum() > 20:
        h_p90 = float(np.percentile(hou_map[active], 90))
        h_p20 = float(np.percentile(hou_map[active], 20))
        is_fade = (not is_curly) and (not is_dreads) and (not has_bun) and (h_p90 >= 0.011) and (h_p20 <= 0.0055) and (h_p90 >= h_p20 + 0.007)

    all_v, all_n, all_t, all_uv, all_f, all_c = [], [], [], [], [], []
    v_off = 0

    def add(vv, nn, tt, uuv, ff, cc):
        nonlocal v_off
        all_v.append(vv); all_n.append(nn); all_t.append(tt)
        all_uv.append(uuv); all_f.append(ff + np.uint16(v_off)); all_c.append(cc)
        v_off += len(vv)

    # Layer 0: High-Res 512x512 Konami Feathered `Haircap` (smooth back neckline & skin-fade gradient!)
    cap_col = tiers['solid']
    cap = _build_konami_inner_shell(
        sv, st, sn, head_c, G, cap_col, is_fade=is_fade, is_curly=is_curly,
        is_dreads=is_dreads, two_tone=two_tone, cap_rect=tiers.get('cap_rect')
    )
    if cap is not None:
        add(*cap)

    # Pillar 2A: Geodesic Pulled-Back Long Hair + Sculpted 3D Low Bun (eliminates spiky bristles!)
    if has_bun and (not is_dreads):
        bv, bn, bt, buv, bf, bc = _synthesize_pulled_back_sheets(G, sv, sn, head_c, head_r, tiers, rng, meta=meta)
        for vv, nn, tt, uuv, ff, cc in zip(bv, bn, bt, buv, bf, bc):
            add(vv, nn, tt, uuv, ff, cc)
        return (np.vstack(all_v).astype(np.float32), np.vstack(all_n).astype(np.float32),
                np.vstack(all_t).astype(np.float32), np.vstack(all_uv).astype(np.float32),
                np.vstack(all_f).astype(np.uint16), np.vstack(all_c).astype(np.uint8))

    # Pillar 2B: True 3-Tier Konami Loose Long Hair Sculptor (when straight/wavy shoulder-length hair!)
    L_long_m = float((meta or {}).get('L_long', 0.0))
    if (not is_curly) and (not is_dreads) and (meta or {}).get('has_long_sides') and L_long_m >= 0.135:
        lv, ln, lt, luv, lf, lc = _synthesize_long_layered_sheets(G, sv, sn, head_c, head_r, tiers, rng, meta=meta)
        for vv, nn, tt, uuv, ff, cc in zip(lv, ln, lt, luv, lf, lc):
            add(vv, nn, tt, uuv, ff, cc)
        return (np.vstack(all_v).astype(np.float32), np.vstack(all_n).astype(np.float32),
                np.vstack(all_t).astype(np.float32), np.vstack(all_uv).astype(np.float32),
                np.vstack(all_f).astype(np.uint16), np.vstack(all_c).astype(np.uint8))

    # Pillar 2C: Dedicated 2-Layer Volumetric Dreadlocks & Braids Sculptor (ZERO kopong back, ZERO 90-deg sticks!)
    if is_dreads:
        dv, dn, dt, duv, df, dc = _synthesize_dread_ropes_v8(G, sv, sn, head_c, head_r, tiers, rng, meta=meta)
        for vv, nn, tt, uuv, ff, cc in zip(dv, dn, dt, duv, df, dc):
            add(vv, nn, tt, uuv, ff, cc)
        return (np.vstack(all_v).astype(np.float32), np.vstack(all_n).astype(np.float32),
                np.vstack(all_t).astype(np.float32), np.vstack(all_uv).astype(np.float32),
                np.vstack(all_f).astype(np.uint16), np.vstack(all_c).astype(np.uint8))

    # Pillar 2D: Dedicated True 3D Afro & Coily Ringlet Sculptor (Pablo full afro + Cisse/238282 coily fade!)
    if is_curly:
        cv_l, cn_l, ct_l, cuv_l, cf_l, cc_l = _synthesize_curly_afro_sheets(
            G, sv, sn, head_c, head_r, tiers, rng, is_fade=is_fade, meta=meta
        )
        for vv, nn, tt, uuv, ff, cc in zip(cv_l, cn_l, ct_l, cuv_l, cf_l, cc_l):
            add(vv, nn, tt, uuv, ff, cc)
        return (np.vstack(all_v).astype(np.float32), np.vstack(all_n).astype(np.float32),
                np.vstack(all_t).astype(np.float32), np.vstack(all_uv).astype(np.float32),
                np.vstack(all_f).astype(np.uint16), np.vstack(all_c).astype(np.uint8))

    P_grid, N_grid, valid = build_scalp_grid(sv, sn, head_c, grid=GRID)
    h_p90_act = float(np.percentile(hou_map[active], 90)) if active.any() else 0.014
    is_shaggy_med = (not is_fade) and (h_p90_act >= 0.017)

    # Determine adaptive Konami sheet count directly from GroomField3D's sheet widths!
    med_sw_m = float(np.median(sw_map[occ_map > 0.40]) * head_r) if (occ_map > 0.40).any() else 0.038
    med_sw_m = float(np.clip(med_sw_m, 0.018, 0.078))

    def sample_uv_rings(min_occ, min_h, n_target, n_rings=8, max_rho=0.47):
        """Stratified concentric ring root sampler directly in canonical 32x32 Lambert UV disk."""
        ys, xs = np.nonzero(valid & (occ_map >= min_occ) & (hou_map >= min_h))
        if not len(ys):
            return []
        us = (xs + 0.5) / GRID
        vs_u = (ys + 0.5) / GRID
        rhos = np.hypot(us - 0.5, vs_u - 0.5)
        keep_r = rhos <= max_rho
        if not keep_r.any():
            return []
        us, vs_u, rhos = us[keep_r], vs_u[keep_r], rhos[keep_r]
        angs = np.arctan2(vs_u - 0.5, us - 0.5)
        r_edges = np.linspace(float(rhos.min()), float(rhos.max()) + 1e-5, n_rings + 1)
        counts = np.array([int(((rhos >= r_edges[r]) & (rhos < r_edges[r + 1])).sum()) for r in range(n_rings)])
        tot = max(int(counts.sum()), 1)
        pts_uv = []
        for r in range(n_rings):
            in_r = np.nonzero((rhos >= r_edges[r]) & (rhos < r_edges[r + 1]))[0]
            if not len(in_r):
                continue
            k_r = max(1, int(round(n_target * len(in_r) / float(tot))))
            a_r = angs[in_r]
            a_min, a_max = float(a_r.min()), float(a_r.max())
            # Full-circle seamless sampling (prevents vertical +-pi parting split on center back!)
            if (a_max - a_min) > 4.2:
                a_min = -np.pi
                span = 2.0 * np.pi
            else:
                span = max(a_max - a_min, 0.35)
            step = span / float(k_r)
            stagger = float(rng.uniform(0.0, step))
            for j in range(k_r):
                ta = a_min + (j + 0.5) * step + stagger + float(rng.uniform(-0.15, 0.15)) * step
                da = np.abs(np.arctan2(np.sin(a_r - ta), np.cos(a_r - ta)))
                bi = int(np.argmin(da))
                if da[bi] <= max(step * 0.85, 0.25):
                    idx_cell = in_r[bi]
                    ju = float(np.clip(us[idx_cell] + rng.uniform(-0.32, 0.32) / GRID, 0.02, 0.98))
                    jv = float(np.clip(vs_u[idx_cell] + rng.uniform(-0.32, 0.32) / GRID, 0.02, 0.98))
                    pts_uv.append((ju, jv))
        return pts_uv

    def eval_ctrl(ju, jv, lift_extra=0.0, envelope_target=0.0):
        u_a = np.array([ju], np.float64)
        v_a = np.array([jv], np.float64)
        R = sample_grid_bilinear(P_grid, u_a, v_a)[0]
        Rn = sample_grid_bilinear(N_grid, u_a, v_a)[0]
        Rn /= np.linalg.norm(Rn) + 1e-12
        g_v = sample_grid_bilinear(G, u_a, v_a)[0]
        h_in_v = float(g_v[1])
        h_out_v = float(g_v[2])
        rho_pt = float(np.hypot(ju - 0.5, jv - 0.5))
        az_deg_pt = float(np.degrees(abs(np.arctan2(ju - 0.5, jv - 0.5))))
        # Graduated Barber Fade / Taper Melt: smoothly blends 3D cards flush into the SOLID part of the 512x512 haircap!
        # Guarantees ZERO floating opaque card crescents in the semi-transparent fade/nape band!
        is_side_back = float(np.clip((az_deg_pt - 52.0) / 26.0, 0.0, 1.0))
        ear_a_pt = float(np.exp(-0.5 * ((az_deg_pt - 102.0) / 21.0) ** 2))
        if is_fade and (not is_dreads):
            # Melt height & radial protrusion smoothly from rho=0.20 -> solid-cap rim (0.305 - 0.034*ear_a)!
            r_solid_rim = 0.305 - 0.034 * ear_a_pt
            melt_raw = float(hairgen._smoothstep(r_solid_rim, 0.205, rho_pt))
            melt_f = (1.0 - is_side_back) + is_side_back * (0.12 + 0.88 * melt_raw)
        elif is_shaggy_med:
            # Medium shaggy hair (16497807): taper smoothly INWARD hugging the nape (0.29 -> 0.425) -> NO boxy bob shelf!
            r_solid_rim = 0.425 - 0.056 * ear_a_pt
            melt_raw = float(hairgen._smoothstep(r_solid_rim, 0.285, rho_pt))
            melt_f = (1.0 - is_side_back) + is_side_back * (0.16 + 0.84 * melt_raw)
        else:
            # Classic neat short cut (Syahrul): natural rounded volume + gentle melt into smooth nape!
            r_solid_rim = 0.372 - 0.054 * ear_a_pt
            melt_raw = float(hairgen._smoothstep(r_solid_rim, 0.285, rho_pt))
            melt_f = (1.0 - is_side_back) + is_side_back * (0.24 + 0.76 * melt_raw)

        h_out_eff = h_out_v * melt_f
        h_in_eff = h_in_v * melt_f
        eff_lift = min(lift_extra, max(0.0004, h_out_eff * 0.35)) * melt_f
        rlift = float(g_v[24]) * head_r * melt_f + eff_lift
        disp = g_v[3:21].reshape(N_CTRL, 3) * head_r
        if melt_f < 0.98:
            rad_c = (disp @ Rn)[:, None] * Rn[None]
            tang_c = disp - rad_c
            down_t = np.array([0.0, -1.0, 0.0]) - Rn * (-Rn[1])
            dn = float(np.linalg.norm(down_t))
            down_t = (down_t / dn) if dn > 1e-4 else np.array([0.0, -1.0, 0.0])
            t_scale = 0.35 + 0.65 * melt_f
            t_lens = np.linalg.norm(tang_c, axis=1, keepdims=True)
            down_blend = (1.0 - melt_f) * 0.55 * is_side_back
            tang_new = tang_c * (1.0 - down_blend) + down_t[None] * (t_lens * down_blend)
            disp = tang_new * t_scale + rad_c * (melt_f * 0.70)

        # Root at R + rlift*Rn; subsequent 6 control points follow GroomField3D's exact 3D curve!
        ctrl = np.empty((N_CTRL + 1, 3), np.float64)
        ctrl[0] = R + Rn * max(rlift, 0.0008)
        for k in range(N_CTRL):
            s = (k + 1) / float(N_CTRL)
            ctrl[k + 1] = R + disp[k] + Rn * (eff_lift * (0.4 + 0.6 * s))
        # Clamp side/back card tips strictly inside the solid opaque haircap rim so NO opaque card tip
        # ever protrudes into the translucent skin-fade or feathered nape zone!
        if is_side_back > 0.35:
            u_ck, v_ck, _ = xyz_to_scalp_uv(ctrl, head_c)
            rho_ck = np.hypot(u_ck - 0.5, v_ck - 0.5)
            az_ck = np.degrees(np.abs(np.arctan2(u_ck - 0.5, v_ck - 0.5)))
            ear_ck = np.exp(-0.5 * ((az_ck - 102.0) / 21.0) ** 2)
            rim_ck = (0.312 - 0.036 * ear_ck) if is_fade else ((0.425 - 0.058 * ear_ck) if is_shaggy_med else (0.378 - 0.056 * ear_ck))
            over = (rho_ck > rim_ck) & (az_ck > 56.0)
            if over.any():
                for k in range(1, N_CTRL + 1):
                    if over[k]:
                        fac = float(np.clip((rim_ck[k] - rho_ck[0]) / max(rho_ck[k] - rho_ck[0], 1e-4), 0.15, 0.95))
                        ctrl[k] = ctrl[0] + (ctrl[k] - ctrl[0]) * fac
        # Radial volume envelope lofting (critical for curly afros like 34102 where opposite curls
        # average out in 32x32 curve field — restores exact Konami 3D silhouette thickness `h_outer`!)
        if envelope_target > 0.0 and h_out_eff > 0.008 and melt_f > 0.55:
            q_c = hairgen._nearest(ctrl, sv)
            h_cur = ((ctrl - sv[q_c]) * sn[q_c]).sum(1)
            u_c, v_c, ok_c = xyz_to_scalp_uv(ctrl, head_c)
            ho_c = np.where(ok_c, sample_grid_bilinear(G[:, :, 2], u_c, v_c), h_out_v) * melt_f
            hi_c = np.where(ok_c, sample_grid_bilinear(G[:, :, 1], u_c, v_c), h_in_v) * melt_f
            s_arr = np.linspace(0.0, 1.0, N_CTRL + 1)
            h_want = hi_c * (1.0 - 0.55 * s_arr) + (ho_c * envelope_target) * (0.35 + 0.65 * np.sin(np.minimum(s_arr * 1.15, 1.0) * np.pi * 0.5))
            loft = np.maximum(h_want - h_cur, 0.0)
            ctrl = ctrl + sn[q_c] * loft[:, None]
        sw_m = float(np.clip(g_v[21] * head_r * (0.65 + 0.35 * melt_f), 0.012, 0.088))
        curl_v = float(g_v[22]) * melt_f
        wisp_v = float(g_v[23])
        return ctrl, sw_m, curl_v, wisp_v

    if is_dreads:
        # Sleek volumetric 3D braided/dreadlock ropes following GroomField3D's exact 3D curves!
        # Adaptive radius: slightly fuller (3.6-5.2 mm) for chin/shoulder-length dreads, sleek (2.8-4.4 mm) for short braids
        tip_p85 = float(np.percentile(np.linalg.norm(G[:, :, 18:21], axis=-1)[occ_map > 0.35] * head_r, 85)) if (occ_map > 0.35).any() else 0.05
        is_long_dreads = tip_p85 > 0.085
        roots = sample_uv_rings(min_occ=0.42, min_h=0.005, n_target=(132 if is_long_dreads else 115), n_rings=8)
        for ju, jv in roots:
            ctrl, sw_m, _curl, _wisp = eval_ctrl(ju, jv, lift_extra=0.0008)
            clen = float(np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum())
            if clen < 0.018:
                continue
            rad = float(np.clip(sw_m * (0.32 if is_long_dreads else 0.28),
                                0.0036 if is_long_dreads else 0.0028,
                                0.0052 if is_long_dreads else 0.0046))
            col_s = tiers['all'][int(rng.integers(len(tiers['all'])))]
            add(*_build_konami_dread_rope(ctrl, rad, col_s, head_c, sv, sn, n_len=(13 if is_long_dreads else 11)))
    else:
        # Konami adaptive sheet budget: wide 60mm sheets -> ~75 L1 + 45 L2; narrow 24mm -> ~145 L1 + 85 L2!
        area_scale = float(np.clip(0.038 / med_sw_m, 0.55, 1.45))
        if is_curly:
            # Curly/Afro needs rich multi-layer interlocking ringlet cloud reaching full h_outer (34102)!
            n_l1 = int(round(100 * max(area_scale, 0.85)))
            n_l2 = int(round(90 * max(area_scale, 0.85)))
        else:
            n_l1 = int(round(105 * area_scale))
            n_l2 = int(round(62 * area_scale))
        n_cols_l1 = 5 if med_sw_m >= 0.032 else 4
        n_len_sh = 11 if float(np.percentile(np.linalg.norm(G[:, :, 18:21], axis=-1)[active], 85) if active.any() else 0.5) > 1.1 else 8
        min_h_l1 = 0.0056 if is_fade else 0.0018
        min_h_l2 = 0.0072 if is_fade else 0.0024
        fade_max_rho_l1 = 0.298 if is_fade else (0.415 if is_shaggy_med else 0.362)
        fade_max_rho_l2 = 0.276 if is_fade else (0.395 if is_shaggy_med else 0.345)

        # Layer 1: Wide sculpted Konami macro-sheets rooted STRICTLY inside the solid opaque haircap dome!
        # Zero opaque cards spawn in the semi-transparent fade/nape band -> 100% silky Konami 142619 fade!
        r1_uv = sample_uv_rings(min_occ=(0.48 if is_fade else 0.36), min_h=min_h_l1, n_target=n_l1,
                                n_rings=9, max_rho=fade_max_rho_l1)
        for ju, jv in r1_uv:
            ctrl, sw_m, curl_v, wisp_v = eval_ctrl(
                ju, jv, lift_extra=0.0005,
                envelope_target=(0.86 if is_curly else 0.72)
            )
            clen = float(np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum())
            if clen < 0.007:
                continue
            pool = tiers['clumps']
            col_s = pool[int(rng.integers(len(pool)))]
            add(*_build_konami_macro_sheet(
                ctrl, sw_m * (1.22 if is_curly else 1.10), col_s, head_c, sv, sn,
                n_cols=n_cols_l1, n_len=n_len_sh,
                curl_amp=max(curl_v, 0.65) if is_curly else 0.0,
                rng=rng, is_outer=False, swirl_phase=float(rng.uniform(0, 2 * np.pi))
            ))

        # Layer 2: Sculpted outer silhouette locks & fine Konami flyaways (strictly upper dome on fades!)
        r2_uv = sample_uv_rings(min_occ=(0.52 if is_fade else 0.48), min_h=min_h_l2, n_target=n_l2,
                                n_rings=7, max_rho=fade_max_rho_l2)
        for ju, jv in r2_uv:
            ctrl, sw_m, curl_v, wisp_v = eval_ctrl(
                ju, jv, lift_extra=0.0024,
                envelope_target=(1.04 if is_curly else 0.94)
            )
            clen = float(np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum())
            if clen < 0.007:
                continue
            pool = (tiers['wisps'] if rng.random() < 0.60 else tiers['clumps']) if is_curly else (tiers['wisps'] if (wisp_v > 0.45 or rng.random() < 0.55) else tiers['clumps'])
            col_s = pool[int(rng.integers(len(pool)))]
            add(*_build_konami_macro_sheet(
                ctrl, sw_m * (1.05 if is_curly else 0.78), col_s, head_c, sv, sn,
                n_cols=(4 if is_curly else 3), n_len=n_len_sh,
                curl_amp=max(curl_v * 1.15, 0.85) if is_curly else 0.0,
                rng=rng, is_outer=True, swirl_phase=float(rng.uniform(0, 2 * np.pi))
            ))

    if not all_v:
        return None
    return (np.vstack(all_v).astype(np.float32), np.vstack(all_n).astype(np.float32),
            np.vstack(all_t).astype(np.float32), np.vstack(all_uv).astype(np.float32),
            np.vstack(all_f).astype(np.uint16), np.vstack(all_c).astype(np.uint8))


def write_groom_to_face(out_dir, G, style, atlas_dir, recolor_opts=None, two_tone=None, seed=0):
    """Write a synthesized Konami PES-native FMDL hair from `GroomField3D` into `out_dir/#Win/face.fpk`
    + synchronized atlas & tangent-space normal map. Preserves any 3D beard meshes untouched."""
    fpk_path = Path(out_dir) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v0, t0, _n0, cap0 = hairgen.scalp(face, hair_m)
    head_c, head_r, top_y = head_frame(v0)
    sv, st, sn, _sc = hairgen._subdivide_scalp(v0, t0, cap0, min_y=top_y - 0.30)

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
        return 0

    tex_stem = Path(target_m['textures'].get('Base_Tex_SRGB', 'hair_parts_bsm_alp.dds')).stem
    is_dreads = float(style[1]) > 0.5
    _, tiers, two_tone_baked = prepare_konami_atlas(
        out_dir, tex_stem, atlas_dir, is_dreads=is_dreads, two_tone=two_tone
    )
    if tiers is None:
        return 0

    geom = synthesize_groom_fmdl(G, style, sv, st, sn, head_c, head_r, tiers, seed=seed, two_tone=two_tone_baked)
    # Collapse all non-target hair/shell meshes (keeping 3D beards intact)
    for m in hair_m.meshes:
        if m['index'] == target_m['index'] and geom is not None:
            continue
        if m['material'].startswith(('fox_hair', 'fox_head_shell')):
            tex_m = m['textures'].get('Base_Tex_SRGB', '').lower()
            if any(k in tex_m for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
                continue
            f_m = np.array(hair_m.faces(m), dtype=np.int64)
            f_m[:] = f_m[:, :1]
            hair_m.set_faces(m, f_m)

    if geom is None:
        fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
        return 0

    pos, nrm, tan, uv, tris, cols = geom
    new_hair = replace_mesh_geometry(bytes(hair_m.data), target_m['index'], pos, nrm, tan, uv, tris, colors=cols)
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': new_hair}))

    # Apply hair recolor if requested (unless two-tone already baked)
    if recolor_opts and not two_tone_baked:
        import texproj
        ft_p = Path(out_dir) / 'sourceimages' / '#windx11' / f'{tex_stem}.ftex'
        raw_ft = ft_p.read_bytes()
        im = np.asarray(ftex.to_image(raw_ft).convert('RGBA'))
        p_opts = texproj.part_opts(texproj.options(recolor_opts), 'hair')
        rgb_f = im[..., :3].astype(np.float32) / 255.0
        rgb2 = np.clip(texproj.hair_color(rgb_f, p_opts) * 255.0, 0, 255).astype(np.uint8)
        im2 = np.dstack([rgb2, im[..., 3]])
        ft_p.write_bytes(ftex.write_like(raw_ft, Image.fromarray(im2), convert=True))
    return len(tris)


# ---------------------------------------------------------------------------
# 5. Domain-Invariant Photo Feature Extractor (Shared by Training & Inference!)
# ---------------------------------------------------------------------------

MAP_SIZE = 64
_dino_sess = None
_depth_sess = None
_depth_prov = None


def _get_dino_session():
    global _dino_sess
    if _dino_sess is None:
        import os
        import onnxruntime as ort
        p = Path(__file__).with_name('models') / 'dinov2_small_q.onnx'
        so = ort.SessionOptions()
        nt = int(os.environ.get('PESHAIR_ORT_THREADS', '0') or '0')
        if nt > 0:
            so.intra_op_num_threads = nt
            so.inter_op_num_threads = 1
        # CPU on purpose: fast (~40ms) and int8 quantized DINOv2 can fail on DirectML
        _dino_sess = ort.InferenceSession(str(p), sess_options=so, providers=['CPUExecutionProvider'])
    return _dino_sess


def _get_depth_session(use_dml=False):
    global _depth_sess, _depth_prov
    want = 'dml' if use_dml else 'cpu'
    if _depth_sess is None or _depth_prov != want:
        import onnxruntime as ort
        p = Path(__file__).with_name('models') / 'depth' / 'model.onnx'
        provs = ['DmlExecutionProvider', 'CPUExecutionProvider'] if use_dml else ['CPUExecutionProvider']
        _depth_sess = ort.InferenceSession(str(p), providers=provs)
        _depth_prov = want
    return _depth_sess


def canonical_square_affine(lm, size=MAP_SIZE):
    """2x3 affine mapping image pixels -> exact 1:1 square `size x size` canonical head frame
    centered symmetrically on nose/eyes (`x_canon in [-16, 112], y_canon in [0, 128]`),
    so horizontal flip `[:, ::-1]` is mathematically exact with 0 px shift!"""
    import hairmatch
    A = hairmatch.to_canonical(lm).astype(np.float64)
    scale = float(size) / 128.0
    A_sq = A * scale
    A_sq[0, 2] += 16.0 * scale
    return A_sq


def _segment_hair_and_face(rgb):
    """Run MediaPipe selfie_multiclass_256x256 ONCE and return `(hair_prob, face_skin_prob)`."""
    import hairmatch
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if hairmatch._seg is None:
        hairmatch._seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(hairmatch.MODEL)), output_confidence_masks=True))
    res = hairmatch._seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[:, :, :3])))
    h, w = rgb.shape[:2]
    hair_m = res.confidence_masks[hairmatch.HAIR_CLASS].numpy_view().reshape(h, w).astype(np.float32)
    face_m = res.confidence_masks[3].numpy_view().reshape(h, w).astype(np.float32)
    return hair_m, face_m


def _structure_tensor_maps(gray_u8, hair_m):
    """Multi-scale lighting-invariant strand orientation & coherence maps (`cos2, sin2, coh`).
    Doubled angle `(cos 2*theta, sin 2*theta)` has zero 0/180 wrap discontinuity."""
    g = gray_u8.astype(np.float32) / 255.0
    # Contrast-normalize locally so black hair strands have crisp gradients like brown/blonde hair
    blur_bg = cv2.GaussianBlur(g, (0, 0), 3.0)
    hp = g - blur_bg
    jxx = np.zeros_like(g)
    jxy = np.zeros_like(g)
    jyy = np.zeros_like(g)
    for sig_d, sig_i, w_s in ((0.8, 2.0, 0.55), (1.6, 3.2, 0.45)):
        gs = cv2.GaussianBlur(hp, (0, 0), sig_d)
        gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
        # Strand tangent is perpendicular to image intensity gradient: t = (-gy, gx)
        tx, ty = -gy, gx
        jxx += w_s * cv2.GaussianBlur(tx * tx, (0, 0), sig_i)
        jxy += w_s * cv2.GaussianBlur(tx * ty, (0, 0), sig_i)
        jyy += w_s * cv2.GaussianBlur(ty * ty, (0, 0), sig_i)
    tr = jxx + jyy + 1e-6
    diff = jxx - jyy
    rad = np.sqrt(diff * diff + 4.0 * jxy * jxy + 1e-12)
    coh = np.clip(rad / tr, 0.0, 1.0)
    # cos(2*theta) = diff / rad, sin(2*theta) = 2*jxy / rad
    cos2 = (diff / rad) * coh * hair_m
    sin2 = (2.0 * jxy / rad) * coh * hair_m
    coh_m = coh * hair_m
    return cos2.astype(np.float32), sin2.astype(np.float32), coh_m.astype(np.float32)


def _depth_crop_box(rgb, lm):
    """Square Depth Anything V2 crop covering full head + afro + long hair + chin."""
    x0, y0 = lm[:, :2].min(0)
    x1, y1 = lm[:, :2].max(0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1) - 0.14 * (y1 - y0)
    r = max(x1 - x0, y1 - y0) * 0.92
    box = np.array([cx - r, cy - r, cx + r, cy + r]).round().astype(int)
    h, w = rgb.shape[:2]
    pad = max(0, -box[0], -box[1], box[2] - w, box[3] - h)
    img = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else rgb
    crop = img[box[1] + pad:box[3] + pad, box[0] + pad:box[2] + pad]
    x = cv2.resize(crop, (518, 518), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return x.transpose(2, 0, 1).astype(np.float32), box


def compute_rel_depth_map(depth_518, box, lm, hair_m_64, face_m_64, size=MAP_SIZE):
    """Warp 518x518 Depth Anything V2 output into canonical `size x size` square and normalize
    relative to the face skin depth -> lighting/camera-invariant `[-1, +1]` hair relief map!"""
    A_sq = canonical_square_affine(lm, size=size)
    # Map canonical square pixel -> original image pixel -> depth_518 pixel
    A_3 = np.vstack([A_sq, [0.0, 0.0, 1.0]])
    A_inv = np.linalg.inv(A_3)[:2]
    # depth_518 coords = (img_xy - box[:2]) * (518 / box_w)
    sc = 518.0 / max(float(box[2] - box[0]), 1.0)
    M = A_inv.copy()
    M[:, :2] *= sc
    M[0, 2] = (A_inv[0, 2] - box[0]) * sc
    M[1, 2] = (A_inv[1, 2] - box[1]) * sc
    d_64 = cv2.warpAffine(depth_518.astype(np.float32), M, (size, size),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    face_sel = face_m_64 > 0.55
    if int(face_sel.sum()) >= 20:
        med_f = float(np.median(d_64[face_sel]))
        std_f = max(float(np.std(d_64[face_sel])), 0.08 * abs(med_f) + 1e-3)
    else:
        med_f = float(np.median(d_64))
        std_f = max(float(np.std(d_64)), 1e-3)
    rel = np.tanh((d_64 - med_f) / (2.2 * std_f)) * hair_m_64
    return rel.astype(np.float32)


def extract_photo_inputs(rgb, lm, use_dml=False, include_flip=False, skip_depth=False):
    """Extract canonical domain-invariant inputs for PES-HairNet from ANY portrait photo or PES render:
      - `dino`: `(768,)` L2-normalized DINOv2-Small feature on canonical masked hair crop
      - `maps`: `(64, 64, 6)` float32 `[hair_mask, face_skin, orient_cos2, orient_sin2, orient_coh, rel_depth]`
      - optionally `dino_flip` `(768,)` for exact horizontal-mirror training augmentation
      - optionally `depth_in = (x_3x518x518, box)` when `skip_depth=True` (for batched GPU extraction!)."""
    import hairmatch
    hair_raw, face_raw = _segment_hair_and_face(rgb)

    # 1. Canonical 128x128 square maps for crisp high-res structure tensor -> downsample to 64x64
    A_128 = canonical_square_affine(lm, size=128)
    rgb_128 = cv2.warpAffine(rgb, A_128, (128, 128), flags=cv2.INTER_AREA, borderValue=(128, 128, 128))
    hair_128 = cv2.warpAffine(hair_raw, A_128, (128, 128), flags=cv2.INTER_LINEAR, borderValue=0.0)
    face_128 = cv2.warpAffine(face_raw, A_128, (128, 128), flags=cv2.INTER_LINEAR, borderValue=0.0)
    gray_128 = cv2.cvtColor(rgb_128, cv2.COLOR_RGB2GRAY)
    c2_128, s2_128, coh_128 = _structure_tensor_maps(gray_128, hair_128)

    maps = np.empty((MAP_SIZE, MAP_SIZE, 6), np.float32)
    maps[:, :, 0] = cv2.resize(hair_128, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA)
    maps[:, :, 1] = cv2.resize(face_128, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA)
    maps[:, :, 2] = cv2.resize(c2_128, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA)
    maps[:, :, 3] = cv2.resize(s2_128, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA)
    maps[:, :, 4] = cv2.resize(coh_128, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA)
    maps[:, :, 5] = 0.0

    # 2. DINOv2-Small on canonical 224x224 hair-only crop (reuses hair_raw — zero duplicate segmentation!)
    A_k3 = hairmatch.to_canonical(lm) * 3.0
    w3, h3 = hairmatch.W * 3, hairmatch.H * 3
    img3 = cv2.warpAffine(rgb, A_k3, (w3, h3), flags=cv2.INTER_AREA, borderValue=(128, 128, 128))
    m3 = cv2.GaussianBlur(cv2.warpAffine(hair_raw, A_k3, (w3, h3)), (0, 0), 1.5)[..., None]
    sq = np.full((h3, h3, 3), 128.0, np.float32)
    sq[:, (h3 - w3) // 2:(h3 - w3) // 2 + w3] = img3 * m3 + 128.0 * (1.0 - m3)
    crop224 = cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    x0 = ((crop224 / 255.0 - mean) / std).transpose(2, 0, 1)
    sess_d = _get_dino_session()
    if include_flip:
        x1 = ((crop224[:, ::-1] / 255.0 - mean) / std).transpose(2, 0, 1)
        xb = np.stack([x0, x1], axis=0).astype(np.float32)
        out_d = sess_d.run(None, {'pixel_values': xb})[0]
        e0 = np.concatenate([out_d[0, 0], out_d[0, 1:].mean(0)])
        e1 = np.concatenate([out_d[1, 0], out_d[1, 1:].mean(0)])
        dino = (e0 / (np.linalg.norm(e0) + 1e-8)).astype(np.float32)
        dino_flip = (e1 / (np.linalg.norm(e1) + 1e-8)).astype(np.float32)
    else:
        out_d = sess_d.run(None, {'pixel_values': x0[None].astype(np.float32)})[0]
        e0 = np.concatenate([out_d[0, 0], out_d[0, 1:].mean(0)])
        dino = (e0 / (np.linalg.norm(e0) + 1e-8)).astype(np.float32)
        dino_flip = None

    # 3. Relative Depth Anything V2 Small (channel 5)
    depth_in = _depth_crop_box(rgb, lm)
    if not skip_depth:
        sess_z = _get_depth_session(use_dml=use_dml)
        d518 = sess_z.run(None, {'pixel_values': depth_in[0][None]})[0][0]
        maps[:, :, 5] = compute_rel_depth_map(d518, depth_in[1], lm, maps[:, :, 0], maps[:, :, 1], size=MAP_SIZE)

    return {'dino': dino, 'dino_flip': dino_flip, 'maps': maps, 'depth_in': depth_in}
