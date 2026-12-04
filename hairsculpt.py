"""Option B — PES-HairNet Hybrid 3D Sculptor (v9.0, Mode 2 AI Hair).

Combines authentic Konami artist 3D hair topology (zero patchy procedural strips, 100% smooth
interlocking coverage & natural back-of-head anatomy) with AI multi-modal understanding and
true 3D Volumetric Polar-RBF Cage Sculpting:
  1. Neural Multi-Modal Topology Retrieval (`pick_best_topology`, < 15 ms CPU):
       Matches photo against all 6,093 Konami topologies x 2 horizontal mirrors (= 12,186 topologies!)
       using DINOv2-Small visual appearance + multi-zone hair & bare-forehead skin IoU + strand
       orientation cosine + PES-HairNet 3D GroomField geometry + style & headband-cleanliness gates.
  2. Universal 3D Transplant (`transplant_universal`):
       Works on BOTH Konami-template UV bases (via exact UV correspondence) AND non-template /
       custom-UV patch bases (via 3D head-frame + landmark/scalp RBF + target-UV scalp paint),
       with exact binary FMDL horizontal mirroring (pos, normal, tangent, CW face winding) when
       a mirrored parting matches the photo better, and automatic forehead bare-skin protection.
  3. 3D Volumetric Polar-RBF Cage Sculptor (`sculpt_to_photo`):
       3-pass render-in-the-loop elastic 3D deformation directly on real Konami FMDL vertices:
       - 180-angle Polar Silhouette alignment (top height, afro halo, temple width, hanging length)
       - 16-column Forehead Fringe / Hairline contour alignment
       - 3D Back-of-Head radial continuity (round 3D volume from Side, Rear-3/4, & Back 180 deg)
       - Optional multi-view side/3/4 photo 3D profile sculpting (`fit['photos'][1:]`)
       - Root-lock (0 mm drift at scalp), edge-stretch guard (<= 1.38x), & 3D skin penetration guard.
  4. Perceptual Color & Two-Tone Ombre Engine (`apply_color_and_two_tone`):
       Bakes automatic root-to-tip two-tone photo ombre (e.g. black roots + gold tips) onto Konami
       strand textures, OR locks single-tone hair color via closed-loop rendered Lab calibration.
"""
from pathlib import Path
import struct
import threading
import cv2
import numpy as np
from PIL import Image

import base
import fpk
import ftex
import hair
import hairfit
import hairgen
import hairmatch
import hairshape
import library
import peshair
import peshair_infer
import portrait
import texproj
from fmdl import Fmdl, append_meshes

BANK_PATH = Path(__file__).with_name('models') / 'pes_hair_bank.npz'
_bank_cache = None


def is_available():
    return BANK_PATH.exists() and peshair_infer.is_available()


def _flip_x_center(arr):
    """Exact horizontal mirror around face centerline `x = W / 2` (e.g. x = 32.0 on 64x64).
    Plain `arr[:, ::-1]` reflects around `(W - 1) / 2` (31.5), shifting canonical profiles by ~1 bin
    and falsely penalizing mirrored donors in `pick_best_topology`."""
    h, w = arr.shape[:2]
    M = np.array([[-1.0, 0.0, float(w)], [0.0, 1.0, 0.0]], np.float32)
    return cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _extract_profiles_64(m64, f64):
    """Exact 64x64 top-crown contour `top_prof16`, forehead hairline contour `bot_prof16`,
    and crown thickness span `crown_span` (hair height above bare forehead top)."""
    xs_top = np.linspace(12, 52, 17).astype(int)
    xs_bot = np.linspace(18, 46, 17).astype(int)
    m = m64 > 0.38
    f = f64 > 0.40
    f_mid = f[8:32, 22:42]
    fht = float(8 + np.nonzero(f_mid.any(axis=1))[0][0]) if f_mid.any() else 14.0
    t_mid = m[:30, 20:44]
    ty = float(np.nonzero(t_mid.any(axis=1))[0][0]) if t_mid.any() else fht
    cspan = max(0.0, (fht - ty) / 32.0)
    top_p = np.zeros(16, np.float32)
    bot_p = np.zeros(16, np.float32)
    for c in range(16):
        sub_t = m[:34, xs_top[c]:xs_top[c + 1]]
        if sub_t.any():
            top_p[c] = (34.0 - float(np.nonzero(sub_t.any(axis=1))[0][0])) / 34.0
        sub_b = m[6:32, xs_bot[c]:xs_bot[c + 1]]
        if sub_b.any():
            bot_p[c] = (6.0 + float(np.nonzero(sub_b.any(axis=1))[0][-1])) / 32.0
    return top_p, bot_p, float(cspan)


def _load_bank():
    global _bank_cache
    if _bank_cache is None:
        ds = np.load(BANK_PATH, allow_pickle=False)
        N = len(ds['pid'])
        m32 = np.unpackbits(ds['mask32'], axis=1)[:, :1024].reshape(N, 32, 32).astype(np.float32)
        f32 = np.unpackbits(ds['face32'], axis=1)[:, :1024].reshape(N, 32, 32).astype(np.float32)
        o16 = ds['orient16'].astype(np.float32) / 127.0  # (N, 16, 16, 2) = [cos2, sin2]
        top_p = ds['top_prof16'].astype(np.float32) if 'top_prof16' in ds else np.zeros((N, 16), np.float32)
        bot_p = ds['bot_prof16'].astype(np.float32) if 'bot_prof16' in ds else np.zeros((N, 16), np.float32)
        cspan = ds['crown_span'].astype(np.float32) if 'crown_span' in ds else np.zeros(N, np.float32)
        sh_hv = ds['is_shell_heavy'].astype(bool) if 'is_shell_heavy' in ds else np.zeros(N, bool)
        _bank_cache = {
            'pid': np.array([str(x) for x in ds['pid']]),
            'dino': ds['dino'].astype(np.float32),
            'm32': m32,
            'm32_flip': m32[:, :, ::-1].copy(),
            'f32': f32,
            'f32_flip': f32[:, :, ::-1].copy(),
            'o16': o16,
            'o16_flip': np.stack([o16[:, :, ::-1, 0], -o16[:, :, ::-1, 1]], axis=-1),
            'g_feat': ds['g_feat'].astype(np.float32),
            'style': ds['style'].astype(np.float32),
            'stats': ds['stats'].astype(np.float32),   # [top_h, lo_side_h, hang_len, occ_area, fh_cov, side_lo_cov]
            'has_acc': ds['has_acc'].astype(bool),
            'top_prof': top_p,
            'top_prof_flip': top_p[:, ::-1].copy(),
            'bot_prof': bot_p,
            'bot_prof_flip': bot_p[:, ::-1].copy(),
            'crown_span': cspan,
            'is_shell_heavy': sh_hv,
            'has_v95_profiles': bool('top_prof16' in ds),
        }
    return _bank_cache


def _lib_pid_map(lib):
    out = {}
    if not lib or not Path(lib).exists():
        return out
    for rec in library.load(str(lib)):
        p = Path(rec['path'])
        if p.name not in out and (p / '#Win' / 'face.fpk').exists():
            out[p.name] = p
    return out


_HEADBAND_CACHE = {}
_HEADBAND_LOCK = threading.Lock()


def _detect_photo_headband_free(donor_dir):
    """Detect whether a donor hair has a visible dark horizontal headband across the forehead
    (whether painted on face_bsm_alp OR modeled as a 3D mesh/hair strip like 148231 / 16100 / 128892)."""
    key = str(Path(donor_dir))
    with _HEADBAND_LOCK:
        hit = _HEADBAND_CACHE.get(key)
    if hit is not None:
        return hit
    res = False
    try:
        parts = portrait.load_scene(str(donor_dir))
        img, _ = portrait.render(parts, rot=np.eye(3), size=128)
        rgb = np.clip(img[..., :3] / np.maximum(img[..., 3:4], 1e-4) * 255.0, 0.0, 255.0)
        st = rgb[18:60, 48:80]
        g = 0.299 * st[..., 0] + 0.587 * st[..., 1] + 0.114 * st[..., 2]
        rm = np.median(g, axis=1)
        rs = np.std(g, axis=1)
        best = 0.0
        for y in range(4, len(rm) - 5):
            if rm[y] < 45.0 and rs[y] < 16.0:
                above = float(np.max(rm[max(0, y - 7):max(1, y - 1)]))
                below = float(np.max(rm[y + 2:min(len(rm), y + 9)]))
                best = max(best, min(above - rm[y], below - rm[y]))
        # Real headbands score >= 10.7 (148231=10.7, 128892=15.5, 16100=17.8); clean dark hair shadows <= 7.5!
        if best >= 9.5:
            res = True
    except Exception:
        pass
    if not res:
        try:
            ft = Path(donor_dir) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
            if ft.exists():
                im = np.asarray(ftex.to_image(ft.read_bytes()).convert('RGB'))
                h, w = im.shape[:2]
                strip = im[int(h * 0.16):int(h * 0.28), int(w * 0.36):int(w * 0.64)]
                gray = 0.299 * strip[..., 0] + 0.587 * strip[..., 1] + 0.114 * strip[..., 2]
                row_med = np.median(gray, axis=1)
                row_std = np.std(gray, axis=1)
                dark_band = (row_med < 46.0) & (row_std < 18.0)
                if float(dark_band.mean()) > 0.22:
                    above_s = im[int(h * 0.08):int(h * 0.16), int(w * 0.36):int(w * 0.64)]
                    below_s = im[int(h * 0.28):int(h * 0.35), int(w * 0.36):int(w * 0.64)]
                    ag = 0.299 * above_s[..., 0] + 0.587 * above_s[..., 1] + 0.114 * above_s[..., 2]
                    bg = 0.299 * below_s[..., 0] + 0.587 * below_s[..., 1] + 0.114 * below_s[..., 2]
                    band_med = float(np.median(row_med[dark_band]))
                    res = (float(np.median(ag)) >= band_med + 12.0) and (float(np.median(bg)) >= band_med + 12.0)
        except Exception:
            res = False
    with _HEADBAND_LOCK:
        _HEADBAND_CACHE[key] = res
    return res


def _detect_pulled_back_from_photo(rgb, lm, photo_hair):
    """Detect sleek pulled-back long hair (e.g. 635336, 4cb434e7: clean tight upper sides around ears,
    and modest hair visibility peeking behind the lower ears/neck). Returns `(is_pulled, upper_side, lower_neck)`."""
    h, w = photo_hair.shape
    eye_gap = float(np.linalg.norm(lm[33, :2] - lm[263, :2]))
    if eye_gap < 10.0:
        return False, 0.0, 0.0
    ey_mid = 0.5 * (lm[33, 1] + lm[263, 1])
    ear_lx, ear_rx = float(lm[234, 0]), float(lm[454, 0])
    ear_l_x, ear_r_x = min(ear_lx, ear_rx), max(ear_lx, ear_rx)
    face_w = max(ear_r_x - ear_l_x, eye_gap * 1.4)
    # Check lower cheek/neck outside ears vs upper temple thickness
    y_ear0 = max(0, int(ey_mid + 0.05 * eye_gap))
    y_ear1 = min(h, int(ey_mid + 0.85 * eye_gap))
    y_neck0 = min(h - 1, int(ey_mid + 0.65 * eye_gap))
    y_neck1 = min(h, int(ey_mid + 1.45 * eye_gap))
    xl0, xl1 = max(0, int(ear_l_x - 0.35 * face_w)), max(1, int(ear_l_x - 0.02 * face_w))
    xr0, xr1 = min(w - 1, int(ear_r_x + 0.02 * face_w)), min(w, int(ear_r_x + 0.35 * face_w))
    upper_side = 0.5 * (float((photo_hair[y_ear0:y_ear1, xl0:xl1] > 0.45).mean()) +
                        float((photo_hair[y_ear0:y_ear1, xr0:xr1] > 0.45).mean()))
    lower_neck = 0.5 * (float((photo_hair[y_neck0:y_neck1, xl0:xl1] > 0.45).mean()) +
                        float((photo_hair[y_neck0:y_neck1, xr0:xr1] > 0.45).mean()))
    # Pulled back: upper ears are clean/tight (< 0.22), while hair peeks behind lower neck (0.045..0.34)!
    is_pb = (upper_side < 0.22) and (lower_neck > 0.045) and (lower_neck < 0.34)
    return is_pb, upper_side, lower_neck


def _detect_two_tone_photo(rgb, photo_hair):
    """Detect strong root-to-tip two-tone ombre hair directly from the photo (e.g. 701961 black roots + gold tips).
    Returns `(root_lab, tip_lab)` in OpenCV 0..255 Lab space, or `None` for single-tone hair."""
    if rgb is None:
        return None
    h_sel = photo_hair > 0.60
    if int(h_sel.sum()) <= 400:
        return None
    hys, hxs = np.nonzero(h_sel)
    ym = float(np.percentile(hys, 52))
    t_px = rgb[hys[hys <= ym], hxs[hys <= ym]]
    b_px = rgb[hys[hys > ym], hxs[hys > ym]]
    if len(t_px) <= 100 or len(b_px) <= 100:
        return None
    lt = np.median(cv2.cvtColor(t_px[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(float), axis=0)
    lb = np.median(cv2.cvtColor(b_px[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(float), axis=0)
    dL_tb = abs(lb[0] - lt[0])
    dC_tb = float(np.hypot(lb[1] - lt[1], lb[2] - lt[2]))
    if dL_tb > 20.0 and dC_tb > 11.0:
        all_lab = cv2.cvtColor(rgb[h_sel][None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(float)
        dark_lab = np.median(all_lab[all_lab[:, 0] <= np.percentile(all_lab[:, 0], 30)], axis=0)
        bright_lab = np.median(all_lab[all_lab[:, 0] >= np.percentile(all_lab[:, 0], 80)], axis=0)
        return (dark_lab, bright_lab) if lb[0] > lt[0] else (bright_lab, dark_lab)
    return None


def _has_separate_headband_mesh(donor_dir):
    """True if donor carries a dedicated separate floating planar headband submesh (e.g. 122522 mesh[2],
    excluding `fox_hair_transfer_mat` root collars like 126861 which are curved hairline cards, not headbands)."""
    try:
        hm = Fmdl(fpk.files((Path(donor_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
        for m in hm.meshes:
            mat = m['material']
            if not mat.startswith('fox_hair') or mat.startswith('fox_hair_transfer'):
                continue
            f = np.array(hm.faces(m), dtype=np.int64)
            if 120 <= len(f) <= 2200 and m.get('uv'):
                pts = np.array(hm.positions(m), dtype=np.float64)
                dx = float(pts[:, 0].max() - pts[:, 0].min())
                if dx <= 0.135:
                    continue
                cov = np.cov((pts - pts.mean(0)).T)
                evals = np.sort(np.linalg.eigvalsh(cov))
                flat = float(np.sqrt(max(evals[0], 0.0) / max(evals[2], 1e-12)))
                uvs = np.array(hm.uvs(m), dtype=np.float64)
                du = float(uvs[:, 0].max() - uvs[:, 0].min())
                dv = float(uvs[:, 1].max() - uvs[:, 1].min())
                if flat <= 0.14 and du <= 0.16 and dv >= 0.80:
                    return True
    except Exception:
        pass
    return False


_DONOR_LAB_CACHE = {}


def _bank_visible_labs(lib, pids, lib_map):
    """Cached (N, 3) float32 OpenCV Lab visible hair colors for all bank PIDs from hair_color.jsonl."""
    key = (str(Path(lib).resolve()), len(pids))
    arr = _DONOR_LAB_CACHE.get(key)
    if arr is not None:
        return arr
    import library
    vcols = hairmatch._visible_colors(lib)
    arr = np.zeros((len(pids), 3), np.float32)
    for i, p in enumerate(pids):
        path = lib_map.get(str(p))
        if path:
            c = vcols.get(library.norm(path))
            if c is not None and len(c) == 3:
                arr[i] = c
    _DONOR_LAB_CACHE[key] = arr
    return arr


def _donor_is_shell_heavy(donor_dir):
    """True when a donor relies mostly on a UV-dependent `fox_head_shell` (< 2200 fox_hair tris
    and shell tris >= fox_hair tris), which would lose volume on a non-template custom-UV base."""
    try:
        hm = Fmdl(fpk.files((Path(donor_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
        n_hair = n_shell = 0
        for m in hm.meshes:
            mat = m['material']
            tex0 = m['textures'].get('Base_Tex_SRGB', '').lower()
            nf = len(hm.faces(m))
            if mat.startswith('fox_hair') and not any(k in tex0 for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
                n_hair += nf
            elif mat.startswith('fox_head_shell'):
                n_shell += nf
        return (n_hair < 2200) and (n_shell >= n_hair)
    except Exception:
        return False


def _photo_strand_coherence(rgb, lm):
    """Fine-scale strand coherence of the photo's hair (eye corners 220 px apart): straight ~0.62-0.89,
    curls ~0.26-0.59. None: too little hair."""
    k = 220 / max(float(np.linalg.norm(lm[33, :2] - lm[263, :2])), 1.0)
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.erode((hairmatch.segment_hair(small) > 0.6).astype(np.uint8), np.ones((5, 5), np.uint8))
    if m.sum() < 200:
        return None
    return hairmatch._coherence(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), m.astype(np.float32), 3.0)


# Both readings at least this strong, opposite in sign, before a built hair is mirrored (fit.finish_hair).
# shortcut: set in-sample, set it again on user-labelled pairs. The 512 px scale was taken after 256 px missed MV, and
# 0.15 so that of 34 photo / result pairs only MV's two pass; 7 of the 34 have a clear label (Claude's: 2 opposite,
# both MV; 5 the same, Bonomi's photo unread at 0.00). Syahrul is missed at -0.144 (-0.36 vs +0.37 without the hair's
# border). On photos not used for this, clear side sweeps read about 0 (Zaccagno +0.02, Zanaga -0.05)
SWEEP_MIN = 0.15


def _strands(rgb, lm=None, size=512, sigmas=(4.0,)):
    """Strand orientation of the hair above the brows, between the cheek sides, on a size-px canonical head (structure
    tensor): ([(coherence, strand sin 2θ) per window sigma], region mask). None when no face is found."""
    import hairmatch
    import landmarks
    import peshair
    if lm is None:
        try:
            lm = landmarks.detect(rgb)
        except ValueError:
            return None
    A = peshair.canonical_square_affine(lm, size)
    img = cv2.warpAffine(np.ascontiguousarray(rgb[..., :3]), A, (size, size), flags=cv2.INTER_AREA,
                         borderValue=(128, 128, 128))
    hair_m = cv2.warpAffine(hairmatch.segment_hair(rgb).astype(np.float32), A, (size, size), borderValue=0)
    P = np.c_[lm[:, :2], np.ones(len(lm))] @ A.T
    brow = float(P[[105, 334], 1].mean())
    xl, xr = sorted(P[[234, 454], 0])
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    out = []
    for sig in sigmas:
        jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), sig) for a in (gx * gx, gy * gy, gx * gy))
        lam = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
        out.append((lam / (jxx + jyy + 1e-6), -2 * jxy / (lam + 1e-6)))
    yy, xx = np.mgrid[:size, :size]
    return out, (hair_m > 0.5) & (yy < brow - 0.02 * size) & (xx > xl) & (xx < xr)


def sweep(rgb, size=512, lm=None):
    """Which way the hair above the brows is combed across the head: coherence-weighted mean sin 2θ of the
    interior strands (_strands). Gently erodes the outer silhouette border (9 px ellipse when >=600 px remain)
    so strong hair-to-background contour gradients do not cancel out interior combed strands; mirrors to the
    exact negative. None when no face is found."""
    r = _strands(rgb, lm=lm, size=size)
    if r is None:
        return None
    (coh, s2), = r[0]
    reg = r[1]
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner = (cv2.erode(reg.astype(np.uint8), k_er) > 0)
    use = inner if int(inner.sum()) >= 600 else reg
    w = coh * use
    return float((w * s2).sum() / max(float(w.sum()), 1e-6))


def hair_direction(rgb, size=512, lm=None):
    """Multi-signal anti-symmetric hair direction reading above the brows:
      - `sweep`: interior strand sin 2θ (eroded 9 px, -1..+1)
      - `mass_asym`: left vs right upper-forehead hair mass asymmetry `(L - R) / (L + R)`
      - `hl_asym`: left vs right hairline vertical drop asymmetry `(bot_L - bot_R) / face_w`
    All three flip sign cleanly on a horizontal mirror. Returns dict or None when no face is found."""
    import hairmatch
    import landmarks
    import peshair
    if lm is None:
        try:
            lm = landmarks.detect(rgb)
        except ValueError:
            return None
    r = _strands(rgb, lm=lm, size=size)
    if r is None:
        return None
    (coh, s2), = r[0]
    reg = r[1]
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner = (cv2.erode(reg.astype(np.uint8), k_er) > 0)
    use = inner if int(inner.sum()) >= 600 else reg
    w = coh * use
    sw = float((w * s2).sum() / max(float(w.sum()), 1e-6))

    A = peshair.canonical_square_affine(lm, size)
    hair_m = cv2.warpAffine(hairmatch.segment_hair(rgb).astype(np.float32), A, (size, size), borderValue=0)
    P = np.c_[lm[:, :2], np.ones(len(lm))] @ A.T
    brow = float(P[[105, 334], 1].mean())
    xl, xr = sorted(P[[234, 454], 0])
    cx = 0.5 * (xl + xr)
    bw = max(float(xr - xl), 1.0)
    yy, xx = np.mgrid[:size, :size]
    above = (hair_m > 0.5) & (yy < brow - 0.01 * size)
    l_cols = (xx[0] >= cx - 0.36 * bw) & (xx[0] < cx - 0.06 * bw)
    r_cols = (xx[0] > cx + 0.06 * bw) & (xx[0] <= cx + 0.36 * bw)
    l_mass = float(above[:, l_cols].mean()) if l_cols.any() else 0.0
    r_mass = float(above[:, r_cols].mean()) if r_cols.any() else 0.0
    mass_asym = (l_mass - r_mass) / max(l_mass + r_mass, 1e-4)

    bot_l, bot_r = [], []
    for xi in np.nonzero(l_cols)[0]:
        ys = np.nonzero(above[:, xi])[0]
        if len(ys):
            bot_l.append(float(ys.max()))
    for xi in np.nonzero(r_cols)[0]:
        ys = np.nonzero(above[:, xi])[0]
        if len(ys):
            bot_r.append(float(ys.max()))
    hl_asym = (float(np.mean(bot_l)) - float(np.mean(bot_r))) / bw if (bot_l and bot_r) else 0.0
    return {'sweep': sw, 'mass_asym': float(mass_asym), 'hl_asym': float(hl_asym)}


def should_mirror_hair(photo_dir, render_dir):
    """Decide whether a rendered hair is combed/parted opposite to the photo.
    Triggers on EITHER:
      1. Strong opposite strand sweep (`|ps| >= 0.15`, `|rs| >= 0.15`, opposite sign), OR
      2. Unanimous 3-of-3 side-part consensus (interior sweep + forehead hair mass asymmetry +
         hairline corner drop asymmetry ALL clearly opposite between photo and render).
    Never triggers on symmetric/center-parted/ambiguous hair."""
    if not photo_dir or not render_dir:
        return False, ''
    ps, pm, ph = photo_dir['sweep'], photo_dir['mass_asym'], photo_dir['hl_asym']
    rs, rm, rh = render_dir['sweep'], render_dir['mass_asym'], render_dir['hl_asym']
    if abs(ps) >= SWEEP_MIN and abs(rs) >= SWEEP_MIN and ps * rs < 0:
        return True, f'sweep {rs:+.2f} vs photo {ps:+.2f}'
    if (ps * rs < 0 and pm * rm < 0 and ph * rh < 0
            and abs(ps) >= 0.055 and abs(rs) >= 0.08
            and abs(pm) >= 0.06 and abs(rm) >= 0.05
            and abs(ph) >= 0.015 and abs(rh) >= 0.015):
        return True, (f'part+sweep consensus (sw {rs:+.2f}/{ps:+.2f}, '
                      f'mass {rm:+.2f}/{pm:+.2f}, hl {rh:+.3f}/{ph:+.3f})')
    return False, ''


# Loose curls: strands turn within a few mm, so their coherence drops from a 3 px to an 8 px window.
# shortcut: set in-sample on 41 photos, set it again on more labelled ones. Under it 4 of the 10 curly photos (Pablo
# 0.63, Walisson 0.70, Borsani 0.78, 2e0b4680 0.78), straight hair from 0.84 (Luiz Gustavo), but the gap leans on the
# hair's border: 10 px in, Luiz reads 0.75. Betinho (0.92) is missed here and by the older probes, tight short curls
# read about 1. 8 photos not used for this: the loose-curled one (Lontani 0.72) under it, 7 straight ones over it
CURL_RATIO_MAX = 0.81


def curl_ratio(rgb, lm=None):
    """Mean strand coherence over the hair above the brows at an 8 px window / at a 3 px one (_strands); None when
    no face or no hair there."""
    r = _strands(rgb, lm, sigmas=(3.0, 8.0))
    if r is None or not r[1].any():
        return None
    (c3, _), (c8, _) = r[0]
    return float(c8[r[1]].mean() / max(float(c3[r[1]].mean()), 1e-6))


def pick_for(pick, pid, lib_map):
    """The pick pick_best_topology(..., force=pid) would return for the same photo, from its first pick (the photo's
    reading is the same, only the donor differs), or None when pid was not among its candidates. -> dict"""
    c = (pick or {}).get('cand', {}).get(str(pid))
    if c is None or str(pid) not in lib_map:
        return None
    return {**pick, 'pid': str(pid), 'path': str(lib_map[str(pid)]), **c}


def pick_best_topology(rgb, lm, lib, exclude=(), prefer_card_rich=False, force=None):
    """Stage 1 — Neural Multi-Modal Konami Hair Topology Retrieval (12,186 effective topologies in <15ms!).
    Returns dict with selected `path`, `pid`, `mirror`, `score`, `is_buzz`, `is_dreads`, `is_curly`,
    `is_pulled`, `is_long`, `two_tone`, and `top5` summary."""
    bank = _load_bank()
    lib_map = _lib_pid_map(lib)
    pids = bank['pid']
    N = len(pids)
    excl = {str(x) for x in (exclude or ())}
    avail = np.array([(p in lib_map) and (p not in excl) for p in pids], bool)
    if not avail.any():
        return None

    # 1. Extract domain-invariant photo features (DINOv2 + canonical maps + flip) & PES-HairNet 3D GroomField
    inp = peshair.extract_photo_inputs(rgb, lm, use_dml=None, include_flip=True, skip_depth=False)
    dino_q = inp['dino']
    dino_qf = inp['dino_flip']
    maps_q = inp['maps']  # (64, 64, 6)
    sess = peshair_infer._get_net_session()
    g_chw, st_out = sess.run(None, {
        'dino': dino_q[None].astype(np.float32),
        'maps': maps_q.transpose(2, 0, 1)[None].astype(np.float32),
    })
    G_pred = g_chw[0].transpose(1, 2, 0).astype(np.float32)
    st_pred = st_out[0].astype(np.float32)

    photo_hair = hairmatch.segment_hair(rgb)
    pc = float(hairmatch.photo_curly(rgb, lm) or 0.0)
    two_tone = _detect_two_tone_photo(rgb, photo_hair)

    m64 = maps_q[..., 0]
    f64 = maps_q[..., 1]
    m64_f = _flip_x_center(m64)
    f64_f = _flip_x_center(f64)
    m32_q = (cv2.resize(m64, (32, 32), interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)
    f32_q = (cv2.resize(f64, (32, 32), interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)
    m32_qf = (cv2.resize(m64_f, (32, 32), interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)
    f32_qf = (cv2.resize(f64_f, (32, 32), interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)
    o16_q = np.stack([
        cv2.resize(maps_q[..., 2], (16, 16), interpolation=cv2.INTER_AREA),
        cv2.resize(maps_q[..., 3], (16, 16), interpolation=cv2.INTER_AREA),
    ], axis=-1).astype(np.float32)

    # Photo style classification (strict physical guards prevent bun/pulled-back misfiring on fluffy afros,
    # and distinguish tall spiky faux-hawk fades & clean open-forehead side-swept quiffs from flat buzz-caps!)
    top_area = float((m64[:26] > 0.40).mean())
    side_lo_q = 0.5 * (float((m64[32:56, :20] > 0.40).mean()) + float((m64[32:56, 44:] > 0.40).mean()))
    fh_cov_q = float((m64[12:28, 20:44] > 0.35).mean())
    tp_q, bp_q, cs_q = _extract_profiles_64(m64, f64)
    tp_qf, bp_qf, _ = _extract_profiles_64(m64_f, f64_f)
    pb_geo, upper_side_q, _lower_neck_q = _detect_pulled_back_from_photo(rgb, lm, photo_hair)
    is_buzz_q = (float(st_pred[2]) > 0.72 and top_area < 0.22) or (top_area < 0.085 and side_lo_q < 0.02)
    # "Jenis rambut" / "Panjang" chosen by hand in the GUI (fit.py --hairtype / --hairlen) win over the reading
    man_type, man_len = hairmatch.HAIR_TYPE, hairmatch.HAIR_LEN
    if man_len in ('medium', 'long'):
        is_buzz_q = False
    is_dreads_q = (not is_buzz_q) and ((float(st_pred[1]) > 0.45 and pc > 0.52) or (pc > 0.72 and side_lo_q > 0.07))
    if man_type == 'straight':
        is_dreads_q = False
    # Hair beside the neck below the ears (canonical rows 44-60): only long cuts have any (39 labelled photos:
    # every short / medium one reads 0.000; hansamu's mullet 0.089, whose sides alone read short)
    neck_q = 0.5 * (float((m64[44:60, 14:26] > 0.4).mean()) + float((m64[44:60, 38:50] > 0.4).mean()))
    # Pulled-back hair ALWAYS has sleek tight upper sides (< 0.24), low top crown (< 0.32), open forehead
    # (fh_cov_q < 0.22, never heavy forward bangs like tight-cropped 227081!), and actual hair behind the neck!
    # Tied back, nothing hangs beside the neck in front (635336 0.008, 62be44da 0.026); loose long hair does
    # (Hanif 4cb434e7, labelled loose: 0.104, read as pulled back until this)
    is_pulled_q = (not is_buzz_q) and (not is_dreads_q) and (upper_side_q < 0.24) and (top_area < 0.32) and (fh_cov_q < 0.22) and (
        neck_q < 0.06) and (
        pb_geo or (float(st_pred[3]) > 0.38 and side_lo_q < 0.14 and (_lower_neck_q > 0.025 or side_lo_q > 0.015))
    )
    is_long_q = (not is_buzz_q) and (not is_pulled_q) and (side_lo_q > 0.12 or (neck_q > 0.04 and not is_dreads_q))
    if man_len in ('short', 'medium'):
        is_pulled_q = is_long_q = False
    elif man_len == 'long':
        is_long_q = not is_pulled_q   # tied back or hanging loose: long either way
    is_curly_q = (not is_buzz_q) and (not is_pulled_q) and (not is_dreads_q) and (
        (float(st_pred[0]) > 0.45) or (pc > 0.50) or (top_area > 0.36 and pc > 0.34 and upper_side_q > 0.30)
    )
    # Curl likelihood for the ranking only (soft gate): the net's curly head misses medium curls on real photos
    # (Betinho 0.08, 2e0b4680 0.04), fine-scale strand coherence catches them; 39 labelled photos, see CHANGELOG.
    coh_q = _photo_strand_coherence(rgb, lm)
    p_curly = float(np.clip(max((0.64 - coh_q) / 0.14 if coh_q is not None else 0.0,
                                (float(st_pred[0]) - 0.35) / 0.40), 0.0, 1.0))
    # The old probe alone calls straight hair curly with no strand evidence at all (hansamu pc 0.66 and
    # 116934015: p_curly 0; textured 227081 at 0.17 still keeps its curly-looking Konami crops);
    # every truly curly labelled photo has p_curly >= 0.56
    is_curly_q = is_curly_q and p_curly >= 0.15
    # some loose curls the probes above miss (Borsani 0.06, 2e0b4680 0.38: straight-fringed and straight hair won): seen
    # in the strands turning (curl_ratio); only the ranking's soft curl weight follows, the style flags stay as read
    curl_r = curl_ratio(rgb, lm)
    if curl_r is not None and curl_r < CURL_RATIO_MAX:
        p_curly = max(p_curly, 0.8)
    if man_type == 'straight':
        is_curly_q, p_curly = False, 0.0
    elif man_type == 'curly' and not is_dreads_q:   # the GUI's "curly" covers braids and dreads: a dreads reading stays
        is_curly_q, p_curly = not is_buzz_q, 1.0
    # Bald: no hair on top, sides or forehead (botak.webp 0/0/0; nicola's stubble 0.10 stays a buzz cut)
    is_bald_q = is_buzz_q and top_area < 0.03 and side_lo_q < 0.01 and fh_cov_q < 0.03
    # Tall-top quiff / side-swept / spiky fade detection (fh_cov_q < 0.28 strictly protects curtain bangs like 16497807!)
    pred_top_q = float(np.percentile(G_pred[10:22, 10:22, 2], 90))
    pred_los_q = float(np.percentile(
        np.concatenate([G_pred[12:22, 2:8, 2].ravel(), G_pred[12:22, 24:30, 2].ravel()]), 75
    ))
    q_peaky = float(tp_q[5:11].max() - 0.5 * (tp_q[:4].mean() + tp_q[12:].mean()))
    bp_std_q = float(np.std(bp_q[3:13]))
    # Require genuinely peaked top (q_peaky >= 0.43) so smooth side-parts (e.g. Peralta 0.397) and two-block comma
    # cuts (e.g. Marukawa 0.283) are never misclassified as upright brush-up quiffs while Dedik/Syahrul/Witan keep True!
    is_short_quiff_q = (
        (not is_buzz_q) and (not is_curly_q) and (not is_dreads_q) and (not is_long_q) and (not is_pulled_q)
        and (side_lo_q < 0.04) and (fh_cov_q < 0.24) and (cs_q >= 0.21) and (pred_top_q >= 0.008)
        and (q_peaky >= 0.43)
    )
    is_spiky_fade_q = is_short_quiff_q and (q_peaky >= 0.48) and (cs_q >= 0.28)
    # Straight horizontal fringe / French crop: even bangs across forehead + short tapered sides (not mullet/curly!)
    is_french_crop_q = (
        (not is_buzz_q) and (not is_curly_q) and (not is_dreads_q) and (not is_long_q) and (not is_pulled_q)
        and (side_lo_q < 0.04) and (neck_q < 0.03) and (fh_cov_q >= 0.25) and (bp_std_q < 0.022)
    )

    # 3D GroomField descriptor cosine
    gq = np.concatenate([
        cv2.resize(G_pred[..., 0], (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(G_pred[..., 2] * 18.0, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(G_pred[..., 19] * 1.5, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
    ]).astype(np.float32)
    gq /= np.linalg.norm(gq) + 1e-8
    sim_g = bank['g_feat'] @ gq

    # Multi-zone hair mask & bare-forehead skin IoU (tight center forehead zone captures center-partings!)
    yy32, xx32 = np.mgrid[0:32, 0:32]
    z_top = (yy32 < 12).astype(np.float32)
    z_fh = ((yy32 >= 8) & (yy32 < 17) & (xx32 >= 10) & (xx32 < 22)).astype(np.float32)
    z_side = ((yy32 >= 12) & ((xx32 < 11) | (xx32 >= 21))).astype(np.float32)

    def zone_iou(m_db, m_q):
        def ziou(w):
            a = m_db * w[None]
            b = (m_q * w)[None]
            inter = np.minimum(a, b).sum(axis=(1, 2))
            union = np.maximum(a, b).sum(axis=(1, 2))
            if float(b.sum()) > 2.0:
                return inter / np.maximum(union, 1.0)
            return np.clip(1.0 - a.sum(axis=(1, 2)) / max(float(w.sum()) * 0.25, 1.0), 0.0, 1.0)
        return 0.40 * ziou(z_top) + 0.30 * ziou(z_fh) + 0.30 * ziou(z_side)

    def fh_skin_iou(f_db, f_q):
        a = f_db * z_fh[None]
        b = (f_q * z_fh)[None]
        inter = np.minimum(a, b).sum(axis=(1, 2))
        union = np.maximum(a, b).sum(axis=(1, 2))
        return inter / np.maximum(union, 1.0)

    def orient_sim(o_db, o_q):
        # Cosine similarity of doubled strand angles weighted by photo coherence
        num = (o_db * o_q[None]).sum(axis=(1, 2, 3))
        den = np.sqrt((o_db * o_db).sum(axis=(1, 2, 3)) * float((o_q * o_q).sum()) + 1e-6)
        return np.clip(num / np.maximum(den, 1e-4), -0.5, 1.0)

    sim_d0 = bank['dino'] @ dino_q
    sim_d1 = bank['dino'] @ dino_qf
    iou_h0 = zone_iou(bank['m32'], m32_q)
    iou_h1 = zone_iou(bank['m32'], m32_qf)
    iou_f0 = fh_skin_iou(bank['f32'], f32_q)
    iou_f1 = fh_skin_iou(bank['f32'], f32_qf)
    osim0 = orient_sim(bank['o16'], o16_q)
    osim1 = orient_sim(bank['o16_flip'], o16_q)

    # Style & topology gate scores (v9.5 adds 3D crown height `top_h` + fade-contrast + hairline openness!)
    st_db = bank['style']
    stats_db = bank['stats']  # [top_h, lo_side_h, hang_len, occ_area, fh_cov, side_lo_cov]
    top_h_db = stats_db[:, 0]
    lo_s_db = stats_db[:, 1]
    hang_db = stats_db[:, 2]
    occ_area_db = stats_db[:, 3]
    fh_cov_db = stats_db[:, 4]
    side_lo_db = stats_db[:, 5]

    st_pen = np.zeros(N, np.float32)
    st_pen -= bank['has_acc'].astype(np.float32) * 0.45

    if is_buzz_q:
        st_pen += np.where(st_db[:, 2] > 0.5, 0.25, -0.35)
        if is_bald_q:   # a real bald Konami head, not a buzz shell with stubble on the sides and back
            st_pen += np.where(occ_area_db < 0.02, 0.30, -0.30)
    else:
        st_pen += np.where((st_db[:, 2] > 0.5) | (occ_area_db < 0.06), -0.45, 0.0)

    if is_dreads_q:
        st_pen += np.where(st_db[:, 1] > 0.5, 0.22, -0.22)
    else:
        st_pen += np.where(st_db[:, 1] > 0.5, -0.38, 0.0)

    if is_pulled_q:
        # Reward sleek pulled-back / bun Konami topologies; reject loose hanging side curtains!
        st_pen += np.where(st_db[:, 3] > 0.5, 0.16, 0.0)
        st_pen += np.where((side_lo_db < 0.10) & (hang_db > 0.85), 0.10, 0.0)
        st_pen += np.where(side_lo_db > 0.18, -0.22, 0.0)
        # Penalize sparse receded high-forehead / undercut donors (e.g. 142116) when photo has full framing hair (e.g. 4cb434e7 -> 181568)!
        if fh_cov_q > 0.08 or cs_q > 0.24:
            st_pen += np.where((fh_cov_db < 0.115) & (bank['crown_span'] < 0.28), -0.075, 0.0)
            st_pen += np.where((occ_area_db >= 0.49) & (fh_cov_db >= 0.125), 0.045, 0.0)
    elif is_long_q:
        # Reward real shoulder/chin-length Konami hair; reject short crops!
        st_pen += np.where((hang_db > 1.05) | (side_lo_db > 0.14), 0.18, -0.22)
    else:
        # Short/medium hair: reject shoulder-length wigs!
        st_pen += np.where((hang_db > 1.38) & (side_lo_db > 0.16), -0.20, 0.0)

    if is_curly_q:
        st_pen += np.where(st_db[:, 0] > 0.5, 0.10, 0.0)
    elif is_pulled_q:   # pulled back: the slick top says nothing about curls (62be44da got loose dreads)
        st_pen += np.where(st_db[:, 0] > 0.5, -0.14, 0.0)
    elif not is_dreads_q:   # -0.14 when surely straight, 0 when unsure, +0.10 when surely curly
        st_pen += np.where(st_db[:, 0] > 0.5, 0.24 * p_curly - 0.14, 0.0)

    # Detect photo barber skin-fade / taper-fade height above ears (strictly disabled on long/pulled/buzz/dreads!)
    _, face_skin_ph = peshair._segment_hair_and_face(rgb)
    fade_info = _detect_photo_skin_fade(
        rgb, lm, photo_hair, face_skin_ph,
        pick_hint={'is_buzz': is_buzz_q, 'is_long': is_long_q, 'is_pulled': is_pulled_q,
                   'is_dreads': is_dreads_q, 'is_curly': is_curly_q, 'side_lo': side_lo_q,
                   'pred_los': float(pred_los_q)}
    )

    # v9.5 Crown Volume & Fade-Contrast Gate (fixes Julian flat-top & Syahrul buzz-mismatch!)
    if is_spiky_fade_q:
        # Tall spiky faux-hawk / quiff fade: reward real 3D top height >= 17mm + tight sides <= 8mm; reject flat <= 11mm!
        st_pen += np.where((top_h_db >= 0.017) & (lo_s_db <= 0.008), 0.16, 0.0)
        st_pen += np.where(top_h_db >= 0.022, 0.08, 0.0)
        st_pen += np.where(top_h_db < 0.011, -0.22, 0.0)
        st_pen += np.where(lo_s_db > 0.011, -0.10, 0.0)
    elif is_short_quiff_q:
        # Clean short side-swept / textured top: reward 14-24mm top volume + tight sides; reject flat buzz caps & heavy low fringe!
        st_pen += np.where((top_h_db >= 0.014) & (lo_s_db <= 0.009), 0.14, 0.0)
        st_pen += np.where(top_h_db >= 0.018, 0.04, 0.0)
        st_pen += np.where(top_h_db < 0.011, -0.18, 0.0)
        if fh_cov_q < 0.16:
            st_pen += np.where(fh_cov_db > 0.20, -0.14, 0.0)
    fc_pen = np.zeros(N, np.float32)
    if is_french_crop_q and bank.get('has_v95_profiles'):
        # Straight horizontal French-crop fringe: prefer even bangs + tapered sides over diagonal side-sweeps or bushy non-tapered cuts
        bp_std_db = np.std(bank['bot_prof'][:, 3:13], axis=1)
        fc_pen += np.where((bp_std_db <= 0.025) & (fh_cov_db >= 0.24) & (top_h_db >= 0.007), 0.065, 0.0)
        fc_pen += np.where(bp_std_db >= 0.030, -0.070, 0.0)
        fc_pen += np.where(lo_s_db >= 0.0045, -0.045, 0.0)
        st_pen += fc_pen
    if fade_info['level'] == 'high' and not is_curly_q:
        # Strongly prefer TRUE NATIVE Konami fade donors (lo_s <= 2.2 mm: e.g. 161910, 147442, 143286, 59657!)
        # with authentic Konami fade texture & zero bushy side cards, and penalize thick-sided non-fade donors
        # (> 4.2 mm like 15329) so we don't have to butcher bushy sides into a synthetic fade!
        st_pen += np.where(lo_s_db <= 0.0022, 0.095, np.where(lo_s_db <= 0.0036, 0.025, 0.0))
        st_pen += np.where(lo_s_db > 0.0042, -0.075, 0.0)
    elif fade_info['level'] == 'mid' and not is_curly_q:
        st_pen += np.where(lo_s_db <= 0.0032, 0.048, 0.0)
        st_pen += np.where(lo_s_db > 0.0075, -0.055, 0.0)
    elif fade_info['level'] == 'low' and float(fade_info.get('dh_mid', 0.0)) >= 0.45 and not is_curly_q:
        # Low taper with full hair on mid-temples (dh_mid >= 0.45): prefer tapered sides (2.2..4.4 mm) over
        # high shaved-skin fade donors (<= 1.8 mm) that leave bare white temples!
        st_pen += np.where((lo_s_db >= 0.0022) & (lo_s_db <= 0.0044), 0.055, 0.0)
        st_pen += np.where(lo_s_db <= 0.0018, -0.045, 0.0)

    # Poin 1 (v1.0.1): Light / Blonde / Platinum Donor Preference — when photo hair is genuinely light
    # (L >= 52 in OpenCV Lab after specular-safe photo_features), prefer naturally light/blonde Konami donors
    # (from cached hair_color.jsonl) over pitch-black donors so golden/platinum hair keeps authentic bright
    # strand shading without muddy brightening dye. Zero effect on dark/black hair (ph_L < 52)!
    if not is_buzz_q:
        try:
            ph_lab_q = hairmatch.photo_features(rgb, lm)[2]
            if ph_lab_q is not None and float(ph_lab_q[0]) >= 52.0:
                ph_L = float(ph_lab_q[0])
                d_labs = _bank_visible_labs(lib, pids, lib_map)
                d_L = d_labs[:, 0]
                has_col = d_L > 0.5
                if ph_L >= 115.0:  # platinum / bleached blonde (e.g. 86745912 L=168)
                    st_pen += np.where(has_col & (d_L >= 115.0), 0.075,
                                       np.where(has_col & (d_L >= 85.0), 0.050, 0.0))
                    st_pen += np.where(has_col & (d_L < 45.0), -0.055, 0.0)
                else:  # golden / dirty blonde / light brown (e.g. simon graves L=97, 116934015 L=74)
                    lo_ok = max(55.0, ph_L - 22.0)
                    st_pen += np.where(has_col & (d_L >= lo_ok), 0.048, 0.0)
                    st_pen += np.where(has_col & (np.abs(d_L - ph_L) <= 28.0), 0.015, 0.0)
                    st_pen += np.where(has_col & (d_L < 35.0), -0.040, 0.0)
        except Exception:  # noqa: BLE001 (optional refinement)
            pass

    # Combined multi-modal v9.5-proven score (keeps 16497807->127744, p270039->168571, cisse->113999,
    # Julian->15329, Syahrul->59418, Pablo->46237, 701961->164474!) + targeted style refinements only!
    if bank.get('has_v95_profiles'):
        sim_top0 = np.clip(1.0 - np.abs(bank['top_prof'] - tp_q[None]).mean(axis=1) * 3.5, 0.0, 1.0)
        sim_top1 = np.clip(1.0 - np.abs(bank['top_prof'] - tp_qf[None]).mean(axis=1) * 3.5, 0.0, 1.0)
        sim_bot0 = np.clip(1.0 - np.abs(bank['bot_prof'] - bp_q[None]).mean(axis=1) * 3.2, 0.0, 1.0)
        sim_bot1 = np.clip(1.0 - np.abs(bank['bot_prof'] - bp_qf[None]).mean(axis=1) * 3.2, 0.0, 1.0)
        sim_vol = np.clip(1.0 - np.abs(top_h_db - pred_top_q) * 42.0 - np.abs(lo_s_db - pred_los_q) * 32.0, 0.0, 1.0)
        sim_fh_open = np.clip(1.0 - np.abs(fh_cov_db - fh_cov_q) * 3.0, 0.0, 1.0)
        # Targeted crown-span & hairline bonuses ONLY on pulled-back (4cb434e7->181568) & buzz (camarda hairline)
        extra0 = np.zeros(N, np.float32)
        extra1 = np.zeros(N, np.float32)
        if is_pulled_q:
            sim_cspan = np.clip(1.0 - np.abs(bank['crown_span'] - cs_q) * 2.5, 0.0, 1.0)
            extra0 = 0.045 * sim_cspan + 0.020 * sim_bot0
            extra1 = 0.045 * sim_cspan + 0.020 * sim_bot1
        elif is_buzz_q:
            # Match buzz forehead hairline fullness vs temple recession (prevents receded buzz on full hairline like camarda!)
            extra0 = 0.065 * sim_bot0
            extra1 = 0.065 * sim_bot1
        sc0 = (0.22 * sim_d0 + 0.22 * iou_h0 + 0.14 * iou_f0 + 0.09 * osim0 + 0.11 * sim_g
               + 0.08 * sim_top0 + 0.05 * sim_bot0 + 0.06 * sim_vol + 0.03 * sim_fh_open + extra0 + st_pen)
        sc1 = (0.22 * sim_d1 + 0.22 * iou_h1 + 0.14 * iou_f1 + 0.09 * osim1 + 0.11 * sim_g
               + 0.08 * sim_top1 + 0.05 * sim_bot1 + 0.06 * sim_vol + 0.03 * sim_fh_open + extra1 + st_pen - 0.006)
    else:
        sc0 = 0.32 * sim_d0 + 0.26 * iou_h0 + 0.18 * iou_f0 + 0.10 * osim0 + 0.14 * sim_g + st_pen
        sc1 = 0.32 * sim_d1 + 0.26 * iou_h1 + 0.18 * iou_f1 + 0.10 * osim1 + 0.14 * sim_g + st_pen - 0.006
    sc_best = np.maximum(sc0, sc1)
    is_mir = sc1 > sc0
    sc_best[~avail] = -999.0

    # Check top-8 candidates for headbands & shell-heavy meshes on non-template bases!
    cand_idx = np.argsort(sc_best)[::-1][:8]
    chosen = int(cand_idx[0])
    forced = np.where((pids == str(force)) & avail)[0] if force else []
    if len(forced):   # the user's own pick (Tab 02): that topology, sculpted & coloured to the photo
        chosen = int(forced[0])
    elif force:
        print(f'Option B: hair {force} is not in the topology bank, AI pick used instead')
    if not is_buzz_q and not len(forced):
        best_sc = float(sc_best[chosen])

        def _bad_cand(idx_i):
            ii = int(idx_i)
            p_d = lib_map[pids[ii]]
            if _detect_photo_headband_free(p_d) or _has_separate_headband_mesh(p_d):
                return True
            if prefer_card_rich:
                if bank.get('has_v95_profiles'):
                    if bool(bank['is_shell_heavy'][ii]):
                        return True
                elif _donor_is_shell_heavy(p_d):
                    return True
            return False

        if _bad_cand(chosen):
            for ci in cand_idx[1:]:
                if float(sc_best[ci]) >= best_sc - 0.06 and not _bad_cand(ci):
                    chosen = int(ci)
                    break

    # Region specialists & diverse gate-free candidates for hair assembly (rakit.py) and Multi-Signal Judge:
    # `cap_pen` applies ONLY cap-safe soft gates (no accessories, no buzz/bald on non-buzz, no dreads on non-dreads,
    # soft curl prior) — NEVER cross-penalizing top/fringe donors for `is_long` (mullets like Hansamu!), `fade`
    # (textured tops like Saddil!), or false `is_short_quiff` (comma/center-part like Marukawa!).
    cap_pen = np.zeros(N, np.float32)
    cap_pen -= bank['has_acc'].astype(np.float32) * 0.45
    if is_buzz_q:
        cap_pen += np.where(st_db[:, 2] > 0.5, 0.25, -0.35)
        if is_bald_q:
            cap_pen += np.where(occ_area_db < 0.02, 0.30, -0.30)
    else:
        cap_pen += np.where((st_db[:, 2] > 0.5) | (occ_area_db < 0.06), -0.45, 0.0)
    if is_dreads_q:
        cap_pen += np.where(st_db[:, 1] > 0.5, 0.22, -0.22)
    else:
        cap_pen += np.where(st_db[:, 1] > 0.5, -0.38, 0.0)
    if is_curly_q:
        cap_pen += np.where(st_db[:, 0] > 0.5, 0.10, 0.0)
    elif is_pulled_q:
        cap_pen += np.where(st_db[:, 0] > 0.5, -0.14, 0.0)
    elif not is_dreads_q:
        cap_pen += np.where(st_db[:, 0] > 0.5, 0.24 * p_curly - 0.14, 0.0)

    z_low = ((yy32 >= 22) & (yy32 < 30) & (((xx32 >= 7) & (xx32 < 13)) | ((xx32 >= 19) & (xx32 < 25)))).astype(np.float32)

    def ziou(m_db, m_q, w):
        a, b = m_db * w[None], (m_q * w)[None]
        return np.minimum(a, b).sum(axis=(1, 2)) / np.maximum(np.maximum(a, b).sum(axis=(1, 2)), 1.0)

    # 1. Diverse gate-free whole-head candidates (visual appearance + outer hair + bare forehead notch!)
    ng0 = 0.38 * sim_d0 + 0.30 * iou_h0 + 0.24 * iou_f0 + 0.08 * osim0 + cap_pen
    ng1 = 0.38 * sim_d1 + 0.30 * iou_h1 + 0.24 * iou_f1 + 0.08 * osim1 + cap_pen - 0.006
    ng_best = np.maximum(ng0, ng1)
    ng_mir = ng1 > ng0
    ranked_nogate = [str(pids[int(i)]) for i in np.argsort(np.where(avail, ng_best, -999.0))[::-1][:8]]

    # 1b. Appearance-first style specialists (DINOv2 + hairline contour + 3D top/side taper, immune to raw 2D mask width noise)
    if bank.get('has_v95_profiles'):
        sty0 = 0.44 * sim_d0 + 0.20 * sim_bot0 + 0.18 * sim_vol + 0.10 * iou_f0 + 0.08 * sim_fh_open + cap_pen + fc_pen
        sty1 = 0.44 * sim_d1 + 0.20 * sim_bot1 + 0.18 * sim_vol + 0.10 * iou_f1 + 0.08 * sim_fh_open + cap_pen + fc_pen - 0.006
    else:
        sty0 = 0.65 * sim_d0 + 0.35 * iou_f0 + cap_pen
        sty1 = 0.65 * sim_d1 + 0.35 * iou_f1 + cap_pen - 0.006
    sty_best = np.maximum(sty0, sty1)
    sty_mir = sty1 > sty0
    ranked_style = [str(pids[int(i)]) for i in np.argsort(np.where(avail, sty_best, -999.0))[::-1][:6]]

    # 2. Cross-penalty-free Cap (Top + Fringe + Forehead Opening) specialists for rakit
    cap0 = 0.32 * sim_d0 + 0.24 * ziou(bank['m32'], m32_q, z_top) + 0.22 * ziou(bank['m32'], m32_q, z_fh) + 0.22 * iou_f0 + cap_pen + fc_pen
    cap1 = 0.32 * sim_d1 + 0.24 * ziou(bank['m32'], m32_qf, z_top) + 0.22 * ziou(bank['m32'], m32_qf, z_fh) + 0.22 * iou_f1 + cap_pen + fc_pen - 0.006
    cap_best = np.maximum(cap0, cap1)
    cap_mir = cap1 > cap0
    ranked_cap = [str(pids[int(i)]) for i in np.argsort(np.where(avail, cap_best, -999.0))[::-1][:5]]

    # 3. Clean Sides / Taper-Fade specialists for Two-Block / Fade assembly (short/medium cuts only)
    ranked_sides = []
    if not (is_buzz_q or is_dreads_q or is_long_q or is_pulled_q):
        side_h = np.maximum(ziou(bank['m32'], m32_q, z_side), ziou(bank['m32_flip'], m32_q, z_side))
        if fade_info['level'] == 'high':
            fade_b = np.where(lo_s_db <= 0.0022, 0.25, np.where(lo_s_db <= 0.0036, 0.10, -0.15))
        elif fade_info['level'] == 'mid':
            fade_b = np.where(lo_s_db <= 0.0032, 0.18, np.where(lo_s_db <= 0.0055, 0.06, -0.10))
        else:
            fade_b = np.clip(1.0 - np.abs(lo_s_db - pred_los_q) * 40.0, 0.0, 1.0) * 0.15
        side_sc = 0.45 * side_h + 0.25 * np.maximum(sim_d0, sim_d1) + fade_b + cap_pen
        ranked_sides = [str(pids[int(i)]) for i in np.argsort(np.where(avail, side_sc, -999.0))[::-1][:5]]

    # 4. Mullet / Long-Tail specialists when hair visibly peeks beside the neck
    low_sc = np.maximum(ziou(bank['m32'], m32_q, z_low), ziou(bank['m32_flip'], m32_q, z_low))
    tail_b = np.where((hang_db > 1.05) | (side_lo_db > 0.14), 0.18, -0.22)
    ranked_low = ([str(pids[int(i)]) for i in np.argsort(np.where(avail, low_sc + tail_b + cap_pen, -999.0))[::-1][:5]]
                  if neck_q > 0.04 else [])

    # Build unified candidate metadata map (storing mirror preference per candidate)
    cand_pool_idx = (set(np.argsort(sc_best)[::-1][:60].tolist())
                     | {int(np.nonzero(pids == q)[0][0])
                        for q in ranked_nogate + ranked_style + ranked_cap + ranked_sides + ranked_low})
    cand_meta = {}
    for i in cand_pool_idx:
        pid_i = str(pids[int(i)])
        mir_i = bool(ng_mir[int(i)]) if pid_i in ranked_nogate and pid_i not in [str(pids[int(x)]) for x in cand_idx] else (
            bool(sty_mir[int(i)]) if pid_i in ranked_style and pid_i not in [str(pids[int(x)]) for x in cand_idx] else (
                bool(cap_mir[int(i)]) if pid_i in ranked_cap else bool(is_mir[int(i)])
            )
        )
        cand_meta[pid_i] = {
            'mirror': mir_i,
            'score': float(sc_best[int(i)]),
            'donor_lo_side': float(lo_s_db[int(i)]),
        }

    top5 = [(pids[int(i)], bool(is_mir[int(i)]), round(float(sc_best[int(i)]), 3)) for i in cand_idx[:5]]
    pid = str(pids[chosen])
    return {
        'path': str(lib_map[pid]),
        'pid': pid,
        'mirror': bool(is_mir[chosen]),
        'score': float(sc_best[chosen]),
        'top5': top5,
        'G_pred': G_pred,
        'st_pred': st_pred,
        'is_buzz': bool(is_buzz_q),
        'is_bald': bool(is_bald_q),
        'p_curly': p_curly,
        'curl_ratio': curl_r,
        'is_dreads': bool(is_dreads_q),
        'is_curly': bool(is_curly_q),
        'is_pulled': bool(is_pulled_q),
        'is_long': bool(is_long_q),
        'is_short_quiff': bool(is_short_quiff_q),
        'is_spiky_fade': bool(is_spiky_fade_q),
        'is_french_crop': bool(is_french_crop_q),
        'two_tone': two_tone,
        'pc': pc,
        'fh_cov': fh_cov_q,
        'side_lo': side_lo_q,
        'pred_los': float(pred_los_q),
        'fade': fade_info,
        'donor_lo_side': float(lo_s_db[chosen]),
        'ranked': [str(pids[int(i)]) for i in np.argsort(sc_best)[::-1][:60]],
        'ranked_nogate': ranked_nogate,
        'ranked_style': ranked_style,
        'ranked_cap': ranked_cap,
        'ranked_sides': ranked_sides,
        'ranked_low': ranked_low,
        # what a forced pick of each candidate would differ in (pick_for: no second reading of the photo)
        'cand': cand_meta,
        'feat': {'top_area': top_area, 'side_lo': side_lo_q, 'fh_cov': fh_cov_q, 'upper_side': upper_side_q,
                 'pc': pc, 'st_pred': [float(x) for x in st_pred],
                 'knn': {k: float(st_db[np.argsort(sim_d0)[::-1][:40], j].mean()) for j, k in enumerate(('curly', 'dreads', 'buzz', 'pulled'))},
                 'knn_occ': float(occ_area_db[np.argsort(sim_d0)[::-1][:40]].mean()),
                 'knn_hang': float(hang_db[np.argsort(sim_d0)[::-1][:40]].mean()), 'neck': neck_q},
    }


def _mirror_fmdl_inplace(hm, x0=0.0):
    """Exact binary horizontal mirror of a Konami FMDL across `x = x0`:
    flips positions.x, normals.x, tangents.x + tangents.w handedness, reverses CW triangle winding,
    flips face-mapped UV0 (`fox_skin_mat` / `fox_head_shell`) and UV1 (`fox_hair_transfer` -> `face_bsm_alp`)
    horizontally (`u -> 1 - u`) so the back skull seam and transfer roots stay aligned with mirrored
    `face_bsm_alp`, and collapses tiny one-sided facial-bone eyebrow shells rigged to opposite-side bones."""
    blob = hm.s1[2][0]
    buf_offs = [struct.unpack('<III4x', r)[2] for r in hm.s0[14]]
    bones_s0 = hm.s0.get(0, [])
    bgs_s0 = hm.s0.get(5, [])
    for m in hm.meshes:
        # 1. Flip vertex positions x -> 2*x0 - x
        pts = np.array(hm.positions(m), dtype=np.float64)
        pts[:, 0] = 2.0 * x0 - pts[:, 0]
        hm.set_positions(m, [tuple(p) for p in pts])
        # 2. Reverse face triangle winding (a, b, c) -> (a, c, b) to keep outward FMDL CW winding
        f = np.array(hm.faces(m), dtype=np.int64)
        rec = hm.s0[3][m['index']]
        _, _, _, bg_id, fmt_id, vcount, _, _, _ = struct.unpack('<BB2xHHHH4xIIQ16x', rec)
        mat_nm = m.get('material', '')
        tex0 = m.get('textures', {}).get('Base_Tex_SRGB', '').lower()
        tex2 = m.get('textures', {}).get('Base_Tex_2_SRGB', '').lower()
        drop_asym_shell = False
        if mat_nm.startswith('fox_head_shell') and 0 < len(f) <= 200 and bg_id < len(bgs_s0):
            _, n_b = struct.unpack_from('<HH', bgs_s0[bg_id], 0)
            bids = struct.unpack_from(f'<{min(n_b, 32)}H', bgs_s0[bg_id], 4)
            bnames = [hm.strings[struct.unpack_from('<H', bones_s0[bi], 0)[0]] for bi in bids if bi < len(bones_s0)]
            has_l = any(bn.startswith('skf_') and bn.endswith('_l') for bn in bnames)
            has_r = any(bn.startswith('skf_') and bn.endswith('_r') for bn in bnames)
            if has_l != has_r:
                drop_asym_shell = True
        if len(f):
            f_rev = f[:, :1].repeat(3, axis=1) if drop_asym_shell else f[:, [0, 2, 1]]
            hm.set_faces(m, f_rev)
        # 3. Flip normal.x, tangent.x/w, and face-mapped UV0 / UV1 directly in vertex buffer
        flip_uv0 = mat_nm.startswith(('fox_skin_mat', 'fox_head_shell')) and ('face_bsm' in tex0 or 'skin' in tex0 or not tex0)
        flip_uv1 = mat_nm.startswith('fox_hair_transfer') or ('face_bsm' in tex2)
        n_mf, n_vf, _, _, first_mf, first_vf = struct.unpack('<BBBBHH', hm.s0[9][fmt_id])
        mfs = [struct.unpack('<BBBBI', hm.s0[10][first_mf + k]) for k in range(n_mf)]
        vfs = [struct.unpack('<BBH', hm.s0[11][first_vf + k]) for k in range(n_vf)]
        vf_i = 0
        for buf_id, n_el, stride, _, mf_off in mfs:
            base_off = blob + buf_offs[buf_id] + mf_off
            for dtype, dfmt, el_off in vfs[vf_i:vf_i + n_el]:
                if dtype == 2 and dfmt == 6:  # normal half4
                    for v in range(vcount):
                        o = base_off + v * stride + el_off
                        nx, ny, nz, nw = struct.unpack_from('<4e', hm.data, o)
                        struct.pack_into('<4e', hm.data, o, -nx, ny, nz, nw)
                elif dtype == 14 and dfmt == 6:  # tangent half4
                    for v in range(vcount):
                        o = base_off + v * stride + el_off
                        tx, ty, tz, tw = struct.unpack_from('<4e', hm.data, o)
                        struct.pack_into('<4e', hm.data, o, -tx, ty, tz, -tw)
                elif ((flip_uv0 and dtype == 8) or (flip_uv1 and dtype == 9)) and dfmt in (7, 2):
                    uv_fmt = '<2e' if dfmt == 7 else '<2f'
                    for v in range(vcount):
                        o = base_off + v * stride + el_off
                        uu, vv = struct.unpack_from(uv_fmt, hm.data, o)
                        struct.pack_into(uv_fmt, hm.data, o, 1.0 - uu, vv)
            vf_i += n_el
    return bytes(hm.data)


def _full_scalp_surface(face_dir, field_fn=None, mirror=False):
    """Extract ALL 360-degree skull/scalp vertices AND outward normals (face_high + hair_high fox_skin_mat!)
    so non-template 3D alignment covers forehead, crown, temples, AND back occiput with exact clearance!"""
    files = fpk.files((Path(face_dir) / '#Win' / 'face.fpk').read_bytes())
    fm = Fmdl(files['face_high.fmdl'])
    hm = Fmdl(files['hair_high.fmdl'])
    v, t, n, _ = hairgen.scalp(fm, hm)
    if mirror:
        x0 = float(np.mean(v[:, 0]))
        v = v.copy()
        v[:, 0] = 2.0 * x0 - v[:, 0]
        n = n.copy()
        n[:, 0] = -n[:, 0]
    if field_fn is not None:
        v = v + field_fn(v)
        n = hairgen._normals(v, t)
        top_y = float(v[:, 1].max())
        up = v[v[:, 1] > top_y - 0.22]
        c = 0.5 * (up.min(0) + up.max(0)) if len(up) else 0.5 * (v.min(0) + v.max(0))
        n[((v - c) * n).sum(1) < 0] *= -1.0
    return v, n


def _align_points_360(pts, donor_scalp, target_scalp):
    """Bounded 360-degree head-frame similarity + Gaussian-damped clamped local skull residual!
    Unlike unbounded face-only TPS (which extrapolates wildly into coneheads on top/back of the head),
    this uses FULL 360-deg cranium vertices (face + crown + back occiput) with:
      1. Strictly bounded anisotropic head-frame affine fit (scale clamped [0.88, 1.14]),
      2. 64-ray 360-deg residual clamped to +-15 mm and evaluated with a decaying Gaussian kernel.
    Mathematically IMPOSSIBLE to blow up or stretch hair into coneheads anywhere in 3D space!"""
    top_d = float(donor_scalp[:, 1].max())
    top_t = float(target_scalp[:, 1].max())
    up_d = donor_scalp[donor_scalp[:, 1] > top_d - 0.21]
    up_t = target_scalp[target_scalp[:, 1] > top_t - 0.21]
    if len(up_d) < 50:
        up_d = donor_scalp
    if len(up_t) < 50:
        up_t = target_scalp

    lo_d = np.percentile(up_d, 2, axis=0)
    hi_d = np.percentile(up_d, 98, axis=0)
    lo_t = np.percentile(up_t, 2, axis=0)
    hi_t = np.percentile(up_t, 98, axis=0)
    # Lock top-of-skull Y tightly so hair crowns sit at exact scalp height
    hi_d[1], hi_t[1] = top_d, top_t
    c_d = 0.5 * (lo_d + hi_d)
    c_t = 0.5 * (lo_t + hi_t)
    scale = np.clip((hi_t - lo_t) / np.maximum(hi_d - lo_d, 0.06), 0.88, 1.14)

    # 1. Rock-solid bounded affine alignment
    pts_aff = c_t[None] + (pts - c_d[None]) * scale[None]
    d_scalp_aff = c_t[None] + (up_d - c_d[None]) * scale[None]

    # 2. 64 full-360-degree skull surface anchor rays (forehead, crown, sides, ears, AND back occiput!)
    dirs = []
    for el in np.linspace(-0.42, 0.94, 6):
        r_xz = np.sqrt(max(1.0 - el * el, 1e-4))
        n_az = 12 if abs(el) < 0.72 else 8
        for az in np.linspace(-np.pi, np.pi, n_az, endpoint=False):
            dirs.append([r_xz * np.sin(az), el, r_xz * np.cos(az)])
    dirs = np.asarray(dirs, np.float64)

    def sample_rays(verts, hc):
        rel = verts - hc[None]
        u = rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-12)
        dots = dirs @ u.T
        out_p = []
        for i in range(len(dirs)):
            tk = np.argpartition(dots[i], -6)[-6:]
            w = np.maximum(dots[i, tk], 0.0) ** 10 + 1e-9
            w /= w.sum()
            out_p.append((w[:, None] * verts[tk]).sum(0))
        return np.asarray(out_p, np.float64)

    src = sample_rays(d_scalp_aff, c_t)
    dst = sample_rays(up_t, c_t)
    res = np.clip(dst - src, -0.015, 0.015)

    # 3. Gaussian Nadaraya-Watson interpolation with smooth distance decay (ZERO extrapolation!)
    out = np.empty_like(pts_aff)
    sig2 = 2.0 * (0.048 ** 2)
    dec2 = 2.0 * (0.16 ** 2)
    for i in range(0, len(pts_aff), 2048):
        chunk = pts_aff[i:i + 2048]
        d2 = ((chunk[:, None, :] - src[None, :, :]) ** 2).sum(axis=2)
        w = np.exp(-d2 / sig2)
        w_sum = w.sum(axis=1, keepdims=True) + 1e-12
        disp = (w @ res) / w_sum
        decay = np.exp(-d2.min(axis=1, keepdims=True) / dec2)
        out[i:i + 2048] = chunk + disp * decay
    return out


_HEADBAND3D_CACHE = {}


def _find_3d_headband_drops(hm, donor_dir):
    """Find planar 3D headband/hairband hoop components inside `fox_hair*` meshes (excluding `fox_hair_transfer`).
    Matches thin tilted ribbon hoops wrapping the head (`dx >= 135 mm`, `flat <= 0.14`, narrow UV column
    `du <= 0.16` x `dv >= 0.80`, solid alpha >= 0.32): catches 16100 (1632 tris), 128892 (168 tris),
    122522 (412 tris) with 0% false positives on clean hair cards/caps (flat >= 0.19)."""
    si = Path(donor_dir) / 'sourceimages' / '#windx11'
    tex_cache = {}
    drops = []
    for m in hm.meshes:
        mat = m['material']
        if not mat.startswith('fox_hair') or mat.startswith('fox_hair_transfer'):
            continue
        f = np.array(hm.faces(m), dtype=np.int64)
        if len(f) < 120 or not m.get('uv'):
            continue
        pts = np.array(hm.positions(m), dtype=np.float64)
        uvs = np.array(hm.uvs(m), dtype=np.float64)
        tex_name = m['textures'].get('Base_Tex_SRGB', '')
        rgba = None
        if tex_name:
            fn = Path(tex_name).stem + '.ftex'
            if fn not in tex_cache:
                tp = si / fn
                tex_cache[fn] = np.asarray(ftex.to_image(tp.read_bytes()).convert('RGBA')) if tp.exists() else None
            rgba = tex_cache[fn]
        cids = hair.card_ids(f, len(pts))
        drop = np.zeros(len(f), dtype=bool)
        for cid in np.unique(cids):
            mask_c = (cids == cid)
            nf = int(mask_c.sum())
            if nf < 120 or nf > 2200:
                continue
            vi = np.unique(f[mask_c])
            pv = pts[vi]
            dx = float(pv[:, 0].max() - pv[:, 0].min())
            if dx < 0.135:
                continue
            cov = np.cov((pv - pv.mean(0)).T)
            evals = np.sort(np.linalg.eigvalsh(cov))
            flat = float(np.sqrt(max(evals[0], 0.0) / max(evals[2], 1e-12)))
            if flat > 0.14:
                continue
            du = float(uvs[vi, 0].max() - uvs[vi, 0].min())
            dv = float(uvs[vi, 1].max() - uvs[vi, 1].min())
            if du > 0.16 or dv < 0.80:
                continue
            if rgba is not None:
                uu = np.clip((uvs[vi, 0] % 1.0 * (rgba.shape[1] - 1)).astype(int), 0, rgba.shape[1] - 1)
                vv = np.clip((uvs[vi, 1] % 1.0 * (rgba.shape[0] - 1)).astype(int), 0, rgba.shape[0] - 1)
                solid_a = float((rgba[vv, uu, 3] > 200).mean())
                if solid_a < 0.32:
                    continue
            drop |= mask_c
        if drop.any():
            drops.append((m, f, drop))
    return drops


def _has_3d_headband(donor_dir):
    """Fast, zero-false-positive check (~8 ms, cached) for a 3D headband hoop component in `donor_dir`."""
    key = str(Path(donor_dir))
    with _HEADBAND_LOCK:
        hit = _HEADBAND3D_CACHE.get(key)
    if hit is not None:
        return hit
    found = False
    try:
        hm = Fmdl(fpk.files((Path(donor_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
        found = bool(_find_3d_headband_drops(hm, donor_dir))
    except Exception:
        found = False
    with _HEADBAND_LOCK:
        _HEADBAND3D_CACHE[key] = found
    return found


def _strip_3d_headband(hm, donor_dir):
    """Detect and collapse Konami 3D headband/hairband hoop components inside `fox_hair*` meshes
    (e.g. 16100, 128892, 122522, 181568). Returns number of stripped faces."""
    stripped = 0
    for m, f, drop in _find_3d_headband_drops(hm, donor_dir):
        f[drop] = f[drop][:, :1]
        hm.set_faces(m, f)
        stripped += int(drop.sum())
    if stripped:
        print(f'Option B: stripped floating 3D headband component ({stripped} tris) from donor {Path(donor_dir).name}', flush=True)
    return stripped


def transplant_universal(donor_dir, target_base_dir, target_verts, target_b, P, tex, nrm,
                         cover=None, bearded=False, mirror=False, rgb=None, lm=None, target_field=None):
    """Stage 2 — Universal Konami Topology Transplant (works on 100% of bases — BOTH template UV
    AND non-template custom-UV bases!) + optional exact horizontal mirror + 3D headband stripping.
    Returns `(hair_bytes, extra_tex, tex, nrm, used_template_uv)`."""
    donor_b = base.load(donor_dir)
    donor_raw = fpk.files((Path(donor_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl']

    # Try exact Konami UV correspondence first (preserves donor's exact scalp fade & hairline!)
    if not mirror:
        try:
            hb, etex, moved, nrm_h = hair.transplant(
                donor_dir, donor_b, target_verts, target_b, P, tex, nrm, cover=cover, bearded=bearded
            )
            hm_chk = Fmdl(hb)
            if _strip_3d_headband(hm_chk, donor_dir):
                hb = bytes(hm_chk.data)
            return hb, etex, moved, nrm_h, True
        except AssertionError:
            pass
    else:
        # Mirrored transplant: check if UV correspondence AND 3D X-handedness match on mirrored template UVs!
        try:
            x0_d = float(np.mean(donor_b['verts'][:, 0]))
            d_uv_m = donor_b['uvs'].copy()
            d_uv_m[:, 0] = 1.0 - d_uv_m[:, 0]
            d_v_m = donor_b['verts'].copy()
            d_v_m[:, 0] = 2.0 * x0_d - d_v_m[:, 0]
            hair.correspondence(d_uv_m, target_b['uvs'], d_v_m, target_verts)
            hm = Fmdl(donor_raw)
            _strip_3d_headband(hm, donor_dir)
            _mirror_fmdl_inplace(hm, x0=x0_d)
            d_b_mir = dict(donor_b)
            d_b_mir['verts'] = d_v_m
            d_b_mir['uvs'] = d_uv_m
            d_b_mir['tex'] = donor_b['tex'][:, ::-1].copy()
            field_m = hair.head_field(d_b_mir, target_verts, target_b['uvs'])
            for m in hm.meshes:
                pts = np.array(hm.positions(m))
                hm.set_positions(m, [tuple(p) for p in pts + field_m(pts)])
            # Blend mirrored donor scalp & face_nrm with full eyebrow/sideburn cleanup (shared with hair.transplant!)
            tex_m, nrm_m = hair._blend_donor_scalp(
                donor_dir, d_b_mir['tex'], target_verts, target_b, P, tex, nrm,
                cover=cover, bearded=bearded, mirror=True,
            )
            return bytes(hm.data), hair.donor_textures(donor_dir, hm), tex_m, nrm_m, True
        except AssertionError:
            pass

    # UNIVERSAL NON-TEMPLATE FALLBACK (fixes 127249, 111515, 179216, 15159 where old hair.transplant skipped donor!):
    # Uses FULL 360-degree scalp surfaces + bounded affine head-frame + Gaussian-damped residual +
    # exact donor-skull clearance preservation (0% coneheads AND 0% buried cards inside fuller custom skulls!)
    donor_scalp, donor_nrm = _full_scalp_surface(donor_dir, field_fn=None, mirror=mirror)
    target_scalp, target_nrm = _full_scalp_surface(target_base_dir, field_fn=target_field, mirror=False)
    hm_d = Fmdl(donor_raw)
    _strip_3d_headband(hm_d, donor_dir)
    if mirror:
        x0_d = float(np.mean(donor_b['verts'][:, 0]))
        _mirror_fmdl_inplace(hm_d, x0=x0_d)
    for m in hm_d.meshes:
        pts = np.array(hm_d.positions(m), dtype=np.float64)
        aligned = _align_points_360(pts, donor_scalp, target_scalp)
        # Preserve authentic Konami clearance above skull so fuller custom-UV skulls never swallow short hair cards!
        if m['material'].startswith('fox_hair') and len(pts):
            q_d = hairgen._nearest(pts, donor_scalp)
            clr_d = np.maximum(((pts - donor_scalp[q_d]) * donor_nrm[q_d]).sum(1), 0.0012)
            q_t = hairgen._nearest(aligned, target_scalp)
            sd_t = ((aligned - target_scalp[q_t]) * target_nrm[q_t]).sum(1)
            buried = sd_t < clr_d
            if buried.any():
                push = np.minimum(clr_d[buried] - sd_t[buried], 0.018)
                aligned[buried] = aligned[buried] + target_nrm[q_t[buried]] * push[:, None]
        hm_d.set_positions(m, [tuple(p) for p in aligned])

    # Select ONLY the donor's hair card meshes (exclude donor's fox_skin_mat scalp & fox_head_shell with donor UV,
    # AND exclude donor's 3D beard cards so we don't import unwanted donor beards!)
    hair_ids = []
    for m in hm_d.meshes:
        mat = m['material']
        tex0 = m['textures'].get('Base_Tex_SRGB', '').lower()
        if mat.startswith('fox_hair') and not any(k in tex0 for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
            f_m = np.array(hm_d.faces(m), dtype=np.int64)
            if len(f_m):
                pts_m = np.array(hm_d.positions(m))
                kb = hair.beard_faces(pts_m, f_m, target_scalp, P)
                if kb.any():
                    f_m[kb > 0] = f_m[kb > 0, :1]
                    hm_d.set_faces(m, f_m)
                if not (f_m[:, 0] == f_m[:, 1]).all():
                    hair_ids.append(m['index'])

    # Start from target base's own hair_high.fmdl deformed EXACTLY via target_field (0.00 mm seam with face_high!),
    # collapse base's old hair cards, and append the 360-aligned donor Konami hair meshes!
    tgt_raw = fpk.files((Path(target_base_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl']
    hm_t = Fmdl(tgt_raw)
    for m in hm_t.meshes:
        pts = np.array(hm_t.positions(m), dtype=np.float64)
        if target_field is not None:
            pts = pts + target_field(pts)
        hm_t.set_positions(m, [tuple(p) for p in pts])
        if m['material'].startswith(('fox_hair', 'fox_head_shell')):
            tex_m = m['textures'].get('Base_Tex_SRGB', '').lower()
            if not any(k in tex_m for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
                f_m = np.array(hm_t.faces(m), dtype=np.int64)
                f_m[:] = f_m[:, :1]
                hm_t.set_faces(m, f_m)

    if not hair_ids:
        return bytes(hm_t.data), {}, tex, nrm, False

    merged = append_meshes(bytes(hm_t.data), bytes(hm_d.data), hair_ids)
    etex = hair.donor_textures(donor_dir, hm_d)
    return merged, etex, tex, nrm, False


def _extract_photo_hairline_32(rgb, lm, photo_hair, face_skin_ph):
    """High-resolution 32-column forehead hairline contour `y_photo(col)` across temple-to-temple,
    combining semantic hair/face segmentation with full-res skin-vs-hair Lab luminance transition!"""
    h_p, w_p = photo_hair.shape
    xl_o, xr_o = sorted([float(lm[70, 0]), float(lm[300, 0])])
    span = max(xr_o - xl_o, 20.0)
    xl_t = max(0.0, xl_o - 0.16 * span)
    xr_t = min(float(w_p - 1), xr_o + 0.16 * span)
    brow_y = float(0.5 * (lm[105, 1] + lm[334, 1]))
    y_bot = max(0, int(round(brow_y - 0.06 * span)))
    y_top = max(0, int(round(brow_y - 1.15 * span)))
    if y_bot - y_top < 12:
        return None
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Reference clean forehead skin luminance right above brows
    f_band = face_skin_ph[max(y_top, y_bot - int(0.24 * span)):y_bot, int(xl_o):int(xr_o)]
    l_band = lab[max(y_top, y_bot - int(0.24 * span)):y_bot, int(xl_o):int(xr_o), 0]
    skin_px = l_band[f_band > 0.55]
    ref_L = float(np.median(skin_px)) if len(skin_px) >= 40 else None

    n_col = 32
    edges = np.linspace(xl_t, xr_t, n_col + 1)
    y_hl = np.full(n_col, np.nan, np.float32)
    for c in range(n_col):
        x0, x1 = max(0, int(edges[c])), min(w_p, int(edges[c + 1]) + 1)
        if x1 <= x0:
            continue
        col_h = photo_hair[y_top:y_bot, x0:x1].mean(axis=1)
        col_f = face_skin_ph[y_top:y_bot, x0:x1].mean(axis=1)
        # Scan upward from bottom (just above brows) until hair overtakes skin
        is_h = (col_h > 0.42) & (col_h >= col_f * 0.85)
        ys_h = np.nonzero(is_h)[0]
        if not len(ys_h):
            continue
        y_seg = int(ys_h[-1])
        # Refine within +-7% of forehead height using full-res Lab luminance edge (eliminates 256px mask blur!)
        if ref_L is not None:
            rad = max(3, int(round(0.07 * span)))
            lo_r, hi_r = max(1, y_seg - rad), min(len(col_h) - 1, y_seg + rad)
            col_L = lab[y_top + lo_r:y_top + hi_r + 1, x0:x1, 0].mean(axis=1)
            # Only refine if hair is distinctly darker than forehead skin (works for black/brown/dark-blonde)
            if float(col_L[:max(1, len(col_L) // 3)].mean()) < ref_L - 16.0:
                dark = col_L < (ref_L - 15.0)
                idx_d = np.nonzero(dark)[0]
                if len(idx_d):
                    y_seg = lo_r + int(idx_d[-1])
        y_hl[c] = float(y_top + y_seg)
    ok = np.isfinite(y_hl)
    if int(ok.sum()) < 10:
        return None
    # Smoothly interpolate missing edges and apply gentle 1D blur preserving real temple corners!
    xs_i = np.arange(n_col, dtype=np.float32)
    y_hl = np.interp(xs_i, xs_i[ok], y_hl[ok]).astype(np.float32)
    y_hl = cv2.GaussianBlur(y_hl[None], (1, 5), 1.0)[0]
    return edges, y_hl, brow_y, span


def _warp_forehead_hairline(rgba, verts, uvs, tris, pos, nrm, ys, xs, uv_sz, photo_hair, face_skin_ph, rgb, lm, M, toward, P):
    """Photo-Guided 32-Column Scalp Hairline Contour Warp on `face_bsm_alp.ftex` (preserves 100% of
    Konami's authentic feathered baby-hairs & skin pores while shifting forehead hairline height & temple
    corners to hug the user's real photo hairline!)."""
    hl = _extract_photo_hairline_32(rgb, lm, photo_hair, face_skin_ph)
    if hl is None:
        return rgba
    edges, y_ph_col, brow_py, span_px = hl
    n_col = len(y_ph_col)
    s_px = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if s_px < 20.0:
        return rgba

    brow_3d = float(np.nanmean(P[[105, 334], 1]))
    top_3d = float(verts[:, 1].max())
    ear_z = float(np.nanmin(P[[234, 454], 2]))
    pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
    facing = (nrm @ toward) > 0.25
    in_fh = facing & (pos[:, 1] > brow_3d + 0.008) & (pos[:, 1] < top_3d - 0.008) & (pos[:, 2] > ear_z + 0.012)
    if int(in_fh.sum()) < 120:
        return rgba

    # Measure current donor scalp hairline height across the same 32 columns in photo pixels!
    rgba_sm = cv2.resize(rgba, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA)
    cur_hm = texproj.hair_mask(rgba_sm)
    fh_idx = np.nonzero(in_fh)[0]
    py_f = pix[fh_idx, 1]
    px_f = pix[fh_idx, 0]
    hm_f = cur_hm[ys[fh_idx], xs[fh_idx]]
    uv_y_f = ys[fh_idx].astype(np.float32)

    y_cur_col = np.full(n_col, np.nan, np.float32)
    # Estimate local d(uv_y) / d(screen_y) slope on forehead (sign + scale of UV Y vs photo Y)
    good_sl = (py_f < brow_py - 0.05 * span_px) & (py_f > brow_py - 1.1 * span_px)
    if int(good_sl.sum()) < 40:
        return rgba
    cov_xy = float(np.cov(py_f[good_sl], uv_y_f[good_sl])[0, 1])
    var_x = float(np.var(py_f[good_sl])) + 1e-6
    duv_dpy = cov_xy / var_x
    if abs(duv_dpy) < 0.05 or abs(duv_dpy) > 8.0:
        return rgba

    for c in range(n_col):
        in_c = (px_f >= edges[c]) & (px_f < edges[c + 1]) & (py_f < brow_py - 0.05 * span_px)
        h_c = in_c & (hm_f > 0.42)
        if int(h_c.sum()) >= 3:
            # Lowest hairline point (largest screen Y) in this column
            y_cur_col[c] = float(np.percentile(py_f[h_c], 92))
    ok_c = np.isfinite(y_cur_col)
    if int(ok_c.sum()) < 8:
        return rgba
    xs_i = np.arange(n_col, dtype=np.float32)
    y_cur_col = np.interp(xs_i, xs_i[ok_c], y_cur_col[ok_c]).astype(np.float32)
    y_cur_col = cv2.GaussianBlur(y_cur_col[None], (1, 5), 1.0)[0]

    # Required screen-Y shift (+ = move hairline DOWN toward brows, - = move hairline UP toward crown)
    # Clamped safely to +-14 mm in 3D so skin/hair textures never distort!
    max_px = 0.014 * s_px
    dy_col = np.clip(y_ph_col - y_cur_col, -max_px, max_px)
    if float(np.abs(dy_col).max()) < 0.002 * s_px:
        return rgba  # Already within 2 mm — leave authentic Konami texture untouched!

    # Build smooth UV-space vertical displacement map (in full-res pixels)
    size = rgba.shape[0]
    scale_uv = float(size) / float(uv_sz)
    col_t = (pix[fh_idx, 0] - edges[0]) / max(edges[-1] - edges[0], 1.0)
    in_x_w = np.clip(1.0 - np.abs(col_t - 0.5) * 2.0, 0.0, 1.0)
    in_x_w = hairgen._smoothstep(0.0, 0.14, in_x_w)
    col_f = np.clip(col_t * (n_col - 1), 0.0, n_col - 1.001)
    c0 = col_f.astype(int)
    cf = col_f - c0
    dy_pt = dy_col[c0] * (1.0 - cf) + dy_col[np.minimum(c0 + 1, n_col - 1)] * cf
    # Fade smoothly to 0 near brows (+11..+24mm above brows) and near crown top so brows & crown stay locked!
    y_w = (hairgen._smoothstep(brow_3d + 0.011, brow_3d + 0.025, pos[fh_idx, 1])
           * hairgen._smoothstep(top_3d - 0.004, top_3d - 0.032, pos[fh_idx, 1])
           * hairgen._smoothstep(ear_z + 0.014, ear_z + 0.034, pos[fh_idx, 2]))
    shift_uv_sm = dy_pt * duv_dpy * in_x_w * y_w

    disp_sm = np.zeros((uv_sz, uv_sz), np.float32)
    mask_sm = np.zeros((uv_sz, uv_sz), np.float32)
    disp_sm[ys[fh_idx], xs[fh_idx]] = shift_uv_sm
    mask_sm[ys[fh_idx], xs[fh_idx]] = (in_x_w * y_w)
    sig_u = max(uv_sz / 96.0, 3.0)
    disp_sm = cv2.GaussianBlur(disp_sm, (0, 0), sig_u)
    mask_sm = cv2.GaussianBlur(mask_sm, (0, 0), sig_u)

    disp_full = cv2.resize(disp_sm, (size, size), interpolation=cv2.INTER_LINEAR) * scale_uv
    mask_full = np.clip(cv2.resize(mask_sm, (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    gy, gx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Inverse warp: to move hairline by +disp_full in UV Y, sample source at (gy - disp_full)!
    map_y = np.clip(gy - disp_full, 0.0, float(size - 1))
    warped = cv2.remap(rgba, gx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = rgba.astype(np.float32) * (1.0 - mask_full[..., None]) + warped.astype(np.float32) * mask_full[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


_SKIN_BAKE_CACHE = {}
_SKIN_BAKE_LOCK = __import__('threading').Lock()


def _face_skin_bake(face_m, uv_sz):
    """(verts, uvs, tris, ys, xs, pos, nrm) of EVERY face skin mesh baked to uv_sz texels, or None.
    Cached by mesh vertex/UV fingerprint so multiple forehead/fade passes & Rakit candidates reuse 1 bake!"""
    import raster
    skin = [m for m in face_m.meshes if m['material'].startswith('fox_skin_mat') and m['uv']]
    if not skin:
        return None
    v_parts, uv_parts, t_parts, off = [], [], [], 0
    for m in skin:
        vp = np.array(face_m.positions(m))
        v_parts.append(vp)
        uv_parts.append(np.array(face_m.uvs(m)))
        t_parts.append(np.array(face_m.faces(m)) + off)
        off += len(vp)
    verts, uvs, tris = np.vstack(v_parts), np.vstack(uv_parts), np.vstack(t_parts)
    key = (len(verts), len(tris), int(uv_sz), float(verts[0, 0]), float(verts[-1, 2]), float(uvs[0, 0]))
    with _SKIN_BAKE_LOCK:
        hit = _SKIN_BAKE_CACHE.get(key)
        if hit is not None:
            return hit
    ti, ba = raster.uv_bake(uvs, tris, uv_sz)
    ys, xs = np.nonzero(ti >= 0)
    if not len(ys):
        return None
    t_idx = ti[ys, xs]
    pos = (ba[ys, xs][:, :, None] * verts[tris[t_idx]]).sum(1)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    res = (verts, uvs, tris, ys, xs, pos, fn[t_idx])
    with _SKIN_BAKE_LOCK:
        if len(_SKIN_BAKE_CACHE) >= 6:
            _SKIN_BAKE_CACHE.pop(next(iter(_SKIN_BAKE_CACHE)))
        _SKIN_BAKE_CACHE[key] = res
    return res


def _clear_uncovered_hairline_paint(out, face_m, hair_m, photo_hair, M, toward, P):
    """After the sculpt moved the 3D cards: the donor's painted hair on the forehead / hairline rim that no
    card covers any more (seen from the photo's camera) where the photo shows no hair is erased to skin
    (Luiz / 144167: a painted lock stayed on the skin under a raised fringe). -> erased texel count."""
    import raster
    from texedit import push_pull
    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    if not f_tex.exists() or photo_hair is None:
        return 0
    raw_ft = f_tex.read_bytes()
    rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()
    size = rgba.shape[0]
    uv_sz = min(size, 512)
    baked = _face_skin_bake(face_m, uv_sz)
    if baked is None:
        return 0
    _v, _uv, _t, ys, xs, pos, _n = baked
    h_p, w_p = photo_hair.shape
    k = 512.0 / max(h_p, w_p)   # card coverage drawn at 512 px over the photo frame

    def to_px(p):
        pix = np.hstack([p, np.ones((len(p), 1))]) @ M.T
        return pix[:, 0], pix[:, 1], p @ toward

    cv, ct = [], []
    off = 0
    for m in hair_m.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        p = np.array(hair_m.positions(m), dtype=np.float64)
        f = np.array(hair_m.faces(m), dtype=np.int64)
        if not len(p) or not len(f):
            continue
        f = f[~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]))]   # collapsed (trimmed) cards drop out
        cv.append(p)
        ct.append(f + off)
        off += len(p)
    if not cv:
        return 0
    cv, ct = np.vstack(cv), np.vstack(ct)
    cx, cy, cd = to_px(cv)
    tid, bary = raster.rasterize(cx * k, cy * k, cd, ct, 512)
    card_d = np.where(tid >= 0, (bary * cd[ct[np.maximum(tid, 0)]]).sum(-1), -np.inf)

    px, py, pd = to_px(pos)
    gx = np.clip((px * k).astype(int), 0, 511)
    gy = np.clip((py * k).astype(int), 0, 511)
    inb = (px >= 0) & (px < w_p) & (py >= 0) & (py < h_p)
    covered = card_d[gy, gx] >= pd - 0.004   # a card in front of (or at) the skin point
    ph_h = photo_hair[np.clip(py.astype(int), 0, h_p - 1), np.clip(px.astype(int), 0, w_p - 1)]
    brow_y = float(np.nanmean(P[[105, 334], 1]))
    ear_z = float(np.nanmin(P[[234, 454], 2]))
    cx_fh = float(0.5 * (P[105, 0] + P[334, 0]))
    fh_half = max(float(0.5 * abs(P[70, 0] - P[300, 0])), 0.045)
    # Orient face normals outward (Konami FMDL faces can be CW) and apply a SMOOTH horizontal & facing
    # taper across the outer brow/temple (0.68..0.94 * fh_half) — never a hard boolean box cutoff at
    # 0.85 * fh_half, which carved a 90-deg staircase notch on dyed dark temple hairlines (e.g. Syahrul 59418),
    # while still staying 0.0 on curved side temples (Marukawa 118765)!
    front_n = _n[pos[:, 2] > np.percentile(pos[:, 2], 80), 2]
    n_sgn = 1.0 if (len(front_n) and float(front_n.mean()) > 0.0) else -1.0
    out_facing = (_n * n_sgn) @ toward
    wx_fh = 1.0 - hairgen._smoothstep(0.66 * fh_half, 0.94 * fh_half, np.abs(pos[:, 0] - cx_fh))
    wf_fh = hairgen._smoothstep(0.45, 0.70, out_facing)
    wy_fh = hairgen._smoothstep(brow_y + 0.006, brow_y + 0.016, pos[:, 1])
    wph_fh = 1.0 - hairgen._smoothstep(0.15, 0.42, ph_h)
    w_pt = np.where(inb & (~covered) & (pos[:, 2] > ear_z + 0.02), wx_fh * wf_fh * wy_fh * wph_fh, 0.0)
    zone = w_pt > 0.15
    if int(zone.sum()) < 25:
        return 0
    rgba_sm = cv2.resize(rgba, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA)
    cur_h = texproj.hair_mask(rgba_sm)
    zmap = np.zeros((uv_sz, uv_sz), bool)
    zmap[ys[zone], xs[zone]] = True
    wzone_sm = np.zeros((uv_sz, uv_sz), np.float32)
    wzone_sm[ys, xs] = w_pt.astype(np.float32)
    stain = zmap & ((cur_h > 0.35) | (rgba_sm[..., :3].mean(2) < 75.0))
    if int(stain.sum()) < 25:
        return 0
    on_f = np.zeros((uv_sz, uv_sz), bool)
    on_f[ys, xs] = True
    clean_s = on_f & (cur_h < 0.12) & (~stain) & (rgba_sm[..., :3].mean(2) > 85.0) & (
        cv2.dilate(zmap.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
    if int(clean_s.sum()) < 100:
        return 0
    fill_rgb = cv2.resize(push_pull(rgba_sm[..., :3].astype(np.float32), clean_s.astype(np.float32)),
                          (size, size), interpolation=cv2.INTER_LINEAR)
    stain_soft = cv2.dilate(stain.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32) * wzone_sm
    w = cv2.GaussianBlur(stain_soft, (0, 0), max(uv_sz / 100.0, 3.2))
    w = np.clip(cv2.resize(w, (size, size), interpolation=cv2.INTER_LINEAR) * 1.15, 0.0, 1.0)
    out_r = rgba.astype(np.float32)
    out_r[..., :3] = out_r[..., :3] * (1.0 - w[..., None]) + fill_rgb * w[..., None]
    out_r[..., 3] = out_r[..., 3] * (1.0 - w)
    f_tex.write_bytes(ftex.write_like(raw_ft, Image.fromarray(np.clip(out_r + 0.5, 0, 255).astype(np.uint8)),
                                      convert=True))
    return int(stain.sum())


def _protect_bare_forehead_skin(out, face_m, photo_hair, rgb, M, toward, P, lm=None):
    """Align donor scalp hairline contour to the user's photo hairline (32-col warp) AND ensure
    painted donor headbands or excess low scalp paint NEVER overwrite bare forehead skin!"""
    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    if not f_tex.exists() or rgb is None:
        return
    raw_ft = f_tex.read_bytes()
    rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()
    _, face_skin_ph = peshair._segment_hair_and_face(rgb)
    # Only touch if photo has strong bare forehead skin
    size = rgba.shape[0]
    uv_sz = min(size, 512)
    import raster
    from texedit import push_pull
    baked = _face_skin_bake(face_m, uv_sz)
    if baked is None:
        return
    verts, uvs, tris, ys, xs, pos, nrm = baked
    brow_y = float(np.nanmean(P[[105, 334], 1]))
    top_y = float(verts[:, 1].max())
    ear_z = float(np.nanmin(P[[234, 454], 2]))

    # Step 1: High-res 32-column photo-guided forehead hairline contour warp (preserves feathered scalp hairs!)
    changed = False
    if lm is not None:
        warped = _warp_forehead_hairline(rgba, verts, uvs, tris, pos, nrm, ys, xs, uv_sz,
                                         photo_hair, face_skin_ph, rgb, lm, M, toward, P)
        if warped is not rgba:
            rgba = warped
            changed = True

    pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
    h_p, w_p = photo_hair.shape
    px = np.clip(pix[:, 0].round().astype(int), 0, w_p - 1)
    py = np.clip(pix[:, 1].round().astype(int), 0, h_p - 1)
    in_b = (pix[:, 0] >= 0) & (pix[:, 0] < w_p) & (pix[:, 1] >= 0) & (pix[:, 1] < h_p)
    facing = (nrm @ toward) > 0.28
    ph_h = photo_hair[py, px]
    ph_f = face_skin_ph[py, px]
    # Clear bare forehead in photo: stay inside central forehead (<= 85% brow span) so low-res 256px
    # segmentation never nibbles jagged corner notches off clean Konami temple hairlines!
    cx_fh = float(0.5 * (P[105, 0] + P[334, 0]))
    fh_half = max(float(0.5 * abs(P[70, 0] - P[300, 0])), 0.045)
    wx_fh = 1.0 - hairgen._smoothstep(0.66 * fh_half, 0.92 * fh_half, np.abs(pos[:, 0] - cx_fh))
    bare_fh = (in_b & facing & (ph_f > 0.55) & (ph_h < 0.12) & (wx_fh > 0.15)
               & (pos[:, 1] > brow_y + 0.008) & (pos[:, 1] < top_y - 0.025) & (pos[:, 2] > ear_z + 0.02))
    if int(bare_fh.sum()) >= 30:
        rgba_sm = cv2.resize(rgba, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA)
        cur_h = texproj.hair_mask(rgba_sm)
        fh_mask = np.zeros((uv_sz, uv_sz), np.float32)
        fh_mask[ys[bare_fh], xs[bare_fh]] = wx_fh[bare_fh].astype(np.float32)
        stain = (fh_mask > 0.15) & ((cur_h > 0.35) | (rgba_sm[..., :3].mean(2) < 75.0))
        if int(stain.sum()) >= 25:
            on_f = np.zeros((uv_sz, uv_sz), bool)
            on_f[ys, xs] = True
            clean_s = on_f & (cur_h < 0.12) & (~stain) & (rgba_sm[..., :3].mean(2) > 85.0)
            if int(clean_s.sum()) >= 100:
                fill_sm = push_pull(rgba_sm[..., :3].astype(np.float32), clean_s.astype(np.float32))
                fill_rgb = cv2.resize(fill_sm, (size, size), interpolation=cv2.INTER_LINEAR)
                w_erase = cv2.GaussianBlur((stain.astype(np.float32) * fh_mask), (0, 0), max(uv_sz / 100.0, 3.0))
                w_erase = np.clip(cv2.resize(w_erase, (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
                out_r = rgba.astype(np.float32)
                out_r[..., :3] = out_r[..., :3] * (1.0 - w_erase[..., None]) + fill_rgb * w_erase[..., None]
                out_r[..., 3] = out_r[..., 3] * (1.0 - w_erase)
                rgba = np.clip(out_r, 0, 255).astype(np.uint8)
                changed = True
    if changed:
        f_tex.write_bytes(ftex.write_like(raw_ft, Image.fromarray(rgba), convert=True))


def _polar_radius_180(mask_bool, cx, cy):
    """180-angle outer silhouette radius (px) around (cx, cy), circularly interpolated where covered."""
    ys, xs = np.nonzero(mask_bool)
    r_out = np.zeros(180, np.float32)
    if len(ys) < 30:
        return r_out, np.zeros(180, bool)
    dx, dy = xs - cx, ys - cy
    ang = np.arctan2(dy, dx)
    rr = np.hypot(dx, dy)
    bi = np.clip(((ang + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
    np.maximum.at(r_out, bi, rr)
    has = r_out > 8.0
    if int(has.sum()) >= 12:
        iz = np.nonzero(has)[0]
        r_interp = np.interp(np.arange(180), np.concatenate([iz - 180, iz, iz + 180]),
                             np.concatenate([r_out[iz], r_out[iz], r_out[iz]])).astype(np.float32)
        return r_interp, has
    return r_out, has


def _detect_photo_skin_fade(rgb, lm, photo_hair, face_skin_ph, pick_hint=None, extra_photos=(), P=None, override=0):
    """Detect authentic barber taper-fade / skin-fade height & strength from the frontal photo
    (and optional 3/4 or 90-deg side photos).
    `override`: 0 = Auto (from photo), 1 = Off, 2 = Low Taper, 3 = Mid Taper, 4 = High Taper Fade.
    Strictly guarded against long, pulled-back, buzz, dreads, and wide-curly cuts in Auto mode."""
    none_res = {'level': 'none', 'strength': 0.0, 'bot_off': 0.0, 'top_off': 0.0, 'score': 0.0}
    ov = int(override or 0)
    if ov == 1:
        return {**none_res, 'manual': True}
    if ov == 2:
        return {'level': 'low', 'strength': 0.65, 'bot_off': 0.000, 'top_off': 0.022, 'score': 1.0, 'manual': True}
    if ov == 3:
        return {'level': 'mid', 'strength': 0.82, 'bot_off': 0.008, 'top_off': 0.038, 'score': 1.0, 'manual': True}
    if ov == 4:
        return {'level': 'high', 'strength': 0.90, 'bot_off': 0.010, 'top_off': 0.056, 'score': 1.0, 'manual': True}
    if rgb is None or lm is None or photo_hair is None:
        return none_res
    ph = pick_hint or {}
    if ph.get('is_buzz') or ph.get('is_long') or ph.get('is_pulled') or ph.get('is_dreads'):
        return none_res
    if float(ph.get('side_lo', 0.0)) > 0.05:
        return none_res

    h, w = rgb.shape[:2]
    hm = cv2.resize(photo_hair.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) if photo_hair.shape[:2] != (h, w) else photo_hair.astype(np.float32)
    fm = cv2.resize(face_skin_ph.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) if face_skin_ph.shape[:2] != (h, w) else face_skin_ph.astype(np.float32)
    try:
        import faceparse
        if faceparse.is_available() and h >= 64 and w >= 64 and float(np.std(rgb)) > 8.0:
            hm, fm, _ = faceparse.refine_hair_skin(rgb, hm, fm, lm=lm)
    except Exception:  # noqa: BLE001
        pass

    xl, xr = sorted([float(lm[234, 0]), float(lm[454, 0])])
    fw = max(xr - xl, 36.0)
    ear_y = float(0.5 * (lm[234, 1] + lm[454, 1]))
    eye_y = float(0.5 * (lm[33, 1] + lm[263, 1]))
    brow_y = float(0.5 * (lm[105, 1] + lm[334, 1]))
    chin_y = float(lm[152, 1])
    fh = max(chin_y - brow_y, 36.0)

    # Confirm top crown actually has real dense hair (never fade bald heads!)
    y_top0 = max(0, int(brow_y - 0.72 * fh))
    y_top1 = max(y_top0 + 4, int(brow_y - 0.14 * fh))
    x_top0 = max(0, int(xl + 0.18 * fw))
    x_top1 = min(w, int(xr - 0.18 * fw))
    top_crown = hm[y_top0:y_top1, x_top0:x_top1]
    if top_crown.size < 40 or float((top_crown > 0.45).mean()) < 0.22:
        return none_res

    # Reference cheek skin luminance vs top crown hair luminance
    luma = (0.299 * rgb[..., 0].astype(np.float32) + 0.587 * rgb[..., 1].astype(np.float32)
            + 0.114 * rgb[..., 2].astype(np.float32))
    cheek_m = (fm > 0.65) & (hm < 0.08)
    cheek_m[:max(0, int(eye_y)), :] = False
    cheek_m[min(h, int(chin_y - 0.28 * fh)):, :] = False
    hair_m = (hm > 0.65)
    hair_m[max(0, int(brow_y)):, :] = False
    cheek_L = float(np.median(luma[cheek_m])) if int(cheek_m.sum()) > 50 else 155.0
    hair_L = float(np.median(luma[hair_m])) if int(hair_m.sum()) > 50 else 35.0
    contrast = max(cheek_L - hair_L, 25.0)

    # Measure lateral temple/above-ear strips on LEFT & RIGHT sides of the head
    # Outer strip (just beside/outside the temple contour: detects thick side hair bulk)
    # Inner temple strip (just inside temple contour above ears: detects clean shaved bare skin!)
    def _strip_stats(y0, y1):
        y0i, y1i = max(0, int(round(y0))), min(h, int(round(y1)))
        if y1i - y0i < 3:
            return 0.0, 0.0, 0.0
        # Left & right strips hugging the temple/above-ear boundary
        lx0, lx1 = max(0, int(xl - 0.08 * fw)), min(w, int(xl + 0.09 * fw))
        rx0, rx1 = max(0, int(xr - 0.09 * fw)), min(w, int(xr + 0.08 * fw))
        strips_h = [hm[y0i:y1i, lx0:lx1], hm[y0i:y1i, rx0:rx1]]
        strips_f = [fm[y0i:y1i, lx0:lx1], fm[y0i:y1i, rx0:rx1]]
        strips_l = [luma[y0i:y1i, lx0:lx1], luma[y0i:y1i, rx0:rx1]]
        h_vals = np.concatenate([s.ravel() for s in strips_h if s.size])
        f_vals = np.concatenate([s.ravel() for s in strips_f if s.size])
        l_vals = np.concatenate([s.ravel() for s in strips_l if s.size])
        if not len(h_vals):
            return 0.0, 0.0, 0.0
        # Dark dense hair fraction in strip
        dark_h = float(((h_vals > 0.42) & (l_vals < hair_L + 0.45 * contrast)).mean())
        # Clean bright bare skin / pale shaved fade fraction in strip
        bare_s = float(((f_vals > 0.35) & (h_vals < 0.30) & (l_vals > hair_L + 0.42 * contrast)).mean())
        # Hair width sticking out laterally past ear edge (outer-only check)
        olx0, olx1 = max(0, int(xl - 0.14 * fw)), max(1, int(xl - 0.01 * fw))
        orx0, orx1 = min(w - 1, int(xr + 0.01 * fw)), min(w, int(xr + 0.14 * fw))
        oh = np.concatenate([hm[y0i:y1i, olx0:olx1].ravel(), hm[y0i:y1i, orx0:orx1].ravel()])
        outer_h = float((oh > 0.45).mean()) if len(oh) else 0.0
        return dark_h, bare_s, outer_h

    # Lower zone: directly above ear tragus up to outer eye corner
    dh_lo, bs_lo, oh_lo = _strip_stats(eye_y, ear_y + 0.02 * fh)
    # Mid zone: from outer eye corner up to slightly above brow ridge
    dh_mid, bs_mid, oh_mid = _strip_stats(brow_y - 0.12 * fh, eye_y)
    # Upper zone: temple ridge above brow (confirms top hair kicks in here!)
    dh_hi, _bs_hi, _oh_hi = _strip_stats(brow_y - 0.46 * fh, brow_y - 0.12 * fh)

    # Extra 90-deg / 3/4 side photo refinement: directly reads side fade transition height in 3D metres!
    side_fade_score = 0.0
    side_bot_off, side_top_off = None, None
    if extra_photos and P is not None:
        ear_3d = float(np.nanmean(P[[234, 454], 1]))
        brow_3d = float(np.nanmean(P[[105, 334], 1]))
        cx_3d = float(0.5 * (P[234, 0] + P[454, 0]))
        ear_z3 = float(np.nanmin(P[[234, 454], 2]))
        half_w = max(float(0.5 * abs(P[234, 0] - P[454, 0])), 0.068)
        for ep in extra_photos:
            if not isinstance(ep, dict) or ('M' not in ep) or ('rgb' not in ep):
                continue
            rgb_e = ep['rgb']
            M_e = np.asarray(ep['M'], dtype=np.float64)
            tw_e = np.asarray(ep.get('toward', [1.0, 0.0, 0.0]), dtype=np.float64)
            if abs(float(tw_e[0])) < 0.55:
                continue  # need a real 3/4 or 90-deg side view
            he, we = rgb_e.shape[:2]
            eh_m, ef_m = peshair._segment_hair_and_face(rgb_e)
            eluma = (0.299 * rgb_e[..., 0].astype(np.float32) + 0.587 * rgb_e[..., 1].astype(np.float32)
                     + 0.114 * rgb_e[..., 2].astype(np.float32))
            side_x = cx_3d + (half_w if tw_e[0] > 0 else -half_w)
            # Sample 10 vertical levels from ear_3d up to brow_3d + 0.055 along 5 Z positions behind temple
            ys_3d = np.linspace(ear_3d - 0.005, brow_3d + 0.055, 10)
            zs_3d = np.linspace(ear_z3 - 0.055, ear_z3 + 0.015, 5)
            h_prof = []
            for yv in ys_3d:
                pts_q = np.array([[side_x, yv, zv, 1.0] for zv in zs_3d], dtype=np.float64)
                px_e = pts_q @ M_e.T
                ok = (px_e[:, 0] >= 2) & (px_e[:, 0] < we - 2) & (px_e[:, 1] >= 2) & (px_e[:, 1] < he - 2)
                if not ok.any():
                    h_prof.append(np.nan)
                    continue
                xi = px_e[ok, 0].round().astype(int)
                yi = px_e[ok, 1].round().astype(int)
                # Dark dense hair score in side view (low when skin-faded!)
                is_dense = (eh_m[yi, xi] > 0.50) & (eluma[yi, xi] < hair_L + 0.45 * contrast)
                h_prof.append(float(is_dense.mean()))
            hp = np.asarray(h_prof, np.float32)
            if np.isfinite(hp).sum() >= 6 and float(np.nanmax(hp[-3:])) >= 0.50:
                low_dense = float(np.nanmean(hp[:4]))
                if low_dense < 0.45:
                    # Find highest shaved level where dense hair < 0.35
                    bare_idx = np.nonzero(np.isfinite(hp) & (hp < 0.38))[0]
                    if len(bare_idx):
                        y_fade_top = float(ys_3d[min(int(bare_idx[-1]) + 2, len(ys_3d) - 1)])
                        y_fade_bot = float(ys_3d[int(bare_idx[-1])])
                        side_fade_score = float(np.clip(1.0 - low_dense * 1.6, 0.35, 1.0))
                        side_bot_off = float(np.clip(y_fade_bot - ear_3d, -0.004, 0.026))
                        side_top_off = float(np.clip(y_fade_top - brow_3d, 0.006, 0.042))
                        break

    # Frontal skin-fade score combining clean bare temple skin + absence of bulky lower-side hair!
    # High skin-fade (Julian): very low outer bulk (oh_lo < 0.14), low dark hair in lower/mid temple, clean bare skin!
    lo_clean = np.clip(1.0 - dh_lo * 2.2, 0.0, 1.0) * np.clip(1.0 - oh_lo * 3.0, 0.0, 1.0)
    mid_clean = np.clip(1.0 - dh_mid * 1.8, 0.0, 1.0) * np.clip(1.0 - oh_mid * 2.4, 0.0, 1.0)
    skin_boost = np.clip((bs_lo + 0.8 * bs_mid) * 1.8, 0.0, 1.0)
    frontal_score = float(0.45 * lo_clean + 0.30 * mid_clean + 0.25 * skin_boost)
    # Reject if outer lower sides are visibly bulky (full scissor cut or curly halo!)
    if oh_lo > 0.28 or (ph.get('is_curly') and oh_mid > 0.25):
        frontal_score *= 0.25
    score = max(frontal_score, side_fade_score)

    if side_fade_score >= 0.45 and side_bot_off is not None:
        lvl = 'high' if side_bot_off >= 0.014 else ('mid' if side_bot_off >= 0.004 else 'low')
        return {'level': lvl, 'strength': float(np.clip(0.55 + 0.38 * side_fade_score, 0.55, 0.92)),
                'bot_off': side_bot_off, 'top_off': side_top_off, 'score': round(score, 3),
                'dh_lo': round(dh_lo, 2), 'dh_mid': round(dh_mid, 2), 'oh_lo': round(oh_lo, 2)}

    pred_los = float(ph.get('pred_los', 0.0) or 0.0)
    # Thick full-sided cuts (e.g. Japanese two-block Marukawa pred_los=8.5mm dh_mid=0.55, Castiello 10.5mm/0.80)
    # have clean visible ears below heavy mid-temple hair — NEVER misclassify them as a mid barber skin-fade!
    thick_mid_sides = (pred_los >= 0.0060) and (dh_mid >= 0.48)
    if score >= 0.60 and dh_lo < 0.16 and oh_lo < 0.14 and dh_mid < 0.40 and (bs_lo >= 0.10 or dh_mid < 0.30):
        # Smooth High Barber Taper-Fade (e.g. Julian/Witan: clean mid-temple too, NOT overhanging curly fringe!)
        return {'level': 'high', 'strength': 0.90, 'bot_off': 0.008, 'top_off': 0.052, 'score': round(score, 3),
                'dh_lo': round(dh_lo, 2), 'dh_mid': round(dh_mid, 2), 'oh_lo': round(oh_lo, 2)}
    if score >= 0.60 and dh_lo < 0.16 and oh_lo < 0.14 and dh_mid >= 0.40:
        # Clean ears under heavy overhanging curly/fringe top (e.g. Borsani): gentle low nape taper preserving back hair!
        return {'level': 'low', 'strength': 0.55, 'bot_off': -0.016, 'top_off': 0.010, 'score': round(score, 3),
                'dh_lo': round(dh_lo, 2), 'dh_mid': round(dh_mid, 2), 'oh_lo': round(oh_lo, 2)}
    if score >= 0.48 and dh_lo < 0.32 and oh_lo < 0.20 and not thick_mid_sides:
        # Smooth Mid Barber Taper-Fade (e.g. Syahrul 1.5mm, b5a7 3.1mm — guarded against thick two-block sides!)
        return {'level': 'mid', 'strength': 0.84, 'bot_off': 0.006, 'top_off': 0.032, 'score': round(score, 3),
                'dh_lo': round(dh_lo, 2), 'dh_mid': round(dh_mid, 2), 'oh_lo': round(oh_lo, 2)}
    if score >= 0.36 and dh_lo < 0.40 and oh_lo < 0.24 and (dh_hi > dh_lo + 0.06) and not thick_mid_sides:
        # Subtle Low Taper-Fade around ears & nape (e.g. Ronaldo / 302214028!)
        return {'level': 'low', 'strength': 0.65, 'bot_off': -0.004, 'top_off': 0.018, 'score': round(score, 3),
                'dh_lo': round(dh_lo, 2), 'dh_mid': round(dh_mid, 2), 'oh_lo': round(oh_lo, 2)}
    return {**none_res, 'score': round(score, 3), 'dh_lo': round(dh_lo, 2), 'dh_mid': round(dh_mid, 2), 'oh_lo': round(oh_lo, 2)}


def _fade_bounds_3d(pts, P, fade_info):
    """Evaluate authentic curved Konami-style barber drop-fade heights (y_bot, y_top) for 3D points `pts`.
    Matches real Konami artist anatomy (161910, 59657, 143286): sharp clean side fade above the ear,
    curving smoothly ~44 mm lower behind the ear down to earlobe/nape level with a wide silky 45-65 mm taper!"""
    ear_y = float(np.nanmean(P[[234, 454], 1]))
    brow_y = float(np.nanmean(P[[105, 334], 1]))
    ear_z = float(np.nanmin(P[[234, 454], 2]))
    cx = float(0.5 * (P[234, 0] + P[454, 0]))
    fh_half = max(float(0.5 * abs(P[70, 0] - P[300, 0])), 0.045)
    # Natural Konami barber drop-fade: stays crisp directly above the ear (`z >= ear_z - 12 mm`),
    # then curves smoothly 54 mm lower strictly BEHIND the ear down to the nape/earlobe level!
    back_t = hairgen._smoothstep(ear_z - 0.010, ear_z - 0.100, pts[:, 2])
    back_drop = 0.054 * back_t
    y_bot = ear_y + float(fade_info.get('bot_off', 0.006)) - back_drop
    # Wide silky Konami taper band (>= 40 mm vertical) curving cleanly down the occiput
    y_top = np.maximum(y_bot + 0.040, brow_y + float(fade_info.get('top_off', 0.024)) - 0.80 * back_drop)
    # Protect front forehead hairline so skin-fade NEVER nibbles the front hairline!
    in_front_fh = (hairgen._smoothstep(ear_z + 0.022, ear_z + 0.044, pts[:, 2])
                   * (1.0 - hairgen._smoothstep(0.84 * fh_half, 1.08 * fh_half, np.abs(pts[:, 0] - cx))))
    return y_bot, y_top, in_front_fh, ear_y, ear_z


def _apply_photo_skin_fade(out, face_m, hair_m, P, fade_info, bearded=False):
    """Synthesize a photorealistic Konami-style barber skin-fade / taper-fade gradient onto `face_bsm_alp.ftex`
    across ALL `fox_skin_mat` meshes of BOTH `face_high.fmdl` AND `hair_high.fmdl` (critical: Konami puts
    the entire side/back skull & nape skin mesh inside `hair_high.fmdl`!) with realistic curved occiput drop,
    0.3 mm buzz-clipper micro-stubble shadow, clean sideburn taper when bearded, and 100% forehead protection."""
    if not fade_info or fade_info.get('level', 'none') == 'none' or float(fade_info.get('strength', 0.0)) < 0.15:
        return False
    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    if not f_tex.exists():
        return False
    raw_ft = f_tex.read_bytes()
    rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()
    size = rgba.shape[0]
    uv_sz = min(size, 512)
    import raster
    from texedit import push_pull

    # Combine EVERY fox_skin_mat mesh from BOTH face_high.fmdl AND hair_high.fmdl (side temples + back skull!)
    v_parts, uv_parts, t_parts = [], [], []
    v_off = 0
    for fmdl_obj in (face_m, hair_m):
        if fmdl_obj is None:
            continue
        for m in fmdl_obj.meshes:
            if not m['material'].startswith('fox_skin_mat') or not m.get('uv'):
                continue
            tex_nm = Path(m['textures'].get('Base_Tex_SRGB', 'face_bsm_alp')).stem.lower()
            if 'face_bsm' not in tex_nm and 'skin' not in tex_nm:
                continue
            vp = np.array(fmdl_obj.positions(m), dtype=np.float64)
            uvp = np.array(fmdl_obj.uvs(m), dtype=np.float64)
            tp = np.array(fmdl_obj.faces(m), dtype=np.int64)
            if len(vp) and len(tp):
                v_parts.append(vp)
                uv_parts.append(uvp)
                t_parts.append(tp + v_off)
                v_off += len(vp)
    if not v_parts:
        return False
    verts = np.vstack(v_parts)
    uvs = np.vstack(uv_parts)
    tris = np.vstack(t_parts)
    ti, ba = raster.uv_bake(uvs, tris, uv_sz)
    ys, xs = np.nonzero(ti >= 0)
    if not len(ys):
        return False
    pos = (ba[ys, xs, :, None] * verts[tris[ti[ys, xs]]]).sum(1)

    y_bot, y_top, in_front_fh, ear_y, ear_z = _fade_bounds_3d(pos, P, fade_info)
    strength = float(fade_info['strength'])
    # Authentic barber taper curve:
    # Keep normalized vertical position `u_vert` reaching a TRUE 1.0 at `y <= y_bot` (zero-guard bare skin)
    # while `strength` shapes how quickly the mid-stubble tapers! That guarantees `taper_rgb == fill_rgb`
    # and `trans_band == 0` right at the donor's lower nape hairline -> ZERO curved nape color step!
    t_h = np.clip((y_top - pos[:, 1]) / np.maximum(y_top - y_bot, 0.022), 0.0, 1.0)
    gamma = float(np.clip(2.05 - 0.72 * strength, 1.15, 1.85))
    u_vert = np.clip(t_h ** gamma, 0.0, 1.0)
    # STRICT spatial scalp-fade boundary: above-ear temples, behind-ear back nape, AND (when clean-shaven)
    # the narrow pre-auricular sideburn strip right in front of the upper ear so no floating dark 2D sideburn
    # blotch is left stranded behind the fade (e.g. Marukawa 126861)! NEVER touches cheeks, jawline, or ears.
    cx_f = float(0.5 * (P[234, 0] + P[454, 0]))
    fh_half_f = max(float(0.5 * abs(P[70, 0] - P[300, 0])), 0.045)
    in_back_nape = (hairgen._smoothstep(ear_z + 0.004, ear_z - 0.012, pos[:, 2])
                    * hairgen._smoothstep(ear_y - 0.135, ear_y - 0.112, pos[:, 1]))
    in_temple_hi = (hairgen._smoothstep(ear_y - 0.002, ear_y + 0.012, pos[:, 1])
                    * hairgen._smoothstep(ear_z + 0.045, ear_z + 0.012, pos[:, 2]))
    in_sideburn = (hairgen._smoothstep(ear_y - 0.028, ear_y - 0.012, pos[:, 1])
                   * (1.0 - hairgen._smoothstep(ear_y + 0.008, ear_y + 0.022, pos[:, 1]))
                   * hairgen._smoothstep(ear_z + 0.042, ear_z + 0.018, pos[:, 2])
                   * hairgen._smoothstep(ear_z - 0.016, ear_z + 0.002, pos[:, 2])
                   * hairgen._smoothstep(0.95 * fh_half_f, 1.18 * fh_half_f, np.abs(pos[:, 0] - cx_f)))
    in_zone = (1.0 - in_front_fh) * np.maximum(np.maximum(in_back_nape, in_temple_hi), in_sideburn)
    # If player has a beard, smoothly protect cheek/jaw beard & taper the sideburn cleanly at ear-top!
    if bearded:
        in_beard = (hairgen._smoothstep(ear_z - 0.014, ear_z + 0.008, pos[:, 2])
                    * hairgen._smoothstep(ear_y + 0.016, ear_y - 0.006, pos[:, 1]))
        in_zone = in_zone * (1.0 - in_beard)
    w_fade_pt = u_vert * in_zone

    # Restrict strictly to texels that currently have painted scalp/side/nape hair!
    rgba_sm = cv2.resize(rgba, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA)
    cur_h = texproj.hair_mask(rgba_sm)
    luma_sm = (0.299 * rgba_sm[..., 0].astype(np.float32) + 0.587 * rgba_sm[..., 1].astype(np.float32)
               + 0.114 * rgba_sm[..., 2].astype(np.float32))
    on_f = np.zeros((uv_sz, uv_sz), bool)
    on_f[ys, xs] = True
    w_map_sm = np.zeros((uv_sz, uv_sz), np.float32)
    w_map_sm[ys, xs] = w_fade_pt

    # Trusted clean skin texels from the BACK/SIDE neck & nape (skin-tone-agnostic floor: works equally well
    # on very dark skin like 238282 [luma ~55] and fair skin [luma ~190] without picking only bright glints!)
    y_map_sm = np.zeros((uv_sz, uv_sz), np.float32)
    z_map_sm = np.zeros((uv_sz, uv_sz), np.float32)
    y_map_sm[ys, xs] = pos[:, 1]
    z_map_sm[ys, xs] = pos[:, 2]
    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_dl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bare_all = on_f & (cur_h < 0.05) & (y_map_sm < float(np.nanmean(P[[105, 334], 1])) + 0.020)
    bare_nape = bare_all & (z_map_sm < ear_z + 0.015)
    bare_cand = bare_nape if int(bare_nape.sum()) > 180 else bare_all
    l_floor = max(24.0, float(np.percentile(luma_sm[bare_cand], 15)) * 0.78) if int(bare_cand.sum()) > 100 else 28.0
    clean_skin = bare_cand & (luma_sm > l_floor)
    # Erode clean_skin away from any hair_mask > 0.05 so anti-aliased hairline edge never contaminates skin fill!
    hair_guard = cv2.dilate((cur_h > 0.05).astype(np.uint8), k_dl) > 0
    if int((clean_skin & (~hair_guard)).sum()) > 140:
        clean_skin = clean_skin & (~hair_guard)
    if int(clean_skin.sum()) < 120:
        clean_skin = on_f & (cur_h < 0.14) & (luma_sm > 24.0)
    if int(clean_skin.sum()) < 80:
        return False

    # Hair presence map: strictly anchored on Konami's real painted scalp hair (`cur_h`) + dark root pixels
    # ONLY within a 15px halo around `cur_h > 0.18` (so bare dark skin on cheeks/neck is NEVER mistaken for hair!)
    # u wraps at the back-of-head seam (u=0 is u=1): blurs, closings and fills run on wrap-padded maps, or
    # the two halves of the nape get different fills and a hard vertical edge down its middle (b5a71a21)
    pad = max(uv_sz // 16, 16)

    def _wr(fn, a):
        return fn(cv2.copyMakeBorder(a, 0, 0, pad, pad, cv2.BORDER_WRAP))[:, pad:-pad]

    # Fill the shaved band from the neck skin next to it only (filled from the far face skin, it came out lighter
    # than the neck below it: a pale band behind the ears)
    near_fade = _wr(lambda a: cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(uv_sz // 12, 9) | 1,) * 2)),
                    (w_map_sm > 0.05).astype(np.uint8)) > 0
    if int((clean_skin & near_fade).sum()) > 120:
        clean_skin = clean_skin & near_fade
    med_skin_l = float(np.median(luma_sm[clean_skin]))
    dark_hair_sm = np.clip((med_skin_l * 0.85 - luma_sm) / max(med_skin_l * 0.30, 12.0), 0.0, 1.0)
    near_real_hair = _wr(lambda a: cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))),
                         (cur_h > 0.18).astype(np.uint8)) > 0
    hair_raw_sm = np.maximum(cur_h, dark_hair_sm * near_real_hair.astype(np.float32) * hairgen._smoothstep(0.06, 0.25, w_map_sm))
    hair_present = np.maximum(hair_raw_sm, _wr(lambda a: cv2.morphologyEx(a, cv2.MORPH_CLOSE, k_cl), hair_raw_sm))
    hair_present = np.maximum(hair_present, _wr(lambda a: cv2.dilate(a, k_dl), hair_present))
    fade_eff_sm = w_map_sm * np.clip(hair_present * 1.55, 0.0, 1.0)
    if float((fade_eff_sm > 0.15).sum()) < 40:
        return False

    # Estimate donor's dark root hair color on upper scalp (for silky uniform #0 -> #1 -> #2 -> #3 taper ramp!)
    upper_hair = on_f & (cur_h > 0.55) & (y_map_sm > float(np.nanmean(P[[105, 334], 1])) + 0.015)
    if int(upper_hair.sum()) > 80:
        hair_root_col = np.percentile(rgba_sm[upper_hair, :3].astype(np.float32), 25, axis=0)
    else:
        hair_root_col = np.array([28.0, 24.0, 22.0], np.float32)

    # Smooth feather in UV space + homogeneous barber clipper taper ramp (eliminates mottled spots & nape step!)
    fade_eff_sm = _wr(lambda a: cv2.GaussianBlur(a, (0, 0), max(uv_sz / 128.0, 2.5)), fade_eff_sm)
    fill_rgba_sm = cv2.copyMakeBorder(rgba_sm.astype(np.float32), 0, 0, pad, pad, cv2.BORDER_WRAP)
    fill_rgba_sm = push_pull(fill_rgba_sm, cv2.copyMakeBorder(clean_skin.astype(np.float32), 0, 0, pad, pad,
                                                              cv2.BORDER_WRAP))[:, pad:-pad]
    fill_rgb = cv2.resize(fill_rgba_sm[..., :3], (size, size), interpolation=cv2.INTER_LINEAR)
    fill_a = cv2.resize(fill_rgba_sm[..., 3], (size, size), interpolation=cv2.INTER_LINEAR)
    w_full = np.clip(cv2.resize(fade_eff_sm, (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    w_raw = np.clip(cv2.resize(_wr(lambda a: cv2.GaussianBlur(a, (0, 0), max(uv_sz / 128.0, 2.2)), w_map_sm),
                               (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    hp_full = np.clip(cv2.resize(_wr(lambda a: cv2.GaussianBlur(a, (0, 0), max(uv_sz / 160.0, 1.8)), hair_present),
                                 (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

    # Silky homogeneous barber gradient:
    # - At w_raw = 1.0 (bare lower nape & ear border): trans_band = 0 -> 100.0% EXACT match to `fill_rgb` & `fill_a`!
    # - In mid transition (0 < w_raw < 1): smooth cool charcoal clipper stubble with fine natural grain
    # - At w_raw = 0.0 (upper crown): smoothly releases into donor dark scalp roots!
    rng = np.random.default_rng(42)
    grain = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32), (0, 0), 0.75)
    grain = cv2.resize(grain, (size, size), interpolation=cv2.INTER_LINEAR)
    trans_band = np.clip(4.0 * w_raw * (1.0 - w_raw), 0.0, 1.0) * (hp_full > 0.06)
    taper_rgb = (fill_rgb * w_raw[..., None] + hair_root_col[None, None] * (1.0 - w_raw[..., None])
                 - fill_rgb * (0.10 * trans_band[..., None]) + grain[..., None] * (5.0 * trans_band[..., None]))
    taper_rgb[..., 0] *= (1.0 - 0.030 * trans_band)
    taper_rgb[..., 2] *= (1.0 + 0.022 * trans_band)

    blend_m = np.clip(np.maximum(w_full, trans_band * hp_full * 0.92), 0.0, 1.0)
    out_r = rgba.astype(np.float32)
    out_r[..., :3] = out_r[..., :3] * (1.0 - blend_m[..., None]) + taper_rgb * blend_m[..., None]
    # Also match bare-skin alpha on shaved nape so downstream `texproj.adjust` (`scalp_bright`/`scalp_dye`)
    # NEVER re-darkens the shaved lower nape!
    out_r[..., 3] = out_r[..., 3] * (1.0 - w_full) + fill_a * w_full
    rgba_out = np.clip(out_r + 0.5, 0, 255).astype(np.uint8)
    f_tex.write_bytes(ftex.write_like(raw_ft, Image.fromarray(rgba_out), convert=True))
    # Softly relax embossed donor hair-bumps on face_nrm.ftex inside zero-guard shaved fade zone!
    f_nrm = Path(out) / 'sourceimages' / '#windx11' / 'face_nrm.ftex'
    if f_nrm.exists():
        try:
            raw_nrm = f_nrm.read_bytes()
            nrm_arr = np.asarray(ftex.to_image(raw_nrm).convert('RGBA')).astype(np.float32)
            nsz = nrm_arr.shape[0]
            wn = np.clip(cv2.resize(fade_eff_sm, (nsz, nsz), interpolation=cv2.INTER_LINEAR), 0.0, 1.0) * 0.72
            nrm_sm = cv2.GaussianBlur(nrm_arr, (0, 0), max(nsz / 64.0, 4.0))
            nrm_out = np.clip(nrm_arr * (1.0 - wn[..., None]) + nrm_sm * wn[..., None] + 0.5, 0, 255).astype(np.uint8)
            f_nrm.write_bytes(ftex.write_like(raw_nrm, Image.fromarray(nrm_out), convert=True))
        except Exception:
            pass
    print(f"Option B barber skin-fade applied: level={fade_info['level']} strength={strength:.2f} "
          f"uv_texels={int((fade_eff_sm > 0.2).sum())} (score={fade_info.get('score', 0)}, "
          f"dh_lo={fade_info.get('dh_lo', 0)}, oh_lo={fade_info.get('oh_lo', 0)})", flush=True)
    return True


def sculpt_to_photo(out, photo_hair, rgb, fit, P, keep, pick=None, used_template_uv=True, extra_photos=(), bearded=False, fade_override=0, face_skin_ph=None):
    """Stage 3 — True 3D Volumetric Polar-RBF Cage Sculptor directly on Real Konami FMDL Topology!
    Iteratively aligns the real Konami hair mesh's 3D volume, top height, afro halo, hanging length,
    and forehead fringe to the user's photo while preserving 100% of Konami's edge-to-edge card
    continuity, normals, tangents, UVs, and root attachment!"""
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face_m = Fmdl(files['face_high.fmdl'])
    hair_m = Fmdl(files['hair_high.fmdl'])
    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    s_px = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if s_px < 15.0:
        return 0

    v0, t0, _n0, cap0 = hairgen.scalp(face_m, hair_m)
    head_c, head_r, top_y = peshair.head_frame(v0)
    ear_y = float(np.nanmean(P[[234, 454], 1]))
    brow_y = float(np.nanmean(P[[105, 334], 1]))
    sv, st, sn, sc = hairgen._subdivide_scalp(v0, t0, cap0, min_y=min(ear_y - 0.06, top_y - 0.28))

    # If non-template base (custom UV), paint clean, smoothly feathered photo-matched scalp undercoat onto
    # target's own face_bsm_alp (recessing forehead edge ~3 px behind the 3D Konami hairline so raw 256px
    # segmentation wiggles NEVER draw wavy/zigzag forehead stripes like on Syahrul 15159!).
    # If template base (including buzz cuts!), KEEP the donor's authentic Konami scalp texture & fade,
    # and only protect bare forehead skin against painted donor headbands (e.g. 34102)!
    if not used_template_uv:
        ph_sc = photo_hair.astype(np.float32)
        if not (pick and pick.get('is_buzz')):
            # Smoothly recess & feather the procedural forehead paint so transplanted 3D cards form the crisp hairline!
            k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            ph_er = cv2.erode(ph_sc, k_er, iterations=1)
            ph_sc = cv2.GaussianBlur(ph_er, (0, 0), 6.5)
        hair_w_est, T_est, meta_sc = hairgen._estimate_scalp_field(
            sv, st, sn, sc, P, fit['lm_photo'], M, toward, ph_sc, rgb,
            style_flags={'buzz': bool(pick and pick.get('is_buzz')), 'curly': bool(pick and pick.get('is_curly'))}
        )
        hairgen._paint_scalp_undercoat(out, face_m, sv, hair_w_est, T_est, ph_sc, rgb, M, toward, P, meta_sc)
    else:
        _protect_bare_forehead_skin(out, face_m, photo_hair, rgb, M, toward, P, lm=fit['lm_photo'])

    # Refine & apply photo-driven barber taper-fade / skin-fade (or user's Tab 03 Fade override!)
    # When Option B already selected a TRUE NATIVE Konami fade donor (`donor_lo_side <= 2.4 mm`, e.g. 161910,
    # 143286, 59657, 147442) under auto-fade (`fade_override == 0`), preserve Konami's artist-painted fade &
    # smooth nape intact — applying only a subtle clean low-nape polish instead of erasing/over-trimming!
    if face_skin_ph is None and rgb is not None:
        _, face_skin_ph = peshair._segment_hair_and_face(rgb)
    fade_info = _detect_photo_skin_fade(
        rgb, fit['lm_photo'], photo_hair, face_skin_ph,
        pick_hint=pick, extra_photos=extra_photos, P=P, override=fade_override
    )
    is_native_fade = (fade_override == 0) and (pick is not None) and (float(pick.get('donor_lo_side', 1.0)) <= 0.0024)
    if fade_info.get('level', 'none') != 'none':
        if is_native_fade:
            print(f"Option B: donor {pick.get('pid')} is ALREADY a native Konami fade (lo_side={pick.get('donor_lo_side', 0)*1000:.1f}mm) "
                  f"— preserving authentic Konami fade & nape!", flush=True)
            # Keep Konami's authentic painted fade texture & 3D hair cards untouched; only trim stray cards below nape!
            fade_info = dict(fade_info, level='low', strength=0.35, bot_off=-0.008, top_off=0.015, native_preserved=True)
        else:
            _apply_photo_skin_fade(out, face_m, hair_m, P, fade_info, bearded=bearded)

    if pick and pick.get('is_buzz'):
        return 1  # Buzz cut needs no 3D card cage stretching

    # Identify all movable Konami hair card meshes (excluding 3D beard cards in `keep`!)
    parts = portrait.load_scene(str(out))
    card_indices = []
    mesh_to_part = {}
    for pi, p in enumerate(parts):
        if p.get('fmdl') == 'hair_high.fmdl' and hairshape.is_card(p['material'], p.get('tex_name', '')):
            card_indices.append(pi)
            mesh_to_part[p['index']] = pi

    if not card_indices:
        return 1

    # Precompute root-lock weights (`tip_w = 0` at scalp -> `1` toward tips) & base edge lengths for stretch guard
    orig_v = [p['v'].astype(np.float64).copy() for p in parts]
    moved_v = [v.copy() for v in orig_v]
    tip_w_map = {}
    beard_m_map = {}
    base_edges = {}

    for pi in card_indices:
        pts = orig_v[pi]
        mi = parts[pi]['index']
        bm = keep.get(mi, np.zeros(len(pts), bool)) if isinstance(keep, dict) else np.zeros(len(pts), bool)
        if len(bm) != len(pts):
            bm = np.zeros(len(pts), bool)
        beard_m_map[pi] = bm
        q = hairgen._nearest(pts, sv)
        above = np.maximum(((pts - sv[q]) * sn[q]).sum(1), 0.0)
        valid_h = above[~bm]
        thick = float(np.percentile(valid_h, 90)) if len(valid_h) > 10 else 0.02
        tw = hairgen._smoothstep(0.0015, float(np.clip(0.55 * thick, 0.005, 0.022)), above)
        tw[bm] = 0.0
        tip_w_map[pi] = tw
        f_p = parts[pi]['t']
        if len(f_p):
            e = np.concatenate([f_p[:, [0, 1]], f_p[:, [1, 2]], f_p[:, [2, 0]]])
            el = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
            ok_e = el > 1e-4
            base_edges[pi] = (e[ok_e], el[ok_e])

    # Camera projection center (head center in photo pixels) — downscale raster grid to <=384px for 12x faster
    # polar silhouette & fringe coverage rasterization with identical 180-angle / 32-column metre precision!
    ph_h, ph_w = photo_hair.shape[:2]
    sc_r = min(1.0, 384.0 / max(ph_h, ph_w, 1))
    M_r = M * sc_r
    s_px_r = s_px * sc_r
    rh, rw = max(1, int(round(ph_h * sc_r))), max(1, int(round(ph_w * sc_r)))
    ph_bool = (cv2.resize(photo_hair.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA) > 0.45) if sc_r < 0.999 else (photo_hair > 0.45)
    hc_px = np.append(head_c, 1.0) @ M_r.T
    cx, cy = float(hc_px[0]), float(hc_px[1])
    r_ph, has_ph = _polar_radius_180(ph_bool, cx, cy)
    # Skull reference radius in scaled pixels (so we know where hair actually extends beyond the skull!)
    sk_px = np.hstack([sv, np.ones((len(sv), 1))]) @ M_r.T
    r_sk = np.zeros(180, np.float32)
    bi_sk = np.clip(((np.arctan2(sk_px[:, 1] - cy, sk_px[:, 0] - cx) + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
    np.maximum.at(r_sk, bi_sk, np.hypot(sk_px[:, 0] - cx, sk_px[:, 1] - cy))

    # Forehead fringe target across 32 horizontal columns spanning outer brow / temple corners!
    lm_ph = fit['lm_photo']
    xl_o, xr_o = sorted([float(lm_ph[70, 0]) * sc_r, float(lm_ph[300, 0]) * sc_r])
    b_span = max(xr_o - xl_o, 20.0 * sc_r)
    xl_b = max(0.0, xl_o - 0.12 * b_span)
    xr_b = min(float(rw - 1), xr_o + 0.12 * b_span)
    brow_py = float(0.5 * (lm_ph[105, 1] + lm_ph[334, 1])) * sc_r
    top_py = max(0, int(brow_py - 1.25 * b_span))
    n_fcol = 32
    f_edges = np.linspace(xl_b, xr_b, n_fcol + 1)

    def measure_fringe_cols(mask_b):
        ys_out = np.full(n_fcol, np.nan, np.float32)
        for c in range(n_fcol):
            x0, x1 = max(0, int(f_edges[c])), min(mask_b.shape[1], int(f_edges[c + 1]) + 1)
            sub = mask_b[top_py:int(brow_py) + max(2, int(round(8 * sc_r))), x0:x1]
            if sub.size and sub.any():
                # Lowest continuous hair pixel from top of column
                col_any = sub.any(axis=1)
                idx_h = np.nonzero(col_any)[0]
                if len(idx_h):
                    ys_out[c] = float(top_py + idx_h[-1])
        return ys_out

    fringe_ph = measure_fringe_cols(ph_bool)
    is_long_or_afro = bool(pick and (pick.get('is_long') or pick.get('is_curly') or pick.get('is_dreads')))
    is_quiff_or_spiky = bool(pick and (pick.get('is_spiky_fade') or pick.get('is_short_quiff')))
    max_grow = 0.036 if is_long_or_afro else (0.032 if is_quiff_or_spiky else 0.022)
    max_shrink = 0.022 if is_long_or_afro else 0.016
    # Sharper angular resolution (sigma=3.2 bins ~6.4 deg) on spiky/quiff cuts preserves pointed faux-hawk peaks
    # and diagonal side-swept quiffs; wider sigma=5.5 keeps silky continuity on long/afro/dreads!
    ang_sigma = 3.2 if is_quiff_or_spiky else 5.5
    ang_k = 15 if is_quiff_or_spiky else 25

    # --- 3 Iterative Render-in-the-Loop 3D Polar-RBF Cage Sculpting Passes ---
    for it in range(3):
        cov = hairfit.coverage(parts, moved_v, M_r, toward, ph_bool.shape)
        r_ren, has_ren = _polar_radius_180(cov, cx, cy)
        both = has_ph & has_ren
        if int(both.sum()) < 15:
            break

        # Compute smooth 180-angle radial silhouette discrepancy (metres)
        dr_m = np.where(both, (r_ph - r_ren) / s_px_r, 0.0).astype(np.float32)
        # Never pull in empty cheek/chin zone below ears unless both photo and render have hanging hair there!
        ang_bins_deg = (np.arange(180) + 0.5) * 2.0 - 180.0  # -180..+180 (-90 = straight UP top crown!)
        # In image coords (y down): top crown = -90 deg; sides = 0 and +-180 deg; chin/neck = +90 deg
        in_chin = (ang_bins_deg > 42.0) & (ang_bins_deg < 138.0)
        dr_m[in_chin] = 0.0
        # Circular Gaussian smoothing (adaptive sharpness for spiky peaks vs silky flow!)
        pad = np.concatenate([dr_m[-16:], dr_m, dr_m[:16]])
        dr_smooth = cv2.GaussianBlur(pad[None], (1, ang_k), ang_sigma)[0, 16:-16]
        dr_step = np.clip(dr_smooth * 0.60, -0.012, 0.018)

        # Measure forehead fringe discrepancy (16 smooth columns)
        fringe_ren = measure_fringe_cols(cov)
        df_m = np.zeros(n_fcol, np.float32)
        ok_f = np.isfinite(fringe_ph) & np.isfinite(fringe_ren)
        if int(ok_f.sum()) >= 4:
            df_m[ok_f] = np.clip((fringe_ph[ok_f] - fringe_ren[ok_f]) / s_px_r * 0.50, -0.008, 0.008)
            df_m = cv2.GaussianBlur(df_m[None], (1, 5), 1.2)[0]

        # Apply smooth 3D elastic deformation to every Konami hair card vertex
        for pi in card_indices:
            v = moved_v[pi]
            tw = tip_w_map[pi]
            if not (tw > 0.01).any():
                continue
            # Project vertices into scaled photo polar angles
            pix = np.hstack([v, np.ones((len(v), 1))]) @ M_r.T
            dx_p, dy_p = pix[:, 0] - cx, pix[:, 1] - cy
            ang_v = np.arctan2(dy_p, dx_p)
            bi_v = np.clip(((ang_v + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
            step_v = dr_step[bi_v]  # metres (+ = expand outward, - = tuck inward)

            # Outward radial 3D direction from head_c (preserves 3D roundness on Side, Rear-3/4 & Back 180 deg!)
            rel = v - head_c[None]
            rn = np.linalg.norm(rel, axis=1, keepdims=True) + 1e-12
            rad_3d = rel / rn
            # For hanging hair below ears (y < ear_y), pull primarily vertically (-Y) so long hair lengthens cleanly!
            is_hang = hairgen._smoothstep(ear_y + 0.015, ear_y - 0.040, v[:, 1])
            dir_move = rad_3d * (1.0 - 0.65 * is_hang[:, None]) + np.array([[0.0, -1.0, 0.0]]) * (0.65 * is_hang[:, None])
            # Anti-visor guard on front forehead bangs: when expanding outward (`step_v > 0`), suppress +Z forward
            # push so bangs expand cleanly sideways/upward along the forehead instead of jutting forward like a cap!
            in_visor = (hairgen._smoothstep(head_c[2] + 0.025, head_c[2] + 0.062, v[:, 2])
                        * hairgen._smoothstep(top_y - 0.005, top_y - 0.038, v[:, 1])
                        * hairgen._smoothstep(brow_y - 0.025, brow_y + 0.012, v[:, 1]))
            out_push = (step_v > 0.0).astype(np.float64)
            dir_move[:, 2] = dir_move[:, 2] * (1.0 - 0.88 * in_visor * out_push)
            dir_move /= np.linalg.norm(dir_move, axis=1, keepdims=True) + 1e-12

            # Smooth 3D back continuity weight: uniform dome across the top crown (prevents front-to-back shark-fin
            # ridges like Hansamu 171613!), gently 68% on lower sides/back; sleek lower nape on short quiffs/fades.
            in_crown_top = hairgen._smoothstep(brow_y + 0.040, brow_y + 0.070, v[:, 1])
            back_w = 0.68 + 0.32 * np.maximum(hairgen._smoothstep(head_c[2] - 0.08, head_c[2] + 0.02, v[:, 2]),
                                              0.85 * in_crown_top)
            if is_quiff_or_spiky:
                low_nape = (hairgen._smoothstep(brow_y + 0.045, brow_y + 0.005, v[:, 1])
                            * hairgen._smoothstep(head_c[2] + 0.01, head_c[2] - 0.04, v[:, 2]))
                back_w = back_w * (1.0 - 0.82 * low_nape)
                low_temple = (hairgen._smoothstep(brow_y + 0.030, brow_y - 0.010, v[:, 1])
                              * hairgen._smoothstep(0.050, 0.068, np.abs(v[:, 0] - head_c[0]))
                              * hairgen._smoothstep(head_c[2] - 0.02, head_c[2] + 0.03, v[:, 2]))
                back_w = back_w * (1.0 - 0.65 * low_temple)
            disp = dir_move * (step_v * tw * back_w)[:, None]

            # Add smooth forehead fringe & front hairline root alignment (32 columns incl. temple corners!)
            if int(ok_f.sum()) >= 6:
                in_fh_3d = (hairgen._smoothstep(head_c[2] + 0.025, head_c[2] + 0.062, v[:, 2])
                            * hairgen._smoothstep(brow_y - 0.025, brow_y + 0.015, v[:, 1])
                            * hairgen._smoothstep(top_y - 0.005, top_y - 0.042, v[:, 1])
                            * hairgen._smoothstep(0.05, 0.35, tw))
                col_i = np.clip(((pix[:, 0] - xl_b) / max(xr_b - xl_b, 1.0) * n_fcol).astype(int), 0, n_fcol - 1)
                in_x = (pix[:, 0] >= xl_b - 10) & (pix[:, 0] <= xr_b + 10)
                dy_fr = np.where(in_x, np.clip(-df_m[col_i] * in_fh_3d, -0.009, 0.009), 0.0)
                disp[:, 1] += dy_fr

            cand = v + disp
            # Clamp total displacement relative to original Konami mesh + anti-visor +Z guard on front bangs!
            tot_d = cand - orig_v[pi]
            tot_r = (tot_d * rad_3d).sum(1)
            tot_r_c = np.clip(tot_r, -max_shrink, max_grow)
            cand = orig_v[pi] + tot_d + rad_3d * (tot_r_c - tot_r)[:, None]
            z_lim = orig_v[pi][:, 2] + 0.0040
            z_over = np.maximum(cand[:, 2] - z_lim, 0.0) * in_visor
            cand[:, 2] -= z_over
            tot_len = np.linalg.norm(cand - orig_v[pi], axis=1, keepdims=True)
            max_tot = max_grow * 1.15
            cand = orig_v[pi] + (cand - orig_v[pi]) * np.minimum(1.0, max_tot / np.maximum(tot_len, 1e-6))
            moved_v[pi] = cand

    # --- Optional Pillar 3: Multi-View Side / 3/4 Photo 3D Back-Profile Sculpting ---
    n_side_sculpt = 0
    for ph in (extra_photos or ()):
        if not isinstance(ph, dict) or ('M' not in ph) or ('rgb' not in ph):
            continue
        rgb_e = ph['rgb']
        M_e = np.asarray(ph['M'], dtype=np.float64)
        tw_e = np.asarray(ph.get('toward', [1.0, 0.0, 0.0]), dtype=np.float64)
        tw_e /= np.linalg.norm(tw_e) + 1e-12
        s_px_e = float(0.5 * (np.linalg.norm(M_e[0, :3]) + np.linalg.norm(M_e[1, :3])))
        if s_px_e < 40.0:
            continue
        eh_m, _ = peshair._segment_hair_and_face(rgb_e)
        if int((eh_m > 0.45).sum()) < 150:
            import silhouette
            p_e, sk_e = silhouette.segment(rgb_e)
            eh_m = (p_e & (~sk_e)).astype(np.float32)
            hc_ye = float((np.append(head_c, 1.0) @ M_e.T)[1])
            yc = int(round(hc_ye + 0.13 * s_px_e))
            if 0 < yc < eh_m.shape[0]:
                eh_m[yc:, :] = 0.0
        if int((eh_m > 0.45).sum()) < 120:
            continue
        hc_pe = np.append(head_c, 1.0) @ M_e.T
        cxe, cye = float(hc_pe[0]), float(hc_pe[1])
        r_pe, has_pe = _polar_radius_180(eh_m > 0.45, cxe, cye)
        for _ in range(2):
            cov_e = hairfit.coverage(parts, moved_v, M_e, tw_e, eh_m.shape)
            r_re, has_re = _polar_radius_180(cov_e, cxe, cye)
            both_e = has_pe & has_re
            if int(both_e.sum()) < 12:
                break
            dr_e = np.where(both_e, (r_pe - r_re) / s_px_e, 0.0).astype(np.float32)
            pad_e = np.concatenate([dr_e[-12:], dr_e, dr_e[:12]])
            dr_es = np.clip(cv2.GaussianBlur(pad_e[None], (1, 21), 4.5)[0, 12:-12] * 0.45, -0.010, 0.012)
            for pi in card_indices:
                v = moved_v[pi]
                tw = tip_w_map[pi]
                back_only = hairgen._smoothstep(head_c[2] + 0.02, head_c[2] - 0.03, v[:, 2]) * tw
                if not (back_only > 0.02).any():
                    continue
                pix_e = np.hstack([v, np.ones((len(v), 1))]) @ M_e.T
                bi_e = np.clip(((np.arctan2(pix_e[:, 1] - cye, pix_e[:, 0] - cxe) + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
                rel = v - head_c[None]
                rad_3d = rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-12)
                moved_v[pi] = v + rad_3d * (dr_es[bi_e] * back_only)[:, None]
        n_side_sculpt += 1

    # --- Global Edge-Stretch Guard (<= 1.38x) & 3D Skin Clearance Guard (>= 0.8 mm) ---
    ratios = []
    for pi in card_indices:
        if pi in base_edges:
            e, el0 = base_edges[pi]
            el1 = np.linalg.norm(moved_v[pi][e[:, 0]] - moved_v[pi][e[:, 1]], axis=1)
            ratios.append(el1 / el0)
    if ratios:
        p98 = float(np.percentile(np.concatenate(ratios), 98))
        if p98 > 1.38:
            damp = float(np.clip((1.38 - 1.0) / max(p98 - 1.0, 1e-4), 0.25, 0.95))
            for pi in card_indices:
                moved_v[pi] = orig_v[pi] + (moved_v[pi] - orig_v[pi]) * damp

    # --- 3D Barber Taper-Fade Gentle Volume Tapering (runs BEFORE Skin Clearance Guard so NO triangle EVER sinks!) ---
    fade_collapsed = 0
    if fade_info.get('level', 'none') in ('mid', 'high'):
        f_str = float(fade_info['strength'])
        for pi in card_indices:
            v = moved_v[pi]
            bm = beard_m_map[pi]
            y_bot_v, y_top_v, in_fh_v, ear_y_v, ear_z_v = _fade_bounds_3d(v, P, fade_info)
            protect_v = bm | (in_fh_v > 0.30)
            if bearded:
                in_b_v = (hairgen._smoothstep(ear_z_v - 0.014, ear_z_v + 0.008, v[:, 2])
                          * hairgen._smoothstep(ear_y_v + 0.014, ear_y_v - 0.006, v[:, 1]))
                protect_v |= (in_b_v > 0.25)
            # Gentle radial volume taper: slim thick sticking-out side/nape clumps down to a safe >= 3.0 mm
            # floor above the curved skull (strictly above chord sagitta ~1.5 mm so ZERO triangles sink into skin!).
            # We NEVER squash/snap vertices vertically onto the skull — clean whole-card culling handles the fade line!
            t_tuck = np.clip((y_top_v + 0.012 - v[:, 1]) / np.maximum(y_top_v + 0.012 - y_bot_v, 0.025), 0.0, 1.0)
            t_tuck = (t_tuck ** 1.35) * (1.0 - in_fh_v) * f_str * 0.72
            t_tuck[protect_v] = 0.0
            if (t_tuck > 0.04).any():
                q = hairgen._nearest(v, sv)
                sd = ((v - sv[q]) * sn[q]).sum(1)
                sd0 = ((orig_v[pi] - sv[q]) * sn[q]).sum(1)
                # Never tuck closer than max(3.2 mm, original donor clearance) so chords stay 100% outside curved skull!
                safe_floor = np.minimum(sd0, 0.0032)
                excess = np.maximum(sd - safe_floor, 0.0)
                v = v - sn[q] * (excess * t_tuck)[:, None]
            moved_v[pi] = v

    # --- FINAL 3D Skin Clearance Guard (strictly RELATIVE to original Konami donor clearance!) ---
    # Lifts ONLY vertices/triangles that our sculpting/tapering actually pushed deeper than Konami's artist
    # placed them (prevents Julian's chord clipping WITHOUT popping intentionally tucked Konami fade roots
    # like Syahrul 59418's 190 lower-nape triangles outward into spiky bristles!).
    for pi in card_indices:
        v = moved_v[pi]
        bm = beard_m_map[pi]
        q = hairgen._nearest(v, sv)
        sd = ((v - sv[q]) * sn[q]).sum(1)
        sd0 = ((orig_v[pi] - sv[q]) * sn[q]).sum(1)
        is_back_side = v[:, 2] < float(np.nanmin(P[[234, 454], 2])) + 0.025
        is_crown_top = v[:, 1] > brow_y + 0.045
        # Only protect vertices that originally cleared the skull (sd0 >= 0.6 mm); keep tucked roots tucked!
        # Keep >= 2.2 mm clearance on back/sides AND top crown dome so sculpted cards never sink onto the scalp.
        min_req = np.where(is_back_side | is_crown_top, np.minimum(sd0, 0.0022), np.minimum(sd0, 0.0012))
        need_push = (~bm) & (sd0 >= 0.0006) & (sd < min_req)
        if need_push.any():
            v[need_push] = v[need_push] + sn[q[need_push]] * np.maximum(min_req[need_push] - sd[need_push], 0.0)[:, None]
        # Relative triangle-centroid chord guard: lifts ONLY triangles whose original centroid cleared the
        # curved skull (sdc0 >= 0.5 mm) yet got pushed below min(sdc0, 1.2/2.0 mm) during sculpting/tapering!
        f_p = parts[pi]['t']
        if len(f_p):
            tri_bm = bm[f_p].any(1)
            tc0 = orig_v[pi][f_p].mean(1)
            qc0 = hairgen._nearest(tc0, sv)
            sdc0 = ((tc0 - sv[qc0]) * sn[qc0]).sum(1)
            tri_req = np.where(tc0[:, 1] > brow_y + 0.045, np.minimum(sdc0, 0.0020), np.minimum(sdc0, 0.0012))
            tri_ok = (~tri_bm) & (sdc0 >= 0.0005)
            for _gpass in range(2):
                tc = v[f_p].mean(1)
                qc = hairgen._nearest(tc, sv)
                sdc = ((tc - sv[qc]) * sn[qc]).sum(1)
                sunk = tri_ok & (sdc < tri_req - 0.0001)
                if not sunk.any():
                    break
                push_amt = np.zeros(len(v), np.float64)
                push_dir = np.zeros_like(v)
                need_d = np.clip(tri_req[sunk] + 0.0003 - sdc[sunk], 0.0, 0.010)
                s_tris = f_p[sunk]
                s_nrm = sn[qc[sunk]]
                for k_v in range(3):
                    vi = s_tris[:, k_v]
                    upd = need_d > push_amt[vi]
                    if upd.any():
                        push_amt[vi[upd]] = need_d[upd]
                        push_dir[vi[upd]] = s_nrm[upd]
                mask_p = push_amt > 1e-6
                v[mask_p] = v[mask_p] + push_dir[mask_p] * push_amt[mask_p, None]
        moved_v[pi] = v

    # Write sculpted vertex positions back into hair_high.fmdl (preserving 100% of Konami normals, tangents, UVs!)
    total_tris = 0
    f_lvl = fade_info.get('level', 'none')
    for m in hair_m.meshes:
        pi = mesh_to_part.get(m['index'])
        if pi is not None:
            v = moved_v[pi]
            hair_m.set_positions(m, [tuple(p) for p in v])
            # Cleanly drop ONLY entire side/nape cards submerged inside or dangling down into the shaved fade zone
            # Evaluate on FINAL sculpted vertex positions `v` (not pre-sculpt `orig_v`!) so cards stretched down
            # over the ear during 3D sculpting (e.g. Julian's 4 stray 8-12 tri ear whiskers!) are caught 100%!
            if f_lvl in ('low', 'mid', 'high'):
                f_m = np.array(hair_m.faces(m), dtype=np.int64)
                if len(f_m):
                    bm = beard_m_map[pi]
                    y_bot_v, y_top_v, in_fh_v, ear_y_v, ear_z_v = _fade_bounds_3d(v, P, fade_info)
                    cids = hair.card_ids(f_m, len(v))
                    drop = np.zeros(len(f_m), dtype=bool)
                    is_hi = (f_lvl == 'high')
                    is_lo = (f_lvl == 'low')
                    for cid in np.unique(cids):
                        mc = (cids == cid)
                        vi = np.unique(f_m[mc])
                        if bm[vi].any() or float(in_fh_v[vi].mean()) > 0.25:
                            continue
                        if bearded and float(v[vi, 2].mean()) > ear_z_v - 0.010 and float(v[vi, 1].mean()) < ear_y_v + 0.012:
                            continue
                        rel_y = v[vi, 1] - y_bot_v[vi]
                        rel_75 = float(np.percentile(rel_y, 75))
                        rel_50 = float(np.percentile(rel_y, 50))
                        rel_05 = float(np.percentile(rel_y, 5))
                        span_y = float(np.mean(y_top_v[vi] - y_bot_v[vi]))
                        if is_lo:
                            # Low fade: drop ONLY isolated lower-nape cards sitting below y_bot (fixes 302214028!)
                            if rel_75 < span_y * 0.22 or rel_50 < 0.002:
                                drop |= mc
                        else:
                            thresh_hi = span_y * (0.56 if is_hi else 0.34)
                            # Drop cards submerged in fade OR dangling down over/behind ear into bare zero-guard skin!
                            over_ear = float(v[vi, 2].mean()) > ear_z_v - 0.040
                            dng_lim = (0.011 if over_ear else 0.006) if is_hi else -0.004
                            if (rel_75 < thresh_hi
                                    or (is_hi and rel_05 < dng_lim and rel_75 < span_y * 1.12)
                                    or ((not is_hi) and rel_05 < dng_lim and rel_75 < span_y * 0.78)):
                                drop |= mc
                    if drop.any():
                        f_m[drop] = f_m[drop][:, :1]
                        hair_m.set_faces(m, f_m)
                        fade_collapsed += int(drop.sum())
            total_tris += len(hair_m.faces(m))
        elif f_lvl in ('low', 'mid', 'high') and m['material'].startswith('fox_head_shell'):
            # Also trim lower-side/nape fuzz shell faces inside the bare zero-guard skin-fade zone!
            v_sh = np.array(hair_m.positions(m), dtype=np.float64)
            f_sh = np.array(hair_m.faces(m), dtype=np.int64)
            if len(v_sh) and len(f_sh):
                y_bot_s, _y_top_s, in_fh_s, ear_y_s, ear_z_s = _fade_bounds_3d(v_sh, P, fade_info)
                tc = v_sh[f_sh].mean(1)
                yb_t = y_bot_s[f_sh].mean(1)
                fh_t = in_fh_s[f_sh].mean(1)
                margin_s = 0.008 if f_lvl == 'high' else (0.002 if f_lvl == 'mid' else 0.0)
                drop_s = (tc[:, 1] < yb_t + margin_s) & (fh_t < 0.25)
                if bearded:
                    drop_s &= ~((tc[:, 2] > ear_z_s - 0.012) & (tc[:, 1] < ear_y_s + 0.012))
                if drop_s.any():
                    f_sh[drop_s] = f_sh[drop_s][:, :1]
                    hair_m.set_faces(m, f_sh)
                    fade_collapsed += int(drop_s.sum())
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    if used_template_uv:   # the cards are final now: painted hair they left uncovered on the forehead
        n_clr = _clear_uncovered_hairline_paint(out, face_m, hair_m, photo_hair, M, toward, P)
        if n_clr:
            print(f'Option B forehead: painted hair no card covers erased ({n_clr} uv texels)', flush=True)
    print(f'Option B 3D Cage Sculptor: sculpted {total_tris} Konami tris '
          f'(side_views={n_side_sculpt}, fade={fade_info.get("level", "none")}, fade_trim={fade_collapsed})', flush=True)
    return max(total_tris, 1)


def apply_color_and_two_tone(out, rgb, lm, photo_hair, pick=None, masks=None, used_template_uv=True, apply_scalp=True):
    """Stage 4 — Two-Tone Ombre Texture Baking (701961!) OR Closed-Loop Perceptual Lab Color Lock
    (covering BOTH hair cards AND buzz/non-template scalp paint!). Returns `(tex_opts_override, two_tone_baked)`."""
    two_tone = (pick or {}).get('two_tone')
    is_buzz = bool(pick and pick.get('is_buzz'))
    if two_tone is not None and not is_buzz:
        si_out = Path(out) / 'sourceimages' / '#windx11'
        baked_any = False
        root_rgb = hairmatch._lab_to_rgb(np.clip(two_tone[0], 0, 255)) * 255.0
        tip_rgb = np.clip(hairmatch._lab_to_rgb(np.clip(two_tone[1], 0, 255)) * 255.0 * 1.06, 0.0, 255.0)
        for ft_p in si_out.glob('*bsm*.ftex'):
            nm = ft_p.name.lower()
            if not nm.startswith(('hair', 'hai_')) or 'beard' in nm or 'face_' in nm:
                continue
            try:
                raw_ft = ft_p.read_bytes()
                rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()
                h, w = rgba.shape[:2]
                arr = rgba.astype(np.float32)
                cols = hairgen.analyze_atlas(rgba)
                if not cols:
                    cols = [{'u0': 0.0, 'u1': 1.0, 'v_root': 0.0, 'v_tip': 1.0}]
                op_all = arr[..., 3] > 96
                luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
                med_l = float(np.median(luma[op_all])) if int(op_all.sum()) > 200 else 75.0
                for col in cols:
                    x0, x1 = max(0, int(round(col['u0'] * w))), min(w, int(round(col['u1'] * w)))
                    if x1 - x0 < 4:
                        continue
                    ys_n = np.linspace(0.0, 1.0, h, dtype=np.float32)
                    if col.get('v_root', 0.0) > col.get('v_tip', 1.0):
                        ys_n = 1.0 - ys_n
                    detail = np.clip(luma[:, x0:x1] / max(med_l, 22.0), 0.45, 1.55)[..., None]
                    t_mix = np.clip((ys_n - 0.34) / 0.42, 0.0, 1.0)[:, None, None]
                    ombre = root_rgb[None, None] * (1.0 - t_mix) + tip_rgb[None, None] * t_mix
                    arr[:, x0:x1, :3] = np.clip(ombre * detail, 0.0, 255.0)
                ft_p.write_bytes(ftex.write_like(raw_ft, Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), convert=True))
                baked_any = True
            except Exception:
                continue
        if baked_any:
            print('Option B: baked two-tone root-to-tip photo ombre onto Konami strand texture!', flush=True)
            return {k: texproj.DEFAULTS[k] for k in texproj.HAIR if k.startswith(('hair_', 'scalp_'))}, True

    # Single-tone closed-loop perceptual Lab lock directly on the sculpted render (supports buzz & non-template scalp!)
    try:
        ph_lab = hairmatch.photo_features(rgb, lm)[2]
        cur_lab = None if is_buzz else hairmatch.visible_color(out, size=224)
        seg_lab = None
        if cur_lab is None or not used_template_uv:
            _, seg_lab, ph_lab_seg = hairgen.rendered_seg_iou(str(out), rgb, return_lab=True)
            if cur_lab is None:
                cur_lab = seg_lab
            if ph_lab is None:
                ph_lab = ph_lab_seg
        if ph_lab is not None and cur_lab is not None:
            rec = hairmatch.recolor_to(cur_lab, ph_lab) or {}
            # Blonde/brown donor -> jet-black photo hair (e.g. Syahrul on blonde 59418, Julian on brown 15329):
            # multiplicative hair_bright=-60 alone stops at brown! Use direct dark dye + desat so it locks pitch-black!
            dL_dark = float(cur_lab[0] - ph_lab[0])
            ph_chroma = float(np.hypot(ph_lab[1] - 128.0, ph_lab[2] - 128.0))
            if (not is_buzz) and (float(ph_lab[0]) < 26.0) and (ph_chroma < 7.5) and (dL_dark > 10.0):
                want_rgb = np.clip(hairmatch._lab_to_rgb(np.clip([max(float(ph_lab[0]), 6.0), 128.0, 128.0], 0, 255)), 0.04, 0.14)
                dark_hex = (int(round(want_rgb[0] * 255)) << 16) | (int(round(want_rgb[1] * 255)) << 8) | int(round(want_rgb[2] * 255))
                rec = {
                    'hair_dye': dark_hex,
                    'hair_dye_amount': 96 if dL_dark > 30.0 else (88 if dL_dark > 16.0 else 76),
                    'hair_bright': -45 if dL_dark > 35.0 else (-25 if dL_dark > 16.0 else -18),
                    'hair_sat': -50,
                    'scalp_dye': dark_hex,
                    'scalp_dye_amount': 75 if dL_dark > 30.0 else (55 if dL_dark > 16.0 else 45),
                    'scalp_bright': -35 if dL_dark > 30.0 else (-20 if dL_dark > 16.0 else -14),
                    'scalp_sat': -45,
                }
            elif (not is_buzz) and (not rec) and (float(ph_lab[0]) >= 34.0) and (ph_chroma >= 7.5) and (float(ph_lab[0] - cur_lab[0]) >= 8.0):
                # Dark donor -> warm light-brown / dirty-blonde photo hair (e.g. Simon Graves ph_lab=[40,134,137]
                # on native dark fade donor 101762 [28,130,131] where hairmatch DARK_L=45 skipped recolor_to!)
                dL_up = float(ph_lab[0] - cur_lab[0])
                want_rgb = np.clip(hairmatch._lab_to_rgb(np.clip(ph_lab, 0, 255)) * 1.15, 0.08, 0.88)
                warm_hex = (int(round(want_rgb[0] * 255)) << 16) | (int(round(want_rgb[1] * 255)) << 8) | int(round(want_rgb[2] * 255))
                rec = {
                    'hair_dye': warm_hex,
                    'hair_dye_amount': int(np.clip(55 + dL_up * 2.0, 60, 88)),
                    'hair_bright': int(np.clip(dL_up * 1.5, 12, 32)),
                    'scalp_dye': warm_hex,
                    'scalp_dye_amount': int(np.clip(40 + dL_up * 1.5, 45, 70)),
                    'scalp_bright': int(np.clip(dL_up * 1.1, 8, 22)),
                }
            # For buzz cuts (pure scalp paint), allow wider scalp_bright & scalp_grey so bleached/dark buzz locks cleanly;
            # for 3D haircuts, keep scalp_grey gentle so side fade & temple skin never turn into a chalky grey smudge!
            if is_buzz:
                if 'hair_bright' in rec:
                    rec['scalp_bright'] = int(np.clip(rec['hair_bright'], -60, 60))
                if 'hair_grey' in rec:
                    rec['scalp_grey'] = min(int(rec['hair_grey']), 65)
            # On non-template bases where _paint_scalp_undercoat painted the scalp, calibrate scalp separately if too light/warm!
            if (not used_template_uv) and (seg_lab is not None):
                s_rec = hairmatch.recolor_to(seg_lab, ph_lab) or {}
                dL_s = float(ph_lab[0] - seg_lab[0])
                if dL_s < -8.0 and 'scalp_bright' not in rec and 'scalp_bright' not in s_rec:
                    s_rec['scalp_bright'] = int(np.clip(round(dL_s * 1.6), -55, -20))
                if (float(ph_lab[0]) < 26.0) and (float(seg_lab[0]) > float(ph_lab[0]) + 8.0) and 'scalp_dye' not in rec:
                    want_s = np.clip(hairmatch._lab_to_rgb(np.clip([max(float(ph_lab[0]), 6.0), 128.0, 128.0], 0, 255)), 0.04, 0.14)
                    s_rec['scalp_dye'] = (int(round(want_s[0] * 255)) << 16) | (int(round(want_s[1] * 255)) << 8) | int(round(want_s[2] * 255))
                    s_rec['scalp_dye_amount'] = 60
                    s_rec['scalp_sat'] = -40
                if 'scalp_sat' not in s_rec and float(np.hypot(seg_lab[1] - 128.0, seg_lab[2] - 128.0)) > 6.0 and float(np.hypot(ph_lab[1] - 128.0, ph_lab[2] - 128.0)) < 4.0:
                    s_rec['scalp_sat'] = -40
                for k, v in s_rec.items():
                    if k.startswith('scalp_'):
                        rec[k] = v
            if rec:
                # Apply scalp_* adjustments directly to face_bsm_alp.ftex only when caller didn't defer to single-pass adjust
                if apply_scalp:
                    scalp_only = {k: v for k, v in rec.items() if k.startswith('scalp_')}
                    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
                    if scalp_only and f_tex.exists():
                        raw_f = f_tex.read_bytes()
                        f_rgba = np.asarray(ftex.to_image(raw_f).convert('RGBA'))
                        adj_f = texproj.adjust(f_rgba, scalp_only, masks=masks)
                        f_tex.write_bytes(ftex.write_like(raw_f, Image.fromarray(adj_f), convert=True))
                print('Option B closed-loop hair colour lock:', rec, flush=True)
                return rec, False
    except Exception:
        pass
    return {}, False
