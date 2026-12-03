"""Transplant a donor base's hair onto the reshaped target head.

All Konami-template heads share one UV layout (every UV matches exactly), so UVs give a dense
vertex correspondence between donor and target heads. That drives an RBF field which carries
the donor's whole hair_high.fmdl (hair cards, shells, scalp skin) onto the target head; the
donor's hair_parts_* textures come along, and the scalp area of face_bsm_alp / face_nrm (the
painted hair and its alpha hair mask) is copied over by UV.
"""
import struct
from pathlib import Path
import cv2
import numpy as np
import fpk
import ftex
from fmdl import Fmdl

BROWS, CHIN, EAR_L, EAR_R, NOSE_BASE = (105, 334), 152, 234, 454, 2
LIP_SEAM_MID, MOUTH_L, MOUTH_R = 13, 61, 291
BEARD, MOUSTACHE = 1, 2
EYES_OUT = (33, 263)  # outer eye corners


def card_ids(faces, nv):
    """Connected piece (hair card) of every triangle: union-find over shared vertices."""
    par = np.arange(nv)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b, c in faces:
        ra = find(a)
        par[find(b)] = ra
        par[find(c)] = ra
    return np.array([find(f[0]) for f in faces])


def beard_faces(pts, faces, skin, P, reach=0.02):
    """Triangles of a 3D beard kept in hair_high (moustache, chin, jaw and sideburn cards; about one
    bearded base in four has them). A triangle looks like beard below the tragus, in front of the
    ears' back and within `reach` m of the face / neck skin; each card goes or stays as a whole by
    majority, so long hair whose tips brush the jaw stays and a beard card crossing the line goes.
    -> per triangle 0 (keep), BEARD or MOUSTACHE (above the lip seam, within the mouth's width + 1 cm),
    so the two can be kept apart; per triangle, as a moustache is often one card with the goatee."""
    faces = np.asarray(faces)
    c = pts[faces].mean(1)
    ear_y = (P[EAR_L, 1] + P[EAR_R, 1]) / 2
    ear_z = min(P[EAR_L, 2], P[EAR_R, 2])
    cand = np.nonzero((c[:, 1] < ear_y) & (c[:, 2] > ear_z - 0.03))[0]
    near = np.zeros(len(c), bool)
    for k in range(0, len(cand), 512):
        i = cand[k:k + 512]
        near[i] = ((c[i, None] - skin[None]) ** 2).sum(-1).min(1) < reach ** 2
    kind = np.zeros(len(c), np.uint8)
    if not near.any():
        return kind
    ids = card_ids(faces, len(pts))
    u, inv = np.unique(ids, return_inverse=True)
    beard = (np.bincount(inv, near) / np.bincount(inv) > 0.5)[inv]
    mid = (P[MOUTH_L, 0] + P[MOUTH_R, 0]) / 2
    mous = (c[:, 1] > P[LIP_SEAM_MID, 1]) & (np.abs(c[:, 0] - mid) < abs(P[MOUTH_L, 0] - P[MOUTH_R, 0]) / 2 + 0.01)
    kind[beard] = np.where(mous[beard], MOUSTACHE, BEARD)
    return kind


def correspondence(donor_uvs, target_uvs, donor_verts=None, target_verts=None):
    """Index into donor verts for every target vert (same UV), asserting layouts AND 3D X-handedness match.
    Catches rare modded/re-exported donors whose symmetric template UV has flipped u (u -> 1 - u, e.g. 121433)
    so head_field() can NEVER turn a 3D hair mesh inside-out across x = 0."""
    d = np.linalg.norm(target_uvs[:, None] - donor_uvs[None], axis=-1)
    j = d.argmin(1)
    assert np.percentile(d[np.arange(len(j)), j], 95) < 1e-3, 'donor and target UV layouts differ'
    if donor_verts is not None and target_verts is not None:
        dv_x = np.asarray(donor_verts, np.float64)[j, 0]
        tv_x = np.asarray(target_verts, np.float64)[:, 0]
        dv_x = dv_x - float(dv_x.mean())
        tv_x = tv_x - float(tv_x.mean())
        corr_x = float(np.dot(dv_x, tv_x) / (np.linalg.norm(dv_x) * np.linalg.norm(tv_x) + 1e-12))
        assert corr_x > 0.5, f'donor and target UV X-handedness differ (corr_x={corr_x:.3f})'
    return j


def head_field(donor_b, target_verts, target_uvs):
    from shape import rbf_field
    j = correspondence(donor_b['uvs'], target_uvs, donor_b['verts'], target_verts)
    src, dst = donor_b['verts'][j], target_verts
    src, keep = np.unique(np.round(src, 5), axis=0, return_index=True)  # UV seams duplicate verts
    disp = dst[keep] - src
    # Anchor virtual back-skull points behind face_high's back rim so thin-plate-spline RBF NEVER
    # extrapolates a linear Z-tilt (+24 mm occiput cave-in on Matheus Blade when head_auto=+8 mm!),
    # while still carrying the full crown height lift cleanly across the entire round dome!
    if len(src) > 100:
        z_min = float(src[:, 2].min())
        y_min, y_max = float(src[:, 1].min()), float(src[:, 1].max())
        x_lo, x_hi = float(np.percentile(src[:, 0], 5)), float(np.percentile(src[:, 0], 95))
        back_rim = src[:, 2] <= float(np.percentile(src[:, 2], 12))
        top_rim = src[:, 1] >= float(np.percentile(src[:, 1], 92))
        dx_b = float(np.median(disp[back_rim, 0]))
        dz_b = float(np.clip(np.median(disp[back_rim, 2]), -0.006, 0.006))
        dy_b = float(np.median(disp[back_rim, 1]))
        dy_t = float(np.median(disp[top_rim, 1]))
        y_mid = 0.5 * (y_min + y_max)
        anc_pts, anc_disp = [], []
        for za in (z_min - 0.045, z_min - 0.105):
            for ya in np.linspace(y_mid - 0.02, y_max + 0.035, 4):
                ty = float(np.clip((ya - y_mid) / max(y_max - y_mid, 0.04), 0.0, 1.0))
                ty = ty * ty * (3.0 - 2.0 * ty)
                dy_a = dy_b * (1.0 - ty) + dy_t * ty
                for xa in (x_lo, 0.0, x_hi):
                    anc_pts.append([xa, ya, za])
                    anc_disp.append([dx_b, dy_a, dz_b])
        src = np.vstack([src, np.asarray(anc_pts, dtype=src.dtype)])
        disp = np.vstack([disp, np.asarray(anc_disp, dtype=disp.dtype)])
    return rbf_field(src, disp)


import threading

_ZONE_CACHE = {}
_ZONE_LOCK = threading.Lock()


def hair_zone(verts, uvs, tris, P, size, feather=8.0, bearded=True):
    """Scalp + back-of-head area in UV space (0..1), starting ~2 cm above the brows; the back of
    the head starts behind the ears (2 cm behind the tragus landmark), so a bearded donor's
    sideburns and jaw beard in front of the ears don't come along with its scalp paint. Texels the
    face mesh doesn't use are the scalp of hair_high's skin mesh (the donor's now): all donor. The temples
    too (beside the eyes, in front of the ears): the base's hair painted there would otherwise stay under the
    donor's (a light-tipped patch beside each eye). bearded: the photo's beard and sideburns are on the texture,
    so the temples start at eye level (higher, the photo's own dark temple hair stayed as a patch beside a lighter
    donor fade); without one, the base's sideburn strip in front of the ear goes too, down to 3 cm below the eyes."""
    import beard
    import shape as _shape
    key = (len(verts), len(tris), float(verts[0, 0]), float(verts[-1, 1]), float(P[1, 1]),
           int(size), float(feather), bool(bearded))
    with _ZONE_LOCK:
        hit = _ZONE_CACHE.get(key)
        if hit is not None:
            return hit[0].copy(), hit[1].copy()
    # Bake at <= 512 px then upsample smoothly: the result is Gaussian-blurred with sigma >= size/140 (~14.6 px
    # at 2048), so 512 px baking is visually indistinguishable and ~16x faster!
    bake_sz = min(int(size), 512)
    ys, xs, pos = beard.texel_positions(verts, uvs, tris, bake_sz)
    brow_y = P[list(BROWS), 1].mean()
    ear_z = min(P[EAR_L, 2], P[EAR_R, 2])
    eye = P[list(EYES_OUT)]
    eye_y = float(eye[:, 1].mean())
    cx, half = float(eye[:, 0].mean()), float(np.abs(eye[:, 0] - eye[:, 0].mean()).max())
    b_pts = P[list(_shape.BROWS)]
    b_ok = ~np.isnan(b_pts[:, 0])
    brow_half = max(half, float(np.abs(b_pts[b_ok, 0] - cx).max())) if b_ok.any() else half
    # Above eye level there is never a beard, so always overlap back-of-head (ear_z - 0.02) by 5 mm (`back = 0.025`):
    # `back = 0.0` for bearded faces left a 20 mm unpainted dead zone above the ear (pale diagonal temple seam on Julian!).
    # At eyebrow height (eye_y + 2mm .. brow_y + 6mm), start the temple zone cleanly OUTSIDE the outer eyebrow
    # tips (`brow_half + 6 mm`) so `hair.transplant()` NEVER clips long eyebrows (e.g. Juan Rengifo), then
    # taper smoothly back to `half + 8 mm` by `brow_y + 12 mm` so base temple hair above the brow corner NEVER
    # gets stranded in a protected dead-zone triangle (e.g. Syahrul on base 141308)!
    low, back = (0.0 if bearded else -0.03), 0.025
    brow_lat = max(half + 0.008, brow_half + 0.006)
    t_brow = np.clip((pos[:, 1] - (brow_y + 0.005)) / 0.007, 0.0, 1.0)
    t_brow = t_brow * t_brow * (3.0 - 2.0 * t_brow)
    lat_min = np.where(
        pos[:, 1] > eye_y + 0.002,
        brow_lat * (1.0 - t_brow) + (half + 0.008) * t_brow,
        half + 0.008,
    )
    temple = ((pos[:, 1] > eye_y + low) & (np.abs(pos[:, 0] - cx) > lat_min) & (pos[:, 2] > ear_z - back)).astype(np.float32)
    # Smooth 36 mm vertical transition across back-of-head -> neck (strictly behind ears & above lower-neck donor tattoos!)
    back_z = np.clip((ear_z - 0.015 - pos[:, 2]) / 0.022, 0.0, 1.0)
    back_z = back_z * back_z * (3.0 - 2.0 * back_z)
    back_y = np.clip((pos[:, 1] - (P[CHIN, 1] - 0.008)) / 0.036, 0.0, 1.0)
    back_y = back_y * back_y * (3.0 - 2.0 * back_y)
    top_y = np.clip((pos[:, 1] - (brow_y + 0.012)) / 0.018, 0.0, 1.0)
    top_y = top_y * top_y * (3.0 - 2.0 * top_y)
    z = np.maximum(np.maximum(top_y, back_z * back_y), temple)
    m_sm = np.ones((bake_sz, bake_sz), np.float32)
    m_sm[ys, xs] = z
    on_sm = np.zeros((bake_sz, bake_sz), np.uint8)
    on_sm[ys, xs] = 1
    sig_sm = max(feather * (bake_sz / float(size)), bake_sz / 140.0)
    m_sm = cv2.GaussianBlur(m_sm, (0, 0), sig_sm)
    if bake_sz != size:
        m = cv2.resize(m_sm, (size, size), interpolation=cv2.INTER_LINEAR)
        on = cv2.resize(on_sm, (size, size), interpolation=cv2.INTER_NEAREST) > 0
    else:
        m, on = m_sm, on_sm > 0
    with _ZONE_LOCK:
        if len(_ZONE_CACHE) >= 8:
            _ZONE_CACHE.pop(next(iter(_ZONE_CACHE)))
        _ZONE_CACHE[key] = (m, on)
    return m.copy(), on.copy()


def match_skin(d_rgba, t_rgba, d_hair, t_hair, on, photo=None):
    """The donor's skin (not its painted hair) brought to the target's skin colour locally: the
    broad colour of the target skin around each texel (the photo's forehead AND the target's clean
    lower neck skin), filled in over the scalp, replaces the donor's; the donor keeps its fine detail.
    Including clean lower-neck target skin guarantees the donor's back-of-head / nape skin meets the
    target neck with ZERO horizontal colour step."""
    from texedit import push_pull
    def lab(a):
        return cv2.cvtColor(np.clip(a[:, :, :3], 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    size = d_rgba.shape[0]
    t_bare = on & (t_hair < 0.1)
    t_known = t_bare.astype(np.float32)
    if photo is not None and (t_known * (photo > 0.5)).sum() >= 500:
        # Use photographed skin on the face/forehead (avoids old base hairline stains),
        # AND keep clean bare target neck & side-ear skin (lower UV v >= 0.62 or side edges u < 0.18 / u > 0.82)
        # so the donor's nape/side scalp skin transitions seamlessly into the exact neck skin below it!
        yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
        neck_ref = t_bare & ((yy >= 0.62) | ((yy >= 0.48) & ((xx < 0.18) | (xx > 0.82))))
        t_known = (t_bare & ((photo > 0.5) | neck_ref)).astype(np.float32)
    dl = lab(d_rgba)
    # the donor's hair is also where its paint is clearly darker than its skin: the soft fade and single strands
    # round a painted hairline have no alpha (Konami's mask is nearly binary, with holes), and recolouring them
    # as skin lit them up into a jagged edge with light specks inside the hair
    k = max(int(size / 256), 1)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))   # a square one left steps
    alpha_h = cv2.GaussianBlur(cv2.morphologyEx(d_hair.astype(np.float32), cv2.MORPH_CLOSE, disc), (0, 0), k)
    bare = on & (d_hair < 0.1)
    skin_l = np.median(dl[..., 0][bare]) if bare.sum() > 500 else np.median(dl[..., 0])
    dark = np.clip((0.85 * skin_l - dl[..., 0]) / (0.35 * skin_l), 0, 1)
    hairness = np.maximum(alpha_h, cv2.GaussianBlur(dark, (0, 0), k))
    d_known = (hairness < 0.1).astype(np.float32)
    if t_known.sum() < 500 or d_known.sum() < 500:
        return d_rgba[:, :, :3]
    # Compute the ultra-low-frequency color transfer field (`sigma = size / 48` -> ~42 px at 2048) at 256 px
    # and bilinearly upsample: mathematically indistinguishable (<0.3/255 diff) and ~50x faster than 2048 push_pull!
    lo_sz = min(size, 256)
    sig_lo = lo_sz / 48.0
    def low(a, k):
        a_sm = cv2.resize(a, (lo_sz, lo_sz), interpolation=cv2.INTER_AREA) if lo_sz < size else a
        k_sm = cv2.resize(k, (lo_sz, lo_sz), interpolation=cv2.INTER_AREA) if lo_sz < size else k
        f_sm = cv2.GaussianBlur(push_pull(a_sm, (k_sm > 0.5).astype(np.float32)), (0, 0), sig_lo)
        return cv2.resize(f_sm, (size, size), interpolation=cv2.INTER_LINEAR) if lo_sz < size else f_sm
    out = dl + (low(lab(t_rgba), t_known) - low(dl, d_known)) * (1 - hairness)[..., None]
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


def donor_textures(donor_dir, hair_fmdl):
    """Non-face textures the donor hair FMDL references, read from the donor's sourceimages."""
    si = Path(donor_dir) / 'sourceimages' / '#windx11'
    names = {hair_fmdl.strings[struct.unpack('<HH', r)[0]] for r in hair_fmdl.s0.get(6, [])}
    out = {}
    for n in names:
        f = si / (Path(n).stem + '.ftex')
        if not n.startswith('face_') and f.exists():
            out[f.name] = f.read_bytes()
    return out


def transplant(donor_dir, donor_b, target_verts, target_b, P, tex, nrm, cover=None, bearded=False):
    """-> (deformed donor hair_high.fmdl bytes, {ftex name: bytes}, tex, nrm) for the target. cover (0..1, the
    photo's coverage of tex): in the hair zone, skin the photo didn't paint is the base's own - its old hairline
    (fine light wisps the hair mask can't see), creases - so it is the donor's skin there, in the photo's colour.
    bearded: the photo's beard is on the texture (sideburns up to the temples): the temple part
    of the zone starts higher, above them."""
    field = head_field(donor_b, target_verts, target_b['uvs'])
    files = fpk.files((Path(donor_dir) / '#Win' / 'face.fpk').read_bytes())
    hair = Fmdl(files['hair_high.fmdl'])
    for m in hair.meshes:
        pts = np.array(hair.positions(m))
        hair.set_positions(m, [tuple(p) for p in pts + field(pts)])

    tex, nrm = _blend_donor_scalp(donor_dir, donor_b['tex'], target_verts, target_b, P, tex, nrm,
                                  cover=cover, bearded=bearded, mirror=False)
    return bytes(hair.data), donor_textures(donor_dir, hair), tex, nrm


def _blend_donor_scalp(donor_dir, donor_tex, target_verts, target_b, P, tex, nrm, cover=None, bearded=False, mirror=False):
    """Blend the donor's scalp paint & face_nrm into the target texture by UV (shared by both unmirrored
    `hair.transplant` and mirrored `hairsculpt.transplant_universal`, so mirrored builds also strip donor
    eyebrows/sideburns, protect the player's own long eyebrows, and mirror `face_nrm` X channels cleanly)."""
    import texproj
    size = tex.shape[0]
    zone, on = hair_zone(target_verts, target_b['uvs'], target_b['tris'], P, size, bearded=bearded)
    d_tex = cv2.resize(donor_tex, (size, size), interpolation=cv2.INTER_AREA)
    d_hair, t_hair = texproj.hair_mask(d_tex), texproj.hair_mask(tex)
    # 4C-1: Strip 100% of the donor's painted eyebrows (including extra-long western outer brow tails like 59418
    # on Syahrul!) via connected-component island detection seeded by brow_mask — catches the entire brow island
    # without ever touching the side temple hairline! Use `target_b['verts']` so `P` (un-deformed base landmarks)
    # aligns 1:1 in UV space with zero drift.
    brow_m = cv2.resize(texproj.brow_mask(target_b['verts'], target_b['uvs'], P, size=256), (size, size), interpolation=cv2.INTER_LINEAR)
    sc = size / 1024.0
    # Protect the player's OWN photo-projected eyebrows (incl. long outer eyebrow tips!) from being overwritten
    # by donor bare skin (`d_tex`) or trimmed by `sb_trim` / `t_sb_m` whenever the photo actually painted them.
    target_brow_prot = np.zeros((size, size), np.float32)
    if (brow_m > 25).any():
        kh_p = max(5, int(round(36 * sc))) | 1
        kv_p = max(5, int(round(14 * sc))) | 1
        bp = cv2.dilate((brow_m > 25).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh_p, kv_p))).astype(np.float32)
        bp = cv2.GaussianBlur(bp, (0, 0), max(2.5, size / 220.0))
        if cover is not None:
            cov_b = cover if cover.shape[:2] == (size, size) else cv2.resize(cover, (size, size), interpolation=cv2.INTER_AREA)
            bp *= texproj.smoothstep(0.12, 0.35, cov_b)
        target_brow_prot = np.clip(bp, 0.0, 1.0).astype(np.float32)
    d_lab = cv2.cvtColor(d_tex[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    d_sk_l = float(np.median(d_lab[int(size * 0.45):int(size * 0.65), int(size * 0.35):int(size * 0.65), 0]))
    d_dark = np.clip((d_sk_l - d_lab[..., 0] - 14.0) / 18.0, 0.0, 1.0).astype(np.float32)
    kh_b = max(3, int(round(24 * sc))) | 1
    kv_b = max(3, int(round(9 * sc))) | 1
    brow_band = cv2.dilate((brow_m > 40).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh_b, kv_b))) > 0
    if brow_band.any():
        # Detect donor dark brow islands connected to brow_m inside the vertical brow band (cannot bridge to scalp!)
        by_idx = np.nonzero(brow_m > 40)[0]
        y_lo_b = max(0, int(by_idx.min() - 18 * sc))
        y_hi_b = min(size, int(by_idx.max() + 18 * sc))
        cand_b = ((d_hair > 0.08) | ((d_sk_l - d_lab[..., 0]) > 20.0)).astype(np.uint8)
        cand_b[:y_lo_b, :] = 0
        cand_b[y_hi_b:, :] = 0
        seed_b = cv2.dilate((brow_m > 40).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(17 * sc))) | 1,) * 2)) > 0
        n_cc, cc_b, st_b, _ = cv2.connectedComponentsWithStats(cand_b, connectivity=8)
        brow_cc = np.zeros((size, size), np.uint8)
        max_cc_area = int(0.015 * size * size)
        for ci in range(1, n_cc):
            if st_b[ci, cv2.CC_STAT_AREA] < max_cc_area and (cc_b == ci)[seed_b].any():
                brow_cc[cc_b == ci] = 1
        if brow_cc.any():
            k_cc = max(3, int(round(13 * sc))) | 1
            brow_band |= cv2.dilate(brow_cc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cc, k_cc))) > 0

    # 4C-2: Clean sideburn / cheekbone / ear-lobe hair cleanup on clean-shaven faces (not bearded):
    # trims messy donor sideburns hanging below mid-ear, stray dark ear-lobe dots, AND bushy forward-creeping
    # donor cheekbone hair (like 46237 on Pablo whose RGB sideburn had alpha=0!) into clean cheek skin.
    sb_trim = np.zeros((size, size), np.float32)
    if not bearded:
        try:
            import beard as _beard
            ys_s, xs_s, pos_s = _beard.texel_positions(target_verts, target_b['uvs'], target_b['tris'], size)
            ear_y_s = float(np.nanmean(P[[EAR_L, EAR_R], 1]))
            ear_z_s = float(np.nanmin(P[[EAR_L, EAR_R], 2]))
            eye_s = P[list(EYES_OUT)]
            eye_y_s = float(np.nanmean(eye_s[:, 1]))
            brow_y_s = float(np.nanmean(P[list(BROWS), 1]))
            cx_s = float(np.nanmean(eye_s[:, 0]))
            eye_half_s = float(np.nanmax(np.abs(eye_s[:, 0] - cx_s)))
            # Sideburn + upper cheekbone + front ear-lobe region (matches hair_zone's exact back=0.025 boundary
            # so zero stray donor ear-lobe dots like 46237 at dz=-15.9mm can ever slip through the gap!)
            in_front_ear = texproj.smoothstep(ear_z_s - 0.025, ear_z_s - 0.012, pos_s[:, 2])
            lat_face = texproj.smoothstep(eye_half_s + 0.004, eye_half_s + 0.014, np.abs(pos_s[:, 0] - cx_s))
            # Diagonal barber sideburn bottom: neat mid-ear cut near tragus, rising steeply forward onto the
            # cheekbone (up to brow level for z > ear_z + 18 mm) so bushy donor cheekbone hair (46237!) never smears!
            fwd_cheek = np.clip((pos_s[:, 2] - (ear_z_s + 0.006)) / 0.018, 0.0, 1.0)
            sb_cut_y = (ear_y_s - 0.002) + (brow_y_s - ear_y_s + 0.004) * fwd_cheek
            below_cut = texproj.smoothstep(sb_cut_y + 0.008, sb_cut_y - 0.005, pos_s[:, 1])
            below_brow = texproj.smoothstep(brow_y_s + 0.010, brow_y_s - 0.004, pos_s[:, 1])
            sb_trim[ys_s, xs_s] = (in_front_ear * lat_face * below_cut * below_brow).astype(np.float32)
            sb_trim = cv2.GaussianBlur(sb_trim, (0, 0), max(2.2, size / 220.0))
            # Strip bearded-donor jaw-angle beard leak on clean-shaven faces (e.g. donor 162752 on Betinho:
            # hair_zone's back_z uses MediaPipe 234/454 which sits ~35 mm forward of the real ear tragus,
            # letting the rear edge of a donor's full jaw beard bleed right below each ear lobe!).
            # Measure strictly in the rear jaw-angle band (`z < ear_z - 10 mm`, >15% dark texels: 40.3% on
            # bearded 162752 vs 4.6% on clean-shaven 123919), leaving clean-shaven donors 100% bit-for-bit untouched!
            below_lobe = texproj.smoothstep(ear_y_s - 0.018, ear_y_s - 0.028, pos_s[:, 1])
            above_neck = texproj.smoothstep(P[CHIN, 1] - 0.036, P[CHIN, 1] - 0.020, pos_s[:, 1])
            in_jaw_z = texproj.smoothstep(ear_z_s - 0.062, ear_z_s - 0.044, pos_s[:, 2])
            rear_jaw_z = in_jaw_z * texproj.smoothstep(ear_z_s - 0.005, ear_z_s - 0.015, pos_s[:, 2])
            jaw_zone = np.zeros((size, size), np.float32)
            jaw_zone[ys_s, xs_s] = (below_lobe * above_neck * in_jaw_z * lat_face).astype(np.float32)
            rear_band = np.zeros((size, size), np.float32)
            rear_band[ys_s, xs_s] = (below_lobe * above_neck * rear_jaw_z * lat_face).astype(np.float32)
            rb_pix = rear_band > 0.35
            if rb_pix.any() and float((d_dark[rb_pix] > 0.50).mean()) > 0.15:
                sb_trim = np.maximum(sb_trim, cv2.GaussianBlur(jaw_zone, (0, 0), max(2.2, size / 220.0)))
            # Also clear any leftover target-base sideburn hair stranded in the pre-ear / ear-lobe gap between
            # `hair_zone` and `beard.zone` — BOTH alpha-channel hair (`t_hair > 0.06`, e.g. 128106 on Pablo) AND
            # RGB-only painted base sideburns (`alpha = 0`, e.g. bearded base 163069 on Dedik or Marukawa!).
            # Strictly above the jaw (`y > ear_y - 28 mm`) so goatees/chin stubble stay 100% untouched; for the
            # RGB-dark branch, strictly limited to the pre-ear strip (`z < ear_z + 14 mm`) and excluded from the
            # exact 3D ear cartilage (`shape.ear_points`) so ear folds/canals and front-cheek features stay intact!
            above_jaw = texproj.smoothstep(ear_y_s - 0.030, ear_y_s - 0.020, pos_s[:, 1])
            sb_ear = np.zeros((size, size), np.float32)
            sb_ear[ys_s, xs_s] = (in_front_ear * lat_face * below_cut * below_brow * above_jaw).astype(np.float32)
            sb_ear = cv2.GaussianBlur(sb_ear, (0, 0), max(2.0, size / 256.0))
            t_lab = cv2.cvtColor(tex[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            t_sk_l = float(np.median(t_lab[int(size * 0.45):int(size * 0.65), int(size * 0.35):int(size * 0.65), 0]))
            t_dark = np.clip((t_sk_l - t_lab[..., 0] - 14.0) / 18.0, 0.0, 1.0).astype(np.float32)
            # Exact 3D ear protection mask in UV space (never touches ear cartilage, tragus border, or ear canal!)
            ear_prot = np.zeros((size, size), bool)
            try:
                import shape as _shape
                ep_t = _shape.ear_points(target_b['verts'], target_b['uvs'], target_b['tris'])
                if ep_t is not None and len(ep_t['ear_pts']):
                    d2_e = ((target_b['verts'][:, None] - ep_t['ear_pts'][None]) ** 2).sum(-1)
                    ie_e = d2_e.argmin(1)
                    de_e = np.sqrt(d2_e[np.arange(len(target_b['verts'])), ie_e])
                    ve_e = np.where(de_e < 1e-4, ep_t['ear_w'][ie_e].max(1), 0.0)
                    em_u = np.zeros((size, size), np.uint8)
                    etris = target_b['tris'][(ve_e[target_b['tris']] > 0.05).any(1)]
                    for t_e in etris:
                        cv2.fillConvexPoly(em_u, np.round(target_b['uvs'][t_e] % 1 * size).astype(np.int32), 1)
                    k_ep = max(5, int(round(15 * sc))) | 1
                    ear_prot = cv2.dilate(em_u, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ep, k_ep))) > 0
            except Exception:  # noqa: BLE001
                ear_prot = np.zeros((size, size), bool)
            pre_ear_z = np.zeros((size, size), np.float32)
            pre_ear_z[ys_s, xs_s] = texproj.smoothstep(ear_z_s + 0.014, ear_z_s + 0.002, pos_s[:, 2]).astype(np.float32)
            cov_ok = np.ones((size, size), bool)
            if cover is not None:
                cov_rs = cover if cover.shape[:2] == (size, size) else cv2.resize(cover, (size, size), interpolation=cv2.INTER_AREA)
                cov_ok = cov_rs < 0.75
            rgb_sb_seed = (sb_ear > 0.15) & (pre_ear_z > 0.35) & (~ear_prot) & cov_ok & (t_dark > 0.35) if ear_prot.any() else np.zeros((size, size), bool)
            t_sb_seed = (((sb_ear > 0.15) & (t_hair > 0.06)) | rgb_sb_seed).astype(np.uint8)
            if t_sb_seed.any():
                from texedit import push_pull as _pp
                k_tsb = max(5, int(round(17 * sc))) | 1
                t_sb_dil = cv2.dilate(t_sb_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_tsb, k_tsb))).astype(np.float32)
                ear_clear = cv2.GaussianBlur((~ear_prot).astype(np.float32), (0, 0), max(1.5, size / 320.0)) if ear_prot.any() else 1.0
                t_sb_m = np.clip(cv2.GaussianBlur(t_sb_dil, (0, 0), max(2.2, size / 220.0)) * sb_ear * ear_clear * (1.0 - target_brow_prot), 0.0, 1.0)
                if t_sb_m.max() > 0.08:
                    sm_t = min(size, 512)
                    tt_sm = cv2.resize(tex[..., :3], (sm_t, sm_t), interpolation=cv2.INTER_AREA).astype(np.float32)
                    tm_sm = cv2.resize(t_sb_m, (sm_t, sm_t), interpolation=cv2.INTER_AREA) > 0.12
                    th_sm = cv2.resize(t_hair, (sm_t, sm_t), interpolation=cv2.INTER_AREA)
                    td_sm = cv2.resize(t_dark, (sm_t, sm_t), interpolation=cv2.INTER_AREA)
                    on_sm = cv2.resize(on.astype(np.float32), (sm_t, sm_t), interpolation=cv2.INTER_AREA) > 0.5
                    ep_sm = cv2.resize(ear_prot.astype(np.float32), (sm_t, sm_t), interpolation=cv2.INTER_AREA) > 0.3
                    kt_sm = ((~tm_sm) & (~ep_sm) & (th_sm < 0.08) & (td_sm < 0.25) & on_sm).astype(np.float32)
                    if kt_sm.sum() < 200:
                        kt_sm = ((~tm_sm) & (~ep_sm) & (th_sm < 0.08)).astype(np.float32)
                    if kt_sm.sum() > 200:
                        t_fill = cv2.resize(_pp(tt_sm, kt_sm), (size, size), interpolation=cv2.INTER_LINEAR)
                        tex = tex.copy()
                        tex[..., :3] = np.clip(
                            tex[..., :3].astype(np.float32) * (1.0 - t_sb_m[..., None]) + t_fill * t_sb_m[..., None],
                            0, 255,
                        ).astype(np.uint8)
                        tex[..., 3] = np.clip(tex[..., 3].astype(np.float32) * (1.0 - t_sb_m), 0, 255).astype(np.uint8)
                        t_hair = np.clip(t_hair * (1.0 - t_sb_m), 0.0, 1.0).astype(np.float32)
                        n_sz = nrm.shape[0]
                        t_sb_n = cv2.resize(t_sb_m, (n_sz, n_sz), interpolation=cv2.INTER_AREA)[..., None]
                        nrm_f = nrm.astype(np.float32)
                        nrm = np.clip(
                            nrm_f * (1.0 - t_sb_n) + cv2.GaussianBlur(nrm_f, (0, 0), max(4.0, n_sz / 96.0)) * t_sb_n,
                            0, 255,
                        ).astype(np.uint8)
        except Exception:  # noqa: BLE001
            sb_trim[:] = 0.0

    inpaint_m = np.maximum(brow_band.astype(np.float32), sb_trim)
    if (inpaint_m > 0.05).any():
        d_hair = np.clip(d_hair * (1.0 - inpaint_m), 0.0, 1.0).astype(np.float32)
        # Inpaint donor's own eyebrow tails & messy lower/cheekbone sideburns with STRICTLY clean donor skin
        # (exclude BOTH alpha hair `dh_sm` AND RGB-painted dark hair `dd_sm` so donors with alpha=0 sideburns
        # like 46237 never bleed dark hair colour back into the inpaint!).
        from texedit import push_pull
        sm_sz = min(size, 512)
        dt_sm = cv2.resize(d_tex[..., :3], (sm_sz, sm_sz), interpolation=cv2.INTER_AREA).astype(np.float32)
        im_sm = cv2.resize(inpaint_m, (sm_sz, sm_sz), interpolation=cv2.INTER_AREA) > 0.20
        dh_sm = cv2.resize(d_hair, (sm_sz, sm_sz), interpolation=cv2.INTER_AREA)
        dd_sm = cv2.resize(d_dark, (sm_sz, sm_sz), interpolation=cv2.INTER_AREA)
        known_sm = ((~im_sm) & (dh_sm < 0.15) & (dd_sm < 0.25)).astype(np.float32)
        if known_sm.sum() < 200:
            known_sm = ((~im_sm) & (dh_sm < 0.15)).astype(np.float32)
        if known_sm.sum() > 200:
            fill_sm = cv2.resize(push_pull(dt_sm, known_sm), (size, size), interpolation=cv2.INTER_LINEAR)
            bm_f = cv2.GaussianBlur(inpaint_m, (0, 0), max(2.0, size / 256.0))[..., None]
            d_tex = d_tex.copy()
            d_tex[..., :3] = np.clip(d_tex[..., :3].astype(np.float32) * (1.0 - bm_f) + fill_sm * bm_f, 0, 255).astype(np.uint8)
            d_tex[..., 3] = np.clip(d_tex[..., 3].astype(np.float32) * (1.0 - bm_f[..., 0]), 0, 255).astype(np.uint8)
    take = np.maximum(d_hair, t_hair)
    if cover is not None:
        cov_take = np.clip((0.6 - cover) / 0.3, 0, 1)
        if brow_band.any():
            cov_take = np.where(brow_band & (t_hair < 0.15), 0.0, cov_take)
        # Preserve target's already-clean synthesized cheek/ear-lobe skin inside trimmed sideburn zone
        # (unless base itself still had old sideburn hair `t_hair >= 0.15` to erase!).
        if (sb_trim > 0.05).any():
            cov_take = np.where(t_hair < 0.15, cov_take * (1.0 - sb_trim), cov_take)
        take = np.maximum(take, cov_take)
    take = np.where(on, take, 1.0).astype(np.float32)
    # a wide soft hand-over: the donor's own fade makes the hairline's edge; a narrow one cut it in steps
    take = cv2.GaussianBlur(cv2.dilate(take, np.ones((5, 5), np.uint8)), (0, 0), max(3, size / 100))
    d_tex = d_tex.astype(np.float32)
    d_tex[:, :, :3] = match_skin(d_tex, tex, d_hair, t_hair, on, cover)
    w = zone[..., None]
    rgb_w = (zone * np.clip(take, 0, 1) * (1.0 - target_brow_prot))[..., None]
    out = tex.astype(np.float32)
    out[:, :, :3] = tex[:, :, :3] * (1 - rgb_w) + d_tex[:, :, :3] * rgb_w
    out[:, :, 3:] = tex[:, :, 3:] * (1 - w) + d_tex[:, :, 3:] * w     # the donor's hair mask
    tex = np.clip(out, 0, 255).astype(np.uint8)
    d_nrm_raw = (Path(donor_dir) / 'sourceimages' / '#windx11' / 'face_nrm.ftex').read_bytes()
    d_nrm = np.asarray(ftex.to_image(d_nrm_raw).convert('RGBA'))
    d_nrm = texproj.remap_nrm_layout(d_nrm, nrm)
    if mirror:
        d_nrm = d_nrm[:, ::-1].copy()
        xc_n, _ = texproj.nrm_channels(nrm)
        d_nrm[..., xc_n] = 255 - d_nrm[..., xc_n]
    n = nrm.shape[0]
    wn = cv2.resize(rgb_w[..., 0], (n, n), interpolation=cv2.INTER_AREA)[..., None]
    d_nrm = cv2.resize(d_nrm, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    if (inpaint_m > 0.05).any():
        # Flatten donor's own eyebrow / trimmed sideburn normal bumps before blending onto target!
        im_n = cv2.resize(inpaint_m, (n, n), interpolation=cv2.INTER_AREA)[..., None]
        d_nrm = d_nrm * (1.0 - im_n) + cv2.GaussianBlur(d_nrm, (0, 0), max(4.0, n / 96.0)) * im_n
    nrm = np.clip(nrm * (1 - wn) + d_nrm * wn, 0, 255).astype(np.uint8)
    return tex, nrm


def _beard_off(fm, skin, P, keep_beard):
    """Per fox_hair mesh of fm: degenerate the triangles that are (keep_beard False) or are not (True)
    moustache / beard. -> indices of the meshes that had beard."""
    had = []
    for m in fm.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        f = np.array(fm.faces(m))
        k = beard_faces(np.array(fm.positions(m)), f, skin, P)
        if not k.any():
            continue
        had.append(m['index'])
        drop = (k == 0) if keep_beard else (k > 0)
        if drop.any():
            f[drop] = f[drop][:, :1]
            fm.set_faces(m, f)
    return had


def beard_graft(hair_bytes, beard_dir, beard_b, target_verts, target_b, P):
    """A separate beard base: its 3D moustache / beard cards, moved onto the target head like the hair
    (head_field), go into hair_high (hair_bytes: the hair base's, already on the target) in place of the
    hair base's own (taken off); the beard base's other cards and its head shells stay out. Their strand
    textures are renamed beard_<name> (no clash with the hair's; and the moustache & beard colours
    apply to them, texproj.strand_part). -> (hair_high bytes, {ftex name: bytes}, cards meshes added)."""
    from fmdl import append_meshes
    field = head_field(beard_b, target_verts, target_b['uvs'])
    bm = Fmdl(fpk.files((Path(beard_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    for m in bm.meshes:
        pts = np.array(bm.positions(m))
        bm.set_positions(m, [tuple(p) for p in pts + field(pts)])
    skin = np.asarray(target_verts)
    picks = _beard_off(bm, skin, P, keep_beard=True)
    if not picks:
        return hair_bytes, {}, 0
    hm = Fmdl(hair_bytes)
    _beard_off(hm, skin, P, keep_beard=False)
    si = Path(beard_dir) / 'sourceimages' / '#windx11'
    rename, textures = {}, {}
    for m in bm.meshes:
        if m['index'] not in picks:
            continue
        for name in m['textures'].values():
            f = si / (Path(name).stem + '.ftex')
            if not name.startswith('face_') and f.exists() and name not in rename:
                rename[name] = 'beard_' + name
                textures['beard_' + f.name] = f.read_bytes()
    return append_meshes(bytes(hm.data), bytes(bm.data), picks, rename), textures, len(picks)
