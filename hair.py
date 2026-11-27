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


def correspondence(donor_uvs, target_uvs):
    """Index into donor verts for every target vert (same UV), asserting the layouts match."""
    d = np.linalg.norm(target_uvs[:, None] - donor_uvs[None], axis=-1)
    j = d.argmin(1)
    assert np.percentile(d[np.arange(len(j)), j], 95) < 1e-3, 'donor and target UV layouts differ'
    return j


def head_field(donor_b, target_verts, target_uvs):
    from shape import rbf_field
    j = correspondence(donor_b['uvs'], target_uvs)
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
    ys, xs, pos = beard.texel_positions(verts, uvs, tris, size)
    brow_y = P[list(BROWS), 1].mean()
    ear_z = min(P[EAR_L, 2], P[EAR_R, 2])
    eye = P[list(EYES_OUT)]
    cx, half = eye[:, 0].mean(), np.abs(eye[:, 0] - eye[:, 0].mean()).max()
    # Above eye level there is never a beard, so always overlap back-of-head (ear_z - 0.02) by 5 mm (`back = 0.025`):
    # `back = 0.0` for bearded faces left a 20 mm unpainted dead zone above the ear (pale diagonal temple seam on Julian!).
    # Keep full temple reach so base's old dark temple hair is 100% replaced cleanly (no dark temple puff on Syahrul!);
    # donor eyebrow tail protection is handled cleanly in `transplant()` via `brow_mask`!
    low, back = (0.0 if bearded else -0.03), 0.025
    temple = ((pos[:, 1] > eye[:, 1].mean() + low) & (np.abs(pos[:, 0] - cx) > half + 0.008) & (pos[:, 2] > ear_z - back)).astype(np.float32)
    # Smooth 36 mm vertical transition across back-of-head -> neck (strictly behind ears & above lower-neck donor tattoos!)
    back_z = np.clip((ear_z - 0.015 - pos[:, 2]) / 0.022, 0.0, 1.0)
    back_z = back_z * back_z * (3.0 - 2.0 * back_z)
    back_y = np.clip((pos[:, 1] - (P[CHIN, 1] - 0.008)) / 0.036, 0.0, 1.0)
    back_y = back_y * back_y * (3.0 - 2.0 * back_y)
    top_y = np.clip((pos[:, 1] - (brow_y + 0.012)) / 0.018, 0.0, 1.0)
    top_y = top_y * top_y * (3.0 - 2.0 * top_y)
    z = np.maximum(np.maximum(top_y, back_z * back_y), temple)
    m = np.ones((size, size), np.float32)
    m[ys, xs] = z
    on = np.zeros((size, size), bool)
    on[ys, xs] = True
    return cv2.GaussianBlur(m, (0, 0), max(feather, size / 140.0)), on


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
    sig = size / 48
    low = lambda a, k: cv2.GaussianBlur(push_pull(cv2.GaussianBlur(a, (0, 0), 2), k), (0, 0), sig)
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

    # scalp paint + hair mask from the donor, by UV (identical layouts). On the face mesh, skin
    # stays the target's (the photo's forehead) unless the donor paints hair there or the target
    # (the base) has hair the donor doesn't; the scalp (off the face mesh) is all donor.
    import texproj
    size = tex.shape[0]
    zone, on = hair_zone(target_verts, target_b['uvs'], target_b['tris'], P, size, bearded=bearded)
    d_tex = cv2.resize(donor_b['tex'], (size, size), interpolation=cv2.INTER_AREA)
    d_hair, t_hair = texproj.hair_mask(d_tex), texproj.hair_mask(tex)
    # Strip ONLY the donor's painted eyebrows from `d_tex` & `d_hair` inside the eyebrow band (preserving 100%
    # of donor's clean side-temple hairline so base's old temple hair still gets erased with ZERO phantom donor
    # eyebrow tail grafting onto target's temple like 59418 on Syahrul!).
    brow_m = cv2.resize(texproj.brow_mask(target_verts, target_b['uvs'], P, size=256), (size, size), interpolation=cv2.INTER_LINEAR)
    # Stretch horizontally slightly outward to cover wider western donor eyebrow tails without touching side hair
    kh_b = max(3, int(size // 42)) | 1
    kv_b = max(3, int(size // 128)) | 1
    brow_band = cv2.dilate((brow_m > 40).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh_b, kv_b))) > 0
    if brow_band.any():
        d_hair = np.where(brow_band, 0.0, d_hair).astype(np.float32)
        # Inpaint donor's own eyebrow pixels in d_tex with clean surrounding donor forehead skin so even low-cover
        # temple blending NEVER copies a dark donor eyebrow streak!
        from texedit import push_pull
        sm_sz = min(size, 512)
        dt_sm = cv2.resize(d_tex[..., :3], (sm_sz, sm_sz), interpolation=cv2.INTER_AREA).astype(np.float32)
        bb_sm = cv2.resize(brow_band.astype(np.float32), (sm_sz, sm_sz), interpolation=cv2.INTER_AREA) > 0.2
        dh_sm = cv2.resize(d_hair, (sm_sz, sm_sz), interpolation=cv2.INTER_AREA)
        known_sm = ((~bb_sm) & (dh_sm < 0.15)).astype(np.float32)
        if known_sm.sum() > 200:
            fill_sm = cv2.resize(push_pull(dt_sm, known_sm), (size, size), interpolation=cv2.INTER_LINEAR)
            bm_f = cv2.GaussianBlur(brow_band.astype(np.float32), (0, 0), max(2.0, size / 256.0))[..., None]
            d_tex = d_tex.copy()
            d_tex[..., :3] = np.clip(d_tex[..., :3].astype(np.float32) * (1.0 - bm_f) + fill_sm * bm_f, 0, 255).astype(np.uint8)
            d_tex[..., 3] = np.clip(d_tex[..., 3].astype(np.float32) * (1.0 - bm_f[..., 0]), 0, 255).astype(np.uint8)
    take = np.maximum(d_hair, t_hair)
    if cover is not None:
        cov_take = np.clip((0.6 - cover) / 0.3, 0, 1)
        if brow_band.any():
            cov_take = np.where(brow_band & (t_hair < 0.15), 0.0, cov_take)
        take = np.maximum(take, cov_take)
    take = np.where(on, take, 1.0).astype(np.float32)
    # a wide soft hand-over: the donor's own fade makes the hairline's edge; a narrow one cut it in steps
    take = cv2.GaussianBlur(cv2.dilate(take, np.ones((5, 5), np.uint8)), (0, 0), max(3, size / 100))
    d_tex = d_tex.astype(np.float32)
    d_tex[:, :, :3] = match_skin(d_tex, tex, d_hair, t_hair, on, cover)
    w = zone[..., None]
    rgb_w = (zone * np.clip(take, 0, 1))[..., None]
    out = tex.astype(np.float32)
    out[:, :, :3] = tex[:, :, :3] * (1 - rgb_w) + d_tex[:, :, :3] * rgb_w
    out[:, :, 3:] = tex[:, :, 3:] * (1 - w) + d_tex[:, :, 3:] * w     # the donor's hair mask
    tex = np.clip(out, 0, 255).astype(np.uint8)
    d_nrm_raw = (Path(donor_dir) / 'sourceimages' / '#windx11' / 'face_nrm.ftex').read_bytes()
    d_nrm = np.asarray(ftex.to_image(d_nrm_raw).convert('RGBA'))
    n = nrm.shape[0]
    wn = cv2.resize(rgb_w[..., 0], (n, n), interpolation=cv2.INTER_AREA)[..., None]
    d_nrm = cv2.resize(d_nrm, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    nrm = np.clip(nrm * (1 - wn) + d_nrm * wn, 0, 255).astype(np.uint8)
    return bytes(hair.data), donor_textures(donor_dir, hair), tex, nrm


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
