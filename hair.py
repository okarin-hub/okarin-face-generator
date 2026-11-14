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

BROWS, CHIN, EAR_L, EAR_R = (105, 334), 152, 234, 454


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
    return rbf_field(src, dst[keep] - src)


def hair_zone(verts, uvs, tris, P, size, feather=8.0):
    """Scalp + back-of-head area in UV space (0..1), starting ~2 cm above the brows; the back of
    the head starts behind the ears (2 cm behind the tragus landmark), so a bearded donor's
    sideburns and jaw beard in front of the ears don't come along with its scalp paint. Texels the
    face mesh doesn't use are the scalp of hair_high's skin mesh (the donor's now): all donor."""
    import beard
    ys, xs, pos = beard.texel_positions(verts, uvs, tris, size)
    brow_y = P[list(BROWS), 1].mean()
    ear_z = min(P[EAR_L, 2], P[EAR_R, 2])
    z = (pos[:, 1] > brow_y + 0.02) | ((pos[:, 2] < ear_z - 0.02) & (pos[:, 1] > P[CHIN, 1]))
    m = np.ones((size, size), np.float32)
    m[ys, xs] = z
    return cv2.GaussianBlur(m, (0, 0), feather)


def match_skin(d_rgba, t_rgba, zone):
    """Shift the donor's scalp *skin* (alpha = hair mask is low) to the target's skin tone in the
    zone, so a ruddier/paler donor forehead doesn't leave a band; hair texels keep their color."""
    def lab(a):
        return cv2.cvtColor(np.clip(a[:, :, :3], 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    dl, tl = lab(d_rgba), lab(t_rgba)
    d_skin = (zone > 0.5) & (d_rgba[:, :, 3] < 50)
    t_skin = (zone > 0.5) & (t_rgba[:, :, 3] < 50)
    if d_skin.sum() < 500 or t_skin.sum() < 500:
        return d_rgba[:, :, :3]
    shift = tl[t_skin].mean(0) - dl[d_skin].mean(0)
    skin_w = (1 - np.clip(d_rgba[:, :, 3:] / 255, 0, 1))
    out = np.clip(dl + shift * skin_w, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB).astype(np.float32)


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


def transplant(donor_dir, donor_b, target_verts, target_b, P, tex, nrm):
    """-> (deformed donor hair_high.fmdl bytes, {ftex name: bytes}, tex, nrm) for the target."""
    field = head_field(donor_b, target_verts, target_b['uvs'])
    files = fpk.files((Path(donor_dir) / '#Win' / 'face.fpk').read_bytes())
    hair = Fmdl(files['hair_high.fmdl'])
    for m in hair.meshes:
        pts = np.array(hair.positions(m))
        hair.set_positions(m, [tuple(p) for p in pts + field(pts)])

    # scalp paint + hair mask from the donor, by UV (identical layouts)
    size = tex.shape[0]
    w = hair_zone(target_verts, target_b['uvs'], target_b['tris'], P, size)[..., None]
    d_tex = cv2.resize(donor_b['tex'], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    d_tex[:, :, :3] = match_skin(d_tex, tex, w[..., 0])
    tex = np.clip(tex * (1 - w) + d_tex * w, 0, 255).astype(np.uint8)
    d_nrm_raw = (Path(donor_dir) / 'sourceimages' / '#windx11' / 'face_nrm.ftex').read_bytes()
    d_nrm = np.asarray(ftex.to_image(d_nrm_raw).convert('RGBA'))
    n = nrm.shape[0]
    wn = cv2.resize(w[..., 0], (n, n), interpolation=cv2.INTER_AREA)[..., None]
    d_nrm = cv2.resize(d_nrm, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    nrm = np.clip(nrm * (1 - wn) + d_nrm * wn, 0, 255).astype(np.uint8)
    return bytes(hair.data), donor_textures(donor_dir, hair), tex, nrm
