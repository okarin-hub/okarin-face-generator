"""Remove the base face's beard, moustache and sideburns from its textures.

face_bsm_alp: RGB = skin color, alpha = hair mask (scalp hair, brows, beard). Inside a beard
zone built from landmarks (lips excluded), hair specks are closed away, dense beard is pulled
toward clean cheek skin, and the alpha hair mask is cleared. face_nrm gets its stubble bumps
flattened in the same zone.
"""
import sys
import cv2
import numpy as np
from matplotlib.path import Path as Poly
import raster
from texedit import push_pull

LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
NOSE_BOTTOM, CHIN, EAR_L, EAR_R = 2, 152, 234, 454
EYE_OUTER = (33, 263)
CHEEK_SAMPLE = (50, 280, 101, 330)  # mid-cheek landmarks: beard-free skin reference


def texel_positions(verts, uvs, tris, size):
    tri_id, bary = raster.uv_bake(uvs, tris, size)
    ys, xs = np.nonzero(tri_id >= 0)
    W = bary[ys, xs][:, :, None]
    return ys, xs, (W * verts[tris[tri_id[ys, xs]]]).sum(1)


def zone(verts, uvs, tris, P, size, feather=6.0):
    """Beard zone weight (size x size, 0..1) in UV space; P = base landmarks on the mesh."""
    ys, xs, pos = texel_positions(verts, uvs, tris, size)
    x, y, z = pos.T
    cx = (P[EAR_L, 0] + P[EAR_R, 0]) / 2
    eye_y = P[list(EYE_OUTER), 1].mean()
    eye_half = abs(P[EYE_OUTER[0], 0] - P[EYE_OUTER[1], 0]) / 2
    # each side against its own ear landmark: with the deeper of the two for both (they can sit 7 mm apart) and 15 mm
    # behind it, the zone took the front of the other ear - beard.remove / paint left a pale smooth patch on it
    own = np.where((x - cx) * (P[EAR_L, 0] - cx) > 0, EAR_L, EAR_R)
    # at ear height: just behind where the photos start painting (texproj.project, ears) - further back it cleared
    # skin nothing painted again (a pale strip by the ear); below the ear lobe the jaw runs back under it, as before
    # (stopping at the ear's front there left a bearded base's jaw beard as dark stripes)
    ear_band = y > P[[EAR_L, EAR_R], 1].mean() - EAR_LOBE
    front = np.where(ear_band, z > P[[EAR_L, EAR_R], 2].max() - 0.010, z > P[[EAR_L, EAR_R], 2].min() - 0.015)
    inside_ears = np.abs(x - cx) < np.abs(P[own, 0] - cx) + 0.002
    above_neck = y > P[CHIN, 1] - 0.05
    lower_face = y < P[NOSE_BOTTOM, 1] + 0.002                      # moustache, beard, chin, under-chin
    # beyond the eye's outer corner up to eye level, where a bearded face's hair transplant zone starts
    # (hair.hair_zone): stopping 1.2 cm below it left the base's own sideburn hair in the gap, a dark lump beside the
    # eyes under lighter donor skin (185200); over the eye itself it took the outer lower lid
    sideburns = (np.abs(x - cx) > 0.7 * eye_half) & ((y < eye_y - 0.012) | ((np.abs(x - cx) > eye_half + 0.008) & (y < eye_y)))
    lips = Poly(P[LIPS_OUTER, :2]).contains_points(pos[:, :2]) & (z > P[LIPS_OUTER, 2].min() - 0.01)
    m = np.zeros((size, size), np.float32)
    m[ys, xs] = (front & inside_ears & above_neck & (lower_face | sideburns) & ~lips).astype(np.float32)
    lip_keep = np.zeros_like(m)
    lip_keep[ys, xs] = lips
    m = cv2.GaussianBlur(m, (0, 0), feather)
    # lips stay untouched even after feathering
    return m * (1 - cv2.dilate(lip_keep, np.ones((5, 5), np.uint8)))


def moustache_mask(verts, uvs, tris, P, size, feather=4.0):
    """0..1 UV mask covering strictly the upper-lip moustache area (between nose base and mouth line, never chin)."""
    ys, xs, pos = texel_positions(verts, uvs, tris, size)
    x, y, z = pos.T
    cx = float((P[MOUTH_CORNERS[0], 0] + P[MOUTH_CORNERS[1], 0]) / 2)
    half = max(float(abs(P[MOUTH_CORNERS[0], 0] - P[MOUTH_CORNERS[1], 0]) / 2), 0.022)
    y_hi = float(P[NOSE_BOTTOM, 1]) + 0.002
    y_lo = float(P[UPPER_LIP, 1]) - 0.001
    z_min = float(min(P[MOUTH_CORNERS[0], 2], P[MOUTH_CORNERS[1], 2])) - 0.012
    in_m = (np.abs(x - cx) < 1.24 * half) & (y <= y_hi) & (y >= y_lo) & (z > z_min)
    m = np.zeros((size, size), np.float32)
    m[ys, xs] = in_m.astype(np.float32)
    m = np.clip(cv2.GaussianBlur(m, (0, 0), feather), 0.0, 1.0)
    # Hard-zero strictly below mouth seam so moustache-only never leaves chin stubble!
    below = np.zeros((size, size), bool)
    below[ys, xs] = y < float(P[LOWER_LIP, 1]) + 0.002
    m[below] = 0.0
    return m


def cheek_tone(verts, uvs, tris, P, tex_rgb, size):
    ys, xs, pos = texel_positions(verts, uvs, tris, size)
    near = np.zeros(len(pos), bool)
    for i in CHEEK_SAMPLE:
        near |= np.linalg.norm(pos - P[i], axis=1) < 0.008
    return np.median(tex_rgb[ys[near], xs[near]].astype(np.float32), axis=0)


def cheek_centers(verts, uvs, tris, P, size):
    """Texel (y, x) of each mid-cheek (landmarks 50 / 280): the pore donors for remove()."""
    ys, xs, pos = texel_positions(verts, uvs, tris, size)
    out = []
    for i in CHEEK_SAMPLE[:2]:
        near = np.linalg.norm(pos - P[i], axis=1) < 0.008
        if near.any():
            out.append((int(np.median(ys[near])), int(np.median(xs[near]))))
    return out


def pore_noise(h, w, scale):
    """Pore-sized band-pass noise (std 1), the same for every run (pipeline and GUI agree)."""
    n = np.random.default_rng(7).standard_normal((h, w)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.7 * scale) - cv2.GaussianBlur(n, (0, 0), 2.0 * scale)
    return n / (n.std() + 1e-6)


def cheek_roughness(img, centers, hairy, sigma):
    """Std per channel of the fine detail (high-pass at sigma) on the cleanest cheek patch, or None."""
    h, w = img.shape[:2]
    r = max(8, h // 32)
    best = None
    for cy, cx in centers:
        if r <= cy < h - r and r <= cx < w - r:
            bad = hairy[cy - r:cy + r, cx - r:cx + r].mean()
            if best is None or bad < best[0]:
                best = (bad, cy, cx)
    if best is None:
        return None
    _, cy, cx = best
    p = img[cy - 2 * r:cy + 2 * r, cx - 2 * r:cx + 2 * r].astype(np.float32)
    hp = p - cv2.GaussianBlur(p, (0, 0), sigma)
    return hp[r:-r, r:-r].reshape(-1, img.shape[2]).std(0)


INK_DROP = 12        # Lab L: a neck texel this much darker than its 8 px surroundings is ink (a tattoo's lines)
# the jaw line from one jaw angle to the other through the chin (the oval on up to the ears, 58 / 288 / 132 / 361,
# climbs nearly straight: read by x it put the line by the ear up at the lobe and left "BLESSED"'s top letter)
JAW_OVAL = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]


def neck_ink(verts, uvs, tris, P, tex_rgba):
    """The base's own neck tattoos off its texture (-> (texture, ink texel count)): under the jaw line, clear of the ears
    and the collar (the beard zone too: its beard is off already - leaving it out kept "BLE" of "BLESSED"), thin dark marks are painted over from the skin round them (push_pull). The photo
    paints the face and upper neck only, so base 140018's "BLESSED" under the ear came along on 635336."""
    size = tex_rgba.shape[0]
    ys, xs, pos = texel_positions(verts, uvs, tris, size)
    x, y = pos[:, 0], pos[:, 1]
    region = np.zeros((size, size), bool)
    # under the jaw line (face oval from ear lobe to ear lobe through the chin), 5 mm clear of it; beyond the jaw
    # angles, under the ear lobes: the mouth and chin sit below the lobes too
    jaw = P[JAW_OVAL]
    jaw = jaw[~np.isnan(jaw[:, 0])]
    jaw = jaw[np.argsort(jaw[:, 0])]
    lobe = np.nanmean(P[[EAR_L, EAR_R], 1]) - EAR_LOBE
    # behind the jaw angles right up to the lobe line (the top letter of "BLESSED" sat just under the lobe)
    under = np.where((x > jaw[0, 0]) & (x < jaw[-1, 0]),
                     np.minimum(np.interp(x, jaw[:, 0], jaw[:, 1]), lobe) - 0.005, lobe + 0.002)
    import shape
    # the ear: out beside the tragus, above the lobe line (its dark folds are up there; the estimated line ran through
    # "BLESSED"'s top letter, well under 140018's actual lobe)
    cx, half = shape._ears(P)
    ear = (np.abs(x - cx) > half - 0.005) & (y > lobe + 0.003)
    sel = (y < under) & (y > verts[:, 1].min() + 0.015) & ~ear
    region[ys[sel], xs[sel]] = True
    inside = cv2.erode(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out, n = tex_rgba, 0
    for _ in range(2):   # twice: a bold stroke's dark core is wider than the 24 px look round it (101455)
        L = cv2.cvtColor(np.ascontiguousarray(out[:, :, :3]), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
        # thin lines against 8 px round them; bold lettering (101455's script on Julian) against 24 px
        ink = ((L < cv2.GaussianBlur(L, (0, 0), 8) - INK_DROP) | (L < cv2.GaussianBlur(L, (0, 0), 24) - 1.5 * INK_DROP)) & inside
        if not ink.any():
            break
        n += int(ink.sum())
        # filled from the skin round it (push_pull), wide enough to take the strokes' soft grey rim too: cv2.inpaint
        # drew from that rim and left bold lettering as a grey smear
        ink = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(np.float32)
        rgb = out[:, :, :3].astype(np.float32)
        m = cv2.GaussianBlur(ink, (0, 0), 2)[..., None]
        out = out.copy()
        out[:, :, :3] = np.clip(rgb * (1 - m) + push_pull(rgb, 1 - ink) * m + 0.5, 0, 255).astype(np.uint8)
    return out, n


def remove(tex_rgba, nrm_rgba, w, skin, strength=1.0, pores=()):
    """Returns cleaned (bsm RGBA, nrm RGBA). w = zone weight, skin = reference RGB (cheek tone).
    Inside the zone, beard (darker than the cheek skin, or painted hair in the alpha mask) is
    replaced by skin filled in from the clean skin around it (push_pull) plus pores: band-pass
    noise as rough as a clean cheek (pores = cheek_centers), also as bumps in the flattened normal
    map. Without them the filled jaw was smooth as plastic; tiling a cheek patch showed a pattern. Tinting the
    beard toward the cheek colour left a lumpy pink patch with a bright rim around it."""
    w = np.clip(w * strength, 0, 1)
    rgb = tex_rgba[:, :, :3].astype(np.float32)
    # hair-ness from colour only (the alpha mask is unreliable: all white on some bases): darker or
    # greyer than the cheek skin, not redder (lips)
    lab = cv2.cvtColor(np.clip(cv2.GaussianBlur(rgb, (0, 0), 2), 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = cv2.cvtColor(np.clip(skin, 0, 255).astype(np.uint8)[None, None], cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    ref_c = np.hypot(ref[1] - 128, ref[2] - 128)
    score = (ref[0] - lab[..., 0]) * 100 / 255 + 1.2 * np.maximum(ref_c - chroma, 0) - 0.6 * np.maximum(chroma - ref_c, 0)
    darkish = np.clip((score - 4) / 12, 0, 1)                           # anything hair-like, anywhere
    beard = cv2.GaussianBlur(cv2.dilate(darkish, np.ones((7, 7), np.uint8)), (0, 0), 4) * (w > 0.02)
    # skin samples: clean skin only (no hair, brows, lips or mouth anywhere), preferring the zone's rim
    known = (1 - cv2.dilate(darkish, np.ones((5, 5), np.uint8))) * (1 - beard)
    fill = cv2.GaussianBlur(push_pull(cv2.GaussianBlur(rgb, (0, 0), 2), known), (0, 0), 2)
    scale = rgb.shape[0] / 1024
    rough = cheek_roughness(rgb, pores, darkish, 2.5 * scale)
    if rough is not None:  # as rough as the cheek, one noise for all channels (pores are darker spots)
        detail = pore_noise(*rgb.shape[:2], scale)[..., None] * np.maximum(rough, 1.0)
    else:  # no cheek in reach: a little of the original detail
        detail = 0.25 * (rgb - cv2.GaussianBlur(rgb, (0, 0), 1.5))
    clean = rgb * (1 - beard[..., None]) + (fill + detail) * beard[..., None]

    out = tex_rgba.copy()
    out[:, :, :3] = np.clip(rgb * (1 - w[..., None]) + clean * w[..., None], 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(tex_rgba[:, :, 3] * (1 - w), 0, 255).astype(np.uint8)
    w = w[..., None]

    import texproj
    xc, yc = texproj.nrm_channels(nrm_rgba)
    n = nrm_rgba.astype(np.float32)
    k = n.shape[0] / rgb.shape[0]  # nrm may be smaller
    flat = cv2.GaussianBlur(n, (0, 0), 4 * k)
    nrough = cheek_roughness(np.dstack([n[..., xc], n[..., yc]]), [(int(y * k), int(x * k)) for y, x in pores],
                             cv2.resize(darkish, n.shape[1::-1], interpolation=cv2.INTER_AREA), 2.5 * n.shape[0] / 1024)
    if nrough is not None:  # the pores as bumps: slopes of the same noise in X / Y (other channels stay native)
        hgt = cv2.resize(pore_noise(*rgb.shape[:2], scale), n.shape[1::-1], interpolation=cv2.INTER_AREA)
        for ci, (c, g) in enumerate(((xc, cv2.Sobel(hgt, cv2.CV_32F, 1, 0)), (yc, -cv2.Sobel(hgt, cv2.CV_32F, 0, 1)))):
            flat[..., c] += g / (g.std() + 1e-6) * nrough[ci]
    wn = cv2.resize(w[..., 0], n.shape[1::-1], interpolation=cv2.INTER_AREA)[..., None]
    nrm = np.clip(n * (1 - wn) + flat * wn, 0, 255).astype(np.uint8)
    return out, nrm


# ---- the photo's own beard, carried onto the whole beard zone ----------------------------------------
JAW_EDGE, MOUTH_CORNERS, UPPER_LIP, LOWER_LIP = (234, 454), (61, 291), 0, 17
JAW_ANGLE = (172, 397)                  # where the jaw turns up to the ear
# the face's edge in front of each ear, tragus down to the ear lobe (where a sideburn joins the beard),
# and the temple point above: (player's right, player's left)
SIDEBURN = (([234, 93, 132], 127), ([454, 323, 361], 356))
EAR_LOBE = 0.02                         # m, ear landmarks (234 / 454, tragus) down to the ear lobe
SIDEBURN_MIN = 0.2                      # sideburn-ness of that strip (darkness + grain, as the zones) that counts
# beard-ness of a zone (photo_beard: darkness against the cheeks + strand grain) that counts as a beard /
# moustache: bearded photos 0.30-0.44 (a light beard 0.35-0.39), clean-shaven / light stubble 0.03-0.17
BEARD_MIN = MOUSTACHE_MIN = 0.2


def is_goatee(stats):
    """A chin beard with a shaved jaw: the jaw clearly less bearded than the chin - unless the jaw is full of strands
    and somewhat dark (a light beard on fair skin: Luiz Gustavo, jaw 0.20 at grain 2.05; goatees 0.63-1.02, full
    beards 1.71-4.31; stubble that only shows as grain, jaw < 0.15, stays a goatee), OR clear cool/desaturated
    blonde/light jaw stubble (jaw_grain >= 1.8 and jaw_dc >= 5.0: Simon Graves).
    A jaw smoother than the cheek (jaw_grain < 1.0) with less darkness than the chin is jaw shadow, not beard (238282)."""
    jg = stats.get('jaw_grain', 0)
    if jg >= 1.8 and stats.get('jaw_dc', 0.0) >= 5.0:
        return False
    if jg >= 1.6 and stats['jaw'] >= 0.15:
        return False
    if 0 < jg < 1.0 and stats['jaw'] < 0.85 * stats['chin']:
        return True
    return stats['jaw'] < 0.3 and stats['jaw'] < 0.75 * stats['chin']


def _score(lab, ref):
    """Beard-ness score of Lab pixels against the cheek's Lab (remove()'s test: darker or greyer, not redder)."""
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    ref_c = np.hypot(ref[1] - 128, ref[2] - 128)
    return (ref[0] - lab[..., 0]) * 100 / 255 + 1.2 * np.maximum(ref_c - chroma, 0) - 0.6 * np.maximum(chroma - ref_c, 0)


def photo_beard(rgb, lm):
    """How bearded the face in a frontal photo is. -> (hair HxW 0..1 on the lower face, {'moustache', 'chin',
    'jaw': how much darker than the cheek, share of its lightness}, beard tone (L share of the cheek's, Lab a, b), moustache zone HxW bool,
    lower face HxW bool: where hair was looked for)."""
    import texproj
    h, w = rgb.shape[:2]
    face_w = abs(lm[JAW_EDGE[0], 0] - lm[JAW_EDGE[1], 0])
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), max(0.8, face_w / 300)), cv2.COLOR_RGB2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    near = np.zeros((h, w), bool)
    for i in CHEEK_SAMPLE:
        near |= np.hypot(xx - lm[i, 0], yy - lm[i, 1]) < 0.04 * face_w
    ref = np.median(lab[near], axis=0)
    # hair: clearly darker / greyer than the cheek AND grainy (fine detail as strong as hair, not a smooth
    # shadow: under the lower lip, under the chin, the face's own outline gave false beards)
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    s = max(0.7, face_w / 250)
    hp = L - cv2.GaussianBlur(L, (0, 0), 2.5 * s)
    grain = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 3 * s))
    grain /= np.median(grain[near]) + 1e-6
    sc = _score(lab, ref)
    # a dense beard is dark and smooth: far darker than any shadow counts without grain
    sb = {}
    hair = np.clip((sc - 8) / 12, 0, 1) * np.maximum(np.clip((grain - 1.1) / 0.8, 0, 1), np.clip((sc - 18) / 8, 0, 1))
    oval = np.zeros((h, w), np.uint8)
    cv2.fillPoly(oval, [np.round(lm[texproj.FACE_OVAL, :2]).astype(np.int32)], 1)
    oval_er = cv2.erode(oval, np.ones((3, 3), np.uint8), iterations=max(1, int(0.03 * face_w)))  # not its outline
    oval_chin = cv2.erode(oval, np.ones((3, 3), np.uint8), iterations=max(1, int(0.015 * face_w)))  # keeps compact chin-tip goatees
    lips = np.zeros((h, w), np.uint8)
    cv2.fillPoly(lips, [np.round(lm[LIPS_OUTER, :2]).astype(np.int32)], 1)
    lips = cv2.dilate(lips, np.ones((3, 3), np.uint8), iterations=max(1, int(0.035 * face_w)))
    lower = (oval_er > 0) & (yy > lm[NOSE_BOTTOM, 1] + 0.01 * face_w) & (lips == 0)
    cx = (lm[MOUTH_CORNERS[0], 0] + lm[MOUTH_CORNERS[1], 0]) / 2
    half = abs(lm[MOUTH_CORNERS[0], 0] - lm[MOUTH_CORNERS[1], 0]) / 2
    chin_z = (oval_chin > 0) & (lips == 0) & (yy > lm[LOWER_LIP, 1]) & (np.abs(xx - cx) < 1.2 * half)
    lower = lower | chin_z
    top = np.clip((yy - lm[NOSE_BOTTOM, 1]) / (0.08 * face_w), 0, 1)   # fades in below the nose: no hard line
    hair = hair * lower * top
    zones = {'moustache': lower & (yy < lm[UPPER_LIP, 1]) & (np.abs(xx - cx) < 1.1 * half),
             'chin': chin_z,
             'jaw': lower & (np.abs(xx - cx) > 1.2 * half)}
    lab0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    cheek = np.median(lab0[near], axis=0)
    cheek_c = float(np.hypot(cheek[1] - 128.0, cheek[2] - 128.0))
    # sideburns: the strip just inside the face's edge in front of each ear (a thin one is right at the edge)
    full_oval = np.zeros((h, w), np.uint8)
    cv2.fillPoly(full_oval, [np.round(lm[texproj.FACE_OVAL, :2]).astype(np.int32)], 1)
    for key, (chain, _top) in zip(('sideburn_r', 'sideburn_l'), SIDEBURN):
        d = np.full((h, w), np.inf, np.float32)
        for a, b in zip(chain, chain[1:]):
            p, q = lm[a, :2], lm[b, :2]
            ab = q - p
            t = np.clip(((xx - p[0]) * ab[0] + (yy - p[1]) * ab[1]) / max(ab @ ab, 1e-6), 0, 1)
            d = np.minimum(d, np.hypot(xx - (p[0] + t * ab[0]), yy - (p[1] + t * ab[1])))
        strip = (d < 0.04 * face_w) & (full_oval > 0)
        zones_extra = strip if strip.sum() >= 10 else None
        if zones_extra is None:
            sb[key] = 0.0
            continue
        sb[key] = float((cheek[0] - lab0[..., 0][strip]).mean() / max(cheek[0], 1)
                        + 0.08 * max(float(np.median(grain[strip])) - 2, 0))
    # Poin 3: refined light-stubble & compact goatee detection combining darkness, strand grain, and cool/neutral
    # chroma drop vs warm cheek skin (catches light/blonde stubble & dark-skin thin moustache/chin tufts with
    # zero false positives on clean-shaven or warm-shadowed jaws!).
    stats = {}
    for k, z in zones.items():
        if not z.any():
            stats[k] = 0.0
            continue
        zl = lab0[z]
        zg = grain[z]
        med_g = float(np.median(zg))
        dark = float((cheek[0] - zl[:, 0]).mean() / max(cheek[0], 1.0))
        zc = np.hypot(zl[:, 1] - 128.0, zl[:, 2] - 128.0)
        dc = float((cheek_c - zc).mean())
        stubble_c = 0.014 * float(np.clip(dc - 2.5, 0.0, 10.0)) * float(np.clip((med_g - 0.55) / 0.35, 0.0, 1.0))
        g_gate = float(np.clip((med_g - 0.40) / 0.25, 0.0, 1.0))
        base_s = (dark + 0.08 * min(max(med_g - 2.0, 0.0), 2.0) + stubble_c) * g_gate
        if k in ('chin', 'moustache'):
            px_dark = (cheek[0] - zl[:, 0]) / max(cheek[0], 1.0)
            px_grey = np.clip((cheek_c - zc) - 1.5, 0.0, 14.0) / 45.0
            px_sc = px_dark + px_grey
            q82 = float(np.percentile(px_sc, 82))
            top_m = px_sc >= q82
            top_g = float(np.median(zg[top_m])) if top_m.any() else med_g
            top_dc = float((cheek_c - zc[top_m]).mean()) if top_m.any() else dc
            dc_min = 4.5 if k == 'moustache' else 3.5
            tuft_s = (0.72 * q82 if (top_dc > dc_min and top_g > 0.65) else 0.0)
            base_s = max(base_s, tuft_s)
        stats[k] = float(base_s)
    stats.update(sb)
    stats['jaw_grain'] = float(np.median(grain[zones['jaw']])) if zones['jaw'].any() else 0.0
    stats['jaw_dc'] = (float((cheek_c - np.hypot(lab0[zones['jaw']][:, 1] - 128.0,
                                                 lab0[zones['jaw']][:, 2] - 128.0)).mean())
                       if zones['jaw'].any() else 0.0)
    dense = hair > 0.6
    col = np.median(lab0[dense], axis=0) if dense.sum() > 50 else cheek * [0.45, 1, 1] + [0, 0, 0]
    # beard colour: L as a share of the cheek's (on the texture's skin tone, pulled to the base, it stays as
    # dark), its own a / b (shifts against the cheek turned it green on a paler skin)
    tone = np.array([np.clip(col[0] / max(cheek[0], 1), 0.15, 1.0), col[1], col[2]], np.float32)
    return hair.astype(np.float32), stats, tone, zones['moustache'], lower


def strands(size, density, scale, width=0.5, length=1.6):
    """0..1 hair cover with about `density` (HxW) of the texels in short vertical strands (stubble look);
    the same pattern every run."""
    from math import sqrt
    n = np.random.default_rng(11).standard_normal((size, size)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigmaX=width * scale, sigmaY=length * scale) - cv2.GaussianBlur(n, (0, 0), 4 * scale)
    n /= n.std() + 1e-6
    u = 0.5 * (1 + cv2.GaussianBlur(np.tanh(n * sqrt(2 / np.pi) * 1.2), (0, 0), 0.3))  # ~uniform 0..1
    t = 1 - np.clip(density, 0, 1)
    return np.clip((u - t) / 0.25 + 0.5, 0, 1) * (density > 0.01)


def _goatee_chin_envelope(pos, chin_xyz, lower_lip_y, cx, w_chin):
    """Smooth 3D anatomical U/teardrop goatee envelope (0..1) anchored at `chin_xyz`.

    Replaces the old Cartesian box `|x - cx| < 1.1*half` under the chin:
      - Front of chin (dz <= 0): tapers horizontally by `w_chin`, subtly pinches below lower lip corners
      - Underside of chin (dz = chin_z - z > 0): curves inward smoothly into a rounded U-arc and fades
        organically ~22-30 mm behind the chin tip (never a flat-walled rectangle down the throat)
    """
    dx_c = pos[:, 0] - float(cx)
    dz_c = np.maximum(0.0, float(chin_xyz[2]) - pos[:, 2])
    dy_up = np.maximum(0.0, pos[:, 1] - float(chin_xyz[1]))
    # Subtle deterministic organic waviness (~5-7% radial) so the outline reads as natural hair growth
    ang_c = np.arctan2(dz_c + 0.35 * dy_up, dx_c + 1e-6)
    wav = 1.0 + 0.055 * np.sin(ang_c * 3.0 + 0.6) + 0.035 * np.cos(ang_c * 5.0 - 1.1)
    d_back = 0.027  # m behind chin tip (~27 mm natural under-chin wrap)
    lip_span = max(float(lower_lip_y - chin_xyz[1]) - 0.004, 0.018)
    lip_pinch = 1.0 - 0.22 * np.clip(dy_up / lip_span, 0.0, 1.0) ** 1.5
    r_eff = np.hypot(dx_c / np.maximum(float(w_chin) * lip_pinch * wav, 1e-3),
                     dz_c / np.maximum(d_back * wav, 1e-3))
    radial = 1.0 - np.clip((r_eff - 0.58) / 0.60, 0.0, 1.0)
    radial = radial * radial * (3.0 - 2.0 * radial)
    below_lip = np.clip((float(lower_lip_y) - 0.004 - pos[:, 1]) / 0.010, 0.0, 1.0)
    not_throat = np.clip((pos[:, 1] - (float(chin_xyz[1]) - 0.024)) / 0.014, 0.0, 1.0)
    return (radial * below_lip * not_throat).astype(np.float32)


def paint(tex_rgba, nrm_rgba, cover, zone_w, photo, verts, uvs, tris, L3, amount=1.0, force=False, pattern=None,
          allow_beard=None, allow_moustache=None):
    """The photo's moustache / beard on the whole beard zone of the face texture (the photo only reaches
    the front: the jaw sides and under the chin were the base's clean skin, and the projected beard came
    out faint). Where the photo sees the face, its own beard pattern darkens the skin; elsewhere the
    density next to it is carried on (push_pull) as short strands, also as bumps in the normal map.
    Nothing is painted when the photo shows no beard (unless force). cover = texproj.project coverage,
    zone_w = zone(), photo = the main fit photo ('rgb', 'lm', 'vis', 'points'), verts = reshaped mesh.
    L3 = the landmarks on the reshaped mesh (468 x 3): below the jaw line only the surface facing down (under
    the chin / jaw) takes the beard, not the neck; where the photo cannot see, the beard's top runs from the
    mouth corner up to the sideburn.
    pattern = library_pattern() (same UV layout only): the inside of the beard varies like a Konami beard.
    The alpha (hair mask; head shells draw their fuzz from it) is set over the beard as on Konami's faces.
    allow_beard / allow_moustache: None = auto from photo, True = force on, False = force off.
    -> (bsm RGBA, nrm RGBA, report dict)."""
    import texproj
    hair, stats, tone, mou_photo, lower = photo_beard(photo['rgb'], photo['lm'])
    beard_on = (bool(allow_beard) if allow_beard is not None else (force or max(stats['chin'], stats['jaw']) > BEARD_MIN))
    moustache_on = (bool(allow_moustache) if allow_moustache is not None else (force or stats['moustache'] > MOUSTACHE_MIN))
    force_eff = bool(force or (allow_beard is True) or (allow_moustache is True))
    # a goatee: the chin bearded, the jaw clearly less and below a real beard's (a shaved jaw still scores ~0.25
    # from its shadow and skin texture); then the beard stays on the chin and sideburns are the head hair's
    goatee = beard_on and not force_eff and is_goatee(stats)
    if goatee:
        stats = {**stats, 'sideburn_r': 0.0, 'sideburn_l': 0.0}
    report = {**{k: round(v, 3) for k, v in stats.items() if not k.startswith('sideburn')},
              'has_beard': bool(beard_on), 'has_moustache': bool(moustache_on), 'goatee': bool(goatee)}
    if amount <= 0 or not (beard_on or moustache_on):
        return tex_rgba, nrm_rgba, report
    if np.isnan(L3[[CHIN, EAR_L, EAR_R, NOSE_BOTTOM, *MOUTH_CORNERS, *JAW_ANGLE]]).any():
        report['skipped'] = 'landmarks off the mesh'
        return tex_rgba, nrm_rgba, report
    # sideburn / eye landmarks that missed the mesh (a narrow base): from the ear's, so nothing turns NaN
    # (a NaN here spread over the whole texture through the blurs: a blue face)
    L3 = L3.copy()
    for chain, top in SIDEBURN:
        for i, dy in [(j, 0.0) for j in chain[1:]] + [(top, 0.03)]:
            if np.isnan(L3[i]).any():
                L3[i] = L3[chain[0]] + [0.0, dy, 0.0]
    for i, j in zip(EYE_OUTER, (EAR_L, EAR_R)):
        if np.isnan(L3[i]).any():
            L3[i] = L3[j] + [0.0, 0.035, 0.02]
    size = tex_rgba.shape[0]
    tri_id, bary = raster.uv_bake(uvs, tris, size)
    ys, xs = np.nonzero(tri_id >= 0)
    t, W = tri_id[ys, xs], bary[ys, xs][:, :, None]
    pos = (W * verts[tris[t]]).sum(1)
    up = (W * texproj.vertex_normals(verts, tris)[tris[t]]).sum(1)[:, 1]
    M, _ = texproj.fit_camera(photo['points'], photo['lm'][photo['vis']])
    pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
    mx = np.full((size, size), -1, np.float32)
    my = np.full((size, size), -1, np.float32)
    mx[ys, xs], my[ys, xs] = pix[:, 0], pix[:, 1]
    H = cv2.remap(hair, mx, my, cv2.INTER_LINEAR, borderValue=0)
    scale = size / 1024
    seen = cv2.remap(lower.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)  # hair looked for here
    K = np.clip((cover - 0.35) / 0.4, 0, 1) * seen                 # the photo is trusted here
    known = K * (zone_w > 0.05)
    g = cv2.GaussianBlur(seen, (0, 0), 6 * scale)
    smooth = cv2.GaussianBlur(H, (0, 0), 6 * scale) / np.maximum(g, 0.05) * (g > 0.02)  # no fading at its edge
    ext = push_pull(np.dstack([smooth, smooth]), known)[..., 0]     # density carried round the jaw / chin (2 ch: cv2 drops 1)
    # unseen cheeks: the beard's top from the mouth corner (centre) up to the nose line at the ear (sideburn)
    cx = (L3[EAR_L, 0] + L3[EAR_R, 0]) / 2
    half = abs(L3[MOUTH_CORNERS[0], 0] - L3[MOUTH_CORNERS[1], 0]) / 2
    ear = abs(L3[EAR_L, 0] - L3[EAR_R, 0]) / 2
    corner_y = (L3[MOUTH_CORNERS[0], 1] + L3[MOUTH_CORNERS[1], 1]) / 2
    side = np.clip((np.abs(pos[:, 0] - cx) - half) / max(ear - half, 1e-3), 0, 1)
    top_y = corner_y + 0.6 * (L3[NOSE_BOTTOM, 1] - corner_y) * side
    cut = np.zeros_like(zone_w)
    # ... and it stops short of the ear (it spread right up to it)
    cut[ys, xs] = np.clip((top_y - pos[:, 1]) / 0.012 + 0.5, 0, 1) * \
        np.clip((ear - np.abs(pos[:, 0] - cx)) / 0.015, 0, 1)
    cut = cv2.GaussianBlur(cut, (0, 0), 2 * scale)
    if pattern is not None and len(pattern) > 2:  # the library's usual beard outline (a sideburn is a right
        # triangle: along the ear, its long side from the ear down to the mouth) instead of a straight cut
        usual = np.clip((pattern[2] - 0.3) / 0.3, 0, 1)
        # along the ear the outline is only grey (many library beards have no sideburn): a lower bar there; the
        # sideburn part is kept only where the photo shows one (below)
        near_ear = np.zeros_like(zone_w)
        near_ear[ys, xs] = np.clip((np.abs(pos[:, 0] - cx) - (ear - 0.02)) / 0.006, 0, 1)
        near_ear = cv2.GaussianBlur(near_ear, (0, 0), 2 * scale)
        usual = usual * (1 - near_ear) + np.clip((pattern[2] - 0.15) / 0.25, 0, 1) * near_ear
        for key, (chain, _top) in zip(('sideburn_r', 'sideburn_l'), SIDEBURN):
            if stats.get(key, 0.0) > SIDEBURN_MIN or force:
                report[key] = round(stats.get(key, 0.0), 3)
                continue
            # no sideburn in the photo on this side: above the ear lobe the plain cut stays
            sgn = np.sign(L3[chain[0], 0] - cx)
            hi_side = np.zeros_like(zone_w)
            hi_side[ys, xs] = ((pos[:, 0] - cx) * sgn > half) * np.clip((pos[:, 1] - L3[chain[-1], 1]) / 0.01 + 0.5, 0, 1)
            hi_side = cv2.GaussianBlur(hi_side, (0, 0), 2 * scale)
            usual = usual * (1 - hi_side) + np.minimum(usual, cut) * hi_side
        ext = ext * usual
    else:
        ext = ext * cut
    if goatee:  # not carried round the jaw: organic rounded U/oval under the chin, tapered naturally from photo width!
        # Measure actual goatee half-width from the front-visible chin beard so compact goatees (e.g. Zanaga)
        # never balloon into a wide rectangular strip under the chin.
        vis_chin = (K[ys, xs] > 0.35) & (smooth[ys, xs] > 0.22) & (pos[:, 1] < L3[LOWER_LIP, 1] - 0.002)
        if int(vis_chin.sum()) > 30:
            w_chin = float(np.clip(np.percentile(np.abs(pos[vis_chin, 0] - cx), 88) * 1.12,
                                   0.62 * half, 1.04 * half))
        else:
            w_chin = 0.85 * half
        chin_only = np.zeros_like(zone_w)
        chin_only[ys, xs] = _goatee_chin_envelope(pos, L3[CHIN], L3[LOWER_LIP, 1], cx, w_chin)
        chin_only = cv2.GaussianBlur(chin_only, (0, 0), 7 * scale)
        ext = ext * chin_only
    # below the jaw line (chin up to the jaw angle) only what faces down: under the chin, not the neck
    jaw_y = L3[CHIN, 1] + (np.mean(L3[list(JAW_ANGLE), 1]) - L3[CHIN, 1]) * side
    below = np.clip((jaw_y - pos[:, 1]) / 0.012, 0, 1)
    # Soft curved anatomical neckline depth under the chin/jaw (prevents flat horizontal throat cutoff)
    dz_neck = np.maximum(0.0, float(L3[CHIN, 2]) - pos[:, 2])
    neck_lim = 0.042 + 0.032 * side
    neck_depth = 1.0 - np.clip((dz_neck - neck_lim * 0.72) / np.maximum(neck_lim * 0.45, 0.012), 0.0, 1.0)
    neck = np.zeros_like(zone_w)
    neck[ys, xs] = (1 - below) + below * np.clip((-up - 0.25) / 0.42, 0, 1) * neck_depth
    part = zone_w * cv2.GaussianBlur(neck, (0, 0), 4 * scale)
    if not (moustache_on and beard_on):  # only the part the photo has: moustache, or beard without one
        mou = cv2.remap(mou_photo.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        mou = cv2.GaussianBlur(cv2.dilate(mou, np.ones((3, 3), np.uint8), iterations=max(1, int(4 * scale))), (0, 0), 2 * scale)
        part = part * (mou if moustache_on else 1 - mou)
    dens = np.clip(K * smooth + (1 - K) * ext, 0, 1) * part
    if goatee:  # also where the photo sees: its cheek creases from the mouth corners read as thin beard lines
        mou = cv2.remap(mou_photo.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        mou = cv2.GaussianBlur(cv2.dilate(mou, np.ones((3, 3), np.uint8), iterations=max(1, int(4 * scale))), (0, 0), 2 * scale)
        dens = dens * np.maximum(chin_only, mou if moustache_on else 0)
    soft_top = np.zeros_like(zone_w)   # the sideburn strip's top, where it meets the head hair (below)
    if pattern is not None and len(pattern) > 2 and beard_on and not goatee:
        # unseen: the usual outline filled as densely as the photo's own beard (carried density alone thinned
        # out in the narrow sideburn strip along the ear and vanished)
        seen_beard = (K > 0.5) & (smooth > 0.2)
        level = float(np.clip(np.percentile(smooth[seen_beard], 60), 0.4, 0.9)) if seen_beard.sum() > 50 else 0.6
        # the sideburn strip runs up along the ear, past the beard zone (which stops at the ear's line): there
        # too, in front of the ear only and below the eyes (the usual outline is empty on the ear itself)
        eye_y = np.mean(L3[list(EYE_OUTER), 1])
        strip = np.zeros_like(zone_w)
        beside = ((np.abs(pos[:, 0] - cx) > half) * (np.abs(pos[:, 0] - cx) < ear + 0.012)
                  * np.clip((pos[:, 2] - (min(L3[EAR_L, 2], L3[EAR_R, 2]) - 0.012)) / 0.006, 0, 1))
        # thinning out over 2.5 cm up to it (1 cm: a sharp top edge, lined with single strands like a comb's teeth)
        strip[ys, xs] = beside * np.clip((eye_y - 0.005 - pos[:, 1]) / 0.025, 0, 1)
        allow = np.maximum(part, cv2.GaussianBlur(strip, (0, 0), 2 * scale))
        soft_top[ys, xs] = beside * np.clip(1 - (eye_y - 0.005 - pos[:, 1]) / 0.03, 0, 1)
        soft_top = cv2.GaussianBlur(soft_top, (0, 0), 4 * scale)
        dens = np.maximum(dens, (1 - K) * usual * level * allow)
    if beard_on and not (pattern is not None and len(pattern) > 2):
        # no library outline (own-mesh base): sideburns the photo shows as a band in front of the ear
        for key, (chain, top) in zip(('sideburn_r', 'sideburn_l'), SIDEBURN):
            score = stats.get(key, 0.0)
            if score <= SIDEBURN_MIN and not force:
                continue
            report[key] = round(score, 3)
            sgn = np.sign(L3[chain[0], 0] - cx)
            out_x = (pos[:, 0] - cx) * sgn                              # outward on this side
            edge = abs(L3[chain[0], 0] - cx)
            # narrow, densest at the ear and thinning towards the cheek, fading out at its top
            across = np.clip((out_x - (edge - 0.014)) / 0.012, 0, 1) * np.clip((edge + 0.002 - out_x) / 0.003, 0, 1)
            y_top = L3[chain[0], 1] + 0.5 * (L3[top, 1] - L3[chain[0], 1])
            up = np.clip((y_top - pos[:, 1]) / 0.018, 0, 1) * np.clip((pos[:, 1] - (L3[chain[-1], 1] - 0.02)) / 0.01, 0, 1)
            front = np.clip((pos[:, 2] - (L3[chain[0], 2] - 0.008)) / 0.006, 0, 1)   # in front of the ear only
            band = np.zeros_like(zone_w)
            band[ys, xs] = across * up * front
            band = cv2.GaussianBlur(band, (0, 0), 2 * scale)
            dens = np.maximum(dens, band * float(np.clip(score / 0.6, 0.35, 0.85)))
    if force_eff:  # no beard read from the photo (or explicitly forced): a usual beard's outline
        dens = np.maximum(dens, 0.6 * (pattern[1] if pattern is not None else cut) * part)
    # a beard is solid inside: its outline from the density (smoothed, thresholded), single strands where
    # it thins out at the edge; following the density's own ups and downs left blotches (a small photo)
    dens = cv2.GaussianBlur(dens, (0, 0), (7 if goatee else 6) * scale)
    shape = np.clip((dens - 0.08) / (0.52 if goatee else 0.40), 0, 1)
    shape = shape * shape * (3 - 2 * shape)
    if goatee:
        # Preserve gradual organic fade at the unseen underside rim of goatees (prevents threshold-sharpened box edge!)
        unseen_g = np.clip(1.0 - K, 0.0, 1.0)
        shape = shape * (1.0 - unseen_g * (1.0 - chin_only))
    # at the sideburn's top the beard fades into the head hair: a soft gradient, no outline lined with single strands
    shape = shape * (1 - soft_top) + np.clip(dens / 0.5, 0, 1) * soft_top
    # hairs are dark; a light beard in the photo is fewer of them, not lighter ones: stubble is sparse dark
    # strands (a lighter tint looked like a stain), a full beard hides nearly all the skin
    hair_l = float(np.clip(tone[0] - 0.15, 0.25, 0.7))             # a light (ginger, blond) beard has light hairs
    cover = float(np.clip((1 - tone[0]) / (1 - hair_l), 0.15, 1.0))
    hairs = strands(size, shape * cover, scale)
    if pattern is not None:  # a library beard's strands: curls, lit hairs, dark gaps
        det = np.clip(pattern[0], 0.3, 2.5) ** 0.6           # softened: lit strands on a dark beard read as relief
    else:
        det = 1 + 0.5 * (strands(size, np.full((size, size), 0.5, np.float32), scale, 0.35, 1.0) - 0.5)
    # a dark shade as dense as the beard hides the skin (more on a strand, less in a gap), the edge thins out
    # in single strands
    a = shape * cover * np.clip(1.15 - 0.3 * det, 0.6, 1.0) + (1 - shape) * hairs * 0.6 * (1 - soft_top)
    a = np.clip(a * min(amount, 1.0), 0, 1)
    if amount > 1:  # over 100 %: darker than the photo's beard
        hair_l /= amount
    full = shape ** 1.5 * cover
    lab = cv2.cvtColor(tex_rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    keep = 0.85 * np.sqrt(hair_l)                                   # (not orange: dark hair shows less colour)
    # as dark against the skin around it, not against the texel (where the photo's faint beard already is,
    # the beard came out darker than where the base's skin was: a band where the photo ends)
    known = 1 - np.clip(cv2.dilate(shape, np.ones((3, 3), np.uint8), iterations=max(1, int(6 * scale))) * 4, 0, 1)
    skin_l = cv2.GaussianBlur(push_pull(np.dstack([lab[..., 0], lab[..., 0]]), known)[..., 0], (0, 0), 8 * scale)
    target = np.dstack([skin_l * hair_l * np.clip(det, 0.4, 2.2), 128 + (lab[..., 1] * 0 + tone[1] - 128) * keep + 0 * a,
                        128 + (tone[2] - 128) * keep + 0 * a])
    lab = lab + (target - lab) * a[..., None]
    out = tex_rgba.copy()
    out[:, :, :3] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    hair_a = np.clip(full * 1.2 + hairs * 0.5 * (1 - soft_top), 0, 1) * 255
    out[:, :, 3] = np.maximum(tex_rgba[:, :, 3], hair_a).astype(np.uint8)
    n = nrm_rgba.astype(np.float32)
    an = cv2.resize(a, n.shape[1::-1], interpolation=cv2.INTER_AREA)
    hg = cv2.resize(cv2.GaussianBlur(a * (2 - np.clip(det, 0, 2)), (0, 0), 0.7 * scale),
                    n.shape[1::-1], interpolation=cv2.INTER_AREA)
    act = an > 0.1
    unseen = 1 - cv2.resize(K, n.shape[1::-1])
    xc, yc = texproj.nrm_channels(nrm_rgba)
    for c, g in ((xc, cv2.Sobel(hg, cv2.CV_32F, 1, 0)), (yc, -cv2.Sobel(hg, cv2.CV_32F, 0, 1))):
        # Measure std ONLY inside the painted beard area (a tiny goatee on 0.5% of the texture made full-image
        # g.std() ~0.01, exploding normal bumps 20x into [0, 255] carved chin wrinkles!).
        scale_g = float(g[act].std()) if int(act.sum()) > 25 else float(g.std())
        bump = np.clip(g / max(scale_g, 0.05) * 6.0, -18.0, 18.0)
        n[..., c] += bump * an * unseen
    report['painted'] = round(float(a.sum() / max(zone_w.sum(), 1)), 3)
    if not (np.isfinite(lab).all() and np.isfinite(n).all()):  # never hand back a broken texture
        report['skipped'] = 'non-finite result'
        return tex_rgba, nrm_rgba, report
    return out, np.clip(n, 0, 255).astype(np.uint8), report


# ---- strand pattern from the library's own beards ---------------------------------------------------
PATTERN = 'beard_pattern.npz'          # cache in the library folder
PATTERN_BOX = (0.12, 0.88, 0.55, 0.90)  # UV (u0, u1, v0, v1) of the beard on the Konami template layout


def _skin_ratio(rgb, hair_mask):
    """1 - L / (L of the skin around): how much darker than its own skin each texel is (0 = skin)."""
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    known = (1 - cv2.dilate(hair_mask, np.ones((5, 5), np.uint8), iterations=3)).astype(np.float32)
    skin = push_pull(np.dstack([L, L]), known)[..., 0]
    return np.clip(1 - L / np.maximum(cv2.GaussianBlur(skin, (0, 0), 4), 1), 0, 1)


def _tile(detail, src_mask, patch, rng):
    """detail (HxW) everywhere, from overlapping patches taken at random inside src_mask (feathered)."""
    h, w = detail.shape
    if patch < 2 or h <= patch or w <= patch:
        return None
    step = max(1, patch * 2 // 3)
    win = np.outer(np.hanning(patch), np.hanning(patch)).astype(np.float32) + 1e-3
    # borderValue=0 forces masks touching the UV edge to erode inward (OpenCV defaults to 255, leaving edge centers
    # whose patch slice came out narrower than `patch`, e.g. (96, 76) vs (96, 96)!).
    half = patch // 2
    er = cv2.erode(src_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=half + 1,
                   borderType=cv2.BORDER_CONSTANT, borderValue=0)
    cy, cx = np.nonzero(er)
    inb = (cy >= half) & (cy + (patch - half) <= h) & (cx >= half) & (cx + (patch - half) <= w)
    cy, cx = cy[inb], cx[inb]
    if not len(cy):
        return None
    acc = np.zeros((h + 2 * patch, w + 2 * patch), np.float32)
    wt = np.zeros_like(acc)
    for y in range(0, h + patch, step):
        for x in range(0, w + patch, step):
            k = rng.integers(len(cy))
            sy, sx = int(cy[k]) - half, int(cx[k]) - half
            acc[y:y + patch, x:x + patch] += detail[sy:sy + patch, sx:sx + patch] * win
            wt[y:y + patch, x:x + patch] += win
    out = acc / np.maximum(wt, 1e-6)
    return out[half:half + h, half:half + w]


def library_pattern(lib, size, limit=800):
    """(strand detail HxW: ~1 = the hair's own darkness, < 1 darker strands / gaps, > 1 lit strands; beard
    alpha HxW 0..1) from the library's template-UV face whose beard shows its strands best (curls, lit hairs,
    a natural edge: the artists' own; and the usual beard outline: on how many of the library's bearded faces
    a texel is beard - sideburns along the ear, the cheek line down to the mouth), resized to size; None when
    the library has no beard. Where that face
    has no beard, its dense beard is laid on in overlapping patches, so the whole texture has strands.
    Found once and kept as <lib>/beard_pattern.npz."""
    from pathlib import Path
    import json
    import ftex
    f = Path(lib) / PATTERN
    if f.exists():
        with np.load(f) as z:
            old = 'shape' not in z.files
        if old:  # an older cache (plain strand map)
            f.unlink()
    if not f.exists():
        tf = Path(lib) / 'uv_template.json'
        if not tf.exists():
            return None
        paths = sorted(p for p, ok in json.loads(tf.read_text()).items() if ok)
        np.random.default_rng(0).shuffle(paths)
        u0, u1, v0, v1 = PATTERN_BOX
        best, shape_sum, shape_n = None, np.zeros((512, 512), np.float32), 0
        for p in paths[:limit]:
            try:
                im = np.asarray(ftex.to_image((Path(p) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex').read_bytes())
                                .convert('RGBA'))
            except (OSError, ValueError, AssertionError):
                continue
            hh = im.shape[0]
            if im.shape[1] != hh:
                continue
            t = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
            box = t[int(v0 * 128):int(v1 * 128), int(u0 * 128):int(u1 * 128)]
            cheek = np.median(cv2.cvtColor(np.ascontiguousarray(t[58:90, 45:83, :3]), cv2.COLOR_RGB2LAB)[..., 0])
            L = cv2.cvtColor(np.ascontiguousarray(box[..., :3]), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
            if ((box[..., 3] > 128) & (L < 0.75 * cheek)).mean() < 0.15:   # not a real beard
                continue
            dense = im[..., 3] > 200
            dense[:int(0.55 * hh)] = False
            if dense.mean() < 0.05:
                continue
            shape_sum += cv2.resize(im[..., 3], (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            shape_n += 1
            Lf = cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
            hp = Lf - cv2.GaussianBlur(Lf, (0, 0), 2.5 * hh / 1024)
            seen = float(hp[dense].std())                          # visible strands, not a flat dark area
            if best is None or seen > best[0]:
                best = (seen, p, im, Lf)
        if best is None:
            return None
        score, p, im, Lf = best
        hh = im.shape[0]
        detail = np.clip(Lf / np.maximum(cv2.GaussianBlur(Lf, (0, 0), 4 * hh / 1024), 1), 0.2, 2.5)
        alpha = im[..., 3].astype(np.float32) / 255
        dense = alpha > 0.9
        dense[:int(0.5 * hh)] = False
        tiled = _tile(detail, dense, int(96 * hh / 1024), np.random.default_rng(1))
        if tiled is not None:  # its own strands where it has a beard (growing the right way), patches elsewhere
            inside = cv2.erode((alpha > 0.8).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, hh // 128))
            inside = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 4 * hh / 1024)
            detail = inside * detail + (1 - inside) * tiled
        shape = shape_sum / max(shape_n, 1)       # how often a texel is beard on the library's bearded faces
        np.savez_compressed(f, detail=np.clip(detail * 100, 0, 255).astype(np.uint8), alpha=im[..., 3], source=str(p),
                            shape=(shape * 255).astype(np.uint8), shape_n=shape_n)
        print('beard pattern from the library:', Path(p).name, f'(strand detail {score:.1f})')
    with np.load(f) as z:
        det, alp, shp = z['detail'], z['alpha'], z['shape']
    rs = lambda x: cv2.resize(x.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)  # noqa: E731
    return rs(det) / 100, rs(alp) / 255, rs(shp) / 255


PRESETS = 'beard_presets'  # folder in the library: index.json + one crop per beard (tab 04 Janggut)


def preset_region(shape):
    """0..1 beard area of the template layout from the library's usual beard (library_pattern's shape: how
    often a texel is beard - which also counts scalp hair, as the alpha marks it): the part joined to the
    chin, below the temples and in front of the ears, softened."""
    h, w = shape.shape
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w], np.float32)[:, None, None]
    keep = (shape > 0.12) & (yy > 0.36) & (xx > 0.15) & (xx < 0.85)
    n, lab = cv2.connectedComponents(keep.astype(np.uint8))
    chin = lab[int(0.75 * h), w // 2]
    reg = ((lab == chin) & (chin > 0)).astype(np.float32)
    reg = cv2.dilate(reg, np.ones((3, 3), np.uint8), iterations=max(1, h // 128))
    return cv2.GaussianBlur(reg, (0, 0), h / 256)


def build_presets(lib, limit=800, size=1024):
    """Library template faces with a real beard, moustache or goatee, one per look (many players share a
    Konami beard texture): <lib>/beard_presets/<n>.png = their face_bsm_alp inside the beard area's box at
    `size` (alpha = beard only), region.png = that area, index.json {'box': (u0, v0, u1, v1), 'presets':
    [{'file', 'source', 'amount'}]} densest first."""
    from pathlib import Path
    import json
    import ftex
    out = Path(lib) / PRESETS
    if (out / 'index.json').exists():
        return json.loads((out / 'index.json').read_text())
    if library_pattern(lib, 512) is None:
        return None
    with np.load(Path(lib) / PATTERN) as z:
        region = preset_region(cv2.resize(z['shape'].astype(np.float32) / 255, (size, size),
                                          interpolation=cv2.INTER_AREA))
    ys, xs = np.nonzero(region > 0.02)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    reg = region[y0:y1, x0:x1]
    paths = sorted(p for p, ok in json.loads((Path(lib) / 'uv_template.json').read_text()).items() if ok)
    np.random.default_rng(0).shuffle(paths)
    out.mkdir(exist_ok=True)
    found, sigs = [], []
    for p in paths[:limit]:
        try:
            im = np.asarray(ftex.to_image((Path(p) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex').read_bytes())
                            .convert('RGBA'))
        except (OSError, ValueError):
            continue
        if im.shape[0] != im.shape[1]:
            continue
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[y0:y1, x0:x1]
        lab = cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
        skin = np.median(lab[..., 0][(reg < 0.05) & (im[..., 3] < 60)]) if ((reg < 0.05) & (im[..., 3] < 60)).any() else 0
        a = im[..., 3].astype(np.float32) / 255 * reg
        hair = a * (lab[..., 0] < 0.8 * skin)                          # marked beard that is also darker
        amount = float(hair.sum() / reg.sum())
        if amount < 0.03:
            continue
        sig = cv2.resize(hair, (32, 24), interpolation=cv2.INTER_AREA)
        if any(np.abs(sig - s).mean() < 0.03 for s in sigs):           # the same beard texture again
            continue
        sigs.append(sig)
        crop = im.copy()
        crop[..., 3] = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
        found.append((amount, p, crop))
    found.sort(key=lambda t: -t[0])
    from PIL import Image
    presets = []
    for i, (amount, p, crop) in enumerate(found):
        Image.fromarray(crop).save(out / f'{i:03d}.png')
        presets.append({'file': f'{i:03d}.png', 'source': p, 'amount': round(amount, 3), 'shade': _sig(crop, reg)})
    Image.fromarray(np.clip(reg * 255 + 0.5, 0, 255).astype(np.uint8)).save(out / 'region.png')
    index = {'box': [x0 / size, y0 / size, x1 / size, y1 / size], 'presets': presets}
    (out / 'index.json').write_text(json.dumps(index))
    print(f'beard presets: {len(presets)} from the library')
    return index


SIG = (32, 24)  # beard signature size (w, h) over the preset box


def _shade(rgb, reg, seen=None):
    """How much darker than the cheeks, on a scale that does not saturate early: 0 = cheek skin, ~0.35 light
    stubble (0.75 x the cheek), 1 = a dense dark beard (0.3 x); in the beard area only."""
    import texedit
    return np.clip((1 - texedit.relative_light(rgb, reg, seen)) / 0.7, 0, 1) * reg


def _sig(crop, reg):
    """A preset's beard as a small map (SIG) of _shade - the same measure as the photo's (pick_preset)."""
    return np.round(cv2.resize(_shade(crop[..., :3], reg), SIG, interpolation=cv2.INTER_AREA), 2).ravel().tolist()


def pick_preset(lib, tex_rgba, cover):
    """The library preset whose beard is most like the photo's, where the photo sees it: the projected
    texture's beard (clearly darker than its cheeks, inside the beard area) against each preset's, weighted
    by the photo coverage. -> (preset file path, its index entry, mean difference 0..1, thickness that makes
    it as dark as the photo's) or None."""
    from pathlib import Path
    import json
    from PIL import Image
    idx = build_presets(lib)
    if not idx or not idx['presets']:
        return None
    folder = Path(lib) / PRESETS
    reg = np.asarray(Image.open(folder / 'region.png')).astype(np.float32) / 255
    if any('shade' not in p for p in idx['presets']):  # presets made before these signatures
        for p in idx['presets']:
            for old in ('sig', 'dark', 'tone'):
                p.pop(old, None)
            p['shade'] = _sig(np.asarray(Image.open(folder / p['file']).convert('RGBA')), reg)
        (folder / 'index.json').write_text(json.dumps(idx))
    h, w = tex_rgba.shape[:2]
    u0, v0, u1, v1 = idx['box']
    y0, y1, x0, x1 = int(round(v0 * h)), int(round(v1 * h)), int(round(u0 * w)), int(round(u1 * w))
    size = reg.shape[::-1]
    crop = cv2.resize(np.ascontiguousarray(tex_rgba[y0:y1, x0:x1, :3]), size, interpolation=cv2.INTER_AREA)
    seen = cv2.resize(np.ascontiguousarray(cover[y0:y1, x0:x1]).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    import texedit
    sig = cv2.resize(_shade(crop, reg, seen), SIG, interpolation=cv2.INTER_AREA).ravel()
    vis = cv2.resize((seen > 0.5) * reg, SIG, interpolation=cv2.INTER_AREA).ravel()
    if vis.sum() < 1:
        return None
    sigs = np.array([p['shade'] for p in idx['presets']], np.float32)
    diff = (np.abs(sigs - sig) * vis).sum(1) / vis.sum()
    best = int(np.argmin(diff))
    # thickness: the preset as dark as the photo's beard where both have one and the photo sees it
    # (texedit.beard_preset darkens by (donor / donor skin) ** thickness)
    donor = np.asarray(Image.open(folder / idx['presets'][best]['file']).convert('RGB'))
    d_rel = texedit.relative_light(donor, reg)
    p_rel = texedit.relative_light(crop, reg, seen)
    both = (d_rel < 0.8) & (p_rel < 0.92) & (seen > 0.5) & (reg > 0.5)
    thick = 1.0
    if both.sum() > 200:
        thick = float(np.clip(np.log(np.median(p_rel[both])) / min(np.log(np.median(d_rel[both])), -0.05), 0.7, 1.6))
    return folder / idx['presets'][best]['file'], idx['presets'][best], float(diff[best]), thick


def face_beard(lib, face_dir, size=1024):
    """A library face's own painted beard cut out like a preset (build_presets: the beard area's box of its
    face_bsm_alp at `size`, alpha = beard only) -> (RGBA crop, region, box) or None (no presets / not square).
    For an explicitly chosen beard base: its texture beard comes along with its 3D cards."""
    from pathlib import Path
    import json
    import ftex
    idx = build_presets(lib)
    if not idx:
        return None
    folder = Path(lib) / PRESETS
    from PIL import Image
    reg = np.asarray(Image.open(folder / 'region.png')).astype(np.float32) / 255
    im = np.asarray(ftex.to_image((Path(face_dir) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex').read_bytes())
                    .convert('RGBA'))
    if im.shape[0] != im.shape[1]:
        return None
    u0, v0, u1, v1 = idx['box']
    x0, y0, x1, y1 = (int(round(u0 * size)), int(round(v0 * size)), int(round(u1 * size)), int(round(v1 * size)))
    crop = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[y0:y1, x0:x1].copy()
    crop = cv2.resize(crop, reg.shape[::-1], interpolation=cv2.INTER_AREA)
    crop[..., 3] = np.clip(crop[..., 3].astype(np.float32) * reg + 0.5, 0, 255).astype(np.uint8)
    return crop, reg, idx['box']


def put_preset(tex_rgba, base_rgba, lib, file, amount=1.0, guide=None, under=None):
    """tex with the preset beard file put on (texedit.beard_preset: the old beard in the beard area
    cleared to the base's skin in this face's colour, the preset's strands and hair mask on; guide: the
    photo's own beard where it sees the face, see there). under (RGBA, tex's size): what shows where the preset
    does not reach, in place of tex - the texture before beard.paint, whose cheek strokes above the preset's area
    stayed as grey blotches with a stepped top (Nicola)."""
    import json
    from PIL import Image
    import texedit
    folder = file.parent
    idx = json.loads((folder / 'index.json').read_text())
    reg = np.asarray(Image.open(folder / 'region.png')).astype(np.float32) / 255
    layer = texedit.new_layer(*tex_rgba.shape[:2])
    texedit.beard_preset(layer, tex_rgba, np.asarray(Image.open(file).convert('RGBA')), reg, idx['box'], amount,
                         base_rgba, guide)
    out = texedit.composite(tex_rgba, layer)
    if under is None:
        return out
    off = 1 - layer['mask'].astype(np.float32)[..., None] / 255     # untouched by the preset: under shows (soft edge)
    return np.clip(out + (under.astype(np.float32) - tex_rgba) * off + 0.5, 0, 255).astype(np.uint8)


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == 'presets':  # beard.py presets <library>
    build_presets(sys.argv[2])
