"""Shape sliders (millimetres) on top of the photo fit.

Most sliders move groups of MediaPipe landmarks on the base mesh along one axis (width = away
from the midline, height = up, depth = toward the camera); those offsets are added to the
photo-fit landmark displacements before the RBF field is built (fit.solve), so the neck and back
of the head stay pinned, hair follows and the eyeballs follow the eyelids. The skull top and the
ears have no landmarks, so their sliders are direct fields (see head_field).
"""
import numpy as np

EAR_L, EAR_R, CHIN, NOSE_BOTTOM = 234, 454, 152, 2
# landmark groups (MediaPipe face mesh indices, both sides)
FOREHEAD = [10, 151, 9, 108, 337, 109, 338, 67, 297, 69, 299, 104, 333, 107, 336]
FOREHEAD_SIDES = [54, 284, 103, 332, 67, 297, 21, 251, 71, 301]
BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
BROW_OUTER = [46, 53, 70, 63, 276, 283, 300, 293]
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
UPPER_LIDS = [159, 158, 160, 157, 161, 386, 385, 387, 384, 388]
LOWER_LIDS = [145, 144, 153, 154, 163, 374, 373, 380, 381, 390]
EYE_OUTER = [33, 246, 7, 263, 466, 249]
NOSE_BRIDGE_TOP = [168, 6, 197]
NOSE_BRIDGE_MID = [197, 195, 5]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1]
NOSE_BRIDGE_SIDES = [193, 417, 122, 351, 196, 419, 174, 399]
NOSE_WINGS = [48, 64, 98, 102, 129, 219, 278, 294, 327, 331, 358, 439]
NOSE_TIP = [1, 2, 4, 5, 19, 94, 97, 326]
NOSE_TIP_END = [1, 4, 2, 19, 94]
NOSE_TIP_SIDES = [44, 274, 45, 275, 220, 440, 115, 344]
UNDER_EYE = [111, 117, 118, 119, 120, 121, 340, 346, 347, 348, 349, 350]
JAW_SHARP = [172, 136, 58, 150, 397, 365, 288, 379]
CHEEKBONES = [116, 117, 111, 143, 345, 346, 340, 372]
CHEEKS = [50, 101, 118, 117, 123, 147, 187, 205, 280, 330, 347, 346, 352, 376, 411, 425]
FACE_SIDES = [234, 93, 132, 58, 127, 162, 454, 323, 361, 288, 356, 389]
JAW = [172, 136, 150, 149, 176, 148, 397, 365, 379, 378, 400, 377]
JAW_ANGLE = [172, 136, 58, 397, 365, 288]
CHIN_PTS = [152, 148, 176, 149, 377, 400, 378, 175, 199, 200]
CHIN_SIDES = [148, 176, 149, 377, 400, 378]
MOUTH_CORNERS = [61, 291, 78, 308]
MOUTH_SIDES = [61, 146, 91, 185, 40, 291, 375, 321, 409, 270]  # corners + neighbours: width needs more pull
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
UPPER_LIP_TOP = [0, 37, 39, 40, 185, 267, 269, 270, 409]
LOWER_LIP_BOTTOM = [17, 84, 181, 91, 146, 314, 405, 321, 375]
# finer groups (whole upper / lower lip without the corners, the line where the lips meet, ...)
UPPER_LIP = UPPER_LIP_TOP + [191, 80, 81, 82, 13, 312, 311, 310, 415]
LOWER_LIP = LOWER_LIP_BOTTOM + [95, 88, 178, 87, 14, 317, 402, 318, 324]
LIP_SEAM = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 95, 88, 178, 87, 14, 317, 402, 318, 324]
LIP_PEAKS = [37, 267, 39, 269]
EYE_INNER = [133, 173, 155, 362, 398, 382]
BROW_INNER = [107, 55, 66, 65, 336, 285, 296, 295]
BROW_ARCH = [105, 52, 334, 282]
CHEEK_HOLLOW = [207, 187, 147, 213, 427, 411, 376, 433]
# lower face outline, ear to ear under the jaw (neck_size: the neck is everything below it)
JAW_LINE = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
FOREHEAD_TOP = [10, 109, 338, 67, 297, 151, 108, 337]


# the face midline: forehead, nose ridge, nose tip, under the nose, lips, chin
MID = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 13, 14, 17, 18, 200, 199, 175, 152]


def _ears(P):
    """(midline x, half the ear-to-ear width). An ear landmark can miss the base mesh (NaN): then the midline of the
    nose / chin and the other ear; both gone, the widest point of the jaw line. With both ears: as always."""
    l, r = P[EAR_L, 0], P[EAR_R, 0]
    if not (np.isnan(l) or np.isnan(r)):
        return (l + r) / 2, abs(l - r) / 2
    cx = float(np.nanmean(P[MID, 0]))
    ears = [e for e in (l, r) if not np.isnan(e)]
    return cx, (abs(ears[0] - cx) if ears else float(np.nanmax(np.abs(P[JAW_LINE, 0] - cx))))


def _cx(P):
    return _ears(P)[0]


def _nose_bottom_y(P):
    y = P[NOSE_BOTTOM, 1]
    return y if not np.isnan(y) else float(np.nanmean(P[[94, 19, 164, 97, 326], 1]))   # its neighbours under the nose


def _outward(P, idx, mm):
    """Move points away from the face midline, mm = total width change (half per side)."""
    o = np.zeros((468, 3))
    o[idx, 0] = np.sign(P[idx, 0] - _cx(P)) * mm / 2000
    return o


def _shift(idx, mm, axis):
    o = np.zeros((468, 3))
    o[idx, axis] = mm / 1000
    return o


def _eye_size(P, mm):
    o = np.zeros((468, 3))
    for eye in (EYE_R, EYE_L):
        c = np.nanmean(P[eye], 0)   # a lid landmark off the mesh is NaN: left out (as 0 it put the centre in the neck)
        width = np.nanmax(P[eye, 0]) - np.nanmin(P[eye, 0])
        o[eye] = (P[eye] - c) * (mm / 1000 / width)
    return o


def _eye_canthal_tilt(P, mm):
    """Rotate each eye cleanly around its center (positive = hunter/upturned outer corners, negative = downturned)."""
    o = np.zeros((468, 3))
    for eye in (EYE_R, EYE_L):
        c = np.nanmean(P[eye], 0)
        half = max(float(np.nanmax(P[eye, 0]) - np.nanmin(P[eye, 0])) * 0.5, 0.010)
        ang = (mm / 1000.0) / half
        sgn = 1.0 if float(c[0] - _cx(P)) >= 0 else -1.0  # outward side goes UP for +mm on both eyes
        dx = P[eye, 0] - c[0]
        dy = P[eye, 1] - c[1]
        o[eye, 1] = sgn * dx * ang
        o[eye, 0] = -sgn * dy * ang * 0.4
    return o


def _nose_tip_tilt(P, mm):
    """Tilt nose tip cleanly up/down (+mm = upturned tip, -mm = droopy tip)."""
    o = _shift(NOSE_TIP_END, mm, 1)
    o[NOSE_TIP_END, 2] += mm / 4000.0  # slight natural tip lift arc
    return o


def _jaw_sharp(P, mm):
    """Define/square the mandibular jaw corners (+mm = sharper/squarer jawline, -mm = softer/rounder)."""
    o = _outward(P, JAW_SHARP, mm)
    o[JAW_ANGLE, 1] -= mm / 3500.0
    o[JAW_ANGLE, 2] += mm / 4000.0
    return o


def _brow_tilt(P, mm):
    """Rotate eyebrows symmetrically (outer up, inner slightly down for +mm)."""
    return _shift(BROW_OUTER, mm, 1) + _shift(BROW_INNER, -0.45 * mm, 1)


def _chin_mass(axis, sign=1):
    """Whole chin: every landmark below the lower lip, full weight within 2.5 cm of the chin tip
    and fading out by 5.5 cm (toward the jaw angles), so its sides move with the middle (the
    CHIN_PTS sliders move the middle only: a cleft chin)."""
    def f(P, mm):
        d = np.linalg.norm(P - P[CHIN], axis=1)
        w = 1 - np.clip((d - 0.025) / 0.03, 0, 1)
        w *= np.clip((P[17, 1] - 0.003 - P[:, 1]) / 0.008, 0, 1)  # not the lower lip
        o = np.zeros((468, 3))
        o[:, axis] = sign * w * mm / 1000
        return o
    return f


W, H, D = 'w', 'h', 'd'  # width (symmetric), height (up), depth (toward camera)


def _axis(idx, kind, scale=1.0):
    if kind == W:
        return lambda P, v: _outward(P, idx, v * scale)
    return lambda P, v: _shift(idx, v * scale, 1 if kind == H else 2)


# key: (group, label, landmark offsets fn(P, mm) -> (468, 3) metres); curated non-redundant set for GUI
SLIDERS = {
    # Dahi
    'forehead_width':    ('Dahi', 'Lebar dahi', _axis(FOREHEAD_SIDES, W)),
    'forehead_forward':  ('Dahi', 'Dahi maju/mundur', _axis(FOREHEAD, D)),
    'forehead_height':   ('Dahi', 'Tinggi dahi', _axis(FOREHEAD_TOP, H)),
    'forehead_slope':    ('Dahi', 'Kemiringan dahi atas', _axis(FOREHEAD_TOP, D)),
    # Alis (5 clean sliders)
    'brow_height':       ('Alis', 'Tinggi alis', _axis(BROWS, H)),
    'brow_forward':      ('Alis', 'Tulang alis maju/mundur', _axis(BROWS, D)),
    'brow_tilt':         ('Alis', 'Kemiringan alis (luar/dalam)', _brow_tilt),
    'brow_arch':         ('Alis', 'Lengkungan (puncak) alis', _axis(BROW_ARCH, H)),
    'brow_distance':     ('Alis', 'Jarak antar alis', _axis(BROW_INNER, W)),
    # Mata (9 clean sliders: merged redundant inner/outer widths, added Canthal Tilt & Under-Eye Bag!)
    'eye_size':          ('Mata', 'Ukuran mata', _eye_size),
    'eye_distance':      ('Mata', 'Jarak antar mata', _axis(EYE_R + EYE_L, W)),
    'eye_height':        ('Mata', 'Tinggi posisi mata', _axis(EYE_R + EYE_L, H)),
    'eye_depth':         ('Mata', 'Kedalaman mata (cekung/maju)', _axis(EYE_R + EYE_L, D)),
    'eye_open':          ('Mata', 'Bukaan kelopak mata',
                          lambda P, v: _shift(UPPER_LIDS, v / 2, 1) + _shift(LOWER_LIDS, -v / 2, 1)),
    'eye_canthal_tilt':  ('Mata', 'Kemiringan mata (Canthal Tilt)', _eye_canthal_tilt),
    'upper_lid':         ('Mata', 'Kelopak atas naik/turun', _axis(UPPER_LIDS, H)),
    'lower_lid':         ('Mata', 'Kelopak bawah naik/turun', _axis(LOWER_LIDS, H)),
    'eye_bag':           ('Mata', 'Kantung mata / bawah mata', _axis(UNDER_EYE, D)),
    # Hidung (10 clean sliders: added Bridge Hump, Tip Tilt & Tip Bulbousness!)
    'nose_height':       ('Hidung', 'Mancung hidung', _axis(NOSE_BRIDGE, D)),
    'nose_length':       ('Hidung', 'Panjang hidung', lambda P, v: _shift(NOSE_TIP, -v, 1)),
    'nose_width':        ('Hidung', 'Lebar cuping hidung', _axis(NOSE_WINGS, W)),
    'nose_bridge_width': ('Hidung', 'Lebar batang hidung', _axis(NOSE_BRIDGE_SIDES, W)),
    'nose_bridge':       ('Hidung', 'Pangkal hidung maju/mundur', _axis(NOSE_BRIDGE_TOP, D)),
    'nose_hump':         ('Hidung', 'Punuk / lengkungan batang hidung', _axis(NOSE_BRIDGE_MID, D)),
    'nose_tip_forward':  ('Hidung', 'Ujung hidung maju/mundur', _axis(NOSE_TIP, D)),
    'nose_tip_tilt':     ('Hidung', 'Ujung hidung naik/turun (Tilt)', _nose_tip_tilt),
    'nose_tip_width':    ('Hidung', 'Besar / bulat ujung hidung', _axis(NOSE_TIP_SIDES, W)),
    'nostril_height':    ('Hidung', 'Cuping hidung naik/turun', _axis(NOSE_WINGS, H)),
    # Pipi (6 clean sliders)
    'cheekbone_width':   ('Pipi', 'Lebar tulang pipi', _axis(CHEEKBONES, W)),
    'cheekbone_height':  ('Pipi', 'Tulang pipi naik/turun', _axis(CHEEKBONES, H)),
    'cheekbone_forward': ('Pipi', 'Tulang pipi maju/mundur', _axis(CHEEKBONES, D)),
    'cheeks':            ('Pipi', 'Pipi tembam (ke samping)', _axis(CHEEKS, W)),
    'cheek_forward':     ('Pipi', 'Pipi tebal ke depan', _axis(CHEEKS, D)),
    'cheek_hollow':      ('Pipi', 'Cekungan bawah tulang pipi', lambda P, v: _shift(CHEEK_HOLLOW, -v, 2)),
    # Mulut (8 clean sliders: pruned 4 redundant lip height/seam duplicates!)
    'mouth_width':       ('Mulut', 'Lebar mulut', _axis(MOUTH_SIDES, W)),
    'mouth_height':      ('Mulut', 'Posisi mulut naik/turun', _axis(LIPS, H)),
    'mouth_forward':     ('Mulut', 'Mulut maju/mundur', _axis(LIPS, D)),
    'upper_lip':         ('Mulut', 'Ketebalan bibir atas', _axis(UPPER_LIP_TOP, H)),
    'lower_lip':         ('Mulut', 'Ketebalan bibir bawah', lambda P, v: _shift(LOWER_LIP_BOTTOM, -v, 1)),
    'mouth_corners':     ('Mulut', 'Sudut bibir / senyum', _axis(MOUTH_CORNERS, H)),
    'upper_lip_forward': ('Mulut', 'Bibir atas maju/mundur (Overbite)', _axis(UPPER_LIP, D)),
    'lip_peaks':         ('Mulut', 'Puncak bibir atas (Cupid\'s Bow)', _axis(LIP_PEAKS, H)),
    # Rahang & dagu (consolidated chin_forward/chin_length to whole smooth chin + added Jawline Sharpness!)
    'face_width':        ('Rahang & dagu', 'Lebar wajah', lambda P, v: np.zeros((468, 3))),          # head_field
    'jaw_width':         ('Rahang & dagu', 'Lebar rahang', _axis(JAW, W)),
    'jaw_sharp':         ('Rahang & dagu', 'Ketajaman / kotak rahang', _jaw_sharp),
    'jaw_angle_height':  ('Rahang & dagu', 'Sudut rahang naik/turun', _axis(JAW_ANGLE, H)),
    'jaw_angle_width':   ('Rahang & dagu', 'Lebar sudut rahang', lambda P, v: np.zeros((468, 3))),  # head_field
    'jaw_line_height':   ('Rahang & dagu', 'Garis rahang bawah naik/turun', _axis(JAW, H)),
    'jaw_forward':       ('Rahang & dagu', 'Rahang maju/mundur', _axis(JAW, D)),
    'chin_width':        ('Rahang & dagu', 'Lebar dagu', _axis(CHIN_SIDES, W)),
    'chin_length':       ('Rahang & dagu', 'Panjang dagu', _chin_mass(1, -1)),
    'chin_forward':      ('Rahang & dagu', 'Dagu maju/mundur', _chin_mass(2)),
}
# Legacy slider keys kept for 100% backwards compatibility with old saved projects (not shown in GUI)
LEGACY_SLIDERS = {
    'brow_inner':        ('Alis', _axis(BROW_INNER, H)),
    'eye_tilt':          ('Mata', _axis(EYE_OUTER, H)),
    'eye_inner_height':  ('Mata', _axis(EYE_INNER, H)),
    'eye_inner_width':   ('Mata', _axis(EYE_INNER, W)),
    'eye_outer_width':   ('Mata', _axis(EYE_OUTER, W)),
    'cheek_height':      ('Pipi', _axis(CHEEKS, H)),
    'upper_lip_height':  ('Mulut', _axis(UPPER_LIP, H)),
    'lower_lip_height':  ('Mulut', _axis(LOWER_LIP, H)),
    'lower_lip_forward': ('Mulut', _axis(LOWER_LIP, D)),
    'lip_seam':          ('Mulut', _axis(LIP_SEAM, H)),
    'chin_mass_forward': ('Rahang & dagu', _chin_mass(2)),
    'chin_mass_length':  ('Rahang & dagu', _chin_mass(1)),
}
# direct-field sliders (no landmarks there), see head_field
HEAD = {
    'head_height':     ('Kepala & telinga', 'Tinggi kepala atas'),
    'head_width':      ('Kepala & telinga', 'Lebar kepala atas'),
    'hairline_height': ('Dahi', 'Tinggi garis jidat / dahi'),
    'ear_out':         ('Kepala & telinga', 'Telinga melebar / rapat'),
    'ear_size':        ('Kepala & telinga', 'Ukuran telinga'),
    'ear_height':      ('Kepala & telinga', 'Tinggi posisi telinga'),
    'ear_lobe':        ('Kepala & telinga', 'Ukuran cuping telinga'),
    'under_chin':      ('Rahang & dagu', 'Bawah dagu (Double Chin)'),
    'neck_size':       ('Leher', 'Besar / kecil leher'),
    'neck_width':      ('Leher', 'Tebal / lebar leher'),
}
# Curated Essential sliders (default clean view for non-sculptors; toggle 'Semua' for full precision)
ESSENTIAL = {
    'forehead_width', 'forehead_height', 'hairline_height',
    'brow_height', 'brow_tilt', 'brow_arch',
    'eye_size', 'eye_distance', 'eye_open', 'eye_canthal_tilt', 'eye_bag',
    'nose_height', 'nose_length', 'nose_width', 'nose_hump', 'nose_tip_tilt', 'nose_tip_width',
    'cheekbone_width', 'cheeks', 'cheek_hollow',
    'mouth_width', 'mouth_height', 'upper_lip', 'lower_lip', 'mouth_corners',
    'face_width', 'jaw_width', 'jaw_sharp', 'chin_width', 'chin_length', 'chin_forward', 'under_chin',
    'head_height', 'head_width', 'ear_out', 'ear_size', 'ear_height', 'neck_size', 'neck_width',
}
RANGE_MM = 10
# small features need a small range: +-10 mm opens the mouth or shuts the eyes
LIMIT_MM = {'upper_lip_height': 4, 'lower_lip_height': 4, 'upper_lip_forward': 5, 'lower_lip_forward': 5,
            'lip_peaks': 3, 'lip_seam': 3, 'upper_lid': 3, 'lower_lid': 3, 'eye_inner_height': 4,
            'eye_inner_width': 4, 'eye_outer_width': 6, 'eye_canthal_tilt': 5, 'eye_bag': 5,
            'brow_inner': 6, 'brow_arch': 6, 'brow_distance': 8, 'nose_hump': 6, 'nose_tip_tilt': 6,
            'nose_tip_width': 6, 'nostril_height': 4, 'cheek_hollow': 8, 'jaw_line_height': 8,
            'jaw_sharp': 10, 'under_chin': 12, 'ear_size': 10, 'ear_height': 10, 'ear_lobe': 8,
            'hairline_height': 14, 'neck_size': 20, 'neck_width': 16,
            'head_height': 20}   # Nicola's tall dome on a round base: +14 mm


def limit(key):
    """Slider range (+- mm) of a shape slider."""
    return LIMIT_MM.get(key, RANGE_MM)


# How far (mm) a slider's move carries over to the landmarks around its own, fading to nothing: every other landmark
# keeps its photo fit and pins the mesh, so a slider moving a few points dented a narrow strip (nose_height: the
# ridge sank alone, the sides stayed; face_width moved the face 2.5 mm of 10). 0 = exactly its own points (eyelids,
# lip lines, eye size: their neighbours must stay or the eyes / mouth open). By group, then per slider.
SPREAD_GROUP_MM = {'Dahi': 24, 'Alis': 10, 'Mata': 6, 'Hidung': 16, 'Pipi': 24, 'Mulut': 6, 'Rahang & dagu': 26}
SPREAD_MM = {'eye_size': 0, 'eye_open': 0, 'upper_lid': 0, 'lower_lid': 0, 'eye_tilt': 0, 'eye_canthal_tilt': 0,
             'eye_bag': 8, 'eye_inner_height': 0, 'eye_inner_width': 0, 'eye_outer_width': 0,
             'nose_hump': 10, 'nose_tip_tilt': 8, 'nose_tip_width': 8, 'jaw_sharp': 18,
             'upper_lip': 0, 'lower_lip': 0, 'upper_lip_height': 0, 'lower_lip_height': 0,
             'upper_lip_forward': 0, 'lower_lip_forward': 0, 'lip_peaks': 0, 'lip_seam': 0,
             'mouth_corners': 4, 'nostril_height': 6, 'chin_forward': 0, 'chin_length': 0,
             'chin_mass_forward': 0, 'chin_mass_length': 0, 'brow_arch': 6}
# never dragged along by another feature's slider (the eyes or mouth would open / close)
GUARDED = {'Mata': set(EYE_R + EYE_L), 'Mulut': set(LIPS)}


def spread(key):
    """Carry-over radius (m) of a slider (SPREAD_MM, else its group's)."""
    grp = SLIDERS[key][0] if key in SLIDERS else (LEGACY_SLIDERS[key][0] if key in LEGACY_SLIDERS else '')
    return SPREAD_MM.get(key, SPREAD_GROUP_MM.get(grp, 0)) / 1000


def _spread(P, o, key):
    """o (468, 3) a slider's landmark offsets, carried over to the landmarks within spread(key) of the moved ones:
    each takes its nearest moved landmark's offset - in full up to half the radius (a nose's sides sit 8-10 mm from its
    ridge: a fade from the ridge itself moved them 10-30%), then fading smoothly to 0 at the radius."""
    r = spread(key)
    moved = np.nonzero(np.abs(o).sum(1) > 0)[0]
    if r <= 0 or not len(moved):
        return o
    d = np.linalg.norm(P[:, None] - P[moved][None], axis=2)
    near = d.argmin(1)
    w = 1 - _smooth(r / 2, r, d[np.arange(len(P)), near])
    w[moved] = 0
    group = SLIDERS[key][0] if key in SLIDERS else LEGACY_SLIDERS[key][0]
    for g, idx in GUARDED.items():
        if g != group:
            w[list(idx)] = 0
    return o + w[:, None] * o[moved[near]]


def landmark_offsets(P, sliders):
    """Sum of landmark offsets (468, 3) for the landmark sliders in `sliders` {key: mm}. A landmark that missed the
    mesh (NaN) reaches the slider functions as NaN (left out of means / widths) and gets no offset (the solve does not
    use it); for the spread it sits at 0, far from every face landmark."""
    P0 = np.nan_to_num(P)
    out = np.zeros((468, 3))
    for k, v in (sliders or {}).items():
        if not v:
            continue
        fn = SLIDERS[k][2] if k in SLIDERS else (LEGACY_SLIDERS[k][1] if k in LEGACY_SLIDERS else None)
        if fn is not None:
            out += _spread(P0, np.nan_to_num(fn(P, float(np.clip(v, -limit(k), limit(k))))), k)
    return out


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ear_weight(P, pts):
    """0..1 per point: the ears (outside the tragus, between nose bottom and brow level, fading
    in over 1 cm), and which side (-1 / +1 = negative / positive x)."""
    brow_y = np.nanmean(P[BROWS, 1]) + 0.01
    cx, half = _ears(P)
    ear_lo, ear_hi = _nose_bottom_y(P) - 0.015, brow_y - 0.005
    x = pts[:, 0] - cx
    band = _smooth(ear_lo - 0.01, ear_lo, pts[:, 1]) * (1 - _smooth(ear_hi, ear_hi + 0.01, pts[:, 1]))
    return _smooth(half - 0.002, half + 0.01, np.abs(x)) * band, np.sign(x)


EAR_SLIDERS = ('ear_out', 'ear_size', 'ear_height', 'ear_lobe')


EAR_RISE = 0.015   # m out of its root's plane at which an ear point moves in full, for every move but outward
# degrees an ear may stand off the side of the head once opened (hinge to outermost point). 120 ears as they are: 13-43,
# median 29. Looked at on two ears: natural up to 55, at 65 its back shows from the side (136141 went to 90)
EAR_OPEN = 55


def ear_points(verts, uvs, tris):
    """Both ears of a base skin mesh for its fit cache, or None when it has not the Konami template's UVs. The
    template's points are the same on every base, so which are the ear is fixed (models/ear_weight.npy,
    dev/make_ear_weight.py). ear_weight's box took the temples and the skin round the ear along and left the lobe
    behind. Rows of two: the ear at negative x, the one at positive x.
    - ear_pts (n, 3); ear_w (n, 2): how much a point turns when its ear opens, and how much it moves any other way
      (the further out of the root's plane the more: pushed in, an ear moved as one folds over its own root).
    - ear_hinge (2, 3, 3): a point on the line the front root lies on, its direction, the ear's outermost point. An ear
      opens by turning about it (open_ear), so its folds stay as they are and the skin that gives is behind it. Moved
      straight out it stretched the skin between its folds and the cheek into a flat wall.
    - ear_most (2,): the furthest (m) it opens: to the slider's end or EAR_OPEN, with no triangle turning over."""
    import hairmatch
    import raster
    ref = np.load(hairmatch.TEMPLATE_UV)
    if not hairmatch.is_template(uvs, ref):
        return None
    d = np.linalg.norm(uvs[:, None] - ref[None], axis=-1)
    j = d.argmin(1)
    known = d[np.arange(len(j)), j] < 1e-3
    turn, root = np.where(known[:, None], np.load(hairmatch.TEMPLATE_UV.with_name('ear_weight.npy'))[j], 0.0).T
    v, ear = np.asarray(verts, float), turn > 0
    side = np.sign(v[:, 0] - v[root > 0, 0].mean())
    rise, hinge, most = np.zeros(len(v)), np.zeros((2, 3, 3)), np.zeros(2)
    for i, s in enumerate((-1, 1)):
        k, e, f = (root > 0) & (side == s), ear & (side == s), v[(root == 2) & (side == s)]
        plane = np.linalg.lstsq(np.c_[np.ones(k.sum()), v[k, 1:]], s * v[k, 0], rcond=None)[0]
        rise[e] = _smooth(0, EAR_RISE, s * v[e, 0] - np.c_[np.ones(e.sum()), v[e, 1:]] @ plane)
        whole = np.nonzero(e & (turn > 0.99))[0]
        tip = whole[(s * v[whole, 0]).argmax()]
        hinge[i] = f.mean(0), np.linalg.svd(f - f.mean(0))[2][0], v[tip]
        turn[e] = np.minimum(turn[e] / turn[tip], 1)   # the outermost point turns by the whole angle
        t = tris[e[tris].any(1)]
        n, moved = raster.tri_normals(v, t), v.copy()
        r, stand = ear_arm(hinge[i], s)
        end = min(limit('ear_out') / 1000, r * (np.sin(np.radians(EAR_OPEN)) - np.sin(stand)))
        for mm in (end, *np.arange(0.0005 * np.ceil(end / 0.0005 - 1), 0, -0.0005)) if end > 0 else ():
            moved[e] = v[e] + open_ear(v[e], turn[e], hinge[i], s, mm)
            if ((n * raster.tri_normals(moved, t)).sum(1) >= 0).all():
                most[i] = mm
                break
    return {'ear_pts': verts[ear], 'ear_w': np.c_[turn, rise][ear], 'ear_hinge': hinge, 'ear_most': most}


def ear_arm(hinge, s):
    """How far (m) an ear's outermost point is from its hinge, and the angle (rad) that arm stands off the side of the
    head: the point is r sin(angle) out. s: -1 / +1 = the ear at negative / positive x."""
    at, axis, tip = hinge
    a = tip - at - ((tip - at) @ axis) * axis
    r = np.hypot(a[0], np.cross(axis, a)[0])
    return r, np.arcsin(s * a[0] / r)


def open_ear(pts, w, hinge, s, mm):
    """Offsets of the points of one ear (s: -1 / +1 = negative / positive x) that turns about its hinge (ear_points)
    until its outermost point is mm (m) further out; a point of weight w turns by w x the angle."""
    at, axis, tip = hinge

    def arms(p):   # across the hinge, and a quarter turn on
        rel = p - at
        a = rel - (rel @ axis)[..., None] * axis
        return a, np.cross(axis, a)
    r, stand = ear_arm(hinge, s)
    angle = np.arcsin(min(np.sin(stand) + mm / r, 1.0)) - stand
    angle *= np.sign(s * arms(tip)[1][0])   # which way round the axis is outward
    a, b = arms(pts)
    turn = (angle * w)[:, None]
    return a * (np.cos(turn) - 1) + b * np.sin(turn)


def ear_lookup(ear_pts, ear_w, P, pts, tol=5e-5, rest=None, own=0.0):
    """(weights (n, 2) of ear_points, side, places, own) from the ears' own points: theirs for a point within tol (m)
    of one, 0 and its own place for every other (skull, hair, beard, landmarks). rest: the ears on the base, when
    ear_pts are moved ones. own: what the photo's ear shape moves each by (ears.fit_ears); the places include it."""
    cx = _cx(P)
    pts = np.asarray(pts, float)
    rest, base = ear_pts if rest is None else rest, pts.copy()
    own, add = np.broadcast_to(own, rest.shape), np.zeros_like(pts)
    out = np.zeros((len(pts), 2))
    near = np.nonzero(((pts > ear_pts.min(0) - tol) & (pts < ear_pts.max(0) + tol)).all(1))[0]
    for k in range(0, len(near), 4096):
        i = near[k:k + 4096]
        d = ((pts[i][:, None] - ear_pts[None]) ** 2).sum(-1)
        j = d.argmin(1)
        hit = d[np.arange(len(i)), j] < tol ** 2
        out[i[hit]], add[i[hit]] = ear_w[j[hit]], own[j[hit]]
        base[i[hit]] = rest[j[hit]] + add[i[hit]]
    return out, np.sign(pts[:, 0] - cx), base, add


def ears_of(cache):
    """head_field's ears for a fit cache; None (ear_weight's box) for a base without the template's UVs and for
    builds from before ear_points had a hinge."""
    if 'ear_hinge' not in cache:
        return None
    return (lambda pts: ear_lookup(cache['ear_pts'], cache['ear_w'], cache['P'], pts, own=cache.get('ear_fit', 0.0)),
            cache['ear_hinge'], cache['ear_most'], 'ear_fit' in cache)


def without_ears(cache, sliders, field):
    """build_field's field less whatever moves the ears alone: what a face is built with until its hair is done
    (fit.finish_hair, which then moves the ears: fit.move_ears). field itself when nothing moves the ears alone, and
    where the ears are ear_weight's box (the head moves with them there, and the hair must too)."""
    if 'ear_hinge' not in cache or not ('ear_shift' in cache or 'ear_fit' in cache
                                        or any((sliders or {}).get(k) for k in EAR_SLIDERS)):
        return field
    return build_field({k: v for k, v in cache.items() if k not in ('ear_shift', 'ear_fit')},
                       {k: v for k, v in (sliders or {}).items() if k not in EAR_SLIDERS})[0]


def neck_params(v, tris, P):
    """For neck_size, from the base skin mesh: the neck axis (x, z) and the collar - the open edge
    of the mesh below the chin, joined to the body in game. It slopes (low in front, ~14 cm higher
    at the back), so a height cut-off would move its back."""
    key = np.unique(np.round(v, 5), axis=0, return_inverse=True)[1].ravel()  # UV seams split verts
    e = np.sort(key[np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])], 1)
    edges, n = np.unique(e, axis=0, return_counts=True)
    first = {k: i for i, k in enumerate(key)}
    ring = v[[first[k] for k in np.unique(edges[n == 1])]]
    ring = ring[ring[:, 1] < P[CHIN, 1] - 0.01]
    mid = (v[:, 1].min() + P[CHIN, 1]) / 2
    band = v[np.abs(v[:, 1] - mid) < 0.01]
    axis = np.array([(band[:, 0].min() + band[:, 0].max()) / 2, (band[:, 2].min() + band[:, 2].max()) / 2])
    return axis, ring


def head_field(P, top_y, sliders, ear_shift=None, neck=None, ears=None):
    """Direct field for the landmark-free sliders: skull top (fades in from the brows to the
    crown) and ears (vertices beyond the tragus, between nose bottom and brow level).
    ear_shift (2x3 m, rows: ear at negative x, ear at positive x): only in fit caches of builds made
    while the ears were moved from side photos (removed again); kept so those builds still preview right.
    ears: (points -> ear_lookup's answer, ear_hinge, ear_most, whether they have the photo's shape) (ears_of); None:
    ear_weight's box, moved straight.
    neck ((axis, collar) from neck_params; builds from before it have none, their neck slider does
    nothing): neck_size moves the neck radially from its axis: everything 1-2.5 cm below the jaw line
    (sides up to the ears, back included), 0 within 1 cm of the collar (joined to the body in game: it
    must not move), full from 3.5 cm."""
    get = lambda k: float(np.clip((sliders or {}).get(k, 0), -limit(k), limit(k))) / 1000  # noqa: E731
    h, w, ear = get('head_height'), get('head_width'), get('ear_out')
    ear_sz, ear_hi, ear_lb = get('ear_size'), get('ear_height'), get('ear_lobe')
    hl_h, uch = get('hairline_height'), get('under_chin')
    fw, jw = get('face_width'), get('jaw_angle_width')
    nk = get('neck_size') if neck is not None else 0
    nkw = get('neck_width') if neck is not None else 0
    if ear_shift is not None and not np.any(ear_shift):
        ear_shift = None
    fitted = ears is not None and ears[3]
    if not (h or w or ear or ear_sz or ear_hi or ear_lb or hl_h or uch or fw or jw or nk or nkw or ear_shift is not None
            or fitted):
        return None
    brow_y = np.nanmean(P[BROWS, 1]) + 0.01
    cx, half = _ears(P)
    ear_cy = float(np.nanmean(P[[EAR_L, EAR_R], 1])) if np.isfinite(P[[EAR_L, EAR_R], 1]).any() else brow_y - 0.025
    ear_cz = float(np.nanmean(P[[EAR_L, EAR_R], 2])) if np.isfinite(P[[EAR_L, EAR_R], 2]).any() else 0.0
    chin_p = P[CHIN] if np.isfinite(P[CHIN]).all() else np.array([cx, brow_y - 0.12, ear_cz + 0.08])

    def f(pts):
        x = pts[:, 0] - cx
        t = _smooth(brow_y, top_y, pts[:, 1])
        d = np.zeros_like(pts)
        d[:, 1] = h * t
        d[:, 0] = x / half * (w / 2) * t
        if hl_h:  # shift upper forehead hairline band smoothly up/down without moving brows or crown top!
            f_band = (_smooth(brow_y, brow_y + 0.028, pts[:, 1])
                      * (1.0 - _smooth(top_y - 0.030, top_y - 0.002, pts[:, 1]))
                      * _smooth(ear_cz - 0.01, ear_cz + 0.04, pts[:, 2]))
            d[:, 1] += hl_h * f_band
        if fw or jw:  # the sides of the face out / in (their landmarks sit next to the pins behind the ears, so
            # as landmark sliders they moved 3 of 5 mm on a thin strip): full in front of the ears, fading behind
            # them and toward the middle (eyes, nose, mouth stay); face_width from the brows to the jaw angles,
            # ears included; jaw_angle_width around the jaw angles' height
            ear_z = float(np.nanmin(P[[EAR_L, EAR_R], 2]))
            angle_y = float(np.nanmean(P[JAW_ANGLE, 1]))
            side = _smooth(0.3 * half, 0.8 * half, np.abs(x)) * _smooth(ear_z - 0.03, ear_z, pts[:, 2])
            band_f = _smooth(angle_y - 0.02, angle_y, pts[:, 1]) * (1 - _smooth(brow_y, brow_y + 0.02, pts[:, 1]))
            band_j = 1 - _smooth(0.015, 0.035, np.abs(pts[:, 1] - angle_y))
            d[:, 0] += np.sign(x) * side * (fw / 2 * band_f + jw / 2 * band_j)
        if ear or ear_sz or ear_hi or ear_lb or ear_shift is not None or fitted:
            if ears is not None:
                look, hinge, most, _ = ears
                both, side, rest, own = look(pts)
                turn, ew = both.T
                d += own
            else:
                ew, side = ear_weight(P, pts)
            for i, s in enumerate((-1, 1)):
                k, sh = side == s, np.zeros(3) if ear_shift is None else np.asarray(ear_shift[i], float)
                out = ear + s * sh[0]
                if ears is not None and out > 0:
                    k &= turn > 0
                    d[k] += open_ear(rest[k], turn[k], hinge[i], s, min(out, most[i]))
                    out = 0.0
                    k = side == s
                d[k] += ew[k, None] * np.array([s * out, sh[1], sh[2]])
            if ear_hi:
                d[:, 1] += ear_hi * ew
            if ear_sz:
                # Scale ear radially from tragus root on each side
                root_x = cx + side * half
                rel_e = np.stack([pts[:, 0] - root_x, pts[:, 1] - ear_cy, pts[:, 2] - ear_cz], 1)
                d += rel_e * ((ear_sz / 0.032) * ew)[:, None]
            if ear_lb:
                # Lower ear lobe below tragus
                lobe_w = ew * (1.0 - _smooth(ear_cy - 0.012, ear_cy + 0.004, pts[:, 1]))
                d[:, 1] -= ear_lb * lobe_w
                d[:, 0] += side * 0.35 * ear_lb * lobe_w
        if uch:  # under-chin / double-chin fullness between chin tip and throat (never touches lower lip or collar!)
            uc_x = 1.0 - _smooth(0.025, 0.068, np.abs(x))
            uc_y = (1.0 - _smooth(chin_p[1] - 0.012, chin_p[1] + 0.005, pts[:, 1])) * _smooth(chin_p[1] - 0.055, chin_p[1] - 0.028, pts[:, 1])
            uc_z = _smooth(ear_cz + 0.005, chin_p[2] - 0.015, pts[:, 2]) * (1.0 - _smooth(chin_p[2] - 0.004, chin_p[2] + 0.010, pts[:, 2]))
            uw = uc_x * uc_y * uc_z
            d[:, 1] -= uch * uw
            d[:, 2] += 0.45 * uch * uw
        if nk or nkw:  # neck_size = radial diameter; neck_width = lateral width only
            (ax, az), ring = neck
            dist = np.sqrt(((pts[:, None] - ring[None]) ** 2).sum(-1).min(1))
            # landmarks that missed the mesh are NaN: dropped (as zeros the jaw line dipped to y 0 under the chin;
            # 58 / 288 both missing made every neck vertex NaN and the 3D view went blank, build 10)
            jaw = P[JAW_LINE]
            jaw = jaw[~np.isnan(jaw[:, 0])]
            jaw = jaw[np.argsort(jaw[:, 0])]
            below = np.interp(pts[:, 0], jaw[:, 0], jaw[:, 1]) - pts[:, 1]   # height under the jaw line
            t = _smooth(0.01, 0.035, dist) * _smooth(0.01, 0.025, below)
            lobes = P[[58, 288], 1]   # ear lobes hang down to about the jaw angles
            angle_y = np.nanmean(lobes) if np.isfinite(lobes).any() else np.nanmean(P[JAW_ANGLE, 1])
            t *= 1 - _smooth(half - 0.01, half + 0.005, np.abs(pts[:, 0] - cx)) * _smooth(angle_y - 0.015, angle_y, pts[:, 1])
            rel = np.stack([pts[:, 0] - ax, pts[:, 2] - az], 1)
            rel /= np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
            if nk:
                d[:, 0] += rel[:, 0] * nk / 2 * t
                d[:, 2] += rel[:, 1] * nk / 2 * t
            if nkw:
                d[:, 0] += rel[:, 0] * nkw / 2 * t
        return d
    return f


def neck_of(cache):
    return (cache['neck_axis'], cache['neck_ring']) if 'neck_ring' in cache else None


SMOOTH = 1e-4  # RBF regularisation, damps landmark jitter


def rbf_field(centers, disp, smooth=SMOOTH):
    """Biharmonic RBF (phi = r) + affine term; returns f(points) -> displacement."""
    n = len(centers)
    K = np.linalg.norm(centers[:, None] - centers[None], axis=-1) + smooth * np.eye(n)
    P = np.hstack([np.ones((n, 1)), centers])
    A = np.block([[K, P], [P.T, np.zeros((4, 4))]])
    coef = np.linalg.solve(A, np.vstack([disp, np.zeros((4, 3))]))
    w, a = coef[:n], coef[n:]

    def f(pts):
        return np.linalg.norm(pts[:, None] - centers[None], axis=-1) @ w + np.hstack(
            [np.ones((len(pts), 1)), pts]) @ a
    return f


class LiveShaper:
    """Fast repeated re-solves for fixed points (GUI viewport). The RBF centers and the points
    never change while sliders move, so the system inverse and the point-to-center distances are
    computed once; each slider change is then two small matrix products."""

    def __init__(self, cache, pts, built_with=None):
        P, ok, pins = cache['P'], cache['ok'], cache['pins']
        self.cache, self.pts = cache, np.asarray(pts, float)
        self.ears = None
        if 'ear_hinge' in cache:   # pts are a built face's (its ears: the base's, moved as built_with moved them) or a base's
            e, w, own = cache['ear_pts'], cache['ear_w'], cache.get('ear_fit', 0.0)
            got = max((ear_lookup(e + build_field(cache, built_with)[0](e), w, P, self.pts, tol=1e-3, rest=e, own=own),
                       ear_lookup(e, w, P, self.pts, own=own)), key=lambda x: (x[0] > 0).any(1).sum())
            self.ears = (lambda _: got), cache['ear_hinge'], cache['ear_most'], 'ear_fit' in cache
        centers = np.vstack([P[ok], pins])
        self.n_lm, n = int(ok.sum()), len(centers)
        K = np.sqrt(np.maximum(((centers[:, None] - centers[None]) ** 2).sum(-1), 0)) + SMOOTH * np.eye(n)
        Pc = np.hstack([np.ones((n, 1)), centers])
        self.inv = np.linalg.inv(np.block([[K, Pc], [Pc.T, np.zeros((4, 4))]]))
        sq = (self.pts ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None] - 2 * self.pts @ centers.T
        self.Kp = np.hstack([np.sqrt(np.maximum(sq, 0)), np.ones((len(self.pts), 1)), self.pts])
        self.n = n
        dense = dense_field(cache)
        self.dense = 0 if dense is None else dense(self.pts)   # fixed while sliders move

    def displacement(self, sliders):
        c = self.cache
        rhs = np.zeros((self.n + 4, 3))
        rhs[:self.n_lm] = c['D_photo'] + landmark_offsets(c['P'], sliders)[c['ok']]
        d = self.Kp @ (self.inv @ rhs) + self.dense
        head = head_field(c['P'], float(c['top_y']), sliders, c.get('ear_shift'), neck_of(c), self.ears)
        return d if head is None else d + head(self.pts)


def dense_field(cache):
    """The face model's dense shape change (fit.solve with face_model, flame.transfer) as a field, or None: its own
    RBF over the dense points, zero at the pins (slightly firmer smooth=4e-4 prevents high-frequency local creases)."""
    if 'X_dense' not in cache or not len(cache['X_dense']):
        return None
    pins = cache['pins']
    return rbf_field(np.vstack([cache['X_dense'], pins]), np.vstack([cache['D_dense'], np.zeros_like(pins)]),
                     smooth=4 * SMOOTH)


def build_field(cache, sliders):
    """Photo fit + sliders -> (field fn, landmark displacements). cache: P, ok, D_photo, pins, top_y
    (saved by fit.py as fitcache_<id>.npz, so the GUI can re-solve without MediaPipe)."""
    P, ok, pins = cache['P'], cache['ok'], cache['pins']
    D = cache['D_photo'] + landmark_offsets(P, sliders)[ok]
    lm_field = rbf_field(np.vstack([P[ok], pins]), np.vstack([D, np.zeros_like(pins)]))
    dense = dense_field(cache)
    field = lm_field if dense is None else (lambda pts: lm_field(pts) + dense(pts))
    auto = float(cache.get('head_auto', 0))   # m, fit.crown_gap's correction; the slider adds to it
    if auto:
        sliders = {**(sliders or {}), 'head_height': (sliders or {}).get('head_height', 0) + auto * 1000}
    head = head_field(P, float(cache['top_y']), sliders, cache.get('ear_shift'), neck_of(cache), ears_of(cache))
    if head is None:
        return field, D
    return (lambda pts: field(pts) + head(pts)), D
