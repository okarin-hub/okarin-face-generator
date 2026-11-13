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
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1]
NOSE_BRIDGE_SIDES = [193, 417, 122, 351, 196, 419, 174, 399]
NOSE_WINGS = [48, 64, 98, 102, 129, 219, 278, 294, 327, 331, 358, 439]
NOSE_TIP = [1, 2, 4, 5, 19, 94, 97, 326]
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


def _cx(P):
    return (P[EAR_L, 0] + P[EAR_R, 0]) / 2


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
        c = P[eye].mean(0)
        width = np.ptp(P[eye, 0])
        o[eye] = (P[eye] - c) * (mm / 1000 / width)
    return o


W, H, D = 'w', 'h', 'd'  # width (symmetric), height (up), depth (toward camera)


def _axis(idx, kind, scale=1.0):
    if kind == W:
        return lambda P, v: _outward(P, idx, v * scale)
    return lambda P, v: _shift(idx, v * scale, 1 if kind == H else 2)


# key: (group, label, landmark offsets fn(P, mm) -> (468, 3) metres); GUI shows them in this order
SLIDERS = {
    'forehead_width':    ('Dahi', 'Lebar dahi', _axis(FOREHEAD_SIDES, W)),
    'forehead_forward':  ('Dahi', 'Dahi maju/mundur', _axis(FOREHEAD, D)),
    'brow_height':       ('Alis', 'Tinggi alis', _axis(BROWS, H)),
    'brow_forward':      ('Alis', 'Alis maju/mundur (tulang alis)', _axis(BROWS, D)),
    'brow_tilt':         ('Alis', 'Ujung luar alis naik/turun', _axis(BROW_OUTER, H)),
    'eye_distance':      ('Mata', 'Jarak mata', _axis(EYE_R + EYE_L, W)),
    'eye_height':        ('Mata', 'Tinggi mata', _axis(EYE_R + EYE_L, H)),
    'eye_depth':         ('Mata', 'Mata maju/mundur', _axis(EYE_R + EYE_L, D)),
    'eye_size':          ('Mata', 'Besar mata', _eye_size),
    'eye_open':          ('Mata', 'Bukaan mata (kelopak)',
                          lambda P, v: _shift(UPPER_LIDS, v / 2, 1) + _shift(LOWER_LIDS, -v / 2, 1)),
    'eye_tilt':          ('Mata', 'Sudut luar mata naik/turun', _axis(EYE_OUTER, H)),
    'nose_width':        ('Hidung', 'Lebar cuping hidung', _axis(NOSE_WINGS, W)),
    'nose_bridge_width': ('Hidung', 'Lebar batang hidung', _axis(NOSE_BRIDGE_SIDES, W)),
    'nose_height':       ('Hidung', 'Mancung hidung', _axis(NOSE_BRIDGE, D)),
    'nose_bridge':       ('Hidung', 'Pangkal hidung maju/mundur', _axis(NOSE_BRIDGE_TOP, D)),
    'nose_tip_forward':  ('Hidung', 'Ujung hidung maju/mundur', _axis(NOSE_TIP, D)),
    'nose_length':       ('Hidung', 'Panjang hidung (ujung turun)', lambda P, v: _shift(NOSE_TIP, -v, 1)),
    'cheekbone_width':   ('Pipi', 'Lebar tulang pipi', _axis(CHEEKBONES, W)),
    'cheekbone_height':  ('Pipi', 'Tulang pipi naik/turun', _axis(CHEEKBONES, H)),
    'cheekbone_forward': ('Pipi', 'Tulang pipi maju', _axis(CHEEKBONES, D)),
    'cheeks':            ('Pipi', 'Pipi tembam (ke samping)', _axis(CHEEKS, W)),
    'cheek_forward':     ('Pipi', 'Pipi tebal ke depan', _axis(CHEEKS, D)),
    'cheek_height':      ('Pipi', 'Pipi naik/turun', _axis(CHEEKS, H)),
    'mouth_width':       ('Mulut', 'Lebar mulut', _axis(MOUTH_SIDES, W)),
    'mouth_height':      ('Mulut', 'Posisi mulut naik/turun', _axis(LIPS, H)),
    'mouth_forward':     ('Mulut', 'Mulut maju/mundur', _axis(LIPS, D)),
    'mouth_corners':     ('Mulut', 'Sudut bibir naik/turun', _axis(MOUTH_CORNERS, H)),
    'upper_lip':         ('Mulut', 'Tebal bibir atas', _axis(UPPER_LIP_TOP, H)),
    'lower_lip':         ('Mulut', 'Tebal bibir bawah', lambda P, v: _shift(LOWER_LIP_BOTTOM, -v, 1)),
    'face_width':        ('Rahang & dagu', 'Lebar wajah', _axis(FACE_SIDES, W)),
    'jaw_width':         ('Rahang & dagu', 'Lebar rahang', _axis(JAW, W)),
    'jaw_angle_height':  ('Rahang & dagu', 'Sudut rahang naik/turun', _axis(JAW_ANGLE, H)),
    'jaw_forward':       ('Rahang & dagu', 'Rahang maju/mundur', _axis(JAW, D)),
    'chin_width':        ('Rahang & dagu', 'Lebar dagu', _axis(CHIN_SIDES, W)),
    'chin_length':       ('Rahang & dagu', 'Panjang dagu', lambda P, v: _shift(CHIN_PTS, -v, 1)),
    'chin_forward':      ('Rahang & dagu', 'Dagu maju/mundur', _axis(CHIN_PTS, D)),
}
# direct-field sliders (no landmarks there), see head_field
HEAD = {'head_height': ('Kepala & telinga', 'Tinggi kepala atas'),
        'head_width': ('Kepala & telinga', 'Lebar kepala atas'),
        'ear_out': ('Kepala & telinga', 'Telinga keluar/masuk')}
RANGE_MM = 10


def landmark_offsets(P, sliders):
    """Sum of landmark offsets (468, 3) for the landmark sliders in `sliders` {key: mm}."""
    P = np.nan_to_num(P)
    out = np.zeros((468, 3))
    for k, v in (sliders or {}).items():
        if k in SLIDERS and v:
            out += SLIDERS[k][2](P, float(np.clip(v, -RANGE_MM, RANGE_MM)))
    return out


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ear_weight(P, pts):
    """0..1 per point: the ears (outside the tragus, between nose bottom and brow level, fading
    in over 1 cm), and which side (-1 / +1 = negative / positive x)."""
    brow_y = np.nanmean(P[BROWS, 1]) + 0.01
    cx = _cx(np.nan_to_num(P))
    half = abs(P[EAR_L, 0] - P[EAR_R, 0]) / 2
    ear_lo, ear_hi = P[NOSE_BOTTOM, 1] - 0.015, brow_y - 0.005
    x = pts[:, 0] - cx
    band = _smooth(ear_lo - 0.01, ear_lo, pts[:, 1]) * (1 - _smooth(ear_hi, ear_hi + 0.01, pts[:, 1]))
    return _smooth(half - 0.002, half + 0.01, np.abs(x)) * band, np.sign(x)


def head_field(P, top_y, sliders, ear_shift=None):
    """Direct field for the landmark-free sliders: skull top (fades in from the brows to the
    crown) and ears (vertices beyond the tragus, between nose bottom and brow level).
    ear_shift (2x3 m, rows: ear at negative x, ear at positive x): only in fit caches of builds made
    while the ears were moved from side photos (removed again); kept so those builds still preview right."""
    get = lambda k: float(np.clip((sliders or {}).get(k, 0), -RANGE_MM, RANGE_MM)) / 1000  # noqa: E731
    h, w, ear = get('head_height'), get('head_width'), get('ear_out')
    if ear_shift is not None and not np.any(ear_shift):
        ear_shift = None
    if not (h or w or ear or ear_shift is not None):
        return None
    brow_y = np.nanmean(P[BROWS, 1]) + 0.01
    cx = _cx(np.nan_to_num(P))
    half = abs(P[EAR_L, 0] - P[EAR_R, 0]) / 2

    def f(pts):
        x = pts[:, 0] - cx
        t = _smooth(brow_y, top_y, pts[:, 1])
        d = np.zeros_like(pts)
        d[:, 1] = h * t
        d[:, 0] = x / half * (w / 2) * t
        if ear or ear_shift is not None:
            ew, side = ear_weight(P, pts)
            d[:, 0] += side * ear * ew
            if ear_shift is not None:
                d += ew[:, None] * np.where(side[:, None] > 0, ear_shift[1], ear_shift[0])
        return d
    return f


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

    def __init__(self, cache, pts):
        P, ok, pins = cache['P'], cache['ok'], cache['pins']
        self.cache, self.pts = cache, np.asarray(pts, float)
        centers = np.vstack([P[ok], pins])
        self.n_lm, n = int(ok.sum()), len(centers)
        K = np.sqrt(np.maximum(((centers[:, None] - centers[None]) ** 2).sum(-1), 0)) + SMOOTH * np.eye(n)
        Pc = np.hstack([np.ones((n, 1)), centers])
        self.inv = np.linalg.inv(np.block([[K, Pc], [Pc.T, np.zeros((4, 4))]]))
        sq = (self.pts ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None] - 2 * self.pts @ centers.T
        self.Kp = np.hstack([np.sqrt(np.maximum(sq, 0)), np.ones((len(self.pts), 1)), self.pts])
        self.n = n

    def displacement(self, sliders):
        c = self.cache
        rhs = np.zeros((self.n + 4, 3))
        rhs[:self.n_lm] = c['D_photo'] + landmark_offsets(c['P'], sliders)[c['ok']]
        d = self.Kp @ (self.inv @ rhs)
        head = head_field(c['P'], float(c['top_y']), sliders, c.get('ear_shift'))
        return d if head is None else d + head(self.pts)


def build_field(cache, sliders):
    """Photo fit + sliders -> (field fn, landmark displacements). cache: P, ok, D_photo, pins, top_y
    (saved by fit.py as fitcache_<id>.npz, so the GUI can re-solve without MediaPipe)."""
    P, ok, pins = cache['P'], cache['ok'], cache['pins']
    D = cache['D_photo'] + landmark_offsets(P, sliders)[ok]
    field = rbf_field(np.vstack([P[ok], pins]), np.vstack([D, np.zeros_like(pins)]))
    head = head_field(P, float(cache['top_y']), sliders, cache.get('ear_shift'))
    if head is None:
        return field, D
    return (lambda pts: field(pts) + head(pts)), D
