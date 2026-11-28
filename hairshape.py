"""Hair shape sliders (mm / %): direct fields on the hair meshes of hair_high.fmdl.

Head measurements come from the built skin meshes (same function in the pipeline and the GUI
viewport, so both agree). Roots near the scalp barely move; tips / outer parts move most.
Cards = fox_hair_mat* and fox_hair_transfer* (strands; some donors draw all their hair with the transfer
material); the % scale and the shifts also move fox_head_shell.
"""
from pathlib import PurePath
import numpy as np

# key: (label, min, max); length/volume/etc in mm, scale in %
SLIDERS = {
    'hair_length': ('Panjang rambut', -40, 60),
    'hair_volume': ('Volume / tebal', -10, 20),
    'hair_top':    ('Jambul (tinggi atas)', -10, 25),
    'hair_front':  ('Poni maju/mundur', -15, 20),
    'hair_sides':  ('Lebar samping', -10, 20),
    'hair_scale':  ('Ukuran keseluruhan (%)', -10, 15),
    'hair_fringe': ('Panjang poni (turun)', -20, 40),
    'hair_back_len': ('Panjang belakang', -30, 60),
    'hair_side_len': ('Panjang samping / cambang', -20, 40),
    'hair_part':   ('Belahan / condong kiri-kanan', -20, 20),
    'hair_sweep':  ('Sisir ke depan / belakang', -20, 20),
    'hair_back':   ('Belakang menonjol', -10, 20),
    'hair_messy':  ('Berantakan / acak', 0, 15),
    'hair_ear_clear': ('Buka telinga', 0, 30),
    'hair_nape_drop': ('Tengkuk belakang', -15, 25),
    'hair_fringe_tight': ('Kerapatan poni', -15, 20),
    'hair_side_fwd': ('Samping maju/mundur', -20, 20),
    'hair_temple': ('Pelipis maju & turun (tutup lukisan rambut)', 0, 25),
    'hair_x':      ('Geser kiri / kanan', -15, 15),
    'hair_y':      ('Geser naik / turun', -15, 15),
    'hair_z':      ('Geser maju / mundur', -15, 15),
}
# 3D moustache / beard cards (fit.post_hair marks their vertices: beard_data); hair sliders leave them
BEARD = {
    'moustache_volume': ('Kumis tebal', -5, 10),
    'moustache_length': ('Kumis panjang (turun)', -5, 10),
    'beard_volume':     ('Jenggot tebal', -5, 15),
    'beard_length':     ('Jenggot panjang (turun)', -10, 30),
    'beard_forward':    ('Kumis & jenggot maju/mundur', -10, 10),
}
ALL = {**SLIDERS, **BEARD}
# Curated non-redundant GUI sliders (older keys remain in SLIDERS / ALL for hairfit.py and saved projects)
GUI_SLIDERS = {k: SLIDERS[k] for k in (
    'hair_volume', 'hair_top', 'hair_sides', 'hair_fringe', 'hair_fringe_tight', 'hair_ear_clear',
    'hair_nape_drop', 'hair_back_len', 'hair_side_len',
    'hair_y', 'hair_z', 'hair_x', 'hair_scale', 'hair_part', 'hair_sweep', 'hair_back', 'hair_messy',
)}
ESSENTIAL_HAIR = {'hair_volume', 'hair_top', 'hair_sides', 'hair_fringe', 'hair_ear_clear',
                  'hair_nape_drop', 'hair_back_len', 'hair_side_len', 'hair_y', 'hair_z'}


def skin_hair(material, tex):
    """Hair drawn with a skin material (patch faces: fox_skin_mat / fox_skin_mat.002 with a hair
    texture, ~7% of faces): hair, not scalp. tex = its Base_Tex_SRGB name or path."""
    stem = PurePath(str(tex).replace('\\', '/')).stem.lower()
    return material.startswith('fox_skin_mat') and stem not in ('', 'face_bsm_alp', 'dummy') and 'beard' not in stem


def is_card(material, tex=''):
    return material.startswith(('fox_hair_mat', 'fox_hair_transfer')) or skin_hair(material, tex)


def is_hair(material, tex=''):
    return material.startswith(('fox_hair', 'fox_head_shell')) or skin_hair(material, tex)


def head_params(skin):
    """Measurements from skin vertices (face_high + hair_high skin), metres."""
    top = skin[:, 1].max()
    upper = skin[skin[:, 1] > top - 0.25]
    c = (upper.min(0) + upper.max(0)) / 2
    band = skin[np.abs(skin[:, 1] - (top - 0.12)) < 0.02]
    half = (band[:, 0].max() - band[:, 0].min()) / 2 if len(band) else 0.075
    front = skin[skin[:, 1] > top - 0.08][:, 2].max()
    scalp = upper[upper[:, 1] > top - 0.12]
    r0 = float(np.median(np.linalg.norm(scalp - c, axis=1)))
    # the head is no sphere: the scalp's distance from c per direction (outermost skin, a bin's neighbours too),
    # so "at the scalp" for the hair sliders is the real scalp - with one radius the crown of a short cut counted
    # as hair tips and hair_top / hair_volume lifted the whole cap off the head
    rel = upper - c
    r = np.linalg.norm(rel, axis=1)
    i, j = _bins(rel / np.maximum(r, 1e-6)[:, None])
    grid = np.full(SCALP_BINS, -np.inf)
    np.maximum.at(grid, (i, j), r)
    grid = np.where(np.isfinite(grid), grid, r0)
    pad = np.pad(grid, 1, mode='edge')
    grid = np.max([pad[a:a + SCALP_BINS[0], b:b + SCALP_BINS[1]] for a in range(3) for b in range(3)], axis=0)
    return {'top': float(top), 'c': c, 'half': float(half), 'front': float(front), 'r0': r0, 'scalp': grid}


SCALP_BINS = (24, 48)  # elevation x azimuth around the head centre


def _bins(unit):
    el = np.arcsin(np.clip(unit[:, 1], -1, 1))
    az = np.arctan2(unit[:, 0], unit[:, 2])
    return (np.clip(((el / np.pi + 0.5) * SCALP_BINS[0]).astype(int), 0, SCALP_BINS[0] - 1),
            np.clip(((az / np.pi + 1) / 2 * SCALP_BINS[1]).astype(int), 0, SCALP_BINS[1] - 1))


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def beard_data(pts, kind, skin):
    """Per vertex of one hair mesh: (kind 0 hair / 1 beard / 2 moustache, unit direction away from the
    skin, weight 0 at the skin -> 1 from 1.2 cm out) for the BEARD sliders."""
    kind = np.asarray(kind, np.uint8)
    out = np.zeros((len(pts), 3), np.float32)
    w = np.zeros(len(pts), np.float32)
    i = np.nonzero(kind)[0]
    for k in range(0, len(i), 512):
        j = i[k:k + 512]
        diff = pts[j, None] - skin[None]
        near = (diff ** 2).sum(-1).argmin(1)
        v = pts[j] - skin[near]
        dist = np.linalg.norm(v, axis=1)
        out[j] = v / np.maximum(dist, 1e-6)[:, None]
        w[j] = _smooth(0.001, 0.012, dist)
    return kind, out, w


def displacement(pts, material, sliders, p, tex='', beard=None):
    """Offsets (N,3) in metres for one hair mesh's vertices (tex: its base texture, see skin_hair).
    beard: beard_data of this mesh, or None (builds from before it: everything is hair)."""
    s = {k: float(np.clip((sliders or {}).get(k, 0), *ALL[k][1:])) for k in ALL}
    d = np.zeros_like(pts, dtype=np.float64)
    if not is_hair(material, tex) or not any(s.values()):
        return d
    d = _hair(pts, material, s, p, tex, d)
    if beard is None:
        return d
    kind, out, w = beard
    d[kind > 0] = 0                       # attached to the face, not to the hair
    for k, vol, length in ((2, 'moustache_volume', 'moustache_length'), (1, 'beard_volume', 'beard_length')):
        m = kind == k
        if not m.any():
            continue
        # full at the beard's own outer layer: w reaches 1 only 12 mm out, a stubble or short beard moved ~a third
        wk = np.clip(w[m] / max(0.8 * float(w[m].max()), 0.05), 0, 1)
        d[m] += out[m] * (s[vol] / 1000 * wk)[:, None]
        d[m, 1] -= s[length] / 1000 * wk
    d[kind > 0, 2] += s['beard_forward'] / 1000
    return d


def _hair(pts, material, s, p, tex, d):
    """The hair sliders (SLIDERS)."""
    if not any(s[k] for k in SLIDERS):
        return d
    rel = pts - p['c']
    r = np.linalg.norm(rel, axis=1, keepdims=True)
    out = rel / np.maximum(r, 1e-6)
    d += rel * s['hair_scale'] / 100
    d += np.array([s['hair_x'], s['hair_y'], s['hair_z']]) / 1000  # whole hair, to line it up with the hairline
    if not is_card(material, tex):
        return d
    rs = p['scalp'][_bins(out)] if 'scalp' in p else p['r0']
    above = np.maximum(r[:, 0] - rs, 0)
    # 0 at the scalp (roots stay), 1 at the hair's outer layer: by this mesh's own thickness (90th percentile above
    # the scalp, 6-20 mm). A fixed 2 cm left a short cut (under 1 cm thick) at a third: volume / top / back moved
    # 5-13% of its strands, side forward 0.2%
    thick = float(np.percentile(above, 90)) if len(above) else 0.02
    tip = _smooth(0.002, float(np.clip(0.7 * thick, 0.006, 0.02)), above)[:, None]
    # volume and top grow the hair away from the scalp by at most its height there: a short cut's strand tips pulled
    # far up with their roots held were stretched into spikes (cisse, hair 101191; the automatic fit also checks)
    reach = above
    x, y, z = pts.T
    d += out * np.clip(s['hair_volume'] / 1000 * tip[:, 0], -reach, reach)[:, None]
    hang = np.clip((p['top'] - y) / 0.18, 0, 1)                    # lower parts hang further
    d[:, 1] -= s['hair_length'] / 1000 * hang
    d[:, 1] += np.clip(s['hair_top'] / 1000 * _smooth(p['top'] - 0.06, p['top'], y) * tip[:, 0], -reach, reach)
    d[:, 2] += s['hair_front'] / 1000 * _smooth(p['front'] - 0.05, p['front'], z)
    side = _smooth(p['half'] - 0.03, p['half'] + 0.01, np.abs(x - p['c'][0]))
    d[:, 0] += np.sign(x - p['c'][0]) * s['hair_sides'] / 1000 * side
    front = _smooth(p['front'] - 0.06, p['front'] - 0.01, z)       # fringe zone
    back = _smooth(p['c'][2] - 0.01, p['c'][2] - 0.05, z)           # behind the head centre
    crown = _smooth(p['top'] - 0.10, p['top'] - 0.03, y) * tip[:, 0]
    # the lengths: a fringe sits high on the forehead, where "hang" (lower parts hang further) was a third - the hair's
    # outer layer moves in full too (its roots stay). Sides: from the temples out, not only beyond the head's width
    sides = _smooth(p['half'] * 0.55, p['half'] * 0.85, np.abs(x - p['c'][0]))
    fall = np.maximum(hang, tip[:, 0])
    d[:, 1] -= s['hair_fringe'] / 1000 * fall * front
    d[:, 1] -= s['hair_back_len'] / 1000 * fall * back
    d[:, 1] -= s['hair_side_len'] / 1000 * fall * sides * (1 - front) * (1 - back)
    d[:, 2] += s['hair_side_fwd'] / 1000 * sides * (1 - front) * (1 - back) * tip[:, 0]
    if s['hair_ear_clear']:
        # Smoothly lift & tuck side locks draped over/in front of both ears up behind the ear arch!
        ear_x = _smooth(p['half'] * 0.65, p['half'] * 0.92, np.abs(x - p['c'][0]))
        ear_y = (1.0 - _smooth(p['top'] - 0.145, p['top'] - 0.085, y)) * _smooth(p['top'] - 0.25, p['top'] - 0.20, y)
        ear_z = _smooth(p['c'][2] - 0.055, p['c'][2] - 0.015, z) * (1.0 - _smooth(p['front'] - 0.055, p['front'] - 0.020, z))
        ec = ear_x * ear_y * ear_z * np.maximum(tip[:, 0], 0.35)
        amt = s['hair_ear_clear'] / 1000.0
        d[:, 1] += amt * 0.85 * ec
        d[:, 2] -= amt * 0.38 * ec
        d[:, 0] -= np.sign(x - p['c'][0]) * amt * 0.18 * ec
    if s['hair_nape_drop']:
        # Drop (+) or raise (-) ONLY the lower rear nape hair tips cleanly without dragging upper crown!
        nape_z = _smooth(p['c'][2] - 0.005, p['c'][2] - 0.042, z)
        nape_y = (1.0 - _smooth(p['top'] - 0.155, p['top'] - 0.090, y))
        nape_w = nape_z * nape_y * np.maximum(hang, tip[:, 0])
        d[:, 1] -= s['hair_nape_drop'] / 1000.0 * nape_w
    if s['hair_fringe_tight']:
        # Pull (+) front bangs snugly closer to the forehead or lift (-) away from forehead
        ft_y = (1.0 - _smooth(p['top'] - 0.065, p['top'] - 0.020, y)) * _smooth(p['top'] - 0.19, p['top'] - 0.13, y)
        ft_w = front * ft_y * tip[:, 0]
        d[:, 2] -= s['hair_fringe_tight'] / 1000.0 * ft_w
        d[:, 1] -= s['hair_fringe_tight'] / 1000.0 * 0.28 * ft_w
    if s['hair_temple']:  # the hair over the temples brought forward and down over the painted hairline there
        temple = (_smooth(p['half'] * 0.45, p['half'] * 0.75, np.abs(x - p['c'][0]))
                  * _smooth(p['top'] - 0.20, p['top'] - 0.14, y) * (1 - _smooth(p['top'] - 0.07, p['top'] - 0.03, y))
                  * _smooth(p['c'][2] - 0.02, p['c'][2] + 0.02, z))
        d[:, 2] += s['hair_temple'] / 1000 * temple
        d[:, 1] -= 0.6 * s['hair_temple'] / 1000 * temple
        d[:, 0] -= np.sign(x - p['c'][0]) * 0.3 * s['hair_temple'] / 1000 * temple   # hugging the head
    d[:, 0] += s['hair_part'] / 1000 * crown
    d[:, 2] += s['hair_sweep'] / 1000 * crown
    d[:, 2] -= s['hair_back'] / 1000 * back * tip[:, 0]
    if s['hair_messy']:
        # smooth ~1 cm noise from the rest position, so strands of one card move together and the
        # pipeline and the viewport (both feed the original vertices) get the same result
        n = (np.sin(x * 90 + 1.3) * np.sin(y * 70 + 2.1) * np.sin(z * 80 + 0.7) +
             0.5 * np.sin(x * 210 + y * 160 + 0.4))
        d += out * (s['hair_messy'] / 1000 * n * tip[:, 0])[:, None]
    return d
