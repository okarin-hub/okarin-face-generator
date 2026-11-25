"""Hair shape fitted to the photo: the built hair (cards, alpha-tested, and the hair painted on the scalp)
seen through the photo's camera against the photo's own hair (selfie segmentation), and the hair sliders
(hairshape.py) set so the height on top and the width at the temples match. Baked into the build (fit.make,
before the user's sliders), so the sliders stay at 0. The hairline on the forehead is the painted one on
short hair (hair.extend_hairline), not the cards'.
"""
import cv2
import numpy as np
import hairshape
import raster
import texproj

BROWS = (105, 334)             # mid-brow landmarks (left / right)
EYES = (33, 263)               # outer eye corners
# slider: (measure it answers, sign, how far that edge moves per mm of slider, limits mm)
# Matches 4 hair dimensions to the photo automatically: crown top, temple volume, side width, and forehead fringe!
SLIDERS = {
    'hair_top': ('top', -1, 0.9, (-6, 10)),
    'hair_volume': ('half', 1, 0.8, (-5, 10)),
    'hair_sides': ('side_half', 1, 0.7, (-6, 10)),
    'hair_fringe': ('fringe', 1, 0.7, (-10, 12)),
}


def coverage(parts, moved, M, toward, shape):
    """(H, W) bool: where the photo camera sees hair - a hair card texel with alpha, or painted hair on the
    skin (face_bsm_alp's hair mask), in front of everything else. moved: per part vertex positions."""
    h, w = shape
    size = max(h, w)
    zbuf = np.full((size, size), -np.inf)
    hair = np.zeros((size, size), bool)
    order = sorted(range(len(parts)), key=lambda i: not parts[i]['opaque'])  # skin first, then hair cards
    for i in order:
        p, v = parts[i], moved[i]
        pix = np.hstack([v, np.ones((len(v), 1))]) @ M.T
        depth = v @ toward
        tri_id, bary = raster.rasterize_fast(pix[:, 0], pix[:, 1], depth, p['t'], size)
        ys, xs = np.nonzero(tri_id >= 0)
        if not len(ys):
            continue
        t = p['t'][tri_id[ys, xs]]
        W = bary[ys, xs]
        z = (W * depth[t]).sum(1)
        front = z > zbuf[ys, xs]
        ys, xs, t, W, z = ys[front], xs[front], t[front], W[front], z[front]
        uv = (W[:, :, None] * p['uv'][t]).sum(1)
        if p['opaque']:
            m = p.get('_hairmask')
            if m is None:
                m = p['_hairmask'] = texproj.hair_mask(p['tex']) if p['tex_name'] == 'face_bsm_alp.ftex' else None
            is_hair = raster.sample(m[..., None], uv)[:, 0] > 0.5 if m is not None else np.zeros(len(ys), bool)
            zbuf[ys, xs] = z
            hair[ys, xs] = is_hair
        else:
            a = raster.sample(p['tex'][..., 3:].astype(np.float32), uv)[:, 0] > 100   # alpha test, as the game
            zbuf[ys[a], xs[a]] = z[a]
            hair[ys[a], xs[a]] = True
    return hair[:h, :w]


def measure(mask, lm):
    """Edges of a hair mask (px): the fringe line over the forehead (median over the columns between the
    brows of where the hair from the top ends), the top of the head over the middle, and the half width at
    temple height. None where there is no hair to measure."""
    xl, xr = sorted(int(lm[i, 0]) for i in BROWS)
    brow_y = int(lm[list(BROWS), 1].mean())
    cols = mask[:brow_y, xl:xr]
    out = {}
    if cols.shape[1] > 4 and cols.any():
        tops = np.argmax(cols, axis=0)                       # first hair row per column
        has = cols.any(axis=0)
        ends = []
        for j in np.nonzero(has)[0]:
            run = np.nonzero(~cols[tops[j]:, j])[0]
            ends.append(tops[j] + (run[0] if len(run) else cols.shape[0] - tops[j]))
        out['fringe'] = float(np.median(ends))
        out['top'] = float(np.median(tops[has][len(tops[has]) // 4: 3 * len(tops[has]) // 4 + 1]))
    ex = sorted(lm[list(EYES), 0])
    cx = (ex[0] + ex[1]) / 2
    if 'top' in out:
        y = int(out['top'] + 0.55 * (brow_y - out['top']))   # temples, above the ears
        rows = mask[max(y - 3, 0):y + 4]
        xs = np.nonzero(rows.any(axis=0))[0]
        if len(xs):
            out['half'] = float((xs.max() - xs.min()) / 2)
        # lower side width near eye/ear level (only when hair actually hangs there)
        eye_y = int(lm[list(EYES), 1].mean())
        s_rows = mask[max(eye_y - 3, 0):eye_y + 4]
        s_xs = np.nonzero(s_rows.any(axis=0))[0]
        if len(s_xs) and (s_xs.max() - s_xs.min()) > (ex[1] - ex[0]) * 1.35:
            out['side_half'] = float((s_xs.max() - s_xs.min()) / 2)
    return out, cx


def fit(parts, cards, head, lm, M, toward, photo_hair, beard_keep, rounds=3):
    """Hair slider values (mm) that make the build's hair outline match the photo's. parts: portrait.load_scene
    of the built face; cards: indices of the hair parts the sliders move; head: hairshape.head_params; beard_keep:
    per card part, a bool per vertex for 3D moustache / beard vertices (never moved). Returns ({slider: mm}, log)."""
    s_px = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))     # photo px per metre
    want, _ = measure(photo_hair > 0.5, lm)
    log = [f'photo hair: {", ".join(f"{k} {v:.0f}px" for k, v in want.items())}']
    if not {'top', 'half'} <= want.keys():
        return {}, log + ['photo hair not measurable: hair shape left as it is']
    sl = {k: 0.0 for k in SLIDERS}
    frozen, last = set(), None
    for it in range(rounds + 1):
        moved = []
        for i, p in enumerate(parts):
            v = p['v']
            if i in cards:
                d = hairshape.displacement(v, p['material'], sl, head, p['tex_name'])
                d[beard_keep.get(i, np.zeros(len(v), bool))] = 0
                v = v + d
            moved.append(v)
        got, _ = measure(coverage(parts, moved, M, toward, photo_hair.shape), lm)
        keys = [k for k in ('top', 'half', 'side_half', 'fringe') if k in want and k in got]
        gap = {k: (want[k] - got[k]) / s_px * 1000 for k in keys}
        log.append(f'hair fit {it}: ' + ', '.join(f'{k} {v:+.1f} mm' for k, v in gap.items()) +
                   f'  sliders {", ".join(f"{k} {v:.1f}" for k, v in sl.items() if v)}')
        if last is not None:  # a slider whose edge didn't follow (painted hair there, not cards): back to 0
            for k, (key, sign, gain, _) in SLIDERS.items():
                moved = abs(gap.get(key, 0) - last[0].get(key, 0))
                if k not in frozen and abs(sl[k] - last[1][k]) > 1 and moved < 0.25 * gain * abs(sl[k] - last[1][k]):
                    frozen.add(k)
                    sl[k] = 0.0
        if it == rounds or all(abs(v) < 1.5 for v in gap.values()):
            break
        last = (gap, dict(sl))
        for k, (key, sign, gain, lim) in SLIDERS.items():  # top: higher in the photo (smaller y) -> taller
            if k not in frozen and key in gap:
                sl[k] = float(np.clip(sl[k] + 0.8 * sign * gap[key] / gain, *lim))
    return {k: round(v, 1) for k, v in sl.items() if abs(v) >= 0.5}, log

