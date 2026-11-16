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
SLIDERS = {'hair_top': ('top', -1, 0.9, (-6, 10)), 'hair_volume': ('half', 1, 0.8, (-5, 10))}  # small: lifted far, strands show the scalp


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
        gap = {k: (want[k] - got[k]) / s_px * 1000 for k in ('top', 'half') if k in got}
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


def clear_uncovered(parts, tex_rgba, protect=None):
    """Painted hair on face_bsm_alp (scalp, hairline, temples) that shows through the 3D hair, back to skin
    (colour filled in from the skin around, alpha off): after the cards were moved (sliders, a donor's hair on
    another head) the paint they hid shows as a flat dark patch the game's shells give fuzz to. The head is seen
    from around the front and sides; per pixel, how much of the skin shows through the cards in front of it
    (each card triangle as opaque as its mean texture alpha). Only for hair made of cards: when less than 60%
    of the paint is hidden (a buzz cut is paint), nothing changes. Front half of the head only (hairline,
    temples, in front of the ears): behind the ears painted hair under sparse cards reads as a short nape, not a
    patch. protect (HxW bool, any size): texels never touched - the brows, the beard and sideburns.
    -> (rgba, texels)."""
    from texedit import push_pull
    skin = np.vstack([p['v'] for p in parts if p['opaque'] and not hairshape.skin_hair(p['material'], p['tex_name'])])
    c = hairshape.head_params(skin)['c']
    cards, skins = [], []
    for p in parts:
        if p['opaque']:
            if p['tex_name'] == 'face_bsm_alp.ftex':
                skins.append(p)
            continue
        if not hairshape.is_card(p['material'], p['tex_name']):
            continue
        a = p['tex'][..., 3].astype(np.float32) / 255
        ah, aw = a.shape
        uv = p['uv'][p['t']]                                          # (T, 3, 2)
        pts = np.concatenate([uv, uv.mean(1, keepdims=True), (uv + np.roll(uv, 1, 1)) / 2], 1)
        u = np.clip((pts[..., 0] % 1 * aw).astype(int), 0, aw - 1)
        v = np.clip((pts[..., 1] % 1 * ah).astype(int), 0, ah - 1)
        cards.append((p, np.clip(a[v, u].mean(1), 0, 0.98)))
    if not cards or not skins:
        return tex_rgba, 0
    size = tex_rgba.shape[0]
    front = np.zeros((size, size), bool)
    for p in skins:
        tri_id, bary = raster.uv_bake(p['uv'], p['t'], size)
        ys, xs = np.nonzero(tri_id >= 0)
        z = (bary[ys, xs] * p['v'][p['t'][tri_id[ys, xs]], 2]).sum(1)
        front[ys, xs] = z > c[2] + 0.02
    R = 512
    span = np.ptp(skin, 0).max() * 1.3
    shows = np.zeros((size, size), np.float32)
    for yaw in (-100, -65, -35, 0, 35, 65, 100):
        for pitch in (0, 25):
            ya, pi = np.radians(yaw), np.radians(pitch)
            rot = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
            rot = np.array([[1, 0, 0], [0, np.cos(pi), -np.sin(pi)], [0, np.sin(pi), np.cos(pi)]]) @ rot

            def proj(v):
                q = (v - c) @ rot.T
                return (q[:, 0] / span + 0.5) * R, (0.5 - q[:, 1] / span) * R, q[:, 2]
            logt = np.zeros((R, R), np.float32)                       # log transmittance through the cards
            for p, alpha in cards:
                x, y, _ = proj(p['v'])
                xy = np.round(np.stack([x, y], 1) * 4).astype(np.int32)
                for t, al in zip(p['t'], alpha):
                    if al > 0.05:
                        layer = np.zeros((R, R), np.uint8)
                        cv2.fillConvexPoly(layer, xy[t], 1, shift=2)
                        logt += layer * np.float32(np.log(1 - al))
            trans = np.exp(logt)
            for p in skins:
                x, y, z = proj(p['v'])
                n = raster.tri_normals(((p['v'] - c) @ rot.T), p['t'])
                tri_id, bary = raster.rasterize_fast(x, y, z, p['t'], R, keep=n[:, 2] > 0.2)
                ys, xs = np.nonzero(tri_id >= 0)
                uv = (bary[ys, xs][:, :, None] * p['uv'][p['t'][tri_id[ys, xs]]]).sum(1)
                tu = np.clip((uv[:, 0] % 1 * size).astype(int), 0, size - 1)
                tv = np.clip((uv[:, 1] % 1 * size).astype(int), 0, size - 1)
                np.maximum.at(shows, (tv, tu), trans[ys, xs])
    shows = cv2.dilate(shows, np.ones((3, 3), np.uint8))
    paint = (texproj.hair_mask(tex_rgba) > 0.5) & front
    if protect is not None:
        paint &= cv2.resize(protect.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) == 0
    seen = paint & (shows > 0)
    if seen.sum() < 200 or (shows[seen] < 0.35).mean() < 0.6:
        return tex_rgba, 0
    bare = cv2.GaussianBlur((seen & (shows > 0.45)).astype(np.float32), (0, 0), max(size / 400, 1.5))
    if (bare > 0.5).sum() < 50:
        return tex_rgba, 0
    known = ((texproj.hair_mask(tex_rgba) < 0.3) & ~(bare > 0.05)).astype(np.float32)
    fill = push_pull(tex_rgba[..., :3].astype(np.float32), known)
    out = tex_rgba.astype(np.float32)
    out[..., :3] = out[..., :3] * (1 - bare[..., None]) + fill * bare[..., None]
    out[..., 3] *= 1 - bare
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), int((bare > 0.5).sum())
