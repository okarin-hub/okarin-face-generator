"""Hair grown from the photo (v2, phase 2, milestone 1: short to medium cuts). A donor's hair cards are used only as
material (strip shape + strand texture); every card is planted again on the built head:

- where: scalp points the photo shows hair on (front camera + photo hair segmentation); the part the photo cannot see
  (top-back, back) is hair down to the nape;
- how thick: at the head's outline in the photo, how far the hair reaches out along the scalp normal; spread over the
  scalp from those samples (3D distance), 3-60 mm;
- which way: away from the crown (top-back of the head), along the scalp: forward over the forehead, down the sides
  and the back, as a short cut grows; each card wraps the head at a height inside the hair's thickness;
- how long: from the thickness, shortened until its tip still lies on the photo's hair (not over the forehead).

3D beard / moustache cards stay as they are.
"""
from pathlib import Path
import numpy as np
import fpk
from fmdl import Fmdl

MIN_T, MAX_T = 0.003, 0.06      # m hair thickness over the scalp
MIN_CUT = 0.004                 # m median outline thickness below which the photo's hair is a buzz cut: no cards
POOL_CARDS = 100                # strip cards a donor needs to be the material (buzz cuts have none, some only patches)
POOL_CACHE = 'hairgen_pool.json'
SIGMA = 0.03                    # m spread of the outline's thickness samples over the scalp


def _normals(v, t):
    n = np.zeros_like(v)
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def _nearest(a, b, chunk=2048):
    """Index in b of each point of a's nearest."""
    bb = (b ** 2).sum(1)
    out = np.empty(len(a), np.int64)
    for i in range(0, len(a), chunk):
        c = a[i:i + chunk]
        out[i:i + chunk] = ((c ** 2).sum(1)[:, None] + bb[None] - 2 * c @ b.T).argmin(1)
    return out


def _cards(fm, m):
    """Vertex index arrays of one mesh's cards (connected triangles; collapsed ones left out)."""
    f = np.array(fm.faces(m))
    f = f[~((f[:, 0] == f[:, 1]) & (f[:, 1] == f[:, 2]))]
    parent = np.arange(m['vcount'])

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in f:
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    used = np.unique(f)
    roots = np.array([find(i) for i in used])
    return [used[roots == r] for r in np.unique(roots)], f


def scalp(face, hair_m):
    """(vertices, triangles, outward normals, cap) of the head's skin: face_high and hair_high fox_skin meshes; cap:
    the vertices of hair_high's skin, the scalp behind the face (no ears)."""
    vs, ts, cap, off = [], [], [], 0
    for fm in (face, hair_m):
        for m in fm.meshes:
            if m['material'].startswith('fox_skin_mat') and 'face_bsm' in m['textures'].get('Base_Tex_SRGB', ''):
                v = np.array(fm.positions(m))
                vs.append(v)
                ts.append(np.array(fm.faces(m)) + off)
                cap.append(np.full(len(v), fm is hair_m))
                off += len(v)
    v, t, cap = np.vstack(vs), np.vstack(ts), np.concatenate(cap)
    n = _normals(v, t)
    c = (v.min(0) + v.max(0)) / 2
    flip = ((v - c) * n).sum(1) < 0          # outward
    n[flip] *= -1
    return v, t, n, cap


def hair_map(v, n, cap, P, M, toward, photo_hair):
    """Per skin vertex: hair (bool) and the thickness samples at the photo's outline ({vertex: m}). Hair can grow on
    the scalp cap and on the face mesh above the brows (never on the ears or below)."""
    h, w = photo_hair.shape
    pix = np.hstack([v, np.ones((len(v), 1))]) @ M.T
    px = np.clip(pix[:, 0].round().astype(int), 0, w - 1)
    py = np.clip(pix[:, 1].round().astype(int), 0, h - 1)
    inside = (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
    facing = n @ toward
    brow_y = np.nanmean(P[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 1])
    nape_y = float(np.nanmean(P[[234, 454], 1])) - 0.03   # the back hairline: about the ear lobes' height
    region = (cap & (v[:, 1] > nape_y)) | (v[:, 1] > brow_y + 0.01)
    seen = (facing > 0.25) & inside
    hair = np.where(seen, photo_hair[py, px] > 0.5, region) & region
    # thickness where the head meets the photo's outline: march out along the normal while still on the hair
    samples = {}
    for i in np.nonzero(hair & inside & (np.abs(facing) < 0.35))[0]:
        t = 0.0
        for step in np.arange(0.002, MAX_T, 0.002):
            q = v[i] + n[i] * step
            x, y = (np.append(q, 1) @ M.T)
            if not (0 <= x < w and 0 <= y < h) or photo_hair[int(y), int(x)] <= 0.5:
                break
            t = step
        samples[i] = t
    return hair, samples


def thickness(v, hair, samples):
    """Per vertex: the outline samples spread over the scalp (Gaussian in 3D distance), else their median."""
    if not samples:
        return np.full(len(v), 0.01)
    idx = np.array(list(samples))
    val = np.array([samples[i] for i in idx])
    d2 = ((v[:, None] - v[idx][None]) ** 2).sum(-1)
    wgt = np.exp(-d2 / (2 * SIGMA ** 2))
    t = (wgt @ val) / np.maximum(wgt.sum(1), 1e-9)
    t = np.where(wgt.sum(1) > 0.05, t, np.median(val))
    return np.clip(t, MIN_T, MAX_T) * hair


def card_count(face_dir):
    """Strip cards (connected, 4-60 vertices) of a face's hair_high fox_hair meshes."""
    fm = Fmdl(fpk.files((Path(face_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    return sum(sum(1 for c in _cards(fm, m)[0] if 4 <= len(c) <= 60)
               for m in fm.meshes if m['material'].startswith('fox_hair') and m['uv'])


def pool(lib, rgb, player_id, current):
    """(donor folder, its hair colour sliders to the photo's or None) whose cards are the material: the chosen one
    when it has POOL_CARDS strip cards, else the photo's best hair candidate (hairmatch.rank, colour & look) that has
    them, else the one with the most. Counts cached in <lib>."""
    import json
    f = Path(lib) / POOL_CACHE
    try:
        cache = json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        cache = {}

    def count(d):
        k = str(Path(d).name)
        if k not in cache:
            try:
                cache[k] = card_count(d)
            except (OSError, KeyError, ValueError):
                cache[k] = 0
        return cache[k]
    best, recolor = current, None
    if not current or count(current) < POOL_CARDS:
        import hairmatch
        import landmarks
        rows, _ = hairmatch.rank(lib, rgb, landmarks.detect(rgb), top=15, exclude={player_id})
        cands = [(count(r['path']), i) for i, r in enumerate(rows)]
        good = [c for c in cands if c[0] >= POOL_CARDS]
        pick = good[0] if good else max(cands, default=None)
        if pick is not None:
            best, recolor = rows[pick[1]]['path'], rows[pick[1]].get('recolor') or {}
    try:
        f.write_text(json.dumps(cache))
    except OSError:
        pass
    return best, recolor


def regrow(out, photo_hair, fit, P, keep=None, seed=0):
    """Plant the built face's hair_high cards again from the photo (module doc). keep: {mesh index: bool per
    vertex} not to touch (3D beard). -> number of cards planted."""
    import texproj
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v, t, n, cap = scalp(face, hair_m)
    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    hair, samples = hair_map(v, n, cap, P, M, toward, photo_hair)
    T = thickness(v, hair, samples)
    print(f'hair from photo: {int(hair.sum())} of {len(v)} scalp points have hair; outline thickness '
          f'{1000 * np.median(list(samples.values()) or [0]):.0f} mm median ({len(samples)} samples)')
    if hair.sum() < 20:
        print('hair from photo: too little hair seen, the donor\'s hair is kept')
        return 0
    if np.median(list(samples.values()) or [0]) < MIN_CUT:
        print('hair from photo: a buzz cut (thinner than 4 mm at the outline): the donor\'s hair is kept')
        return 0
    rng = np.random.default_rng(seed)
    # roots: area-weighted on the triangles whose corners all have hair
    tri = t[hair[t].all(1)]
    area = np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1)
    crown_i = np.nonzero(hair)[0][np.argmax(v[hair, 1] - 0.4 * v[hair, 2])]
    crown = v[crown_i]
    planted = 0
    for m in hair_m.meshes:
        if not m['material'].startswith('fox_hair') or not m['uv']:
            continue
        cards, _f = _cards(hair_m, m)
        pts = np.array(hair_m.positions(m))
        fixed = (keep or {}).get(m['index'])
        for ids in cards:
            if fixed is not None and fixed[ids].any():
                continue
            V = pts[ids]
            c = V.mean(0)
            _, _, vt = np.linalg.svd(V - c, full_matrices=False)
            a, b = vt[0], vt[1]
            s = (V - c) @ a
            # the root is the end nearer the scalp
            ends = [c + a * s.min(), c + a * s.max()]
            if np.linalg.norm(v[_nearest(ends[1][None], v)[0]] - ends[1]) < np.linalg.norm(v[_nearest(ends[0][None], v)[0]] - ends[0]):
                a, s = -a, -s
            u = (s - s.min()) / max(np.ptp(s), 1e-6)
            wid = (V - c) @ b
            hgt = (V - c) @ np.cross(a, b)
            # a new root on the hair, its direction away from the crown along the scalp
            k = rng.choice(len(tri), p=area / area.sum())
            bc = rng.dirichlet((1, 1, 1))
            R = bc @ v[tri[k]]
            Rn = bc @ n[tri[k]]
            Rn /= np.linalg.norm(Rn)
            Tr = float(bc @ T[tri[k]])
            D = R - crown
            D -= Rn * (D @ Rn)
            if np.linalg.norm(D) < 1e-4:   # at the crown itself: backward
                D = np.array([0.0, 0.0, -1.0]) - Rn * -Rn[2]
            D /= np.linalg.norm(D)
            L = float(np.clip(2.0 * Tr + 0.012, 0.012, 0.07))
            while L > 0.008 and not hair[_nearest((R + D * L)[None], v)[0]]:
                L *= 0.8
            layer = rng.uniform(0.35, 1.0) * max(Tr, MIN_T)
            line = R[None] + D[None] * (u * L)[:, None]          # the card's centre line, then onto the head
            q = _nearest(line, v)
            nq = n[q]
            line = v[q] + nq * layer
            order = np.argsort(u)
            if len(order) > 1 and np.linalg.norm(np.diff(line[order], axis=0), axis=1).max() > 0.5 * L + 0.01:
                pts[ids] = R                     # it jumped wrapping round an edge (behind the ear): left out
                continue
            side = np.cross(nq, D)
            side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-12
            pts[ids] = line + side * wid[:, None] + nq * hgt[:, None]
            planted += 1
        hair_m.set_positions(m, [tuple(p) for p in pts])
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    print(f'hair from photo: {planted} cards planted')
    return planted
