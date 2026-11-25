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

MAX_LAYER = 0.008               # m highest a card lies above the scalp: a few hundred cards spread through a 2 cm thick
                                # shell (a curly outline) stood out one by one as floating sticks
MIN_T, MAX_T = 0.005, 0.06      # m hair thickness over the scalp: where the base's skull is wider than the photo's
                                # hair outline, the hair lies flat on it (it read 0: slicked-back hair taken as a buzz)
POOL_CARDS = 150                # strip cards the material needs
POOL_CACHE = 'hairgen_pool.json'
# comb direction (tex option hair_gen_dir): 0 away from the crown, 1 back, 2 forward, 3 parted on the player's left,
# 4 parted on the player's right, 5 middle part
DIRS = ('Otomatis (menjauh dari ubun-ubun)', 'Disisir ke belakang', 'Disisir ke depan (poni)',
        'Belah samping kiri pemain', 'Belah samping kanan pemain', 'Belah tengah')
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


def dye_to(material_lab, photo_lab):
    """Hair colour settings (texproj hair_* / scalp_*) bringing a near-black, neutral material to the photo's hair
    colour with the dye (Warna pilihan): recolouring black (hairmatch.recolor_to) can only turn it grey. The dye
    scales with each texel's lightness (texproj.hair_color), so its colour is the photo's divided by the material's
    factor; what exceeds white goes to the brightness slider."""
    import hairmatch
    lab = np.array(photo_lab, float)
    # near-black hair has no reliable hue in a photo (a blue cast from the light): its tint fades out below mid-dark
    lab[1:] = 128 + (lab[1:] - 128) * np.clip((lab[0] - 30) / 40, 0, 1)
    t = hairmatch._lab_to_rgb(lab)
    luma = float(material_lab[0]) / 255
    k = min(max(luma / 0.25, 0.05), 1.6) ** 0.8
    dye = t / k
    over = float(dye.max())
    dye = np.clip(dye / max(over, 1.0), 0, 1)
    rgb = int(round(dye[0] * 255)) << 16 | int(round(dye[1] * 255)) << 8 | int(round(dye[2] * 255))
    out = {}
    for p in ('hair', 'scalp'):
        out.update({f'{p}_dye': rgb, f'{p}_dye_amount': 100, f'{p}_bright': int(min(100, (over - 1) * 100)) if over > 1 else 0,
                    f'{p}_sat': 0, f'{p}_hue': 0})
    return out


def material(lib, rgb, player_id):
    """The strands every photo's hair is grown from: -> (donor folder or None, hair colour settings, buzz). A
    near-black, neutral donor (no tint, so any colour can be dyed on: dye_to) with the most strip cards among the
    library's short / medium cuts, curly or straight as the photo's hair. Set by hand in <lib>/hairgen_pool.json
    ({"straight": {"path": ...}, "curly": {...}}), else picked once and kept there. buzz: most of the photo's best
    hair candidates are buzz cuts / bald - no cards then."""
    import json
    import hairmatch
    import landmarks
    import library
    lm = landmarks.detect(rgb)
    rows, _ = hairmatch.rank(lib, rgb, lm, top=5, exclude={player_id})
    style = hairmatch._style_of(lib)
    lengths = [(style(r['path']) or (None, None))[1] for r in rows]
    # buzz cut / bald (no cards) or long hair (braids, dreads, hair to the shoulders: beyond short cards planted on the
    # scalp): the donor's own hair is kept
    buzz = sum(1 for x in lengths if x in ('buzz', 'bald')) >= 3 or sum(1 for x in lengths if x == 'long') >= 3
    # curly: the AI reading wavers round its threshold for the same photo (0.56-0.73 for cisse), so the photo's best
    # hair candidates vote too
    voted = sum(1 for r in rows if (style(r['path']) or (None, None))[0]) >= 3
    curly = hairmatch.HAIR_TYPE == 'curly' if hairmatch.HAIR_TYPE else voted or (hairmatch.photo_curly(rgb, lm) or 0) > 0.6
    f = Path(lib) / POOL_CACHE
    try:
        cache = json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        cache = {}
    key = 'curly' if curly else 'straight'
    colors = None
    if not isinstance(cache.get(key), dict) or not Path(cache[key].get('path', '')).exists():
        colors = {}
        for line in (Path(lib) / 'hair_index.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            colors[library.norm(r['path'])] = r.get('color_lab')
        cands = []
        for rec in library.load(lib):
            c = colors.get(library.norm(rec['path']))
            cu, length = style(rec['path']) or (None, None)
            if c and length in ('short', 'medium') and bool(cu) == curly and 30 < c[0] < 90:
                cands.append((abs(c[1] - 128) + abs(c[2] - 128), rec['path'], c))
        best = (0, None, None)
        for _chroma, path, c in sorted(cands, key=lambda x: x[0])[:40]:
            try:
                n = card_count(path)
            except (OSError, KeyError, ValueError):
                n = 0
            if n > best[0]:
                best = (n, path, c)
        if best[1] is None:
            return None, {}, buzz
        cache[key] = {'path': best[1], 'cards': best[0], 'color_lab': best[2]}
        try:
            f.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass
    m = cache[key]
    if not m.get('color_lab'):   # set by hand without its colour
        if colors is None:
            colors = {library.norm(json.loads(l)['path']): json.loads(l).get('color_lab')
                      for l in (Path(lib) / 'hair_index.jsonl').read_text(encoding='utf-8').splitlines()}
        m['color_lab'] = colors.get(library.norm(m['path'])) or [35, 128, 128]
    photo_col = hairmatch.photo_features(rgb, lm)[2]
    return m['path'], dye_to(m['color_lab'], photo_col) if photo_col is not None else {}, buzz


def comb(R, Rn, crown, cx, mode):
    """Direction along the scalp at root R (normal Rn) for a comb mode (DIRS)."""
    if mode == 1:
        D = np.array([0.0, -0.35, -1.0])
    elif mode == 2:
        D = np.array([0.0, -0.35, 1.0]) if R[1] > crown[1] - 0.06 else np.array([0.0, -1.0, 0.0])
    elif mode in (3, 4):
        part = cx + (0.03 if mode == 3 else -0.03)      # the player's left is +x in the model
        D = np.array([np.sign(R[0] - part), -0.4, 0.0])
    elif mode == 5:                                     # middle part: flows outward & slightly down from midline
        D = np.array([np.sign(R[0] - cx) if abs(R[0] - cx) > 0.004 else 1.0, -0.45, 0.15])
    else:
        D = R - crown
    D = D - Rn * (D @ Rn)
    if np.linalg.norm(D) < 1e-4:   # at the crown itself: backward
        D = np.array([0.0, 0.0, -1.0]) - Rn * -Rn[2]
    return D / np.linalg.norm(D)


def regrow(out, photo_hair, fit, P, keep=None, seed=0, mode=0):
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
        uvs = np.array(hair_m.uvs(m))
        fixed = (keep or {}).get(m['index'])
        for ids in cards:
            if fixed is not None and fixed[ids].any():
                continue
            V = pts[ids]
            c = V.mean(0)
            _, _, vt = np.linalg.svd(V - c, full_matrices=False)
            a, b = vt[0], vt[1]
            # the strand runs along the atlas's v: a short quad's long side is often across the strands, and laid along
            # the comb it showed as a flat plank of strand ends
            g = np.linalg.lstsq(V - c, uvs[ids, 1] - uvs[ids, 1].mean(), rcond=None)[0]
            g -= vt[2] * (g @ vt[2])
            if np.linalg.norm(g) > 1e-9:
                a = g / np.linalg.norm(g)
                b = np.cross(vt[2], a)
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
            D = comb(R, Rn, crown, float(np.median(v[hair, 0])), mode)
            # a card bends only at its vertices: a straight one (a quad, 4-6 vertices) longer than ~3 cm stood off the
            # curved scalp as a plank in the 3D view and game (its chord rises 1.5 mm per 3 cm on a 9 cm head)
            bend = len(np.unique(np.round(u, 3)))
            L = float(np.clip(2.0 * Tr + 0.012, 0.012, 0.07 if bend > 3 else 0.03))
            while L > 0.008 and not hair[_nearest((R + D * L)[None], v)[0]]:
                L *= 0.8
            layer = rng.uniform(0.35, 1.0) * min(max(Tr, MIN_T), MAX_LAYER)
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
            # flat to the head: a twisted (curly) card's own depth stood out as spikes, a wide one as a flap
            hgt = np.clip(hgt, -0.3 * layer - 0.001, 0.3 * layer + 0.001)
            wid = wid * min(1.0, min(0.012, 0.6 * L) / max(np.ptp(wid), 1e-6))   # a short card wide = a flake
            pts[ids] = line + side * wid[:, None] + nq * hgt[:, None]
            planted += 1
        hair_m.set_positions(m, [tuple(p) for p in pts])
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    print(f'hair from photo: {planted} cards planted')
    return planted


SHELL_MAX = 0.03   # m the shell rises at most above the scalp


def shell(out, photo_hair, fit, P, keep=None):
    """The PK way (v2 hair mode 2): no strand cards; the head shell (fox_head_shell, drawn with the face texture's
    painted hair and its alpha) is lifted off the scalp as far as the photo's hair reaches there (hair_map /
    thickness; at least MIN_T where the photo shows hair, 0 where it shows none), a solid cap of the photo's
    outline. 3D beard / moustache cards (keep) stay; every other strand card is hidden. -> shell vertices lifted."""
    import texproj
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v, t, n, cap = scalp(face, hair_m)
    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    hair, samples = hair_map(v, n, cap, P, M, toward, photo_hair)
    if hair.sum() < 20:
        print('hair shell: too little hair seen, the donor\'s hair is kept')
        return 0
    T = np.minimum(thickness(v, hair, samples), SHELL_MAX)
    # soften the hairline: the lift fades over ~1 cm into the bare skin round it
    for _ in range(3):
        acc = np.zeros_like(T)
        cnt = np.zeros_like(T)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(acc, t[:, a], T[t[:, b]])
            np.add.at(cnt, t[:, a], 1)
        T = np.maximum(T * hair, 0.5 * (T + acc / np.maximum(cnt, 1)) * ~hair)
    lifted = 0
    for m in hair_m.meshes:
        if m['material'].startswith('fox_head_shell'):
            p = np.array(hair_m.positions(m))
            i = _nearest(p, v)
            p = p + n[i] * T[i][:, None]
            hair_m.set_positions(m, [tuple(q) for q in p])
            lifted += int((T[i] > 1e-4).sum())
        elif m['material'].startswith('fox_hair'):
            f = np.array(hair_m.faces(m))
            fixed = (keep or {}).get(m['index'])
            drop = np.ones(len(f), bool) if fixed is None else ~fixed[f].any(1)
            f[drop] = f[drop][:, :1]
            hair_m.set_faces(m, f)
    if not lifted:   # nothing of the shell over the hair (a donor whose shell is elsewhere): the donor's hair stays
        print("hair shell: the donor's head shell does not cover the photo's hair, the donor's hair is kept")
        return 0
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    print(f'hair shell: {lifted} shell points lifted, up to {1000 * T.max():.0f} mm '
          f'(median on the hair {1000 * np.median(T[hair]):.0f} mm); strand cards hidden')
    return lifted
