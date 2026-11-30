"""Rakit rambut (hair assembly): one hair from the cards of several faces built for the same player ID, each head
region (cap = top + fringe, sides, back) from the Konami donor whose render matches the photo best there, for styles
the library lacks (a blunt-fringe mullet).

Safe foundation (stage 2):
- each extra donor's card textures get names no donor uses (`rakit2_`, `rakit3_` ...), so they never land on the
  base's own files. The prototype renamed only `hair_parts*`; a donor with its own `hair2_parts` / `hair3_parts` then
  pointed at files the face did not have, and its cards showed grey in game (Betinho 30908). The app's renderer skips
  missing textures, so it never showed.
- every texture the result's models point at is checked (`missing_textures`), and merge raises if one would not load.
- the extra donors' strand colour is moved onto the base's (alpha-weighted LAB mean / spread).
Seams (stage 3): each donor keeps its hair triangles in the regions it owns, borders moved out by an overlap band, so
cards are cut at the seams; scalp cells the region's owner had hair on but nothing kept covers get the dropped
triangles there back.

usage: python rakit.py <out root> <player id> <photo> <candidate face root (glob)> ...   (pick per region + merge)
       face roots as fit.py writes them: <root>/<id>/#Win/face.fpk and <root>/prehair_<id>.pkl"""
import pickle
import re
import shutil
import struct
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import fpk
import ftex
import hair
from fmdl import Fmdl, append_meshes, plain_hair_material

PREFIX = 'rakit{}_'   # no texture of the 12,956 Garuda donor faces starts with 'rakit': never clashes with a donor
FACE_FOLDER = re.compile(r'/face/real/(\d+)/sourceimages/')
FRAGMENT = 0.25   # a card cut to less than this share of its triangles is dropped whole


def texture_files(fm):
    """(file, folder) of every texture an FMDL points at."""
    return [(fm.strings[a], fm.strings[b]) for a, b in (struct.unpack('<HH', r) for r in fm.s0.get(6, []))]


def missing_textures(face_dir, pid):
    """Textures the face's models point at that would not load in game: in a player's sourceimages folder but not
    this player's (built for another ID), or in this player's folder but absent from <face_dir>/sourceimages.
    Shared folders (character/common) are not the face's own and are not checked."""
    face_dir = Path(face_dir)
    texdir = face_dir / 'sourceimages' / '#windx11'
    bad = []
    for name, data in fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes()).items():
        if not name.endswith('.fmdl'):
            continue
        for fname, folder in texture_files(Fmdl(data)):
            m = FACE_FOLDER.search(folder)
            if m and (m.group(1) != str(pid) or not (texdir / (Path(fname).stem + '.ftex')).exists()):
                bad.append(f'{name}: {folder}{fname}')
    return sorted(set(bad))


def head_regions(P):
    """From the head's landmarks P (metres): region(points, favour) -> 0 cap (above the ears + 5.5 cm, or the fringe
    over the forehead), 1 sides, 2 back and low (more than 110 degrees round from the face, or 5 cm below the ear
    points beside or behind the neck, not over the cheek: the tails a front photo shows beside the neck). favour: the regions the asking donor owns; their borders
    move out by the overlap band (the cap line 2.5 cm down; the back 10 degrees forward and 2 cm up), so seams overlap
    and no scalp shows between donors. cell(points) -> scalp cell, 5-degree azimuth x elevation bins round the head's
    centre (72 x 36). The cap line is the split that worked in game (hansamu 30916)."""
    ear_y, ear_z = float(np.nanmean(P[[234, 454], 1])), float(np.nanmean(P[[234, 454], 2]))
    brow = float(np.nanmean(P[[105, 334], 1]))
    cx = float(0.5 * (P[105, 0] + P[334, 0]))
    half = 0.5 * abs(float(P[70, 0] - P[300, 0])) * 1.3
    centre = np.array([float(np.nanmean(P[[234, 454], 0])), ear_y, ear_z - 0.02])

    def angles(p):
        d = p - centre
        return np.degrees(np.arctan2(d[:, 0], d[:, 2])), np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])))

    def region(p, favour=()):
        cap_line = ear_y + 0.055 - (0.025 if 0 in favour else 0.0)
        az_lim, low_line = (100, ear_y - 0.03) if 2 in favour else (110, ear_y - 0.05)
        fringe = (p[:, 2] > ear_z + 0.03) & (p[:, 1] > brow - 0.02) & (np.abs(p[:, 0] - cx) < half)
        az = angles(p)[0]
        return np.where((p[:, 1] > cap_line) | fringe, 0,
                        np.where((np.abs(az) > az_lim) | ((p[:, 1] < low_line) & (np.abs(az) > 75)), 2, 1))

    def cell(p):
        az, el = angles(p)
        return (np.clip((az + 180) // 5, 0, 71) * 36 + np.clip((el + 90) // 5, 0, 35)).astype(np.int64)
    return region, cell


def hair_triangles(fm):
    """{mesh index: (live triangle mask, triangle centres, card id per triangle)} for every fox_hair mesh of fm."""
    out = {}
    for m in fm.meshes:
        if m['material'].startswith('fox_hair'):
            p, f = np.array(fm.positions(m), float), np.array(fm.faces(m), np.int64)
            out[m['index']] = (~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2])), p[f].mean(1), hair.card_ids(f, len(p)))
    return out


def choose_triangles(tris, owners, region, cell, n_cells=72 * 36):
    """tris[d]: donor d's hair_triangles; owners[r]: the donor of region r. Each donor keeps its triangles in the
    regions it owns (borders moved out by the overlap band), so cards are cut at the seams: Konami cards are rooted
    high and hang, and whole cards brought a second and third layer over the crown (hansamu: a spike on top). Then
    scalp cells whose region's owner had hair there but which nothing kept covers get the dropped triangles there
    back, the owner's first. A card cut to under FRAGMENT of itself is dropped whole: the tip of a lock whose top went
    to another donor floated on the cheek in game (hansamu 30916).
    -> ({mesh: keep mask} per donor, cells filled, cells still bare)."""
    owned = [{r for r, o in enumerate(owners) if o == d} for d in range(len(tris))]
    keep, usable = [], []   # usable: triangles of cards not cut to a fragment, the only ones the fill may bring back
    for d, t in enumerate(tris):
        keep.append({})
        usable.append({})
        for mi, (live, c, cid) in t.items():
            k = live & np.isin(region(c, owned[d]), sorted(owned[d]))
            n = cid.max() + 1
            share = np.bincount(cid, weights=k, minlength=n) / np.maximum(np.bincount(cid, weights=live, minlength=n), 1)
            usable[d][mi] = live & (share[cid] >= FRAGMENT)
            keep[d][mi] = k & usable[d][mi]
    cells = [{mi: cell(c) for mi, (_, c, _) in t.items()} for t in tris]
    votes = np.zeros((n_cells, 3), int)
    had = np.zeros((len(tris), n_cells), bool)
    for d, t in enumerate(tris):
        for mi, (live, c, _) in t.items():
            np.add.at(votes, (cells[d][mi][live], region(c[live])), 1)
            had[d, cells[d][mi][usable[d][mi]]] = True
    cell_owner = np.asarray(owners)[votes.argmax(1)]

    def bare():
        cov = np.zeros(n_cells, bool)
        for d, k in enumerate(keep):
            for mi, m in k.items():
                cov[cells[d][mi][m]] = True
        return ~cov & had[cell_owner, np.arange(n_cells)]
    holes = bare()
    n0 = int(holes.sum())
    for first in (True, False):
        for d, t in enumerate(tris):
            for mi in t:
                add = usable[d][mi] & holes[cells[d][mi]]
                keep[d][mi] |= add & (cell_owner[cells[d][mi]] == d) if first else add
            holes = bare()
    return keep, n0 - int(holes.sum()), int(holes.sum())


def keep_triangles(fm, keep):
    """Collapse the hair triangles of fm not in keep ({mesh: mask}); -> ids of the hair meshes with triangles left.
    Face counts stay (dropped triangles become degenerate)."""
    ids = []
    for mi, mask in keep.items():
        m = fm.meshes[mi]
        f = np.array(fm.faces(m), np.int64)
        f[~mask] = f[~mask][:, :1]
        fm.set_faces(m, f)
        if mask.any():
            ids.append(mi)
    return ids


def _lab_stats(im):
    """Alpha-weighted LAB mean and spread of a strand texture's opaque texels."""
    a = np.asarray(im.convert('RGBA'))
    on = a[..., 3] > 128
    lab = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)[on]
    return (lab.mean(0), lab.std(0) + 1e-3) if len(lab) > 500 else None


def match_colour(im, ref):
    """im's strand colour moved onto ref's (LAB mean, lightness spread), alpha untouched. -> RGBA image."""
    s, r = _lab_stats(im), _lab_stats(ref)
    a = np.asarray(im.convert('RGBA')).copy()
    if s is None or r is None:
        return Image.fromarray(a)
    lab = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = (lab - s[0]) * np.array([r[1][0] / s[1][0], 1.0, 1.0]) + r[0]
    a[..., :3] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return Image.fromarray(a)


def merge(roots, dst, pid, owners=(0, 1, 1)):
    """roots[0]'s face (its skin, head shells, scalp paint) with the hair cards of every root: owners[r] is the root
    of region r (cap, sides, back and low), the seams from choose_triangles. Transfer-material cards are drawn
    with the plain strand material, so none takes its colour from a face texture painted for another donor. Raises if
    any texture of the result would not load. -> summary dict."""
    roots, dst, pid = [Path(r) for r in roots], Path(dst), str(pid)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(roots[0], dst)
    with open(dst / f'prehair_{pid}.pkl', 'rb') as f:   # our own file: fit.py wrote it next to the face
        region, cell = head_regions(pickle.load(f)['P'])
    fa = dst / pid / '#Win' / 'face.fpk'
    raw = fa.read_bytes()
    fms = [Fmdl(fpk.files(raw)['hair_high.fmdl'])]
    fms += [Fmdl(fpk.files((r / pid / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl']) for r in roots[1:]]
    keep, filled, bare = choose_triangles([hair_triangles(fm) for fm in fms], list(owners), region, cell)
    ids = [keep_triangles(fm, k) for fm, k in zip(fms, keep)]
    plain = []
    for fm, i in zip(fms, ids):
        tr = [m['index'] for m in fm.meshes if m['index'] in i and 'transfer' in m['material']]
        plain.append(Fmdl(plain_hair_material(bytes(fm.data), tr)) if tr else fm)
    data = bytes(plain[0].data)
    si = [r / pid / 'sourceimages' / '#windx11' for r in roots]
    si_d = dst / pid / 'sourceimages' / '#windx11'
    ref = next((ftex.to_image((si[0] / (Path(m['textures']['Base_Tex_SRGB']).stem + '.ftex')).read_bytes())
                for m in plain[0].meshes if m['index'] in ids[0] and m['textures'].get('Base_Tex_SRGB')), None)
    renamed = {}
    for d in range(1, len(roots)):
        if not ids[d]:
            continue
        fm = plain[d]
        used = {n for m in fm.meshes if m['index'] in ids[d] for n in m['textures'].values()}
        # every texture of the kept cards in the player's own folder gets a new name; face_* stay the base's (same ID)
        rename = {n: PREFIX.format(d + 1) + n for n, folder in texture_files(fm)
                  if n in used and FACE_FOLDER.search(folder) and not n.startswith('face_')}
        data = append_meshes(data, bytes(fm.data), ids[d], rename)
        base_tex = {m['textures'].get('Base_Tex_SRGB') for m in fm.meshes if m['index'] in ids[d]}
        for old, new in rename.items():
            src = si[d] / (Path(old).stem + '.ftex')
            if not src.exists():
                continue   # reported by missing_textures below
            out = si_d / (Path(new).stem + '.ftex')
            if old in base_tex and ref is not None:
                raw_t = src.read_bytes()
                out.write_bytes(ftex.write_like(raw_t, match_colour(ftex.to_image(raw_t), ref), convert=True))
            else:
                shutil.copy(src, out)
        renamed.update(rename)
    fa.write_bytes(fpk.replace(raw, {'hair_high.fmdl': data}))
    bad = missing_textures(dst / pid, pid)
    if bad:
        raise RuntimeError('rakit: textures that would not load in game:\n  ' + '\n  '.join(bad))
    return {'triangles': [int(sum(m.sum() for m in k.values())) for k in keep], 'filled_cells': filled, 'bare_cells': bare,
            'renamed': renamed}


def _canon_hair(rgb):
    import hairmatch
    import landmarks
    A = hairmatch.to_canonical(landmarks.detect(rgb)) * 4
    return cv2.warpAffine(hairmatch.segment_hair(rgb).astype(np.float32), A, (hairmatch.W * 4, hairmatch.H * 4)) > 0.5


def zone_scores(photo_hair, render_hair):
    """Hair-mask IoU of photo vs render in the canonical frame, per zone seen from the front: cap (above the brows),
    sides (temples and beside the ears), neck (beside the neck, where mullet tails show); None where neither has
    hair. 'all' = the whole mask."""
    import hairmatch
    G, cx, brow = hairmatch.EYE_GAP * 4, hairmatch.EYE_MID[0] * 4, hairmatch.BROW_Y * 4
    yy, xx = np.mgrid[0:photo_hair.shape[0], 0:photo_hair.shape[1]]
    dx = np.abs(xx - cx)
    zones = {'cap': (yy < brow - 0.05 * G) & (dx < 1.6 * G),
             'sides': (yy >= brow - 0.6 * G) & (yy < brow + 1.6 * G) & (dx > 1.0 * G),
             'neck': (yy >= brow + 1.6 * G) & (dx > 0.6 * G)}
    out = {k: float((photo_hair & render_hair & z).sum() / ((photo_hair | render_hair) & z).sum())
           if ((photo_hair | render_hair) & z).sum() > 50 else None for k, z in zones.items()}
    out['all'] = float((photo_hair & render_hair).sum() / max((photo_hair | render_hair).sum(), 1))
    return out


def assemble(cands, rgb, pid, dst, margin=0.03):
    """Built candidates (face roots, same player ID) -> the hair assembled per region in dst, or None when the best
    single candidate (by whole silhouette) is not beaten by more than margin in any zone. cap <- zone cap, sides <-
    zone sides, back and low <- zone neck (else the sides donor: the photo shows no back). -> (merge summary or None,
    pick)."""
    import portrait
    ph = _canon_hair(rgb)
    sc = [zone_scores(ph, _canon_hair(np.ascontiguousarray(portrait.as_photo(str(Path(c) / str(pid)))))) for c in cands]
    single = max(range(len(cands)), key=lambda i: sc[i]['all'])

    def winner(zone, fallback):
        if all(s[zone] is None for s in sc):
            return fallback
        w = max(range(len(cands)), key=lambda i: sc[i][zone] or 0)
        return w if (sc[w][zone] or 0) > (sc[single][zone] or 0) + margin else fallback
    cap, sides = winner('cap', single), winner('sides', single)
    back = winner('neck', sides)
    pick = {'scores': sc, 'single': single, 'cap': cap, 'sides': sides, 'back': back}
    if cap == sides == back:
        return None, pick
    order = list(dict.fromkeys([cap, sides, back]))   # the cap's donor first: its face carries the hairline paint
    info = merge([cands[i] for i in order], dst, pid, owners=(order.index(cap), order.index(sides), order.index(back)))
    info['ears_tucked'] = tuck_ears(dst, pid, rgb)
    return info, pick


def tuck_ears(root, pid, rgb):
    """Locks hanging over the ears lifted and tucked behind them (fit.clear_exposed_ears) when the photo shows the
    ears: bare skin over half of both ear boxes. The app's own gate also wants under 16% hair there, which a mullet's
    hair behind the ears never meets (hansamu: 23-34% hair, 61-63% skin), so its ears stayed covered in game."""
    import fit
    import shape
    with open(Path(root) / f'prehair_{pid}.pkl', 'rb') as f:   # our own file: fit.py wrote it next to the face
        st = pickle.load(f)
    field, _ = shape.build_field(st['fit']['cache'], st['sliders'])
    Pf = st['P'] + field(np.nan_to_num(st['P']))
    before = (Path(root) / pid / '#Win' / 'face.fpk').read_bytes()
    fit.clear_exposed_ears(Path(root) / pid, rgb, st['fit'], Pf, max_hair=1.0, min_skin=0.5)
    return (Path(root) / pid / '#Win' / 'face.fpk').read_bytes() != before


if __name__ == '__main__':
    from glob import glob
    out, pid, photo = sys.argv[1:4]
    cands = [c for g in sys.argv[4:] for c in sorted(glob(g))]
    info, pick = assemble(cands, np.asarray(Image.open(photo).convert('RGB')), pid, out)
    print({k: v for k, v in pick.items() if k != 'scores'}, info)
