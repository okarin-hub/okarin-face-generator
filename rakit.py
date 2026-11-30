"""Rakit rambut (hair assembly): one hair from the cards of two faces built for the same player ID, e.g. the top and
fringe of one Konami donor with the sides and back of another, for styles the library lacks (a blunt-fringe mullet).

Stage 2 of the hair plan, the safe foundation:
- B's card textures get names no donor uses (PREFIX), so they never land on A's own files. The prototype renamed
  only `hair_parts*`; a donor with its own `hair2_parts` / `hair3_parts` then pointed at files the face did not have,
  and its cards showed grey in game (Betinho 30908). The app's renderer skips missing textures, so it never showed.
- every texture the result's models point at is checked (`missing_textures`), and merge raises if one would not load.
- B's strand colour is moved onto A's (alpha-weighted LAB mean / spread), so the two halves match.

usage: python rakit.py <A face root> <B face root> <out root> <player id>
       (face roots as fit.py writes them: <root>/<id>/#Win/face.fpk and <root>/prehair_<id>.pkl)"""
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

PREFIX = 'rakit2_'   # no texture of the 12,956 Garuda donor faces starts with it, so B never clashes with A
FACE_FOLDER = re.compile(r'/face/real/(\d+)/sourceimages/')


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


def front_back_rules(P):
    """Card-centroid rules from the head's landmarks P (metres): A keeps the cap (above the ears + the fringe),
    B the sides, back and nape, with a 2.5 cm overlap band so no scalp shows at the seam. The split that worked
    in game (hansamu yama 30916); coverage-based seams are stage 3."""
    ear_y, ear_z = float(np.nanmean(P[[234, 454], 1])), float(np.nanmean(P[[234, 454], 2]))
    brow = float(np.nanmean(P[[105, 334], 1]))
    cx = float(0.5 * (P[105, 0] + P[334, 0]))
    half = 0.5 * abs(float(P[70, 0] - P[300, 0])) * 1.3

    def fringe(c):
        return (c[:, 2] > ear_z + 0.03) & (c[:, 1] > brow - 0.02) & (np.abs(c[:, 0] - cx) < half)
    return (lambda c: (c[:, 1] > ear_y + 0.055) | fringe(c),
            lambda c: (c[:, 1] < ear_y + 0.080) & ~fringe(c))


def keep_cards(fm, rule):
    """Collapse every hair card (connected piece of a fox_hair mesh) whose centroid fails rule; -> ids of the
    hair meshes that keep at least one card. Face counts stay (dropped triangles become degenerate)."""
    ids = []
    for m in fm.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        p, f = np.array(fm.positions(m), float), np.array(fm.faces(m), np.int64)
        live = ~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]))
        cid = hair.card_ids(f, len(p))
        drop = np.zeros(len(f), bool)
        for c in np.unique(cid):
            sel = (cid == c) & live
            if sel.any() and not bool(rule(p[np.unique(f[sel])].mean(0, keepdims=True))[0]):
                drop |= cid == c
        f[drop] = f[drop][:, :1]
        fm.set_faces(m, f)
        if (~drop & live).any():
            ids.append(m['index'])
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


def merge(a_root, b_root, dst, pid, rules=None):
    """A's face with B's hair cards added: A keeps rules[0]'s cards, B gives rules[1]'s (default front_back_rules).
    Both transfer-material card sets are drawn with the plain strand material, so neither takes its colour from a
    face texture painted for the other donor. Raises if any texture of the result would not load."""
    a_root, b_root, dst, pid = Path(a_root), Path(b_root), Path(dst), str(pid)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(a_root, dst)
    if rules is None:
        with open(dst / f'prehair_{pid}.pkl', 'rb') as f:   # our own file: fit.py wrote it next to the face
            rules = front_back_rules(pickle.load(f)['P'])
    fa, fb = dst / pid / '#Win' / 'face.fpk', b_root / pid / '#Win' / 'face.fpk'
    raw = fa.read_bytes()
    hm_a, hm_b = Fmdl(fpk.files(raw)['hair_high.fmdl']), Fmdl(fpk.files(fb.read_bytes())['hair_high.fmdl'])
    ids_a, ids_b = keep_cards(hm_a, rules[0]), keep_cards(hm_b, rules[1])
    tr_a = [m['index'] for m in hm_a.meshes if m['index'] in ids_a and 'transfer' in m['material']]
    tr_b = [m['index'] for m in hm_b.meshes if m['index'] in ids_b and 'transfer' in m['material']]
    da = plain_hair_material(bytes(hm_a.data), tr_a) if tr_a else bytes(hm_a.data)
    hm_b = Fmdl(plain_hair_material(bytes(hm_b.data), tr_b)) if tr_b else hm_b
    # every texture of B's kept cards in the player's own folder gets a new name; face_* stay A's (same ID)
    own = {n for m in hm_b.meshes if m['index'] in ids_b for n in m['textures'].values()}
    own = {n for n, folder in texture_files(hm_b) if n in own and FACE_FOLDER.search(folder) and not n.startswith('face_')}
    rename = {n: PREFIX + n for n in own}
    fa.write_bytes(fpk.replace(raw, {'hair_high.fmdl': append_meshes(da, bytes(hm_b.data), ids_b, rename)}))
    si_a, si_b, si_d = (r / pid / 'sourceimages' / '#windx11' for r in (a_root, b_root, dst))
    ref = next((ftex.to_image((si_a / (Path(m['textures']['Base_Tex_SRGB']).stem + '.ftex')).read_bytes())
                for m in hm_a.meshes if m['index'] in ids_a and m['textures'].get('Base_Tex_SRGB')), None)
    base_b = {m['textures'].get('Base_Tex_SRGB') for m in hm_b.meshes if m['index'] in ids_b}
    for old, new in rename.items():
        src = si_b / (Path(old).stem + '.ftex')
        if not src.exists():
            continue   # reported by missing_textures below
        out = si_d / (Path(new).stem + '.ftex')
        if old in base_b and ref is not None:
            raw_b = src.read_bytes()
            out.write_bytes(ftex.write_like(raw_b, match_colour(ftex.to_image(raw_b), ref), convert=True))
        else:
            shutil.copy(src, out)
    bad = missing_textures(dst / pid, pid)
    if bad:
        raise RuntimeError('rakit: textures that would not load in game:\n  ' + '\n  '.join(bad))
    return {'a_meshes': ids_a, 'b_meshes': ids_b, 'renamed': rename}


if __name__ == '__main__':
    print(merge(*sys.argv[1:5]))
