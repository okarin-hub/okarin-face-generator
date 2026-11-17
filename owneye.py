"""Own eyeballs (tab 03 "Bola mata sendiri"): the face carries eyeball meshes of its own, as ~300 patch faces do, in
place of the game's eyeballs, whose iris centre takes the player's eye colour from the game data (so only the rim of
an iris colour showed). A library face with eyes of its own lends its eyeball meshes (bound to sk_head: they look
straight ahead, they do not move with the game's eye animation); each pupil is put where the game's own eyeball
surface would be, the game's eyeballs are pushed into the head, the eye textures copied as own_*, the iris tinted.
Checked in game on 60447 (donor 101028): full colour, pupils centred, the side view like a Konami face.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import fpk
import ftex
import texproj
from fmdl import Fmdl, append_meshes

# the eyeOcclusion layer lies on the game's eyeball 4.1-5.7 mm in front of the mean of the lid contour (7 eyes of 4
# builds); 2 mm behind it left the eyes sunk, seen from the side
FRONT = 0.004    # m
HIDE = 0.06      # m the game's eyeballs go into the head (patch faces: 101028 60 mm, 101065 89 mm)
PREFERRED = '101028'   # the donor checked in game
CACHE = 'own_eye_donor.json'


def eye_meshes(fm):
    """Indices of a face's own eyeball meshes: a colour texture named eye*, not lashes / occlusion / sclera."""
    out = []
    for m in fm.meshes:
        t = Path(m['textures'].get('Base_Tex_SRGB', '')).stem.lower()
        if 'eye' in t and not any(w in t for w in ('lash', 'occlusion', 'sclera')) and not m['material'].startswith('fox_'):
            out.append(m['index'])
    return out


def _usable(face_dir):
    """A donor: eyeball meshes on both sides and a readable colour texture."""
    try:
        fm = Fmdl(fpk.files((Path(face_dir) / '#Win' / 'face.fpk').read_bytes())['face_high.fmdl'])
        picks = eye_meshes(fm)
        if not picks:
            return False
        p = np.vstack([np.array(fm.positions(m)) for m in fm.meshes if m['index'] in picks])
        colour = next(m['textures']['Base_Tex_SRGB'] for m in fm.meshes if m['index'] in picks)
        ftex.to_image((Path(face_dir) / 'sourceimages' / '#windx11' / (Path(colour).stem + '.ftex')).read_bytes())
        return (p[:, 0] < 0).sum() >= 8 and (p[:, 0] > 0).sum() >= 8
    except (KeyError, ValueError, OSError, StopIteration):
        return False


def donor(lib):
    """Folder of a library face with usable eyes of its own (101028 first), cached in <lib>/own_eye_donor.json."""
    import library
    f = Path(lib) / CACHE
    try:
        cached = json.loads(f.read_text()).get('donor') if f.exists() else None
    except ValueError:
        cached = None
    if cached and _usable(cached):
        return cached
    recs = sorted(library.load(lib), key=lambda r: (r['id'] != PREFERRED, r['id']))
    for r in recs:
        raw = None
        try:
            raw = (Path(r['path']) / '#Win' / 'face.fpk').read_bytes()
        except OSError:
            continue
        if b'eye' in raw.replace(b'eye_occlusion', b'').replace(b'eyelash', b'') and _usable(r['path']):
            f.write_text(json.dumps({'donor': r['path']}))
            return r['path']
    return None


def pupils(fm, picks, colour_tex):
    """(right x<0, left x>0) 3D point of each eyeball mesh where its texture's pupil is (darkest 2% of the colour
    texture, nearest vertex by UV). Not the front-most point: 101028's pupils sit 4.3 mm outward of it (squint)."""
    L = np.asarray(ftex.to_image(colour_tex).convert('L')).astype(np.float32)
    ys, xs = np.nonzero(L <= np.percentile(L, 2))
    pu = np.array([xs.mean() / L.shape[1], ys.mean() / L.shape[0]])
    p = np.vstack([np.array(fm.positions(m)) for m in fm.meshes if m['index'] in picks])
    uv = np.vstack([np.array(fm.uvs(m)) % 1 for m in fm.meshes if m['index'] in picks])
    out = []
    for side in (p[:, 0] < 0, p[:, 0] > 0):
        out.append(p[side][np.argmin(np.linalg.norm(uv[side] - pu, axis=1))])
    return out


def graft(face_dir, openings, rgb, amount, lib):
    """Own eyeballs into the built face folder (face.fpk rewritten, own_* textures added). openings: (right, left)
    mean of each eye's fitted lid contour (m, the built head's frame). rgb / amount: iris colour (texproj eye_color /
    eye_amount; amount 0 keeps the donor's). -> donor folder name, or None when the library has no donor."""
    from make_test import retarget
    src_dir = donor(lib)
    if src_dir is None:
        print('own eyes: no library face with eyes of its own')
        return None
    face_dir, src_dir = Path(face_dir), Path(src_dir)
    fpk_path = face_dir / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    d = Fmdl(fpk.files((src_dir / '#Win' / 'face.fpk').read_bytes())['face_high.fmdl'])
    picks = eye_meshes(d)
    src = src_dir / 'sourceimages' / '#windx11'
    colour = next(m['textures']['Base_Tex_SRGB'] for m in d.meshes if m['index'] in picks)
    frm = pupils(d, picks, (src / (Path(colour).stem + '.ftex')).read_bytes())
    to = [np.asarray(o, float) + [0, 0, FRONT] for o in openings]
    for m in d.meshes:
        if m['index'] in picks:
            p = np.array(d.positions(m))
            right = p[:, 0] < 0
            p[right] += to[0] - frm[0]
            p[~right] += to[1] - frm[1]
            d.set_positions(m, [tuple(q) for q in p])
    dst = face_dir / 'sourceimages' / '#windx11'
    rename = {}
    for m in d.meshes:
        if m['index'] not in picks:
            continue
        for role, name in m['textures'].items():
            f = src / (Path(name).stem + '.ftex')
            if f.exists() and name not in rename:
                rename[name] = 'own_' + name
                data = f.read_bytes()
                if role == 'Base_Tex_SRGB' and amount:   # the iris in the chosen colour
                    img = np.asarray(ftex.to_image(data).convert('RGBA'))
                    o = {**texproj.DEFAULTS, 'eye_color': rgb, 'eye_amount': amount}
                    data = ftex.write_like(data, Image.fromarray(texproj.recolor_eye(img, o)), convert=True)
                (dst / ('own_' + f.name)).write_bytes(data)
    out = Fmdl(append_meshes(files['face_high.fmdl'], bytes(d.data), picks, rename))
    retarget(out, face_dir.name)
    new = {'face_high.fmdl': bytes(out.data)}
    if 'face_diff.bin' in files:
        import facediff
        new['face_diff.bin'] = facediff.move_eyes(files['face_diff.bin'], [0, 0, -HIDE], [0, 0, -HIDE])
    fpk_path.write_bytes(fpk.replace(raw, new))
    print(f'own eyes from {src_dir.name}: {len(picks)} meshes, iris #{rgb:06x} {amount}%')
    return src_dir.name
