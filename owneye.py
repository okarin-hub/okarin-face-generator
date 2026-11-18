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
# the pupil 1 mm above the lid contour's mean: there the iris sat on the lower lid with white above it (up to 1.4 mm,
# 3 builds, straight on) and looked down in game, whose menu camera is a little above the eyes
UP = 0.001       # m
HIDE = 0.06      # m the game's eyeballs go into the head (patch faces: 101028 60 mm, 101065 89 mm)
PREFERRED = '101028'   # the donor checked in game
CACHE = 'own_eye_donor.json'
# the donor's lid opening is ~2.34 x its eyeball's half width (101028: eyeOcclusion 29-31 mm + 2.5 mm to the lid
# contour, eyeball 27.6 mm wide). A base with a narrower opening (142547: 26 mm) got the full-size eyeball through its
# lids (bulging, in game and in the 3D view)
OPEN_PER_R = 2.34
MIN_SCALE = 0.7
CLEAR = 0.0012   # m the eyeball stays behind the skin around the opening (the donor: 1.4-3.7 mm; at 0.5 mm the 3D
                 # view, which draws alpha layers 1 mm through the skin, still showed the iris below the lower lid)
MAX_BACK = 0.004 # m it may go back for that (further looks sunk from the side)


CELL = 0.0005    # m, z-buffer cell of the eyeball's front surface


def _samples(fm, meshes):
    """Points over the triangles of these meshes (vertices only miss the middles of large triangles)."""
    bary = np.array([(a, b, 6 - a - b) for a in range(7) for b in range(7 - a)], float) / 6
    return np.vstack([np.einsum('kj,fjd->fkd', bary, np.array(fm.positions(m))[np.array(fm.faces(m))]).reshape(-1, 3)
                      for m in meshes])


def _poke(skin, eye, lid):
    """How far (m) the eyeball surface (points eye) stands in front of the skin around the opening (outside the lid
    contour lid, xy); the skin inside the opening is the socket, behind the eyeball anyway."""
    import cv2
    lo = eye[:, :2].min(0)
    ij = ((eye[:, :2] - lo) / CELL).astype(int)
    front = np.full(ij.max(0) + 1, -np.inf)
    np.maximum.at(front, (ij[:, 0], ij[:, 1]), eye[:, 2])
    k = ((skin[:, :2] - lo) / CELL).astype(int)
    near = np.all((k >= 0) & (k < front.shape), axis=1)
    skin, k = skin[near], k[near]
    hull = cv2.convexHull((lid[:, :2] * 1e5).astype(np.float32))
    out = np.array([cv2.pointPolygonTest(hull, (float(x * 1e5), float(y * 1e5)), True) < -50 for x, y in skin[:, :2]],
                   bool)
    pen = front[k[out, 0], k[out, 1]] - skin[out, 2]
    pen = pen[np.isfinite(pen)]
    return float(pen.max()) if len(pen) else 0.0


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


def graft(face_dir, lids, rgb, amount, lib):
    """Own eyeballs into the built face folder (face.fpk rewritten, own_* textures added). lids: (right, left) each
    eye's fitted lid contour points (m, the built head's frame): the pupil goes FRONT in front of its mean and UP above,
    the eyeball is sized to its width and set back as far as needed to stay behind the lids. rgb / amount: iris colour (texproj
    eye_color / eye_amount; amount 0 keeps the donor's). -> donor folder name, or None when the library has no donor."""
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
    lids = [np.asarray(q, float) for q in lids]
    to = [q.mean(0) + [0, UP, FRONT] for q in lids]
    tgt = Fmdl(files['face_high.fmdl'])
    skin = _samples(tgt, [m for m in tgt.meshes if m['material'].startswith('fox_skin')])
    eye = _samples(d, [m for m in d.meshes if m['index'] in picks])
    move = []   # per side: (scale about the pupil, pupil target)
    for i, side in enumerate((eye[:, 0] < 0, eye[:, 0] > 0)):
        r = np.ptp(eye[side][:, 0]) / 2    # the eyeball's half width
        s = float(np.clip(np.ptp(lids[i][:, 0]) / (OPEN_PER_R * r), MIN_SCALE, 1.0))
        back = min(max(_poke(skin, to[i] + (eye[side] - frm[i]) * s, lids[i]) + CLEAR, 0.0), MAX_BACK)
        move.append((s, to[i] - [0, 0, back]))
        print(f'own eye {"RL"[i]}: scale {s:.2f}, back {back * 1000:.1f} mm')
    for m in d.meshes:
        if m['index'] in picks:
            p = np.array(d.positions(m))
            for i, side in enumerate((p[:, 0] < 0, p[:, 0] >= 0)):
                s, t = move[i]
                p[side] = t + (p[side] - frm[i]) * s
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
