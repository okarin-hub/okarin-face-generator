"""In-game test: a built face gets its own eyeball meshes (as ~300 patch faces carry, e.g. library 101028) in place of
relying on the game's eyeballs, whose iris centre takes the player's eye colour from the game data. The donor's eye
meshes (bound to sk_head only) are moved so each sits with its front just behind the middle of the eye opening (the
build's fitted eyelid landmarks), and appended to face_high.fmdl; its eye textures are copied under new names, the colour
one with the iris tinted (texproj.recolor_eye). The face's face.fpk is kept as face.fpk.bak; --restore puts it back.

    .venv/Scripts/python.exe dev/eye_graft.py <built face folder> <donor face folder> [#RRGGBB] [amount %]
    .venv/Scripts/python.exe dev/eye_graft.py <built face folder> --restore
"""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fpk  # noqa: E402
import ftex  # noqa: E402
import texproj  # noqa: E402
from fmdl import Fmdl, append_meshes  # noqa: E402
from make_test import retarget  # noqa: E402


def eye_openings(face):
    """(right x<0, left x>0) middles of the eye openings of a built face: its fitted eyelid landmarks (fitcache next to
    the folder; the eyeOcclusion layer is collapsed to a point in some bases, 151931)."""
    import facediff
    import shape
    c = np.load(face.parent / f'fitcache_{face.name}.npz', allow_pickle=True)
    field, _ = shape.build_field({k: c[k] for k in c.files}, json.loads(str(c['sliders']) or '{}'))
    P = c['P'] + field(c['P'])
    out = {}
    for idx in facediff.EYE_CONTOURS:
        pts = P[idx]
        pts = pts[~np.isnan(pts[:, 0])]
        out['R' if pts[:, 0].mean() < 0 else 'L'] = pts.mean(0)
    return out['R'], out['L']


def pupils(fm, picks, colour_tex):
    """(right, left) 3D point of each eyeball mesh where its texture's pupil is (the darkest 2% of the colour
    texture; nearest vertex by UV). Not the front-most point: in 101028 the pupils sit 4.3 mm outward of it, and
    lining up the fronts made the eyes look outward."""
    L = np.asarray(ftex.to_image(colour_tex).convert('L')).astype(np.float32)
    ys, xs = np.nonzero(L <= np.percentile(L, 2))
    pu = np.array([xs.mean() / L.shape[1], ys.mean() / L.shape[0]])
    pts, uvs = [], []
    for m in fm.meshes:
        if m['index'] in picks:
            pts.append(np.array(fm.positions(m)))
            uvs.append(np.array(fm.uvs(m)) % 1)
    p, uv = np.vstack(pts), np.vstack(uvs)
    out = []
    for side in (p[:, 0] < 0, p[:, 0] > 0):
        k = np.argmin(np.linalg.norm(uv[side] - pu, axis=1))
        out.append(p[side][k])
    return out


HIDE = 0.06  # m
FRONT = 0.004  # m, pupil in front of the mean of the lid contour


def eye_meshes(fm):
    """Indices of the donor's own eyeball meshes: a colour texture named eye*, not lashes / occlusion / face."""
    out = []
    for m in fm.meshes:
        t = Path(m['textures'].get('Base_Tex_SRGB', '')).stem.lower()
        if 'eye' in t and not any(w in t for w in ('lash', 'occlusion', 'sclera')) and not m['material'].startswith('fox_'):
            out.append(m['index'])
    return out


def main():
    face = Path(sys.argv[1])
    fpk_path = face / '#Win' / 'face.fpk'
    bak = fpk_path.with_suffix('.fpk.bak')
    if sys.argv[2] == '--restore':
        shutil.copyfile(bak, fpk_path)
        print('restored', fpk_path)
        return
    donor = Path(sys.argv[2])
    rgb = int(sys.argv[3].lstrip('#'), 16) if len(sys.argv) > 3 else None
    amount = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    if not bak.exists():
        shutil.copyfile(fpk_path, bak)
    files = fpk.files(bak.read_bytes())
    target = Fmdl(files['face_high.fmdl'])
    dfiles = fpk.files((donor / '#Win' / 'face.fpk').read_bytes())
    d = Fmdl(dfiles['face_high.fmdl'])
    picks = eye_meshes(d)
    assert picks, f'{donor.name} has no eyeball mesh of its own'
    # each pupil where the game's own eyeball surface is: the eyeOcclusion layer lies on it 4.1-5.7 mm in front of the
    # mean of the lid contour (7 eyes of 4 builds); 2 mm behind the contour left the eyes sunk, seen from the side
    to = [o + [0, 0, FRONT] for o in eye_openings(face)]
    colour = next(m['textures']['Base_Tex_SRGB'] for m in d.meshes if m['index'] in picks)
    frm = pupils(d, picks, (donor / 'sourceimages' / '#windx11' / (Path(colour).stem + '.ftex')).read_bytes())
    for m in d.meshes:
        if m['index'] in picks:
            p = np.array(d.positions(m))
            right = p[:, 0] < 0
            p[right] += to[0] - frm[0]
            p[~right] += to[1] - frm[1]
            d.set_positions(m, [tuple(q) for q in p])
    src = donor / 'sourceimages' / '#windx11'
    dst = face / 'sourceimages' / '#windx11'
    rename = {}
    for m in d.meshes:
        if m['index'] not in picks:
            continue
        for role, name in m['textures'].items():
            f = src / (Path(name).stem + '.ftex')
            if f.exists() and name not in rename:
                rename[name] = 'own_' + name
                data = f.read_bytes()
                if role == 'Base_Tex_SRGB' and rgb is not None and amount:   # the iris in the chosen colour
                    img = np.asarray(ftex.to_image(data).convert('RGBA'))
                    o = {**texproj.DEFAULTS, 'eye_color': rgb, 'eye_amount': amount}
                    data = ftex.write_like(data, Image.fromarray(texproj.recolor_eye(img, o)), convert=True)
                (dst / ('own_' + f.name)).write_bytes(data)
    out = Fmdl(append_meshes(bytes(target.data), bytes(d.data), picks, rename))
    retarget(out, face.name)
    new = {'face_high.fmdl': bytes(out.data)}
    if 'face_diff.bin' in files:  # the game's own eyeballs pushed 6 cm into the head, as patch faces do (101028: -60
        import facediff          # mm, 101065: -89 mm): left in place they covered the new ones
        new['face_diff.bin'] = facediff.move_eyes(files['face_diff.bin'], [0, 0, -HIDE], [0, 0, -HIDE])
    fpk_path.write_bytes(fpk.replace(bak.read_bytes(), new))
    print(f'{len(picks)} eyeball meshes from {donor.name} into {fpk_path}; textures {sorted(rename.values())}')
    print('shift right / left mm', ((to[0] - frm[0]) * 1000).round(1), ((to[1] - frm[1]) * 1000).round(1))


if __name__ == '__main__':
    main()
