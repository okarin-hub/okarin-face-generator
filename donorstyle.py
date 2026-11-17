"""Donor categories for the manual picker: hair length / type and 3D beard kind per library face.

Idea after plople_'s community extension. Length from the 3D strands beside the head (not the nape, where a short
cut's hairline sits low too): how far above the chin the lowest of them ends - long hair hanging at the sides, pulled
back or loose, reaches the chin, a short cut stays at the ears (from 21 donors of the test set: long 0.05 m or less
above the chin, medium 0.067-0.075, short 0.085 or more); behind the ears a ponytail / bun counts as long too
(lowest strand there 0.005-0.043 m above the chin; a short or medium cut's nape 0.054 or more); without strand
cards, the silhouette of the hair index;
buzz = the visible strands (texture alpha; beard cards excluded) lie within 8 mm of the scalp (the skin meshes of
face_high and hair_high: the face mesh alone stops below the crown); no strand cards = bald or a painted buzz cut.
Checked on 13 donors seen in renders: 10 right (two medium cuts that only just cover the ears read short). Strand
type (braids / curls) comes from hairmatch.strand_straightness. The 3D beard kind from the beard cards' extent.
Estimates: the picker lets you correct one, kept in <lib>/donor_style_overrides.json.

Cache: <lib>/donor_style.json {norm path: {'hair', 'curly', 'beard', 'stamp'}} (stamp = face.fpk size + mtime).
usage: python donorstyle.py build <library dir> [workers]
"""
import base64
import json
import os
import sys
from pathlib import Path
import numpy as np

CACHE, OVERRIDES = 'donor_style.json', 'donor_style_overrides.json'
VERSION = 7  # 7: braids / cornrows count as curly (hairmatch.CURLY_DONOR 0.6). 6: a ponytail / bun is long too (152749 read short). 5: length from the side strands for all donors (4 measured bearded ones in front of the ears only:
#                long hair hanging behind the ears read short, e.g. 118178)
LONG_ABOVE_CHIN, MEDIUM_ABOVE_CHIN = 0.06, 0.08  # m: the lowest side strand ends this close above the chin
TIED_ABOVE_CHIN = 0.045  # m: the lowest strand behind the ears (a ponytail / bun)
HAIR = ('bald', 'buzz', 'short', 'medium', 'long')
BEARD = ('none', 'moustache', 'goatee', 'short', 'full', 'long')


def classify(rec, hair_row):
    import cv2
    import base
    import fpk
    import ftex
    import hair
    import raster
    from fit import back_project
    from fmdl import Fmdl
    folder = Path(rec['path'])
    hm = Fmdl(fpk.files((folder / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    b = base.load(folder)
    lm = np.frombuffer(base64.b64decode(rec['lm']), np.float16).reshape(468, 3).astype(float)
    r = raster.render(b['verts'], b['uvs'], b['tris'], b['tex'], size=256, fast=True)
    P = back_project(r, lm * (256 / 768), b['verts'], b['tris'])     # landmarks were found on 768 px renders
    skin = b['verts']
    import hairshape
    scalp = np.vstack([skin] + [np.array(hm.positions(m)) for m in hm.meshes if m['material'].startswith('fox_skin_mat')
                                and not hairshape.skin_hair(m['material'], m['textures'].get('Base_Tex_SRGB', ''))])
    strands, beard_pts, moustache_pts = [], [], []
    for m in hm.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        pts = np.array(hm.positions(m))
        tri = np.array(hm.faces(m), int)
        if not len(tri):
            continue
        kind = hair.beard_faces(pts, tri, skin, P)
        if (kind == hair.BEARD).any():
            beard_pts.append(pts[np.unique(tri[kind == hair.BEARD])])
        if (kind == hair.MOUSTACHE).any():
            moustache_pts.append(pts[np.unique(tri[kind == hair.MOUSTACHE])])
        faces = tri[kind == 0]
        tex = folder / 'sourceimages' / '#windx11' / (Path(m['textures'].get('Base_Tex_SRGB', '')).stem + '.ftex')
        if not len(faces) or not tex.exists():
            continue
        alpha = np.asarray(ftex.to_image(tex.read_bytes()).convert('RGBA'))[..., 3]
        uv = np.asarray(hm.uvs(m))
        wts = np.array([[1 / 3, 1 / 3, 1 / 3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
        suv = np.einsum('sk,nkd->nsd', wts, uv[faces]).reshape(-1, 2)
        x = np.clip((suv[:, 0] % 1 * alpha.shape[1]).astype(int), 0, alpha.shape[1] - 1)
        y = np.clip((suv[:, 1] % 1 * alpha.shape[0]).astype(int), 0, alpha.shape[0] - 1)
        seen = alpha[y, x] > 96
        if seen.any():
            strands.append(np.einsum('sk,nkd->nsd', wts, pts[faces]).reshape(-1, 3)[seen])
    join = lambda a: np.concatenate(a) if a else np.empty((0, 3))  # noqa: E731
    hp, bp, mp = join(strands), join(beard_pts), join(moustache_pts)
    chin = float(P[152, 1])
    mask = np.unpackbits(np.frombuffer(base64.b64decode(hair_row['mask']), np.uint8))[:128 * 96].reshape(128, 96) \
        if hair_row and 'mask' in hair_row else np.zeros((128, 96), np.uint8)
    if len(hp) >= 30:
        sub = hp[::max(1, len(hp) // 6000)]
        near = np.full(len(sub), np.inf)
        for a in range(0, len(scalp), 2000):   # distance of each strand point to the scalp
            near = np.minimum(near, ((sub[:, None, :] - scalp[None, a:a + 2000]) ** 2).sum(-1).min(1))
        thick = float(np.sqrt(np.percentile(near, 90)))
        # beside the head (beard cards already left out): wider than 0.8 x half the tragus distance from the middle
        side = hp[np.abs(hp[:, 0] - float(P[1, 0])) > 0.4 * abs(float(P[234, 0] - P[454, 0]))]
        above = float(np.percentile(side[:, 1], 2)) - chin if len(side) >= 12 else 9.0
        back = hp[hp[:, 2] < float(P[234, 2] + P[454, 2]) / 2 - 0.03]
        tied = len(back) >= 12 and float(np.percentile(back[:, 1], 2)) - chin < TIED_ABOVE_CHIN
        length = 'long' if above < LONG_ABOVE_CHIN or tied else ('medium' if above < MEDIUM_ABOVE_CHIN else
                                                         ('buzz' if thick < 0.008 else 'short'))
    else:  # no strand cards: painted scalp only
        length = 'bald' if mask[:45].sum() < 250 else 'buzz'
    if not len(bp):
        beard = 'moustache' if len(mp) else 'none'
    else:
        below = chin - float(bp[:, 1].min())
        wide = float(np.ptp(bp[:, 0]))
        mouth = abs(float(P[61, 0] - P[291, 0]))
        beard = 'long' if below > 0.02 else ('goatee' if wide < mouth * 1.1 else
                                              ('full' if float(np.ptp(bp[:, 1])) > 0.035 else 'short'))
    return {'hair': length, 'beard': beard}


def _job(args):
    rec, hair_row, stamp = args
    import hairmatch
    out = {'stamp': stamp, 'v': VERSION}
    try:
        out.update(classify(rec, hair_row))
        st = hairmatch.strand_straightness(rec['path'], {})
        out['curly'] = bool(st is not None and st < hairmatch.CURLY_DONOR)
    except Exception as e:  # unreadable face: left unclassified
        out['error'] = str(e)[:120]
    return rec['path'], out


def build(lib, workers=None):
    import library
    import hairmatch
    from concurrent.futures import ProcessPoolExecutor
    lib = Path(lib)
    cache = load(lib)
    tpl = hairmatch.template_paths(str(lib))
    hair_rows = {library.norm(r['path']): r for r in library._read(lib / 'hair_index.jsonl')}
    jobs = []
    for rec in library.load(str(lib)):
        key = library.norm(rec['path'])
        if tpl is not None and key not in tpl:
            continue
        f = Path(rec['path']) / '#Win' / 'face.fpk'
        try:
            stamp = [f.stat().st_size, f.stat().st_mtime_ns]
        except OSError:
            continue
        old = cache.get(key, {})
        if old.get('stamp') != stamp or old.get('v') != VERSION:
            jobs.append((rec, hair_rows.get(key), stamp))
    print(f'donor categories: {len(jobs)} to analyse, {len(cache)} cached', flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for path, out in pool.map(_job, jobs, chunksize=8):
            cache[library.norm(path)] = out
            done += 1
            if done % 100 == 0:
                save(lib, cache)
                print(f'donor categories {done}/{len(jobs)}', flush=True)
    save(lib, cache)
    counts = {}
    for v in cache.values():
        counts[v.get('hair', '?')] = counts.get(v.get('hair', '?'), 0) + 1
    print('donor categories done:', counts, flush=True)


def load(lib):
    f = Path(lib) / CACHE
    return json.loads(f.read_text()) if f.exists() else {}


def save(lib, data):
    f = Path(lib) / CACHE
    tmp = f.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    os.replace(tmp, f)


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == 'build':
    build(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
