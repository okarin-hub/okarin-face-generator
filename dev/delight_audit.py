"""Delighting with a known answer: a library base rendered under a known, one-sided light plays the photo; it is projected
back onto the same base (texproj.project, with the pulls toward the base's own colours off) and the resulting skin
compared with the base's true texture: how much of the light is left in it (relative lightness error over the bare
skin the photo covered), for the delighting settings below.

usage: .venv/Scripts/python.exe dev/delight_audit.py [bases, default 6]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import base  # noqa: E402
import fit  # noqa: E402
import library  # noqa: E402
import raster  # noqa: E402
import texproj  # noqa: E402

LIGHTS = [np.array([-0.6, 0.4, 0.7]), np.array([0.7, 0.1, 0.7]), np.array([0.0, 0.8, 0.6])]   # left, right, top
AMB, DIFF = 0.35, 0.65
CONFIGS = {'tanpa': {'delight': 0, 'delight3d': 0}, 'lama (51%)': {'delight': 51, 'delight3d': 0},
           '3D 100%': {'delight': 0, 'delight3d': 100}, '3D 100% + lama': {'delight': 51, 'delight3d': 100},
           '3D 60% + lama': {'delight': 51, 'delight3d': 60}}
OFF = {'skin_match': 0, 'base_color': 0, 'seam': 0}


def lit_photo(b, light):
    """The base's render with its fixed shading swapped for `light` (raster.render: 0.55 + 0.45 n.l)."""
    r = raster.render(b['verts'], b['uvs'], b['tris'], b['tex'], eyes=fit.eyes_for(b))
    n = raster.tri_normals(b['verts'], b['tris'])
    l0 = np.array([0.3, 0.4, 1.0]) / np.linalg.norm([0.3, 0.4, 1.0])
    l1 = light / np.linalg.norm(light)
    img = r['img'].astype(np.float32)
    ys, xs = np.nonzero(r['tri_id'] >= 0)
    t = r['tri_id'][ys, xs]
    old = 0.55 + 0.45 * np.clip(n[t] @ l0, 0, None)
    new = AMB + DIFF * np.clip(n[t] @ l1, 0, None)
    img[ys, xs] *= (new / old)[:, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def error(tex, truth, region):
    """Mean relative lightness error over region, each texture scaled to the same mean there."""
    a, b = tex[..., :3].astype(np.float32).mean(-1), truth[..., :3].astype(np.float32).mean(-1)
    a, b = a / a[region].mean(), b / b[region].mean()
    return 100 * np.abs(a - b)[region].mean()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    recs = library.load('library')
    rng = np.random.default_rng(3)
    res = {k: [] for k in CONFIGS}
    done = 0
    for i in rng.permutation(len(recs)):
        if done >= n:
            break
        try:
            b = base.load(recs[i]['path'])
            light = LIGHTS[done % len(LIGHTS)]
            photo = lit_photo(b, light)
            f = fit.solve(b, photo, None, (), depth=0, face_model=0)
        except (ValueError, AssertionError, OSError, KeyError) as e:
            print('skip', e)
            continue
        v = b['verts'] + f['field'](b['verts'])
        feats = f['P'][texproj.FEATURES] + f['field'](np.nan_to_num(f['P'][texproj.FEATURES]))
        row = {}
        for name, opts in CONFIGS.items():
            tex, cover, bare = texproj.project(v, b['uvs'], b['tris'], b['tex'], f['photos'], {**OFF, **opts}, feats)
            region = (cover > 0.9) & (bare > 0.5)
            row[name] = error(tex, b['tex'], region)
        done += 1
        for k, e in row.items():
            res[k].append(e)
        print(f"{done:2d} base {recs[i]['id']} light {light}: " + '  '.join(f'{k} {e:.1f}' for k, e in row.items()), flush=True)
    print(f'\n{done} bases, light left in the skin (% lightness error, lower = better):')
    for k, v in res.items():
        print(f'  {k:18s} {np.mean(v):5.2f}')


if __name__ == '__main__':
    main()
