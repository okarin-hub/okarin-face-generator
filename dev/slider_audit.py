"""Shape slider audit: for every landmark slider at +/- its full range, how much of the face mesh really moves with it
on a built face (fitcache + base mesh), against the area its landmarks cover. A slider whose neighbouring landmarks
stay pinned dents only a narrow strip (nose_height: the ridge sank alone). Prints a table; with --sheet also a
picture per slider (displacement heat on the face, front + side).

usage: .venv/Scripts/python.exe dev/slider_audit.py <player id in work> [--sheet out.png]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import base  # noqa: E402
import shape  # noqa: E402


def load(pid):
    c = np.load(ROOT / 'work' / f'fitcache_{pid}.npz', allow_pickle=True)
    cache = {k: c[k] for k in c.files}
    b = base.load(str(c['base_dir']))
    return cache, b


def moved(cache, verts, key, mm):
    """(N,) mm each vertex moves when slider key goes to mm (vs 0)."""
    ls = shape.LiveShaper(cache, verts)
    d = ls.displacement({key: mm}) - ls.displacement({})
    return np.linalg.norm(d, axis=1) * 1000


def main():
    pid = sys.argv[1]
    cache, b = load(pid)
    v = b['verts']
    face = v[:, 2] > np.percentile(v[:, 2], 35)          # the front of the head
    rows = []
    for key in shape.SLIDERS:
        mm = shape.limit(key)
        m = moved(cache, v[face], key, mm)
        peak = float(m.max())
        half = int((m > 0.5 * mm).sum())
        some = int((m > 1.0).sum())
        rows.append((key, mm, peak, half, some))
        print(f'{key:20s} +{mm:4.1f} mm  peak {peak:5.1f}  verts >=50% {half:5d}  verts >1 mm {some:5d}', flush=True)
    if '--sheet' in sys.argv:
        sheet(cache, b, sys.argv[sys.argv.index('--sheet') + 1])


def sheet(cache, b, out):
    import cv2
    import raster
    keys = sys.argv[sys.argv.index('--keys') + 1].split(',') if '--keys' in sys.argv else list(shape.SLIDERS)
    v, tex = b['verts'], b['tex']
    tiles = []
    for key in keys:
        mm = shape.limit(key)
        m = moved(cache, v, key, mm)
        heat = cv2.applyColorMap(np.clip(m / mm * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]
        ls = shape.LiveShaper(cache, v)
        vv = v + ls.displacement({key: -mm})
        for rot in (0, 70):
            a = np.radians(rot)
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            c = vv.mean(0)
            r = raster.render((vv - c) @ R.T + c, b['uvs'], b['tris'], tex, size=320)
            img = r['img'].copy()
            ys, xs = np.nonzero(r['tri_id'] >= 0)
            t = b['tris'][r['tri_id'][ys, xs]]
            col = (r['bary'][ys, xs][:, :, None] * heat[t].astype(float)).sum(1)
            img[ys, xs] = (img[ys, xs] * 0.45 + col * 0.55).astype(np.uint8)
            cv2.putText(img, f'{key} -{mm:g}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            tiles.append(img)
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(out, np.vstack(rows)[..., ::-1])
    print('sheet', out)


if __name__ == '__main__':
    main()
