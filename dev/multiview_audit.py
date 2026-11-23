"""Multi-photo shape benchmark with a known answer: a library base A plays the person - it is rendered from the front,
from 3/4 (YAW_34 deg) and from the side (90 deg) as "photos" - and another base B is fitted to them (fit.solve, as a
generate does). The fitted B's landmarks are compared with A's true ones (both aligned by a similarity on the
landmarks, so only shape counts): mean error over the profile landmarks, in depth (z) and overall.

usage: .venv/Scripts/python.exe dev/multiview_audit.py [pairs, default 12]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import base  # noqa: E402
import fit  # noqa: E402
import landmarks  # noqa: E402
import library  # noqa: E402
import raster  # noqa: E402

YAW_34 = 35
KEY = [6, 197, 195, 5, 4, 1, 2, 70, 105, 107, 336, 334, 300, 0, 17, 152, 199, 50, 280, 234, 454, 10, 151]
CONFIGS = {'depan': ((), 0, 1.0), 'depan + AI': ((), 1, 1.0), 'depan + 3/4': ((YAW_34,), 0, 1.0),
           'depan + 3/4 + samping': ((YAW_34, 90), 0, 1.0), 'depan + 3/4 + AI': ((YAW_34,), 1, 1.0),
           'depan + 3/4 + samping + AI': ((YAW_34, 90), 1, 1.0), 'depan + samping + AI': ((90,), 1, 1.0)}


def view(b, yaw):
    """Render of base b turned by yaw degrees about its vertical axis (camera fixed)."""
    v = b['verts']
    c = (v.min(0) + v.max(0)) / 2
    a = np.radians(yaw)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return raster.render((v - c) @ R.T + c, b['uvs'], b['tris'], b['tex'], eyes=fit.eyes_for(b))['img']


def truth(b):
    """A's landmarks on its own mesh (front render, back-projected)."""
    r = raster.render(b['verts'], b['uvs'], b['tris'], b['tex'], eyes=fit.eyes_for(b))
    return fit.back_project(r, landmarks.detect(r['img']), b['verts'], b['tris'])


def aligned_error(Pf, Pt, idx):
    """Mean (overall, depth-only) error in mm over idx after a similarity alignment of Pf onto Pt on all landmarks."""
    m = ~np.isnan(Pf[:, 0]) & ~np.isnan(Pt[:, 0])
    T = fit.similarity(Pf[m], Pt[m])
    A = fit.apply(T, Pf)
    k = [i for i in idx if m[i]]
    d = A[k] - Pt[k]
    return 1000 * np.linalg.norm(d, axis=1).mean(), 1000 * np.abs(d[:, 2]).mean()


def main():
    pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    import hairmatch
    import json
    tpl = hairmatch.template_paths('library')
    recs = [r for r in library.load('library') if tpl is None or library.norm(r['path']) in tpl]
    rng = np.random.default_rng(1)
    res = {k: [] for k in CONFIGS}
    done = 0
    for i in rng.permutation(len(recs)):
        if done >= pairs:
            break
        a_rec, b_rec = recs[i], recs[rng.integers(len(recs))]
        if a_rec['id'] == b_rec['id']:
            continue
        try:
            A, B = base.load(a_rec['path']), base.load(b_rec['path'])
            Pt = truth(A)
            shots = {y: view(A, y) for y in (0, YAW_34, 90)}
            row = {}
            for name, (extra, depth, damp) in CONFIGS.items():
                fit.DEPTH_DAMP = damp
                f = fit.solve(B, shots[0], None, [shots[y] for y in extra], depth=depth)
                Pb = f['P']
                row[name] = aligned_error(Pb + f['field'](np.nan_to_num(Pb)), Pt, KEY)
            row['base saja'] = aligned_error(Pb, Pt, KEY)
        except (ValueError, AssertionError, OSError, KeyError) as e:
            print('skip', a_rec['id'], b_rec['id'], e)
            continue
        done += 1
        for k, v in row.items():
            res.setdefault(k, []).append(v)
        print(f"{done:2d} A {a_rec['id']} <- B {b_rec['id']}: " +
              '  '.join(f'{k} {v[1]:.1f}' for k, v in row.items()), flush=True)
    print(f'\n{done} pairs, {len(KEY)} profile landmarks, mm (overall / depth):')
    for k in ['base saja'] + list(CONFIGS):
        v = np.array(res[k])
        print(f'  {k:24s} {v[:, 0].mean():5.2f} / {v[:, 1].mean():5.2f}')
    (ROOT / 'work' / 'multiview_audit.json').write_text(json.dumps({k: np.array(v).tolist() for k, v in res.items()}))


if __name__ == '__main__':
    main()
