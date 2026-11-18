"""Missing-landmark audit: on a build whose 468 landmarks all hit the mesh, drop each landmark in turn (NaN in P,
out of ok, as a fit records one that missed the base mesh: 10 of 11 builds in work had some) and run every shape /
head slider at both ends. A slider whose result turns NaN (the 3D view goes blank: neck_size, build 10) or moves far
more than with the landmark present (a missing one taken as the point 0, 0, 0) is listed.

usage: .venv/Scripts/python.exe dev/landmark_drop_audit.py <player id in work, all landmarks present> [--only 1,2,3]
"""
import sys
import time
import warnings
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import base  # noqa: E402
import shape  # noqa: E402

warnings.filterwarnings('ignore', category=RuntimeWarning)   # mean of empty slices: what this audit is looking for


def dropped(cache, i):
    """The cache as if landmark i had missed the mesh."""
    c = dict(cache)
    P, ok = cache['P'].copy(), cache['ok'].copy()
    if ok[i]:
        c['D_photo'] = np.delete(cache['D_photo'], int(ok[:i].sum()), axis=0)
    P[i], ok[i] = np.nan, False
    c['P'], c['ok'] = P, ok
    return c


def main():
    pid = sys.argv[1]
    z = np.load(ROOT / 'work' / f'fitcache_{pid}.npz', allow_pickle=False)
    cache = {k: z[k] for k in z.files}
    assert not np.isnan(cache['P'][:, 0]).any(), 'pick a build with every landmark on the mesh'
    v = base.load(str(cache['base_dir']))['verts']
    keys = list(shape.SLIDERS) + list(shape.HEAD)
    cases = [(k, s * shape.limit(k)) for k in keys for s in (1, -1)]
    ref_ls = shape.LiveShaper(cache, v)
    ref = {case: ref_ls.displacement({case[0]: case[1]}) for case in cases}
    only = [int(x) for x in sys.argv[sys.argv.index('--only') + 1].split(',')] if '--only' in sys.argv else range(468)
    bad, t0 = [], time.time()
    for i in only:
        ls = shape.LiveShaper(dropped(cache, i), v)
        for k, mm in cases:
            d = ls.displacement({k: mm})
            nan = int(np.isnan(d).any(1).sum())
            diff = float(np.nanmax(np.abs(d - ref[(k, mm)]))) * 1000 if not np.isnan(d).all() else float('inf')
            if nan or diff > max(1.5 * abs(mm), 3.0):
                bad.append((i, k, mm, nan, diff))
    print(f'{len(list(only))} landmarks x {len(cases)} slider ends, {time.time() - t0:.0f} s')
    by = {}
    for i, k, mm, nan, diff in bad:
        by.setdefault(k, []).append((i, mm, nan, diff))
    for k, rows in sorted(by.items(), key=lambda kv: -len(kv[1])):
        nan_lm = sorted({i for i, _, n, _ in rows if n})
        far = sorted({(i, round(d, 1)) for i, _, n, d in rows if not n}, key=lambda t: -t[1])[:8]
        print(f'{k:22s} NaN with landmark {nan_lm[:20]}  far moves (landmark, mm over) {far}')
    if not bad:
        print('no slider turns NaN or jumps with any single landmark missing')


if __name__ == '__main__':
    main()
