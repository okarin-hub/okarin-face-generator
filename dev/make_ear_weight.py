"""Makes models/ear_weight.npy: for every point of models/template_uv.npy how much it turns when its ear opens (0 off the
ears), and whether it is on an ear's root: 1, or 2 on the front of it, the hinge (shape.ear_points).
Every template base has the same points (by UV) but cuts its quads its own way (39 ways round the ears in 40 bases), so
the ear is told by point, once, on the mean shape of 40 random template bases:
- ROOT is the ring of points where the left-of-texture ear meets the head: the skin behind it (one point in from the
  mesh's open edge), the column in front of it and the skin under the lobe. They and all outside them weigh 0;
- inside, the weight rises to 1 over FADE along the skin from the root behind, above and below the ear, so the skin
  that has to give is behind the ear. Not from the front root: the ear turns about it, so beside it next to nothing
  moves. The other ear mirrors it (u -> 1 - u, within 0.0007).
usage: .venv/Scripts/python.exe dev/make_ear_weight.py [library dir]"""
import heapq
import random
import sys
from pathlib import Path
import numpy as np
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import base
import hairmatch
import shape

FADE = 0.020   # m along the skin from the root (not its front) to full weight
# indices into the sorted unique template UVs (rounded to 5 places)
FRONT = {245, 253, 254, 257, 258, 255, 248}
ROOT = FRONT | {39, 68, 130, 221,                          # behind, the top
                30, 26, 27, 31, 61, 112,                   # behind, down to the lobe
                203, 165, 111}                             # under the lobe


def mean_shape(lib, uq, key, ref, n=40):
    """(mean position per unique UV, the edges all n bases share: one base's own diagonal, 177-122, crosses the ring)."""
    paths = sorted(hairmatch.template_paths(lib))
    random.Random(1).shuffle(paths)
    pos, edges = [], None
    for p in paths:
        if len(pos) == n:
            break
        try:
            b = base.load(p)
        except Exception:  # noqa: BLE001 (folder gone or odd: the next one)
            continue
        d = np.linalg.norm(b['uvs'][:, None] - ref[None], axis=-1)
        j = d.argmin(1)
        ok = d[np.arange(len(j)), j] < 1e-3
        k = key[j]
        s, c = np.zeros((len(uq), 3)), np.zeros(len(uq))
        np.add.at(s, k[ok], b['verts'][ok])
        np.add.at(c, k[ok], 1)
        pos.append(np.where(c[:, None] > 0, s / np.maximum(c[:, None], 1), np.nan))
        t = k[b['tris']]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        e = {tuple(x) for x in e[e[:, 0] != e[:, 1]].tolist()}
        edges = e if edges is None else edges & e
    return np.nanmean(pos, 0), edges


def main(lib):
    ref = np.load(hairmatch.TEMPLATE_UV)
    uq, inv = np.unique(np.round(ref, 5), axis=0, return_inverse=True)
    key = inv.ravel()
    pos, edges = mean_shape(lib, uq, key, ref)
    nb = {}
    for a, b in edges:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    left = {i for i in range(len(uq)) if uq[i, 0] < 0.23 and 0.30 < uq[i, 1] < 0.62}
    assert ROOT <= left
    tip = max(left, key=lambda i: abs(pos[i, 0]))
    ear, todo = {tip}, [tip]
    while todo:   # everything the ring encloses
        for j in nb[todo.pop()]:
            if j not in ear and j not in ROOT:
                assert j in left, f'the ring leaks at point {j} {uq[j]}'
                ear.add(j)
                todo.append(j)
    dist, heap = dict.fromkeys(ROOT - FRONT, 0.0), [(0.0, i) for i in ROOT - FRONT]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j in nb[i] & (ear | FRONT):
            e = d + float(np.linalg.norm(pos[i] - pos[j]))
            if e < dist.get(j, np.inf):
                dist[j] = e
                heapq.heappush(heap, (e, j))
    w = np.zeros((len(uq), 2))   # weight, root
    for i in ear | ROOT:
        w[i] = 0 if i in ROOT else shape._smooth(0, FADE, dist[i]), 2 if i in FRONT else i in ROOT
        m = np.linalg.norm(uq - [1 - uq[i, 0], uq[i, 1]], axis=1)
        assert m.min() < 1e-3, f'point {i} {uq[i]} has no mirror image'
        w[m.argmin()] = w[i]
    out = w[key].astype(np.float32)
    w = w[:, 0]
    np.save(ROOT_DIR / 'models' / 'ear_weight.npy', out)
    p = pos[sorted(ear)] * 1000
    print(f'{len(ear)} points per ear, {(w[sorted(ear)] > 0.99).mean():.0%} at full weight, height {np.ptp(p[:, 1]):.0f} mm, '
          f'depth {np.ptp(p[:, 2]):.0f} mm, sticking out {np.ptp(p[:, 0]):.0f} mm; saved {out.shape} with {int((out[:, 0] > 0).sum())} moving')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT_DIR / 'library'))
