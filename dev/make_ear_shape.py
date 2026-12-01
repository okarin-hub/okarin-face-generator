"""Makes models/ear_shape.npz for ears.py: how the library's ears differ once their root ring is the same.
Every template base has the same ear and root points (models/ear_weight.npy). Each ear is laid onto the median root ring
(turned and moved, never scaled), the part its own ring explains is taken out (so a change along the rest leaves the root
where it is) and what is left gives K directions, each 1 sd long. Per side ('n' / 'p' = negative / positive x):
_ring, _ear (template points), _ref (the ring), _reg (ring -> likeliest ear), _basis (K, n, 3), _z99 (|z| of 99% of them).
Also printed: what the directions of half the library leave of the ears of the other half.
usage: .venv/Scripts/python.exe dev/make_ear_shape.py [library dir]"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import base
import ears
import hairmatch

K = 40
REF = np.load(hairmatch.TEMPLATE_UV)
W = np.load(hairmatch.TEMPLATE_UV.with_name('ear_weight.npy'))
IDX = np.nonzero((W > 0).any(1))[0]


def points(path):
    try:
        b = base.load(path)
    except Exception:  # noqa: BLE001 (folder gone or odd: left out)
        return None
    d = ((b['uvs'][:, None] - REF[IDX][None]) ** 2).sum(-1)
    j = d.argmin(0)
    return b['verts'][j] if d[j, np.arange(len(IDX))].max() < 1e-6 else None


def learn(ring, ear):
    """(regression, basis) of flattened ring and ear offsets."""
    A = np.c_[np.ones(len(ring)), ring]
    reg = np.linalg.solve(A.T @ A + 1e-7 * np.eye(A.shape[1]), A.T @ ear)
    _, sv, Vt = np.linalg.svd(ear - A @ reg, full_matrices=False)
    return reg, Vt[:K] * sv[:K, None] / np.sqrt(len(ring))


def main(lib):
    with Pool() as pool:
        P = np.array([p for p in pool.imap(points, sorted(hairmatch.template_paths(lib)), chunksize=32) if p is not None])
    P = P[np.abs(P - np.median(P, 0)).max((1, 2)) < 0.06]
    side = np.sign(np.median(P, 0)[:, 0])
    half = np.random.default_rng(0).permutation(len(P))
    out = {}
    for s, x in (('n', -1), ('p', 1)):
        r, e = (W[IDX, 1] > 0) & (side == x), (W[IDX, 0] > 0) & (side == x)
        ref = np.median(P[:, r], 0)
        ring, ear = [], []
        for p in P:
            rot, ca, cb = ears._rigid(p[r], ref)
            ring.append(((p[r] - ca) @ rot.T + cb - ref).ravel())
            ear.append(((p[e] - ca) @ rot.T + cb).ravel())
        ring, ear = np.array(ring), np.array(ear)
        a, z = half[:len(P) // 2], half[len(P) // 2:]
        reg, basis = learn(ring[a], ear[a])
        left = ear[z] - np.c_[np.ones(len(z)), ring[z]] @ reg
        unit = basis / np.linalg.norm(basis, axis=1, keepdims=True)
        rest = left - (left @ unit.T) @ unit
        mm = [1000 * np.sqrt((q ** 2).sum(1) / e.sum()).mean() for q in (left, rest)]
        print(f'{s}: {len(P)} ears; the other half: {mm[0]:.2f} mm a point from the likeliest ear, {mm[1]:.2f} left after {K} directions')
        reg, basis = learn(ring, ear)
        out |= {f'{s}_ring': IDX[r], f'{s}_ear': IDX[e], f'{s}_ref': ref, f'{s}_reg': reg.astype(np.float32),
                f'{s}_basis': basis.reshape(K, -1, 3).astype(np.float32)}
        n = [np.linalg.norm(ears.own_shape(p[r], p[e], out, s)[1]) for p in P]
        out[f'{s}_z99'] = np.percentile(n, 99)
    np.savez_compressed(ears.MODEL, **out)
    print('saved', ears.MODEL, f'{ears.MODEL.stat().st_size / 1e6:.2f} MB; 99% of the ears have |z| <=',
          *(round(float(out[f'{s}_z99']), 1) for s in 'np'))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT_DIR / 'library'))
