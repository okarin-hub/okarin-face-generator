"""The ears' shape from the front photo (ears.py), on a template base whose ears are known:
- its own ears changed by a known natural shape, seen through a camera that is a little off: the fit brings the outline
  within 1 mm and the whole ear closer than it was, moves no other point and parts no seam;
- a photo that shows no ears, or a turned head, changes nothing;
- a cache with the shape ('ear_fit') moves the ears by it, with the sliders, the hair's head (shape.without_ears) and the
  preview (shape.LiveShaper) on top of it; the skin off the ears never moves.
usage: .venv/Scripts/python.exe dev/test_ear_shape.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import base
import ears
import hairsculpt
import shape

m = dict(np.load(ears.MODEL))
b = next(x for x in map(base.load, hairsculpt._lib_pid_map('library').values()) if shape.ear_points(x['verts'], x['uvs'], x['tris']))
v = np.asarray(b['verts'], float)
E = ears.base_ears(b, m)
K = len(E[0]['z0'])
on = np.zeros(len(v), bool)
for e in E:
    on[e['ear']] = True
assert len(E) == 2 and 370 < on.sum() < 400

# a known change: both ears 1.5 sd along the first directions, each its own way
rng = np.random.default_rng(3)
truth = [np.where(np.arange(K) < 8, rng.choice([-1.5, 1.5], K), 0.0) for _ in E]
true = v + ears._moved(len(v), E, truth)


def cam(yaw, pitch, at=(600.0, 600.0), scale=4000.0):
    y, p = np.radians([yaw, pitch])
    r = (np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
         @ np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]))
    A = np.vstack([r[0], -r[1]]) * scale
    c = np.r_[v.mean(0)[:2], v[:, 2].max() - 0.03]   # about the face, where the landmarks are
    return np.c_[A, np.array(at) - A @ c]


seen = ears.Fitter(E, true, b['tris'], cam(1.5, -4.0))
paths = [seen.model_path(seen.project(true), part) for part in seen.parts]
assert all(p is not None for p in paths)
paths = [(p[0], p[0][-1:]) for p in paths]
F = ears.Fitter(E, v, b['tris'], cam(1.0, -3.0))
x = F.solve(paths)
d = ears._moved(len(v), E, (x[:K], x[K:2 * K]))
gap0, gap = F.gap(0 * x, paths), F.gap(x, paths)
assert max(g[0] for g in gap) < 1 < min(g[0] for g in gap0), (gap0, gap)
for e in E:
    before, after = (np.linalg.norm(q[e['ear']] - true[e['ear']], axis=1).mean() for q in (v, v + d))
    assert after < before, (before, after)
assert not d[~on].any()
_, key = np.unique(np.round(v, 5), axis=0, return_inverse=True)
key = key.ravel()
lo, hi = np.full((key.max() + 1, 3), np.inf), np.full((key.max() + 1, 3), -np.inf)
np.minimum.at(lo, key, d)
np.maximum.at(hi, key, d)
assert (hi - lo).max() < 1e-9, 'a seam parted'

# a fit cache with made-up landmarks: one spot on the face for each, so that its camera can be found
ear = shape.ear_points(v, b['uvs'], b['tris'])
P = np.c_[rng.uniform(-0.05, 0.05, 468), rng.uniform(-0.06, 0.06, 468), rng.uniform(-0.02, 0.02, 468)]
P += np.r_[v.mean(0)[:2], v[:, 2].max() - 0.03]
for i, s in ((shape.EAR_L, -1), (shape.EAR_R, 1)):
    P[i] = v[:, 0].mean() + s * np.abs(ear['ear_pts'][:, 0] - v[:, 0].mean()).min(), ear['ear_pts'][:, 1].mean(), P[:, 2].min()
cache = {'P': P, 'ok': np.ones(468, bool), 'D_photo': np.zeros((468, 3)), 'pins': v[v[:, 1] < v[:, 1].min() + 0.02][:50],
         'top_y': float(v[:, 1].max()), **ear}
grey = np.full((1200, 1200, 3), 128, np.uint8)
for yaw, want in ((0, 'ear'), (12, 'turned')):
    c = dict(cache)
    lm = np.c_[P, np.ones(468)] @ cam(yaw, 0).T
    delta, why = ears.find(b, c, grey, lm)
    assert delta is None and want in why, (yaw, why)
    ears.fit_ears(b, c, grey, lm)
    assert 'ear_fit' not in c

# the cache as fit_ears leaves it
new = shape.ear_points(v + d, b['uvs'], b['tris'])
shaped = {**cache, **new, 'ear_pts': cache['ear_pts'], 'ear_fit': new['ear_pts'] - cache['ear_pts']}
f, f0 = (shape.build_field(q, None)[0] for q in (shaped, cache))
assert np.abs(f(v) - f0(v) - d).max() < 1e-9
assert np.abs(shape.without_ears(shaped, None, f)(v) - f0(v)).max() < 1e-9
wide = shape.build_field(shaped, {'ear_out': 3})[0]
more = wide(v) - f(v)
for i, s in enumerate((-1, 1)):   # the slider opens the new ear, about its own hinge
    tip = np.linalg.norm(v + d - new['ear_hinge'][i, 2], axis=1).argmin()
    assert abs(s * more[tip, 0] - min(0.003, new['ear_most'][i])) < 2e-5, more[tip]
assert not more[~on].any()
for pts in (v, v + f(v)):   # a base's points, and a built face's
    live = shape.LiveShaper(shaped, pts, {})
    assert np.abs(live.displacement({'ear_out': 3}) - live.displacement({}) - more).max() < 1e-6
print(f'ear shape ok (outline {gap0[0][0]:.1f} / {gap0[1][0]:.1f} -> {gap[0][0]:.2f} / {gap[1][0]:.2f} mm, {on.sum()} points)')
