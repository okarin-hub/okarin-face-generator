"""The ear sliders and cache['ear_shift'] move the ears and nothing else (shape.ear_points), on a template base:
- no other point of the skin mesh moves, nor does a point just beside an ear; the ear's tip moves in full;
- the hair's head (shape.without_ears) does not see it, and is the very same field when nothing moves the ears;
- fit.move_ears writes the ears' moves, and only them, into a built face;
- the preview (LiveShaper, on the built face's points) moves the ears by what a build would;
- a base without the template's UVs, and a cache from before, keep the old box.
usage: .venv/Scripts/python.exe dev/test_ears.py"""
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import base
import fit
import hairsculpt
import shape

src, b = next((p, x) for p, x in ((p, base.load(p)) for p in hairsculpt._lib_pid_map('library').values())
              if shape.ear_points(x['verts'], x['uvs'], x['tris']))
v = b['verts']
ear_pts, ear_w = shape.ear_points(v, b['uvs'], b['tris'])
assert 300 < len(ear_pts) < 450 and ear_w.shape == (len(ear_pts), 2) and 0 <= ear_w.min() and ear_w.max() == 1, ear_w.shape
assert shape.ear_points(v, b['uvs'][::-1] * 0.5, b['tris']) is None, 'other UVs: no fixed ears'

# a fit cache with made-up landmarks: the cheeks at the ears' roots, the rest round the face
rng = np.random.default_rng(0)
cx = float(ear_pts[:, 0].mean())
mid = ear_pts.mean(0)
P = np.c_[rng.uniform(cx - 0.05, cx + 0.05, 468), rng.uniform(mid[1] - 0.08, mid[1] + 0.08, 468), np.full(468, mid[2] + 0.09)]
root = float(np.abs(ear_pts[:, 0] - cx).min())
for i, s in ((shape.EAR_L, -1), (shape.EAR_R, 1)):
    P[i] = cx + s * root, mid[1], mid[2] + 0.02
cache = {'P': P, 'ok': np.ones(468, bool), 'D_photo': rng.normal(0, 1e-3, (468, 3)), 'pins': v[v[:, 1] < v[:, 1].min() + 0.02][:50],
         'top_y': float(v[:, 1].max()), 'ear_pts': ear_pts, 'ear_w': ear_w}
still = shape.build_field(cache, {})[0]
w2, side = shape.ear_lookup(ear_pts, ear_w, P, v)
w = w2.max(1)
assert (w > 0).sum() >= len(ear_pts) - 2
tip = {s: np.where(side == s, np.abs(v[:, 0] - cx) * (w > 0), 0).argmax() for s in (-1, 1)}
shift = np.array([[-0.006, 0, 0], [0.003, 0, 0]])
for what, c, sl in (('ear_out', cache, {'ear_out': 8}), ('ear_in', cache, {'ear_out': -5}), ('ear_size', cache, {'ear_size': 6}), ('ear_height', cache, {'ear_height': -6}),
                    ('ear_lobe', cache, {'ear_lobe': 5}), ('ear_shift', {**cache, 'ear_shift': shift}, {})):
    f = shape.build_field(c, sl)[0]
    d = np.linalg.norm(f(v) - still(v), axis=1)
    assert d[w == 0].max() < 1e-9 < d[w > 0].max(), (what, d[w == 0].max(), d[w > 0].max())
    beside = ear_pts + [0, 0, 0.0004]   # hair lying on the ear, 0.4 mm off it
    assert np.linalg.norm(f(beside) - still(beside), axis=1).max() < 1e-9, what
    hf = shape.without_ears(c, sl, f)
    assert np.abs(hf(v) - still(v)).max() < 1e-9, what
    if what in ('ear_out', 'ear_in', 'ear_shift'):   # outward (every one here but ear_in): the first weight
        want = {'ear_out': (-0.008, 0.008), 'ear_in': (0.005, -0.005), 'ear_shift': (-0.006, 0.003)}[what]
        for s, x in zip((-1, 1), want):
            got = (f(v) - still(v))[tip[s], 0]
            assert abs(got - x * w2[tip[s], int(what == 'ear_in')]) < 1e-6, (what, s, got)
f = shape.build_field(cache, {'nose_width': 3})[0]
assert shape.without_ears(cache, {'nose_width': 3}, f) is f

f = shape.build_field({**cache, 'ear_shift': shift}, {})[0]
delta = f(v) - still(v)
with tempfile.TemporaryDirectory() as tmp:
    for sub in ('#Win', 'sourceimages'):
        shutil.copytree(Path(src) / sub, Path(tmp) / 'face' / sub)
    fit.move_ears(Path(tmp) / 'face', b, delta)
    got = base.load(Path(tmp) / 'face')['verts'] - v
assert np.abs(got - delta).max() < 1e-5 and not got[w == 0].any() and np.abs(got).max() > 0.005, np.abs(got - delta).max()

# the preview: a face built with some ear already moved, then moved further
was, now = {'ear_out': 4, 'ear_size': 2}, {'ear_out': 9, 'ear_size': 2}
built = v + shape.build_field(cache, was)[0](v)
live = shape.LiveShaper(cache, built, was)
moved = live.displacement(now) - live.displacement(was)
want = shape.build_field(cache, now)[0](v) - shape.build_field(cache, was)[0](v)
assert np.abs(moved[:, 0] - want[:, 0]).max() < 1e-6, np.abs(moved[:, 0] - want[:, 0]).max()
assert np.linalg.norm(moved[w == 0], axis=1).max() < 1e-9

# no ear points in the cache: the old box, also for the hair
old = {k: x for k, x in cache.items() if k not in ('ear_pts', 'ear_w')}
f = shape.build_field(old, {'ear_out': 8})[0]
bw, _ = shape.ear_weight(P, v)
assert np.abs((f(v) - shape.build_field(old, {})[0](v))[:, 0]).max() > 0.5 * 0.008 * bw.max()
assert shape.without_ears(old, {'ear_out': 8}, f) is f
print(f'ears ok ({len(ear_pts)} points, {int((w == 0).sum())} others stay)')
