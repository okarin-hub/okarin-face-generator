"""The ear sliders and cache['ear_shift'] move the ears and nothing else (shape.ear_points), on a template base:
- no other point of the skin mesh moves, nor does a point just beside an ear;
- an ear opens as one, its folds as they were, by exactly what was asked, up to the furthest its skin takes; the slider
  and the shift add up before it is decided whether it opens;
- the hair's head (shape.without_ears) does not see it, and is the very same field when nothing moves the ears;
- fit.move_ears writes the ears' moves, and only them, into a built face, and turns their normals and tangents along;
- the preview (LiveShaper, on the built face's points) moves the ears by what a build would, also where the build
  hardly moved them;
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
import raster
import shape
import texproj

src, b = next((p, x) for p, x in ((p, base.load(p)) for p in hairsculpt._lib_pid_map('library').values())
              if shape.ear_points(x['verts'], x['uvs'], x['tris']))
v = b['verts']
ears = shape.ear_points(v, b['uvs'], b['tris'])
ear_pts, ear_w, hinge, most = (ears[k] for k in ('ear_pts', 'ear_w', 'ear_hinge', 'ear_most'))
assert 300 < len(ear_pts) < 450 and ear_w.shape == (len(ear_pts), 2) and 0 <= ear_w.min() and ear_w.max() == 1, ear_w.shape
assert (most > 0.005).all() and (most <= shape.limit('ear_out') / 1000).all(), most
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
         'top_y': float(v[:, 1].max()), **ears}
still = shape.build_field(cache, {})[0]
w2, side, rest, own = shape.ear_lookup(ear_pts, ear_w, P, v)
w = w2.max(1)
assert (w > 0).sum() >= len(ear_pts) - 2 and np.abs(rest - v).max() < 5e-5 and not own.any()
tip = [np.linalg.norm(v - h[2], axis=1).argmin() for h in hinge]
assert all(abs(w2[t, 0] - 1) < 0.01 and side[t] == s for t, s in zip(tip, (-1, 1)))
edges = np.unique(np.sort(np.concatenate([b['tris'][:, [0, 1]], b['tris'][:, [1, 2]], b['tris'][:, [2, 0]]]), 1), axis=0)
edges = edges[(w2[edges, 0] > 1 - 1e-9).all(1)]
assert len(edges) > 300
length = lambda p: np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)   # noqa: E731
shift = lambda a, c: {**cache, 'ear_shift': np.array([[a, 0, 0], [c, 0, 0]])}   # noqa: E731
for what, c, sl, want in (('out', cache, {'ear_out': 4}, (-0.004, 0.004)),   # want: the outermost points' move along x
                          ('shift', shift(-0.005, 0.003), {}, (-0.005, 0.003)),
                          ('shift less the slider', shift(-0.005, 0.004), {'ear_out': -2}, (-0.003, 0.002)),
                          ('end', cache, {'ear_out': 10}, (-most[0], most[1])),
                          ('in', cache, {'ear_out': -5}, None), ('size', cache, {'ear_size': 6}, None),
                          ('height', cache, {'ear_height': -6}, None), ('lobe', cache, {'ear_lobe': 5}, None)):
    f = shape.build_field(c, sl)[0]
    d = f(v) - still(v)
    n = np.linalg.norm(d, axis=1)
    assert n[w == 0].max() < 1e-9 < n[w > 0].max(), (what, n[w == 0].max(), n[w > 0].max())
    beside = ear_pts + [0, 0, 0.0004]   # hair lying on the ear, 0.4 mm off it
    assert np.linalg.norm(f(beside) - still(beside), axis=1).max() < 1e-9, what
    assert np.abs(shape.without_ears(c, sl, f)(v) - still(v)).max() < 1e-9, what
    if want is None:
        for t, s in zip(tip, (-1, 1)):
            if what == 'in':
                assert abs(d[t, 0] + s * 0.005 * w2[t, 1]) < 1e-6, (what, s, d[t])
        continue
    for t, x in zip(tip, want):
        assert abs(d[t, 0] - x * w2[t, 0]) < 2e-5, (what, x, d[t, 0])
    assert np.abs(length(v + d) / length(v) - 1).max() < 1e-6, f'{what}: the ear did not open as one'
    k = (w[b['tris']] > 0).any(1)
    flat = (raster.tri_normals(v, b['tris'][k]) * raster.tri_normals(v + d, b['tris'][k])).sum(1)
    assert flat.min() >= 0, f'{what}: {(flat < 0).sum()} triangles turned over'
f = shape.build_field(cache, {'nose_width': 3})[0]
assert shape.without_ears(cache, {'nose_width': 3}, f) is f

def stored(x, key):   # the skin's normals or tangents as the file has them, unit length
    n = np.vstack([np.array(x['fmdl'].normals(m, key)) for m in x['fmdl'].meshes if m['material'] == 'fox_skin_mat'])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def off(x, ear):   # degrees between the stored normals and the shape's own
    return np.degrees(np.arccos(np.clip((stored(x, 'nrm') * texproj.vertex_normals(x['verts'], x['tris'])).sum(1), -1, 1)))[ear]


delta = shape.build_field(shift(-0.006, 0.003), {})[0](v) - still(v)
with tempfile.TemporaryDirectory() as tmp:
    for sub in ('#Win', 'sourceimages'):
        shutil.copytree(Path(src) / sub, Path(tmp) / 'face' / sub)
    fit.move_ears(Path(tmp) / 'face', b, delta)
    after = base.load(Path(tmp) / 'face')
got = after['verts'] - v
whole = (w2[:, 0] > 0.999) & (side < 0)   # the ear that opens 6 mm
assert np.median(off(after, whole)) < np.median(off(b, whole)) + 2, (np.median(off(b, whole)), np.median(off(after, whole)))
for key in ('nrm', 'tan'):
    a, z = stored(b, key), stored(after, key)
    far = np.abs(np.linalg.norm(v[:, None] - v[w > 0][None], axis=-1).min(1)) > 0.02
    assert np.array_equal(a[far], z[far]) and np.abs(a[whole] - z[whole]).max() > 0.05, key
square = [(stored(x, 'nrm') * stored(x, 'tan')).sum(1)[whole] for x in (b, after)]
assert np.abs(square[0] - square[1]).max() < 0.01, 'normals and tangents must turn together'
assert np.abs(got - delta).max() < 1e-5 and not got[w == 0].any() and np.abs(got).max() > 0.005, np.abs(got - delta).max()

# the preview: a face built with its ears moved, then moved further; one built all but as the base; the base itself
calm = {**cache, 'D_photo': cache['D_photo'] * 0.03}
for c, was, now in ((cache, {'ear_out': 4}, {'ear_out': 8}), (cache, {}, {'ear_out': 6}), (cache, {'ear_out': 3}, {'ear_out': -4}),
                    (calm, {}, {'ear_out': 6})):
    live = shape.LiveShaper(c, v + shape.build_field(c, was)[0](v), was)
    moved = live.displacement(now) - live.displacement(was)
    want = shape.build_field(c, now)[0](v) - shape.build_field(c, was)[0](v)
    assert np.abs(moved - want).max() < 1e-6, (was, now, np.abs(moved - want).max())
    assert np.linalg.norm(moved[w == 0], axis=1).max() < 1e-9
live = shape.LiveShaper(cache, v)
assert np.abs(live.displacement({'ear_out': 5}) - shape.build_field(cache, {'ear_out': 5})[0](v)).max() < 1e-6

# no hinge in the cache: the old box, also for the hair
old = {k: x for k, x in cache.items() if not k.startswith('ear_')}
for c in (old, {**old, 'ear_pts': ear_pts, 'ear_w': ear_w}):
    f = shape.build_field(c, {'ear_out': 8})[0]
    bw, bs = shape.ear_weight(P, v)
    assert np.abs(f(v) - shape.build_field(c, {})[0](v) - np.c_[bs * 0.008 * bw, 0 * bw, 0 * bw]).max() < 1e-9
    assert shape.without_ears(c, {'ear_out': 8}, f) is f
print(f'ears ok ({len(ear_pts)} points, {int((w == 0).sum())} others stay; {len(edges)} edges keep their length; opens up to '
      f'{most[0] * 1000:.1f} / {most[1] * 1000:.1f} mm)')
