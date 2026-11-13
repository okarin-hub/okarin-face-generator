"""Texture vs photo per view: the generated texture (texraw, before color sliders) is put on the
reshaped mesh, seen through each photo's camera, and compared with the photo on the person's face
skin (Lab colour difference, after removing the overall exposure difference per view). Large error =
base skin or a badly blended photo there. Writes a sheet: photo | textured model | error map.

usage: texture_eval.py <base dir> <fitcache.npz> <texraw.png> <out.png> <front photo> <other photos...>
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import base, fit, landmarks, raster, shape, silhouette, texproj, hairmatch

b = base.load(sys.argv[1])
c = dict(np.load(sys.argv[2]))
tex = np.asarray(Image.open(sys.argv[3]).convert('RGB')).astype(np.float32)
P, ok = c['P'], c['ok']
field, _ = shape.build_field(c, None)
v = b['verts']
deformed = v + field(v)
paths = sys.argv[5:]
front = np.asarray(Image.open(paths[0]).convert('RGB'))
M0, _ = texproj.fit_camera(P[ok] + field(P[ok]), landmarks.detect(front)[ok])
s_front = np.sqrt(abs(np.linalg.det(M0[:, :2])))
nose = np.argsort(np.linalg.norm(v - P[1], axis=1))[:6]
tiles, rows = [], []
for path in paths:
    rgb = np.asarray(Image.open(path).convert('RGB'))
    kind, lm, side = silhouette.classify(rgb)
    if kind in ('front', 'turned'):
        M, toward = texproj.fit_camera(P[ok] + field(P[ok]), lm[ok])
    elif kind == 'profile':
        person, skin = silhouette.segment(rgb)
        M, _, _ = silhouette.anchored_profile_camera(P, v, deformed, side, nose, rgb, s_front, person, skin)
        toward = np.array([-side, 0.0, 0.0])
    else:
        continue
    h, w = rgb.shape[:2]
    pix = np.hstack([deformed, np.ones((len(v), 1))]) @ M.T
    tid, bary = raster.rasterize(pix[:, 0], pix[:, 1], deformed @ toward, b['tris'], max(h, w))
    tid, bary = tid[:h, :w], bary[:h, :w]
    ys, xs = np.nonzero(tid >= 0)
    uv = (bary[ys, xs][:, :, None] * b['uvs'][b['tris'][tid[ys, xs]]]).sum(1)
    model = np.zeros_like(rgb, dtype=np.float32)
    model[ys, xs] = raster.sample(tex.astype(np.uint8), uv)
    face = (hairmatch.segment(rgb, silhouette.FACE_SKIN) > 0.5) & (tid >= 0)
    lab_p = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab_m = cv2.cvtColor(model / 255, cv2.COLOR_RGB2LAB)
    # exposure / lighting level per view is not the texture's fault: match means first
    lab_m[face] += lab_p[face].mean(0) - lab_m[face].mean(0)
    err = np.linalg.norm(lab_p - lab_m, axis=-1) * face
    e = err[face]
    rows.append((Path(path).stem, kind, e.mean(), np.percentile(e, 90), face.sum()))
    emap = (np.clip(err / 30, 0, 1) * 255).astype(np.uint8)
    tiles.append(np.hstack([rgb, model.clip(0, 255).astype(np.uint8), cv2.applyColorMap(emap, cv2.COLORMAP_INFERNO)[:, :, ::-1]]))
for name, kind, m, p90, n in rows:
    print(f'{name:6s} {kind:8s} colour error dE mean {m:5.1f}  p90 {p90:5.1f}  ({n} skin px)')
print(f'all views: mean dE {np.mean([r[2] for r in rows]):.1f}')
hh = 300
sheet = np.vstack([cv2.resize(t, (t.shape[1] * hh // t.shape[0], hh)) for t in tiles if True][:0] or [np.zeros((1, 1, 3), np.uint8)])
W = max(t.shape[1] * hh // t.shape[0] for t in tiles)
canvas = np.full((hh * len(tiles), W, 3), 255, np.uint8)
for i, t in enumerate(tiles):
    r = cv2.resize(t, (t.shape[1] * hh // t.shape[0], hh))
    canvas[i * hh:(i + 1) * hh, :r.shape[1]] = r
Image.fromarray(canvas).save(sys.argv[4])
