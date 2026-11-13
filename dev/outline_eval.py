"""Outline gap per view (mm) of a generated face against its photos, plus an overlay sheet.
Same cameras and outline rules as silhouette.py; front photo excluded (its jaw sits on the neck).

usage: outline_eval.py <base face dir> <fitcache.npz> <out.png> <front photo> <other photos...>
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import base, fit, landmarks, raster, shape, silhouette, texproj

b = base.load(sys.argv[1])
c = dict(np.load(sys.argv[2]))
P, ok = c['P'], c['ok']
field, _ = shape.build_field(c, None)
v = b['verts']
deformed = v + field(v)
front = np.asarray(Image.open(sys.argv[4]).convert('RGB'))
lm0 = landmarks.detect(front)
M0, _ = texproj.fit_camera(P[ok] + field(P[ok]), lm0[ok])
s_front = np.sqrt(abs(np.linalg.det(M0[:, :2])))
front_z = min(P[fit.EAR_L, 2], P[fit.EAR_R, 2]) + 0.01
nose = np.argsort(np.linalg.norm(v - P[1], axis=1))[:6]
tiles, total = [], []
for path in sys.argv[5:]:
    rgb = np.asarray(Image.open(path).convert('RGB'))
    kind, lm, side = silhouette.classify(rgb)
    person, skin = silhouette.segment(rgb)
    if kind == 'turned':
        M, _ = texproj.fit_camera(P[ok] + field(P[ok]), lm[ok])
        rows = np.arange(int(lm[[105, 334], 1].mean()), int(lm[152, 1]))
    elif kind == 'profile':
        M, _, _ = silhouette.anchored_profile_camera(P, v, deformed, side, nose, rgb, s_front, person, skin)
        ends = np.hstack([P[[10, 152]] + field(P[[10, 152]]), np.ones((2, 1))]) @ M.T
        rows = np.arange(int(ends[:, 1].min()), int(ends[:, 1].max()))
    else:
        continue
    pix = np.hstack([deformed, np.ones((len(v), 1))]) @ M.T
    size = int(max(*rgb.shape[:2], pix[:, 0].max() + 2, pix[:, 1].max() + 2))
    xm, pts = silhouette.model_edges(pix, deformed[:, 2], b['tris'], v, side, rows, size)
    xp = silhouette.photo_edges(person, skin, side, rows)
    use = ~np.isnan(xm) & ~np.isnan(xp) & (pts[:, 2] > front_z)
    s = np.linalg.norm(M[0, :3])
    gap = np.abs(xp - xm)[use] / s * 1000
    total.append(gap.mean())
    print(f'{Path(path).stem:6s} {kind:8s} mean gap {gap.mean():4.1f} mm  (max {gap.max():4.1f}, {use.sum()} rows)')
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    d.point([(x, r) for x, r in zip(xp[use], rows[use])], fill=(40, 160, 255))
    d.line([(x, r) for x, r in zip(xm[use], rows[use])], fill=(230, 60, 156), width=2)
    tiles.append(im)
print(f'all views: mean gap {np.mean(total):.1f} mm')
sheet = Image.new('RGB', (sum(t.width for t in tiles), max(t.height for t in tiles)), 'white')
x = 0
for t in tiles:
    sheet.paste(t, (x, 0)); x += t.width
sheet.save(sys.argv[3])
