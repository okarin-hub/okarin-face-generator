"""Profile accuracy of a generated face against 90-degree photos.

The built mesh is turned to a side view and its front outline (forehead -> nose -> lips -> chin)
is compared with the person's outline in the photo (MediaPipe background segmentation).
Alignment: nose tip on nose tip; scale from the frontal photo's camera (same shoot, same zoom),
so a too-long / too-flat face is not hidden by rescaling. Errors per region in mm, plus an overlay.

usage: profile_eval.py <app dir> <built face dir> <fitcache.npz> <out.png> <l90.png> <r90.png>
"""
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, sys.argv[1])
import portrait, raster, hairmatch

face_dir, cache, out = sys.argv[2:5]
photos = {'l90': sys.argv[5], 'r90': sys.argv[6]}
c = np.load(cache)
P = c['P'][c['ok']] + c['D_photo']                      # deformed landmark positions (m)
ok_idx = np.nonzero(c['ok'])[0]
L = {i: P[np.nonzero(ok_idx == i)[0][0]] for i in (10, 168, 1, 2, 17, 152)}
M = c['cam_M']                                          # 2x4 affine camera of the front photo
s_front = np.sqrt(abs(np.linalg.det(M[:, :2])))         # px per metre in the front photo
parts = portrait.load_scene(face_dir)
skin = [p for p in parts if p['opaque']]
REGIONS = [('jidat', 10, 168), ('hidung', 168, 2), ('bibir', 2, 17), ('dagu', 17, 152)]
K = 4000.0                                              # model render px per metre


def model_edge(sign):
    """sign=-1: face looks to image left (x' = -z); +1: to the right. -> {row: front x}, landmark rows."""
    edge = {}
    for p in skin:
        v = p['v']
        x, y = sign * v[:, 2] * K, -v[:, 1] * K
        ox, oy = x.min() - 2, y.min() - 2
        size = int(max(x.max() - ox, y.max() - oy)) + 4
        tid, _ = raster.rasterize_fast(x - ox, y - oy, sign * v[:, 0], p['t'], size)  # depth irrelevant for a mask
        for r in range(size):
            cols = np.nonzero(tid[r] >= 0)[0]
            if len(cols):
                fx = (cols.min() if sign < 0 else cols.max()) + ox
                key = int(round(r + oy))
                edge[key] = min(edge.get(key, fx), fx) if sign < 0 else max(edge.get(key, fx), fx)
    rows = {i: -L[i][1] * K for i in L}
    return edge, rows


def photo_edge(rgb, sign):
    person = 1 - hairmatch.segment(rgb, 0)
    m = person > 0.5
    h = m.shape[0]
    edge = {}
    for r in range(int(h * 0.75)):                       # head rows (shirt is lower)
        cols = np.nonzero(m[r])[0]
        if len(cols):
            edge[r] = cols.min() if sign < 0 else cols.max()
    return edge


img_out = []
report = []
for name, path in photos.items():
    sign = -1 if name == 'l90' else 1
    rgb = np.asarray(Image.open(path).convert('RGB'))
    pe = photo_edge(rgb, sign)
    me, rows = model_edge(sign)
    # nose tips
    rows = {i: int(round(v)) for i, v in rows.items()}
    nr_m = rows[1]
    near = {r: x for r, x in me.items() if abs(r - nr_m) < 0.012 * K}
    nm_r = min(near, key=lambda r: sign * -near[r])       # most protruding model row near landmark 1
    pr = [r for r in pe if rgb.shape[0] * 0.2 < r < rgb.shape[0] * 0.6]
    np_r = min(pr, key=lambda r: sign * -pe[r])           # most protruding photo row in the face band
    s = s_front / K                                      # model px -> photo px
    # model outline points (photo px, nose tip at the photo's nose tip), tagged with their region
    pts0, tag = [], []
    for reg, a, b in REGIONS:
        for r in range(rows[a], rows[b]):
            if r in me:
                pts0.append(((me[r] - me[nm_r]) * s, (r - nm_r) * s)); tag.append(reg)
    pts0, tag = np.array(pts0), np.array(tag)

    def errors(deg):
        t = np.radians(deg)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        q = pts0 @ R.T + [pe[np_r], np_r]
        e = np.full(len(q), np.nan)
        for i, (x, y) in enumerate(q):
            if int(round(y)) in pe:
                e[i] = sign * (pe[int(round(y))] - x) / s_front * 1000   # + = photo sticks out further (mm)
        return e, q

    best = min(np.arange(-20, 20.5, 0.5), key=lambda d: np.nanmean(np.abs(errors(d)[0])))
    for deg, label in ((0, 'tegak'), (best, f'kepala diputar {best:+.1f}°')):
        e, q = errors(deg)
        res = {reg: (np.nanmean(np.abs(e[tag == reg])), np.nanmean(e[tag == reg])) for reg, _, _ in REGIONS}
        report.append((f'{name} {label}', res))
    e, q = errors(best)
    im = Image.fromarray(rgb).convert('RGB')
    d = ImageDraw.Draw(im)
    d.line([tuple(p) for p in q], fill=(230, 60, 156), width=2)
    img_out.append(im)

sheet = Image.new('RGB', (sum(i.width for i in img_out), max(i.height for i in img_out)), 'white')
x = 0
for i in img_out:
    sheet.paste(i, (x, 0)); x += i.width
sheet.save(out)
for name, res in report:
    print(f'{name}: ' + '  '.join(f'{k} {v[0]:.1f}mm ({v[1]:+.1f})' for k, v in res.items()) +
          f'  | rata-rata {np.nanmean([v[0] for v in res.values()]):.1f} mm')
