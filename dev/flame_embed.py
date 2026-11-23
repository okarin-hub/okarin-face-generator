"""Where MediaPipe's 468 landmarks sit on FLAME: render the mean head (skin colour, white eyeballs), find the
landmarks, keep each one's (triangle, barycentric) on the mesh -> models/flame/mp_embed.npz (flame.py).

usage: .venv/Scripts/python.exe dev/flame_embed.py
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import flame  # noqa: E402
import landmarks  # noqa: E402
import raster  # noqa: E402

EYES = 3931   # FLAME vertices from here on are the two eyeballs


def render(v, f):
    tex = np.array([[[205, 160, 135], [240, 240, 240]]], np.uint8)
    uvs = np.where((np.arange(len(v)) >= EYES)[:, None], [[0.75, 0.5]], [[0.25, 0.5]])
    return raster.render(v, uvs, f, tex)


def main():
    m = flame.model()
    v, f = m['v'].astype(np.float64), m['f']
    r = render(v, f)
    lm = landmarks.detect(r['img'])
    tri = np.zeros(468, int)
    bary = np.zeros((468, 3))
    ok = np.zeros(468, bool)
    for i, (x, y) in enumerate(lm[:, :2].astype(int)):
        if 0 <= x < r['size'] and 0 <= y < r['size'] and r['tri_id'][y, x] >= 0:
            tri[i], bary[i], ok[i] = r['tri_id'][y, x], r['bary'][y, x], True
    # the eye outline lands on the eyeballs (they stand in front of the lid rim): moved to the nearest lid vertex, which
    # moves with the face's shape (a render without the eyeballs looked through the socket into the back of the head)
    eye = (f[tri] >= EYES).any(1) & ok
    skin = np.arange(EYES)
    for i in np.nonzero(eye)[0]:
        hit = bary[i] @ v[f[tri[i]]]
        j = skin[np.argmin(np.linalg.norm(v[skin] - hit, axis=1))]
        t = np.nonzero((f == j).any(1) & (f < EYES).all(1))[0][0]
        tri[i], bary[i] = t, (f[t] == j).astype(float)
    print(f'{ok.sum()} landmarks on FLAME ({eye.sum()} eye-outline ones moved off the eyeballs onto the lids)')
    np.savez(flame.DIR / 'mp_embed.npz', tri=tri, bary=bary, ok=ok)


if __name__ == '__main__':
    main()
