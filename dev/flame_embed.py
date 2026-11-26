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


def _snap_to_skin(pt, v_skin, f_skin):
    """Snap a 3D target point `pt` to the nearest vertex on FLAME's skin mesh, returning (tri_idx, bary)."""
    j = int(np.argmin(np.linalg.norm(v_skin - pt, axis=1)))
    t = int(np.nonzero((f_skin == j).any(1))[0][0])
    b = (f_skin[t] == j).astype(float)
    return t, b


def main():
    m = flame.model()
    v, f = m['v'].astype(np.float64), m['f']
    v_skin = v[:EYES]
    f_skin_mask = (f < EYES).all(1)
    f_skin_idx = np.nonzero(f_skin_mask)[0]
    f_skin = f[f_skin_mask]
    # Center horizontally on the mean skin symmetry plane so frontal projection hits L/R nostrils & cheeks evenly
    x_mid = 0.5 * (v_skin[:, 0].min() + v_skin[:, 0].max())
    v_ctr = v.copy()
    v_ctr[:, 0] -= x_mid
    r = render(v_ctr, f)
    img = r['img']
    W = img.shape[1]
    lm0 = landmarks.detect(img)
    lm1 = landmarks.detect(img[:, ::-1].copy())
    lm1_orig = lm1.copy()
    lm1_orig[:, 0] = (W - 1) - lm1_orig[:, 0]

    # Discover canonical L/R mirror partners from the flipped MediaPipe run
    d_pair = np.linalg.norm(lm1_orig[:, None, :2] - lm0[None, :, :2], axis=-1)
    partner = d_pair.argmin(1)
    lm = lm0.copy()
    for i in range(468):
        j = int(partner[i])
        if int(partner[j]) == i:
            if i == j:
                lm[i, :2] = 0.5 * (lm0[i, :2] + lm1_orig[i, :2])
            else:
                lm[i, :2] = 0.5 * (lm0[i, :2] + lm1_orig[j, :2])

    tri = np.zeros(468, int)
    bary = np.zeros((468, 3))
    ok = np.zeros(468, bool)
    for i, (x, y) in enumerate(lm[:, :2]):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < r['size'] and 0 <= yi < r['size'] and r['tri_id'][yi, xi] >= 0:
            tri[i], bary[i], ok[i] = r['tri_id'][yi, xi], r['bary'][yi, xi], True
    # the eye outline lands on the eyeballs (they stand in front of the lid rim): moved to the nearest lid vertex, which
    # moves with the face's shape (a render without the eyeballs looked through the socket into the back of the head)
    eye = (f[tri] >= EYES).any(1) & ok
    skin = np.arange(EYES)
    for i in np.nonzero(eye)[0]:
        hit = bary[i] @ v[f[tri[i]]]
        j = skin[np.argmin(np.linalg.norm(v[skin] - hit, axis=1))]
        t = np.nonzero((f == j).any(1) & (f < EYES).all(1))[0][0]
        tri[i], bary[i] = t, (f[t] == j).astype(float)

    # Fix steep-angle ray slips (e.g. nostril wings 48/278 & ears 234/454 where one side hit the front feature
    # and the opposite side slipped 7-34 mm behind onto the cheek/ear): snap the slipped side to the mirror
    # of the front-most consistent hit on FLAME's skin mesh so L0 is strictly bilaterally symmetric!
    EXPLICIT_PAIRS = ((48, 278), (49, 279), (64, 294), (198, 420), (129, 358), (115, 344),
                      (218, 438), (219, 439), (235, 455), (234, 454), (93, 323), (132, 361), (33, 263), (133, 362))
    pairs_to_check = set(EXPLICIT_PAIRS)
    for i in range(468):
        j = int(partner[i])
        if i < j and int(partner[j]) == i:
            pairs_to_check.add((i, j))
    snapped = 0
    for i, j in sorted(pairs_to_check):
        if not (ok[i] and ok[j]):
            continue
        pi = bary[i] @ v_ctr[f[tri[i]]]
        pj = bary[j] @ v_ctr[f[tri[j]]]
        if abs(pi[2] - pj[2]) > 0.0020:
            # Prefer the front-most hit (nose wings/cheeks rather than background cheek/ear behind silhouette)
            if pi[2] >= pj[2]:
                target = np.array([-pi[0], pi[1], pi[2]])
                tk, bk = _snap_to_skin(target, v_ctr[:EYES], f_skin)
                tri[j], bary[j] = int(f_skin_idx[tk]), bk
            else:
                target = np.array([-pj[0], pj[1], pj[2]])
                tk, bk = _snap_to_skin(target, v_ctr[:EYES], f_skin)
                tri[i], bary[i] = int(f_skin_idx[tk]), bk
            snapped += 1

    print(f'{ok.sum()} landmarks on FLAME ({eye.sum()} eye-outline moved, {snapped} asymmetric L/R ray slips fixed)')
    np.savez(flame.DIR / 'mp_embed.npz', tri=tri, bary=bary, ok=ok)


if __name__ == '__main__':
    main()
