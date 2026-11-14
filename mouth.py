"""Close an open mouth in a photo (smile with teeth, talking) before the fit.

A face in game stands with the mouth shut; a fit to an open mouth opens the mesh and paints teeth
on the lips. The photo is warped instead: the lower inner lip goes up onto the upper one, and the
lower lip, chin and lower jaw come up by the same gap (the jaw closing), fading out toward the jaw
angles; everything above the mouth stays. The fit then detects landmarks on the closed photo, so
shape and texture agree, and the teeth shrink to the lip line.
"""
import cv2
import numpy as np

UPPER_INNER = [191, 80, 81, 82, 13, 312, 311, 310, 415]   # inner lip edges, left to right, paired
LOWER_INNER = [95, 88, 178, 87, 14, 317, 402, 318, 324]
CORNERS = (61, 291)
EYES = (33, 263)
OPEN = 0.04  # gap / eye distance above which the mouth counts as open


def tps(centers, values, smooth=1e-7):
    """2D thin-plate spline (r^2 log r + affine) through centers -> values; returns f(points)."""
    def kern(a, b):
        r2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return 0.5 * r2 * np.log(r2 + 1e-12)
    n = len(centers)
    P = np.hstack([np.ones((n, 1)), centers])
    A = np.block([[kern(centers, centers) + smooth * np.eye(n), P], [P.T, np.zeros((3, 3))]])
    coef = np.linalg.solve(A, np.vstack([values, np.zeros((3, values.shape[1]))]))

    def f(pts):
        out = np.empty((len(pts), values.shape[1]))
        for k in range(0, len(pts), 4096):  # kernel matrix in chunks
            q = pts[k:k + 4096]
            out[k:k + 4096] = kern(q, centers) @ coef[:n] + np.hstack([np.ones((len(q), 1)), q]) @ coef[n:]
        return out
    return f


def openness(lm):
    """Mean gap between the inner lips, in eye distances (closed ~0, a toothy smile ~0.1+)."""
    gap = lm[LOWER_INNER, 1] - lm[UPPER_INNER, 1]
    return float(np.clip(gap, 0, None).mean() / np.linalg.norm(lm[EYES[0], :2] - lm[EYES[1], :2]))


def close(rgb, lm):
    """-> (photo with the mouth closed, True), or (rgb, False) when it is not open."""
    if openness(lm) < OPEN:
        return rgb, False
    h, w = rgb.shape[:2]
    p = lm[:, :2]
    ux, gap = p[UPPER_INNER, 0], np.clip(p[LOWER_INNER, 1] - p[UPPER_INNER, 1], 0, None)
    cx = (p[CORNERS[0], 0] + p[CORNERS[1], 0]) / 2
    mouth_half = abs(p[CORNERS[0], 0] - p[CORNERS[1], 0]) / 2
    face_half = (p[:, 0].max() - p[:, 0].min()) / 2
    lip_y = p[LOWER_INNER, 1].mean()

    # controls in the closed photo: (where, source - where); backward map for cv2.remap
    dst, d = [], []
    below = p[:, 1] > lip_y - 1
    below[LOWER_INNER] = False
    g = np.interp(p[:, 0], ux, gap)
    w_jaw = np.clip(1 - (np.abs(p[:, 0] - cx) - mouth_half) / max(face_half - mouth_half, 1), 0, 1)
    for i in range(468):
        if i in LOWER_INNER:
            continue
        if below[i]:  # lower lip, chin, lower jaw: up by the gap
            s = g[i] * w_jaw[i]
            dst.append((p[i, 0], p[i, 1] - s))
            d.append((0, s))
        else:
            dst.append(p[i])
            d.append((0, 0))
    for j, i in enumerate(LOWER_INNER):  # lower inner edge meets the upper one, 1 px below it
        dst.append((p[i, 0], p[UPPER_INNER[j], 1] + 1))
        d.append(tuple(p[i] - (p[i, 0], p[UPPER_INNER[j], 1] + 1)))
    for t in np.linspace(0, 1, 9):  # image border stays
        for q in ((t * (w - 1), 0), (t * (w - 1), h - 1), (0, t * (h - 1)), (w - 1, t * (h - 1))):
            dst.append(q)
            d.append((0, 0))
    dst, d = np.array(dst, np.float64), np.array(d, np.float64)

    field = tps(dst / w, d / w)
    step = 4
    gy, gx = np.mgrid[0:h:step, 0:w:step]
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    off = field(grid / w).reshape(gy.shape + (2,)) * w
    off = cv2.resize(off.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = xx + off[..., 0], yy + off[..., 1]
    out = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # what is left of the teeth (the inner-lip outline is only roughly where the lips are): the open
    # mouth's area, warped the same way and a little wider, filled in from the lips around it
    hole = np.zeros((h, w), np.uint8)
    ring = np.vstack([p[[78] + UPPER_INNER + [308]], p[LOWER_INNER[::-1]]])
    cv2.fillPoly(hole, [np.round(ring).astype(np.int32)], 255)
    hole = cv2.remap(hole, mx, my, cv2.INTER_LINEAR)
    k = max(3, int(round(w / 170)) | 1)
    hole = cv2.dilate((hole > 20).astype(np.uint8) * 255, np.ones((k, k), np.uint8))
    out = cv2.inpaint(np.ascontiguousarray(out), hole, max(3, w // 100), cv2.INPAINT_TELEA)
    # a closed mouth shows a thin shaded line where the lips meet (the upper inner edge)
    seam = np.zeros((h, w), np.float32)
    line = p[[78] + UPPER_INNER + [308]] + (0, 0.5)
    cv2.polylines(seam, [np.round(line * 4).astype(np.int32)], False, 1.0, max(1, round(w / 500)),
                  cv2.LINE_AA, shift=2)
    seam = cv2.GaussianBlur(seam, (0, 0), max(0.7, w / 700))
    out = np.clip(out * (1 - 0.25 * seam[..., None] / max(seam.max(), 1e-6)), 0, 255).astype(np.uint8)
    return out, True
