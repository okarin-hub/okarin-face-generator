"""Close an open mouth and relax a smile in a photo before the fit.

A face in game stands with the mouth shut; a fit to an open mouth opens the mesh and paints teeth
on the lips. The photo is warped instead: the lower inner lip goes up onto the upper one, and the
lower lip, chin and lower jaw come up by the same gap (the jaw closing), fading out toward the jaw
angles; everything above the mouth stays. The fit then detects landmarks on the closed photo, so
shape and texture agree, and the teeth shrink to the lip line. A smile (corners raised, mouth
stretched wide) is relaxed in the same warp: corners down to the lip line, mouth narrowed.
"""
import cv2
import numpy as np

UPPER_INNER = [191, 80, 81, 82, 13, 312, 311, 310, 415]   # inner lip edges, left to right, paired
LOWER_INNER = [95, 88, 178, 87, 14, 317, 402, 318, 324]
CORNERS = (61, 291)
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
EYES = (33, 263)
OPEN = 0.015  # gap / eye distance above which the mouth counts as open (closed ~0.001; 0.04 left a toothy
              # 0.02 open, and relaxing its smile then parted the lips further: 0.05, a pout in game)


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


def smile(lm):
    """(corner lift, mouth width), in eye distances: how far the mouth corners sit above the middle of
    the lip line, and corner to corner. Neutral ~(-0.01, 0.53), a broad smile ~(0.10, 0.89)."""
    e = np.linalg.norm(lm[EYES[0], :2] - lm[EYES[1], :2])
    mid = (lm[13, 1] + lm[14, 1]) / 2
    return float((mid - lm[list(CORNERS), 1].mean()) / e), float(abs(lm[CORNERS[0], 0] - lm[CORNERS[1], 0]) / e)


FOLDS = ([129, 203, 206, 216, 212], [358, 423, 426, 436, 432])  # nose wing -> past the mouth corner
SMILE = 0.03        # corner lift above which the mouth counts as smiling


def soften_folds(rgb, p, e):
    """A smile's nasolabial folds (dark creases from the nose wings past the mouth corners) taken out of
    the shading: along each fold the brightness at the fold's scale is replaced by a much smoother one;
    the fine detail (pores, stubble) and the colour stay."""
    h, w = rgb.shape[:2]
    band = np.zeros((h, w), np.float32)
    for fold in FOLDS:
        cv2.polylines(band, [np.round(p[fold]).astype(np.int32)], False, 1.0, max(2, int(0.13 * e)), cv2.LINE_AA)
    band = cv2.GaussianBlur(band, (0, 0), max(1.0, 0.03 * e))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]
    fine = cv2.GaussianBlur(L, (0, 0), max(0.8, 0.012 * e))     # below this: skin detail, kept
    broad = cv2.GaussianBlur(L, (0, 0), max(2.0, 0.12 * e))     # the cheek's light without the crease
    lab[:, :, 0] = L + (np.maximum(broad, fine) - fine) * band     # only lifts darks: the highlight above stays
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
NEUTRAL_WIDTH = 0.62  # a smiling mouth is narrowed to at most this (eye distances)


def close(rgb, lm):
    """-> (photo with an open mouth closed and a smile relaxed, True), or (rgb, False) when the mouth
    is neither open nor smiling. Smile: the mouth corners come down to the lip line and the mouth
    narrows to a resting width; the lips follow by how far out they are, the skin just around the
    corners by half."""
    lift, width = smile(lm)
    opened, smiling = openness(lm) >= OPEN, lift >= SMILE
    if not (opened or smiling):
        return rgb, False
    h, w = rgb.shape[:2]
    p = lm[:, :2]
    e = np.linalg.norm(p[EYES[0]] - p[EYES[1]])
    if smiling:
        rgb = soften_folds(rgb, p, e)
    ux, gap = p[UPPER_INNER, 0], np.clip(p[LOWER_INNER, 1] - p[UPPER_INNER, 1], 0, None)
    cx = (p[CORNERS[0], 0] + p[CORNERS[1], 0]) / 2
    mouth_half = abs(p[CORNERS[0], 0] - p[CORNERS[1], 0]) / 2
    face_half = (p[:, 0].max() - p[:, 0].min()) / 2
    lip_y = p[LOWER_INNER, 1].mean()

    # where each landmark goes in the new photo
    q = p.copy()
    if opened:  # lower lip, chin, lower jaw up by the gap; lower inner edge 1 px under the upper one
        below = p[:, 1] > lip_y - 1
        g = np.interp(p[:, 0], ux, gap)
        w_jaw = np.clip(1 - (np.abs(p[:, 0] - cx) - mouth_half) / max(face_half - mouth_half, 1), 0, 1)
        q[below, 1] -= (g * w_jaw)[below]
        q[LOWER_INNER, 1] = p[UPPER_INNER, 1] + 1
    if smiling:
        x = (p[:, 0] - cx) / max(mouth_half, 1)                       # -1 .. 1 corner to corner
        near = np.linalg.norm(p[:, None] - p[list(CORNERS)][None], axis=-1).min(1) < 0.18 * e
        wgt = np.where(np.isin(np.arange(468), LIPS), 1.0, np.where(near, 0.5, 0.0))
        down = (lift * e) * np.clip(x, -1, 1) ** 2                    # corners down to the lip line
        inward = 0.5 * max(mouth_half - NEUTRAL_WIDTH * e / 2, 0) * np.clip(x, -1, 1)  # half way: lips squeezed
        q[:, 1] += wgt * down
        q[:, 0] -= wgt * inward

    # controls in the new photo: (where, source - where); backward map for cv2.remap
    dst, d = list(q), list(p - q)
    for t in np.linspace(0, 1, 9):  # image border stays
        for b in ((t * (w - 1), 0), (t * (w - 1), h - 1), (0, t * (h - 1)), (w - 1, t * (h - 1))):
            dst.append(b)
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
    # filled in from the lips / skin around: what is left of the teeth (the inner-lip outline is only
    # roughly where the lips are: the open mouth's area, warped the same way and a little wider) and the
    # deep shadows of a smile's corners, which dragged along read as dark blots
    hole = np.zeros((h, w), np.uint8)
    if opened:
        ring = np.vstack([p[[78] + UPPER_INNER + [308]], p[LOWER_INNER[::-1]]])
        cv2.fillPoly(hole, [np.round(ring).astype(np.int32)], 255)
        hole = cv2.remap(hole, mx, my, cv2.INTER_LINEAR)
        k = max(3, int(round(w / 170)) | 1)
        hole = cv2.dilate((hole > 20).astype(np.uint8) * 255, np.ones((k, k), np.uint8))
    if smiling:  # near the corners, what is much darker than the lips
        lips = np.zeros((h, w), np.uint8)
        cv2.fillPoly(lips, [np.round(q[[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0,
                                        37, 39, 40, 185]]).astype(np.int32)], 1)
        L = out.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        ref = np.median(L[lips > 0]) if lips.any() else L.mean()
        near = np.zeros((h, w), np.uint8)
        for c in CORNERS:
            cv2.circle(near, tuple(int(v) for v in np.round(q[c])), max(3, int(0.13 * e)), 1, -1)
        dark = ((L < 0.72 * ref) & (near > 0)).astype(np.uint8) * 255
        hole |= cv2.dilate(dark, np.ones((3, 3), np.uint8), iterations=max(1, w // 300))
    out = cv2.inpaint(np.ascontiguousarray(out), hole, max(3, w // 100), cv2.INPAINT_TELEA)
    if not opened:
        return out, True
    # a closed mouth shows a thin shaded line where the lips meet (the upper inner edge, where it went)
    seam = np.zeros((h, w), np.float32)
    line = q[[78] + UPPER_INNER + [308]] + (0, 0.5)
    cv2.polylines(seam, [np.round(line * 4).astype(np.int32)], False, 1.0, max(1, round(w / 500)),
                  cv2.LINE_AA, shift=2)
    seam = cv2.GaussianBlur(seam, (0, 0), max(0.7, w / 700))
    out = np.clip(out * (1 - 0.25 * seam[..., None] / max(seam.max(), 1e-6)), 0, 255).astype(np.uint8)
    return out, True
