"""Face outline (silhouette) constraints from turned photos: 3/4 views and 90-degree profiles.

Landmarks tell where features are, not how far the face sticks out; the outline against the
background does. For each turned photo the reshaped mesh is projected through that photo's camera,
and on the side the face points to (far cheek / jaw at 3/4, forehead -> nose -> lips -> chin in
profile) its outline is compared row by row with the person's outline in the photo (MediaPipe
segmentation, rows whose edge is skin only). The horizontal gaps become small 3D corrections that
are handed to the nearby landmarks, so the rest of the pipeline (RBF field, sliders, GUI live
re-solve, fit cache) is unchanged. fit.solve() repeats this a few times.

Cameras: 3/4 photos use the affine camera fitted from their landmarks; profiles (MediaPipe can't
read them) get one by search: side view, head tilt, scale and position, with the nose tip as anchor.
"""
import numpy as np
import raster

BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN = 0, 1, 2, 3
SIGMA = 0.008      # m, how far a silhouette gap spreads to landmarks
DAMP = 0.8         # per iteration, avoids overshoot
MAX_STEP = 0.006   # m, largest correction per landmark per iteration


def segment(rgb):
    """(person, skin) bool masks of a photo."""
    import hairmatch
    person = 1 - hairmatch.segment(rgb, BACKGROUND) > 0.5
    skin = (hairmatch.segment(rgb, FACE_SKIN) + hairmatch.segment(rgb, BODY_SKIN)) > 0.5
    return person, skin


def classify(rgb):
    """'front' / 'turned' (MediaPipe usable), 'profile' (side view: outline only) or 'back'.
    Returns (kind, landmarks or None, side) with side -1 = face points to image left, +1 right."""
    import landmarks
    person, skin = segment(rgb)
    try:
        lm = landmarks.detect(rgb)
        t = frontal(lm)
        if -0.1 < t < 1.1:
            return ('front' if 0.35 < t < 0.65 else 'turned'), lm, (-1 if t < 0.5 else 1)
    except ValueError:
        pass
    import hairmatch
    top = int(person.shape[0] * 0.6)                       # head, above the shoulders
    face = hairmatch.segment(rgb, FACE_SKIN)[:top] > 0.5   # face skin only (not neck / ears' body skin)
    head_x = np.nonzero(person[:top])[1]
    fx = np.nonzero(face)[1]
    if not len(head_x) or len(fx) < 0.01 * face.size:
        return 'back', None, 0
    off = (fx.mean() - head_x.mean()) / (np.ptp(head_x) + 1e-9)
    if abs(off) < 0.08:                                    # skin on both sides (ears), no face: back view
        return 'back', None, 0
    return 'profile', None, (-1 if off < 0 else 1)


def frontal(lm):
    """Nose position between the cheeks: 0.5 = looking straight at the camera."""
    return float((lm[1, 0] - lm[234, 0]) / (lm[454, 0] - lm[234, 0] + 1e-9))


def split_sheet(rgb):
    """A contact sheet (several shots of one person in one image) -> one crop per head, in reading
    order; a normal photo -> [rgb]. Heads = connected hair + face-skin regions of the segmentation.
    shortcut: a photo with two people side by side is split too; fine for face photos of one player."""
    import cv2
    import hairmatch
    head = ((hairmatch.segment(rgb, HAIR) + hairmatch.segment(rgb, FACE_SKIN)) > 0.5).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(head, connectivity=8)
    boxes = [st[i, :4] for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.01 * head.size]
    if len(boxes) < 2:
        return [rgb]
    h_img, w_img = head.shape
    rows = sorted(boxes, key=lambda b: (b[1] + b[3] / 2))
    line_h = np.median([b[3] for b in boxes])
    order = sorted(rows, key=lambda b: (round((b[1] + b[3] / 2) / line_h), b[0]))  # rows, then left to right
    crops = []
    for x, y, w, h in order:
        x0, x1 = max(0, int(x - 0.35 * w)), min(w_img, int(x + 1.35 * w))
        y0, y1 = max(0, int(y - 0.15 * h)), min(h_img, int(y + 1.9 * h))   # head + neck and shoulders
        crops.append(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    return crops


def photo_edges(person, skin, side, rows):
    """Outline x of the photo per row (NaN where the edge is not skin, e.g. hair or clothes)."""
    w = person.shape[1]
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        if not 0 <= r < person.shape[0]:
            continue
        cols = np.nonzero(person[r])[0]
        if not len(cols):
            continue
        x = cols.min() if side < 0 else cols.max()
        inner = min(max(x - 2 * side, 0), w - 1)
        if skin[r, inner]:
            out[i] = x
    return out


def model_edges(pix, depth, tris, base_verts, side, rows, size):
    """Outline x of the projected mesh per row, and the base-mesh surface point at that outline."""
    tid, bary = raster.rasterize_fast(pix[:, 0], pix[:, 1], depth, tris, size)
    xs = np.full(len(rows), np.nan)
    pts = np.full((len(rows), 3), np.nan)
    for i, r in enumerate(rows):
        if not 0 <= r < size:
            continue
        cols = np.nonzero(tid[r] >= 0)[0]
        if not len(cols):
            continue
        x = cols.min() if side < 0 else cols.max()
        xs[i] = x
        pts[i] = bary[r, x] @ base_verts[tris[tid[r, x]]]
    return xs, pts


def view_corrections(b, deformed, M, rgb, side, rows, front_z):
    """3/4 view with affine camera M (2x4): base-mesh points + 3D correction vectors (m)."""
    person, skin = segment(rgb)
    pix = np.hstack([deformed, np.ones((len(deformed), 1))]) @ M.T
    toward = np.cross(M[0, :3], M[1, :3])
    size = int(max(*rgb.shape[:2], pix[:, 0].max() + 2, pix[:, 1].max() + 2))
    xm, pts = model_edges(pix, deformed @ toward, b['tris'], b['verts'], side, rows, size)
    xp = photo_edges(person, skin, side, rows)
    use = ~np.isnan(xm) & ~np.isnan(xp) & (pts[:, 2] > front_z)   # skip ears / back of the head
    gap = (xp - xm)[use]                                              # px, + = photo further right
    step = np.linalg.pinv(M[:, :3]) @ np.array([1.0, 0.0])            # model vector for +1 px in x
    return pts[use], gap[:, None] * step[None]


def profile_camera(deformed, side, nose_idx, rgb, s_front, person, skin, tilts=np.arange(-20, 20.5, 1.0),
                   scales=np.arange(0.8, 1.26, 0.025)):
    """Side-view camera for a profile photo by search: head tilt (in-plane), scale (around the
    front photo's), nose tip on the photo's most protruding point. -> (M 2x4, rows used) or None."""
    h = rgb.shape[0]
    rows = np.arange(int(h * 0.15), int(h * 0.7))
    xp = photo_edges(person, skin, side, rows)
    if np.isnan(xp).mean() > 0.8:
        return None
    pr = np.nanargmin(-side * xp)                                    # photo nose tip row
    best = None
    u, v = side * deformed[:, 2], -deformed[:, 1]                    # side view, metres
    for deg in tilts:
        t = np.radians(deg)
        uu = u * np.cos(t) - v * np.sin(t)
        vv = u * np.sin(t) + v * np.cos(t)
        n_u, n_v = uu[nose_idx].mean(), vv[nose_idx].mean()
        for k in scales:
            s = s_front * k
            px = (uu - n_u) * s + xp[pr]
            py = (vv - n_v) * s + rows[pr]
            # quick outline of the projected vertices (dense mesh: vertices are enough to score)
            ri = np.round(py).astype(int)
            sel = (ri >= rows[0]) & (ri <= rows[-1])
            edge = np.full(len(rows), np.nan)
            order = np.argsort(-side * px[sel])
            r_sel, x_sel = ri[sel][order], px[sel][order]
            first = np.unique(r_sel, return_index=True)[1]
            edge[r_sel[first] - rows[0]] = x_sel[first]
            e = np.abs(edge - xp)
            score = np.nanmean(e) if np.isfinite(e).sum() > 30 else np.inf
            if best is None or score < best[0]:
                best = (score, deg, s, n_u, n_v)
    if best is None or not np.isfinite(best[0]):
        return None
    _, deg, s, n_u, n_v = best
    t = np.radians(deg)
    # pixel = s * R(t) @ (side*z, -y) + offset, as a 2x4 affine camera on model coordinates
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = s * R @ np.array([[0, 0, side], [0, -1, 0]], float)
    off = np.array([xp[pr], rows[pr]]) - s * np.array([n_u, n_v])
    return np.hstack([A, off[:, None]]), deg


def underjaw_corrections(b, deformed, M, rgb, side, chin_xy, face_px, front_z):
    """Side view: the jaw's underside, chin -> throat. Per image column between the chin and the
    throat, the lowest skin row above the air gap under the jaw, photo vs mesh; vertical gaps become
    3D corrections (camera's image-y direction). -> (base points, vectors)."""
    person, skin = segment(rgb)
    h, w = person.shape
    pix = np.hstack([deformed, np.ones((len(deformed), 1))]) @ M.T
    size = int(max(h, w, pix[:, 0].max() + 2, pix[:, 1].max() + 2))
    tid, bary = raster.rasterize_fast(pix[:, 0], pix[:, 1], deformed[:, 0] * -side, b['tris'], size)
    model = (tid >= 0)[:h, :w]
    cx, cy = int(chin_xy[0]), int(chin_xy[1])
    y0, y1 = max(cy - int(0.08 * face_px), 0), min(cy + int(0.5 * face_px), h)
    # throat: the most posterior front-edge point below the chin
    rows = np.arange(cy + int(0.15 * face_px), y1)
    fx = photo_edges(person, np.ones_like(skin), side, rows)
    if np.isnan(fx).all():
        return np.zeros((0, 3)), np.zeros((0, 3))
    throat_x = int(np.nanmax(fx) if side < 0 else np.nanmin(fx))
    cols = range(min(cx, throat_x) + 3, max(cx, throat_x) - 3)

    def bottom(mask, c):
        col = mask[y0:y1, c]
        if not col[:max(1, int(0.08 * face_px))].any():
            return None
        gap = np.nonzero(~col)[0]
        gap = gap[gap > np.argmax(col)]
        return y0 + gap[0] - 1 if len(gap) else None
    pts, vecs = [], []
    step = np.linalg.pinv(M[:, :3]) @ np.array([0.0, 1.0])            # model vector for +1 px in y
    for c in cols:
        if not 0 <= c < w:
            continue
        yp, ym = bottom(person, c), bottom(model, c)
        if yp is None or ym is None or abs(yp - ym) > 0.12 * face_px:
            continue
        p = bary[ym, c] @ b['verts'][b['tris'][tid[ym, c]]]
        if p[2] < front_z:
            continue
        pts.append(p)
        vecs.append((yp - ym) * step)
    return np.array(pts).reshape(-1, 3), np.array(vecs).reshape(-1, 3)


def ear_offset(P, b_verts, deformed, M, rgb, side, face_px):
    """Side view: where the ear is. The ear shows as the face-skin bump reaching back into the hair;
    its back edge and height are compared with the mesh's ear (shape.ear_weight) through the same
    camera. -> (ear index 0/1 = negative / positive x, 3D shift in m) or None."""
    import hairmatch
    import shape
    ew, sgn = shape.ear_weight(P, b_verts)
    k = 1 if side < 0 else 0                     # the camera sees the ear on its own side
    ear = ew > 0.7
    ear &= (sgn > 0) if k == 1 else (sgn < 0)
    if ear.sum() < 30:
        return None
    pix = np.hstack([deformed[ear], np.ones((ear.sum(), 1))]) @ M.T
    back = -side * pix[:, 0]                     # posterior image direction
    m_back = back.max()
    m_rows = pix[back > m_back - 0.06 * face_px, 1]
    m_mid = (m_rows.min() + m_rows.max()) / 2
    face = hairmatch.segment(rgb, FACE_SKIN) > 0.5
    lo, hi = int(pix[:, 1].min() - 0.1 * face_px), int(pix[:, 1].max() + 0.1 * face_px)
    rows, ext = [], []
    for r in range(max(lo, 0), min(hi, face.shape[0])):
        cols = np.nonzero(face[r])[0]
        if len(cols):
            rows.append(r)
            ext.append((-side * cols).max())
    if len(rows) < 10:
        return None
    rows, ext = np.array(rows), np.array(ext)
    p_back = ext.max()
    cluster = rows[ext > p_back - 0.06 * face_px]
    p_mid = (cluster.min() + cluster.max()) / 2
    dx_img = -side * (p_back - m_back)
    shift = np.linalg.pinv(M[:, :3]) @ np.array([dx_img, p_mid - m_mid])
    shift[0] = 0.0                               # side view: no depth information about the ear's x
    if np.linalg.norm(shift) > 0.045:            # implausible: not the ear
        return None
    return k, shift


def ear_back(P, b_verts, deformed, M, rgb, side, face_px):
    """Back edge of the ear in a side photo and on the mesh, through camera M:
    -> (photo (x, y), mesh (x, y)) in pixels, or None when the photo's ear can't be found."""
    import hairmatch
    import shape
    ew, sgn = shape.ear_weight(P, b_verts)
    k = 1 if side < 0 else 0                     # the camera sees the ear on its own side
    ear = (ew > 0.7) & ((sgn > 0) if k == 1 else (sgn < 0))
    if ear.sum() < 30:
        return None
    pix = np.hstack([deformed[ear], np.ones((ear.sum(), 1))]) @ M.T
    back = -side * pix[:, 0]                     # posterior image direction
    m_back = back.max()
    m_rows = pix[back > m_back - 0.06 * face_px, 1]
    face = hairmatch.segment(rgb, FACE_SKIN) > 0.5
    lo, hi = int(pix[:, 1].min() - 0.25 * face_px), int(pix[:, 1].max() + 0.25 * face_px)
    rows, ext = [], []
    for r in range(max(lo, 0), min(hi, face.shape[0])):
        cols = np.nonzero(face[r])[0]
        if len(cols):
            rows.append(r)
            ext.append((-side * cols).max())
    if len(rows) < 10:
        return None
    rows, ext = np.array(rows), np.array(ext)
    cluster = rows[ext > ext.max() - 0.06 * face_px]
    return (np.array([-side * ext.max(), cluster.mean()]),
            np.array([-side * m_back, (m_rows.min() + m_rows.max()) / 2]))


def anchored_profile_camera(P, b_verts, deformed, side, nose_idx, rgb, s_front, person, skin):
    """Side-view camera whose head tilt comes from two rigid points, nose tip and ear, not from the
    face outline: fitting the tilt to the outline hid real shape (a forehead sloping back / a chin
    forward looked like a raised head; the ears then sat ~2 cm off). Falls back to a level head
    when the ear isn't found. -> (M, tilt deg, ear found) or None."""
    # shortcut: assumes the side photo was shot like the front one (scale within 10%); photos from
    # different shoots would need a scale anchor of their own (e.g. eye or ear height)
    near = np.arange(0.9, 1.101, 0.0125)
    cam = profile_camera(deformed, side, nose_idx, rgb, s_front, person, skin, tilts=np.array([0.0]), scales=near)
    if cam is None:
        return None
    M, _ = cam
    nose_px = np.hstack([deformed[nose_idx].mean(0), 1.0]) @ M.T
    e = ear_back(P, b_verts, deformed, M, rgb, side, 0.12 * np.linalg.norm(M[1, :3]))
    if e is None:
        return M, 0.0, False
    photo_nose = np.array([M[0] @ np.hstack([deformed[nose_idx].mean(0), 1.0]), nose_px[1]])
    a_p = np.degrees(np.arctan2(*(e[0] - photo_nose)[::-1]))
    a_m = np.degrees(np.arctan2(*(e[1] - photo_nose)[::-1]))
    tilt = float(np.clip(side * -(a_p - a_m), -15, 15))  # rotation that brings the mesh ear's direction onto the photo's
    cam = profile_camera(deformed, side, nose_idx, rgb, s_front, person, skin, tilts=np.array([round(tilt)]),
                         scales=near)
    return (cam[0], cam[1], True) if cam else (M, 0.0, True)


def spread(P_ok, pts, vecs):
    """Silhouette corrections at outline points -> per-landmark corrections (Gaussian average,
    strength fading with distance, so landmarks far from any outline get nothing)."""
    if not len(pts):
        return np.zeros_like(P_ok)
    d2 = ((P_ok[:, None] - pts[None]) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * SIGMA ** 2))
    tot = w.sum(1, keepdims=True)
    corr = (w @ vecs) / np.maximum(tot, 1e-9) * np.clip(tot / 3, 0, 1)
    n = np.linalg.norm(corr, axis=1, keepdims=True)
    return corr * np.minimum(1, MAX_STEP / np.maximum(n, 1e-12))


if __name__ == '__main__':  # self-check of spread(): near landmarks follow, far ones stay
    P = np.array([[0, 0, 0], [0.002, 0, 0], [0.05, 0, 0]], float)
    pts = np.stack([np.zeros(15), np.linspace(-0.007, 0.007, 15), np.zeros(15)], 1)  # an outline, ~1 mm apart
    vecs = np.tile([0, 0, 0.002], (15, 1))
    c = spread(P, pts, vecs)
    assert abs(c[0, 2] - 0.002) < 1e-4 and c[2, 2] < 1e-6, c
    print('silhouette self-check ok')
