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


def _head_top_cut(person):
    """Dynamic bottom row of the head band (adapts cleanly to tight headshots AND wide torso shots)."""
    h, _ = person.shape
    ys = np.nonzero(person.any(1))[0]
    if not len(ys):
        return int(h * 0.6)
    y0 = int(ys[0])
    # Measure head width in the upper 20% of the person mask (above shoulders)
    y_probe = min(h, y0 + max(16, int((ys[-1] - y0) * 0.25)))
    xs = np.nonzero(person[y0:y_probe])[1]
    if not len(xs):
        return int(h * 0.6)
    head_w = float(np.percentile(xs, 98) - np.percentile(xs, 2))
    cut = y0 + int(1.45 * head_w)
    return int(np.clip(cut, int(h * 0.45), int(h * 0.90)))


def classify(rgb):
    """'front' / 'turned' (MediaPipe usable), 'profile' (side view: outline only) or 'back'.
    Returns (kind, landmarks or None, side) with side -1 = face points to image left, +1 right."""
    import landmarks
    person, skin = segment(rgb)
    try:
        lm = landmarks.detect(rgb)
        t = frontal(lm)
        # MediaPipe occasionally hallucinates a collapsed face mesh on a 75-90 deg side profile:
        # require BOTH sane ear-span AND non-collapsed inter-eye width relative to face height AND both eyes visible!
        eye_dist = float(np.linalg.norm(lm[33, :2] - lm[263, :2]))
        face_h = max(float(lm[152, 1] - 0.5 * (lm[105, 1] + lm[334, 1])), 1e-6)
        eye_w_r = float(np.linalg.norm(lm[33, :2] - lm[133, :2]))
        eye_w_l = float(np.linalg.norm(lm[263, :2] - lm[362, :2]))
        eye_sym = min(eye_w_r, eye_w_l) / max(eye_w_r, eye_w_l, 1e-6)
        span = abs(lm[454, 0] - lm[234, 0]) / max(eye_dist, 1e-6)
        if (0.05 < t < 0.95 and span > 1.28 and (eye_dist / face_h) > 0.38 and eye_sym > 0.28
                and face_share(rgb, lm) >= MIN_FACE_SKIN):
            return ('front' if 0.35 < t < 0.65 else 'turned'), lm, (-1 if t < 0.5 else 1)
    except ValueError:
        pass
    import hairmatch
    top = _head_top_cut(person)                            # dynamic head band, works on tight headshots & wide shots
    face = hairmatch.segment(rgb, FACE_SKIN)[:top] > 0.5   # face skin only (not neck / ears' body skin)
    head_x = np.nonzero(person[:top])[1]
    fx = np.nonzero(face)[1]
    if not len(head_x) or len(fx) < 0.008 * face.size:
        return 'back', None, 0
    off = (fx.mean() - head_x.mean()) / (np.ptp(head_x) + 1e-9)
    if abs(off) < 0.08:                                    # skin on both sides (ears), no face: back view
        return 'back', None, 0
    return 'profile', None, (-1 if off < 0 else 1)


# a front photo good enough for the texture (calibrated on dev/testset: the faces that came out worst were these)
MIN_EYE_PX = 80      # px between the outer eye corners: below it the texture is soft
MIN_SHARP = 50       # variance of the Laplacian of the face at 256 px wide: below it the photo is blurred
MAX_LIGHT = 0.2      # left / right cheek lightness difference: above it one side is in shadow
MAX_OFF = 0.08       # |frontal - 0.5|: above it the head is turned


MIN_FACE_SKIN = 0.5   # share of the landmark face oval the segmenter calls face skin: photos 0.92-1.00, a drawing 0.00


def face_share(rgb, lm):
    """How much of the landmark face oval is face skin to the segmenter: MediaPipe's landmarker also puts a face on
    a drawing or a pattern (a tattoo design, QC: a broken head came out of it)."""
    import cv2
    import hairmatch
    import texproj
    m = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(lm[texproj.FACE_OVAL, :2]).astype(np.int32)), 1)
    return float((hairmatch.segment(rgb, FACE_SKIN) > 0.5)[m > 0].mean()) if m.any() else 0.0


def check_face(rgb, lm):
    """Stops a generate on a photo with no person's face in it (face_share), with a message the GUI log shows."""
    if face_share(rgb, lm) < MIN_FACE_SKIN:
        raise SystemExit('ERROR: foto ini tidak berisi wajah orang (gambar / desain?) - pilih foto wajah pemain. '
                         '/ This photo has no person\'s face in it - choose a face photo.')


def quality(rgb, lm):
    """Warnings about a front photo for the texture: 'noface' (no person's face: a drawing), 'small' (low resolution
    face), 'blur', 'light' (one side in shadow), 'turned' (not looking straight at the camera). [] = fine."""
    import cv2
    if face_share(rgb, lm) < MIN_FACE_SKIN:
        return ['noface']
    eye = float(np.linalg.norm(lm[33, :2] - lm[263, :2]))
    out = []
    if eye < MIN_EYE_PX:
        out.append('small')
    x0, y0 = np.maximum(lm[:, :2].min(0), 0).astype(int)
    x1, y1 = lm[:, :2].max(0).astype(int)
    g = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    if g.size and g.shape[1] > 8:
        g = cv2.resize(g, (256, max(int(256 * g.shape[0] / g.shape[1]), 8)))
        if cv2.Laplacian(g, cv2.CV_32F).var() < MIN_SHARP:
            out.append('blur')
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    r = max(int(eye * 0.12), 3)
    cheeks = []
    for i in (50, 280):   # cheek centres
        x, y = lm[i, :2].astype(int)
        p = L[max(y - r, 0):y + r, max(x - r, 0):x + r]
        cheeks.append(float(p.mean()) if p.size else 0.0)
    if max(cheeks) > 0 and abs(cheeks[0] - cheeks[1]) / max(cheeks) > MAX_LIGHT:
        out.append('light')
    if abs(frontal(lm) - 0.5) > MAX_OFF:
        out.append('turned')
    return out


def frontal(lm):
    """Nose position between the cheeks: 0.5 = looking straight at the camera."""
    return float((lm[1, 0] - lm[234, 0]) / (lm[454, 0] - lm[234, 0] + 1e-9))


def split_sheet(rgb):
    """A contact sheet (several shots of one person in one image) -> one crop per head, in reading
    order; a normal photo -> [rgb]. Heads = connected hair + face-skin regions of the segmentation.
    Clamps each crop strictly inside its own grid cell (detecting white/black/solid divider bars and
    midpoint gaps between rows & columns) so adjacent panels' borders or heads never bleed in."""
    import cv2
    import hairmatch
    head = ((hairmatch.segment(rgb, HAIR) + hairmatch.segment(rgb, FACE_SKIN)) > 0.5).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(head, connectivity=8)
    boxes = [st[i, :4] for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.01 * head.size]
    if len(boxes) < 2:
        return [rgb]
    h_img, w_img = head.shape
    line_h = float(np.median([b[3] for b in boxes]))
    # Group boxes into reading-order rows (cluster vertical centers within 0.55 * line_h)
    by_y = sorted(boxes, key=lambda b: b[1] + 0.5 * b[3])
    row_groups = []
    for b in by_y:
        cy = b[1] + 0.5 * b[3]
        if not row_groups or abs(cy - np.mean([q[1] + 0.5 * q[3] for q in row_groups[-1]])) > 0.55 * line_h:
            row_groups.append([b])
        else:
            row_groups[-1].append(b)
    for rg in row_groups:
        rg.sort(key=lambda b: b[0])

    # Detect crisp horizontal divider bars between adjacent rows (or safe vertical cell bounds)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    row_bounds = [0]
    row_has_bar = False
    for r_i in range(len(row_groups) - 1):
        # Upper row's head bottom to lower row's head top
        ya = max(int(b[1] + b[3]) for b in row_groups[r_i])
        yb = min(int(b[1]) for b in row_groups[r_i + 1])
        if yb > ya + 6:
            # Prefer a uniform solid divider line (white/black/gray stripe across >=80% width)
            strip_std = gray[ya:yb, :].std(axis=1)
            j_min = int(np.argmin(strip_std))
            if float(strip_std[j_min]) < 12.0:
                row_has_bar = True
                lo_b = hi_b = j_min
                while lo_b > 0 and strip_std[lo_b - 1] < 16.0:
                    lo_b -= 1
                while hi_b + 1 < len(strip_std) and strip_std[hi_b + 1] < 16.0:
                    hi_b += 1
                a_b, b_b = ya + lo_b, ya + hi_b + 1
                if (b_b - a_b) > 20:
                    # Wide uniform studio background gap: snap to equal-grid line if inside gap, else midpoint!
                    gy = int(round((r_i + 1) * h_img / len(row_groups)))
                    cut = gy if a_b <= gy <= b_b else (a_b + b_b) // 2
                    a_b, b_b = cut - 4, cut + 4
                row_bounds.append((a_b, b_b))
            else:
                cut = max(ya + 4, yb - max(6, int(0.06 * line_h)))
                row_bounds.append((cut, cut))
        else:
            mid = (ya + yb) // 2
            row_bounds.append((mid, mid))
    row_bounds.append(h_img)

    crops = []
    for r_i, rg in enumerate(row_groups):
        cy0 = 0 if r_i == 0 else row_bounds[r_i][1] + 3
        cy1 = h_img if r_i == len(row_groups) - 1 else row_bounds[r_i + 1][0] - 3
        if cy1 <= cy0 + 32:
            cy0, cy1 = 0, h_img
        # Horizontal cell bounds between columns in this row
        col_bounds = [0]
        col_has_bar = False
        for c_i in range(len(rg) - 1):
            xa = int(rg[c_i][0] + rg[c_i][2])
            xb = int(rg[c_i + 1][0])
            if xb > xa + 6:
                c_std = gray[cy0:cy1, xa:xb].std(axis=0)
                k_min = int(np.argmin(c_std))
                if float(c_std[k_min]) < 12.0:
                    col_has_bar = True
                    lo_c = hi_c = k_min
                    while lo_c > 0 and c_std[lo_c - 1] < 16.0:
                        lo_c -= 1
                    while hi_c + 1 < len(c_std) and c_std[hi_c + 1] < 16.0:
                        hi_c += 1
                    a_c, b_c = xa + lo_c, xa + hi_c + 1
                    if (b_c - a_c) > 20:
                        gx = int(round((c_i + 1) * w_img / len(rg)))
                        cut = gx if a_c <= gx <= b_c else (a_c + b_c) // 2
                        a_c, b_c = cut - 4, cut + 4
                    col_bounds.append((a_c, b_c))
                else:
                    mid = (xa + xb) // 2
                    col_bounds.append((mid, mid))
            else:
                mid = (xa + xb) // 2
                col_bounds.append((mid, mid))
        col_bounds.append(w_img)

        is_grid_sheet = col_has_bar or row_has_bar
        for c_i, (x, y, w, h) in enumerate(rg):
            cx0 = 0 if c_i == 0 else col_bounds[c_i][1] + 3
            cx1 = w_img if c_i == len(rg) - 1 else col_bounds[c_i + 1][0] - 3
            if cx1 <= cx0 + 32:
                cx0, cx1 = 0, w_img
            if is_grid_sheet:
                # Explicit bordered contact sheet (e.g. 2x2 4-angle studio sheet): keep the full clean cell
                # (preserving natural 4:3 portrait aspect ratio & shoulders so hair/face classifiers see normal framing!)
                x0, x1, y0, y1 = cx0, cx1, cy0, cy1
            else:
                x0 = max(cx0, int(x - 0.65 * w))
                x1 = min(cx1, int(x + 1.65 * w))
                y0 = max(cy0, int(y - 0.18 * h))
                y1 = min(cy1, int(y + 1.9 * h))
            crops.append(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    return crops


def photo_edges(person, skin, side, rows, smooth=True):
    """Outline x of the photo per row (NaN where the edge is not skin, e.g. hair or clothes).
    Probes 1..7 px inward for skin (so 1-2 px edge antialiasing or eyelashes don't punch holes),
    bridges tiny internal gaps (<= 7 rows), rejects single-row hair/eyelash spikes, and lightly
    Gaussian-smooths contiguous segments so `np.gradient(xp)` is crisp and noise-free."""
    h, w = person.shape
    out = np.full(len(rows), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        if not 0 <= r < h:
            continue
        cols = np.nonzero(person[r])[0]
        if not len(cols):
            continue
        x = int(cols.min() if side < 0 else cols.max())
        # Probe 1..7 px inward for skin: accepts clean skin & thin lip/lash rim, rejects thick protruding hair/beard
        if side < 0:
            a, b = min(x + 1, w - 1), min(x + 7, w)
        else:
            a, b = max(x - 6, 0), max(x, 1)
        if b > a and skin[r, a:b].any():
            out[i] = float(x)
    if not smooth or np.isfinite(out).sum() < 12:
        return out
    # Reject isolated spikes (stray eyelashes/hairs sticking > 3.5 px off local 7-row median)
    valid = np.isfinite(out)
    idx_v = np.nonzero(valid)[0]
    cleaned = out.copy()
    for k_i in idx_v:
        win = out[max(0, k_i - 3):min(len(out), k_i + 4)]
        win = win[np.isfinite(win)]
        if len(win) >= 4 and abs(out[k_i] - np.median(win)) > 3.5:
            cleaned[k_i] = np.nan
    # Bridge tiny internal gaps (<= 7 rows, e.g. brow/eye/lip-slit dip) between valid skin rows
    valid = np.isfinite(cleaned)
    idx_v = np.nonzero(valid)[0]
    if len(idx_v) >= 2:
        for a, b in zip(idx_v[:-1], idx_v[1:]):
            if 1 < (b - a) <= 7:
                t = np.linspace(0.0, 1.0, b - a + 1)[1:-1]
                cleaned[a + 1:b] = cleaned[a] * (1.0 - t) + cleaned[b] * t
    # Light 1D Gaussian smoothing (sigma=1.3 px) on each contiguous valid run so slope=gradient(xp) is clean
    ker = np.exp(-0.5 * (np.arange(-3, 4) / 1.3) ** 2)
    ker /= ker.sum()
    res = cleaned.copy()
    valid = np.isfinite(cleaned)
    i = 0
    n = len(cleaned)
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        seg = cleaned[i:j]
        if len(seg) >= 7:
            pad = np.pad(seg, 3, mode='edge')
            res[i:j] = np.convolve(pad, ker, mode='valid')
        i = j
    return res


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
    s = np.gradient(xp)                                               # photo outline slope, px x per row
    use = ~np.isnan(xm) & ~np.isnan(xp) & ~np.isnan(s) & (pts[:, 2] > front_z)   # skip ears / back of the head
    # the row gap taken across the outline: where it runs nearly flat (under the nose, lips, chin) a row's x gap is
    # mostly a height mismatch, and taken whole it pushed the nose tip 7 mm back (Ronaldo profile, tip-subnasale 12 -> 3)
    g = (xp - xm)[use] / (1 + s[use] ** 2)                            # px, + = photo further right
    step = np.linalg.pinv(M[:, :3])                                   # model vectors for +1 px in x, y
    return pts[use], np.stack([g, -g * s[use]], 1) @ step.T


def profile_camera(deformed, side, nose_idx, rgb, s_front, person, skin, tilts=None, scales=None,
                   front_z=None, init=None):
    """Robust side-view camera for a 90-degree profile photo via 2-stage coarse-to-fine Huber alignment
    over (tilt, scale, dx, dy). Unlike anchoring strictly on the single nose-tip pixel (which turned
    nose-length differences and head pitch into whole-face shape error), optimal horizontal translation
    `dx` is solved as the robust median/Huber center across the ENTIRE forehead -> brow -> nose ->
    lips -> chin contour, scored with perpendicular contour distance.
    -> (M 2x4, tilt deg) or None."""
    h = rgb.shape[0]
    # Use FACE_SKIN strictly (excludes neck/chest/shoulders!) to bound the forehead-to-chin profile rows
    import hairmatch
    face_m = hairmatch.segment(rgb, FACE_SKIN) > 0.5
    f_rows = np.nonzero(face_m.any(1))[0]
    if len(f_rows) < 25:
        top_cut = _head_top_cut(person)
        f_rows = np.nonzero(skin[:top_cut].any(1))[0]
    if len(f_rows) < 25:
        return None
    r0 = max(0, int(f_rows[0]) - 4)
    r1 = min(h, int(f_rows[-1]) + 4)
    rows = np.arange(r0, r1)
    xp = photo_edges(person, skin, side, rows, smooth=True)
    valid_p = np.isfinite(xp)
    n_valid_p = int(valid_p.sum())
    if n_valid_p < 25:
        return None
    slope = np.gradient(xp)
    inv_n = 1.0 / np.hypot(1.0, np.where(np.isfinite(slope), slope, 0.0))
    # Candidate nose-tip anchors: primary strictly inside the anatomical nose band [24%..56%] of forehead-to-chin
    # (prevents full/protruding lower lips at ~70% from hijacking the anchor like Betinho Left 90°!), plus fallback
    # global mid-band peak [18%..74%] if distinct (>10 px away), letting full-contour Huber cost select the winner!
    pr_cands = []
    for f_lo, f_hi in ((0.24, 0.56), (0.18, 0.74)):
        lo_i = int(f_lo * len(rows))
        hi_i = max(int(f_hi * len(rows)), lo_i + 5)
        xp_sub = xp.copy()
        xp_sub[:lo_i] = np.nan
        xp_sub[hi_i:] = np.nan
        if np.isfinite(xp_sub).any():
            cand = int(np.nanargmin(-side * xp_sub))
            if all(abs(cand - c) >= 10 for c in pr_cands):
                pr_cands.append(cand)
    if not pr_cands:
        pr_cands = [int(np.nanargmin(-side * xp))]
    face_h_px = max(float(rows[valid_p][-1] - rows[valid_p][0]), 40.0)

    # Restrict projected model vertices to the FRONT face (in front of ears/occiput) so ears don't confuse profile
    if front_z is None:
        zmin, zmax = float(deformed[:, 2].min()), float(deformed[:, 2].max())
        front_z = zmin + 0.42 * (zmax - zmin)
    fmask = deformed[:, 2] >= front_z
    vf = deformed[fmask] if fmask.sum() > 100 else deformed
    u, v = side * vf[:, 2], -vf[:, 1]                                # side view, metres
    u_nose = float(side * deformed[nose_idx, 2].mean())
    v_nose = float(-deformed[nose_idx, 1].mean())
    delta_h = max(2.2, 0.015 * face_h_px)                            # Huber threshold (px)
    min_ov = max(24, int(0.45 * n_valid_p))

    def score_grid(deg_list, k_list, dy_list, pr_anchor):
        best = None
        for deg in deg_list:
            t = np.radians(deg)
            ct, st = np.cos(t), np.sin(t)
            uu = u * ct - v * st
            vv = u * st + v * ct
            nu = u_nose * ct - v_nose * st
            nv = u_nose * st + v_nose * ct
            du = uu - nu
            dv = vv - nv
            for k in k_list:
                s = float(s_front * k)
                px0 = du * s + xp[pr_anchor]
                py0 = dv * s + rows[pr_anchor]
                # Pre-sort by protrusion once per (deg, k)
                order = np.argsort(-side * px0)
                px_ord = px0[order]
                py_ord = py0[order]
                for dy in dy_list:
                    ri = np.round(py_ord + dy).astype(int) - r0
                    sel = (ri >= 0) & (ri < len(rows))
                    if not sel.any():
                        continue
                    r_s = ri[sel]
                    x_s = px_ord[sel]
                    # First hit per row in sorted protrusion order, then linearly interpolate short vertical gaps
                    # between sparse mesh vertices (FLAME vertices are ~4-8 px apart!) into a dense continuous curve!
                    r_u, first = np.unique(r_s, return_index=True)
                    if len(r_u) < 12:
                        continue
                    x_u = x_s[first]
                    # Keep outer envelope (a sparser non-silhouette interior vertex on an intermediate row must not dent edge)
                    # Build dense curve via running-window outer interpolation over valid span [r_u[0]..r_u[-1]]
                    # Step 1: take monotonic outer envelope across 3-row bins so interior vertices behind silhouette drop out
                    bin_sz = max(3, int(round(0.022 * face_h_px)))
                    b_id = r_s // bin_sz
                    b_u, b_first = np.unique(b_id, return_index=True)
                    if len(b_u) < 8:
                        continue
                    br = r_s[b_first].astype(np.float64)
                    bx = x_s[b_first].astype(np.float64)
                    ord_b = np.argsort(br)
                    br, bx = br[ord_b], bx[ord_b]
                    edge = np.full(len(rows), np.nan)
                    ir0, ir1 = int(br[0]), int(br[-1]) + 1
                    grid_r = np.arange(ir0, ir1, dtype=np.float64)
                    edge[ir0:ir1] = np.interp(grid_r, br, bx)
                    both = valid_p & np.isfinite(edge)
                    n_ok = int(both.sum())
                    if n_ok < min_ov:
                        continue
                    diff0 = xp[both] - edge[both]
                    # Closed-form robust median horizontal offset dx (nose length stays a shape signal!)
                    dx = float(np.median(diff0))
                    res = diff0 - dx
                    # One IRLS Huber step for sub-pixel dx
                    w_h = 1.0 / np.maximum(np.abs(res), delta_h)
                    dx += float((w_h * res).sum() / (w_h.sum() + 1e-12))
                    # Perpendicular contour distance (smooth across under-nose & chin shelves!)
                    e_perp = np.abs(diff0 - dx) * inv_n[both]
                    huber = np.where(e_perp < delta_h, 0.5 * (e_perp ** 2) / delta_h, e_perp - 0.5 * delta_h)
                    # Gentle scale/tilt tie-breaker + slight overlap preference so shorter slices don't cheat
                    ov_pen = 1.0 + 0.12 * (1.0 - n_ok / max(n_valid_p, 1))
                    prior_pen = 0.08 * face_h_px * ((k - 1.0) ** 2) + 0.00035 * (deg ** 2)
                    sc = float(huber.mean()) * ov_pen + prior_pen
                    if best is None or sc < best[0]:
                        best = (sc, float(deg), float(k), float(dx), float(dy), float(nu), float(nv), int(pr_anchor))
        return best

    if init is not None:
        deg0, k0 = float(init[0]), float(init[1])
        dy_span = max(4.0, 0.03 * face_h_px)
        best = score_grid(np.arange(deg0 - 3.0, deg0 + 3.1, 0.5),
                          np.arange(max(0.75, k0 - 0.05), min(1.30, k0 + 0.051), 0.01),
                          np.linspace(-dy_span, dy_span, 7), pr_cands[0])
    else:
        t_grid = tilts if tilts is not None else np.arange(-20.0, 20.5, 2.0)
        k_grid = scales if scales is not None else np.arange(0.84, 1.22, 0.04)
        dy_span = max(8.0, 0.06 * face_h_px)
        coarse = None
        for pr_a in pr_cands:
            c_try = score_grid(t_grid, k_grid, np.linspace(-dy_span, dy_span, 5), pr_a)
            if c_try is not None and (coarse is None or c_try[0] < coarse[0]):
                coarse = c_try
        if coarse is None:
            return None
        _, deg0, k0, _, dy0, _, _, pr_win = coarse
        best = score_grid(np.arange(deg0 - 2.5, deg0 + 2.6, 0.5),
                          np.arange(max(0.75, k0 - 0.045), min(1.30, k0 + 0.046), 0.01),
                          np.linspace(dy0 - max(4.0, 0.025 * face_h_px), dy0 + max(4.0, 0.025 * face_h_px), 7),
                          pr_win)
    if best is None or not np.isfinite(best[0]):
        return None
    _, deg, k, dx, dy, nu, nv, pr = best
    s = float(s_front * k)
    t = np.radians(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = s * R @ np.array([[0, 0, side], [0, -1, 0]], float)
    off = np.array([xp[pr] + dx, rows[pr] + dy]) - s * np.array([nu, nv])
    return np.hstack([A, off[:, None]]), deg


def back_camera(deformed, rgb, s_front, P):
    """Orthographic 180-degree rear camera for projecting clean bare back-of-neck skin from a 4th (back) photo.
    Aligns horizontally to the back-of-neck midline & width (at ear/neck height) and vertically to the ear/neck band.
    Returns M (2x4) looking along toward=[0, 0, -1], or None if insufficient bare nape skin is visible."""
    import hairmatch
    h, w = rgb.shape[:2]
    person = (1.0 - hairmatch.segment(rgb, BACKGROUND)) > 0.5
    hair = hairmatch.segment(rgb, HAIR) > 0.5
    body = hairmatch.segment(rgb, BODY_SKIN) > 0.5
    face_s = hairmatch.segment(rgb, FACE_SKIN) > 0.5
    nape_skin = (body | face_s) & ~hair
    if int(nape_skin.sum()) < 400 or not person.any():
        return None
    top_cut = _head_top_cut(person)
    ys_h, xs_h = np.nonzero(hair[:top_cut] | person[:top_cut])
    if len(ys_h) < 100:
        return None
    y_top = float(ys_h.min())
    # Measure neck width & horizontal center in the exposed nape band below the hair bottom!
    hy = np.nonzero(hair[:top_cut])[0]
    y_hair_bot = float(np.percentile(hy, 92)) if len(hy) > 50 else (y_top + 0.55 * (top_cut - y_top))
    y_n0 = max(0, int(y_hair_bot - 0.04 * (top_cut - y_top)))
    y_n1 = min(h, int(min(top_cut + 0.12 * (top_cut - y_top), y_hair_bot + 0.35 * (top_cut - y_top))))
    ny, nx = np.nonzero(nape_skin[y_n0:y_n1])
    if len(nx) < 250:
        return None
    cx_px = float(np.median(nx))
    # Estimate head scale from head width in the ear/mid-head band vs 3D head width (ears/skull)!
    y_e0 = int(y_top + 0.42 * max(y_hair_bot - y_top, 40.0))
    y_e1 = int(y_top + 0.80 * max(y_hair_bot - y_top, 40.0))
    ex = np.nonzero(person[max(0, y_e0):min(h, max(y_e0 + 10, y_e1))])[1]
    if len(ex) < 80:
        return None
    head_w_px = float(np.percentile(ex, 97) - np.percentile(ex, 3))
    head_w_3d = float(np.percentile(deformed[:, 0], 98) - np.percentile(deformed[:, 0], 2))
    if head_w_3d < 0.10 or head_w_px < 40.0:
        return None
    s = float(np.clip(head_w_px / head_w_3d, 0.72 * s_front, 1.38 * s_front))
    # Anchor vertically using the exposed ear tops/bottoms or head crown!
    # Rear view looks from -Z toward +Z, so model +X goes to IMAGE LEFT (-u) and +Y goes UP (-v)!
    cx_3d = float(np.median(deformed[:, 0]))
    top_3d = float(np.percentile(deformed[:, 1], 99.5))
    # Estimate crown height in 3D: hair crown sits ~2.5 cm above top of face_high skull mesh
    y_crown_3d = top_3d + 0.025
    # Verify vertical anchor using back-of-neck skin center if ears are visible on the sides of the head
    ear_y_3d = float(np.nanmean(P[[234, 454], 1]))
    ear_skin = nape_skin[max(0, int(y_top + 0.30 * (top_cut - y_top))):min(h, int(y_hair_bot + 10))]
    ey_l = np.nonzero(ear_skin[:, :max(1, int(cx_px - 0.30 * head_w_px))])[0]
    ey_r = np.nonzero(ear_skin[:, min(w - 1, int(cx_px + 0.30 * head_w_px)):])[0]
    y_off_base = max(0, int(y_top + 0.30 * (top_cut - y_top)))
    if len(ey_l) > 25 and len(ey_r) > 25:
        ear_y_px = y_off_base + 0.5 * (float(np.median(ey_l)) + float(np.median(ey_r)))
        v0 = ear_y_px + s * ear_y_3d
    else:
        v0 = y_top + s * y_crown_3d
    u0 = cx_px + s * cx_3d
    M = np.array([[-s, 0.0, 0.0, u0], [0.0, -s, 0.0, v0]], dtype=np.float64)
    return M


# what the user clicks on a side photo (any order). The ear is far from the nose: it fixes the head tilt (with eye,
# nose and chin only, 10 px of normal click spread swung the tilt by 8-9 degrees: Ronaldo -9 vs -1)
SIDE_POINTS = ('ujung hidung', 'sudut luar mata', 'bawah dagu', 'depan lubang telinga')


def side_landmarks(L, side):
    """Landmark indices of SIDE_POINTS for a side photo (side: +1 face to image right): nose tip, the outer eye
    corner on the cheek the camera sees (toward -side along x), chin."""
    cx = L[[1, 9, 152], 0].mean()
    eye = 33 if np.sign(L[33, 0] - cx) == -side else 263
    return [1, eye, 152]


def order_side_points(pts, side):
    """The 3 or 4 clicked points in SIDE_POINTS order whatever order they were clicked in: the chin is the lowest, the
    ear the one furthest back, the nose tip the one furthest toward where the face looks (side), the eye corner the
    rest. (A user who clicked the chin second and the eye third got the camera turned ~90 degrees.)"""
    pts = np.asarray(pts, float)
    chin = int(np.argmax(pts[:, 1]))
    rest = [i for i in range(len(pts)) if i != chin]
    ear = [min(rest, key=lambda i: side * pts[i, 0])] if len(pts) == 4 else []
    rest = [i for i in rest if i not in ear]
    nose = max(rest, key=lambda i: side * pts[i, 0])
    eye = rest[0] if rest[1] == nose else rest[1]
    return pts[[nose, eye, chin] + ear]


def side_model_points(L, side, ear=None):
    """The model points of SIDE_POINTS: landmarks for nose, eye corner, chin, then the ear's (3,) when given."""
    X = L[side_landmarks(L, side)]
    return X if ear is None else np.vstack([X, ear])


MAX_TILT, MAX_MISFIT = 35.0, 0.15   # degrees; rms point misfit as a share of the points' spread


def check_points_camera(X, pts, side):
    """points_camera with a sanity check -> (M, tilt) or (None, why): the head turned more than MAX_TILT, or the
    clicked triangle not the shape of the face's (mirrored: two points swapped, or clicked off the features)."""
    M, tilt = points_camera(X, pts, side)
    fit = X @ M[:, :3].T + M[:, 3]
    spread = np.sqrt(((pts - pts.mean(0)) ** 2).sum(1).mean())
    misfit = np.sqrt(((fit - pts) ** 2).sum(1).mean()) / max(spread, 1e-6)
    if abs(tilt) > MAX_TILT:
        return None, f'head tilt {tilt:+.0f} deg'
    if misfit > MAX_MISFIT:
        return None, f'points do not match the face ({misfit:.2f} misfit)'
    return M, tilt


def points_camera(X, pts, side):
    """Side-view camera from points the user clicked: X (k, 3) model points, pts (k, 2) their pixels. A 2D similarity
    (scale, in-plane tilt, offset) of the side projection (u, v) = (side * z, -y), least squares - the same camera
    form profile_camera searches for. -> (M 2x4, tilt deg)."""
    src = side * X[:, 2] - 1j * X[:, 1]
    dst = pts[:, 0] + 1j * pts[:, 1]
    sc, dc = src - src.mean(), dst - dst.mean()
    a = (np.conj(sc) @ dc) / (np.conj(sc) @ sc)            # s * e^(i t)
    off = dst.mean() - a * src.mean()
    s, t = abs(a), np.angle(a)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = s * R @ np.array([[0, 0, side], [0, -1, 0]], float)
    return np.hstack([A, [[off.real], [off.imag]]]), float(np.degrees(t))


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


if __name__ == '__main__':  # self-checks: points_camera finds a known camera; spread(): near landmarks follow
    X = np.array([[0.0, 1.60, 0.10], [0.045, 1.64, 0.06], [0.0, 1.52, 0.07]])
    c, sn = np.cos(np.radians(8)), np.sin(np.radians(8))
    Mt = 2500 * np.array([[c, -sn], [sn, c]]) @ np.array([[0, 0, -1.0], [0, -1, 0]])
    Mt = np.hstack([Mt, [[300], [4400]]])
    Mf, deg = points_camera(X, X @ Mt[:, :3].T + Mt[:, 3], -1)
    assert np.allclose(Mf, Mt) and abs(deg - 8) < 1e-6, (Mf, deg)
    clicked = X @ Mt[:, :3].T + Mt[:, 3]
    assert np.allclose(order_side_points(clicked[[0, 2, 1]], -1), clicked)       # chin clicked second, eye third
    X4 = np.vstack([X, [-0.07, 1.60, -0.04]])                                     # + the ear, behind
    c4 = X4 @ Mt[:, :3].T + Mt[:, 3]
    assert np.allclose(order_side_points(c4[[3, 2, 0, 1]], -1), c4)
    assert check_points_camera(X, clicked, -1)[0] is not None
    assert check_points_camera(X, clicked[[0, 2, 1]], -1)[0] is None             # left swapped: refused
    P = np.array([[0, 0, 0], [0.002, 0, 0], [0.05, 0, 0]], float)
    pts = np.stack([np.zeros(15), np.linspace(-0.007, 0.007, 15), np.zeros(15)], 1)  # an outline, ~1 mm apart
    vecs = np.tile([0, 0, 0.002], (15, 1))
    c = spread(P, pts, vecs)
    assert abs(c[0, 2] - 0.002) < 1e-4 and c[2, 2] < 1e-6, c
    print('silhouette self-check ok')
