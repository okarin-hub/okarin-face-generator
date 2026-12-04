"""The ears' shape from the front photo (tex 'ear_shape'). MediaPipe has no ear points, so without it a face keeps its
base's ears. The library's template bases have 9,300 different ears on the same points: models/ear_shape.npz
(dev/make_ear_shape.py) holds how they differ once their root ring is the same, so a change along it leaves the root, and
all the skin round it, where it is. fit_ears finds the likeliest such ear whose outline is the photo's.

199 simulated pairs (an unseen library ear on another head, the camera off by about a degree): the outline went from
2.95 to 0.42 mm off, the whole ear 38% closer in 3D, 13% closer than the library's average ear (which alone gets 29%).
Off by default: of the 16 faces it took in the final photo check (25 photos) it read one hoop earring as the lobe
(Julian, 4 mm too low)."""
from pathlib import Path
import cv2
import numpy as np
import hairmatch
import shape
import texproj

MODEL = Path(__file__).with_name('models') / 'ear_shape.npz'
RES = 0.3            # mm per pixel of the canvas the outlines are compared on
PAD = (16, 26)       # mm round the model's ear that are searched: photos' ears sit up to 13 mm higher or lower
SIG = 1.0            # mm, how far off the outline may be against 1 sd of shape
SHIFT = (1.5, 6.0)   # mm (sd) both ears may be off together, sideways / up or down: the head's angle misread, or ears
#                      that sit elsewhere. One front photo cannot tell which, so the ears stay where the base has them
# a face that fails one of these keeps its base's ears
YAW = 5.0            # degrees the head may be turned
SPAN = 35.0          # mm from an outline's top to its bottom (hair over the ear: shorter)
GAP = (2.0, 3.0)     # mm the fitted outline may be off, mean and 95% (else what was read is no ear)
SHIFT_MAX = (3.0, 15.0)


def _rigid(a, b):
    """Rotation and the two centres that lay the points a onto b."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    if np.linalg.det(Vt.T @ U.T) < 0:
        Vt[2] *= -1
    return Vt.T @ U.T, ca, cb


def own_shape(ring, ear, m, s):
    """(rotation into the model's frame, z) of an ear with the template's points: how it differs from the likeliest one
    on its own root ring, in sd. m: the model, s: 'n' / 'p' = the ear at negative / positive x."""
    rot, ca, cb = _rigid(ring, m[f'{s}_ref'])
    at = (ring - ca) @ rot.T + cb - m[f'{s}_ref']
    mean = (np.r_[1.0, at.ravel()] @ m[f'{s}_reg']).reshape(-1, 3)
    basis = m[f'{s}_basis']
    return rot, np.einsum('kij,ij->k', basis, (ear - ca) @ rot.T + cb - mean) / (basis ** 2).sum((1, 2))


def base_ears(b, m):
    """Per ear of a template base: its vertices, its own z0 and what a change of z moves them by (K, n, 3)."""
    v = np.asarray(b['verts'], float)
    d = np.linalg.norm(b['uvs'][:, None] - np.load(hairmatch.TEMPLATE_UV)[None], axis=-1)
    near, j = d.argmin(0), np.where(d.min(1) < 1e-3, d.argmin(1), -1)
    out = []
    for s in 'np':
        rot, z0 = own_shape(v[near[m[f'{s}_ring']]], v[near[m[f'{s}_ear']]], m, s)
        # a base can have a template point twice (a seam): both belong to the ear, or its skin tears
        place = {int(t): i for i, t in enumerate(m[f'{s}_ear'])}
        ear = np.array([i for i, t in enumerate(j) if int(t) in place])
        col = [place[int(j[i])] for i in ear]
        out.append({'ear': ear, 'z0': z0, 'basis': m[f'{s}_basis'][:, col] @ rot})
    return out


def _moved(n, ears, dz):
    d = np.zeros((n, 3))
    for e, z in zip(ears, dz):
        d[e['ear']] = np.einsum('k,kni->ni', z, e['basis'])
    return d


# ---- outlines ----------------------------------------------------------------------------------

def skin_mask(rgb, box, mm, lm=None):
    """(skin, hair) masks of box (x0, y0, x1, y1) in the photo: the segmenter says roughly where they are (its edge is
    good to 2-3 mm), GrabCut finds the edge to the pixel. When `faceparse` (BiSeNet 512px) is available, hanging
    earrings (`ear_r`) are explicitly excluded from foreground/GrabCut so earrings are never misread as earlobes."""
    x0, y0, x1, y1 = box
    part = [hairmatch.segment(rgb, c)[y0:y1, x0:x1] for c in range(5)]   # backdrop, hair, body, face, clothes
    skin, hair, back = np.maximum(part[2], part[3]), part[1], np.maximum(part[0], part[4])

    def disc(size):
        r = max(int(round(size / mm)), 1)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    earring_cut = None
    try:
        import faceparse
        fp = faceparse.ear_masks(rgb, box, lm=lm)
    except Exception:  # noqa: BLE001
        fp = None
    if fp is not None:
        fp_ear, fp_er, fp_hair, _fp_skin = fp
        # Reinforce genuine ear silhouette & sharpen upper hair-over-ear stop boundary
        ear_core = fp_ear > 0.45
        skin = np.where(ear_core, np.maximum(skin, fp_ear), skin)
        hair = np.where(ear_core, np.minimum(hair, fp_hair), np.maximum(hair, fp_hair * 0.85))
        # Exclude ONLY exterior/protruding earrings (touching outer background & confident >= 0.78)
        # so hanging hoops/large studs (Julian, Gabriel) never distort the lobe, while interior
        # studs or bare-lobe specular highlights (Teja) leave the clean earlobe 100% intact.
        er_bin = (fp_er > 0.35).astype(np.uint8)
        if int(er_bin.sum()) > 0:
            bg_near = cv2.dilate((back > 0.45).astype(np.uint8), disc(2.0)) > 0
            n_er, er_lab = cv2.connectedComponents(er_bin)
            keep_cut = np.zeros_like(er_bin)
            for cid in range(1, n_er):
                cm = er_lab == cid
                if float(fp_er[cm].max()) >= 0.78 and bool((cm & bg_near).any()):
                    keep_cut[cm] = 1
            if int(keep_cut.sum()) > 0:
                earring_cut = cv2.dilate(keep_cut, disc(1.2)) > 0
                skin = np.where(earring_cut, 0.0, skin)
                back = np.where(earring_cut, 1.0, back)

    m = np.where(skin > 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    m[cv2.erode((skin > 0.6).astype(np.uint8), disc(2.5), borderValue=1) > 0] = cv2.GC_FGD
    m[cv2.erode(((back > 0.6) | (hair > 0.6)).astype(np.uint8), disc(2.5), borderValue=1) > 0] = cv2.GC_BGD
    if earring_cut is not None:
        m[earring_cut] = cv2.GC_BGD
    if not (np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).any() and np.isin(m, (cv2.GC_BGD, cv2.GC_PR_BGD)).any()):
        return None
    cv2.setRNGSeed(0)   # GrabCut draws its first colour groups at random: the same photo must read the same
    cv2.grabCut(cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR), m, None, np.zeros((1, 65)), np.zeros((1, 65)), 6,
                cv2.GC_INIT_WITH_MASK)
    got = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    if earring_cut is not None:
        got[earring_cut] = 0
    got = cv2.morphologyEx(cv2.morphologyEx(got, cv2.MORPH_OPEN, disc(0.4)), cv2.MORPH_CLOSE, disc(0.4))
    n, lab, st, _ = cv2.connectedComponentsWithStats(got)
    return None if n < 2 else (lab == 1 + int(st[1:, 4].argmax()), hair > back)


def _notch(path, hull):
    """Index of path's deepest point under the mask's hull (where the ear meets the head or the jaw), or its end."""
    d = [cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in path]
    i = int(np.argmax(d))
    return i if d[i] >= 1.0 / RES else len(path) - 1


def ear_path(mask, side, stop=None):
    """(outline from the top of the ear to its lobe, the 12 mm of jaw after it) in a canvas mask of skin, or None.
    side: -1 / +1 = the ear is left / right of the face in the image; stop: pixels where its upper part ends (hair)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=len)[:, 0]
    h, w = mask.shape
    inside = (c[:, 0] > 1) & (c[:, 0] < w - 2) & (c[:, 1] > 1) & (c[:, 1] < h - 2)
    if inside.sum() < 30:
        return None
    hull = cv2.convexHull(c.reshape(-1, 1, 2)).astype(np.float32)
    tip = int(np.where(inside, side * c[:, 0], -10 ** 9).argmax())
    c, inside = np.roll(c.astype(float), -tip, 0), np.roll(inside, -tip)

    def walk(x, on):   # from the outermost point to where the mask leaves the canvas
        return x[:len(x) if on.all() else int(on.argmin())]
    a, b = walk(c, inside), walk(np.roll(c[::-1], 1, 0), np.roll(inside[::-1], 1))
    if len(a) < 10 or len(b) < 10:
        return None
    up, down = (a, b) if a[-1, 1] < b[-1, 1] else (b, a)
    nu, nd = _notch(up, hull), _notch(down, hull)
    if stop is not None:
        g = up[:nu + 1].astype(int)
        hit = np.nonzero(stop[g[:, 1], g[:, 0]])[0]
        nu = int(hit[0]) if len(hit) else nu
    return np.vstack([up[:nu + 1][::-1], down[1:nd + 1]]), down[nd:nd + int(12 / RES)]


def _resample(p, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, d[-1], step)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def _normals(p, side, k=2):
    """Outward normals of an outline that runs from the top of the ear to its lobe."""
    q = np.pad(p, ((k, k), (0, 0)), mode='edge')
    t = q[2 * k:] - q[:-2 * k]
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    return np.c_[t[:, 1], -t[:, 0]] * side


# ---- the fit -----------------------------------------------------------------------------------

class Fitter:
    """Both ears of a head (pts: its points with the base's ears) seen through a photo's camera M (2x4, model -> px)."""

    def __init__(self, ears, pts, tris, M):
        self.ears, self.pts, self.M = ears, pts, M
        self.mm = 1000 / float(np.linalg.norm(M[0, :3]))
        self.k = self.mm / RES   # canvas px per photo px
        px = self.project(pts)
        on = np.zeros(len(pts), bool)
        for e in ears:
            on[e['ear']] = True
        head = tris[~on[tris].any(1)]
        mid = np.mean([px[e['ear'], 0].mean() for e in ears])
        self.parts = []
        for e in ears:
            q = px[e['ear']]
            side = 1 if q[:, 0].mean() > mid else -1
            lo, hi = np.floor(q.min(0) - np.array(PAD) / RES), np.ceil(q.max(0) + np.array(PAD) / RES)
            if side > 0:
                lo[0] = np.floor(q[:, 0].min() - 4 / RES)
            else:
                hi[0] = np.ceil(q[:, 0].max() + 4 / RES)
            size = (hi - lo).astype(int)
            mine = np.zeros(len(pts), bool)
            mine[e['ear']] = True
            m = np.zeros(size[::-1], np.uint8)
            for t in px[head] - lo:
                if (t.max(0) >= 0).all() and (t.min(0) < size).all():
                    cv2.fillConvexPoly(m, np.round(t * 16).astype(np.int32), 1, shift=4)
            self.parts.append({'side': side, 'lo': lo, 'size': size, 'head': m, 'tris': tris[mine[tris].any(1)]})

    def project(self, pts):
        return (np.c_[pts, np.ones(len(pts))] @ self.M.T) * self.k

    def photo_paths(self, rgb, lm=None):
        """Each ear's ear_path in the photo, on the whole canvas, or None."""
        out = []
        for part in self.parts:
            lo, hi = part['lo'] / self.k, (part['lo'] + part['size']) / self.k
            x0, y0 = np.maximum(np.floor(lo).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(hi).astype(int), [rgb.shape[1], rgb.shape[0]])
            got = skin_mask(rgb, (x0, y0, x1, y1), self.mm, lm=lm) if x1 - x0 > 4 and y1 - y0 > 4 else None
            if got is not None:
                skin, hair = got
                wh = (int(round((x1 - x0) * self.k)), int(round((y1 - y0) * self.k)))
                big = cv2.resize(skin.astype(np.float32), wh,
                                 interpolation=cv2.INTER_AREA if self.k < 1 else cv2.INTER_LINEAR) > 0.5
                r = 2 * int(round(1.5 / RES)) + 1
                stop = cv2.resize((hair & ~skin).astype(np.float32), wh) > 0.5
                got = ear_path(big, part['side'], cv2.dilate(stop.astype(np.uint8), np.ones((r, r), np.uint8)) > 0)
            out.append(None if got is None else tuple(p + np.array([x0, y0]) * self.k for p in got))
        return out

    def model_path(self, px, part):
        """(points, their triangles, barycentrics) of the model ear's outline, or None."""
        m, ids = part['head'].copy(), np.zeros(part['head'].shape, np.float32)
        for i, t in enumerate(part['tris']):
            a = np.round((px[t] - part['lo']) * 16).astype(np.int32)
            cv2.fillConvexPoly(m, a, 1, shift=4)
            cv2.fillConvexPoly(ids, a, float(i + 1), shift=4)
        got = ear_path(m, part['side'])
        if got is None:
            return None
        p = got[0]
        i = ids[p[:, 1].astype(int), p[:, 0].astype(int)].astype(int) - 1
        p, t = p[i >= 0], part['tris'][i[i >= 0]]   # the head's own outline is left out
        if len(p) < 10:
            return None
        A, B, C = (px[t[:, j]] - part['lo'] for j in range(3))
        d = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
        d = np.where(np.abs(d) < 1e-6, 1e-6, d)
        u = ((p[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (p[:, 1] - A[:, 1])) / d
        v = ((B[:, 0] - A[:, 0]) * (p[:, 1] - A[:, 1]) - (p[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])) / d
        bc = np.clip(np.c_[1 - u - v, u, v], 0, 1)
        return p + part['lo'], t, bc / np.maximum(bc.sum(1, keepdims=True), 1e-9)

    def _px(self, x):
        K = len(self.ears[0]['z0'])
        return self.project(self.pts + _moved(len(self.pts), self.ears, (x[:K], x[K:2 * K]))) + x[2 * K:] / RES

    def solve(self, paths, iters=14):
        """x: both ears' change of z, then the shift (mm) both share; None when the model shows no ear. Gauss-Newton from
        each outline to the nearest point of the other that faces the same way; the prior is the likeliest ear, not the
        base's own (that fitted the outline as well and the rest of the ear 26% worse)."""
        K, kappa, far = len(self.ears[0]['z0']), 5.0 / RES, 14 / RES
        z0 = np.r_[self.ears[0]['z0'], self.ears[1]['z0']]
        lim = np.maximum(3.0, np.abs(z0))
        prior = np.r_[np.ones(2 * K), 1 / SHIFT[0], 1 / SHIFT[1]]
        goals = []
        for part, (ear, jaw) in zip(self.parts, paths):
            q = _resample(ear, 1.0 / RES)
            full = np.vstack([q, _resample(jaw, 1.0 / RES)]) if len(jaw) > 2 else q
            goals.append((q, _normals(q, part['side']), full, _normals(full, part['side'])))
        x = np.zeros(2 * K + 2)
        for it in range(iters):
            px = self._px(x)
            rows, rhs = [np.diag(prior)], [(np.r_[-z0, 0, 0] - x) * prior]
            for i, (part, (q, nq, full, nf), e) in enumerate(zip(self.parts, goals, self.ears)):
                got = self.model_path(px, part)
                if got is None:
                    return None
                p, t, bc = got
                n = _normals(p, part['side'], 5)[::3]
                p, t, bc = p[::3], t[::3], bc[::3]

                def nearest(a, na, b, nb):
                    j = (((a[:, None] - b[None]) ** 2).sum(-1) + kappa ** 2 * (1 - na @ nb.T)).argmin(1)
                    return j, ((na * nb[j]).sum(1) > 0.3) & (np.linalg.norm(a - b[j], axis=1) < far)
                j, ok = nearest(q, nq, p, n)
                pairs = [(q[ok], nq[ok], j[ok])]
                j, ok = nearest(p, n, full, nf)
                ok &= j > 0   # above where the photo's outline starts (hair) there is nothing to match
                pairs.append((full[j][ok], nf[j][ok], np.nonzero(ok)[0]))
                at = np.full(len(self.pts), len(e['ear']))   # a point off the ear: the extra row, which never moves
                at[e['ear']] = np.arange(len(e['ear']))
                J = np.concatenate([np.einsum('kni,ji->knj', e['basis'], self.M[:, :3]) * self.mm, np.zeros((K, 1, 2))], 1)
                for goal, nn, k in pairs:
                    if len(k):
                        r = ((goal - p[k]) * nn).sum(1) * RES   # mm
                        row = np.zeros((len(k), 2 * K + 2))
                        row[:, i * K:(i + 1) * K] = np.einsum('mc,kmcj,mj->mk', bc[k], J[:, at[t[k]]], nn)
                        row[:, 2 * K:] = nn
                        # less weight past 2 mm; the samples lie 1 mm apart and count as about 12 separate readings
                        w = 1 / np.sqrt(np.maximum(1, np.abs(r) / 2)) / SIG / np.sqrt(len(k) / 12)
                        rows.append(row * w[:, None])
                        rhs.append(r * w)
            x = x + np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0] * (0.7 if it < iters - 3 else 0.4)
            x[:2 * K] = np.clip(x[:2 * K] + z0, -lim, lim) - z0   # no shape further out than 3 sd (or than its own)
        return x

    def gap(self, x, paths):
        """Per ear (mean, 95%) mm from the photo's outline to the model's, less 3 mm at both ends (hair and cheek)."""
        px, out = self._px(x), []
        for part, (ear, _) in zip(self.parts, paths):
            got, q = self.model_path(px, part), _resample(ear, 0.5 / RES)[6:-6]
            if got is None or not len(q):
                return [(np.inf, np.inf)] * 2
            d = np.linalg.norm(q[:, None] - got[0][None], axis=-1).min(1) * RES
            out.append((float(d.mean()), float(np.percentile(d, 95))))
        return out


def find(b, cache, rgb, lm):
    """What the base's points move by (n, 3) so that its ears have the photo's shape, or (None, why not)."""
    f, _ = shape.build_field(cache, None)
    P, ok = cache['P'], cache['ok']
    M, to = texproj.fit_camera(P[ok] + f(P[ok]), lm[ok])
    yaw = float(np.degrees(np.arctan2(to[0], to[2])))
    if abs(yaw) > YAW:
        return None, f'head turned {yaw:+.1f} degrees'
    m = dict(np.load(MODEL))
    v, ears = np.asarray(b['verts'], float), base_ears(b, m)
    F = Fitter(ears, v + f(v), b['tris'], M)
    paths = F.photo_paths(np.ascontiguousarray(rgb[..., :3]), lm=lm)
    if any(p is None for p in paths):
        return None, 'an ear was not found'
    span = [float(np.ptp(p[0][:, 1])) * RES for p in paths]
    if min(span) < SPAN:
        return None, f'an ear is partly hidden (outlines {span[0]:.0f} / {span[1]:.0f} mm tall)'
    up, down = zip(*[((n < -0.7).sum(), (n > 0.7).sum()) for n in
                     (_normals(_resample(p[0], 1.0 / RES), part['side'])[:, 1] for p, part in zip(paths, F.parts))])
    # the ears share their height, so one top says how tall they are; without one it is a guess (Bonomi: 5 mm too tall)
    if max(up) < 3 or min(down) < 1:
        return None, 'no ear top, or a lobe, in sight'
    x = F.solve(paths)
    if x is None:
        return None, 'the model shows no ear'
    K = len(ears[0]['z0'])
    gap, off, z = F.gap(x, paths), x[2 * K:], [float(np.linalg.norm(e['z0'] + x[i * K:(i + 1) * K])) for i, e in enumerate(ears)]
    if max(g[0] for g in gap) > GAP[0] or max(g[1] for g in gap) > GAP[1]:
        return None, f'no natural ear has these outlines ({gap[0][0]:.1f} / {gap[1][0]:.1f} mm off)'
    if (np.abs(off) > SHIFT_MAX).any():
        return None, f'both ears are {off[0]:+.1f} / {off[1]:+.1f} mm away'
    if any(a > float(m[f'{s}_z99']) for a, s in zip(z, 'np')):
        return None, 'the shape would be unusual'
    return _moved(len(v), ears, (x[:K], x[K:2 * K])), f'outlines {gap[0][0]:.1f} / {gap[1][0]:.1f} mm off'


def fit_ears(b, cache, rgb, lm):
    """Gives a fit cache (fit.solve) the ears of the front photo: 'ear_fit' (n, 3), what each of its ear_pts moves by,
    and a hinge that fits the new shape. A photo that cannot show them leaves the cache as it is."""
    delta, why = find(b, cache, rgb, lm)
    if delta is None:
        print(f'ear shape: the base\'s ears kept, {why}', flush=True)
        return
    new = shape.ear_points(b['verts'] + delta, b['uvs'], b['tris'])
    cache.update(ear_fit=new['ear_pts'] - cache['ear_pts'], **{k: x for k, x in new.items() if k != 'ear_pts'})
    print(f'ear shape: from the photo, {why}', flush=True)
