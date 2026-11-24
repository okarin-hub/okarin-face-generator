"""FLAME 2023 Open (CC-BY-4.0, models/flame; dev/flame_convert.py) as a face-shape prior (v2 phase 3b, prototype):
a statistical head model (300 identity + 100 expression components) fitted to the 468 MediaPipe landmarks of one or
more photos. Unlike reshaping a base by its landmarks alone, every result is a plausible human face, and depth comes
with the 2D shape (one front photo) or from the turned photos.

The landmarks sit on FLAME at fixed (triangle, barycentric) spots found by MediaPipe on a render of the mean head
(dev/flame_embed.py -> models/flame/mp_embed.npz).
"""
from pathlib import Path
import numpy as np

DIR = Path(__file__).with_name('models') / 'flame'
N_SHAPE, N_EXPR = 100, 30     # components used (of 300 / 100): the rest is detail landmarks can't pin down
PRIOR = 0.5                   # weight of the coefficients' unit-normal prior, per landmark pixel residual
_model = None
SKIN = 3931      # FLAME vertices before this are the head's skin (after: eyeballs)
TRAGUS = (1203, 427)   # vertex in front of the ear canal, on the x < 0 / x > 0 ear (picked on the mean head)


def tragus(side):
    """FLAME vertex of the ear a side photo shows (side +1: face to image right; that camera sees x < 0)."""
    return TRAGUS[0] if side > 0 else TRAGUS[1]


def base_tragus(base, side, verts):
    """That ear point on a base (verts: its mesh) -> (3,). FLAME fitted to the face only (fit3d) puts its ears 1-1.5 cm
    off the base's, so its ear (3 cm round the tragus) is slid onto the base's ear surface (closest points,
    translation only) before the point is read."""
    F = _apply(base['T'], mesh(base['beta'], base['psi'])[:SKIN])
    vi = tragus(side)
    patch = F[np.linalg.norm(F - F[vi], axis=1) < 0.03]
    V = np.asarray(verts, float)
    V = V[np.linalg.norm(V - F[vi], axis=1) < 0.06]
    shift = np.zeros(3)
    for _ in range(8):
        q = patch + shift
        d2 = ((q[:, None] - V[None]) ** 2).sum(-1)
        shift += (V[d2.argmin(1)] - q).mean(0)
    return F[vi] + shift


def _inner():
    """(468,) bool: landmarks that are points of the face, not of its outline: MediaPipe's face-oval landmarks sit
    wherever the silhouette is in that view (a base's left one 14 mm further back than its right: the cheek in front
    of that ear was pushed 11 mm out, the ear looked sunk)."""
    import texproj
    m = np.ones(468, bool)
    m[texproj.FACE_OVAL] = False
    return m


def model():
    """dict: v (5023,3) mean, f (9976,3), shape (5023,3,300), expr (5023,3,100), and the landmark embedding
    L0 (468,3), Ls (468,3,N_SHAPE), Le (468,3,N_EXPR), ok (468,) when mp_embed.npz exists."""
    global _model
    if _model is None:
        d = dict(np.load(DIR / 'flame.npz'))
        d['f'] = d['f'][:, ::-1].copy()   # FLAME winds its triangles the other way: raster.py culled the face
        e = DIR / 'mp_embed.npz'
        if e.exists():
            em = np.load(e)
            tri, bary, ok = em['tri'], em['bary'], em['ok']
            idx = d['f'][tri]                                            # (468, 3) vertex ids
            pick = lambda a: np.einsum('lk,lk...->l...', bary, a[idx])
            d['L0'] = pick(d['v'].astype(np.float64))
            d['Ls'] = pick(d['shape'][:, :, :N_SHAPE].astype(np.float64))
            d['Le'] = pick(d['expr'][:, :, :N_EXPR].astype(np.float64))
            d['ok'] = ok
        _model = d
    return _model


def mesh(beta=None, psi=None):
    m = model()
    v = m['v'].astype(np.float64)
    if beta is not None:
        v = v + m['shape'][:, :, :len(beta)] @ beta
    if psi is not None:
        v = v + m['expr'][:, :, :len(psi)] @ psi
    return v


def landmarks(beta, psi):
    m = model()
    return m['L0'] + m['Ls'] @ beta + m['Le'] @ psi


def _camera(L, lm, use):
    """Scaled-orthographic camera (2x4: s * R[:2] | t) taking 3D landmarks L to pixels lm[:, :2], least squares on
    use, then its 2x3 part made a scaled rotation (no shear: an affine camera would explain depth away)."""
    X = np.hstack([L[use], np.ones((use.sum(), 1))])
    A = np.linalg.lstsq(X, lm[use, :2], rcond=None)[0].T             # 2x4 affine
    U, S, Vt = np.linalg.svd(A[:, :3], full_matrices=False)
    A[:, :3] = S.mean() * U @ Vt
    t = (lm[use, :2] - L[use] @ A[:, :3].T).mean(0)
    return np.hstack([A[:, :3], t[:, None]])


AI_W = 1.0   # weight of the depth model's reading (depthface.predict) against a landmark's pixel residual
DEPTH_EDGE = 0.85   # depth readings only this far out from the midline (share of the half face width)
SIDE_PT_W = 3.0   # weight of each clicked side-photo point against one front-photo landmark
SIL_W = 1.0  # weight of a side photo's outline, per image row, against a landmark's pixel residual (0.3 with no
             # base outline pass: better on 2 synthetic pitched pairs, but the real photo's profile 2-5 mm off)


def _outline_rows(F, f_skin, M, side, rows, person, skin, front_z, basis):
    """One side photo's outline against FLAME's (F: current vertices) through camera M: per image row the gap across
    the photo's outline (px, + = photo further out) and its derivative by the coefficients (px per unit), the mesh's
    outline point held where it is (silhouette.view_corrections, made linear). -> (J (n,k), r (n,)) in metres."""
    import raster
    import silhouette
    pix = F @ M[:, :3].T + M[:, 3]
    h, w = person.shape
    size = int(max(h, w, pix[:, 0].max() + 2, pix[:, 1].max() + 2))
    tid, bary = raster.rasterize_fast(pix[:, 0], pix[:, 1], F[:, 0] * -side, f_skin, size)
    xp = silhouette.photo_edges(person, skin, side, rows)
    slope = np.gradient(xp)
    sp = np.linalg.norm(M[0, :3])
    J, r = [], []
    for i, row in enumerate(rows):
        if not 0 <= row < size or np.isnan(xp[i]) or np.isnan(slope[i]):
            continue
        cols = np.nonzero(tid[row] >= 0)[0]
        if not len(cols):
            continue
        c = cols.max() if side > 0 else cols.min()
        t, bw = f_skin[tid[row, c]], bary[row, c]
        if bw @ F[t, 2] < front_z:                                      # ears / back of the head
            continue
        n = np.array([1.0, -slope[i]]) / np.hypot(1.0, slope[i])       # across the photo's outline, image plane
        J.append(n @ M[:, :3] @ np.einsum('v,vck->ck', bw, basis[t]) / sp)
        r.append((xp[i] - c) / np.hypot(1.0, slope[i]) / sp)
    return np.array(J).reshape(-1, basis.shape[2]), np.array(r)


def fit(lms, iterations=8, weights=None, depth=None, profiles=()):
    """lms: MediaPipe landmarks (468,3 px) of the photos, first = front. -> dict beta, psi, cams, L (468,3) metres in
    FLAME's frame. Alternates per-photo cameras and one linear solve for the coefficients (identity shared by all
    photos, one expression since they are one shoot). depth: (468,) the front photo's landmark depth in metres from
    the depth model (depthface.predict, NaN = none), toward the camera, taken relative to its mean. profiles: side
    photos [(rgb, side, points or None)] (silhouette.classify): FLAME's outline is fitted to theirs, forehead ->
    chin. With points (silhouette.SIDE_POINTS clicked on the photo, (3, 2) px) the camera comes from them every
    round and they are fitted as landmarks too; without, it is searched once the shape has settled
    (silhouette.profile_camera: head tilt guessed from the outline itself, which turned into shape error)."""
    m = model()
    ok = m['ok']
    beta, psi = np.zeros(N_SHAPE), np.zeros(N_EXPR)
    weights = weights or [1.0] * len(lms)
    sides = []
    if profiles:
        import silhouette
        sides = [(p[0], p[1], p[2] if len(p) > 2 else None) + silhouette.segment(p[0]) for p in profiles]
        basis = np.concatenate([m['shape'][:, :, :N_SHAPE], m['expr'][:, :, :N_EXPR]], 2).astype(np.float64)
        f_skin = m['f'][(m['f'] < SKIN).all(1)]
        pcams = None
    for it in range(iterations):
        L = landmarks(beta, psi)
        rows, rhs = [], []
        cams = []
        for lm, w in zip(lms, weights):
            use = ok & np.isfinite(lm[:, 0])
            M = _camera(L, lm, use)
            cams.append(M)
            s = np.linalg.norm(M[0, :3])
            B = np.concatenate([m['Ls'], m['Le']], 2)[use]               # (n, 3, k)
            J = np.einsum('ij,njk->nik', M[:, :3], B).reshape(-1, B.shape[2]) / s   # per-pixel residual in metres
            r = (lm[use, :2] - (m['L0'][use] @ M[:, :3].T + M[:, 3])).reshape(-1) / s
            rows.append(w * J)
            rhs.append(w * r)
            if depth is not None and not cams[1:]:   # front photo: its depth axis points at the camera
                d_use = use & np.isfinite(depth) & _inner()   # the depth map at the face's edge is part background
                # ... and so is it just inside the outline: cheek / temple points there (34, 137, 227, 139 at 0.9 of
                # the half width) read 10-19 mm deeper on one side than the other on frontal photos; one cheek was
                # pushed in and its ear squashed (635336)
                import texproj
                mid = lm[[1, 4, 168, 152, 10], 0].mean()
                half = np.nanmax(np.abs(lm[texproj.FACE_OVAL, 0] - mid))
                d_use &= np.abs(lm[:, 0] - mid) <= DEPTH_EDGE * half
                tw = -np.cross(M[0, :3], M[1, :3])
                tw /= np.linalg.norm(tw)
                Jz = np.einsum('j,njk->nk', tw, np.concatenate([m['Ls'], m['Le']], 2)[d_use])
                rz = depth[d_use] - m['L0'][d_use] @ tw
                rows.append(AI_W * (Jz - Jz.mean(0)))
                rhs.append(AI_W * (rz - rz.mean()))
        Bk = np.concatenate([m['Ls'], m['Le']], 2)
        for rgb, side, pts, person, skin in sides:   # clicked points: landmarks of the side view, every round
            if pts is None:
                continue
            import silhouette
            idx = silhouette.side_landmarks(L, side)
            X0, B = m['L0'][idx], Bk[idx]
            if len(pts) == 4:   # the ear: a FLAME vertex
                vi = tragus(side)
                X0 = np.vstack([X0, m['v'][vi]])
                B = np.concatenate([B, np.concatenate([m['shape'][vi, :, :N_SHAPE], m['expr'][vi, :, :N_EXPR]], 1)[None]])
            X = X0 + B @ np.concatenate([beta, psi])
            M, _ = silhouette.points_camera(X, pts, side)
            sp = np.linalg.norm(M[0, :3])
            rows.append(SIDE_PT_W * np.einsum('ij,njk->nik', M[:, :3], B).reshape(-1, B.shape[2]) / sp)
            rhs.append(SIDE_PT_W * (pts - (X0 @ M[:, :3].T + M[:, 3])).reshape(-1) / sp)
        if sides and it >= 2:     # the first rounds settle the shape from the landmarks, then the side outlines
            F = mesh(beta, psi)
            if pcams is None:
                import silhouette
                s_front = np.linalg.norm(cams[0][0, :3])
                nose = np.argsort(np.linalg.norm(F[:SKIN] - L[1], axis=1))[:6]
                pcams = [None if pts is not None else
                         silhouette.profile_camera(F[:SKIN], side, nose, rgb, s_front, person, skin)
                         for rgb, side, pts, person, skin in sides]
            front_z = L[[234, 454], 2].min() + 0.01
            for (rgb, side, pts, person, skin), cam in zip(sides, pcams):
                if pts is not None:
                    import silhouette
                    ear = F[tragus(side)] if len(pts) == 4 else None
                    cam = silhouette.points_camera(silhouette.side_model_points(L, side, ear), pts, side)
                if cam is None:
                    continue
                M = cam[0]
                ends = L[[10, 152]] @ M[:, :3].T + M[:, 3]
                Js, rs = _outline_rows(F, f_skin, M, side, np.arange(int(ends[:, 1].min()), int(ends[:, 1].max())),
                                       person, skin, front_z, basis)
                x0 = np.concatenate([beta, psi])
                rows.append(SIL_W * Js)
                rhs.append(SIL_W * (rs + Js @ x0))          # the gap is at the current shape: as a target for x
        J, r = np.vstack(rows), np.concatenate(rhs)
        k = J.shape[1]
        # prior: coefficients ~ N(0, 1); scaled to the landmarks' metre residuals (1 mm ~ PRIOR)
        lam = np.full(k, (PRIOR * 1e-3) ** 2)
        x = np.linalg.solve(J.T @ J + np.diag(lam), J.T @ r)
        beta, psi = x[:N_SHAPE], x[N_SHAPE:]
    return {'beta': beta, 'psi': psi, 'cams': cams, 'L': landmarks(beta, psi), 'L_neutral': landmarks(beta, 0 * psi)}


def _similarity(src, dst):
    """Umeyama: (s, R, t) with dst ~ s * R @ src + t (as fit.similarity; fit imports this module lazily)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sig, vt = np.linalg.svd(b.T @ a / len(src))
    S = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    R = u @ S @ vt
    s = (sig * np.diag(S)).sum() / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def _apply(T, p):
    s, R, t = T
    return s * p @ R.T + t


def fit3d(P, ok, verts=None, iterations=6, icp=4):
    """FLAME fitted to a base: its 3D landmarks P (468,3; fit.back_project) and, with verts, its whole face surface
    (closest points, a few rounds), so what FLAME then explains of the base is the base, not just its landmarks
    (transfer() would otherwise carry the rest of the base's own face, its nose say, into the result).
    -> dict beta, psi, T (FLAME frame -> P's frame, similarity)."""
    m = model()
    use = ok & m['ok']
    k = N_SHAPE + N_EXPR
    lmu = use & _inner()                 # the outline: by the surface fit below, not by where its landmarks landed
    Bl = np.concatenate([m['Ls'], m['Le']], 2)[lmu].reshape(-1, k)
    x = np.zeros(k)
    lam = np.eye(k) * (PRIOR * 1e-3) ** 2
    for _ in range(iterations):
        L = landmarks(x[:N_SHAPE], x[N_SHAPE:])
        s, R, t = _similarity(L[use], P[use])
        q = ((P[lmu] - t) @ R / s - m['L0'][lmu]).reshape(-1)        # target in FLAME's frame
        x = np.linalg.solve(Bl.T @ Bl + lam, Bl.T @ q)
    if verts is not None:
        V = np.asarray(verts, np.float64)
        lm = P[ok]
        V = V[np.array([np.min(np.linalg.norm(lm - v, axis=1)) for v in V]) < 0.008]   # the face only
        Ball = np.concatenate([m['shape'][:SKIN, :, :N_SHAPE], m['expr'][:SKIN, :, :N_EXPR]], 2).astype(np.float64)
        v0 = m['v'][:SKIN].astype(np.float64)
        for _ in range(icp):
            L = landmarks(x[:N_SHAPE], x[N_SHAPE:])
            s, R, t = _similarity(L[use], P[use])
            Vf = (V - t) @ R / s                                         # base face in FLAME's frame
            F = v0 + Ball @ x
            d2 = ((F[:, None] - Vf[None]) ** 2).sum(-1)
            j = d2.argmin(1)
            near = np.sqrt(d2[np.arange(len(F)), j]) < 0.006             # FLAME skin over the base's face
            Bd = Ball[near].reshape(-1, k)
            qd = (Vf[j[near]] - v0[near]).reshape(-1)
            w = np.sqrt(len(q) / max(len(qd), 1))                        # surface weighs as much as the landmarks
            q = ((P[lmu] - t) @ R / s - m['L0'][lmu]).reshape(-1)
            A = np.vstack([Bl, w * Bd])
            x = np.linalg.solve(A.T @ A + lam, A.T @ np.concatenate([q, w * qd]))
    L = landmarks(x[:N_SHAPE], x[N_SHAPE:])
    return {'beta': x[:N_SHAPE], 'psi': x[N_SHAPE:], 'T': _similarity(L[use], P[use])}


STEP = 0.006     # m, spacing of the dense control points on the base face
FACE_NEAR = 0.012  # m: FLAME vertices this close to one of its landmarks are its face (ears / scalp: not)


def transfer(verts, P, ok, photo, base):
    """The photo's face shape carried onto a base: FLAME as fitted to the photo minus FLAME as fitted to the base,
    taken at base face points. The photo's expression comes along, as the landmarks' own fit does (keeping the base's
    lost part of the shape FLAME files under expression: 1.81 vs 1.51 mm face error on 4 benchmark pairs).
    verts: the base's face vertices; photo: fit(); base: fit3d(). -> (points (k,3), displacements (k,3)) for a
    smooth field, points about STEP apart on the face (within 8 mm of a landmark)."""
    m = model()
    use = ok & m['ok']
    Fb = mesh(base['beta'], base['psi'])
    Fp = mesh(photo['beta'], photo['psi'])
    Lb = landmarks(base['beta'], base['psi'])
    Lp = landmarks(photo['beta'], photo['psi'])
    Fp = _apply(_similarity(Lp[use], Lb[use]), Fp)                   # overall size / pose: the base's
    Fb, Fp = _apply(base['T'], Fb)[:SKIN], _apply(base['T'], Fp)[:SKIN]
    # FLAME's own face only: its ears and scalp are held by nothing in a front photo, and the base points by the ears
    # (near landmark 234 / 454) took their displacement from there - 635336: the ear squashed 13 mm across, 18 deep
    Lb = _apply(base['T'], Lb)[use]
    face = np.array([np.min(np.linalg.norm(Lb - v, axis=1)) for v in Fb]) < FACE_NEAR
    Fb, Fp = Fb[face], Fp[face]
    lm = P[ok]
    near = np.array([np.min(np.linalg.norm(lm - v, axis=1)) for v in verts]) < 0.008
    pts = verts[near]
    _, first = np.unique(np.floor(pts / STEP).astype(int), axis=0, return_index=True)
    pts = pts[np.sort(first)]
    pts = pts[np.array([np.min(((Fb - p) ** 2).sum(-1)) for p in pts]) < FACE_NEAR ** 2]   # with a FLAME face match
    d2 = ((pts[:, None] - Fb[None]) ** 2).sum(-1)
    k = np.argsort(d2, 1)[:, :4]
    w = 1 / np.maximum(np.sqrt(np.take_along_axis(d2, k, 1)), 1e-4)
    w /= w.sum(1, keepdims=True)
    disp = np.einsum('pk,pkc->pc', w, (Fp - Fb)[k])
    return pts, disp
