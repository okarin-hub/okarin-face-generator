"""Photo -> reshaped PES face on one manually chosen base.

1. Render the base face (textured, front) and run MediaPipe on it and on the photo.
2. Trace each base landmark back to its exact spot on the mesh (triangle + barycentrics).
3. Align both MediaPipe landmark sets to those mesh points (similarity transform) and take
   the difference: MediaPipe's own bias cancels out, only the shape difference remains.
4. Spread that displacement over every vertex with an RBF field; neck bottom and back of the
   head are pinned so the head still meets the body in game. Hair gets the same field.
5. Strip the base's beard (beard.py), then project the photo onto face_bsm_alp of the
   reshaped mesh (texproj.py) and re-encode both textures.

usage: python fit.py <base face dir | auto> <photo> <out root> <player id> [library dir] [hair donor dir]
       python fit.py prep <out dir> <photo>...    (split contact sheets, classify photos; for the GUI)
                     [--sliders <json {shape.py key: mm}>] [--tex <json {texproj.DEFAULTS key: value}>]
                     [--texedit <layer npz from texedit.py>] [--extra <3/4 or side photo>]...
       ("auto" ranks the bases indexed by library.py and uses the best usable one;
        a hair donor dir transplants that base's hair onto the result, see hair.py;
        hair "auto" picks the donor by silhouette + color, see hairmatch.py)
"""
import json
import os
import sys
from pathlib import Path
# Prevent OpenBLAS/OMP multi-thread pool over-subscription & 0xC0000005 access violations
# when rakit.build_candidates runs 4 parallel Python worker threads on Windows!
for _k_thr in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k_thr, '1')
import cv2
import numpy as np
from PIL import Image
import base
import beard
import facediff
import fpk
import ftex
import hair
import hairshape
import shape
from fmdl import Fmdl
import texedit
import raster
import landmarks
import silhouette
import texproj
from make_test import build

# Trust in MediaPipe's depth (z) along a photo's own viewing axis. A ground-truth test (library
# face rendered front + 3/4, fitted onto another base) showed that depth adds nothing (0.5 was
# slightly worse than 0); depth comes from photos that see it in their image plane (3/4 views).
DEPTH = 0.0
DEPTH_DAMP = 1.0   # a weakly seen axis (one 3/4 photo's depth) is scaled by its total weight to this power
CHIN, EAR_L, EAR_R = 152, 234, 454


def to_3d(lm):
    """MediaPipe pixels (x right, y down, z away) -> right-handed y-up, z toward camera."""
    return lm * np.array([1.0, -1.0, -1.0])


def similarity(src, dst):
    """Umeyama: s, R, t with dst ~ s * R @ src + t."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sig, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(u @ vt))
    S = np.diag([1, 1, d])
    R = u @ S @ vt
    s = (sig * np.diag(S)).sum() / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def apply(T, p):
    s, R, t = T
    return s * p @ R.T + t


def fill_missing(P, lm, k=8):
    """Landmarks that missed the base mesh (NaN; 10 of 11 builds had some, mostly at the face outline), estimated for
    the geometry after the shape solve (beard / hair zones, eyes): an affine map from the base render's landmark
    space (lm, all 468) to 3D, fitted on the k nearest that hit it. Median 1-2 mm off, up to ~2 cm at the outline
    (MediaPipe's outline points are not symmetric either). The solve itself keeps them out (ok)."""
    P = P.copy()
    hit = np.nonzero(~np.isnan(P[:, 0]))[0]
    for i in np.nonzero(np.isnan(P[:, 0]))[0]:
        nb = hit[np.argsort(np.linalg.norm(lm[hit, :2] - lm[i, :2], axis=1))[:k]]
        coef = np.linalg.lstsq(np.hstack([lm[nb], np.ones((len(nb), 1))]), P[nb], rcond=None)[0]
        P[i] = np.append(lm[i], 1) @ coef
    return P


def back_project(r, lm_px, verts, tris):
    """Landmark pixels on the base render -> 3D points on the mesh (NaN where it hit nothing)."""
    out = np.full((len(lm_px), 3), np.nan)
    for i, (x, y) in enumerate(lm_px[:, :2]):
        xi, yi = int(x), int(y)
        if 0 <= xi < r['size'] and 0 <= yi < r['size'] and r['tri_id'][yi, xi] >= 0:
            out[i] = r['bary'][yi, xi] @ verts[tris[r['tri_id'][yi, xi]]]
    return out


def eye_occlusion(b):
    """Vertex arrays of the base face's eyeOcclusion meshes (where the game's eyeballs sit, portrait.eyeballs)."""
    return [np.array(b['fmdl'].positions(m)) for m in b['fmdl'].meshes if m['material'].startswith('fox_eyeOcclusion')]


def eyes_for(b, move=lambda p: p):
    """Stand-in eyeballs for raster.render(eyes=...): MediaPipe on an eyeless render read the lids too narrow (dark
    sockets), and the fit opened them wider than the photo's to make up (camarda: 0.36 vs 0.30 lid gap / width).
    move: the same change of frame or reshaping the face's vertices get."""
    import portrait
    return portrait.eye_meshes([move(o) for o in eye_occlusion(b)])


def view_of_base(b, P, ok, R):
    """Base landmarks as MediaPipe sees the base from a turned photo's viewpoint (rotation R maps
    the photo frame into the model frame). Returns (landmarks, visible mask): a landmark counts
    as visible when it lands within 6 mm of where the frontal pass put it (hidden ones are guesses)."""
    c = P[ok].mean(0)
    v_cam = (b['verts'] - c) @ R            # model -> photo-aligned frame
    r = raster.render(v_cam, b['uvs'], b['tris'], b['tex'], eyes=eyes_for(b, lambda p: (p - c) @ R))
    lm = landmarks.detect(r['img'])
    Pm = back_project(r, lm, v_cam, b['tris']) @ R.T + c
    vis = ok & ~np.isnan(Pm[:, 0])
    vis[vis] = np.linalg.norm(Pm[vis] - P[vis], axis=1) < 0.006
    return lm, vis


def photo_displacements(b, P, ok, lm_base, photos):
    """Per-landmark displacement combined over several photos (first = frontal).

    Each photo gives a full 3D estimate (photo landmarks minus base landmarks seen from the same
    view, both aligned onto the mesh), reliable within its image plane but weak along its own
    depth axis. Axis weights 1 - (1 - DEPTH) * n^2 (n = that photo's depth axis in model space)
    blend them, and the result is scaled by min(1, total weight): one frontal photo reproduces the
    old behaviour (x, y full, z * DEPTH); a 3/4 photo supplies the depth the frontal one lacks."""
    num, den = np.zeros((468, 3)), np.zeros((468, 3))
    used = []
    for i, lm in enumerate(photos):
        T = similarity(to_3d(lm)[ok], P[ok])
        R = T[1]
        if i == 0:
            n, lm_b, vis = np.array([0.0, 0.0, 1.0]), lm_base, ok.copy()  # primary photo: frontal
        else:
            n = R @ np.array([0.0, 0.0, 1.0])
            lm_b, vis = view_of_base(b, P, ok, R)
        yaw = float(np.degrees(np.arctan2(n[0], n[2])))
        if vis.sum() < 150:
            print(f'photo {i + 1}: only {int(vis.sum())} usable landmarks, skipped')
            used.append({'vis': np.zeros(468, bool), 'yaw': yaw})
            continue
        A_p = apply(similarity(to_3d(lm)[vis], P[vis]), to_3d(lm))
        A_b = apply(similarity(to_3d(lm_b)[vis], P[vis]), to_3d(lm_b))
        w = vis[:, None] * (1 - (1 - DEPTH) * n ** 2)[None]
        num += w * (A_p - A_b)
        den += w
        used.append({'vis': vis, 'yaw': yaw})
        print(f'photo {i + 1}: yaw {yaw:+.0f} deg, {int(vis.sum())} landmarks')
    D = np.where(den > 0, num / np.maximum(den, 1e-9), 0) * np.minimum(den, 1) ** DEPTH_DAMP
    return D[ok], used


AI_DEPTH = 0.8   # share of the depth model's reading used (dev/depth_audit.py: 20% less depth error on 300 bases)


def solve(b, photo_rgb, sliders=None, extra_rgbs=(), depth=0, face_model=0, side_shape=0, side_points=(), ear_shape=0):
    """sliders: {shape.py key: mm} added on top of the photo fit. extra_rgbs: more photos of the
    same person (3/4 or side views) that refine depth and feed the texture. face_model: the face's shape from the
    FLAME head model fitted to the photos (flame.py), carried onto the base as a dense field, instead of the
    landmarks' own displacements. side_shape: 90-degree side photos shape the profile too; off, they only texture
    (their camera must be guessed from the outline itself, and the guess - head tilt above all - turned into shape
    error: 1.44 mm face error front only, 1.55 with a side photo, 1.67 with one 10 deg pitched). side_points: per
    extra photo, None or the silhouette.SIDE_POINTS the user clicked on it ((3, 2) px): that side photo's camera
    comes from them, and it shapes the profile whatever side_shape says."""
    r = raster.render(b['verts'], b['uvs'], b['tris'], b['tex'], eyes=eyes_for(b))
    lm_base = landmarks.detect(r['img'])
    lms, rgbs, sides = [landmarks.detect(photo_rgb)], [photo_rgb], [0]
    profiles = []  # (rgb, side, clicked points or None): 90-degree views, outline only
    back_rgbs = []  # 180-degree rear views: bare back-of-neck texture only
    for i, rgb in enumerate(extra_rgbs, 2):
        kind, lm, side = silhouette.classify(rgb)
        if kind in ('front', 'turned'):
            lms.append(lm)
            rgbs.append(rgb)
            sides.append(side)
        elif kind == 'profile':
            pts = side_points[i - 2] if i - 2 < len(side_points) else None
            profiles.append((rgb, side, None if pts is None else np.asarray(pts, float)))
            print(f'photo {i}: side view ({"left" if side < 0 else "right"}), outline only'
                  + (f', camera from {len(pts)} clicked points' if pts is not None else ''))
        else:
            back_rgbs.append(rgb)
            print(f'photo {i}: back of the head (nape skin texture)')
    lm_photo = lms[0]
    P = back_project(r, lm_base, b['verts'], b['tris'])
    ok = ~np.isnan(P[:, 0])
    assert ok.sum() > 300, f'only {ok.sum()} landmarks landed on the mesh'

    D, views = photo_displacements(b, P, ok, lm_base, lms)
    gb = None   # FLAME fitted to the base: the dense transfer, and the ear point of the clicked side points
    if face_model:
        import flame
        if not (flame.DIR / 'flame.npz').exists():   # not in the repo: the user's own download (dev/flame_convert.py)
            print('face model: models/flame/flame.npz missing, shape from the landmarks only')
            face_model = 0
        else:
            gb = flame.fit3d(P, ok, b['verts'])
    for k, (rgb, side, pts) in enumerate(profiles):   # clicked points: in any order; a wrong set is dropped
        ear = None
        if pts is not None:
            pts = silhouette.order_side_points(pts, side)
            if len(pts) == 4 and gb is not None:
                ear = flame.base_tragus(gb, side, b['verts'])
            pts = pts[:3] if ear is None else pts   # no face model: no ear point on the base
            idx = silhouette.side_landmarks(P, side)
            why = ('landmarks off the mesh' if not ok[idx].all() else
                   silhouette.check_points_camera(silhouette.side_model_points(P, side, ear), pts, side)[1])
            if isinstance(why, str):
                print(f'WARNING side photo points not used ({why}): mark nose tip, outer eye corner, under the chin '
                      f'and the front of the ear canal again; the side photo gives texture only')
                pts, ear = None, None
            else:
                print(f'side photo points: head tilt {silhouette.points_camera(silhouette.side_model_points(P, side, ear), pts, side)[1]:+.0f} deg'
                      f'{" (ear point used)" if ear is not None else ""}')
        profiles[k] = (rgb, side, pts, ear)
    shaping = [p for p in profiles if side_shape or p[2] is not None]
    if len(shaping) < len(profiles):
        print(f'{len(profiles) - len(shaping)} side photo(s): texture only (no clicked points, side outline off)')
    dense = None
    if face_model:
        pred = None
        if depth:
            import depthface
            pred = depthface.predict(photo_rgb, lm_photo)
        g = flame.fit(lms, depth=pred, profiles=shaping)
        dense = flame.transfer(b['verts'], P, ok, g, gb)
        if pred is not None:   # the depth reading may not push an eye out (bulging eye) or hook the nose excessively
            plain = flame.transfer(b['verts'], P, ok, flame.fit(lms, profiles=shaping), gb)
            push = eye_push(dense, P) - eye_push(plain, P)
            # Guard frontal-only AI depth from hooking/overshooting nose tip > 6.5 mm Z or > 5.5 mm Y without 3/4 or side
            # confirmation (allows genuine Southeast Asian / African nasal-bridge flattening like -5..-7 mm Z!)
            nose_bad = False
            if len(lms) == 1 and not shaping and np.isfinite(P[1]).all() and len(dense[0]) and len(plain[0]):
                j_d = np.argmin(np.linalg.norm(dense[0] - P[1], axis=1))
                j_p = np.argmin(np.linalg.norm(plain[0] - P[1], axis=1))
                nd = dense[1][j_d] - plain[1][j_p]
                if abs(nd[2]) > 0.0065 or abs(nd[1]) > 0.0055:
                    nose_bad = True
                    print(f'AI depth damped: nose shift {np.round(nd * 1000, 1)} mm vs landmarks (blending 50%)')
                    dense = (dense[0], 0.5 * (dense[1] + plain[1])) if len(dense[0]) == len(plain[0]) else plain
            if np.abs(push).max() > EYE_PUSH_MAX or abs(push[0] - push[1]) > EYE_PUSH_SIDES:
                print(f'AI depth left out: it moved the eyes {np.round(push * 1000, 1)} mm deep (one eye only / too far)')
                pred, dense = None, plain
            elif nose_bad and len(dense[0]) != len(plain[0]):
                pred = None
        D = np.zeros_like(D)     # the landmarks keep only what the precision / outline passes add
        print(f'face model: {len(lms)} photo(s){" + AI depth" if pred is not None else ""}'
              f'{f" + {len(shaping)} side outline(s)" if shaping else ""}, '
              f'{len(dense[0])} face points, mean change {1000 * np.linalg.norm(dense[1], axis=1).mean():.1f} mm')
    elif depth:  # the front photo has no depth of its own: the depth model's reading (depthface.py); 3/4 photos added none (dev/multiview_audit.py)
        import depthface
        pred = depthface.predict(photo_rgb, lm_photo)
        if pred is not None:
            m = ok & ~np.isnan(pred)
            dz = np.zeros(468)
            dz[m] = (pred[m] - pred[m].mean()) - (P[m, 2] - P[m, 2].mean())
            D[:, 2] += AI_DEPTH * dz[ok]
            print(f'AI depth: {int(m.sum())} landmarks, change {1000 * np.abs(dz[m]).mean():.1f} mm mean, '
                  f'nose tip {1000 * dz[1]:+.1f} mm')

    # pins: lower neck (2.2 cm under the chin) and the back of the skull strictly BEHIND the entire 3D ear cartilage
    # (pinning at ear_z - 10 mm previously sliced through the middle of the ear lobe, folding/inverting ear triangles!)
    v = b['verts']
    ear_z_min = float(np.nanmin(P[[EAR_L, EAR_R], 2]))
    ear_y_mid = float(np.nanmean(P[[EAR_L, EAR_R], 1]))
    ear_cx = float(np.nanmean(P[[EAR_L, EAR_R], 0]))
    in_ear_box = ((v[:, 1] > ear_y_mid - 0.045) & (v[:, 1] < ear_y_mid + 0.048)
                  & (np.abs(v[:, 0] - ear_cx) > 0.048))
    pin = (v[:, 1] < P[CHIN, 1] - 0.022) | (v[:, 2] < np.where(in_ear_box, ear_z_min - 0.048, ear_z_min - 0.018))
    pins = np.unique(np.round(v[pin], 5), axis=0)
    # everything the shape sliders need, so the GUI can re-solve live without MediaPipe
    cache = {'P': P, 'ok': ok, 'D_photo': D, 'pins': pins, 'top_y': float(v[:, 1].max()),
             'eyes': texproj.eye_mask(v, b['uvs'], P), 'brows': texproj.brow_mask(v, b['uvs'], P)}
    cache['neck_axis'], cache['neck_ring'] = shape.neck_params(v, b['tris'], P)
    ears = shape.ear_points(v, b['uvs'], b['tris'])
    if ears is not None:
        cache.update(ears)
        cache['ears'] = texproj.ear_mask(b['uvs'], b['tris'])   # ear_points: a template base, so never None
    if dense is not None:
        cache['X_dense'], cache['D_dense'] = dense
    fit_outlines(b, cache, lms, rgbs, sides, views, shaping)
    # Post-FLAME XY-only feature precision pass: preserves FLAME's smooth 3D depth (Z=0!) while snapping eyes,
    # lips, eyebrows, nose wings/tip/bridge — and gently cheek/jaw contour on frontal portraits — accurately to the
    # photo (fixes European-prior nose narrowing, 2-3 mm brow drift, and gaunt cheek/jaw width on SEA/diverse faces).
    import mouth
    _NOSE_REF = list(shape.NOSE_WINGS) + [1, 2, 4, 5, 6, 19, 45, 48, 49, 64, 94, 98, 115, 131, 168, 195, 197,
                                          220, 275, 278, 279, 294, 327, 344, 360, 440]
    _JAW_CHEEK_REF = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 58, 132, 288, 361,
                      50, 280, 101, 330, 123, 352, 147, 376, 205, 425]
    keep_out = len(lms) > 1 or bool(shaping)
    front_yaw = abs(views[0]['yaw']) if views else 99.0
    refine(b, cache, lm_photo, keep_outline=keep_out, rounds=3 if dense is None else 8,
           only=None if dense is None else list(shape.EYE_R) + list(shape.EYE_L) + mouth.LIPS + list(shape.BROWS) + _NOSE_REF,
           soft=None if (dense is None or keep_out or front_yaw >= 7.0) else _JAW_CHEEK_REF)
    match_lids(b, cache, lm_photo)
    if ear_shape and 'ear_hinge' in cache:   # last: the photo's camera is fitted to the finished face
        import ears
        ears.fit_ears(b, cache, photo_rgb, lm_photo)
    field, D = shape.build_field(cache, sliders)

    stats = {'landmarks_on_mesh': int(ok.sum()), 'pins': len(pins),
             'mean_shift_mm': float(np.linalg.norm(D, axis=1).mean() * 1000),
             'max_shift_mm': float(np.linalg.norm(D, axis=1).max() * 1000)}
    # every usable photo, with the reshaped mesh points of its visible landmarks (texture cameras)
    photos = [{'rgb': rgb, 'lm': lm, 'vis': v['vis'], 'points': P[v['vis']] + field(P[v['vis']])}
              for rgb, lm, v in zip(rgbs, lms, views) if v['vis'].any()]
    photos += side_views(b, field, P, ok, lms[0], profiles, gb=gb, back_rgbs=back_rgbs)
    return {'field': field, 'stats': stats, 'render': r, 'lm_base': lm_base, 'cache': cache,
            'lm_photo': lm_photo, 'ok': ok, 'P': fill_missing(P, lm_base), 'points': P[ok] + field(P[ok]),
            'photos': photos}


EYES_LM = ((159, 145, 33, 133), (386, 374, 263, 362))   # per eye: upper lid, lower lid, two corners

# Ordered eyelid contour arcs (outer corner -> lid -> inner corner) and anatomical parabolic arch weights.
# Moving lid landmarks smoothly along their arc AND cushioning the adjacent orbital ring (~2-16 mm outside the lid)
# prevents biharmonic RBF shear walls that otherwise crumpled thin Konami eyelids into backfacing sawtooth folds!
_EYE_ARCS = (
    ([33, 246, 161, 160, 159, 158, 157, 173, 133], [33, 7, 163, 144, 145, 153, 154, 155, 133]),
    ([263, 466, 388, 387, 386, 385, 384, 398, 362], [263, 249, 390, 373, 374, 380, 381, 382, 362]),
)
_UP_ARCH_W = {159: 1.00, 158: 0.88, 160: 0.88, 157: 0.62, 161: 0.62, 173: 0.28, 246: 0.28,
              386: 1.00, 385: 0.88, 387: 0.88, 384: 0.62, 388: 0.62, 398: 0.28, 466: 0.28}
_LO_ARCH_W = {145: 1.00, 144: 0.85, 153: 0.85, 163: 0.55, 154: 0.55, 7: 0.22, 155: 0.22,
              374: 1.00, 373: 0.85, 380: 0.85, 390: 0.55, 381: 0.55, 249: 0.22, 382: 0.22}
_EYE_PROTECTED = (set(shape.EYE_R) | set(shape.EYE_L) | set(shape.BROWS) | set(shape.LIPS)
                  | set(shape.NOSE_BRIDGE) | set(shape.NOSE_TIP))


def _smooth_cushion_eyes(P, ok, D_photo, cushion=True, base_D=None):
    """Smooth eyelid displacements along each upper/lower arc (removing per-landmark MediaPipe jitter & sawtooth
    bumps on the thin lower-lid rim) and cushion the adjacent orbital ring (2.5-16 mm outside each eye, split cleanly
    between upper/lower hemifields) so `shape.rbf_field` never pins the skin 2.5 mm from a moving eyelid at zero!
    When `base_D` is given, only the delta `D_photo - base_D` is cushioned onto orbital neighbors (safe for non-FLAME)."""
    full = np.zeros((468, 3), float)
    full[ok] = D_photo
    ref = np.zeros((468, 3), float)
    if base_D is not None:
        ref[ok] = base_D
    # 1. Arc-smooth eyelid contours (endpoints stay anchored, interior landmarks curve smoothly; tight lower-lid clamp)
    for up_arc, lo_arc in _EYE_ARCS:
        for arc, passes, is_lo in ((up_arc, 3, False), (lo_arc, 5, True)):
            for _ in range(passes):
                nxt = full.copy()
                for k in range(1, len(arc) - 1):
                    i0, i1, i2 = arc[k - 1], arc[k], arc[k + 1]
                    if ok[i0] and ok[i1] and ok[i2]:
                        nxt[i1] = 0.25 * full[i0] + 0.50 * full[i1] + 0.25 * full[i2]
                full = nxt
            if is_lo and base_D is None:
                for idx in arc[1:-1]:
                    if ok[idx]:
                        full[idx, 1] = float(np.clip(full[idx, 1], -0.0014, 0.0012))
                        full[idx, 0] = float(np.clip(full[idx, 0], -0.0015, 0.0015))
    if not cushion:
        return full[ok]
    # 2. Cushion orbital neighbors (split upper vs lower hemifield relative to each eye's corner line)
    delta = full - ref
    for up_arc, lo_arc in _EYE_ARCS:
        c0, c1 = up_arc[0], up_arc[-1]
        if not (ok[c0] and ok[c1]):
            continue
        eye_y = 0.5 * (P[c0, 1] + P[c1, 1])
        up_src = [i for i in up_arc if ok[i] and np.isfinite(P[i]).all()]
        lo_src = [i for i in lo_arc if ok[i] and np.isfinite(P[i]).all()]
        all_src = list(dict.fromkeys(up_src + lo_src))
        if not all_src:
            continue
        for j in range(468):
            if not ok[j] or j in _EYE_PROTECTED or not np.isfinite(P[j]).all():
                continue
            d_min = float(np.linalg.norm(P[all_src] - P[j], axis=1).min())
            if d_min >= 0.016:
                continue
            src = up_src if P[j, 1] >= eye_y else lo_src
            ds = np.linalg.norm(P[src] - P[j], axis=1)
            w_src = np.exp(-(ds ** 2) / (2.0 * 0.006 ** 2))
            d_eye = (w_src[:, None] * delta[src]).sum(0) / (w_src.sum() + 1e-12)
            t = float(np.clip((0.016 - d_min) / (0.016 - 0.0025), 0.0, 1.0))
            fall = t * t * (3.0 - 2.0 * t)
            if base_D is None:
                full[j] = full[j] * (1.0 - 0.85 * fall) + d_eye * (0.85 * fall)
            else:
                full[j] = ref[j] + delta[j] * (1.0 - 0.85 * fall) + d_eye * (0.85 * fall)
    return full[ok]


def eye_aperture(lm):
    """(2,) lid gap / eye width of each eye in a landmark set (image plane)."""
    return np.array([np.linalg.norm(lm[u, :2] - lm[d, :2]) / max(np.linalg.norm(lm[a, :2] - lm[c, :2]), 1e-6)
                     for u, d, a, c in EYES_LM])


def match_lids(b, cache, lm_photo, rounds=6):
    """Each eye closed (never opened: see below) until its lid gap / width on a render matches the photo's: the general landmark passes
    left the lids as open as the base's (Arema on base 122869: 0.124 / 0.111 against 0.105 / 0.108 - a staring
    look). Moves that eye's upper and lower lid landmarks smoothly along a parabolic eyelid arch (85% upper / 15%
    lower) AND cushions the adjacent orbital ring so thin Konami lower lids NEVER fold, crinkle, or pinch."""
    P, ok, v = cache['P'], cache['ok'], b['verts']
    at = np.cumsum(ok) - 1                       # landmark index -> row of D_photo
    has_flame = 'X_dense' in cache and len(cache['X_dense']) > 0
    D_base = None if has_flame else cache['D_photo'].copy()
    want = eye_aperture(lm_photo)
    want = np.maximum(want, 0.75 * want.max())   # a wink / half-shut eye in the photo is not copied (0.095 vs 0.293)
    best = None
    lid_cap = 0.0028   # +-2.8 mm cumulative upper-lid shift; lower lid stays tightly capped in _smooth_cushion_eyes
    UP_SHARE, LO_SHARE = 0.85, 0.15

    def _shift_lid(D_arr, side, delta_y):
        """Apply smooth parabolic vertical opening/closing (+delta_y = open wider, -delta_y = close)."""
        for i, w_a in _UP_ARCH_W.items():
            if i in side and ok[i]:
                D_arr[at[i], 1] = float(np.clip(D_arr[at[i], 1] + delta_y * UP_SHARE * w_a, -lid_cap, lid_cap))
        for i, w_a in _LO_ARCH_W.items():
            if i in side and ok[i]:
                D_arr[at[i], 1] = float(np.clip(D_arr[at[i], 1] - delta_y * LO_SHARE * w_a, -0.0014, 0.0012))

    def _balance_lid_gaps():
        for _step in range(2):
            fld, _ = shape.build_field(cache, None)
            Pf_c = P + fld(np.nan_to_num(P))
            if np.isnan(Pf_c[[159, 145, 386, 374], 1]).any():
                return
            g_r = float(Pf_c[159, 1] - Pf_c[145, 1])
            g_l = float(Pf_c[386, 1] - Pf_c[374, 1])
            D_c = cache['D_photo'].copy()
            changed = False
            if _step == 0:
                # 1. Floor: an open human eye must keep >= 4.6 mm 3D vertical lid landmark gap
                for side, g_cur in ((shape.EYE_R, g_r), (shape.EYE_L, g_l)):
                    if g_cur < 0.0046:
                        _shift_lid(D_c, side, 0.0048 - g_cur)
                        changed = True
            else:
                # 2. Bilateral balance (recomputed AFTER floor!): keep L/R within 0.5 mm symmetrically
                if abs(g_r - g_l) > 0.0005:
                    g_tgt = float(np.clip(0.5 * (g_r + g_l), 0.0048, 0.0074))
                    for side, g_cur in ((shape.EYE_R, g_r), (shape.EYE_L, g_l)):
                        diff = g_cur - g_tgt
                        if abs(diff) > 0.00025:
                            _shift_lid(D_c, side, -float(np.clip(diff, -0.0018, 0.0018)))
                            changed = True
            if changed:
                cache['D_photo'] = _smooth_cushion_eyes(P, ok, D_c, cushion=True, base_D=D_base)

    _balance_lid_gaps()
    for it in range(rounds):
        field, _ = shape.build_field(cache, None)
        r = raster.render(v + field(v), b['uvs'], b['tris'], b['tex'], eyes=eyes_for(b, lambda p: p + field(p)))
        try:
            lm = landmarks.detect(r['img'])
        except (AssertionError, ValueError, RuntimeError):
            break
        got = eye_aperture(lm)
        if it == 0:   # closed toward the photo's, never opened wider than the base's: opened, the eyeball's white
            want = np.minimum(want, got)   # showed round the iris - a staring, bulging eye (QC: 6cb9ed81)
        err = float(np.abs(got - want).max())
        print(f'eyelids {it}: render {np.round(got, 3)} photo {np.round(want, 3)}')
        if best is None or err < best[0] - 1e-4:
            best = (err, cache['D_photo'].copy())
        elif err > best[0] + 0.004:
            break  # diverged — roll back to best!
        if err < 0.004:
            break
        D = cache['D_photo'].copy()
        Pd = P + field(np.nan_to_num(P))
        gaps = []
        for (u, d, a, c), g, w in zip(EYES_LM, got, want):
            width = np.linalg.norm(Pd[a] - Pd[c])
            # Gentle 1.35x gain & +-1.4 mm per-round clamp prevents overshoot oscillation
            gaps.append(float(np.clip(1.35 * (g - w) * width, -0.0014, 0.0014)))
        for (u, d, a, c), gap, g_now in zip(EYES_LM, gaps, got):
            side = shape.EYE_R if u in shape.EYE_R else shape.EYE_L
            # Never close an eye whose 3D vertical gap is <= 4.7 mm OR rendered aperture is already <= 0.21!
            cur_3d_gap = float(Pd[u, 1] - Pd[d, 1]) if not np.isnan(Pd[[u, d], 1]).any() else 0.008
            if gap > 0 and (cur_3d_gap <= 0.0047 or g_now <= 0.21):
                continue
            _shift_lid(D, side, -gap)
        cache['D_photo'] = _smooth_cushion_eyes(P, ok, D, cushion=True, base_D=D_base)
    if best is not None:
        cache['D_photo'] = best[1]
    _balance_lid_gaps()


def refine(b, cache, lm_photo, rounds=3, keep_outline=False, only=None, soft=None):
    """Precision pass: render the reshaped head, find its landmarks again and move the mesh by what is still
    off from the photo, while that keeps improving. When `only` is given (post-FLAME), moves strictly in the
    photo XY plane (Z=0) so FLAME's smooth 3D depth stays untouched; optional `soft` landmarks (cheek/jaw contour
    on frontal portraits) move gently (0.55x) with a smooth cap so face fullness matches the photo without creases."""
    P, ok, v = cache['P'], cache['ok'], b['verts']
    axes = np.array([1.0, 1.0, 0.0 if only is not None else DEPTH])
    movable = ok.copy()
    soft_m = np.zeros(468, bool)
    if keep_outline:
        movable[texproj.FACE_OVAL] = False
    if only is not None:
        core_m = ok & np.isin(np.arange(468), only)
        if soft is not None and not keep_outline:
            soft_m = ok & np.isin(np.arange(468), soft) & ~core_m
        movable = core_m | soft_m
    best = None
    for it in range(rounds + 1):
        field, _ = shape.build_field(cache, None)
        verts = v + field(v)
        r = raster.render(verts, b['uvs'], b['tris'], b['tex'], eyes=eyes_for(b, lambda p: p + field(p)))
        try:
            lm = landmarks.detect(r['img'])
        except (AssertionError, ValueError, RuntimeError) as e:
            print(f'precision pass {it}: no landmarks on the render ({e})')
            break
        Q = back_project(r, lm, verts, b['tris'])
        use = ok & ~np.isnan(Q[:, 0])
        Pd = P + field(P)
        A_p = apply(similarity(to_3d(lm_photo)[use], Pd[use]), to_3d(lm_photo))
        A_r = apply(similarity(to_3d(lm)[use], Pd[use]), to_3d(lm))
        R = (A_p - A_r) * axes
        gap = float(np.linalg.norm(R[use & movable][:, :2], axis=1).mean() * 1000)   # what this pass may move
        print(f'precision pass {it}: landmark gap {gap:.2f} mm')
        if best is not None and (gap > best[0] * 0.98 or (it >= 2 and best[0] - gap < 0.03)):
            break
        best = (gap, cache['D_photo'].copy())
        if it == rounds or (only is not None and gap < 0.35):   # converged to sub-0.35mm: stop early (saves ~2.5s!)
            break
        add = np.zeros((468, 3))
        sel = use & movable
        # Core facial features move smoothly; lower eyelid vertices are damped (0.45x) and tightly capped (2.5 mm)
        # so thin Konami lower-eyelid mesh rims NEVER kink into sawtooth bumps over the eyeball (Dedik/Hanif/Saddil)!
        lo_lid_m = np.isin(np.arange(468), list(shape.LOWER_LIDS))
        eye_m = np.isin(np.arange(468), list(shape.EYE_R) + list(shape.EYE_L))
        step_w = np.where(soft_m, 0.55, np.where(lo_lid_m, 0.45, 0.85 if only is not None else 1.0))[:, None]
        add[sel] = R[sel] * step_w[sel]
        # When refining features on top of FLAME, gently cushion adjacent chin/corner landmarks and cap cumulative
        # local pull so lip corners, eyelids, nose wings, and jawlines NEVER fold or invert triangles!
        if only is not None:
            lip_nbr = [18, 200, 164, 167, 393, 57, 287, 43, 273, 106, 335, 182, 406, 83, 313]
            sel_idx = np.nonzero(sel)[0]
            if len(sel_idx):
                for j in lip_nbr:
                    if ok[j] and not movable[j] and np.isfinite(P[j]).all():
                        d_nb = np.linalg.norm(P[sel_idx] - P[j], axis=1)
                        k_nb = sel_idx[d_nb < 0.016]
                        if len(k_nb):
                            w_nb = np.exp(-((P[k_nb] - P[j]) ** 2).sum(1) / (2.0 * 0.008 ** 2))
                            add[j] = 0.45 * (w_nb[:, None] * add[k_nb]).sum(0) / (w_nb.sum() + 1e-12)
            cand = cache['D_photo'] + add[ok]
            mag = np.linalg.norm(cand, axis=1, keepdims=True)
            cap = np.where(eye_m[ok], 0.0026, np.where(soft_m[ok], 0.0045, 0.0042))[:, None]
            cand = np.where(mag > cap, cand * (cap / np.maximum(mag, 1e-9)), cand)
            if eye_m[sel].any():
                cand = _smooth_cushion_eyes(P, ok, cand, cushion=True)
            cache['D_photo'] = cand
        else:
            cache['D_photo'] = cache['D_photo'] + add[ok]
    if best is not None:
        cache['D_photo'] = best[1]
        cache['landmark_gap_mm'] = best[0]


def side_views(b, field, P, ok, lm_front, profiles, gb=None, back_rgbs=()):
    """Side & back photos as texture sources: side cameras found on the final mesh (silhouette.profile_camera),
    anchored to the TRUE 3D ear tragus (flame.base_tragus) instead of mid-cheek MediaPipe 234/454 so 90-deg photos
    unlock the full rear cheek, jawline & sideburn without ever painting onto the ear cartilage!
    When a 4th rear (180-deg) photo is present, also adds a clean lower back-of-neck nape view."""
    if not profiles and not back_rgbs:
        return []
    v = b['verts']
    deformed = v + field(v)
    inner = ok.copy()
    inner[texproj.FACE_OVAL] = False
    M0, _ = texproj.fit_camera(P[inner] + field(P[inner]), lm_front[inner])
    s_front = np.sqrt(abs(np.linalg.det(M0[:, :2])))
    nose = np.argsort(np.linalg.norm(v - P[1], axis=1))[:6]
    ears = P[[EAR_L, EAR_R]] + field(np.nan_to_num(P[[EAR_L, EAR_R]]))
    front_z = float(np.nanmin(np.where(np.isnan(P[[EAR_L, EAR_R], 2]), np.nan, ears[:, 2])))
    # True 3D ear tragus on both sides (22-38 mm further back than mid-cheek MediaPipe 234/454!):
    tragus_by_side = {}
    if gb is not None:
        try:
            import flame
            for s in (-1, 1):
                tr0 = flame.base_tragus(gb, s, v)
                tragus_by_side[s] = tr0 + field(tr0[None])[0]
        except Exception:  # noqa: BLE001
            tragus_by_side = {}
    if len(tragus_by_side) < 2:
        # Geometric fallback: frontmost ear-pinna protrusion on the deformed mesh
        cx_d = float(np.nanmean(ears[:, 0]))
        ey_d = float(np.nanmean(ears[:, 1]))
        eh_d = max(float(abs(ears[0, 0] - ears[1, 0]) * 0.5), 0.058)
        for s in (-1, 1):
            # side +1 looks from x < 0, side -1 looks from x > 0
            x_sel = (deformed[:, 0] < cx_d - eh_d) if s > 0 else (deformed[:, 0] > cx_d + eh_d)
            ev = deformed[x_sel & (deformed[:, 1] > ey_d - 0.03) & (deformed[:, 1] < ey_d + 0.03)]
            tz_fb = float(np.percentile(ev[:, 2], 92)) if len(ev) > 10 else (front_z - 0.022)
            tragus_by_side[s] = np.array([cx_d - s * eh_d, ey_d, tz_fb], dtype=np.float64)
    out = []
    Pd = P + field(np.nan_to_num(P))
    # Symmetric safe tragus Z (frontmost of the two ears so neither side ever clips into the dark ear canal!)
    tz_sym = max(float(tragus_by_side[-1][2]), float(tragus_by_side[1][2]))
    ey_sym = 0.5 * (float(tragus_by_side[-1][1]) + float(tragus_by_side[1][1]))
    eye_h_d = max(float(abs(Pd[33, 0] - Pd[263, 0]) * 0.5), 0.036)
    for rgb, side, pts, ear in profiles:
        person, skin = silhouette.segment(rgb)
        idx = silhouette.side_landmarks(Pd, side)
        X = silhouette.side_model_points(Pd, side, None if ear is None else ear + field(ear[None])[0])
        cam = (silhouette.points_camera(X, pts, side) if pts is not None and ok[idx].all() else
               silhouette.profile_camera(deformed, side, nose, rgb, s_front, person, skin, front_z=front_z))
        if cam is not None:
            out.append({'rgb': rgb, 'lm': None, 'M': cam[0], 'toward': [-side, 0.0, 0.0], 'front_z': front_z,
                        'tragus_z': tz_sym, 'ear_y': ey_sym, 'eye_half': eye_h_d, '_side': side})
    if len({o['toward'][0] for o in out}) == 1:
        # one side only: also mirrored onto the other cheek (a face is near symmetric; the front photo sees that
        # cheek edge-on, stretched). Pixel of point x = M @ (mirror of x about the face's midline x0)
        mid = P[[1, 9, 152]]
        x0 = float(np.mean(mid[:, 0] + field(mid)[:, 0]))
        o = out[0]
        Mm = o['M'].copy()
        Mm[:, 3] += 2 * x0 * o['M'][:, 0]
        Mm[:, 0] *= -1
        out.append(dict(o, M=Mm, toward=[-o['toward'][0], 0.0, 0.0], mirror=True))
    if back_rgbs:
        Mb = silhouette.back_camera(deformed, back_rgbs[0], s_front, Pd)
        if Mb is not None:
            tz_min = min(float(tragus_by_side[-1][2]), float(tragus_by_side[1][2]))
            out.append({'rgb': back_rgbs[0], 'lm': None, 'M': Mb, 'toward': [0.0, 0.0, -1.0],
                        'back': True, 'tragus_z': tz_min, 'ear_y': ey_sym})
    return out


def fit_outlines(b, cache, lms, rgbs, sides, views, profiles, iterations=3):
    """Refine cache['D_photo'] so the face outline matches the turned photos (silhouette.py):
    3/4 views through their landmark cameras, and (only when face_model=0) side views through a searched camera.
    When face_model=1, FLAME already fits 90-degree side profiles globally with full anatomical prior (running
    unconstrained landmark-only outline steps on top of FLAME double-fit the profile and created nose/chin kinks)."""
    has_flame = 'X_dense' in cache and len(cache['X_dense']) > 0
    use_profiles = () if has_flame else profiles
    turned = [j for j in range(1, len(lms)) if sides[j] and views[j]['vis'].sum() >= 150]
    if not turned and not use_profiles:
        return
    P, ok, v = cache['P'], cache['ok'], b['verts']
    front_z = np.nanmin(P[[EAR_L, EAR_R], 2]) + 0.01       # outline points must lie in front of the ears
    nose = np.argsort(np.linalg.norm(v - P[1], axis=1))[:6]
    segs = [silhouette.segment(p[0]) for p in use_profiles]
    # cameras once, before any outline correction, from landmarks the corrections don't move
    # (eyes, nose, mouth; not the face contour): refitting them each pass let the jaw outline drag
    # the camera sideways, narrowing one cheek and widening the other
    field, _ = shape.build_field(cache, None)
    inner = ok.copy()
    inner[texproj.FACE_OVAL] = False
    cams = {}
    for j in turned:
        use = views[j]['vis'] & inner
        cams[j] = texproj.fit_camera(P[use] + field(P[use]), lms[j][use])[0]
    M0, _ = texproj.fit_camera(P[inner] + field(P[inner]), lms[0][inner])
    s_front = np.sqrt(abs(np.linalg.det(M0[:, :2])))
    deformed0 = v + field(v)
    Pd = P + field(np.nan_to_num(P))
    pcams = [silhouette.points_camera(silhouette.side_model_points(
                 Pd, side, None if ear is None else ear + field(ear[None])[0]), pts, side)
             if pts is not None and ok[silhouette.side_landmarks(Pd, side)].all() else
             silhouette.profile_camera(deformed0, side, nose, rgb, s_front, person, skin, front_z=front_z)
             for (rgb, side, pts, ear), (person, skin) in zip(use_profiles, segs)]
    for it in range(iterations):
        field, _ = shape.build_field(cache, None)
        deformed = v + field(v)
        pts, vecs = [], []
        for j in turned:
            lm = lms[j]
            rows = np.arange(int(lm[[105, 334], 1].mean()), int(lm[CHIN, 1]))   # brows -> chin
            p, d = silhouette.view_corrections(b, deformed, cams[j], rgbs[j], sides[j], rows, front_z)
            pts.append(p); vecs.append(d)
        for (rgb, side, *_), cam in zip(use_profiles, pcams):
            if cam is None:
                continue
            M, tilt = cam
            ends = np.hstack([P[[10, CHIN]] + field(P[[10, CHIN]]), np.ones((2, 1))]) @ M.T
            rows = np.arange(int(ends[:, 1].min()), int(ends[:, 1].max()))   # forehead -> chin
            p, d = silhouette.view_corrections(b, deformed, M, rgb, side, rows, front_z)
            pts.append(p); vecs.append(d)
            chin = np.hstack([P[CHIN] + field(P[CHIN][None])[0], 1.0]) @ M.T
            face_px = 0.12 * np.linalg.norm(M[1, :3])                         # ~face height in px
            p, d = silhouette.underjaw_corrections(b, deformed, M, rgb, side, chin, face_px, front_z - 0.03)
            pts.append(p); vecs.append(d)
            if it == 0:
                print(f'side view: head tilt {tilt:+.0f} deg, {len(p)} under-jaw columns')
        pts = np.vstack(pts) if pts else np.zeros((0, 3))
        vecs = np.vstack(vecs) if vecs else np.zeros((0, 3))
        if not len(pts):
            return
        print(f'outline pass {it + 1}: {len(pts)} outline points, mean gap '
              f'{np.linalg.norm(vecs, axis=1).mean() * 1000:.1f} mm')
        cache['D_photo'] = cache['D_photo'] + silhouette.DAMP * silhouette.spread(P[ok], pts, vecs)


def save_debug(d, fit, photo, b, new_verts, new_tex, weight):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    after = raster.render(new_verts, b['uvs'], b['tris'], new_tex)
    row = [landmarks.draw(fit['render']['img'], fit['lm_base']), landmarks.draw(photo, fit['lm_photo']),
           Image.fromarray(fit['render']['img']), Image.fromarray(after['img']),
           Image.fromarray((weight * 255).astype(np.uint8))]
    sheet = Image.new('RGB', (512 * len(row), 512), 'white')
    for i, im in enumerate(row):
        im = im.copy()
        im.thumbnail((512, 512))
        sheet.paste(im, (512 * i, 0))
    sheet.save(d / 'fit_debug.jpg', quality=90)


def main(base_dir, photo, out_root, player_id, lib='library', hair_dir=None, sliders=None, tex_opts=None,
         tex_edit=None, extra=(), beard_dir=None, side_points=None):
    rgb = landmarks.load_photo(photo)
    silhouette.check_face(rgb, landmarks.detect(rgb))
    extra_rgbs = [landmarks.load_photo(p) for p in extra]
    if base_dir != 'auto':
        return make(base_dir, rgb, out_root, player_id, hair_dir, lib, sliders, tex_opts, tex_edit, photo, extra_rgbs,
                    beard_dir, extra, side_points)
    import library
    # the target player's own folder may already hold a face we generated: never use it as a base
    cands = library.rank(lib, rgb, top=5, exclude={player_id}, template_only=hair_dir is not None)
    for i, c in enumerate(cands, 1):
        print(f"#{i} base {c['id']}  bentuk {c['shape_score']}  selisih kulit {c['skin_dist']}")
    for c in cands:
        try:
            return make(c['path'], rgb, out_root, player_id, hair_dir, lib, sliders, tex_opts, tex_edit, photo,
                        extra_rgbs, beard_dir, extra, side_points)
        except (AssertionError, ValueError) as e:  # landmarks off the mesh, odd texture, ...
            print(f"base {c['id']} skipped: {e}")
    raise SystemExit('no usable base among the top candidates')


def pick_hair(rgb, lib, player_id):
    """Best hair donor for the photo (silhouette + color) -> (folder, hair colour slider values to the photo's
    colour); the base itself is a valid answer."""
    import hairmatch
    import landmarks
    rows, _ = hairmatch.rank(lib, rgb, landmarks.detect(rgb), top=5, exclude={player_id})
    for i, r in enumerate(rows, 1):
        print(f"rambut #{i} base {r['id']}  siluet {r['iou']}  selisih warna {r['color_dist']}")
    return (rows[0]['path'], rows[0].get('recolor') or {}) if rows else (None, {})


def closed_mouth(rgb, i):
    """The photo with an open mouth closed and a smile relaxed (mouth.close); as it is when neither or
    no face is found."""
    import mouth
    try:
        lm = landmarks.detect(rgb)
    except ValueError:
        return rgb
    out, done = mouth.close(rgb, lm)
    if done:
        lift, width = mouth.smile(lm)
        print(f'photo {i}: mouth closed / smile relaxed (gap {mouth.openness(lm):.2f}, corner lift {lift:.2f}, '
              f'width {width:.2f} eye distances)')
    return out


def texture_ok(name, before, after, share):
    """A texture stage's result is used only when it changed at most `share` of the texels by more than 40 (8-bit,
    any channel): a NaN turned to uint8 changes the whole texture (the blue face). -> bool; prints why not."""
    if after is None or after.shape != before.shape:
        print(f'WARNING texture stage {name}: no usable result, skipped')
        return False
    changed = float((np.abs(after[..., :3].astype(np.int16) - before[..., :3]).max(2) > 40).mean())
    if changed > share:
        print(f'WARNING texture stage {name}: changed {changed:.0%} of the texture (limit {share:.0%}), skipped')
        return False
    return True


def make(base_dir, rgb, out_root, player_id, hair_dir=None, lib='library', sliders=None, tex_opts=None,
         tex_edit=None, photo=None, extra_rgbs=(), beard_dir=None, extra=(), side_points=None):
    """extra: the extra photos' files, in extra_rgbs' order (the GUI's side-photo comparison). side_points: {photo
    file: 3 clicked [x, y]} for side photos (silhouette.SIDE_POINTS)."""
    print('base', Path(base_dir).name)
    rgb_raw = rgb  # keep original photo before closed_mouth so hair ranking / curly AI sees unaltered face & hair
    if texproj.options(tex_opts)['close_mouth']:  # a face in game stands with its mouth shut (front & 3/4 only!)
        rgb = closed_mouth(rgb, 1)
        extra_rgbs = [closed_mouth(r, i) if silhouette.classify(r)[0] in ('front', 'turned') else r
                      for i, r in enumerate(extra_rgbs, 2)]
    if sliders:
        print('slider mm', {k: v for k, v in sliders.items() if v})
    b = base.load(base_dir)
    o = texproj.options(tex_opts)
    # an automatic beard base (beard3d.py: 'auto', or 'auto:<folder>' for a pick from the GUI's ranking) gives only its
    # 3D cards, recoloured to the photo's beard; the painted beard stays the photo's (a chosen one gives both: its
    # painted beard replaced the photo's, black on a brown-bearded face, a thinner moustache)
    beard_auto = bool(beard_dir) and str(beard_dir).startswith('auto')
    if beard_dir == 'auto':
        import beard3d
        picks = beard3d.rank(lib, rgb, landmarks.detect(rgb), top=1, exclude={player_id})
        beard_dir = picks[0]['path'] if picks else None
        print('3D beard base', Path(beard_dir).name if beard_dir else 'none (no beard in the photo / no index)')
    elif beard_auto:
        beard_dir = str(beard_dir)[5:]
    pts = {str(Path(k).resolve()): v for k, v in (side_points or {}).items()}
    fit = solve(b, rgb, sliders, extra_rgbs, depth=o['ai_depth'], face_model=o['face_model'], side_shape=o['side_shape'],
                side_points=[pts.get(str(Path(p).resolve())) for p in extra], ear_shape=o['ear_shape'])
    # side photos' searched cameras and files, saved with the fit cache: the GUI lays each over the model
    sides = [(ph['M'], ph['toward'], str(Path(extra[k]).resolve())) for ph in fit['photos'] if 'M' in ph
             and not ph.get('mirror') and not ph.get('back')
             for k, r in enumerate(extra_rgbs) if r is ph['rgb'] and k < len(extra)]
    fit['cache'].update(side_M=np.array([m for m, _, _ in sides]).reshape(-1, 2, 4),
                        side_dir=np.array([d for _, d, _ in sides], float).reshape(-1, 3),
                        side_photo=json.dumps([f for _, _, f in sides]))
    print(fit['stats'])
    field = fit['field']
    new_verts = b['verts'] + field(b['verts'])

    # beard off the base first, so nothing of it survives outside the photo's reach
    nrm_raw = (Path(base_dir) / 'sourceimages' / '#windx11' / 'face_nrm.ftex').read_bytes()
    nrm = np.asarray(ftex.to_image(nrm_raw).convert('RGBA'))
    P, size = fit['P'], b['tex'].shape[0]
    needed = beard.LIPS_OUTER + list(beard.CHEEK_SAMPLE) + list(beard.EYE_OUTER) + [
        beard.NOSE_BOTTOM, beard.CHIN, beard.EAR_L, beard.EAR_R]
    assert not np.isnan(P[needed]).any(), 'beard landmarks missed the base mesh'
    zone = beard.zone(b['verts'], b['uvs'], b['tris'], P, size)
    zone = zone * (1 - texproj.mouth_inside(b['verts'], b['uvs'], b['tris'], P, size))   # its dark is no beard
    fit['cache']['beardzone'] = (cv2.resize(zone, (256, 256), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    skin = beard.cheek_tone(b['verts'], b['uvs'], b['tris'], P, b['tex'][:, :, :3], size)
    pores = beard.cheek_centers(b['verts'], b['uvs'], b['tris'], P, size)
    base_tex, nrm = beard.remove(b['tex'], nrm, zone, skin, pores=pores)
    base_tex, n_ink = beard.neck_ink(b['verts'], b['uvs'], b['tris'], P, base_tex)   # the base's neck tattoos
    if n_ink:
        print(f'base neck ink painted over ({n_ink} texels)')
    base_tex = texproj.harmonize_base(base_tex, rgb, fit['lm_photo'])

    feats = [i for i in texproj.FEATURES if fit['ok'][i]]
    ears = fit['P'][[EAR_L, EAR_R]] + field(fit['P'][[EAR_L, EAR_R]])   # fill_missing: both are there
    side_out = {}
    tex, weight, bare = texproj.project(new_verts, b['uvs'], b['tris'], base_tex, fit['photos'], tex_opts,
                                        features=fit['P'][feats] + field(fit['P'][feats]), ears=ears,
                                        side_out=side_out)
    side_cov = side_out.get('side_cover')
    has_side_tex = side_cov is not None and float(side_cov.max()) > 0.40
    import hairmatch
    import library
    tpl = hairmatch.template_paths(lib)
    # one-sided shadow: the gain from the mirrored side, put on at the end, so the beard steps below read the
    # projection exactly as before (they pick, size and shade the beard from it)
    lift = min(1.0, texproj.options(tex_opts)['delight'] / 50)
    # where the photo really paints only: at the edges the base still shows through (its own dark temple hair under a
    # thin photo cover read as shaded skin and was lifted into a pale blotch: camarda on 161890)
    painted = bare * np.clip((weight - 0.35) / 0.25, 0, 1)   # (the blotch: 27% cover)
    # fill: carried on over the nose wings and the inner eye corners too (not bare skin, so never lifted: a
    # one-sided shadow stayed there as an orange-brown patch beside the nose, Arema)
    shadow = texproj.mirror_gain(tex, painted, lift, fill=True) if tpl and library.norm(base_dir) in tpl else None
    # the beard guide (shape & darkness from the photo) read in even light: in shadow it read denser on one side
    even = texproj.relight(tex, texproj.mirror_gain(tex, bare, lift, fill=True)) if shadow is not None else tex
    o = texproj.options(tex_opts)
    sb2, sm2 = int(o.get('show_beard_2d', -1)), int(o.get('show_moustache_2d', -1))
    amount = o['photo_beard'] / 100
    mou_m = None
    if sb2 == 0 or sm2 == 0 or amount:
        if (sb2 == 0) != (sm2 == 0):
            mou_m = beard.moustache_mask(b['verts'], b['uvs'], b['tris'], P, size)
        rm_w = np.zeros_like(zone)
        if amount:
            rm_w = np.maximum(rm_w, zone * amount)
        if sb2 == 0 and sm2 == 0:
            rm_w = np.maximum(rm_w, zone)
        elif sb2 == 0:
            rm_w = np.maximum(rm_w, zone * (1.0 - mou_m))
        elif sm2 == 0:
            rm_w = np.maximum(rm_w, zone * mou_m)
        if rm_w.max() > 0.01:
            tex, nrm = beard.remove(tex, nrm, rm_w, beard.cheek_tone(b['verts'], b['uvs'], b['tris'], P, tex[:, :, :3], size),
                                    strength=1.0, pores=pores)
    fill = o['beard_fill'] / 100 * (1 - amount)
    fit['cache']['beard_preset'] = ''
    fit['cache']['has_painted_beard'] = np.int32(0)
    fit['cache']['has_painted_moustache'] = np.int32(0)
    bearded = False
    if fill > 0 and not (sb2 == 0 and sm2 == 0):  # a bearded photo: its beard on the jaw sides and under the chin too, at full strength
        import hairmatch
        import library
        tpl = hairmatch.template_paths(lib)
        template = bool(tpl) and library.norm(base_dir) in tpl
        pattern = beard.library_pattern(lib, size) if template else None
        projected = tex
        nrm_pre_beard = nrm
        allow_b = None if sb2 < 0 else bool(sb2)
        allow_m = None if sm2 < 0 else bool(sm2)
        painted, nrm_p, rep = beard.paint(tex, nrm, weight, zone, fit['photos'][0], new_verts, b['uvs'], b['tris'],
                                          P + field(P), fill, bool(o['beard_force']), pattern,
                                          allow_beard=allow_b, allow_moustache=allow_m)
        # Ultra-faint adolescent chin-tip peach fuzz (`chin < 0.30` with clean moustache & jaw, e.g. Borsani 181481)
        # already looks authentic from the direct frontal photo projection (`tex`); don't overpaint a dark synthetic
        # goatee patch or Konami beard preset unless the user explicitly forced beard ON!
        light_chin_fuzz = bool(rep.get('goatee') and not rep.get('has_moustache')
                               and float(rep.get('chin', 0.0)) < 0.30 and not o['beard_force'] and sb2 != 1)
        if light_chin_fuzz:
            rep['has_beard'] = False
            rep['goatee'] = False
            rep['skipped_light_chin_fuzz'] = True
        # a beard base chosen: its texture beard replaces this one below, which only left its outline behind (the
        # clearing of it followed its strand-lined edge: a pale band with a jagged top across the cheek, 185200);
        # the report still tells whether the face is bearded
        if not light_chin_fuzz and (not beard_dir or beard_auto) and texture_ok('photo beard', tex, painted, 0.35):
            tex, nrm = painted, nrm_p
        rep['library_pattern'] = pattern is not None
        print('photo beard', rep)
        bearded = bool((rep['has_beard'] and not rep.get('goatee')) or o['beard_force'] or sb2 == 1)  # sideburns on the texture
        fit['cache']['has_painted_beard'] = np.int32(1 if rep.get('has_beard') else 0)
        fit['cache']['has_painted_moustache'] = np.int32(1 if rep.get('has_moustache') else 0)
        # the closest library beard (a Konami texture, as in tab 04 Janggut) in place of the painted one; not when
        # a beard base was chosen (its own texture beard goes on below)
        if o['beard_preset'] and template and (not beard_dir or beard_auto) and (rep['has_beard'] or rep['has_moustache']):
            pick = beard.pick_preset(lib, projected, weight)
            if pick:
                file, entry, diff, thick = pick
                # shape & darkness from the photo where it sees the face, strands from the preset
                allow = None
                # a goatee, or only moustache / only beard toggled on: restrict preset strictly to the active part!
                if rep.get('goatee') or (rep['has_beard'] != rep['has_moustache']):
                    diff_b = np.abs(tex[..., :3].astype(np.float32) - projected[..., :3]).max(2)
                    if rep.get('goatee'):
                        # Smooth organic elliptic mask (no hard binary threshold or square dilation kernel!)
                        d_soft = np.clip((diff_b - 6.0) / 22.0, 0.0, 1.0)
                        k = max(int(size / 128), 2)
                        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
                        allow = cv2.GaussianBlur(cv2.dilate(d_soft, ker), (0, 0), max(1.5 * k, 4.0))
                    else:
                        d = diff_b > 12
                        k = max(int(size / 128), 1) * 3
                        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
                        allow = cv2.GaussianBlur(cv2.dilate(d.astype(np.float32), ker), (0, 0), k)
                    if sb2 == 0 or sm2 == 0:
                        mm_ = mou_m if mou_m is not None else beard.moustache_mask(b['verts'], b['uvs'], b['tris'], P, size)
                        allow = allow * (mm_ if sm2 != 0 else (1.0 - mm_))
                with_preset = beard.put_preset(tex, base_tex, lib, file, min(fill * thick, 1.5),
                                               guide=(even, weight, pattern[0] if pattern is not None else None,
                                                      allow), under=projected)
                if texture_ok('beard preset', tex, with_preset, 0.35):
                    tex = with_preset
                    fit['cache']['beard_preset'] = file.name
                print(f'beard preset {file.name} from {Path(entry["source"]).name} (difference {diff:.3f}, '
                      f'thickness {thick:.2f})')
        # Multi-angle side-photo beard preservation (NEVER runs on single front photo!):
        # When real 90-deg side photos cover the side cheek/jawline (`side_cov`), preserve their authentic
        # photographed beard & crisp cheek boundary instead of overwriting them with front-guessed synthetic
        # preset strokes (eliminates pale beard preset seam on Julian's cheeks while still filling unseen
        # under-chin/jaw-underside areas seamlessly!).
        if has_side_tex and (not beard_dir or beard_auto) and (rep['has_beard'] or rep['has_moustache']):
            keep_s = cv2.GaussianBlur(texproj.smoothstep(0.28, 0.72, side_cov), (0, 0), max(size / 256.0, 2.0))
            if float((keep_s > 0.1).sum()) > 200:
                p_lab = cv2.cvtColor(projected[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
                sk_sel = (bare > 0.55) & (weight > 0.50)
                chk_L = float(np.median(p_lab[..., 0][sk_sel])) if int(sk_sel.sum()) > 200 else 135.0
                out_sb = tex.astype(np.float32)
                out_sb[..., :3] = out_sb[..., :3] * (1.0 - keep_s[..., None]) + projected[..., :3].astype(np.float32) * keep_s[..., None]
                # Measure real beard darkness on the final blended RGB so BOTH the 90-deg cheek AND the inner-cheek
                # transition keep fox_head_shell alpha ONLY on real dark beard hairs — never floating a pale
                # skin-colored shell crescent over clean shaved cheeks (e.g. Julian Guevara)!
                fin_L = cv2.cvtColor(np.clip(out_sb[..., :3] + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
                real_dark = np.clip((chk_L - fin_L - 28.0) / 28.0, 0.0, 1.0)
                real_a = np.where(zone > 0.20, real_dark * 235.0 * zone, projected[..., 3].astype(np.float32))
                out_sb[..., 3] = out_sb[..., 3] * (1.0 - keep_s) + real_a * keep_s
                cap_a = np.clip(real_dark * 255.0, 0.0, 255.0)
                out_sb[..., 3] = np.where((zone > 0.15) & (real_dark < 0.99), np.minimum(out_sb[..., 3], cap_a), out_sb[..., 3])
                tex = np.clip(out_sb + 0.5, 0, 255).astype(np.uint8)
                n_ks = cv2.resize(keep_s, nrm.shape[1::-1], interpolation=cv2.INTER_AREA)[..., None]
                nrm = np.clip(nrm.astype(np.float32) * (1.0 - n_ks) + nrm_pre_beard.astype(np.float32) * n_ks + 0.5, 0, 255).astype(np.uint8)

    if beard_dir and not beard_auto:  # an explicitly chosen beard base: its painted beard too, not only its 3D cards
        import hairmatch
        import library  # (texedit is imported at the top: a local import here made it local to all of make())
        tpl = hairmatch.template_paths(lib)
        if tpl and library.norm(base_dir) in tpl and library.norm(beard_dir) in tpl:
            cut = beard.face_beard(lib, beard_dir)
            if cut is not None:
                crop, reg, box = cut
                layer = texedit.new_layer(*tex.shape[:2])
                texedit.beard_preset(layer, tex, crop, reg, box, 1.0, base_tex)
                with_beard = texedit.composite(tex, layer)
                if texture_ok('beard base texture', tex, with_beard, 0.35):
                    tex = with_beard
                    fit['cache']['beard_preset'] = ''
                    print('texture beard from beard base', Path(beard_dir).name)
        else:
            print('beard base texture skipped: base or beard base is not a template-UV face')

    # everything the hair step needs, so another hair donor can be tried without redoing the face (fit.py hair)
    # Include extra side/3/4 photos so multi-view 3D hair sculpting works on BOTH fresh Generate & APPLY!
    side_phs = [{'rgb': ph['rgb'], 'M': ph['M'], 'toward': ph['toward']}
                for ph in fit.get('photos', [])[1:] if isinstance(ph, dict) and 'M' in ph and 'rgb' in ph
                and not ph.get('mirror') and not ph.get('back')]
    back_phs = [{'rgb': ph['rgb'], 'M': ph['M'], 'toward': ph['toward']}
                for ph in fit.get('photos', [])[1:] if isinstance(ph, dict) and 'M' in ph and 'rgb' in ph
                and ph.get('back')]
    state = {'rgb': rgb, 'rgb_raw': rgb_raw, 'photo': str(photo or ''), 'base_dir': str(base_dir), 'beard_dir': beard_dir,
             'beard_auto': beard_auto, 'tex': tex,
             'nrm': nrm, 'weight': weight, 'bare': bare, 'bearded': bearded, 'shadow': shadow, 'base_tex': base_tex, 'P': P,
             'fit': {k: fit[k] for k in ('cache', 'points', 'lm_photo', 'ok', 'P')}, 'sliders': sliders,
             'side_photos': side_phs, 'back_photos': back_phs,
             'tex_opts': {k: v for k, v in (tex_opts or {}).items() if k not in texproj.HAIR + texproj.OMBRE}}
    Path(out_root).mkdir(parents=True, exist_ok=True)
    import pickle
    with open(Path(out_root) / f'prehair_{player_id}.pkl', 'wb') as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    finish_hair_best(state, hair_dir, lib, tex_opts, tex_edit, out_root, player_id, b=b, field=field, fit=fit,
                     sliders=sliders)
    # Persist updated body skin cache & Option B pick into prehair pkl for ultra-fast APPLY / hair swaps!
    with open(Path(out_root) / f'prehair_{player_id}.pkl', 'wb') as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)


def finish_hair_best(st, hair_dir, lib, tex_opts, tex_edit, out_root, player_id, k=6, **kw):
    """finish_hair; with AI Hybrid 3D "high quality" (tex hair_rb) on the AI's own pick ('auto'):
    - the next k-1 hair candidates and the picker's cap and tail specialists (2 ranked_cap, 1 ranked_low: hansamu's
      first cap specialist was a curly donor the bank does not label curly, the right one second) are built too,
      each in a scratch folder (on 9 hard photos the best rendered silhouette matched a human's choice 6 times, the
      AI's first choice once);
    - an assembled hair joins them when the head regions disagree (rakit.assemble: cap, sides, back each from the
      candidate whose render matches the photo there, built only when a zone's winner beats the best single there by
      0.03); it is kept when its whole silhouette is not worse than the best single's (hansamu's, approved in game:
      0.524 vs 0.519; Hanif's, with seams showing at the temples: 0.652 vs 0.654). Not tried on a pulled-back photo:
      that hair flows unbroken from the hairline to the back, and a cut across it shows;
    - the one whose rendered hair silhouette is closest to the photo is kept; a candidate whose hair looks patterned
      from behind loses 0.10 on a photo without curls or dreads (hairgen.rendered_back_busyness);
    - the kept hair's cards are shaped to the photo (rakit.shape_to_photo: blunt bangs, volume, tails, each step
      kept only when its render holds);
    - with side / back photos (Tab 01 multi-angle; their cameras from fit.solve) every score is half the front
      silhouette, half the mean silhouette of the face rendered through each of those cameras (rakit.view_scores),
      so hair too low over the ears, seams at the temples and the back count (Matheus: the best front, 144737,
      grew hair low on faded sides: 0.72 front, 0.61 sides); with side photos and the fade on auto, the fade level
      is read from them (rakit.fade_from_sides) and every hair is built with it.
    st['hq_polish'] records the side fade and the last pass (_hq_polish) so mirror_current_hair can give them again."""
    _clear_variants(Path(out_root), player_id)
    st.pop('hq_polish', None)
    finish_hair(st, hair_dir, lib, tex_opts, tex_edit, out_root, player_id, **kw)
    opts = texproj.options(tex_opts)
    pick = st.get('optb_pick')
    if not (int(opts.get('hair_rb', 0)) and int(opts['hair_gen']) == 2 and hair_dir == 'auto' and pick):
        return
    import shutil
    import tempfile
    import hairgen
    import hairsculpt
    import rakit
    rgb = st.get('rgb_raw', st['rgb'])
    if pick.get('is_buzz') and photo_hair_on_top(rgb, st['fit'].get('lm_photo')) < 0.05:
        return   # completely bald head: extra bald candidates & assembly add nothing
    lib_map = hairsculpt._lib_pid_map(lib or 'library')
    # a busy surface from behind (drawn cornrows, braids, curls) on a photo without curls or dreads gets a smooth
    # penalty above busy_max (0.062 plain, 0.068 spiky/quiff so spiky Witan 37531 & comma Marukawa 126861 are never
    # cliff-killed while heavy cornrows/braids still lose!).
    plain = not (pick.get('is_curly') or pick.get('is_dreads'))
    busy_base = 0.068 if (pick.get('is_spiky_fade') or pick.get('is_short_quiff')) else 0.062
    busy_max = busy_base + 0.025 * float(pick.get('p_curly') or 0.0)
    views = list(st.get('side_photos') or []) + list(st.get('back_photos') or [])
    side_fade = 0
    # a fade the side photos show (the front one read Julian's high skin fade as low): every hair built with it,
    # unless the user set the fade (Tab 02) or the cut has none to show (long, pulled back, dreads, buzz)
    if (st.get('side_photos') and int(opts.get('hair_fade', 0)) == 0
            and not any(pick.get(k) for k in ('is_long', 'is_pulled', 'is_dreads', 'is_buzz'))):
        lvl, read = rakit.fade_from_sides(st['side_photos'], st['P'])
        if lvl:
            print(f'high quality hair: side photos show a {("low", "mid", "high")[lvl - 2]} fade {read}', flush=True)
            tex_opts = {**(tex_opts or {}), 'hair_fade': lvl}
            finish_hair(st, hair_dir, lib, tex_opts, tex_edit, out_root, player_id, **kw)
            pick = st.get('optb_pick') or pick
            side_fade = lvl
    st['hq_polish'] = {'fade': side_fade, 'tuck': not (pick.get('is_buzz') or pick.get('is_pulled'))}

    curl_p = pick.get('curl_ratio')
    curl_p = curl_p if curl_p is not None and curl_p < hairsculpt.CURL_RATIO_MAX else None
    is_dreads = bool(pick.get('is_dreads'))
    check_hole = not (pick.get('is_buzz') or pick.get('is_pulled') or is_dreads)
    photo_feats = rakit.judge_features(rgb, st['fit'].get('lm_photo'))
    cand_feats = {}
    # Cache photo hair & face masks on `st` so parallel worker processes NEVER load/run TFLite segmentation 8x!
    if '_photo_hair' not in st:
        import hairmatch as _hm_c
        import peshair as _ph_c
        st['_photo_hair'] = _hm_c.segment_hair(st['rgb'])
        _, st['_photo_face'] = _ph_c._segment_hair_and_face(rgb)

    def score(face):
        s, info, rf = rakit.judge_score(photo_feats, face, views=views, plain=plain,
                                        busy_max=busy_max, curl_p=curl_p, check_back_hole=check_hole,
                                        dreads=is_dreads, need_curl=bool(pick.get('is_long') or pick.get('ranked_low')))
        cand_feats[str(face)] = rf
        return s, info

    out_root_p = Path(out_root)
    out_face = out_root_p / player_id
    first = best_pid = pick['pid']
    best, info = score(out_face)
    nr_score = best
    print(f'high quality hair: {first} {info} -> {best:.3f}', flush=True)
    # Cache rendered front landmarks from candidate #0 so parallel workers NEVER load MediaPipe TFLite for sweep!
    if cand_feats.get(str(out_face), {}).get('lm') is not None:
        st['_ren_lm_384'] = cand_feats[str(out_face)]['lm']
    # Snapshot complete Non-Rakit result (0.04s) so the user can compare & pick Non-Rakit vs Rakit in the GUI!
    nr_fpk_before = (out_face / '#Win' / 'face.fpk').read_bytes() if (out_face / '#Win' / 'face.fpk').exists() else b''
    nr_label = f"{first}{'_M' if pick.get('mirror') else ''}"
    _save_variant_snapshot(out_root_p, player_id, 'nonrakit')
    tmp = Path(tempfile.mkdtemp(prefix='hq_hair_', dir=out_root))
    rakit_label = nr_label
    rakit_score = best
    rakit_is_asm = False
    rakit_asm_info = None
    nr_hair_dir = str(pick.get('path') or hair_dir or '')
    rakit_hair_dir = nr_hair_dir
    nr_mirrored = bool(pick.get('mirror'))
    rakit_mirrored = nr_mirrored
    try:
        faces = {first: out_face}
        # Diverse candidate pool (capped at 8 unique extras -> fast parallel workers):
        # top whole-head AI picks + gate-free visual picks + appearance/hairline specialists + cap/sides/tail specialists!
        n_rank = max(4, k - 2)
        pool = (
            (pick.get('ranked') or [])[:n_rank]
            + (pick.get('ranked_nogate') or [])[:3]
            + (pick.get('ranked_style') or [])[:3]
            + (pick.get('ranked_cap') or [])[:2]
            + (pick.get('ranked_sides') or [])[:1]
            + (pick.get('ranked_low') or [])[:1]
            + (pick.get('ranked') or [])[n_rank:n_rank + 4]
        )
        todo, seen = [], {rakit.hair_key(lib_map[first]): first} if first in lib_map else {}
        is_buzz_hb = bool(pick.get('is_buzz'))
        for p in [p for p in dict.fromkeys(pool) if p != first and p in lib_map]:
            if len(todo) >= 8:
                break
            key = rakit.hair_key(lib_map[p])
            if key in seen:   # a library twin builds the same face again: no new candidate
                print(f'high quality hair: {p} skipped (same hair as {seen[key]})', flush=True)
            elif not is_buzz_hb and hairsculpt._has_3d_headband(lib_map[p]):
                print(f'high quality hair: {p} skipped (3D headband)', flush=True)
            else:
                seen[key] = p
                todo.append(p)
        built = {}
        for pid, face in rakit.build_candidates(st, todo, lib_map, lib, tex_opts, tex_edit, tmp, player_id,
                                                sliders=kw.get('sliders'), b=kw.get('b'), field=kw.get('field')):
            built[pid] = face, score(face)   # scored while the other candidates still build
        for pid in [p for p in todo if p in built]:   # rank order: ties and the assembly's donor order unchanged
            faces[pid], (s, info) = built[pid]
            print(f'high quality hair: {pid} {info} -> {s:.3f}', flush=True)
            if s > best + 0.008:   # a clear multi-signal win over the current best
                best_pid, best = pid, s
        # Try modular assembly: mullet/3-region ONLY when long/neck tails exist (never mid-head slice short cuts
        # whose undercap solid-alpha strip can expose a horizontal band!), two-block on non-long cuts, skip on dreads!
        best_asm = None
        names = list(faces)
        if len(faces) > 1 and not pick.get('is_pulled') and not pick.get('is_buzz') and not pick.get('is_dreads'):
            asm_modes = []
            if pick.get('is_long') or pick.get('ranked_low'):
                asm_modes.append('mullet')
            if not pick.get('is_long'):
                asm_modes.append('twoblock')
            with ftex.fast_mode(True):
                for amode in asm_modes:
                    adst = tmp / f'rakit_{amode}' / player_id
                    try:
                        a_info, a_part = rakit.assemble(list(faces.values()), rgb, adst, st,
                                                        photo_feats=photo_feats, cand_feats=cand_feats, mode=amode)
                    except Exception as e:  # noqa: BLE001
                        print(f'high quality hair: assembly({amode}) skipped ({e})', flush=True)
                        continue
                    if a_info:
                        s_a, info_a = score(adst)
                        print(f'high quality hair: assembled[{amode}] (cap {names[a_part["cap"]]}, sides '
                              f'{names[a_part["sides"]]}, back {names[a_part["back"]]}) {info_a} -> {s_a:.3f}', flush=True)
                        if best_asm is None or s_a > best_asm[0]:
                            best_asm = (s_a, a_info, a_part, adst)
        if best_asm and best_asm[0] > best + 0.012:
            s_a, assembled, part, adst = best_asm
            base_pid = names[part['cap']]
            # Promote cap donor directly from tmp/<base_pid> (no full rebuild!) if base_pid != first
            if base_pid != first and (tmp / base_pid / f'cand_meta_{player_id}.npz').exists():
                _promote_candidate(tmp / base_pid, out_root_p, player_id, st, lib,
                                   b=kw.get('b'), field=kw.get('field'), sliders=kw.get('sliders'), finalize=False)
            elif base_pid != first:
                p_b = hairsculpt.pick_for(pick, base_pid, lib_map)
                st_b = {**st, 'optb_pick': p_b, 'optb_force': str(base_pid)} if p_b is not None else dict(st)
                finish_hair(st_b, str(lib_map[base_pid]), lib, tex_opts, tex_edit, out_root, player_id,
                            crown=False, **{k: v for k, v in kw.items() if k != 'crown'})
            # Overlay assembled hair_high.fmdl + all renamed donor textures + face_bsm_alp onto complete out_face!
            out_fpk = out_face / '#Win' / 'face.fpk'
            asm_hair = fpk.files((adst / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl']
            out_fpk.write_bytes(fpk.replace(out_fpk.read_bytes(), {'hair_high.fmdl': asm_hair}))
            si_src = adst / 'sourceimages' / '#windx11'
            si_dst = out_face / 'sourceimages' / '#windx11'
            ren_stems = {Path(n).stem.lower() for n in assembled.get('renamed', {})}
            for ft in si_src.glob('*.ftex'):
                st_l = ft.stem.lower()
                if st_l == 'face_bsm_alp' or st_l in ren_stems or not (si_dst / ft.name).exists():
                    shutil.copy2(ft, si_dst / ft.name)
            _assembled_raw_strands(assembled, out_root, player_id)
            if base_pid != first and (tmp / base_pid / f'cand_meta_{player_id}.npz').exists():
                _promote_candidate(tmp / base_pid, out_root_p, player_id, st, lib,
                                   b=kw.get('b'), field=kw.get('field'), sliders=kw.get('sliders'),
                                   copy_files=False, finalize=True)
            else:
                ftex.finalize_dir(si_dst)
                weld_skin_normals(out_face)
            best_pid = None
            rakit_is_asm = True
            rakit_score = s_a
            rakit_label = f"{names[part['cap']]}+{names[part['sides']]}"
            rakit_asm_info = {'cap': str(lib_map[names[part['cap']]]), 'side': str(lib_map[names[part['sides']]]),
                              'mode': str(part['mode'])}
            rakit_mirrored = bool(int(texproj.options(tex_opts).get('hair_mirror', 0)) == 2)
            print(f'high quality hair: assembled[{part["mode"]}] hair kept ({s_a:.3f})', flush=True)
        if best_pid not in (first, None):
            print(f'high quality hair: {best_pid} kept ({best:.3f})', flush=True)
            rakit_score = best
            rakit_hair_dir = str(lib_map[best_pid])
            if (tmp / best_pid / f'cand_meta_{player_id}.npz').exists():
                meta = _promote_candidate(tmp / best_pid, out_root_p, player_id, st, lib,
                                          b=kw.get('b'), field=kw.get('field'), sliders=kw.get('sliders'),
                                          copy_files=True, finalize=True)
                rakit_label = meta.get('label', str(best_pid))
                rakit_mirrored = bool(meta.get('mirrored', '_M' in rakit_label))
            else:
                p_w = hairsculpt.pick_for(pick, best_pid, lib_map)
                st_w = {**st, 'optb_pick': p_w, 'optb_force': str(best_pid)} if p_w is not None else dict(st)
                finish_hair(st_w, str(lib_map[best_pid]), lib, tex_opts, tex_edit, out_root, player_id,
                            crown=False, **{k: v for k, v in kw.items() if k != 'crown'})
                rakit_mirrored = bool((st_w.get('optb_pick') or {}).get('mirror'))
                rakit_label = f"{best_pid}{'_M' if rakit_mirrored else ''}"
    finally:
        st.pop('_photo_hair', None)
        st.pop('_photo_face', None)
        st.pop('_ren_lm_384', None)
        shutil.rmtree(tmp, ignore_errors=True)
    _hq_polish(st, out_face, photo_feats)
    # Finalize Dual-Mode variants: keep BOTH Non-Rakit & Rakit snapshots if they actually differ, else clean up!
    rk_fpk_after = (out_face / '#Win' / 'face.fpk').read_bytes() if (out_face / '#Win' / 'face.fpk').exists() else b''
    if rakit_is_asm or (best_pid not in (first, None)) or (rk_fpk_after != nr_fpk_before):
        _save_variant_snapshot(out_root_p, player_id, 'rakit')
        _write_variant_manifest(
            out_root_p, player_id, active='rakit',
            variants={
                'nonrakit': {'label': nr_label, 'score': round(float(nr_score), 3),
                             'hair_dir': nr_hair_dir, 'mirror': bool(nr_mirrored)},
                'rakit': {'label': rakit_label, 'score': round(float(rakit_score), 3),
                          'assembled': bool(rakit_is_asm), 'hair_dir': rakit_hair_dir,
                          'mirror': bool(rakit_mirrored),
                          **({'asm': rakit_asm_info} if rakit_asm_info else {})},
            },
        )
    else:
        _clear_variants(out_root_p, player_id)


def _hq_polish(st, out_face, photo_feats=None):
    """The high quality hair's last pass on the kept hair (finish_hair_best, and mirror_current_hair after a flip):
    ear-draping hair tucked when the photo shows bare ears (Hansamu's mullet), the cards shaped to the photo
    (rakit.shape_to_photo; side / back photos judged too)."""
    import rakit
    rgb = st.get('rgb_raw', st['rgb'])
    views = list(st.get('side_photos') or []) + list(st.get('back_photos') or [])
    try:
        if photo_feats is None:
            photo_feats = rakit.judge_features(rgb, st['fit'].get('lm_photo'))
        if st['hq_polish']['tuck']:
            rakit.tuck_ears(out_face, rgb, st)
        rakit.shape_to_photo(out_face, rgb, st['P'], log=lambda m: print(f'high quality hair: {m}', flush=True),
                             views=views, photo_feats=photo_feats)
    except Exception as e:  # noqa: BLE001 (shaping is a refinement: the built hair stays as it is)
        print(f'high quality hair: shaping skipped ({e})', flush=True)


def finish_hair_rakit(st, cap_dir, side_dir, mode, lib, tex_opts, tex_edit, out_root, player_id, sliders=None,
                      keep_variants=False):
    """Manual 2-part hair assembly on top of a generated face (`prehair_<id>.pkl`):
    builds `cap_dir` (top/fringe) fully onto `out_root/player_id`, builds `side_dir` (sides/back) into a fast
    scratch folder, merges them with `rakit.merge(..., owners=(0, 1, 1), mode=mode)` (matching strand colors
    and renaming extra textures safely with `rakit2_`), overlays onto `out_face`, welds skin seam normals,
    and saves `hairraw_<id>_*.png` for live Tab 03/04 recoloring."""
    import json
    import shutil
    import tempfile
    import rakit
    mode = mode if mode in ('mullet', 'twoblock') else 'twoblock'
    out_root_p = Path(out_root)
    if not keep_variants:   # a manual assembly (Tab 02), not a high quality build's hair mirrored
        _clear_variants(out_root_p, player_id)
        st.pop('hq_polish', None)
    out_face = out_root_p / player_id
    # Build cap donor fully onto out_face (crown=False preserves existing head_auto skull geometry!)
    st_cap = {k: v for k, v in st.items() if k not in ('optb_pick', 'optb_force', 'photo_sweep', 'photo_dir')}
    st_cap['fit'] = {**st['fit'], 'cache': dict(st['fit']['cache'])}
    finish_hair(st_cap, cap_dir, lib, tex_opts, tex_edit, out_root, player_id, sliders=sliders, crown=False)
    if not side_dir or Path(side_dir).resolve() == Path(cap_dir).resolve():
        return
    tmp = Path(tempfile.mkdtemp(prefix='rakit_man_', dir=out_root))
    try:
        st_side = {k: v for k, v in st.items() if k not in ('optb_pick', 'optb_force', 'photo_sweep', 'photo_dir')}
        st_side['fit'] = {**st['fit'], 'cache': dict(st['fit']['cache'])}
        finish_hair(st_side, side_dir, lib, tex_opts, tex_edit, str(tmp / 'side'), player_id,
                    sliders=sliders, crown=False, fast_cand=True)
        adst = tmp / 'merged' / player_id
        assembled = rakit.merge([out_face, tmp / 'side' / player_id], adst, st['P'],
                                owners=(0, 1, 1), mode=mode)
        rgb = st.get('rgb_raw', st['rgb'])
        try:
            rakit.tuck_ears(adst, rgb, st)
        except Exception:  # noqa: BLE001
            pass
        out_fpk = out_face / '#Win' / 'face.fpk'
        asm_hair = fpk.files((adst / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl']
        out_fpk.write_bytes(fpk.replace(out_fpk.read_bytes(), {'hair_high.fmdl': asm_hair}))
        si_src = adst / 'sourceimages' / '#windx11'
        si_dst = out_face / 'sourceimages' / '#windx11'
        ren_stems = {Path(n).stem.lower() for n in assembled.get('renamed', {})}
        for ft in si_src.glob('*.ftex'):
            st_l = ft.stem.lower()
            if st_l == 'face_bsm_alp' or st_l in ren_stems or not (si_dst / ft.name).exists():
                shutil.copy2(ft, si_dst / ft.name)
        weld_skin_normals(out_face)
        _assembled_raw_strands(assembled, out_root, player_id)
        bad = rakit.missing_textures(out_face, player_id)
        if bad:
            raise RuntimeError('rakit manual: missing textures:\n  ' + '\n  '.join(bad))
        # Record assembly metadata inside fitcache_<id>.npz cleanly (enables instant manual mirror on assembled hair!)
        fc_p = out_root_p / f'fitcache_{player_id}.npz'
        if fc_p.exists():
            with np.load(fc_p, allow_pickle=True) as fc_in:
                data_fc = {k: fc_in[k] for k in fc_in.files}
            hm_flag = int(int(texproj.options(tex_opts).get('hair_mirror', 0)) == 2)
            data_fc['hair_guard'] = json.dumps({'final': f'RakitManual({Path(cap_dir).name}+{Path(side_dir).name}, {mode})'})
            data_fc['hair_mirrored'] = hm_flag
            data_fc['hair_asm'] = json.dumps({'cap': str(cap_dir), 'side': str(side_dir), 'mode': mode})
            np.savez(fc_p, **data_fc)
        print(f'manual 2-part hair assembly[{mode}]: cap {Path(cap_dir).name} + sides/back {Path(side_dir).name} '
              f'(tris={assembled["triangles"]}, tucked={assembled["tucked_vertices"]})', flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def mirror_current_hair(st, out_root, player_id, mode, lib, tex_opts, tex_edit, sliders=None):
    """Fast manual horizontal mirror (Kiri <-> Kanan) of the currently active hair (Non-Rakit, Rakit,
    2-part assembled, or Donor Library) without re-running full face fitting or Rakit candidate search.
    Updates Dual-Mode active variant snapshot cleanly when present. -> bool (new mirrored state)."""
    import re as _re
    out_root_p = Path(out_root)
    fc_p = out_root_p / f'fitcache_{player_id}.npz'
    fc_hair_dir, fc_guard, fc_asm, cur_mir = '', '', None, None
    if fc_p.exists():
        with np.load(fc_p, allow_pickle=True) as z:
            if 'hair_dir' in z:
                fc_hair_dir = str(z['hair_dir'])
            if 'hair_guard' in z:
                fc_guard = str(z['hair_guard'])
            if 'hair_mirrored' in z:
                cur_mir = bool(int(z['hair_mirrored']))
            if 'hair_asm' in z and str(z['hair_asm']):
                try:
                    fc_asm = json.loads(str(z['hair_asm']))
                except ValueError:
                    pass
    vpath = out_root_p / f'variants_{player_id}.json'
    vmeta = None
    act_tag = None
    if vpath.exists():
        try:
            vmeta = json.loads(vpath.read_text(encoding='utf-8'))
            act_tag = vmeta.get('active')
        except (OSError, ValueError):
            vmeta = None
    act_info = (vmeta or {}).get('variants', {}).get(act_tag) if act_tag else None
    if cur_mir is None:
        if act_info and 'mirror' in act_info:
            cur_mir = bool(act_info['mirror'])
        elif act_info and '_M' in str(act_info.get('label', '')):
            cur_mir = True
        elif '_M)' in fc_guard:
            cur_mir = True
        else:
            cur_mir = False

    if str(mode).lower() == 'toggle':
        want_mir = not cur_mir
    else:
        want_mir = int(mode) == 2
    hm_val = 2 if want_mir else 1
    eff_tex = {**(tex_opts or {}), 'hair_mirror': hm_val, 'hair_rb': 0}
    # what a high quality build gave this face (None for any other build, and for builds before it was recorded)
    hq = st.get('hq_polish')
    if hq and hq['fade'] and int(texproj.options(eff_tex).get('hair_fade', 0)) == 0:
        eff_tex['hair_fade'] = hq['fade']   # the fade its side photos showed, unless the user set one since

    asm_info = (act_info or {}).get('asm') or fc_asm
    if asm_info and asm_info.get('cap') and asm_info.get('side'):
        finish_hair_rakit(st, asm_info['cap'], asm_info['side'], asm_info.get('mode', 'twoblock'),
                          lib, eff_tex, tex_edit, out_root, player_id, sliders=sliders, keep_variants=True)
    else:
        # Resolve exact active donor folder (supports current active Dual-Mode variant AND older builds!)
        donor = (act_info or {}).get('hair_dir') or fc_hair_dir
        if (not donor or not Path(donor).exists()) and act_info and act_info.get('label'):
            pid_m = _re.sub(r'_M$', '', str(act_info['label']).split('+')[0])
            cand = hairsculpt._lib_pid_map(lib).get(pid_m)
            if cand:
                donor = str(cand)
        if (not donor or not Path(donor).exists()) and fc_guard:
            m_id = _re.search(r'\((\d+)', fc_guard)
            if m_id:
                cand = hairsculpt._lib_pid_map(lib).get(m_id.group(1))
                if cand:
                    donor = str(cand)
        if not donor or not Path(donor).exists():
            donor = st.get('best_hair_dir') or 'auto'
        st_m = {k: v for k, v in st.items() if k not in ('optb_pick', 'optb_force', 'photo_sweep', 'photo_dir')}
        st_m['fit'] = {**st['fit'], 'cache': dict(st['fit']['cache'])}
        finish_hair(st_m, donor, lib, eff_tex, tex_edit, out_root, player_id,
                    sliders=sliders, crown=False, sweep=False)
    if hq and act_tag != 'nonrakit':   # the Non-Rakit snapshot is taken before that pass
        _hq_polish(st, out_root_p / player_id)

    # Keep Dual-Mode variant snapshot & manifest synced so switching Non-Rakit <-> Rakit preserves the mirror!
    if vmeta and act_tag and act_tag in vmeta.get('variants', {}):
        _save_variant_snapshot(out_root_p, player_id, act_tag)
        info = dict(vmeta['variants'][act_tag])
        base_lbl = _re.sub(r'_M$', '', str(info.get('label', '')))
        info['label'] = f'{base_lbl}_M' if want_mir else base_lbl
        info['mirror'] = bool(want_mir)
        vmeta['variants'][act_tag] = info
        _write_variant_manifest(out_root_p, player_id, active=act_tag, variants=vmeta['variants'])
    print(f'HAIR_MIRROR_STATE {1 if want_mir else 0}', flush=True)
    return want_mir


def _assembled_raw_strands(assembled, out_root, player_id):
    """Raw strand images (hairraw_<id>_<name>.png: the GUI's live colour preview and texture editor) for the textures
    an assembled hair took from its other donors: that donor build's own raw image, colour-matched to the base's
    like the texture itself (rakit.merge)."""
    import rakit
    from PIL import Image
    out_root = Path(out_root)
    ref = next((Image.open(f).convert('RGBA') for f in sorted(out_root.glob(f'hairraw_{player_id}_*.png'))), None)
    for new, (d, old) in assembled['renamed'].items():
        src = Path(assembled['faces'][d]).parent / f'hairraw_{player_id}_{Path(old).stem}.png'
        if src.exists():
            im = Image.open(src).convert('RGBA')
            (rakit.match_colour(im, ref) if ref is not None else im).save(
                out_root / f'hairraw_{player_id}_{Path(new).stem}.png', compress_level=1
            )


def _variant_root(out_root, player_id):
    return Path(out_root) / f'_variants_{player_id}'


def _clear_variants(out_root, player_id):
    import shutil
    shutil.rmtree(_variant_root(out_root, player_id), ignore_errors=True)
    (Path(out_root) / f'variants_{player_id}.json').unlink(missing_ok=True)


def _save_variant_snapshot(out_root, player_id, tag):
    """Snapshot the active face folder + fitcache + texraw + hairraw_<id>_*.png under `_variants_<id>/<tag>`."""
    import shutil
    out_root = Path(out_root)
    src_face = out_root / player_id
    if not src_face.exists():
        return
    dst = _variant_root(out_root, player_id) / tag
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_face, dst / player_id)
    for nm in (f'fitcache_{player_id}.npz', f'texraw_{player_id}.png', f'nrmraw_{player_id}.png'):
        p = out_root / nm
        if p.exists():
            shutil.copy2(p, dst / nm)
    for p in out_root.glob(f'hairraw_{player_id}_*.png'):
        shutil.copy2(p, dst / p.name)


def _write_variant_manifest(out_root, player_id, active, variants):
    """Write `variants_<id>.json` and render compact front thumbnails for each saved variant."""
    import portrait
    out_root = Path(out_root)
    vroot = _variant_root(out_root, player_id)
    meta = {'active': active, 'variants': {}}
    for tag, info in variants.items():
        vdir = vroot / tag
        face_d = vdir / player_id
        if not face_d.exists():
            continue
        thumb = vdir / 'thumb.png'
        try:
            parts = portrait.load_scene(str(face_d))
            im_f, _ = portrait.render(parts, np.eye(3), size=220)
            bg = np.array([0.16, 0.18, 0.21], np.float32)
            comp = np.clip(im_f[..., :3] + bg * (1.0 - im_f[..., 3:4]), 0.0, 1.0)
            Image.fromarray(np.clip(comp * 255 + 0.5, 0, 255).astype(np.uint8)).save(thumb, compress_level=1)
        except Exception:  # noqa: BLE001
            pass
        meta['variants'][tag] = {**info, 'thumb': str(thumb) if thumb.exists() else ''}
    (out_root / f'variants_{player_id}.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')


def switch_variant(out_root, player_id, tag):
    """Instantly swap `out_root/<player_id>` (and fitcache/texraw/hairraw) to saved variant `tag` ('nonrakit'|'rakit')."""
    import shutil
    out_root = Path(out_root)
    vdir = _variant_root(out_root, player_id) / tag
    src_face = vdir / player_id
    if not src_face.exists():
        return None
    dst_face = out_root / player_id
    if dst_face.exists():
        shutil.rmtree(dst_face)
    shutil.copytree(src_face, dst_face)
    for nm in (f'fitcache_{player_id}.npz', f'texraw_{player_id}.png', f'nrmraw_{player_id}.png'):
        p = vdir / nm
        if p.exists():
            shutil.copy2(p, out_root / nm)
    for p in out_root.glob(f'hairraw_{player_id}_*.png'):
        p.unlink(missing_ok=True)
    for p in vdir.glob(f'hairraw_{player_id}_*.png'):
        shutil.copy2(p, out_root / p.name)
    mpath = out_root / f'variants_{player_id}.json'
    meta = json.loads(mpath.read_text(encoding='utf-8')) if mpath.exists() else {'variants': {}}
    meta['active'] = tag
    mpath.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def _finalize_face_output(out, out_root, player_id, st, field, fit, P, tex, tex_opts, sliders, hair_dir, lib):
    """Run final game-ready output steps ONCE (guaranteed outside ftex.fast_mode):
    parallel DXT5 encode of any fmt=0 FTEX -> eye_color -> own_eyes -> sculpt_head -> weld_skin_normals ->
    body.prepare (reusing cached skin Lab!) -> fitcache_<id>.npz."""
    rgb, base_dir, photo = st['rgb'], st['base_dir'], st['photo']
    with ftex.fast_mode(False):
        si_dir = Path(out) / 'sourceimages' / '#windx11'
        o = texproj.options(tex_opts)
        # Save clean pre-aging face_nrm as nrmraw_<id>.png so Tab 03 aging slider can re-bake 3D wrinkles non-destructively
        f_nrm = si_dir / 'face_nrm.ftex'
        if f_nrm.exists():
            try:
                nrm_clean = np.asarray(ftex.to_image(f_nrm.read_bytes()).convert('RGBA'))
                Image.fromarray(nrm_clean).save(Path(out_root) / f'nrmraw_{player_id}.png', compress_level=1)
                if o.get('aging', 0) > 0:
                    import aging
                    tr_p = Path(out_root) / f'texraw_{player_id}.png'
                    tr_ref = np.asarray(Image.open(tr_p).convert('RGBA')) if tr_p.exists() else tex
                    nrm_aged = aging.apply_normal(nrm_clean, o['aging'], tex_rgba=tr_ref, masks=fit['cache'])
                    f_nrm.write_bytes(ftex.write_like(f_nrm.read_bytes(), Image.fromarray(nrm_aged), convert=True))
            except Exception:  # noqa: BLE001
                pass
        ftex.finalize_dir(si_dir)
        auto_iris = eye_color(out, tex_opts, out_root, player_id, lib,
                              photo_rgb=st.get('rgb_raw', rgb), lm_photo=fit.get('lm_photo'))
        if o['own_eyes']:  # eyeballs of its own, iris in the chosen (or auto-sampled photo) colour (owneye.py)
            import owneye
            Pf = P + field(P)
            lids = {}
            for idx in facediff.EYE_CONTOURS:
                pts = Pf[idx][~np.isnan(Pf[idx][:, 0])]
                lids['R' if pts[:, 0].mean() < 0 else 'L'] = pts
            ec = o['eye_color'] if o['eye_amount'] else (auto_iris if auto_iris is not None else o['eye_color'])
            ea = o['eye_amount'] if o['eye_amount'] else (90 if auto_iris is not None else 0)
            owneye.graft(out, (lids['R'], lids['L']), ec, ea, lib)
        sculpt_head(out, out_root, player_id)   # last: everything on the skin, the own eyeballs too, follows it
        weld_skin_normals(out)
        import body  # arm / thigh tattoos: the base's own never come along; painted ones are written
        b_src, b_skin = body.prepare(out, tex, out_root, player_id, lib,
                                     prev_skin=st.get('body_skin_lab'), prev_src=st.get('body_src_map'))
        st['body_skin_lab'], st['body_src_map'] = b_skin, b_src
        fit['cache']['body_src'] = json.dumps(b_src)
        cam_M, cam_dir = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
        np.savez(Path(out_root) / f'fitcache_{player_id}.npz', sliders=json.dumps(sliders or {}),
                 tex_opts=json.dumps(tex_opts or {}), cam_M=cam_M, cam_dir=cam_dir, photo=str(photo or ''),
                 base_dir=str(base_dir), hair_dir=str(hair_dir or ''), **fit['cache'])
        print('written', out)


def _promote_candidate(cand_root, out_root, player_id, st, lib, b=None, field=None, sliders=None,
                       copy_files=True, finalize=True):
    """Promote an already-built fast_cand winner from `cand_root` into `out_root/player_id` without rebuilding
    transplant/sculpt/nape/color from scratch — saves ~10–12 s on every Rakit win!"""
    import shutil
    cand_root = Path(cand_root)
    out_root = Path(out_root)
    out_face = out_root / player_id
    if copy_files:
        if out_face.exists():
            shutil.rmtree(out_face)
        shutil.copytree(cand_root / player_id, out_face)
        for p in out_root.glob(f'hairraw_{player_id}_*.png'):
            p.unlink(missing_ok=True)
        for p in cand_root.glob(f'hairraw_{player_id}_*.png'):
            shutil.copy2(p, out_root / p.name)
        npy_raw = cand_root / f'texraw_{player_id}.npy'
        if npy_raw.exists():
            Image.fromarray(np.load(npy_raw)).save(out_root / f'texraw_{player_id}.png', compress_level=1)
    meta = {}
    meta_path = cand_root / f'cand_meta_{player_id}.npz'
    if not finalize or not meta_path.exists():
        return meta
    with np.load(meta_path, allow_pickle=False) as z:
        tex_opts = json.loads(str(z['tex_opts'])) if 'tex_opts' in z else {}
        hair_dir = str(z['hair_dir']) if 'hair_dir' in z else ''
        hair_guard = str(z['hair_guard']) if 'hair_guard' in z else ''
        meta['label'] = str(z['label']) if 'label' in z else Path(hair_dir).name
        meta['mirrored'] = bool(int(z['hair_mirrored'])) if 'hair_mirrored' in z else ('_M' in meta['label'])
        post_cache = {k[5:]: z[k] for k in z.files if k.startswith('post_')}
    if field is None:
        field, _ = shape.build_field(st['fit']['cache'], st['sliders'])
    field_no_ear = shape.without_ears(st['fit']['cache'], st['sliders'], field)
    fit_w = {**st['fit'], 'cache': {**st['fit']['cache'], **post_cache}}
    if hair_guard:
        fit_w['cache']['hair_guard'] = hair_guard
    fit_w['cache']['hair_mirrored'] = int(meta['mirrored'])
    eff_sliders = {**{k: v for k, v in (st['sliders'] or {}).items() if k not in hairshape.ALL},
                   **{k: v for k, v in (sliders or {}).items() if k in hairshape.ALL}}
    f_face_tex = out_face / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    tex_fin = np.asarray(ftex.to_image(f_face_tex.read_bytes()).convert('RGBA')) if f_face_tex.exists() else st['tex']
    _finalize_face_output(out_face, out_root, player_id, st, field_no_ear, fit_w, st['P'],
                          tex_fin, tex_opts, eff_sliders, hair_dir, lib)
    return meta


def finish_hair(st, hair_dir, lib, tex_opts, tex_edit, out_root, player_id, b=None, field=None, fit=None,
                sliders=None, crown=True, sweep=True, fast_cand=False):
    """The hair step and the build, from make's saved state st: the donor's hair onto the finished face texture
    and head, the face files written, the hair fitted to the photo. b / field / fit: make's own (else rebuilt from
    st: same field, shape.build_field of the same cache and sliders). sliders: the hair / beard ones now (the face's
    shape stays the one st was made with)."""
    import json
    rgb, base_dir, beard_dir, P = st['rgb'], st['base_dir'], st['beard_dir'], st['P']
    sliders = {**{k: v for k, v in (st['sliders'] or {}).items() if k not in hairshape.ALL},
               **{k: v for k, v in (sliders or {}).items() if k in hairshape.ALL}}
    tex, nrm, weight, bearded, shadow, base_tex = (st['tex'], st['nrm'], st['weight'], st['bearded'], st['shadow'],
                                                   st['base_tex'])
    photo = st['photo']
    b = b if b is not None else base.load(base_dir)
    if field is None:
        field, _ = shape.build_field(st['fit']['cache'], st['sliders'])
    fit = fit if fit is not None else dict(st['fit'])
    # the ears' own moves wait until the hair is done (move_ears): it is stretched over the face's points and fitted to
    # renders of the built face, and both saw a wider ear (cards 44-165 mm from it moved up to 5 mm)
    ear_field, field = field, shape.without_ears(st['fit']['cache'], st['sliders'], field)
    new_verts = b['verts'] + field(b['verts'])
    nrm_raw = (Path(base_dir) / 'sourceimages' / '#windx11' / 'face_nrm.ftex').read_bytes()
    fpk_files, extra_tex = {}, {}
    hg_mode = int(texproj.options(tex_opts)['hair_gen'])
    import hairsculpt
    use_opt_b = bool(hair_dir) and hg_mode == 2 and hairsculpt.is_available()
    gen_proc = bool(hair_dir) and hg_mode == 2 and (not use_opt_b)
    # Skip expensive 4.7s Mode-0 6000-donor hair ranking when Option B (Mode 2) will immediately select its own!
    if hair_dir == 'auto' and not use_opt_b:
        hair_dir, rec = pick_hair(st.get('rgb_raw', rgb), lib, player_id)
        st['best_hair_dir'] = hair_dir
        st['best_hair_rec'] = dict(rec or {})
        if rec and not any(texproj.options(tex_opts)[k] for k in texproj.HAIR):  # the photo's hair colour, as the GUI
            tex_opts = {**(tex_opts or {}), **rec}
            st['_auto_hair_color'] = True
            print('hair colour to the photo', rec)
    elif hair_dir and hair_dir != 'auto':
        # When called from GUI Tab 02 with an explicit donor path, preserve it for the SegIoU fallback guard
        st.setdefault('best_hair_dir', hair_dir)
        st.setdefault('best_hair_rec', {k: tex_opts[k] for k in texproj.HAIR if k in (tex_opts or {})})
    # Mode 2 (Option B — PES-HairNet Hybrid 3D Sculptor v1.0):
    # Selects the closest Konami artist 3D topology across 12,186 mirrored topologies via DINOv2 +
    # 3D GroomField + orientation + bare-forehead shape, transplants it universally (template &
    # custom-UV bases!), then sculpts its 3D volume/silhouette/fringe/taper-fade/color directly to the photo!
    ai_mat_dir, ai_flags, optb_pick, optb_tpl_uv = None, {}, None, True
    hm_mode = int(texproj.options(tex_opts).get('hair_mirror', 0))  # 0=Auto, 1=Force normal, 2=Force mirror
    actual_mirror = False
    import hairmatch
    manual = (hairmatch.HAIR_TYPE, hairmatch.HAIR_LEN)   # chosen by hand: the saved pick / material read without them
    if use_opt_b:
        force = Path(hair_dir).name if hair_dir != 'auto' else None   # a donor chosen in Tab 02: its topology
        if 'optb_pick' not in st or st.get('optb_force') != force or st.get('optb_manual', (None, None)) != manual:
            import hairmatch as _hm
            import library as _lib
            _tpl_b = _hm.template_paths(lib)
            _non_tpl = bool(_tpl_b) and (_lib.norm(base_dir) not in _tpl_b)
            st['optb_pick'] = hairsculpt.pick_best_topology(
                st.get('rgb_raw', rgb), fit['lm_photo'], lib or 'library', exclude={player_id},
                prefer_card_rich=_non_tpl, force=force
            )
            st['optb_force'] = force
            st['optb_manual'] = manual
        optb_pick = st['optb_pick']
        if optb_pick is None:
            use_opt_b = False
            gen_proc = True
        else:
            if hm_mode == 1 and optb_pick.get('mirror'):
                optb_pick = {**optb_pick, 'mirror': False}
                st['optb_pick'] = optb_pick
            elif hm_mode == 2 and not optb_pick.get('mirror'):
                optb_pick = {**optb_pick, 'mirror': True}
                st['optb_pick'] = optb_pick
            actual_mirror = bool(optb_pick['mirror'])
            hair_dir = optb_pick['path']
            print(f"Option B Neural Topology: {optb_pick['pid']}{'(mirror)' if optb_pick['mirror'] else ''} "
                  f"sc={optb_pick['score']:.3f} [curly={optb_pick['is_curly']} dreads={optb_pick['is_dreads']} "
                  f"buzz={optb_pick['is_buzz']} pulled={optb_pick['is_pulled']} long={optb_pick['is_long']}]")
    if gen_proc:
        import hairgen
        if 'ai_material' not in st or st.get('ai_material_manual', (None, None)) != manual:
            st['ai_material'] = hairgen.material(lib, st.get('rgb_raw', rgb), player_id)
            st['ai_material_manual'] = manual
        mat, rec, ai_flags = st['ai_material']
        if not isinstance(ai_flags, dict):
            ai_flags = {'buzz': bool(ai_flags)}
        ai_flags = dict(ai_flags)
        if mat is None:
            print('AI generative hair: no strand material in the library: keeping donor hair')
            gen_proc = False
        else:
            print('AI generative hair v5: strands material from', Path(mat).name)
            tex_opts = {**(tex_opts or {}),
                        **{k: texproj.DEFAULTS[k] for k in texproj.HAIR if k.startswith(('hair_', 'scalp_'))},
                        **rec}
            ai_mat_dir = mat
            hair_dir = mat
    if hair_dir:  # donor hair: its hair_high.fmdl, hair textures and scalp paint
        print('hair from', Path(hair_dir).name)
        if use_opt_b:
            hair_bytes, extra_tex, moved, nrm_h, optb_tpl_uv = hairsculpt.transplant_universal(
                hair_dir, base_dir, new_verts, b, P, tex, nrm, cover=weight, bearded=bearded,
                mirror=optb_pick['mirror'], rgb=st.get('rgb_raw', rgb), lm=fit['lm_photo'], target_field=field
            )
            if optb_tpl_uv and texture_ok('hair transplant', tex, moved, 0.75):
                tex, nrm = moved, nrm_h
            fpk_files['hair_high.fmdl'] = hair_bytes
            # Only reset stale Mode-0 donor color sliders on fresh auto-generate; preserve user's Tab 03 custom dye!
            if not texproj.options(tex_opts).get('hair_color_user'):
                tex_opts = {**(tex_opts or {}),
                            **{k: texproj.DEFAULTS[k] for k in texproj.HAIR if k.startswith(('hair_', 'scalp_'))}}
        elif hm_mode == 2 and not gen_proc:
            # Manual Mirror in Mode 0 (Donor Library): reuse universal mirrored transplant cleanly!
            hair_bytes, extra_tex, moved, nrm_h, _mir_tpl = hairsculpt.transplant_universal(
                hair_dir, base_dir, new_verts, b, P, tex, nrm, cover=weight, bearded=bearded,
                mirror=True, rgb=st.get('rgb_raw', rgb), lm=fit['lm_photo'], target_field=field
            )
            actual_mirror = True
            if _mir_tpl and texture_ok('hair transplant', tex, moved, 0.75):
                tex, nrm = moved, nrm_h
                if photo_hair_on_top(st.get('rgb_raw', rgb), st['fit']['lm_photo']) < 0.05:
                    tex, nrm = clean_bald_scalp(tex, nrm, new_verts, b['uvs'], b['tris'], P, cover=weight)
            fpk_files['hair_high.fmdl'] = hair_bytes
        else:
            try:
                hair_bytes, extra_tex, moved, nrm_h = hair.transplant(hair_dir, base.load(hair_dir), new_verts, b, P, tex,
                                                                      nrm, cover=weight, bearded=bearded)
                if not gen_proc and texture_ok('hair transplant', tex, moved, 0.75):  # AI Mode 2 paints its own scalp undercoat!
                    tex, nrm = moved, nrm_h
                    if photo_hair_on_top(st.get('rgb_raw', rgb), st['fit']['lm_photo']) < 0.05:
                        tex, nrm = clean_bald_scalp(tex, nrm, new_verts, b['uvs'], b['tris'], P, cover=weight)
                fpk_files['hair_high.fmdl'] = hair_bytes
            except AssertionError as e:  # non-template head (custom mesh): keep the base's own hair
                print(f'hair transplant skipped ({e}); keeping the base hair')
                # Never apply a skipped donor's hair color sliders to the base's own completely different hair!
                if not gen_proc:
                    import hairmatch
                    import library
                    ph_col = hairmatch.photo_features(rgb, st['fit']['lm_photo'])[2]
                    replace_own = bool(st.get('_auto_hair_color'))
                    if not replace_own and lib and ph_col is not None:
                        d_col = hairmatch._visible_colors(lib).get(library.norm(hair_dir))
                        d_rec = hairmatch.recolor_to(d_col, ph_col) if d_col is not None else {}
                        cur_h = {k: (tex_opts or {}).get(k, texproj.DEFAULTS[k]) for k in d_rec}
                        if d_rec and cur_h == d_rec:
                            replace_own = True
                    if replace_own:
                        tex_opts = {**(tex_opts or {}),
                                    **{k: texproj.DEFAULTS[k] for k in texproj.HAIR if k.startswith(('hair_', 'scalp_'))}}
                        if 'own_hair_rec' not in st:
                            own_col = hairmatch.visible_color(base_dir, size=192)
                            if own_col is None:
                                own_hm = Fmdl(fpk.files((Path(base_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
                                own_col = hairmatch.hair_color(base_dir, own_hm, b['tex'])
                            st['own_hair_rec'] = hairmatch.recolor_to(own_col, ph_col) if (own_col is not None and ph_col is not None) else {}
                        if st['own_hair_rec']:
                            tex_opts = {**tex_opts, **st['own_hair_rec']}
                            print('base hair colour to the photo', st['own_hair_rec'])
    if beard_dir:  # a beard base: its 3D moustache / beard instead of the hair base's
        try:
            src = fpk_files.get('hair_high.fmdl')
            if src is None:  # no hair donor: the base's own hair, on the reshaped head
                own = Fmdl(fpk.files((Path(base_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
                for m in own.meshes:
                    pts = np.array(own.positions(m))
                    own.set_positions(m, [tuple(p) for p in pts + field(pts)])
                src = bytes(own.data)
            grafted, beard_tex, n = hair.beard_graft(src, beard_dir, base.load(beard_dir), new_verts, b, P)
            if n:
                fpk_files['hair_high.fmdl'] = grafted
                extra_tex = extra_tex | beard_tex
                print('3D moustache / beard from', Path(beard_dir).name, f'({n} card meshes)')
                if st.get('beard_auto') and not any(texproj.options(tex_opts)[k] for k in texproj.HAIR if k.startswith('beard3d_')):
                    import beard3d
                    rec = beard3d.recolor(beard_tex, rgb, st['fit']['lm_photo'])
                    if rec:
                        tex_opts = {**(tex_opts or {}), **rec}
                        print('3D beard colour to the photo', rec)
            else:
                print('beard base', Path(beard_dir).name, 'has no 3D moustache / beard: kept the hair base\'s')
        except AssertionError as e:  # non-template head on either side
            print(f'beard base skipped ({e})')
    if shadow is not None:  # the gain is the photo's bare skin only (soft-edged), 1 on the scalp / beard / hair; a
        tex = texproj.relight(tex, shadow)   # mask of "texels not changed since" cut a hard edge across the cheek
    # under the nose & tucked-in 3D eyelid dome: Konami base's own native nostril & smooth eyelid paint
    # (color-matched to the photo's surrounding skin!) so in-game blinks / gaze shifts never expose stretched
    # vertical eyelashes or pale white strips on the upper eyelid UV!
    Pf_tex = P + field(np.nan_to_num(P))
    tex = texproj.base_nostrils(tex, base_tex, texproj.nostril_zone(new_verts, b['uvs'], b['tris'], Pf_tex,
                                                                     tex.shape[0]))
    tex = texproj.base_eyelids(tex, base_tex, texproj.eyelid_zone(new_verts, b['uvs'], b['tris'], Pf_tex,
                                                                   tex.shape[0]))
    # Clear stale base-eyebrow alpha on real-alpha bases so `fox_head_shell` never renders floating pale
    # skin-colored fuzz outlines in the shape of the old base's eyebrows (e.g. Syahrul on 141308).
    # Tab 03 brow color sliders read color-only opaque weights (`texproj.region_weights`), so unaffected.
    if texproj.real_alpha(tex[:, :, 3].astype(np.float32) / 255.0) and 'brows' in fit['cache']:
        bm_a = cv2.resize(fit['cache']['brows'], (tex.shape[1], tex.shape[0]), interpolation=cv2.INTER_LINEAR)
        kb_a = max(3, int(tex.shape[0] // 80)) | 1
        bm_a = cv2.GaussianBlur(
            cv2.dilate((bm_a > 30).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb_a, kb_a))),
            (0, 0), max(2.0, tex.shape[0] / 256.0),
        )
        tex = tex.copy()
        tex[:, :, 3] = np.clip(tex[:, :, 3].astype(np.float32) * (1.0 - np.clip(bm_a, 0.0, 1.0)), 0, 255).astype(np.uint8)
    Path(out_root).mkdir(parents=True, exist_ok=True)
    if not use_opt_b:
        # Color adjustments first, then Tab 04 edits on top (matching texedit.bake & Tab 04 live canvas!)
        tex_raw_save = tex
        tex = texedit.composite(texproj.adjust(tex, tex_opts, fit['cache']), texedit.load_layer(tex_edit))
    else:
        tex_raw_save = None

    eye_move = {}   # 'R' / 'L': the eyeball's shift; its eyeOcclusion layer (lying on it) moves the same

    def edit(name, fm):
        for m in fm.meshes:
            pts = np.array(fm.positions(m))
            if m['material'].startswith('fox_eyeOcclusion') and eye_move:
                d = np.where((pts[:, 0] < 0)[:, None], eye_move['R'], eye_move['L'])
            else:
                d = field(pts)
            fm.set_positions(m, [tuple(p) for p in pts + d])

    # game-drawn eyeballs follow the reshaped eyelids, and sit as high between them as the photo's
    # Cache eyeball deltas on `st` so fast scratch candidates don't recompute landmarks/iris_fix 8 times!
    if '_eye_cache' in st and fast_cand:
        ec = st['_eye_cache']
        if ec:
            eye_move.update(R=ec['R'], L=ec['L'])
            fpk_files['face_diff.bin'] = ec['diff']
    else:
        diff = fpk.files((Path(base_dir) / '#Win' / 'face.fpk').read_bytes()).get('face_diff.bin')
        if diff and diff[:4] == b'FACE' and len(diff) == 960:
            d_r, d_l = facediff.eye_deltas(fit['P'], field)
            import portrait
            centres = {('R' if e['v'].mean(0)[0] < 0 else 'L'): e['v'].mean(0) for e in portrait.eyeballs(eye_occlusion(b))}
            try:
                heights = facediff.iris_heights(fit['lm_photo'], landmarks.irises(rgb))
            except (ValueError, RuntimeError):
                heights = [None, None]
            d_r, d_l = facediff.iris_fix(fit['P'], field, (d_r, d_l), centres, heights)
            # Keep each eyeball locked cleanly behind its OWN reshaped eyelid socket (NEVER force L/R eyeball Z together
            # when FLAME shifted one socket deeper — that detached Beckham's right eyeball +2.4 mm out through the lower lid!).
            # Instead, measure real eyeball-to-eyelid-skin clearance against the raw base and recess any poking eye cleanly!
            d_r, d_l = np.array(d_r, float), np.array(d_l, float)
            d_r[2] = min(d_r[2], 0.0012)
            d_l[2] = min(d_l[2], 0.0012)
            for side_k, d_e in (('R', d_r), ('L', d_l)):
                c0 = centres.get(side_k)
                if c0 is None:
                    continue
                # Compare min radial distance of nearby eyelid skin vertices on raw base vs reshaped mesh
                near0 = b['verts'][(np.hypot(b['verts'][:, 0] - c0[0], b['verts'][:, 1] - c0[1]) < 0.014)
                                   & (b['verts'][:, 2] > c0[2])]
                c1 = c0 + d_e
                near1 = new_verts[(np.hypot(new_verts[:, 0] - c1[0], new_verts[:, 1] - c1[1]) < 0.014)
                                  & (new_verts[:, 2] > c1[2])]
                if len(near0) >= 8 and len(near1) >= 8:
                    r0 = float(np.percentile(np.linalg.norm(near0 - c0, axis=1), 5))
                    r1 = float(np.percentile(np.linalg.norm(near1 - c1, axis=1), 5))
                    poke = max(0.0, r0 - r1)
                    # Also check the thin lower-lid margin specifically so eyeballs never clip under the iris!
                    lo0 = near0[near0[:, 1] < c0[1] - 0.002]
                    lo1 = near1[near1[:, 1] < c1[1] - 0.002]
                    if len(lo0) >= 4 and len(lo1) >= 4:
                        poke = max(poke, float(np.percentile(np.linalg.norm(lo0 - c0, axis=1), 5))
                                   - float(np.percentile(np.linalg.norm(lo1 - c1, axis=1), 5)))
                    # If skin collapsed closer into the eyeball sphere than on the raw base, gently recess eyeball -Z!
                    if poke > 0.0003:
                        d_e[2] -= min(poke * 1.15, 0.0025)
            eye_move.update(R=d_r, L=d_l)
            fpk_files['face_diff.bin'] = facediff.move_eyes(diff, d_r, d_l)
            st['_eye_cache'] = {'R': d_r, 'L': d_l, 'diff': fpk_files['face_diff.bin']}
            print('eyeball shift mm  R', (d_r * 1000).round(2), ' L', (d_l * 1000).round(2),
                  ' iris height in the photo', heights)
        else:
            st['_eye_cache'] = None
            print('face_diff.bin missing or unknown version: eyeballs left as they are')

    # Cache synthesized micro-normal & SRM on st so a crown_gap pass-2 rebuild never recomputes them twice!
    if 'synth_nrm' not in st:
        bare_m = st.get('bare')
        if bare_m is None:
            bare_m = np.clip(weight * (1.0 - texproj.hair_weight(tex)), 0.0, 1.0).astype(np.float32)
        ears_n = (P + field(np.nan_to_num(P)))[[EAR_L, EAR_R]]
        try:
            nrm = texproj.synthesize_face_nrm(tex, nrm, weight, bare_m, new_verts, b['uvs'], b['tris'], P + field(np.nan_to_num(P)), ears=ears_n)
        except Exception as e:  # noqa: BLE001 (never break build on exotic mesh)
            print(f'face_nrm micro-detail skipped ({e})')
        st['synth_nrm'] = ftex.write_like(nrm_raw, Image.fromarray(nrm), convert=True, size=(nrm.shape[1], nrm.shape[0]))
        srm_tex_out = {}
        srm_path = Path(base_dir) / 'sourceimages' / '#windx11' / 'face_srm.ftex'
        if srm_path.exists():
            try:
                srm_raw = srm_path.read_bytes()
                srm_in = np.asarray(ftex.to_image(srm_raw).convert('RGBA'))
                srm_out = texproj.synthesize_face_srm(tex, srm_in, weight, bare_m, new_verts, b['uvs'], b['tris'], P + field(np.nan_to_num(P)), masks=fit['cache'])
                srm_tex_out['face_srm.ftex'] = ftex.write_like(srm_raw, Image.fromarray(srm_out), convert=True)
            except Exception as e:  # noqa: BLE001
                print(f'face_srm sync skipped ({e})')
        st['synth_srm'] = srm_tex_out
    srm_tex_out = st['synth_srm']

    # Inside ftex.fast_mode(), ALL intermediate face_bsm_alp / face_nrm / hair_parts writes use lossless fmt=0
    # (~4 ms vs ~1.6 s DXT5) so crown_gap/sweep retries, Option B post-hair passes, and fast_cand Rakit workers
    # never waste CPU on repeated DXT5 compression; _finalize_face_output encodes final DXT5 ONCE at the end!
    with ftex.fast_mode(True):
        out = build(base_dir, out_root, player_id, edit, fpk_files=fpk_files,
                    # convert: BC7 / BC5 / DXT1 bases are written as DXT5 (channel layout preserved per base)
                    textures=extra_tex | srm_tex_out | {
                        'face_bsm_alp.ftex': ftex.write_like(b['tex_raw'], Image.fromarray(tex), convert=True),
                        'face_nrm.ftex': st['synth_nrm'],
                    })
        # the head's height above the brows, hair included, as the photo's: the skull up there is the base's
        if crown and hair_dir and hair_dir != 'auto':
            Pf = P + field(np.nan_to_num(P))
            has_bangs = bool(use_opt_b and optb_pick
                             and (optb_pick.get('is_french_crop') or float(optb_pick.get('fh_cov', 0.0)) >= 0.25))
            gap = crown_gap(out, st.get('rgb_raw', rgb), np.linalg.norm(Pf[234, :2] - Pf[454, :2]),
                            has_bangs=has_bangs)
            lim_up = min(shape.limit('head_height') / 1000, HEAD_AUTO_MAX)
            quiff_cap = 0.006 if (use_opt_b and optb_pick and (optb_pick.get('is_spiky_fade') or optb_pick.get('is_short_quiff'))) else HEAD_AUTO_DOWN
            lim_dn = min(shape.limit('head_height') / 1000, quiff_cap)
            h = 0.0 if gap is None else float(np.clip(gap, -lim_dn, lim_up))
            if abs(h) >= CROWN_MIN:
                st['fit']['cache']['head_auto'] = h
                print(f'head height to the photo: {h * 1000:+.1f} mm, built again')
                return finish_hair(st, hair_dir, lib, tex_opts, tex_edit, out_root, player_id, b=b, sliders=sliders,
                                   crown=False, sweep=sweep)
        # AI Hybrid 3D: auto-verify hair sweep & side-part direction vs photo (skipped when user forced hair_mirror 1/2!)
        if sweep and use_opt_b and optb_pick is not None and hm_mode == 0:
            if 'photo_dir' not in st:
                st['photo_dir'] = hairsculpt.hair_direction(st.get('rgb_raw', rgb), lm=fit.get('lm_photo'))
            pdir = st['photo_dir']
            if pdir is not None:
                import hairgen
                sw_sz = 384 if fast_cand else 800
                sw_lm = st.get('_ren_lm_384') if fast_cand else None
                rdir = hairsculpt.hair_direction(hairgen._render_fast_photo(str(out), size=sw_sz), lm=sw_lm)
                flip_it, reason = hairsculpt.should_mirror_hair(pdir, rdir)
                if flip_it:
                    print(f"hair combed the other way than the photo ({reason}): "
                          f"{optb_pick['pid']} {'unmirrored' if optb_pick['mirror'] else 'mirrored'}, built again", flush=True)
                    st['optb_pick'] = {**optb_pick, 'mirror': not optb_pick['mirror']}
                    st['optb_force'] = Path(hair_dir).name   # the next build takes this pick as it is, no new search
                    return finish_hair(st, hair_dir, lib, tex_opts, tex_edit, out_root, player_id, b=b, sliders=sliders,
                                       crown=False, sweep=False, fast_cand=fast_cand)
        # Write non-Option-B texraw / texbase / debug AFTER crown_gap & sweep so retries never write them twice!
        if not fast_cand:
            if tex_raw_save is not None:
                Image.fromarray(tex_raw_save).save(Path(out_root) / f'texraw_{player_id}.png', compress_level=1)
            Image.fromarray(base_tex).save(Path(out_root) / f'texbase_{player_id}.png', compress_level=1)
            if 'render' in fit:
                save_debug(out_root, fit, rgb, b, new_verts, tex, weight)
        import hairmatch
        photo_hair = st['_photo_hair'] if '_photo_hair' in st else hairmatch.segment_hair(rgb)
        tex_optb_raw = None
        if hair_dir and hg_mode in (1, 2):   # AI hair v5 from photo (hairgen.py)
            import hairgen
            files = fpk.files((Path(out) / '#Win' / 'face.fpk').read_bytes())
            hm, fm = Fmdl(files['hair_high.fmdl']), Fmdl(files['face_high.fmdl'])
            skin = np.vstack([np.array(f_.positions(m)) for f_ in (fm, hm) for m in f_.meshes
                              if m['material'].startswith('fox_skin_mat')])
            keep = {}   # the 3D beard / moustache stays
            for m in hm.meshes:
                if m['material'].startswith('fox_hair'):
                    f_ = np.array(hm.faces(m))
                    kind_t = hair.beard_faces(np.array(hm.positions(m)), f_, skin, P)
                    if kind_t.any():
                        k = np.zeros(m['vcount'], bool)
                        k[f_[kind_t > 0].ravel()] = True
                        keep[m['index']] = k
            comb_mode = int(texproj.options(tex_opts)['hair_gen_dir'])
            if hg_mode == 1:
                fit_hair_shape(out, photo_hair, fit, P)
                done = hairgen.adapt_to_photo(out, photo_hair, st.get('rgb_raw', rgb), fit, P + field(P), keep, mode=comb_mode)
                fit['cache']['hair_guard'] = json.dumps({'final': f'Adaptive({Path(hair_dir).name})'})
            elif use_opt_b:
                mv_hair = bool(int(texproj.options(tex_opts).get('hair_multi_view', 0)))
                done = hairsculpt.sculpt_to_photo(
                    out, photo_hair, st.get('rgb_raw', rgb), fit, P + field(P), keep,
                    pick=optb_pick, used_template_uv=optb_tpl_uv,
                    extra_photos=st.get('side_photos', ()) if mv_hair else (),
                    bearded=bearded,
                    fade_override=int(texproj.options(tex_opts).get('hair_fade', 0)),
                    face_skin_ph=st.get('_photo_face'),
                )
                Pf_optb = P + field(np.nan_to_num(P))
                clean_orphaned_nape_band(out, Pf_optb, base_tex=base_tex)
                soften_high_nape_hairline(out, Pf_optb, pick=optb_pick,
                                          fade_override=int(texproj.options(tex_opts).get('hair_fade', 0)))
                if photo_hair_on_top(st.get('rgb_raw', rgb), fit['lm_photo']) < 0.05:   # a shaved head: no scalp grain
                    tdir = Path(out) / 'sourceimages' / '#windx11'
                    f_t, f_n = tdir / 'face_bsm_alp.ftex', tdir / 'face_nrm.ftex'
                    t_b, n_b = clean_bald_scalp(np.asarray(ftex.to_image(f_t.read_bytes()).convert('RGBA')),
                                                np.asarray(ftex.to_image(f_n.read_bytes()).convert('RGBA')) if f_n.exists() else None,
                                                new_verts, b['uvs'], b['tris'], P, cover=weight)
                    f_t.write_bytes(ftex.write_like(f_t.read_bytes(), Image.fromarray(t_b), convert=True))
                    if n_b is not None:
                        f_n.write_bytes(ftex.write_like(f_n.read_bytes(), Image.fromarray(n_b), convert=True))
                # Re-save authoritative texraw AFTER hairline warp + bare-forehead cleanup + skin-fade + scalp paint
                f_face_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
                tex_optb_raw = np.asarray(ftex.to_image(f_face_tex.read_bytes()).convert('RGBA')) if f_face_tex.exists() else tex
                if not fast_cand:
                    Image.fromarray(tex_optb_raw).save(Path(out_root) / f'texraw_{player_id}.png', compress_level=1)
                two_tone_baked = False
                if not texproj.options(tex_opts).get('hair_color_user'):
                    col_rec, two_tone_baked = hairsculpt.apply_color_and_two_tone(
                        out, st.get('rgb_raw', rgb), fit['lm_photo'], photo_hair, pick=optb_pick,
                        masks=fit['cache'], used_template_uv=optb_tpl_uv, apply_scalp=False
                    )
                    if col_rec:
                        tex_opts = {**(tex_opts or {}), **col_rec}
                else:
                    kept = {k: tex_opts.get(k) for k in texproj.HAIR if tex_opts.get(k)}
                    print('Option B: preserving user custom hair/scalp dye:', kept, flush=True)
                # Apply color adjustments ONCE + Tab 04 edits on top so scalp color is NEVER double-darkened!
                tex = texedit.composite(texproj.adjust(tex_optb_raw, tex_opts, fit['cache']), texedit.load_layer(tex_edit))
                if f_face_tex.exists():
                    f_face_tex.write_bytes(ftex.write_like(f_face_tex.read_bytes(), Image.fromarray(tex), convert=True))
                fit['cache']['hair_guard'] = json.dumps({'final': f"OptB-Sculpt({optb_pick['pid']}{'_M' if optb_pick['mirror'] else ''})"})
            else:
                import peshair_infer
                done = hairgen.regrow(out, photo_hair, fit, P + field(P), keep, mode=comb_mode,
                                      rgb=st.get('rgb_raw', rgb), mat_dir=ai_mat_dir, style_flags=ai_flags, lib=lib or 'library')
                if ai_flags.get('two_tone_baked'):
                    tex_opts = {**(tex_opts or {}),
                                **{k: texproj.DEFAULTS[k] for k in texproj.HAIR if k.startswith(('hair_', 'scalp_'))}}
                fit['cache']['hair_guard'] = json.dumps({'final': 'PES-HairNet-v7' if peshair_infer.is_available() else 'AI-v6'})
            if not done:
                fit_hair_shape(out, photo_hair, fit, P)
        else:
            fit_hair_shape(out, photo_hair, fit, P)
        if hair_dir:
            Pf_h = P + field(np.nan_to_num(P))
            conform_nape_to_base(out, base_dir, field, Pf_h)
        if ear_field is not field:
            move_ears(out, b, ear_field(b['verts']) - field(b['verts']))
        if hair_dir:
            if use_opt_b:
                clear_exposed_ears(out, st.get('rgb_raw', rgb), fit, Pf_h, pick=optb_pick)
                drop_face_shell(out, Pf_h)
                if int(texproj.options(tex_opts).get('hair_multi_view', 0)) and st.get('back_photos'):
                    sculpt_back_hair_180(out, st['back_photos'][0], Pf_h)
        post_c = post_hair(out, sliders, tex_opts, out_root, player_id, P,
                           force_plain_hair=bool(use_opt_b and locals().get('two_tone_baked')))
        fit['cache'].update(post_c)
        fit['cache']['hair_mirrored'] = int(actual_mirror)
        if fast_cand:
            # Save lightweight metadata + raw tex array (~6 ms) so finish_hair_best can promote the winner directly
            # without rebuilding it from scratch! FTEX stays fmt=0 until promoted.
            if tex_optb_raw is not None:
                np.save(Path(out_root) / f'texraw_{player_id}.npy', tex_optb_raw)
            lbl = (f"{optb_pick['pid']}{'_M' if optb_pick.get('mirror') else ''}"
                   if (use_opt_b and optb_pick) else Path(hair_dir or '').name)
            meta_d = {'tex_opts': json.dumps(tex_opts or {}), 'hair_dir': str(hair_dir or ''),
                      'hair_guard': str(fit['cache'].get('hair_guard', '')), 'label': lbl,
                      'hair_mirrored': int(actual_mirror)}
            for k, v in post_c.items():
                meta_d[f'post_{k}'] = v
            np.savez(Path(out_root) / f'cand_meta_{player_id}.npz', **meta_d)
            return
    _finalize_face_output(out, out_root, player_id, st, field, fit, P, tex, tex_opts, sliders, hair_dir, lib)


# m an eye may move in depth for the AI depth reading alone, and the two eyes apart: a reading deep-setting or
# raising both a little is the face's own (16497807, adi, Betinho: 3.3-3.8 mm, even), one eye alone is not
EYE_PUSH_MAX, EYE_PUSH_SIDES = 0.006, 0.003


def eye_push(dense, P):
    """(2,) mean depth (z) change of the face model's field round each eye (EYE_R, EYE_L), from flame.transfer's
    (points, displacements)."""
    pts, disp = dense
    out = []
    for eye in (shape.EYE_R, shape.EYE_L):
        c = np.nanmean(P[list(eye)], 0)
        near = np.linalg.norm(pts - c, axis=1) < 0.015
        out.append(float(disp[near, 2].mean()) if near.any() else 0.0)
    return np.array(out)


CROWN_MIN = 0.003    # m: a smaller gap is left alone
CROWN_HAIR = 0.006   # m: the build's hair cards standing higher on the crown than this - not a short cut
HEAD_AUTO_MAX = 0.008   # m: automatic upward head_height cap (+8 mm) to prevent stretched alien foreheads / shell creases
HEAD_AUTO_DOWN = 0.012  # m: automatic downward head_height cap (-12 mm) to compress overly tall / elongated skulls
PHOTO_HAIR_CAP = 0.30   # crown_all - crown_skin ratio above which the photo's own top hair is thick (e.g. Walisson 0.40)


def crown_ratio(head, lm):
    """Crown height above the brows over the cheek width (234-454), from a head mask (hair + face skin) and its
    landmarks; None when the crown is cut off at the top of the image."""
    mx = int(round(lm[[10, 151, 9, 8], 0].mean()))
    rows = np.nonzero(head[:, max(mx - 2, 0):mx + 3].any(1))[0]
    if not len(rows) or rows.min() <= 2:
        return None
    brow = lm[[105, 334, 66, 296], 1].mean()
    return (brow - rows.min()) / np.linalg.norm(lm[234, :2] - lm[454, :2])


def crown_gap(out, rgb, cheek_m, has_bangs=False):
    """How far (m) the build's crown (hair included) is below the photo's, both read alike (front render through
    the segmenter, as the hair index). Upward stretches are skipped when either the donor's hair OR the photo's own
    top hair is thick (prevents pulling the skull up for hair volume). Downward compression IS still applied when the
    build's bare forehead or overall head silhouette sits noticeably taller than the photo (fixes elongated skulls
    like Syahrul Trisna / Walisson Maia)."""
    import hairmatch
    import portrait

    def ratio(img, skin_only=False):
        try:
            lm = landmarks.detect(img)
        except (AssertionError, ValueError, RuntimeError):
            return None
        m = (hairmatch.segment(img, 3) > 0.5) if skin_only else (
            (hairmatch.segment(img, hairmatch.HAIR_CLASS) + hairmatch.segment(img, 3)) > 0.5)
        return crown_ratio(m, lm)
    want, want_skin = ratio(rgb), ratio(rgb, skin_only=True)
    scene_parts = portrait.load_scene(out)
    as_ph = portrait.as_photo(out, parts=scene_parts)
    got, got_skin = ratio(as_ph), ratio(as_ph, skin_only=True)
    bald = ratio(portrait.as_photo(out, cards=False, parts=scene_parts))
    if want is None or got is None or bald is None:
        return None
    gap, volume = (want - got) * cheek_m, (got - bald) * cheek_m
    thick_photo = want_skin is not None and (want - want_skin) > PHOTO_HAIR_CAP
    # Bare forehead excess: even when the photo has tall curly hair on top, if the build's bare skin forehead is
    # much taller than the photo's (e.g. receding/tall skull), lower the skull so the forehead looks proportional.
    skin_gap = (want_skin - got_skin) * cheek_m if (want_skin is not None and got_skin is not None) else None
    if thick_photo:
        # Guard against forward bangs / French crops (`has_bangs` or `want_skin < 0.14`): bangs occlude the upper
        # forehead skin, so comparing `want_skin` (bangs tip) against a donor's hairline would wrongly crush the skull!
        if (not has_bangs and skin_gap is not None and skin_gap < -0.005
                and want_skin >= 0.14 and (gap < -0.006 or bald > want - 0.06)):
            adj = float(skin_gap + 0.002)
            print(f'crown: photo top hair thick ({want - want_skin:.3f}), but bare forehead taller than photo '
                  f'(photo {want_skin:.3f} vs build {got_skin:.3f}, {skin_gap * 1000:+.1f} mm) -> {adj * 1000:+.1f} mm')
            return adj
        print(f'crown: photo top hair thick ({want - want_skin:.3f} > {PHOTO_HAIR_CAP}), skull height left as base')
        return None
    if volume > CROWN_HAIR:
        # Never raise the skull for hair volume (gap > 0), but if the build's head + hair AND underlying skull still
        # tower over the photo (e.g. Syahrul 141308: photo 0.656 vs build 0.820, bald 0.680), compress downward.
        if gap < -0.008 and (bald > want - 0.10 or (skin_gap is not None and skin_gap < -0.005)):
            adj = float(min(gap + CROWN_HAIR, 0.0))
            print(f'crown: photo {want:.3f}, build {got:.3f} (bald {bald:.3f}, {gap * 1000:+.1f} mm), '
                  f'hair {volume * 1000:.1f} mm - tall skull compressed by {adj * 1000:+.1f} mm')
            return adj
        print(f'crown: photo {want:.3f}, build {got:.3f} of the cheek width ({gap * 1000:+.1f} mm), '
              f'hair on it {volume * 1000:.1f} mm - hair volume, not the skull: left')
        return None
    print(f'crown: photo {want:.3f}, build {got:.3f} of the cheek width ({gap * 1000:+.1f} mm), '
          f'hair on it {volume * 1000:.1f} mm')
    return float(gap)


STRETCH = 1.25  # longest a hair card edge may get from the automatic hair fit (98th percentile)


def _stretch(hair_m, sl, head, keep):
    """98th percentile of hair card edge length after / before the hair sliders sl (hairshape.displacement)."""
    ratios = []
    for m in hair_m.meshes:
        pts = np.array(hair_m.positions(m))
        d = hairshape.displacement(pts, m['material'], sl, head, m['textures'].get('Base_Tex_SRGB', ''))
        d[keep.get(m['index'], np.zeros(len(pts), bool))] = 0
        if not d.any():
            continue
        f = np.array(hair_m.faces(m))
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        before = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
        moved = pts + d
        after = np.linalg.norm(moved[e[:, 0]] - moved[e[:, 1]], axis=1)
        ok = before > 1e-4
        ratios.append(after[ok] / before[ok])
    r = np.concatenate(ratios) if ratios else np.zeros(0)
    return float(np.percentile(r, 98)) if len(r) else 1.0   # no card edge left (all hidden): nothing stretched


def clean_orphaned_nape_band(out, Pf, base_tex=None):
    """Remove any orphaned horizontal dark hair/transition stripe stranded on the lower back of the neck
    (e.g. when a long-haired donor like 121860 has painted nape hair down to y~1.60 below a shaved/faded
    nape band of clean skin at y~1.61..1.63). Strictly self-detecting per back-of-head azimuth slice:
    only triggers where a clean bare-skin band (>= 7.5 mm tall) ALREADY exists ABOVE the dark lower nape,
    so true continuous long hair / mullets are 100% untouched!"""
    if np.isnan(Pf[[EAR_L, EAR_R]]).any():
        return
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    if not fpk_path.exists() or not f_tex.exists():
        return
    files = fpk.files(fpk_path.read_bytes())
    if 'face_high.fmdl' not in files or 'hair_high.fmdl' not in files:
        return
    face_m, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v_parts, uv_parts, t_parts = [], [], []
    v_off = 0
    for fmdl_obj in (face_m, hair_m):
        for m in fmdl_obj.meshes:
            if not m['material'].startswith('fox_skin_mat') or not m.get('uv'):
                continue
            tex_nm = Path(m['textures'].get('Base_Tex_SRGB', 'face_bsm_alp')).stem.lower()
            if 'face_bsm' not in tex_nm and 'skin' not in tex_nm:
                continue
            vp = np.array(fmdl_obj.positions(m), dtype=np.float64)
            uvp = np.array(fmdl_obj.uvs(m), dtype=np.float64)
            tp = np.array(fmdl_obj.faces(m), dtype=np.int64)
            if len(vp) and len(tp):
                v_parts.append(vp)
                uv_parts.append(uvp)
                t_parts.append(tp + v_off)
                v_off += len(vp)
    if not v_parts:
        return
    raw_ft = f_tex.read_bytes()
    rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA')).copy()
    size = rgba.shape[0]
    uv_sz = min(size, 512)
    ti, ba = raster.uv_bake(np.vstack(uv_parts), np.vstack(t_parts), uv_sz)
    ys, xs = np.nonzero(ti >= 0)
    if not len(ys):
        return
    verts = np.vstack(v_parts)
    tris = np.vstack(t_parts)
    pos = (ba[ys, xs, :, None] * verts[tris[ti[ys, xs]]]).sum(1)

    ear_y = float(np.nanmean(Pf[[EAR_L, EAR_R], 1]))
    ear_z = float(np.nanmin(Pf[[EAR_L, EAR_R], 2]))
    cx = float(0.5 * (Pf[EAR_L, 0] + Pf[EAR_R, 0]))

    rgba_sm = cv2.resize(rgba, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA)
    L_sm = cv2.cvtColor(rgba_sm[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    a_sm = rgba_sm[..., 3].astype(np.float32)
    cur_h = texproj.hair_mask(rgba_sm)

    L_pt = L_sm[ys, xs]
    a_pt = a_sm[ys, xs]
    h_pt = cur_h[ys, xs]
    back_pt = pos[:, 2] < (ear_z - 0.008)
    lo_neck = back_pt & (pos[:, 1] < ear_y - 0.085) & (pos[:, 1] > ear_y - 0.150) & (h_pt < 0.08) & (a_pt < 10.0)
    if int(lo_neck.sum()) < 40:
        lo_neck = (pos[:, 2] < ear_z + 0.015) & (pos[:, 1] < ear_y - 0.075) & (h_pt < 0.08) & (a_pt < 10.0)
    if int(lo_neck.sum()) < 40:
        return
    L_neck = float(np.median(L_pt[lo_neck]))

    # Scan 24 angular azimuth slices across the back of the neck (behind left ear -> nape -> behind right ear)
    theta = np.arctan2(pos[:, 0] - cx, -(pos[:, 2] - (ear_z + 0.010)))
    n_sl = 24
    th_edges = np.linspace(-1.48, 1.48, n_sl + 1)
    y_lo_scan, y_hi_scan, dy_bin = ear_y - 0.118, ear_y - 0.015, 0.0025
    n_yb = int(round((y_hi_scan - y_lo_scan) / dy_bin))
    sl_y_clear = np.full(n_sl, np.nan, dtype=np.float64)
    in_nape_band = back_pt & (pos[:, 1] >= y_lo_scan) & (pos[:, 1] <= y_hi_scan)

    for s in range(n_sl):
        sel_s = in_nape_band & (theta >= th_edges[s]) & (theta < th_edges[s + 1])
        if int(sel_s.sum()) < 16:
            continue
        ys_s = pos[sel_s, 1]
        Ls_s = L_pt[sel_s]
        as_s = a_pt[sel_s]
        hs_s = h_pt[sel_s]
        bi = np.clip(((ys_s - y_lo_scan) / dy_bin).astype(np.int32), 0, n_yb - 1)
        clean_run = 0
        # Walk downward from ear_y - 0.015 -> collar; require >= 4 consecutive truly bare-skin bins (~10 mm)
        # with low hair_mask (`med_h < 0.06`), low alpha (`med_a < 10`), and bare-neck luminance (`>= L_neck - 9`)
        # so tapered light-brown V-napes (e.g. 141492_M / Borsani) are NEVER mistaken for bare skin!
        for b_i in range(n_yb - 1, -1, -1):
            mb = (bi == b_i)
            if int(mb.sum()) < 3:
                continue
            med_L = float(np.median(Ls_s[mb]))
            med_a = float(np.median(as_s[mb]))
            med_h = float(np.median(hs_s[mb]))
            if med_h < 0.06 and med_a < 10.0 and med_L >= L_neck - 9.0:
                clean_run += 1
                if clean_run >= 4:
                    # Top of the confirmed clean bare-skin band sits 2.5 bins above current b_i
                    sl_y_clear[s] = y_lo_scan + (b_i + 2.5) * dy_bin
                    break
            else:
                clean_run = 0

    ok_sl = np.isfinite(sl_y_clear)
    if int(ok_sl.sum()) < 4:
        return
    # Continuously smooth y_clear AND compute a soft azimuth validity weight across slices (never a 1-slice
    # vertical cliff at theta = 0 when only one side crosses threshold!).
    sl_idx_arr = np.arange(n_sl, dtype=np.float64)
    sl_y_interp = np.interp(sl_idx_arr, sl_idx_arr[ok_sl], sl_y_clear[ok_sl])
    sl_y_clear_s = cv2.GaussianBlur(sl_y_interp.astype(np.float32)[None], (1, 5), 1.1)[0].astype(np.float64)
    sl_w = cv2.GaussianBlur(ok_sl.astype(np.float32)[None], (1, 5), 1.2)[0].astype(np.float64)
    sl_w = np.clip((sl_w - 0.15) / 0.65, 0.0, 1.0)

    # Smooth linear interpolation of y_clear & slice weight at every texel's exact azimuth theta
    sl_centers = 0.5 * (th_edges[:-1] + th_edges[1:])
    y_clr_pt = np.interp(theta, sl_centers, sl_y_clear_s)
    w_sl_pt = np.interp(theta, sl_centers, sl_w)
    below_clean = back_pt & (w_sl_pt > 0.35) & (pos[:, 1] < y_clr_pt - 0.003) & (pos[:, 1] > ear_y - 0.125)
    is_orphan_pt = below_clean & ((a_pt > 8.0) | ((h_pt > 0.18) & (L_pt < L_neck - 11.0)))
    if int(is_orphan_pt.sum()) < 25:
        return

    on_f = np.zeros((uv_sz, uv_sz), bool)
    on_f[ys, xs] = True
    orphan_sm = np.zeros((uv_sz, uv_sz), np.uint8)
    orphan_sm[ys[is_orphan_pt], xs[is_orphan_pt]] = 1
    below_map = np.zeros((uv_sz, uv_sz), np.float32)
    below_map[ys, xs] = np.where(
        back_pt,
        w_sl_pt
        * texproj.smoothstep(y_clr_pt + 0.003, y_clr_pt - 0.006, pos[:, 1])
        * texproj.smoothstep(ear_y - 0.130, ear_y - 0.112, pos[:, 1]),
        0.0,
    )

    # Horizontally wrap-pad UV maps so the u=0 / u=1 center-nape seam blends 100% seamlessly!
    from texedit import push_pull
    pad = 32
    def _wrap_pad(arr):
        return cv2.copyMakeBorder(arr, 0, 0, pad, pad, cv2.BORDER_WRAP)

    k_or = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    orph_dil = cv2.dilate(_wrap_pad(orphan_sm), k_or)[:, pad:-pad].astype(np.float32)
    orph_w_sm = np.clip(
        cv2.GaussianBlur(_wrap_pad(orph_dil * below_map), (0, 0), max(uv_sz / 96.0, 3.5))[:, pad:-pad] * 1.15,
        0.0, 1.0,
    )
    orph_w_sm *= below_map
    if float((orph_w_sm > 0.15).sum()) < 25:
        return

    clean_known = (
        on_f
        & (orph_w_sm < 0.08)
        & (cur_h < 0.06)
        & (a_sm < 10.0)
        & (L_sm >= L_neck - 14.0)
    ).astype(np.float32)
    if float(clean_known.sum()) < 120:
        return

    fill_pad = push_pull(_wrap_pad(rgba_sm.astype(np.float32)), _wrap_pad(clean_known))
    fill_sm = fill_pad[:, pad:-pad]
    fill_rgb = cv2.resize(fill_sm[..., :3], (size, size), interpolation=cv2.INTER_LINEAR)
    fill_a = cv2.resize(fill_sm[..., 3], (size, size), interpolation=cv2.INTER_LINEAR)
    w_full = np.clip(cv2.resize(orph_w_sm, (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

    # Preserve natural Konami skin micro-pores from base_tex on bare neck skin so the cleaned nape isn't plastic!
    if base_tex is not None and base_tex.shape[:2] == (size, size):
        bt_rgb = base_tex[..., :3].astype(np.float32)
        bt_low = cv2.GaussianBlur(bt_rgb, (0, 0), max(size / 160.0, 3.0))
        bt_clean = (base_tex[..., 3] < 12).astype(np.float32)[..., None]
        fill_rgb = np.clip(fill_rgb + (bt_rgb - bt_low) * 0.65 * bt_clean, 0.0, 255.0)

    out_r = rgba.astype(np.float32)
    out_r[..., :3] = out_r[..., :3] * (1.0 - w_full[..., None]) + fill_rgb * w_full[..., None]
    out_r[..., 3] = out_r[..., 3] * (1.0 - w_full) + fill_a * w_full
    rgba_out = np.clip(out_r + 0.5, 0, 255).astype(np.uint8)
    f_tex.write_bytes(ftex.write_like(raw_ft, Image.fromarray(rgba_out), convert=True))

    # Also replace any embossed donor hair-edge ridge in face_nrm.ftex with clean neck normal via push_pull!
    f_nrm = Path(out) / 'sourceimages' / '#windx11' / 'face_nrm.ftex'
    if f_nrm.exists():
        try:
            raw_nrm = f_nrm.read_bytes()
            nrm_arr = np.asarray(ftex.to_image(raw_nrm).convert('RGBA')).astype(np.float32)
            nsz = nrm_arr.shape[0]
            wn = np.clip(cv2.resize(orph_w_sm, (nsz, nsz), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
            nrm_sm_in = cv2.resize(nrm_arr, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA)
            nrm_fill_sm = push_pull(_wrap_pad(nrm_sm_in), _wrap_pad(clean_known))[:, pad:-pad]
            nrm_fill = cv2.resize(nrm_fill_sm, (nsz, nsz), interpolation=cv2.INTER_LINEAR)
            nrm_out = np.clip(nrm_arr * (1.0 - wn[..., None]) + nrm_fill * wn[..., None] + 0.5, 0, 255).astype(np.uint8)
            f_nrm.write_bytes(ftex.write_like(raw_nrm, Image.fromarray(nrm_out), convert=True))
        except Exception:  # noqa: BLE001
            pass
    print(f'nape orphaned lower stripe cleaned ({int((orph_w_sm > 0.2).sum())} uv texels)', flush=True)


def conform_nape_to_base(out, base_dir, field, Pf):
    """Smooth out donor hair_high back-of-neck pinches AND elongated upper-occiput conehead bulges
    (e.g. 121860 pinched nape; 816 / 113409 / 173123 deep occiput jutting -10..-18 mm behind base!)
    by conforming the entire rear skull of `hair_high.fmdl` (`fox_skin_mat` from lower nape through
    upper occiput) to the base face's own clean reshaped skull profile:
      1. Lower nape (`y <= ear_y + 0.045`): exact (x, y) -> z conformation to base nape.
      2. Upper rear occiput (`y > ear_y + 0.015`, `z < ear_z - 0.012`): spherical radial conformation
         along unit rays from the head center so the curved upper-rear dome matches the base's round
         skull smoothly without tangent blowup.
      3. ALL welded `face_high` perimeter seam vertices (behind ears, temples, collar) stay pinned at
         0.00 mm shift, moved skin normals are recomputed smoothly, and `fox_head_shell` + `fox_hair`
         cards ride rigidly on the interpolated displacement of their underlying skin vertices so hair
         thickness & clearance are preserved 100% with zero clipping or flattening!"""
    if np.isnan(Pf[[EAR_L, EAR_R]]).any():
        return
    base_fpk = Path(base_dir) / '#Win' / 'face.fpk'
    out_fpk = Path(out) / '#Win' / 'face.fpk'
    if not base_fpk.exists() or not out_fpk.exists():
        return
    b_files = fpk.files(base_fpk.read_bytes())
    o_raw = out_fpk.read_bytes()
    o_files = fpk.files(o_raw)
    if 'hair_high.fmdl' not in b_files or 'hair_high.fmdl' not in o_files or 'face_high.fmdl' not in o_files:
        return
    bm = Fmdl(b_files['hair_high.fmdl'])
    om = Fmdl(o_files['hair_high.fmdl'])
    ofm = Fmdl(o_files['face_high.fmdl'])
    b_skins = [np.array(bm.positions(m)) for m in bm.meshes if m['material'].startswith('fox_skin_mat')]
    f_skins = [np.array(ofm.positions(m)) for m in ofm.meshes if m['material'].startswith('fox_skin_mat')]
    o_skin_meshes = [m for m in om.meshes if m['material'].startswith('fox_skin_mat')]
    if not b_skins or not f_skins or not o_skin_meshes:
        return
    b_pts = np.vstack(b_skins).astype(np.float64)
    b_pts = b_pts + field(b_pts)
    f_pts = np.vstack(f_skins).astype(np.float64)
    ear_z = float(min(Pf[EAR_L, 2], Pf[EAR_R, 2]))
    ear_y = float(Pf[[EAR_L, EAR_R], 1].mean())
    cx = float(0.5 * (Pf[EAR_L, 0] + Pf[EAR_R, 0]))
    y_hi = ear_y + 0.050
    b_back = b_pts[(b_pts[:, 2] < ear_z - 0.005) & (b_pts[:, 1] < y_hi + 0.025)]
    if len(b_back) < 20:
        return
    y_seam = float(b_back[:, 1].min())
    b_xy = b_back[:, :2]
    b_z = b_back[:, 2]

    # Reference spherical dome of base skull for BOTH upper-rear occiput AND top-crown conformation
    # (prevents sharp step/conehead ridge on top of the crown when hair.head_field lifts donor crown > base!)
    c_head = np.array([cx, ear_y + 0.035, ear_z + 0.005], dtype=np.float64)
    b_dome = b_pts[b_pts[:, 1] > ear_y - 0.015]
    has_dome = len(b_dome) >= 30
    if has_dome:
        b_rel = b_dome - c_head[None]
        b_rad = np.linalg.norm(b_rel, axis=1)
        b_ok = b_rad > 0.035
        b_u = b_rel[b_ok] / b_rad[b_ok, None]
        b_rad = b_rad[b_ok]
        has_dome = len(b_u) >= 30

    # Check whether this head actually has active 3D hair cards; bald heads have no back cards to clip
    # into, so both Zone 1 & Zone 2 can conform bidirectionally to the base's round skull without creating
    # a beak/shelf at the Zone 1 -> Zone 2 handoff!
    has_3d_hair = False
    for m in om.meshes:
        if m['material'].startswith('fox_hair'):
            f_arr = np.array(om.faces(m), dtype=np.int64)
            if len(f_arr) and int((~((f_arr[:, 0] == f_arr[:, 1]) | (f_arr[:, 1] == f_arr[:, 2]))).sum()) >= 20:
                has_3d_hair = True
                break

    def _skin_disp(pts):
        p = np.asarray(pts, np.float64)
        # Watertight seam pin: ALL perimeter vertices near face_high stay strictly at 0.00 mm shift!
        d_seam = np.empty(len(p), np.float64)
        for k0 in range(0, len(p), 512):
            sub = p[k0:k0 + 512]
            d_seam[k0:k0 + 512] = np.sqrt(((sub[:, None, :] - f_pts[None, :, :]) ** 2).sum(2).min(1))
        w_seam = texproj.smoothstep(0.0025, 0.018, d_seam)
        wy_lo = texproj.smoothstep(y_seam + 0.002, y_seam + 0.014, p[:, 1])

        # 1. Lower nape (x, y) -> z conformation
        wz_n = texproj.smoothstep(ear_z - 0.008, ear_z - 0.026, p[:, 2])
        wy_hi_n = 1.0 - texproj.smoothstep(ear_y + 0.018, y_hi, p[:, 1])
        w_nape = wz_n * wy_lo * wy_hi_n * w_seam
        disp = np.zeros_like(p)
        idx_n = np.nonzero(w_nape > 0.01)[0]
        if len(idx_n):
            q_xy = p[idx_n, :2]
            d2 = ((q_xy[:, None, :] - b_xy[None, :, :]) ** 2).sum(2)
            k = min(4, len(b_xy))
            nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
            dk = np.sqrt(np.take_along_axis(d2, nn, axis=1))
            ok = dk.min(1) < 0.022
            inv = 1.0 / np.maximum(dk, 1e-4)
            z_ref = (inv * b_z[nn]).sum(1) / inv.sum(1)
            dz_req = z_ref - p[idx_n, 2]
            if has_3d_hair:
                # On hairy heads, Zone 2 above is inward-only (so scalp never inflates into donor back hair).
                # Taper outward (-Z) lower-nape pull smoothly to 0 below ear_y so Zone 1 -> Zone 2 NEVER forms
                # a sharp triangular beak/shelf at the occiput transition, while pinched lower necks still fill!
                w_out = 1.0 - texproj.smoothstep(ear_y - 0.040, ear_y - 0.005, p[idx_n, 1])
                raw_dz = np.where(
                    ok,
                    np.where(dz_req < 0.0, np.clip(dz_req, -0.010, 0.0) * w_out, np.clip(dz_req, 0.0, 0.016)),
                    0.0,
                )
            else:
                raw_dz = np.where(ok, np.clip(dz_req, -0.020, 0.020), 0.0)
            disp[idx_n, 2] += raw_dz * w_nape[idx_n]

        # 2. Upper-rear occiput + top-crown spherical conformation (smooth continuous dome, zero z=ear_z ridge!)
        w_occ = np.zeros(len(p), np.float64)
        if has_dome:
            wz_o = np.maximum(
                texproj.smoothstep(ear_z - 0.012, ear_z - 0.042, p[:, 2]),
                texproj.smoothstep(ear_y + 0.055, ear_y + 0.090, p[:, 1]),
            )
            wy_o = 1.0 - wy_hi_n
            w_occ = wz_o * wy_o * w_seam
            idx_o = np.nonzero(w_occ > 0.01)[0]
            if len(idx_o):
                rel = p[idx_o] - c_head[None]
                rad = np.linalg.norm(rel, axis=1)
                u = rel / np.maximum(rad[:, None], 1e-9)
                # 4-nearest unit-ray neighbors on base skull dome (cosine distance via dot product)
                dots = u @ b_u.T
                k = min(4, len(b_u))
                nn = np.argpartition(-dots, k - 1, axis=1)[:, :k]
                dk_cos = np.take_along_axis(dots, nn, axis=1)
                ang_d = np.sqrt(np.maximum(2.0 - 2.0 * np.clip(dk_cos, -1.0, 1.0), 0.0))
                ok_o = (rad > 0.045) & (ang_d.min(1) < 0.30)
                inv = 1.0 / np.maximum(ang_d, 1e-4)
                r_ref = (inv * b_rad[nn]).sum(1) / inv.sum(1)
                # On hairy heads, pull ONLY protruding donor conehead occiputs smoothly INWARD to base's round
                # skull (never inflate scalp skin outward into donor back hair cards). On bald heads (no 3D
                # hair cards), allow smooth bidirectional conformation so the bald skull is perfectly round!
                dr_hi = 0.0 if has_3d_hair else 0.020
                dr = np.where(ok_o, np.clip(r_ref - rad, -0.022, dr_hi), 0.0)
                disp[idx_o] += u * (dr * w_occ[idx_o])[:, None]

        w_tot = np.clip(np.maximum(w_nape, w_occ), 0.0, 1.0)
        return disp, w_tot

    changed = False
    max_mm = 0.0
    skin_src_pts, skin_src_disp = [], []
    for m in o_skin_meshes:
        pts = np.array(om.positions(m), dtype=np.float64)
        disp, w = _skin_disp(pts)
        skin_src_pts.append(pts)
        skin_src_disp.append(disp)
        mag = float(np.linalg.norm(disp, axis=1).max()) if len(pts) else 0.0
        if mag < 0.0008:  # < 0.8 mm: base & donor already match cleanly!
            continue
        new_pts = pts + disp
        om.set_positions(m, [tuple(p) for p in new_pts])
        max_mm = max(max_mm, mag * 1000.0)
        old_n = om.normals(m)
        if old_n is not None:
            f_arr = np.array(om.faces(m), dtype=np.int64)
            fn = np.cross(new_pts[f_arr[:, 2]] - new_pts[f_arr[:, 0]], new_pts[f_arr[:, 1]] - new_pts[f_arr[:, 0]])
            vn = np.zeros_like(new_pts)
            for c_i in range(3):
                np.add.at(vn, f_arr[:, c_i], fn)
            vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
            old_arr = np.asarray(old_n, dtype=np.float64)
            wn = np.clip(w, 0.0, 1.0)[:, None]
            bl = old_arr * (1.0 - wn) + vn * wn
            bl /= np.linalg.norm(bl, axis=1, keepdims=True) + 1e-12
            om.set_normals(m, bl)
        changed = True

    if not changed:
        return

    # Pass 2: Rigidly carry rear `fox_head_shell` (100%) and `fox_hair` cards (95%) by interpolating
    # the exact 3D displacement of their nearest underlying `fox_skin_mat` vertices, preserving 100%
    # of Konami strand volume & skull clearance with ZERO clipping or flattening!
    s_pts_all = np.vstack(skin_src_pts)
    s_disp_all = np.vstack(skin_src_disp)
    s_back_m = s_pts_all[:, 2] < ear_z + 0.010
    if int(s_back_m.sum()) >= 12:
        sb_pts = s_pts_all[s_back_m]
        sb_disp = s_disp_all[s_back_m]
        for m in om.meshes:
            mat = m['material']
            is_shell = mat.startswith('fox_head_shell')
            is_hair = mat.startswith('fox_hair')
            if not (is_shell or is_hair):
                continue
            tex_m = m['textures'].get('Base_Tex_SRGB', '').lower()
            if is_hair and any(k in tex_m for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
                continue
            pts = np.array(om.positions(m), dtype=np.float64)
            wz_c = texproj.smoothstep(ear_z - 0.005, ear_z - 0.032, pts[:, 2])
            idx_c = np.nonzero(wz_c > 0.01)[0]
            if not len(idx_c):
                continue
            q = pts[idx_c]
            k = min(4, len(sb_pts))
            d_c = np.zeros_like(pts)
            for k0 in range(0, len(q), 512):
                sub = q[k0:k0 + 512]
                d2 = ((sub[:, None, :] - sb_pts[None, :, :]) ** 2).sum(2)
                nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
                dk = np.sqrt(np.take_along_axis(d2, nn, axis=1))
                inv = 1.0 / np.maximum(dk, 0.002)
                w_nn = inv / inv.sum(1, keepdims=True)
                d_sub = (w_nn[:, :, None] * sb_disp[nn]).sum(1)
                # Gently attenuate if a long flowing card sits far off the back of the neck (> 55 mm)
                far = 1.0 - texproj.smoothstep(0.045, 0.095, dk.min(1))
                sl_idx = idx_c[k0:k0 + 512]
                d_c[sl_idx] = d_sub * (wz_c[sl_idx] * far)[:, None]
            # Carry shell & hair cards 100% rigidly with underlying moved skin so card clearance stays exact!
            if float(np.linalg.norm(d_c, axis=1).max()) < 0.0005:
                continue
            new_c = pts + d_c
            om.set_positions(m, [tuple(p) for p in new_c])
            if is_shell:
                old_n = om.normals(m)
                if old_n is not None:
                    f_arr = np.array(om.faces(m), dtype=np.int64)
                    fn = np.cross(new_c[f_arr[:, 2]] - new_c[f_arr[:, 0]], new_c[f_arr[:, 1]] - new_c[f_arr[:, 0]])
                    vn = np.zeros_like(new_c)
                    for c_i in range(3):
                        np.add.at(vn, f_arr[:, c_i], fn)
                    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
                    old_arr = np.asarray(old_n, dtype=np.float64)
                    wn = np.clip(wz_c, 0.0, 1.0)[:, None]
                    bl = old_arr * (1.0 - wn) + vn * wn
                    bl /= np.linalg.norm(bl, axis=1, keepdims=True) + 1e-12
                    om.set_normals(m, bl)

    out_fpk.write_bytes(fpk.replace(o_raw, {'hair_high.fmdl': bytes(om.data)}))
    print(f'back skull & nape conformed to base (max {max_mm:.1f} mm)', flush=True)


def soften_high_nape_hairline(out, Pf, pick=None, fade_override=0):
    """When a low/medium haircut has rear 3D hair cards hanging low over the nape yet the painted rear
    hairline sits noticeably high above the earlobe line (e.g. Castiello with low fade on donor 121860),
    gently lower the rear painted nape hairline taper by ~9 mm in UV space (and hug the lowest rear card
    tips ~5 mm down) so the back hairline sits naturally without touching high/mid fades or buzz cuts!"""
    if np.isnan(Pf[[EAR_L, EAR_R]]).any():
        return
    if fade_override in (3, 4):  # explicit Mid / High Taper Fade: user wants a high clean nape!
        return
    if pick and (pick.get('is_buzz') or pick.get('is_curly') or pick.get('is_dreads') or float(pick.get('donor_lo_side', 1.0)) <= 0.0024):
        return
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    f_tex = Path(out) / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex'
    if not fpk_path.exists() or not f_tex.exists():
        return
    raw_fpk = fpk_path.read_bytes()
    files = fpk.files(raw_fpk)
    if 'face_high.fmdl' not in files or 'hair_high.fmdl' not in files:
        return
    face_m, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    ear_y = float(np.nanmean(Pf[[EAR_L, EAR_R], 1]))
    ear_z = float(np.nanmin(Pf[[EAR_L, EAR_R], 2]))
    cx = float(0.5 * (Pf[EAR_L, 0] + Pf[EAR_R, 0]))

    # Check how low the rear 3D hair cards actually hang (skip high/mid fades whose rear cards end high!)
    rear_ys = []
    for m in hair_m.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        pts = np.array(hair_m.positions(m), dtype=np.float64)
        f_m = np.array(hair_m.faces(m), dtype=np.int64)
        if not len(f_m):
            continue
        live = ~((f_m[:, 0] == f_m[:, 1]) | (f_m[:, 1] == f_m[:, 2]))
        if not live.any():
            continue
        vi = np.unique(f_m[live])
        vp = pts[vi]
        sel_r = (vp[:, 2] < ear_z - 0.045) & (np.abs(vp[:, 0] - cx) < 0.065) & (vp[:, 1] < ear_y + 0.01)
        if sel_r.any():
            rear_ys.append(vp[sel_r, 1])
    if not rear_ys:
        return
    y_cards_lo = float(np.percentile(np.concatenate(rear_ys), 10))
    # Only run on haircuts whose rear 3D hair cards hang near/below earlobe height (never high/mid fades!)
    if y_cards_lo > ear_y - 0.036:
        return

    # Bake back-nape skin UV -> 3D Y and measure current painted rear hairline height
    v_parts, uv_parts, t_parts = [], [], []
    v_off = 0
    for fmdl_obj in (face_m, hair_m):
        for m in fmdl_obj.meshes:
            if not m['material'].startswith('fox_skin_mat') or not m.get('uv'):
                continue
            tex_nm = Path(m['textures'].get('Base_Tex_SRGB', 'face_bsm_alp')).stem.lower()
            if 'face_bsm' not in tex_nm and 'skin' not in tex_nm:
                continue
            vp = np.array(fmdl_obj.positions(m), dtype=np.float64)
            uvp = np.array(fmdl_obj.uvs(m), dtype=np.float64)
            tp = np.array(fmdl_obj.faces(m), dtype=np.int64)
            if len(vp) and len(tp):
                v_parts.append(vp); uv_parts.append(uvp); t_parts.append(tp + v_off); v_off += len(vp)
    if not v_parts:
        return
    raw_ft = f_tex.read_bytes()
    rgba = np.asarray(ftex.to_image(raw_ft).convert('RGBA'))
    size = rgba.shape[0]
    uv_sz = min(size, 512)
    ti, ba = raster.uv_bake(np.vstack(uv_parts), np.vstack(t_parts), uv_sz)
    ys, xs = np.nonzero(ti >= 0)
    if not len(ys):
        return
    verts, tris = np.vstack(v_parts), np.vstack(t_parts)
    pos = (ba[ys, xs, :, None] * verts[tris[ti[ys, xs]]]).sum(1)

    rgba_sm = cv2.resize(rgba, (uv_sz, uv_sz), interpolation=cv2.INTER_AREA)
    cur_h = texproj.hair_mask(rgba_sm)
    center_nape = (pos[:, 2] < ear_z - 0.045) & (np.abs(pos[:, 0] - cx) < 0.045) & (pos[:, 1] > ear_y - 0.095) & (pos[:, 1] < ear_y)
    if int(center_nape.sum()) < 40:
        return
    h_cn = cur_h[ys[center_nape], xs[center_nape]]
    y_cn = pos[center_nape, 1]
    hairy = h_cn > 0.12
    if int(hairy.sum()) < 15:
        return
    y_hl = float(np.percentile(y_cn[hairy], 10))
    # Target natural nape hairline ~10 mm lower than an overly high shave (e.g. y_hl 1.638 -> ~1.628)
    target_hl = max(ear_y - 0.056, min(y_cards_lo - 0.004, ear_y - 0.048))
    drop_m = float(np.clip(y_hl - target_hl, 0.0, 0.011))
    if drop_m < 0.003:
        return

    # Estimate local UV dv/dy rate on the back of the neck (in Konami template UV, +v goes DOWN in 3D -Y)
    v_cn = ys[center_nape].astype(np.float64) / float(uv_sz)
    dy_span = float(np.percentile(y_cn, 85) - np.percentile(y_cn, 15))
    dv_span = float(np.percentile(v_cn, 85) - np.percentile(v_cn, 15))
    if dy_span < 0.015 or dv_span < 0.02:
        return
    dv_px = float(np.clip((drop_m / dy_span) * dv_span * size, 4.0, size * 0.065))

    # Smoothly warp ONLY the back nape zone (z < ear_z - 0.025, y in [y_hl - 0.024 .. y_hl + 0.026]) downward
    # by dv_px using horizontal BORDER_WRAP so the u=0/1 seam stays 100% seamless!
    w_back = (
        texproj.smoothstep(ear_z - 0.018, ear_z - 0.042, pos[:, 2])
        * texproj.smoothstep(y_hl - 0.028, y_hl - 0.008, pos[:, 1])
        * (1.0 - texproj.smoothstep(y_hl + 0.006, y_hl + 0.032, pos[:, 1]))
    )
    w_sm = np.zeros((uv_sz, uv_sz), np.float32)
    w_sm[ys, xs] = w_back.astype(np.float32)
    pad = 24
    w_sm = cv2.GaussianBlur(cv2.copyMakeBorder(w_sm, 0, 0, pad, pad, cv2.BORDER_WRAP), (0, 0), max(uv_sz / 96.0, 3.0))[:, pad:-pad]
    w_full = cv2.resize(w_sm, (size, size), interpolation=cv2.INTER_LINEAR)
    if float(w_full.max()) < 0.25:
        return
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    map_y = np.clip(yy - dv_px * w_full, 0.0, size - 1.0)
    warped = cv2.remap(rgba, xx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    f_tex.write_bytes(ftex.write_like(raw_ft, Image.fromarray(warped), convert=True))

    # Gently nudge the lowest rear nape hair card tips down by ~55% of drop_m to hug the lowered hairline
    card_drop = drop_m * 0.55
    changed_h = False
    for m in hair_m.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        pts = np.array(hair_m.positions(m), dtype=np.float64)
        wc = (
            texproj.smoothstep(ear_z - 0.025, ear_z - 0.055, pts[:, 2])
            * (1.0 - texproj.smoothstep(y_hl - 0.005, y_hl + 0.025, pts[:, 1]))
            * texproj.smoothstep(y_hl - 0.035, y_hl - 0.012, pts[:, 1])
        )
        if float(wc.max()) > 0.10:
            pts[:, 1] -= card_drop * wc
            hair_m.set_positions(m, [tuple(p) for p in pts])
            changed_h = True
    if changed_h:
        fpk_path.write_bytes(fpk.replace(raw_fpk, {'hair_high.fmdl': bytes(hair_m.data)}))
    print(f'nape hairline lowered naturally by {drop_m * 1000:.1f} mm ({dv_px:.1f} px)', flush=True)


def _turns(p, q, tris):
    """(n, 3, 3) the rotation of each point's surroundings from p to q: the best fit of its edges (Kabsch); points in
    one place (a UV seam) turn together."""
    _, first, key = np.unique(np.round(p, 5), axis=0, return_index=True, return_inverse=True)
    key = key.ravel()
    t = key[tris]
    e = np.unique(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]], t[:, [1, 0]], t[:, [2, 1]], t[:, [0, 2]]]), axis=0)
    p, q = p[first], q[first]
    H = np.zeros((len(p), 3, 3))
    np.add.at(H, e[:, 0], (p[e[:, 1]] - p[e[:, 0]])[:, :, None] * (q[e[:, 1]] - q[e[:, 0]])[:, None])
    U, _, Vt = np.linalg.svd(H)
    flip = np.linalg.det(U @ Vt) < 0
    Vt[flip, 2] *= -1
    return (np.swapaxes(Vt, 1, 2) @ np.swapaxes(U, 1, 2))[key]


def move_ears(out, b, delta):
    """Moves the written face's skin points by delta (one row per point of the base b it was built from) and turns the
    normals and tangents there with them: the game lights by the file's own, an ear opened 19 degrees kept them 18
    degrees off its new shape."""
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    fm = Fmdl(fpk.files(raw)['face_high.fmdl'])
    mesh = np.array([i for i, _ in b['owner']])   # base.load: each skin mesh's points in order
    skin = [(m, mesh == m['index']) for m in fm.meshes if (mesh == m['index']).any()]
    pts = np.zeros((len(mesh), 3))
    for m, k in skin:
        pts[k] = fm.positions(m)
    turn = _turns(pts, pts + delta, b['tris'])
    turned = np.abs(turn - np.eye(3)).max((1, 2)) > 1e-4
    for m, k in skin:
        if not delta[k].any():
            continue
        fm.set_positions(m, [tuple(p) for p in pts[k] + delta[k]])
        for key in ('nrm', 'tan'):
            n = fm.normals(m, key)
            if n is not None:
                n, w = np.array(n), turned[k]
                n[w] = (turn[k][w] @ n[w][:, :, None])[:, :, 0]
                fm.set_normals(m, [tuple(x) for x in n], key)
    fpk_path.write_bytes(fpk.replace(raw, {'face_high.fmdl': bytes(fm.data)}))


def ear_hair(rgb, lm):
    """Hair and skin share right outside both ear landmarks (234, 454) between eye and mouth height in a front
    image (photo or render) and its landmarks: ([hair left, hair right], [skin left, skin right]), or None when
    the face is too small or the boxes fall off the image."""
    import hairmatch
    lm = np.asarray(lm, dtype=np.float64)
    if len(lm) < 460:
        return None
    h_im, w_im = rgb.shape[:2]
    span = abs(float(lm[454, 0] - lm[234, 0]))
    if span < 35.0:
        return None
    ph_h = hairmatch.segment_hair(rgb) > 0.45
    ph_sk = hairmatch.segment(rgb, 3) > 0.40
    eye_y_px = float(0.5 * (lm[33, 1] + lm[263, 1]))
    mouth_y_px = float(0.5 * (lm[61, 1] + lm[291, 1]))
    y0_e = max(0, int(round(eye_y_px - 0.02 * span)))
    y1_e = min(h_im, int(round(mouth_y_px - 0.02 * span)))
    if y1_e - y0_e < 10:
        return None

    # Measure hair coverage vs bare ear skin right outside left & right ear landmarks (234, 454)
    xl_min, xr_max = sorted([float(lm[234, 0]), float(lm[454, 0])])
    ew = max(6, int(round(0.14 * span)))
    boxes = [
        (max(0, int(round(xl_min)) - ew), max(1, int(round(xl_min)) + 2)),
        (min(w_im - 1, int(round(xr_max)) - 2), min(w_im, int(round(xr_max)) + ew)),
    ]
    h_fracs, s_fracs = [], []
    for x0_b, x1_b in boxes:
        if x1_b - x0_b < 4:
            return None
        h_fracs.append(float(ph_h[y0_e:y1_e, x0_b:x1_b].mean()))
        s_fracs.append(float(ph_sk[y0_e:y1_e, x0_b:x1_b].mean()))
    return h_fracs, s_fracs


def clear_exposed_ears(out, rgb, fit, Pf, pick=None, max_hair=0.16, min_skin=0.20):
    """When the player's frontal photo clearly shows BOTH ears bare/exposed (e.g. Castiello) yet the
    transplanted medium/shaggy hair donor drapes side locks over the 3D ear pinnae, gently lift & tuck
    ONLY the ear-draping card tips up/back onto the ear arch so the ears stay cleanly visible!
    Leaves long/curly/dreads/buzz haircuts and photos where hair genuinely covers the ears 100% untouched.
    max_hair / min_skin: the photo gate (hair share at most, mean bare-skin share at least, beside the ears)."""
    if rgb is None or fit is None or 'lm_photo' not in fit or np.isnan(Pf[[EAR_L, EAR_R]]).any():
        return
    if pick and (pick.get('is_long') or pick.get('is_curly') or pick.get('is_dreads') or pick.get('is_buzz')):
        return
    ears = ear_hair(rgb, np.asarray(fit['lm_photo'], dtype=np.float64))
    if ears is None:
        return
    h_fracs, s_fracs = ears
    # Require BOTH ears clearly hair-free (<16% hair) and visibly bare skin (>20% skin) in the frontal photo!
    if max(h_fracs) > max_hair or (0.5 * sum(s_fracs)) < min_skin:
        return

    fpk_path = Path(out) / '#Win' / 'face.fpk'
    if not fpk_path.exists():
        return
    raw_fpk = fpk_path.read_bytes()
    files = fpk.files(raw_fpk)
    if 'face_high.fmdl' not in files or 'hair_high.fmdl' not in files:
        return
    fm, hm = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    f_pts = np.vstack([np.array(fm.positions(m), dtype=np.float64) for m in fm.meshes if m['material'].startswith('fox_skin_mat')])
    cx = float(0.5 * (Pf[EAR_L, 0] + Pf[EAR_R, 0]))
    ear_y_lm = float(np.nanmean(Pf[[EAR_L, EAR_R], 1]))
    ear_z_lm = float(np.nanmin(Pf[[EAR_L, EAR_R], 2]))

    # Extract exact 3D ear pinna bounding box directly from face_high skin mesh (both sides)!
    ear_boxes = []
    for sgn in (-1.0, 1.0):
        lat = f_pts[(sgn * (f_pts[:, 0] - cx) > 0.055) & (f_pts[:, 1] > ear_y_lm - 0.055)
                    & (f_pts[:, 1] < ear_y_lm + 0.035) & (f_pts[:, 2] < ear_z_lm + 0.005)]
        if len(lat) < 12:
            continue
        x_abs = np.abs(lat[:, 0] - cx)
        pinna = lat[x_abs >= float(np.percentile(x_abs, 55))]
        if len(pinna) < 6:
            continue
        ear_boxes.append((
            sgn,
            float(np.percentile(np.abs(pinna[:, 0] - cx), 10)) - 0.008,  # inner x
            float(np.percentile(pinna[:, 1], 5)),                         # y_bot (earlobe)
            float(np.percentile(pinna[:, 1], 95)),                        # y_top (helix arch)
            float(np.percentile(pinna[:, 2], 5)),                         # z_back
            float(np.percentile(pinna[:, 2], 95)),                        # z_front (tragus)
        ))
    if not ear_boxes:
        return

    skin_all = np.vstack([f_pts] + [np.array(hm.positions(m), dtype=np.float64) for m in hm.meshes
                                    if m['material'].startswith('fox_skin_mat')])
    moved_total = 0
    for m in hm.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        tex_m = m['textures'].get('Base_Tex_SRGB', '').lower()
        if any(k in tex_m for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
            continue
        pts = np.array(hm.positions(m), dtype=np.float64)
        f_m = np.array(hm.faces(m), dtype=np.int64)
        if not len(pts) or not len(f_m):
            continue
        # Exclude 3D beard cards on this mesh
        kb = hair.beard_faces(pts, f_m, skin_all, Pf)
        is_beard_v = np.zeros(len(pts), dtype=bool)
        if kb.any():
            is_beard_v[f_m[kb > 0].ravel()] = True
        disp = np.zeros_like(pts)
        for sgn, x_in, y_bot, y_top, z_back, z_front in ear_boxes:
            arch_y = y_top + 0.007
            wx = texproj.smoothstep(x_in - 0.012, x_in + 0.006, sgn * (pts[:, 0] - cx))
            wz = (texproj.smoothstep(z_back - 0.016, z_back + 0.004, pts[:, 2])
                  * (1.0 - texproj.smoothstep(z_front + 0.004, z_front + 0.024, pts[:, 2])))
            wy = (texproj.smoothstep(y_bot - 0.024, y_bot - 0.002, pts[:, 1])
                  * (1.0 - texproj.smoothstep(arch_y - 0.004, arch_y + 0.022, pts[:, 1])))
            w = wx * wz * wy * (~is_beard_v).astype(np.float64)
            # Only lift vertices that actually hang BELOW the ear helix arch!
            need_up = np.clip(arch_y - pts[:, 1], 0.0, 0.028)
            dy = need_up * w
            # Gently tuck lifted lock slightly back behind ear arch so it flows organically around the ear
            dz = -0.35 * dy
            dx = sgn * 0.14 * dy
            disp[:, 0] += dx
            disp[:, 1] += dy
            disp[:, 2] += dz
        mv = np.linalg.norm(disp, axis=1) > 0.0005
        if int(mv.sum()) >= 4:
            hm.set_positions(m, [tuple(p) for p in pts + disp])
            moved_total += int(mv.sum())

    if moved_total >= 6:
        fpk_path.write_bytes(fpk.replace(raw_fpk, {'hair_high.fmdl': bytes(hm.data)}))
        print(f'exposed ears cleared cleanly ({moved_total} hair card verts lifted around ears; '
              f'photo ear hair={[round(x, 2) for x in h_fracs]})', flush=True)


def drop_face_shell(out, Pf):
    """Head-shell triangles over the face (centre below the ear points and in front of them) dropped. Some donors'
    shells cover the whole head; ours keeps the donor's face shape there, millimetres to centimetres off our face
    (hansamu on donor 68354: median 5 mm, up to 57 mm), and draws the face texture's alpha, the beard stubble kept for
    it included, a second time: a doubled beard from any angle but the front. Laid onto our skin instead, it read as
    a thick pasted-on beard with ragged edges. The scalp part of the shell stays. -> triangles dropped."""
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    hm = Fmdl(fpk.files(raw)['hair_high.fmdl'])
    if np.isnan(Pf[[EAR_L, EAR_R]]).any():
        return 0
    ear_y, ear_z = float(np.nanmean(Pf[[EAR_L, EAR_R], 1])), float(np.nanmin(Pf[[EAR_L, EAR_R], 2]))
    dropped = 0
    for m in hm.meshes:
        if not m['material'].startswith('fox_head_shell'):
            continue
        v, f = np.array(hm.positions(m), float), np.array(hm.faces(m), np.int64)
        c = v[f].mean(1)
        face = (c[:, 1] < ear_y - 0.01) & (c[:, 2] > ear_z - 0.01) & ~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]))
        if face.any():
            f[face] = f[face][:, :1]   # degenerate: not drawn, buffers keep their size
            hm.set_faces(m, f)
            dropped += int(face.sum())
    if dropped:
        fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hm.data)}))
        print(f'head shell over the face dropped ({dropped} triangles)', flush=True)
    return dropped


def sculpt_back_hair_180(out, back_ph, Pf):
    """Multi-Sudut v2 (opt-in `hair_multi_view=1`): align rear 3D hair length & silhouette from a 180-deg
    back photo (ideal for long hair, mullets, and ponytails whose rear drop isn't visible from the front)."""
    if not isinstance(back_ph, dict) or 'rgb' not in back_ph or 'M' not in back_ph or np.isnan(Pf[[EAR_L, EAR_R]]).any():
        return
    import hairmatch
    rgb_b = back_ph['rgb']
    M_b = np.asarray(back_ph['M'], dtype=np.float64)
    s_px = float(0.5 * (np.linalg.norm(M_b[0, :3]) + np.linalg.norm(M_b[1, :3])))
    if s_px < 40.0:
        return
    bh = hairmatch.segment_hair(rgb_b) > 0.45
    ys_h = np.nonzero(bh.any(1))[0]
    if len(ys_h) < 25:
        return
    y_bot_ph = float(np.percentile(ys_h, 97))
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    if not fpk_path.exists():
        return
    raw_fpk = fpk_path.read_bytes()
    files = fpk.files(raw_fpk)
    if 'hair_high.fmdl' not in files:
        return
    hm = Fmdl(files['hair_high.fmdl'])
    ear_z = float(np.nanmin(Pf[[EAR_L, EAR_R], 2]))
    ear_y = float(np.nanmean(Pf[[EAR_L, EAR_R], 1]))
    rear_py = []
    for m in hm.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        pts = np.array(hm.positions(m), dtype=np.float64)
        sel = pts[:, 2] < ear_z - 0.025
        if sel.any():
            pix = np.hstack([pts[sel], np.ones((int(sel.sum()), 1))]) @ M_b.T
            rear_py.append(pix[:, 1])
    if not rear_py:
        return
    y_bot_cur = float(np.percentile(np.concatenate(rear_py), 97))
    # Positive dy_m => photo back hair hangs lower -> pull rear hair cards downward (-Y)
    dy_m = float(np.clip((y_bot_ph - y_bot_cur) / s_px * 0.72, -0.018, 0.042))
    if abs(dy_m) < 0.004:
        return
    changed = False
    for m in hm.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        pts = np.array(hm.positions(m), dtype=np.float64)
        wb = (texproj.smoothstep(ear_z - 0.015, ear_z - 0.050, pts[:, 2])
              * (1.0 - texproj.smoothstep(ear_y - 0.015, ear_y + 0.045, pts[:, 1])))
        if float(wb.max()) > 0.1:
            pts[:, 1] -= dy_m * wb
            hm.set_positions(m, [tuple(p) for p in pts])
            changed = True
    if changed:
        fpk_path.write_bytes(fpk.replace(raw_fpk, {'hair_high.fmdl': bytes(hm.data)}))
        print(f'180-deg back hair silhouette aligned ({dy_m * 1000:+.1f} mm)', flush=True)


def fit_hair_shape(out, photo_hair, fit, P):
    """The hair's outline matched to the photo's (hairfit.py: fringe line, top, temples) and baked into the
    built hair_high.fmdl, before and apart from the user's hair sliders (post_hair)."""
    import hairfit
    import portrait
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    tex_of = lambda m: m['textures'].get('Base_Tex_SRGB', '')  # noqa: E731
    skin = np.array([v for fm in (face, hair_m) for m in fm.meshes if m['material'].startswith('fox_skin_mat')
                     and not hairshape.skin_hair(m['material'], tex_of(m)) for v in fm.positions(m)])
    head = hairshape.head_params(skin)
    keep = {}  # per hair_high mesh: 3D moustache / beard vertices, which the hair sliders never move
    for m in hair_m.meshes:
        if m['material'].startswith('fox_hair'):
            f = np.array(hair_m.faces(m))
            kind_t = hair.beard_faces(np.array(hair_m.positions(m)), f, skin, P)
            if kind_t.any():
                k = np.zeros(len(hair_m.positions(m)), bool)
                k[f[kind_t > 0].ravel()] = True
                keep[m['index']] = k
    parts = portrait.load_scene(out)
    cards = {i for i, p in enumerate(parts) if p['fmdl'] == 'hair_high.fmdl' and hairshape.is_hair(p['material'], p['tex_name'])}
    beard_keep = {i: keep[parts[i]['index']] for i in cards if parts[i]['index'] in keep}
    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    sl, log = hairfit.fit(parts, cards, head, fit['lm_photo'], M, toward, photo_hair, beard_keep)
    for line in log:
        print(line)
    # chasing a much bigger photo outline pulled a short cut's strand tips off with the roots held: spikes. No card
    # edge may grow more than STRETCH; the sliders are scaled down until none does
    for _ in range(8):
        if not sl or _stretch(hair_m, sl, head, keep) <= STRETCH:
            break
        sl = {k: round(v * 0.7, 1) for k, v in sl.items() if abs(v * 0.7) >= 0.5}
        print('hair fit eased (strands stretched):', sl)
    if not sl:
        return
    for m in hair_m.meshes:
        pts = np.array(hair_m.positions(m))
        d = hairshape.displacement(pts, m['material'], sl, head, tex_of(m))
        d[keep.get(m['index'], np.zeros(len(pts), bool))] = 0
        if d.any():
            hair_m.set_positions(m, [tuple(q) for q in pts + d])
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    print('hair shape fitted to the photo', sl)


def sculpt_hair(hair_m, out_root, player_id):
    """The GUI's hand sculpt (viewport.py brush; sculpt_<id>.npz: 'hair_high.fmdl__<mesh index>' -> (N, 3) m) added
    to hair_high's meshes, where the vertex count still matches (another donor's hair: ignored). What went in is
    kept as sculptbuilt_<id>.npz, so the GUI shows only later strokes on top. -> meshes changed."""
    f = Path(out_root) / f'sculpt_{player_id}.npz'
    built = Path(out_root) / f'sculptbuilt_{player_id}.npz'
    if built.exists():
        built.unlink()
    if not f.exists():
        return 0
    used = {}
    with np.load(f) as z:
        for m in hair_m.meshes:
            k = f'hair_high.fmdl__{m["index"]}'
            if k in z.files and not m['material'].startswith('fox_skin'):   # the skin: sculpt_head
                pts = np.array(hair_m.positions(m))
                off = z[k]
                if len(off) == len(pts):
                    hair_m.set_positions(m, [tuple(q) for q in pts + off])
                    used[k] = off
    if used:
        np.savez_compressed(built, **used)
        print(f'hand sculpt on {len(used)} hair meshes')
    return len(used)


def photo_hair_on_top(rgb, lm):
    """Share of hair (vs skin) on the head above the forehead in a front photo: 0.000 on a shaved head (Boaz,
    botak.webp), 0.65-0.68 on a buzz cut or a short fade (nicola, Matheus)."""
    import hairmatch
    lm = np.asarray(lm, float)
    hair = hairmatch.segment_hair(rgb) > 0.5
    skin = hairmatch.segment(rgb, 3) > 0.4
    eye = float(np.linalg.norm(lm[33, :2] - lm[263, :2]))
    rows = slice(0, max(1, int(float(np.mean(lm[[105, 334], 1])) - 0.45 * eye)))
    x0, x1 = sorted((int(lm[234, 0]), int(lm[454, 0])))
    h, s = int(hair[rows, x0:x1].sum()), int(skin[rows, x0:x1].sum())
    return h / max(h + s, 1)


def clean_bald_scalp(tex, nrm, verts, uvs, tris, P, cover=None):
    """A shaved head's scalp and back of the head as clean skin: where the front photo does not paint, the colour and
    the normal map keep their broad shading (blur 1/80 of the texture) and get the photo's own forehead skin detail
    on top, tiled; brows, ears, the face and what the photo painted stay. The hair transplant carries the donor's
    painted buzz stubble over (Boaz got donor 59560's as dark speckles on a bald head), and in AI Hybrid 3D the
    donor's scalp paint and the undercoat did the same. Blurring alone left a plastic scalp with a hard edge where
    the photo's pored forehead met it. cover: the photo's paint weight per texel (texproj.project). Texels the face
    mesh does not use are hair_high's back-of-head piece (hair.hair_zone). -> (tex, nrm)."""
    import beard
    size = tex.shape[0]
    ys, xs, pos = beard.texel_positions(verts, uvs, tris, size)
    brow_y = float(np.nanmean(P[[105, 334], 1]))
    ear_y, ear_z = float(np.nanmean(P[[EAR_L, EAR_R], 1])), float(np.nanmin(P[[EAR_L, EAR_R], 2]))
    cx = float(np.nanmean(P[[EAR_L, EAR_R], 0]))
    ear = ((pos[:, 1] > ear_y - 0.045) & (pos[:, 1] < ear_y + 0.035) & (pos[:, 2] > ear_z - 0.065)
           & (np.abs(pos[:, 0] - cx) > 0.06))
    scalp = ((pos[:, 1] > brow_y + 0.03) | ((pos[:, 2] < ear_z - 0.035) & (pos[:, 1] > ear_y - 0.07))) & ~ear
    zone = np.ones((size, size), np.float32)   # unused by the face mesh: the back-of-head piece
    zone[ys, xs] = scalp.astype(np.float32)
    if cover is not None:   # what the photo painted is the player's own scalp: kept
        zone *= 1.0 - np.clip((cv2.resize(cover.astype(np.float32), (size, size)) - 0.3) / 0.4, 0.0, 1.0)
    pad = max(size // 16, 16)

    def wrap_blur(a, sigma):   # u = 0 meets u = 1 horizontally; vertically replicate (never wrap crown to neck!)
        p = cv2.copyMakeBorder(a, 0, 0, pad, pad, cv2.BORDER_WRAP)
        p = cv2.copyMakeBorder(p, pad, pad, 0, 0, cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(p, (0, 0), sigma)[pad:-pad, pad:-pad]
    zone = np.clip(wrap_blur(zone, size / 90), 0, 1)
    # the photo's skin detail: a patch of the middle forehead, 1-3.5 cm above the brows
    fh = (pos[:, 1] > brow_y + 0.01) & (pos[:, 1] < brow_y + 0.035) & (np.abs(pos[:, 0] - cx) < 0.035)
    box = (ys[fh].min(), ys[fh].max() + 1, xs[fh].min(), xs[fh].max() + 1) if fh.sum() > 400 else None

    def clean(img, is_nrm=False):
        from texedit import push_pull
        a = img[..., :3].astype(np.float32)
        n = a.shape[0]
        # Fill Konami's unused black crown UV gutter wedge at top-center (u~0.5, v<0.22) before blurring so
        # mipmaps & crown seam vertices NEVER bleed a dark black dot onto the top-back of a bald skull (Boaz)!
        top_band = np.zeros((n, n), bool)
        top_band[:int(0.24 * n), :] = True
        black_gutter = top_band & (a.max(axis=2) < 22.0)
        if int(black_gutter.sum()) > 16:
            black_gutter = cv2.dilate(black_gutter.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            valid = (~black_gutter).astype(np.float32)
            a_pad = cv2.copyMakeBorder(a, 0, 0, pad, pad, cv2.BORDER_WRAP)
            v_pad = cv2.copyMakeBorder(valid, 0, 0, pad, pad, cv2.BORDER_WRAP)
            a_fill = push_pull(a_pad, v_pad)[:, pad:-pad]
            a[black_gutter] = a_fill[black_gutter]
        z = cv2.resize(zone, (n, n))[..., None]
        low = wrap_blur(a, n / 80)
        if box is not None:
            k = n / size
            y0, y1, x0, x1 = (int(v * k) for v in box)
            # pores only (finer than ~2.5 texels at 1024), clipped: the forehead's creases tiled over the scalp
            # read as wrinkles on the back of the head
            hf = np.clip(cv2.GaussianBlur(a, (0, 0), 0.6) - cv2.GaussianBlur(a, (0, 0), max(n / 400, 1.0)), -8, 8)[y0:y1, x0:x1]
            tile = np.vstack([np.hstack([hf, hf[:, ::-1]]), np.hstack([hf[::-1], hf[::-1, ::-1]])])
            reps = (n // tile.shape[0] + 1, n // tile.shape[1] + 1, 1)
            low = low + np.tile(tile, reps)[:n, :n]
        out = img.copy()
        out[..., :3] = np.clip(a * (1 - z) + low * z + 0.5, 0, 255).astype(np.uint8)
        if int(black_gutter.sum()) > 16:
            out[black_gutter, :3] = np.clip(low[black_gutter] + 0.5, 0, 255).astype(np.uint8)
        return out
    tex = clean(tex, is_nrm=False)
    nrm = clean(nrm, is_nrm=True) if nrm is not None else None
    print('bald photo: scalp stubble replaced by the forehead skin detail', flush=True)
    return tex, nrm


def weld_skin_normals(out, tol=0.0005):
    """One normal per point where skin meshes meet (face_high's fox_skin_mat pieces and hair_high's, which holds
    the back of the head and neck): each mesh's normals were reshaped on their own after the head was fitted, so
    at the seam they parted by up to 21 degrees and the light broke along a line behind the ears, in game too
    (Julian 30899: median 6.7, max 21.3 degrees; the Konami donor's own seam 1.7 / 8.3). Points closer than tol m
    on different meshes get the mean of their unit normals. -> points welded."""
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    fms = {n: Fmdl(files[n]) for n in ('face_high.fmdl', 'hair_high.fmdl') if n in files}
    recs = [(n, m) for n, fm in fms.items() for m in fm.meshes if m['material'].startswith('fox_skin_mat') and m.get('nrm')]
    if len(recs) < 2:
        return 0
    pos = [np.array(fms[n].positions(m), float) for n, m in recs]
    nrm = [np.array(fms[n].normals(m), float) for n, m in recs]
    unit = np.vstack([v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) for v in nrm])
    _, grp = np.unique(np.round(np.vstack(pos) / tol).astype(np.int64), axis=0, return_inverse=True)
    grp = grp.ravel()
    multi = np.bincount(grp) > 1   # coincident points, on two meshes or split on one (a UV seam)
    sums = np.zeros((grp.max() + 1, 3))
    np.add.at(sums, grp, unit)
    mean = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-9)
    sel = multi[grp]
    if not sel.any():
        return 0
    unit[sel] = mean[grp[sel]]
    at = 0
    for (n, m), p in zip(recs, pos):
        fms[n].set_normals(m, [tuple(v) for v in unit[at:at + len(p)]])
        at += len(p)
    fpk_path.write_bytes(fpk.replace(raw, {n: bytes(fm.data) for n, fm in fms.items()}))
    print(f'skin seam normals welded ({int(sel.sum())} points)', flush=True)
    return int(sel.sum())


def sculpt_head(out, out_root, player_id):
    """The GUI's head sculpt (viewport.py, target 'head': offsets of the skin meshes of face_high / hair_high in
    sculpt_<id>.npz) on the finished build: the skin moves by them, everything else on it (eyelashes, eye layers, own
    eyeballs, head shell, hair, beard) by the offset of its nearest skin point, the game's eyeballs (face_diff.bin)
    by their eyeOcclusion layer's mean. What went in is added to sculptbuilt_<id>.npz. -> skin meshes changed."""
    f = Path(out_root) / f'sculpt_{player_id}.npz'
    if not f.exists():
        return 0
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    fms = {n: Fmdl(files[n]) for n in ('face_high.fmdl', 'hair_high.fmdl') if n in files}
    skin_pts, skin_off, used = [], [], {}
    with np.load(f) as z:
        for n, fm in fms.items():
            for m in fm.meshes:
                k = f'{n}__{m["index"]}'
                if m['material'].startswith('fox_skin') and k in z.files:
                    pts = np.array(fm.positions(m))
                    if len(z[k]) == len(pts) and np.abs(z[k]).max() > 1e-7:
                        used[k] = z[k]
                        skin_pts.append(pts)
                        skin_off.append(z[k])
    if not used:
        return 0
    S, D = np.vstack(skin_pts).astype(np.float32), np.vstack(skin_off).astype(np.float32)
    ss = (S ** 2).sum(1)
    eyes = []
    for n, fm in fms.items():
        for m in fm.meshes:
            pts = np.array(fm.positions(m))
            k = f'{n}__{m["index"]}'
            if k in used:
                off = used[k]
            else:
                idx = np.empty(len(pts), np.int64)
                for a in range(0, len(pts), 2048):
                    c = pts[a:a + 2048].astype(np.float32)
                    idx[a:a + 2048] = ((c ** 2).sum(1)[:, None] + ss[None] - 2 * c @ S.T).argmin(1)
                off = D[idx]
                if m['material'].startswith('fox_eyeOcclusion'):
                    eyes.append((pts, off))
            if np.abs(off).max() > 1e-7:
                fm.set_positions(m, [tuple(q) for q in pts + off])
    new = {n: bytes(fm.data) for n, fm in fms.items()}
    if 'face_diff.bin' in files and eyes:
        P = np.vstack([p for p, _ in eyes])
        O = np.vstack([o for _, o in eyes])
        side = P[:, 0] < 0
        if side.any() and (~side).any():
            new['face_diff.bin'] = facediff.move_eyes(files['face_diff.bin'], O[side].mean(0), O[~side].mean(0))
    fpk_path.write_bytes(fpk.replace(raw, new))
    built = Path(out_root) / f'sculptbuilt_{player_id}.npz'
    prev = dict(np.load(built)) if built.exists() else {}
    np.savez_compressed(built, **{**prev, **used})
    print(f'head sculpt on {len(used)} skin meshes')
    return len(used)


def post_hair(out, sliders, tex_opts, out_root, player_id, P=None, force_plain_hair=False):
    """Hair sliders on the built folder: reshape the hair meshes of hair_high.fmdl (hairshape.py)
    and recolor the strand textures. The unrecolored strand textures are kept as
    hairraw_<id>_<name>.png so the GUI viewport can preview colors live."""
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    tex_of = lambda m: m['textures'].get('Base_Tex_SRGB', '')
    skin = np.array([v for fm in (face, hair_m) for m in fm.meshes if m['material'].startswith('fox_skin_mat')
                     and not hairshape.skin_hair(m['material'], tex_of(m))
                     for v in fm.positions(m)])
    dropped = 0
    o = texproj.options(tex_opts)
    sb3, sm3 = int(o.get('show_beard_3d', -1)), int(o.get('show_moustache_3d', -1))
    # 3D beard / moustache cards: explicit show_beard_3d / show_moustache_3d switches override even auto-grafted
    # beard_* cards so the user can turn 3D beard and 3D moustache ON/OFF independently in Tab 03!
    beard = {}
    has_3d_b = has_3d_m = False
    if P is not None:
        for m in hair_m.meshes:
            if not (m['material'].startswith('fox_hair') or 'beard' in tex_of(m).lower()):
                continue
            f = np.array(hair_m.faces(m))
            pts = np.array(hair_m.positions(m))
            kind_t = hair.beard_faces(pts, f, skin, P)
            if not kind_t.any():
                continue
            is_grafted = Path(tex_of(m)).name.startswith('beard_')
            keep_b = (sb3 == 1) or (sb3 == -1 and (bool(o['donor_beard']) or is_grafted))
            keep_m = (sm3 == 1) or (sm3 == -1 and (bool(o['donor_moustache']) or is_grafted))
            gone = [k for k, keep in ((hair.BEARD, keep_b), (hair.MOUSTACHE, keep_m)) if not keep]
            kind_v = np.zeros(len(pts), np.uint8)
            np.maximum.at(kind_v, f.ravel(), np.repeat(kind_t, 3))
            beard[m['index']] = hairshape.beard_data(pts, kind_v, skin)
            drop = np.isin(kind_t, gone)
            if drop.any():
                f[drop] = f[drop][:, :1]  # degenerate (a, a, a): not drawn, buffers keep their size
                hair_m.set_faces(m, f)
                dropped += int(drop.sum())
            kept_t = kind_t[~drop]
            if (kept_t == hair.BEARD).any():
                has_3d_b = True
            if (kept_t == hair.MOUSTACHE).any():
                has_3d_m = True
        if dropped:
            print('3D beard / moustache triangles removed', dropped)
    keys = {k: v for k, v in (sliders or {}).items() if k in hairshape.ALL and v}
    if keys:
        p = hairshape.head_params(skin)
        for m in hair_m.meshes:
            pts = np.array(hair_m.positions(m))
            d = hairshape.displacement(pts, m['material'], keys, p, tex_of(m), beard.get(m['index']))
            if d.any():
                hair_m.set_positions(m, [tuple(q) for q in pts + d])
        print('hair shape', keys)
    sculpted = sculpt_hair(hair_m, out_root, player_id)
    texdir = Path(out) / 'sourceimages' / '#windx11'
    split = split_atlas(hair_m, beard, Fmdl(files['face_high.fmdl']), texdir) if beard else set()
    colored = any(texproj.part_opts(texproj.options(tex_opts), 'beard3d').values())
    moved, hair_m = beard_cards_plain(hair_m, beard) if beard and colored else (0, hair_m)
    o_tx0 = texproj.options(tex_opts)
    hair_colored = (bool(force_plain_hair)
                    or any(texproj.part_opts(o_tx0, 'hair').values())
                    or bool(o_tx0.get('hair_ombre_amount')))
    hair_edited = set()
    for m in hair_m.meshes:
        if m['material'].startswith('fox_hair_transfer'):
            sn = Path(m['textures'].get('Base_Tex_SRGB', '')).stem
            if sn and texproj.strand_part(sn) == 'hair':
                lp = texedit.hair_layer_path(out_root, player_id, sn)
                if lp.exists():
                    hair_edited.add(sn)
    moved_h = 0
    if hair_colored or hair_edited:
        moved_h, hair_m = hair_cards_plain(hair_m, beard, only_stems=None if hair_colored else hair_edited)
    if keys or dropped or split or moved or moved_h or sculpted:
        fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
    names = {Path(m['textures'].get('Base_Tex_SRGB', '')).stem for m in hair_m.meshes
             if hairshape.is_hair(m['material'], tex_of(m))} - {'', 'face_bsm_alp'}
    for f in Path(out_root).glob(f'hairraw_{player_id}_*.png'):  # an earlier donor's strands
        if f.stem[len(f'hairraw_{player_id}_'):] not in names or not (texdir / f'{f.stem[len(f"hairraw_{player_id}_"):]}.ftex').exists():
            f.unlink()
    for name in sorted(names):
        part = texproj.strand_part(name)
        o_tx = texproj.options(tex_opts)
        recolor = any(texproj.part_opts(o_tx, part).values()) or (part == 'hair' and bool(o_tx.get('hair_ombre_amount')))
        f = texdir / f'{name}.ftex'
        if not f.exists():
            continue
        try:
            img = np.asarray(ftex.to_image(f.read_bytes()).convert('RGBA'))
        except ValueError as e:  # undecodable format: leave as is
            print(f'hair texture {name} skipped: {e}')
            continue
        if name in split:  # left: hair, right: the 3D moustache / beard's own copy
            img = np.hstack([img, img])
            recolor = recolor or any(texproj.part_opts(texproj.options(tex_opts), 'beard3d').values())
        Image.fromarray(img).save(Path(out_root) / f'hairraw_{player_id}_{name}.png', compress_level=1)
        layer = texedit.load_layer(texedit.hair_layer_path(out_root, player_id, name), img)  # same donor only
        edited = layer is not None and layer['mask'].any()  # tab 04 edits, on top of the hair colors
        if recolor or edited or name in split:
            f.write_bytes(ftex.write_like(f.read_bytes(), Image.fromarray(
                texedit.final_hair(img, layer, tex_opts, name, name in split)), convert=True, size=img.shape[1::-1]))
            print('hair texture', name, '(edited)' if edited else '', '(color)' if recolor else '',
                  '(split for moustache / beard)' if name in split else '')
    return {**pack_beard(beard, hair_m), 'beard_split': np.array(sorted(split), dtype='U64'),
            'has_3d_beard': np.int32(1 if has_3d_b else 0), 'has_3d_moustache': np.int32(1 if has_3d_m else 0)}


def beard_cards_plain(hair_m, beard):
    """Kept moustache / beard cards on a hair-transfer material get the plain strand material of the same
    atlas: the transfer shader colors a card from the face texture under its root (Base_Tex_2, UV1), so a
    colored beard came out skin-colored in game while the preview showed the beard color. Only meshes that
    are all moustache / beard (hairline fuzz stays a transfer card). No plain material of that atlas (a
    beard base's own atlas, a hair base with transfer cards only): a plain one is made for them
    (fmdl.plain_hair_material). -> (meshes changed, hair_m)."""
    plain = {m['textures'].get('Base_Tex_SRGB'): m['mat_id'] for m in hair_m.meshes
             if m['material'].startswith('fox_hair_mat')}
    n, make = 0, []
    for m in hair_m.meshes:
        if not m['material'].startswith('fox_hair_transfer') or m['index'] not in beard:
            continue
        f = np.array(hair_m.faces(m))
        f = f[~((f[:, 0] == f[:, 1]) & (f[:, 1] == f[:, 2]))]
        k = beard[m['index']][0][f].max(1) if len(f) else np.zeros(0)
        mat = plain.get(m['textures'].get('Base_Tex_SRGB'))
        if not (len(k) and (k > 0).all()):
            continue
        if mat is not None:
            hair_m.set_material(m, mat)
        else:
            make.append(m['index'])
        n += 1
    if make:
        from fmdl import plain_hair_material
        hair_m = Fmdl(plain_hair_material(bytes(hair_m.data), make))
    if n:
        print('moustache / beard cards drawn with the strand material (their own color, not the skin under them):', n)
    return n, hair_m


def hair_cards_plain(hair_m, beard=None, only_stems=None):
    """Non-beard hair cards on `fox_hair_transfer*` get the plain strand material (`fox_hair_mat`) of the same
    atlas whenever the hair texture is recolored / bleached / ombre-baked / edited: in PES 2021 Fox Engine the
    transfer shader colors cards from `face_bsm_alp` (`Base_Tex_2_SRGB`, UV1) instead of `hair_parts_bsm_alp`,
    so un-bleached 2D scalp patches collide with recolored 3D hair cards in game while the preview looks clean.
    -> (meshes changed, hair_m)."""
    plain = {m['textures'].get('Base_Tex_SRGB'): m['mat_id'] for m in hair_m.meshes
             if m['material'].startswith('fox_hair_mat')}
    beard = beard or {}
    n, make = 0, []
    for m in hair_m.meshes:
        if not m['material'].startswith('fox_hair_transfer'):
            continue
        tex_s = m['textures'].get('Base_Tex_SRGB', '')
        stem = Path(tex_s).stem
        if not stem or texproj.strand_part(stem) != 'hair':
            continue
        if only_stems is not None and stem not in only_stems:
            continue
        if m['index'] in beard:
            f = np.array(hair_m.faces(m))
            f = f[~((f[:, 0] == f[:, 1]) & (f[:, 1] == f[:, 2]))]
            k = beard[m['index']][0][f].max(1) if len(f) else np.zeros(0)
            if len(k) and (k > 0).all():
                continue
        mat = plain.get(tex_s)
        if mat is not None:
            hair_m.set_material(m, mat)
        else:
            make.append(m['index'])
        n += 1
    if make:
        from fmdl import plain_hair_material
        hair_m = Fmdl(plain_hair_material(bytes(hair_m.data), make))
    if n:
        print('hair transfer cards switched to plain strand material (recolored hair keeps its strand color in game):', n)
    return n, hair_m


UV_ROLES_SKIP = ('CubeMap', 'Base_Tex_2')  # cube maps have no UVs; Base_Tex_2 (face_bsm on transfer cards) is UV1


def split_atlas(hair_m, beard, face_fm, texdir):
    """Kept 3D moustache / beard cards that share their strand atlas with the hair get their own copy:
    every texture of that material set is written twice as wide (both halves the original), UV0 of
    the hair halved into the left half, of the moustache / beard into the right half. Then hair
    texture edits and hair colors no longer reach the beard (a sideburn turned green), and the
    beard takes the moustache & beard colors. Only UV0 values change (in place); the textures
    other than the strand atlas (normal, srm, trm) are doubled here, the atlas by the caller.
    -> set of doubled atlas names (Base_Tex_SRGB stems); empty when nothing needs it."""
    stem = lambda t: Path(t).stem  # noqa: E731
    vkind = {i: b[0] for i, b in beard.items()}
    beard_use, hair_use = set(), set()
    for m in hair_m.meshes:
        b = stem(m['textures'].get('Base_Tex_SRGB', ''))
        if not m['material'].startswith('fox_hair') or not m['uv']:
            continue
        f = np.array(hair_m.faces(m))
        f = f[~((f[:, 0] == f[:, 1]) & (f[:, 1] == f[:, 2]))]          # dropped cards are degenerate
        k = vkind.get(m['index'], np.zeros(m['vcount'], np.uint8))[f].max(1)
        if (k > 0).any():
            beard_use.add(b)
        if (k == 0).any():
            hair_use.add(b)
    atlases = {b for b in beard_use & hair_use if b and not b.startswith('face_') and (texdir / f'{b}.ftex').exists()}
    if not atlases:
        return set()
    uv_tex = lambda m: {stem(t) for r, t in m['textures'].items() if not r.startswith(UV_ROLES_SKIP)}  # noqa: E731
    doubled = set()
    for m in hair_m.meshes:
        if stem(m['textures'].get('Base_Tex_SRGB', '')) in atlases:
            doubled |= {t for t in uv_tex(m) if not t.startswith('face_') and (texdir / f'{t}.ftex').exists()}
    users = [m for m in hair_m.meshes if uv_tex(m) & doubled]
    if any(uv_tex(m) & doubled for m in face_fm.meshes) or any(not m['uv'] for m in users):
        print('moustache / beard atlas not split: textures used elsewhere')
        return set()
    uvs = {m['index']: np.array(hair_m.uvs(m)) for m in users}
    if any(((u < -0.01) | (u > 1.01)).any() for u in uvs.values()):  # tiled UVs would break
        print('moustache / beard atlas not split: UVs outside 0..1')
        return set()
    companions = {}
    for t in sorted(doubled - atlases):  # normal / srm / trm maps of the cards: both halves the same
        f = texdir / f'{t}.ftex'
        try:
            img = np.asarray(ftex.to_image(f.read_bytes()).convert('RGBA'))
        except ValueError as e:
            print(f'texture {t} not doubled ({e}): moustache / beard atlas not split')
            return set()
        companions[f] = np.hstack([img, img])
    for f, img in companions.items():
        f.write_bytes(ftex.write_like(f.read_bytes(), Image.fromarray(img), convert=True, size=img.shape[1::-1]))
    for m in users:
        u = np.clip(uvs[m['index']], 0, 1)
        k = vkind.get(m['index'], np.zeros(m['vcount'], np.uint8))
        u[:, 0] = u[:, 0] / 2 + 0.5 * (k > 0)
        hair_m.set_uvs(m, [tuple(map(float, q)) for q in u])
    return atlases


def eye_template(lib):
    """An eye_sclera_bsm.ftex from the library (for a base without one), or None."""
    import json
    f = Path(lib) / 'index.jsonl'
    if not f.exists():
        return None
    for line in f.open(encoding='utf-8'):
        try:
            p = Path(json.loads(line)['path']) / 'sourceimages' / '#windx11' / 'eye_sclera_bsm.ftex'
        except (json.JSONDecodeError, KeyError):
            continue
        if p.exists():
            return p
    return None


def eye_color(out, tex_opts, out_root, player_id, lib, photo_rgb=None, lm_photo=None):
    """Eye color (texproj.recolor_eye) on eye_sclera_bsm.ftex, the eyeball texture the game reads from
    the face folder. When the user hasn't set a manual iris override (`eye_amount==0 and eye_bright==0`),
    auto-samples the player's real iris color from the photo (`texproj.photo_iris_color`) so dark brown/black
    Asian/African eyes and green/blue/hazel European eyes match the photo automatically in-game & in preview.
    The unmodified base texture is still saved as eyeraw_<id>.png for Tab 03 manual overrides."""
    f = Path(out) / 'sourceimages' / '#windx11' / 'eye_sclera_bsm.ftex'
    src = f if f.exists() else eye_template(lib)
    if src is None:
        print('eye color: no eye_sclera_bsm texture in the base or the library')
        return None
    data = src.read_bytes()
    try:
        img = np.asarray(ftex.to_image(data).convert('RGBA'))
    except ValueError as e:
        print(f'eye color skipped: {e}')
        return None
    Image.fromarray(img).save(Path(out_root) / f'eyeraw_{player_id}.png')
    o = texproj.options(tex_opts)
    if o['eye_amount'] or o['eye_bright']:
        f.write_bytes(ftex.write_like(data, Image.fromarray(texproj.recolor_eye(img, o)), convert=True))
        print('eye color', f'#{o["eye_color"]:06x}', o['eye_amount'], '%', '(texture from the library)' if src != f else '')
        return o['eye_color']
    auto_col = texproj.photo_iris_color(photo_rgb, lm_photo)
    if auto_col is not None:
        auto_o = {**o, 'eye_color': auto_col, 'eye_amount': 90, 'eye_bright': 0}
        f.write_bytes(ftex.write_like(data, Image.fromarray(texproj.recolor_eye(img, auto_o)), convert=True))
        print('eye color auto from photo', f'#{auto_col:06x}', '(90%)', '(texture from the library)' if src != f else '')
    return auto_col


def pack_beard(beard, hair_m):
    """beard_data per hair_high mesh -> flat fitcache arrays (beard_off: first vertex of each mesh)."""
    counts = [m['vcount'] for m in hair_m.meshes]
    off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    kind = np.zeros(off[-1], np.uint8)
    out = np.zeros((off[-1], 3), np.float32)
    w = np.zeros(off[-1], np.float32)
    for i, (k, o, ww) in beard.items():
        kind[off[i]:off[i + 1]], out[off[i]:off[i + 1]], w[off[i]:off[i + 1]] = k, o, ww
    return {'beard_kind': kind, 'beard_out': out, 'beard_w': w, 'beard_off': off}


def prep(out_dir, paths):
    """GUI photo intake: split contact sheets into one photo per head (saved in out_dir) and say
    what each photo is (front / turned / profile / back, and how frontal), as one 'PREP_JSON' line."""
    import json
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in paths:
        rgb = landmarks.load_photo(p)
        crops = silhouette.split_sheet(rgb)
        files = [p]
        if len(crops) > 1:
            files = [str(out_dir / f'{Path(p).stem}_{k + 1}.png') for k in range(len(crops))]
            for f, c in zip(files, crops):
                Image.fromarray(c).save(f)
            print(f'{Path(p).name}: {len(crops)} photos in one image, split')
        for f, c in zip(files, crops):
            kind, lm, side = silhouette.classify(c)
            rows.append({'path': str(f), 'source': str(p), 'kind': kind, 'side': side,
                         'off_front': None if lm is None else abs(silhouette.frontal(lm) - 0.5),
                         'warn': silhouette.quality(c, lm) if lm is not None else []})
    print('PREP_JSON ' + json.dumps(rows), flush=True)


def rank_json(photo, player_id, lib='library', top=5):
    """Candidate bases and hair donors for the GUI, printed as one 'RANK_JSON {...}' line."""
    import json
    import hairmatch
    import landmarks
    import library
    rgb = landmarks.load_photo(photo)
    silhouette.check_face(rgb, landmarks.detect(rgb))
    bases = library.rank(lib, rgb, top=top, exclude={player_id}, template_only=True)  # GUI moves a donor's hair by default
    if not bases:  # no base flagged template UV (library not flagged, or own-mesh heads only): any base, own hair
        bases = library.rank(lib, rgb, top=top, exclude={player_id})
    # more hair candidates than bases: tab 02 shows them as a row of pictures to try one by one (fit.py hair); the
    # manual picker lists donors in this order (best first) and recolours a pick to the photo's hair colour
    lm = landmarks.detect(rgb)
    order, _ = hairmatch.rank(lib, rgb, lm, top=300, exclude={player_id})
    col = hairmatch.photo_features(rgb, lm)[2]
    read = hairmatch.type_reading(hairmatch.photo_type(rgb, lm))   # the GUI says so when it is unsure
    import beard3d
    beards = beard3d.rank(lib, closed_mouth(rgb, 1), lm, top=8, exclude={player_id})
    print('RANK_JSON ' + json.dumps({'bases': bases, 'hairs': order[:max(top, 24)], 'hair_read': read,
                                     'hair_order': [h['id'] for h in order], 'beards': beards,
                                     'photo_hair_lab': None if col is None else np.round(col, 1).tolist()}), flush=True)


def run_cli(argv):
    """CLI entry point (also invoked in-process by worker_daemon.py to keep models warm in RAM)."""
    import json
    import hairmatch
    # Reset module-level overrides between in-process jobs so previous runs never leak into the next face!
    hairmatch.HAIR_TYPE = None
    hairmatch.HAIR_LEN = None
    args = list(argv)
    opt = {}
    tex_edit = None
    if '--texedit' in args:  # --texedit <layer npz> from the GUI texture editor (texedit.py)
        i = args.index('--texedit')
        tex_edit = args[i + 1]
        args = args[:i] + args[i + 2:]
    extra = []
    if '--hairtype' in args:  # --hairtype straight|curly: the photo's hair type, when the reading is wrong
        i = args.index('--hairtype')
        hairmatch.HAIR_TYPE = args[i + 1]
        args = args[:i] + args[i + 2:]
    if '--hairlen' in args:  # --hairlen short|medium|long: long hair pulled back / tied looks short from the front
        i = args.index('--hairlen')
        hairmatch.HAIR_LEN = args[i + 1]
        args = args[:i] + args[i + 2:]
    beard_arg = None
    if '--beard' in args:  # --beard <face folder>: the 3D moustache / beard from this base
        i = args.index('--beard')
        beard_arg = args[i + 1]
        args = args[:i] + args[i + 2:]
    while '--extra' in args:  # --extra <photo>, repeatable: 3/4 or side views of the same person
        i = args.index('--extra')
        extra.append(args[i + 1])
        args = args[:i] + args[i + 2:]
    for flag in ('--sliders', '--tex', '--sidepts'):  # <json file>: shape.py keys in mm / texproj.DEFAULTS keys /
        # {side photo file: 3 clicked [x, y]}
        if flag in args:
            i = args.index(flag)
            opt[flag] = json.loads(Path(args[i + 1]).read_text(encoding='utf-8'))
            args = args[:i] + args[i + 2:]
    if args[0] == 'rank':  # fit.py rank <photo> <player id> [library dir]
        rank_json(*args[1:4])
    elif args[0] == 'prep':  # fit.py prep <out dir> <photo>...
        prep(args[1], args[2:])
    elif args[0] == 'hair':  # fit.py hair <out dir> <player id> <hair folder | ""> [library] [--tex f] [--texedit f]
        import pickle
        with open(Path(args[1]) / f'prehair_{args[2]}.pkl', 'rb') as f:   # written by the last full generate
            st = pickle.load(f)
        tex = opt.get('--tex') or {}
        tex = {**st['tex_opts'], **{k: v for k, v in tex.items()
                                    if k in texproj.HAIR + texproj.EYE + texproj.POST + texproj.HAIR_GEN}}
        print('quick hair swap: face of the last generate kept')
        finish_hair_best(st, args[3] or None, args[4] if len(args) > 4 else 'library', tex, tex_edit, args[1],
                         args[2], sliders=opt.get('--sliders'))
        with open(Path(args[1]) / f'prehair_{args[2]}.pkl', 'wb') as f:
            pickle.dump(st, f, protocol=pickle.HIGHEST_PROTOCOL)
    elif args[0] == 'rakit':  # fit.py rakit <out dir> <player id> <cap folder> <side folder> <mode> [library]
        import pickle
        with open(Path(args[1]) / f'prehair_{args[2]}.pkl', 'rb') as f:
            st = pickle.load(f)
        tex = opt.get('--tex') or {}
        tex = {**st['tex_opts'], **{k: v for k, v in tex.items()
                                    if k in texproj.HAIR + texproj.EYE + texproj.POST + texproj.HAIR_GEN}}
        print('manual 2-part hair assembly: face of the last generate kept', flush=True)
        finish_hair_rakit(st, args[3], args[4], args[5], args[6] if len(args) > 6 else 'library',
                          tex, tex_edit, args[1], args[2], sliders=opt.get('--sliders'))
        with open(Path(args[1]) / f'prehair_{args[2]}.pkl', 'wb') as f:
            pickle.dump(st, f, protocol=pickle.HIGHEST_PROTOCOL)
    elif args[0] == 'mirror':  # fit.py mirror <out dir> <player id> <toggle|0|1|2> [library] [--tex f] [--sliders f] [--texedit f]
        import pickle
        with open(Path(args[1]) / f'prehair_{args[2]}.pkl', 'rb') as f:
            st = pickle.load(f)
        tex = opt.get('--tex') or {}
        tex = {**st['tex_opts'], **{k: v for k, v in tex.items()
                                    if k in texproj.HAIR + texproj.EYE + texproj.POST + texproj.HAIR_GEN}}
        print('mirroring active hair: face of the last generate kept', flush=True)
        mirror_current_hair(st, args[1], args[2], args[3], args[4] if len(args) > 4 else 'library',
                            tex, tex_edit, sliders=opt.get('--sliders'))
        with open(Path(args[1]) / f'prehair_{args[2]}.pkl', 'wb') as f:
            pickle.dump(st, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        main(*args[:6], sliders=opt.get('--sliders'), tex_opts=opt.get('--tex'), tex_edit=tex_edit, extra=extra,
             beard_dir=beard_arg, side_points=opt.get('--sidepts'))
    sys.stdout.flush()


if __name__ == '__main__':
    run_cli(sys.argv[1:])
