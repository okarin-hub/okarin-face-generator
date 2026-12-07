"""Project the photo onto the face texture (face_bsm_alp) of the reshaped mesh.

Each texel is mapped (UV bake) to its spot on the deformed mesh, pushed through an affine
camera fitted from the landmark correspondences, and colored from the photo. The photo only
replaces the base where the surface faces the camera and lies inside the face oval; its skin
tone is pulled toward the base so the face blends into the untouched neck, ears and scalp.

Tunable through `opts` (GUI tab Tekstur, CLI fit.py --tex): see DEFAULTS. adjust() is the
whole-skin color correction applied after projection; viewport.py mirrors it in its shader.
"""
import functools
import cv2
import numpy as np
import raster

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
BROWS, CHIN = (105, 334), 152
DEFAULTS = {
    'skin_match': 75,   # %, pull projected photo skin tone to the PES-calibrated base (neutralizes studio glare / pale flash)
    'delight': 25,      # %, flatten the photo's low-frequency lighting (gentle: keeps natural 3D depth without blotches)
    'delight3d': 0,     # %, take out the shading the face's own 3D shape casts in the photo's light (delight_sh); off
                        # by default: better on the known-light audit, but on real photos (QC) blotches by the mouth and
                        # a lighter, oranger skin than 0.1.7 (Pablo Oliviera, 116934015) - a slider for one-sided light
    'base_color': 5,    # %, gentle large-scale continuity from base (low: preserves authentic photo features & avoids base blotch bleed)
    'feather': 5,       # seam softness, % of brow-to-chin height (wide gentle blend at cheeks/temples)
    'shrink': 6,        # face-oval erosion, % of brow-to-chin height (stays clear of rim shadows & edge stretch)
    'forehead': 40,     # upper limit of the forehead above the brows, % of brow-to-chin height (hair is cut by segmentation)
    'side_limit': 18,   # photo fades out where the surface turns this far from the camera (cos x100)
    'seam': 100,        # %, seam blending: boundary color carried inward + multi-band blend (0 = plain feather)
    'photo_beard': 0,   # %, the photo's own moustache / beard / stubble taken off (beard.remove on the result)
    'beard_fill': 100,  # %, a beard / moustache seen in the photo painted on the whole beard zone (beard.paint)
    'beard_force': 0,   # 1 = paint a beard even when the photo shows none
    'beard_preset': 1,  # 1 = a bearded photo gets the closest library beard (beard.pick_preset) on top
    'show_beard_2d': -1,      # -1 = auto from photo, 1 = force on, 0 = off (remove painted beard only)
    'show_moustache_2d': -1,  # -1 = auto from photo, 1 = force on, 0 = off (remove painted moustache only)
    'show_beard_3d': -1,      # -1 = auto, 1 = force keep 3D beard cards, 0 = force remove all 3D beard cards
    'show_moustache_3d': -1,  # -1 = auto, 1 = force keep 3D moustache cards, 0 = force remove all 3D moustache cards
    'photo_neck': 0,    # %, how far down the main photo paints the neck (neck tattoos); 0 = upper neck only
    'donor_beard': 0,   # 1 = keep the 3D beard cards of the hair donor / base (fit.post_hair)
    'donor_moustache': 0,  # 1 = keep its 3D moustache cards
    'close_mouth': 1,   # 1 = an open mouth in the photos (smile with teeth) is closed first (mouth.py)
    'ai_depth': 1,      # 1 = face depth (nose, brows, chin) read from the front photo by the depth model (depthface.py)
    'side_shape': 1,    # 1 = 90-degree side photos' outline shapes the profile too (Huber + Schur-complement camera)
    'ear_shape': 0,     # 1 = the ears' shape from the front photo (ears.py; off: an earring can be read as the lobe)
    'face_model': 1,    # 1 = face shape from the FLAME head model fitted to the photos (flame.py; v2 phase 3b;
                        # dense face error 1.44 vs 1.62 mm front only, 1.67 vs 1.82 front + pitched side)
    'brightness': 0, 'contrast': 0, 'saturation': 0, 'warmth': 0,  # whole-skin color, see adjust()
    'aging': 0,         # %, anatomical facial aging & wrinkles (albedo + 3D face_nrm relief, aging.py)
    'ear_clean': 0,     # 1 = the base's small dark spots on and round the ears filled (clean_ears)
}
POST = ('brightness', 'contrast', 'saturation', 'warmth', 'aging', 'ear_clean')
# hair colors, one set each: hair = 3D strands, scalp = hair painted on face_bsm_alp, brow = brows,
# beard = moustache / beard painted on the face texture; beard3d = 3D moustache / beard cards (a texture of their own:
# strand_part, or the right half of a split atlas) - one set coloured both and the user could not tell them apart
PARTS = ('hair', 'scalp', 'brow', 'beard', 'beard3d')
# dye: a colour of choice (0xRRGGBB) and how much of it (%): the sliders above only scale the strands' own colour,
# so dark hair stayed dark (+100 brightness on near-black gave maroon, not red)
COLOR = ('bright', 'sat', 'hue', 'contrast', 'grey', 'dye', 'dye_amount')
HAIR = tuple(f'{p}_{k}' for p in PARTS for k in COLOR)
STRAND = tuple(f'hair_{k}' for k in COLOR)  # baked into the strand textures at build time
DEFAULTS.update({k: 0 for k in HAIR})
BEARD_TEX = ('beard', 'barba', 'bigote', 'moustache', 'mustache')
# eye color (eye_sclera_bsm.ftex, the game-drawn eyeballs): tint the iris (default textures have a grey
# one, so a hue shift would do nothing); eye_color = 0xRRGGBB, eye_amount %, eye_bright %
DEFAULTS.update({'eye_color': 0x6B4423, 'eye_amount': 0, 'eye_bright': 0, 'own_eyes': 0})
DEFAULTS['hair_gen'] = 0   # 1 = the hair's cards planted again from the photo (hairgen.py)
DEFAULTS['hair_gen_dir'] = 0   # its comb direction (hairgen.DIRS)
DEFAULTS['hair_color_user'] = 0  # 1 = user explicitly edited hair/scalp dye/color in Tab 03 (Option B preserves it!)
DEFAULTS['hair_fade'] = 0   # 0 = Auto (from photo), 1 = Off, 2 = Low Taper, 3 = Mid Taper, 4 = High Taper Fade
DEFAULTS['hair_multi_view'] = 0  # 1 = opt-in 3D side/back 180-deg hair silhouette sculpting (OFF default; for long/mullet)
DEFAULTS['hair_ombre_color'] = 0xD8A85A  # Two-Tone / Ombre tip color (0xRRGGBB)
DEFAULTS['hair_ombre_amount'] = 0        # Two-Tone / Ombre tip strength (0..100%)
DEFAULTS['hair_ombre_split'] = 50        # Two-Tone / Ombre root->tip transition point (20..80%)
OMBRE = ('hair_ombre_color', 'hair_ombre_amount', 'hair_ombre_split')
DEFAULTS['hair_rb'] = 1   # 1 (default) = AI Hybrid 3D v2 auto-rakit: builds diverse top candidates, scores with
#                           multi-signal judge, assembles 2/3-part when clearly better (>+0.012), & shapes to photo
DEFAULTS['hair_mirror'] = 0  # 0 = Auto (follow photo), 1 = Force unmirrored donor, 2 = Force horizontal mirror (L<->R)
HAIR_GEN = ('hair_gen', 'hair_gen_dir', 'hair_color_user', 'hair_fade', 'hair_multi_view', 'hair_rb', 'hair_mirror')   # hair step options: changing them needs no full generate
EYE = ('eye_color', 'eye_amount', 'eye_bright', 'own_eyes')   # own_eyes: owneye.py


def iris_mask(rgb):
    """(H, W) 0..1 iris of an eye_sclera_bsm texture (iris centred; sizes differ between files): from the
    radial brightness profile - the pupil is the dark middle, the iris the darker ring around it,
    ending where the profile climbs halfway to the white of the eye."""
    h, w = rgb.shape[:2]
    L = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - (w - 1) / 2) / w, (yy - (h - 1) / 2) / h)       # 0 centre, 0.5 edge midpoints
    bins = np.minimum((r * 200).astype(int), 99)
    prof = np.bincount(bins.ravel(), L.ravel(), 100) / np.maximum(np.bincount(bins.ravel(), minlength=100), 1)
    rr = np.arange(100) / 200
    iris_l = np.median(prof[(rr > 0.08) & (rr < 0.17)])
    white = prof[(rr > 0.28) & (rr < 0.40)].max()
    dark = np.nonzero(prof[:40] < 0.5 * iris_l)[0]
    pupil = (dark.max() + 1) / 200 if len(dark) else 0.0
    out = np.nonzero((rr > max(pupil, 0.1)) & (prof > (iris_l + white) / 2))[0]
    edge = out[0] / 200 if len(out) else 0.25
    soft = 3.0 / w                                               # the iris fades into the white like the original
    m = np.clip((edge - r) / soft + 0.5, 0, 1) * np.clip((r - pupil) / soft - 0.5, 0, 1)
    return m.astype(np.float32)


def recolor_eye(rgba, opts):
    """Iris tinted to eye_color (its light / dark detail kept), eye_amount % of the way, brightness
    eye_bright %; pupil and the white of the eye unchanged."""
    o = options(opts)
    if not (o['eye_amount'] or o['eye_bright']):
        return rgba
    c = rgba[:, :, :3].astype(np.float32) / 255
    m = iris_mask(rgba[:, :, :3])
    luma = c @ np.array([0.299, 0.587, 0.114], np.float32)
    mean = max(float((luma * m).sum() / max(m.sum(), 1)), 1e-3)
    col = np.array([(o['eye_color'] >> 16) & 255, (o['eye_color'] >> 8) & 255, o['eye_color'] & 255], np.float32) / 255
    tint = col * (luma / mean)[..., None]
    a = c + (tint - c) * (o['eye_amount'] / 100)
    a = a * (1 + o['eye_bright'] / 100)
    out = rgba.copy()
    out[:, :, :3] = np.clip((c + (a - c) * m[..., None]) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def photo_iris_color(rgb, lm):
    """Sample natural iris color (0xRRGGBB) directly from the photo's eye openings so Indonesian/Asian/African
    players automatically get their authentic deep dark-brown/black irises instead of pale base eyes, while
    green/blue/hazel European eyes keep their true photo iris color. Returns None if eyes are too tiny/blurry."""
    if rgb is None or lm is None:
        return None
    import facediff
    h, w = rgb.shape[:2]
    samples = []
    for contour in facediff.EYE_CONTOURS:
        pts = lm[contour, :2]
        if np.isnan(pts).any():
            continue
        x0 = max(0, int(np.floor(pts[:, 0].min())))
        y0 = max(0, int(np.floor(pts[:, 1].min())))
        x1 = min(w, int(np.ceil(pts[:, 0].max())) + 1)
        y1 = min(h, int(np.ceil(pts[:, 1].max())) + 1)
        if x1 - x0 < 5 or y1 - y0 < 3:
            continue
        sub = rgb[y0:y1, x0:x1]
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(pts - [x0, y0]).astype(np.int32)], 1)
        if int(m.sum()) > 28:
            m = cv2.erode(m, np.ones((3, 3), np.uint8))
        # Restrict to central 56% horizontally where the iris sits (excludes far white sclera corners!)
        eye_w = float(pts[:, 0].max() - pts[:, 0].min())
        cx_l = float(pts[:, 0].mean()) - x0
        xx = np.arange(x1 - x0, dtype=np.float32)
        m_mid = m & (np.abs(xx - cx_l)[None, :] <= max(2.0, 0.28 * eye_w))
        px = sub[m_mid > 0] if int(m_mid.sum()) >= 8 else sub[m > 0]
        if len(px) < 6:
            continue
        lum = px.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        # Exclude bright white sclera & specular catchlights AND jet-black central pupil
        p12, p50, p90 = np.percentile(lum, [12, 50, 90])
        hi_lim = min(float(p50), float(p90) - 35.0) if (p90 - p12) > 55.0 else float(p50)
        sel = px[(lum >= float(p12)) & (lum <= max(hi_lim, float(p12) + 4.0))]
        if len(sel) < 3:
            sel = px[(lum >= float(p12)) & (lum <= max(float(p50), float(p12) + 1.0))]
        if len(sel):
            samples.append(sel)
    if not samples:
        return None
    med = np.median(np.vstack(samples).astype(np.float32), axis=0)
    lum_m = float(med @ np.array([0.299, 0.587, 0.114], np.float32))
    # Clamp into natural in-game PES albedo iris brightness [22..118] (prevents pitch-black 0 or washed-out white)
    if lum_m < 22.0:
        scale = 22.0 / max(lum_m, 4.0)
        med = np.clip(med * scale, 14.0, 42.0)
    elif lum_m > 118.0:
        med = med * (118.0 / lum_m)
    r, g, b = (int(np.clip(round(v), 12, 165)) for v in med)
    return (r << 16) | (g << 8) | b


def part_opts(o, part):
    """One part's color set under the hair_* names hair_color reads."""
    return {f'hair_{k}': o.get(f'{part}_{k}', 0) for k in COLOR}


def strand_part(tex_name):
    """Color set of a hair strand texture: 'beard3d' for a beard's own texture, else 'hair'."""
    return 'beard3d' if any(w in str(tex_name).lower() for w in BEARD_TEX) else 'hair'


def hair_color(rgb, o):
    """Hair recolor on 0..1 RGB: brightness (multiplicative, keeps strand contrast), saturation
    (luma mix), hue (rotation about the grey axis). Mirrored in viewport.py's shader."""
    k = o.get('hair_dye_amount', 0) / 100
    if k:  # dye first: the chosen colour, shaded by each texel's own lightness (strand detail kept; 0.25 = mid hair);
        # the sliders below then work on it (applied last, it overrode them: hue did nothing)
        d = int(o.get('hair_dye', 0))
        t = np.array([(d >> 16) & 255, (d >> 8) & 255, d & 255], np.float32) / 255
        luma = np.clip(rgb, 0, 1) @ np.array([0.299, 0.587, 0.114], np.float32)
        rgb = rgb + (t * (np.clip(luma / 0.25, 0, 1.6) ** 0.8)[..., None] - rgb) * k
    a = rgb * (1 + o['hair_bright'] / 100)
    t = np.radians(o['hair_hue'])
    c, s, k = np.cos(t), np.sin(t), np.sqrt(1 / 3)
    third = (1 - c) / 3
    R = np.array([[c + third, third - k * s, third + k * s],
                  [third + k * s, c + third, third - k * s],
                  [third - k * s, third + k * s, c + third]], np.float32)
    a = a @ R.T
    luma = a @ np.array([0.299, 0.587, 0.114], np.float32)
    a = luma[..., None] + (a - luma[..., None]) * (1 + o['hair_sat'] / 100)
    a = (a - 0.3) * (1 + o.get('hair_contrast', 0) / 100) + 0.3
    g = o.get('hair_grey', 0) / 100
    luma = np.clip(a, 0, 1) @ np.array([0.299, 0.587, 0.114], np.float32)
    a = a + ((0.45 + 0.6 * luma)[..., None] - a) * g
    return np.clip(a, 0, 1)


def recolor_hair_texture(rgba, opts, part='hair', split=False):
    """Hair strand texture (alpha = coverage): recolor every texel with one part's color set,
    plus optional Two-Tone / Ombre root-to-tip gradient along the strand V-axis (part='hair').
    split: an atlas doubled by fit.split_atlas - left half hair, right half moustache / beard."""
    if split:
        h = rgba.shape[1] // 2
        return np.hstack([recolor_hair_texture(rgba[:, :h], opts, 'hair'),
                          recolor_hair_texture(rgba[:, h:], opts, 'beard3d')])
    full_o = options(opts)
    o = part_opts(full_o, part)
    ombre_amt = float(full_o.get('hair_ombre_amount', 0)) / 100.0 if part == 'hair' else 0.0
    if not any(o.values()) and ombre_amt <= 0.0:
        return rgba
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    # Guard Konami face-shell hair atlases (~12% of library, e.g. 45300 / 106628 / 170377) whose transparent
    # `alpha < 12` pixels hold bright forehead/face skin: brightening/saturating those skin pixels bleeds glowing
    # gold/white crust onto the hairline via bilinear filtering & mipmaps! Bleed real hair RGB into transparent
    # pixels first whenever transparent areas are markedly brighter than visible hair pixels.
    alp = rgba[:, :, 3]
    trans = alp < 12
    vis_h = alp >= 28
    if float(trans.mean()) > 0.15 and int(vis_h.sum()) > 200:
        if float(rgb[trans].mean()) > float(rgb[vis_h].mean()) + 0.10:
            from texedit import push_pull as _pp
            h_t, w_t = rgb.shape[:2]
            sc_t = min(1.0, 512.0 / max(h_t, w_t))
            sh_t, sw_t = max(32, int(round(h_t * sc_t))), max(32, int(round(w_t * sc_t)))
            rgb_sm = cv2.resize(rgb, (sw_t, sh_t), interpolation=cv2.INTER_AREA)
            vis_sm = (cv2.resize(vis_h.astype(np.float32), (sw_t, sh_t), interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)
            if vis_sm.sum() > 50:
                bleed = cv2.resize(_pp(rgb_sm, vis_sm), (w_t, h_t), interpolation=cv2.INTER_LINEAR)
                tr_w = smoothstep(24.0, 4.0, alp.astype(np.float32))[..., None]
                rgb = rgb * (1.0 - tr_w) + bleed * tr_w
    if any(o.values()):
        rgb = hair_color(rgb, o)
    if ombre_amt > 0.0:
        oc = int(full_o.get('hair_ombre_color', 0xD8A85A))
        tip_col = np.array([(oc >> 16) & 255, (oc >> 8) & 255, oc & 255], np.float32) / 255.0
        sp = float(np.clip(full_o.get('hair_ombre_split', 50), 15, 85)) / 100.0
        v_lin = np.linspace(0.0, 1.0, rgba.shape[0], dtype=np.float32)[:, None]
        # Smooth root (v=0) -> tip (v=1) transition shaded by each strand's own lightness detail!
        w_tip = smoothstep(max(0.0, sp - 0.22), min(1.0, sp + 0.22), v_lin) * ombre_amt
        luma = np.clip(rgb, 0.0, 1.0) @ np.array([0.299, 0.587, 0.114], np.float32)
        shaded_tip = tip_col[None, None, :] * (np.clip(luma / 0.28, 0.0, 1.6) ** 0.78)[..., None]
        rgb = np.clip(rgb * (1.0 - w_tip[..., None]) + shaded_tip * w_tip[..., None], 0.0, 1.0)
    out = rgba.copy()
    out[:, :, :3] = (rgb * 255.0 + 0.5).astype(np.uint8)
    return out


def options(opts):
    return {**DEFAULTS, **(opts or {})}


def fit_camera(points3d, pixels, weights=None):
    """Affine camera: pixel = M @ [X, Y, Z, 1]. Returns M (2x4) and the toward-camera direction.
    weights: optional (N,) landmark weights to prioritize inner facial features (eyes, nose, mouth)."""
    X = np.hstack([points3d, np.ones((len(points3d), 1))])
    if weights is not None and len(weights) == len(points3d):
        W = np.sqrt(np.asarray(weights, np.float32))[:, None]
        M = np.linalg.lstsq(X * W, pixels[:, :2] * W, rcond=None)[0].T
    else:
        M = np.linalg.lstsq(X, pixels[:, :2], rcond=None)[0].T
    c = np.cross(M[0, :3], M[1, :3])
    c /= np.linalg.norm(c)
    return M, (c if c[2] > 0 else -c)


def vertex_normals(v, tris):
    n = np.zeros_like(v)
    fn = raster.tri_normals(v, tris)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def photo_mask(rgb, lm, o, neck=False, shrink_override=None):
    """Where the photo may paint the face: the person's face skin (MediaPipe segmentation: cheeks
    out to the ears, forehead up to the real hairline), plus the landmark face oval when there are
    landmarks (keeps a beard), minus hair; shrunk and feathered. lm None = side view (outline only).
    neck=True also takes body skin (the neck; turned / side views, where it is lit like the face)."""
    import hairmatch
    h, w = rgb.shape[:2]
    skin_p = hairmatch.segment(rgb, 3)                                # face skin
    body = (hairmatch.segment(rgb, 2) > 0.5).astype(np.float32) if neck else None
    hair_p = hairmatch.segment(rgb, 1)
    er_cut = None
    if lm is not None:
        try:
            import faceparse
            hair_p, skin_p, er_cut = faceparse.refine_hair_skin(rgb, hair_p, skin_p, lm=lm)
        except Exception:  # noqa: BLE001
            pass
    m = (skin_p > 0.5).astype(np.float32)
    hair = (hair_p > 0.5).astype(np.uint8)
    ramp = 1.0
    if lm is not None:
        cv2.fillPoly(m, [np.round(lm[FACE_OVAL, :2]).astype(np.int32)], 1.0)
        face_h = lm[CHIN, 1] - lm[list(BROWS), 1].mean()
        top = lm[list(BROWS), 1].mean() - o['forehead'] / 100 * face_h
        ramp = smoothstep(top, top + 0.08 * face_h, np.arange(h, dtype=np.float32))[:, None]
    else:
        face_h = 0.6 * np.sqrt(m.sum())
    if body is not None and m.any():
        # only the upper neck, fading out below the jaw: moves the seam off the jaw line without
        # bringing the photo's neck shadow and stretched side-of-neck texels along
        chin_y = lm[CHIN, 1] if lm is not None else np.nonzero(m.any(1))[0].max()
        reach = 0.35 + 1.1 * o['photo_neck'] / 100                    # photo_neck: down to the collar (tattoos)
        fade = 1 - smoothstep(chin_y + (reach - 0.25) * face_h, chin_y + reach * face_h, np.arange(h, dtype=np.float32))
        ke = max(3, int(face_h * 0.04)) | 1                           # off the collar edge
        m = np.maximum(m, cv2.erode(body, np.ones((ke, ke), np.uint8)) * fade[:, None])
    kh = max(3, int(face_h * 0.02)) | 1                               # keep clear of hair edges
    m[cv2.dilate(hair, np.ones((kh, kh), np.uint8)) > 0] = 0
    if er_cut is not None:
        m[er_cut] = 0.0
    # off the photo's own edges: a photo cut off through the beard (635336) painted its last rows - cut-out fringe,
    # the shirt collar - as a pale dotted line under the chin, where the paint stopped dead
    edge = max(face_h * 0.06, 2.0)
    yy, xx = np.ogrid[:h, :w]
    m = m * np.clip(np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx)) / edge, 0, 1)
    # Protect the player's own eyebrows (especially long outer eyebrow tips on narrow-temple faces like
    # Juan Rengifo!) from being chopped off by `shrink` erosion while still respecting `hair` & photo edges.
    brow_keep = None
    if lm is not None:
        import shape
        bk = np.zeros((h, w), np.uint8)
        b_all = list(shape.BROWS)
        for grp in (b_all[:10], b_all[10:]):
            pts = lm[grp, :2]
            if not np.isnan(pts).any():
                cv2.fillConvexPoly(bk, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
        kb = max(3, int(round(face_h * 0.042))) | 1
        brow_keep = cv2.dilate(bk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))).astype(np.float32)
    m_pre = m
    shrink_pct = o['shrink'] if shrink_override is None else float(shrink_override)
    k = int(face_h * shrink_pct / 100) | 1
    if k > 1:
        m = cv2.erode(m, np.ones((k, k), np.uint8))
        if brow_keep is not None:
            m = np.maximum(m, m_pre * brow_keep)
    sigma = max(face_h * o['feather'] / 100, 0.5)
    return cv2.GaussianBlur(m * ramp, (0, 0), sigma)


def side_skin_mask(rgb, include_body=False):
    """(H, W) 0..1 bare skin of a 90-deg side or 180-deg back photo (lm=None): MediaPipe face skin
    (plus body skin for back-of-neck views) minus dilated hair and dark beard/eye/brow pixels.
    Feeds clean bare-skin overlap matching AND Poin 4A/4B micro-normal/SRM synthesis on side cheeks."""
    import hairmatch
    h, w = rgb.shape[:2]
    m = (hairmatch.segment(rgb, 3) > 0.5).astype(np.uint8)
    if include_body:
        m |= (hairmatch.segment(rgb, 2) > 0.5).astype(np.uint8)
    if int(m.sum()) < 200:
        return np.zeros((h, w), np.float32)
    hair = (hairmatch.segment(rgb, 1) > 0.5).astype(np.uint8)
    face_h = max(0.6 * np.sqrt(float(m.sum())), 40.0)
    kh = max(3, int(face_h * 0.035)) | 1
    m[cv2.dilate(hair, np.ones((kh, kh), np.uint8)) > 0] = 0
    if int(m.sum()) < 100:
        return np.zeros((h, w), np.float32)
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * (100.0 / 255.0)
    med_L = float(np.median(L[m > 0]))
    # Exclude dark beard/moustache/eyebrow/lash/shadow pixels so only bare cheek/neck skin remains
    bare = (m > 0) & (L > med_L - 12.5)
    bare = cv2.erode(bare.astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(bare.astype(np.float32), (0, 0), max(1.5, face_h * 0.012))


def back_photo_mask(rgb):
    """(H, W) 0..1 mask of clean bare back-of-neck skin on a 180-deg rear photo (excludes hair, collar & edges)."""
    import hairmatch
    h, w = rgb.shape[:2]
    skin = ((hairmatch.segment(rgb, 2) > 0.5) | (hairmatch.segment(rgb, 3) > 0.5)).astype(np.uint8)
    hair = (hairmatch.segment(rgb, 1) > 0.5).astype(np.uint8)
    if int(skin.sum()) < 300:
        return np.zeros((h, w), np.float32)
    ref_h = max(np.sqrt(float(skin.sum())), 40.0)
    kh = max(5, int(ref_h * 0.08)) | 1
    skin[cv2.dilate(hair, np.ones((kh, kh), np.uint8)) > 0] = 0
    # Stay strictly clear of collar/shirt edges at the bottom and sides
    ke = max(5, int(ref_h * 0.06)) | 1
    skin = cv2.erode(skin, np.ones((ke, ke), np.uint8))
    edge = max(ref_h * 0.08, 4.0)
    yy, xx = np.ogrid[:h, :w]
    m = skin.astype(np.float32) * np.clip(np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx)) / edge, 0, 1)
    return cv2.GaussianBlur(m, (0, 0), max(2.0, ref_h * 0.035))


def skin_mask(rgb, lm):
    """(H, W) 0..1 bare skin of the face in a frontal photo, lit or in shadow: the segmenter's face skin minus
    the beard / moustache it also counts as skin (beard.photo_beard), the brows, eyes, lips and nostrils (landmark
    hulls), and a margin to the hair. Where mirror_gain may lift a shadow."""
    import beard
    import hairmatch
    import shape
    m = (hairmatch.segment(rgb, 3) > 0.5).astype(np.uint8)
    face_w = float(np.linalg.norm(lm[234, :2] - lm[454, :2]))
    k = np.ones((max(3, int(face_w * 0.03)) | 1,) * 2, np.uint8)
    m[cv2.dilate((hairmatch.segment(rgb, 1) > 0.5).astype(np.uint8), k) > 0] = 0
    fur, *_ = beard.photo_beard(rgb, lm)
    m[cv2.dilate((fur > 0.3).astype(np.uint8), k) > 0] = 0
    out = np.zeros_like(m)
    brows = list(shape.BROWS)
    for group in (brows[:10], brows[10:], shape.EYE_R, shape.EYE_L, shape.LIPS, shape.NOSE_WINGS):
        cv2.fillConvexPoly(out, cv2.convexHull(np.round(lm[group, :2]).astype(np.int32)), 1)
    m[cv2.dilate(out, k) > 0] = 0
    return cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32)


def mirror_gain(tex, skin, amount, fill=False):
    """One-sided light (a hard shadow line down the nose, a darker cheek) evened out with the face's own symmetry:
    on the Konami template layout the face is mirrored about u = 0.5, so each skin texel's mid-scale lightness is
    compared with its mirror image's; the darker side gets a gain (>= 1, never darkened) up to the lit one, its own
    detail kept. Delight and base_lowfreq only even out broad falloff; a sharp shadow edge stayed as a step.
    tex: (H, W, 3+) the projected face; skin: (H, W) 0..1 from project. Returns the (H, W) gain for relight,
    1 off the skin; fill: carried on over the beard / brows too, from the skin around (the beard guide: a beard in
    shadow read denser and wider on that side). Template layouts only (the caller knows)."""
    lab = cv2.cvtColor(np.clip(tex[..., :3], 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    w = (skin > 0.5).astype(np.float32)
    if w.sum() < 500 or amount <= 0:
        return np.ones_like(L)
    sig = max(L.shape[0] / 100, 2)                      # shadow shapes and their edges, not pores
    den = cv2.GaussianBlur(w, (0, 0), sig)
    low = cv2.GaussianBlur(L * w, (0, 0), sig) / np.maximum(den, 1e-4)
    good = den > 0.3
    gain = np.where(good & good[:, ::-1], np.clip(low[:, ::-1] / np.maximum(low, 1e-3), 1.0, 2.0), 1.0)
    if fill:
        from texedit import push_pull
        both = (good & good[:, ::-1]).astype(np.float32)
        gain = 1 + (push_pull(np.dstack([gain, gain]).astype(np.float32), both)[..., 0] - 1) * amount
        return cv2.GaussianBlur(gain, (0, 0), sig).astype(np.float32)
    gain = 1 + (gain - 1) * amount * cv2.GaussianBlur(w, (0, 0), sig / 2)   # skin only, soft edge
    return cv2.GaussianBlur(gain, (0, 0), sig / 2).astype(np.float32)


def nostril_zone(verts, uvs, tris, P, size):
    """(size, size) 0..1: the underside of the nose in UV - triangles between the nose wings (landmarks 64 / 294),
    from just below the nose bottom (2) up to the tip (1), facing down. A frontal photo never sees it: its own
    nostrils landed off the 3D ones and the base's pale skin showed between them."""
    from raster import tri_normals
    n = tri_normals(verts, tris)
    c = verts[tris].mean(1)
    x0, x1 = sorted([P[64, 0], P[294, 0]])
    sel = ((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > P[2, 1] - 0.004) & (c[:, 1] < P[1, 1])
           & (c[:, 2] > P[2, 2] - 0.012) & (n[:, 1] < -0.3))
    m = np.zeros((size, size), np.uint8)
    for t in tris[sel]:
        cv2.fillConvexPoly(m, np.round(uvs[t] % 1 * size).astype(np.int32), 1)
    k = max(size // 256, 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * k + 1, 4 * k + 1)))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2 * k)


def base_nostrils(tex, base_rgba, zone):
    """The base's own nostril paint (made for its 3D nostrils) inside zone, in the colour of the photo's skin around
    it: the base's low frequencies swapped for the texture's, its detail (the dark openings) kept. tex: (H, W, 3+)."""
    if zone.max() < 0.5:
        return tex
    h, w = tex.shape[:2]
    b = base_rgba if base_rgba.shape[:2] == (h, w) else cv2.resize(base_rgba, (w, h), interpolation=cv2.INTER_AREA)
    t = tex[..., :3].astype(np.float32)
    bb = b[..., :3].astype(np.float32)
    ring = np.clip(cv2.GaussianBlur((zone > 0.02).astype(np.float32), (0, 0), max(h / 128, 3)) - zone, 0, 1)
    sig = max(h / 100, 4)

    def low(x, wgt):
        return cv2.GaussianBlur(x * wgt[..., None], (0, 0), sig) / np.maximum(cv2.GaussianBlur(wgt, (0, 0), sig), 1e-4)[..., None]
    wgt = ring + 1e-3
    out = tex.copy()
    painted = bb * low(t, wgt) / np.maximum(low(bb, wgt), 1)
    out[..., :3] = np.clip(t * (1 - zone[..., None]) + painted * zone[..., None], 0, 255).astype(tex.dtype)
    return out


def eyelid_zone(verts, uvs, tris, P, size):
    """(size, size) 0..1: eye openings, lower waterline, and deep tucked-in upper blink fold in UV space.
    Normal-aware on the upper lid:
    - Always keeps the eye opening & lower eyelid waterline (`y_lo - 1.8 mm .. y_hi + 1.1 mm`) clean base skin so
      stretched lower eyelashes / white sclera rims never stripe the lower lid (fixes Hanif & Saddil).
    - Above `y_hi + 1.1 mm`, ONLY replaces deep tucked-in blink-fold triangles facing inward/downward (`n_z < 0.60`),
      preserving 100% of the player's front-facing upper-eyelid crease / Asian double-lid fold from the photo!"""
    import facediff
    import shape
    from raster import tri_normals
    m = np.zeros((size, size), np.uint8)
    if np.isnan(P[list(shape.BROWS), 1]).all():
        return m.astype(np.float32)
    brow_y = float(np.nanmean(P[list(shape.BROWS), 1]))
    c = verts[tris].mean(1)
    n = tri_normals(verts, tris)
    for idx in facediff.EYE_CONTOURS:
        pts = P[idx][~np.isnan(P[idx, 0])]
        if len(pts) < 6:
            continue
        x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
        y_lo, y_hi = float(pts[:, 1].min()), float(pts[:, 1].max())
        z_min = float(pts[:, 2].min())
        pad_x = 0.04 * (x1 - x0)
        in_x = (c[:, 0] >= x0 - pad_x) & (c[:, 0] <= x1 + pad_x) & (c[:, 2] >= z_min - 0.015)
        # (a) Eye opening + lower waterline rim (clean lower lashes/waterline — never bleeds photo eye onto lower lid!)
        in_open = (c[:, 1] >= y_lo - 0.0018) & (c[:, 1] <= y_hi + 0.0015)
        # (b) Deep tucked-in upper blink dome facing away/downward from camera (keeps front-facing Asian upper fold!)
        y_tuck = min(y_hi + 0.0032, brow_y - 0.0080)
        in_tuck = (c[:, 1] >= y_lo - 0.0018) & (c[:, 1] <= y_tuck) & (n[:, 2] < 0.60)
        sel = in_x & (in_open | in_tuck)
        for t in tris[sel]:
            cv2.fillConvexPoly(m, np.round(uvs[t] % 1 * size).astype(np.int32), 1)
    if not m.any():
        return m.astype(np.float32)
    # Fill any internal Swiss-cheese holes inside the tucked-in upper blink dome (e.g. bases like 104496 where a few
    # center-dome triangles angle briefly back toward n_z >= 0.60, letting stretched photo lashes stripe the upper dome!)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(m, cnts, -1, 1, cv2.FILLED)
    k = max(size // 256, 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.6 * k)


def base_eyelids(tex, base_rgba, zone):
    """Replace stretched photo lashes/sclera on the tucked-in 3D eyelid dome with the base's own smooth
    Konami eyelid anatomy matched smoothly to the player's surrounding orbital skin color."""
    return base_nostrils(tex, base_rgba, zone)


def relight(tex, gain):
    """tex (H, W, 3+ uint8) with its Lab L multiplied by gain (H, W).
    Lifts shadowed regions smoothly in lightness without cross-face color swapping,
    preventing orange/brown asymmetrical blotches beside the nose and mouth."""
    lab = cv2.cvtColor(tex[..., :3].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab[..., 0] = np.clip(lab[..., 0] * gain, 0, 100)
    out = tex.copy()
    out[..., :3] = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def delight(photo, w, strength):
    """Remove the photo's broad light falloff (in UV space, inside the photo area): L minus its
    weighted large-scale blur, keeping fine detail and the overall level."""
    if strength <= 0:
        return photo
    lab = cv2.cvtColor(np.clip(photo, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    sig = photo.shape[0] / 25
    sel = w > 0.5
    if sel.any():  # the light falloff from the skin only: a dense beard or thick brows are no shadow to lift
        w = w * (L > np.median(L[sel]) - 12)
    low = cv2.GaussianBlur(L * w, (0, 0), sig) / (cv2.GaussianBlur(w, (0, 0), sig) + 1e-4)
    level = L[w > 0.5].mean() if (w > 0.5).any() else L.mean()
    lab[:, :, 0] = L - strength * (low - level)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255, 0, 255)


def sh_basis(n):
    """(N, 9) second-order spherical harmonics of unit normals n (N, 3), up to constant factors."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], 1)


def delight_sh(photo, nrm, skin, strength, fur=None):
    """Take out the shading the face's 3D shape casts: the photo's light as 9 spherical-harmonic coefficients,
    fitted to the bare-skin lightness against the surface normals (one skin albedo assumed, so what follows the
    normals - the shadowed side of the nose, under the brows, the jaw turning away - is light), then every texel
    divided by its shading. photo (S,S,3) float; nrm (S,S,3) unit normals (0 off the mesh); skin (S,S) 0..1 bare
    skin seen by this photo. -> (photo, shading (S,S) mean 1 on the skin) - the photo as it is when too little skin."""
    sel = (skin > 0.5) & (np.abs(nrm).sum(-1) > 0)
    if strength <= 0 or sel.sum() < 2000:
        return photo, None
    lum = photo.mean(-1)
    ys, xs = np.nonzero(sel)
    Y = sh_basis(nrm[ys, xs])
    L = lum[ys, xs]
    keep = L > np.percentile(L, 5)                  # stubble pores, moles: not light
    a = np.linalg.lstsq(Y[keep], L[keep], rcond=None)[0]
    r = L - Y @ a                                   # once more without the worst outliers (freckles, highlights)
    keep &= np.abs(r) < 2.5 * r[keep].std()
    a = np.linalg.lstsq(Y[keep], L[keep], rcond=None)[0]
    on = np.abs(nrm).sum(-1) > 0
    S = np.ones(lum.shape, np.float32)
    S[on] = sh_basis(nrm[on]) @ a
    S /= (S[ys, xs][keep]).mean()
    S = np.clip(S, 0.5, 1.6)
    # not on the beard (fur: beard.photo_beard's hair map, in texture space): lifted with the skin's shading it came
    # out pale, the beard steps read it as bare skin and a bearded chin went white (QC, images (1)). By the beard
    # reader, not by darkness: a hard shadow is as dark (that cost the known-light audit 6.6 -> 14 %)
    k = 1.0 if fur is None else (1 - np.clip(fur, 0, 1))
    out = photo / (1 + (S ** strength - 1) * k)[..., None]
    return out, S


def base_lowfreq(photo, base, cover, amount):
    """The photo's large-scale skin colour and shading (light falloff, hairline / eye patches) replaced by
    the base's by `amount` (0..1); the photo's detail (pores, wrinkles, brows, beard) stays on top. Skin
    only in both averages, so dark features keep their depth instead of being lifted."""
    if amount <= 0:
        return photo
    p = cv2.cvtColor(np.clip(photo, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    b = cv2.cvtColor(np.clip(base, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    sel = cover > 0.5
    if sel.sum() < 50:
        return photo
    skin = sel & (p[..., 0] > np.median(p[..., 0][sel]) - 12) & (b[..., 0] > np.median(b[..., 0][sel]) - 12)
    w = cover * skin
    sig = photo.shape[0] / 40
    den = cv2.GaussianBlur(w, (0, 0), sig) + 1e-4
    low_p = cv2.GaussianBlur(p * w[..., None], (0, 0), sig) / den[..., None]
    low_b = cv2.GaussianBlur(b * w[..., None], (0, 0), sig) / den[..., None]
    out = p + amount * (low_b - low_p) * np.clip(den / 0.3, 0, 1)[..., None]
    return np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255)


def pes_skin_target(photo_lab):
    """Map raw photo bare-skin median CIE Lab (L* 0..100, a*, b* -128..127) to a natural PES 2021
    Fox Engine in-game albedo target (calibrated from 250 real Konami face_bsm_alp.ftex library textures:
    L* [23.5..58.0], dark L*=28 -> C*=15.5, medium/light L*>=46 -> C*=23.0).
    - Compresses studio overexposure / bright flash into Konami's real albedo lightness range.
    - Compresses studio oversaturation in CHROMA (C*) while preserving 75% of the photo's real skin HUE ANGLE
      h = atan2(b*, a*), so warm golden/olive Southeast Asian & Indonesian skin keeps its natural b/a tone
      instead of turning sunburnt red/pinkish (old a*~20), while European rosy & dark African tones stay true."""
    Lp, ap, bp = float(photo_lab[0]), float(photo_lab[1]), float(photo_lab[2])
    L_pes = float(np.clip(0.575 * Lp + 11.0, 23.5, 58.0))
    t = float(np.clip((L_pes - 28.0) / 18.0, 0.0, 1.0))
    c_nat = 15.5 + (23.0 - 15.5) * t
    c_p = float(np.hypot(ap, bp))
    c_pes = float(np.clip(0.32 * c_p + 0.68 * c_nat, c_nat - 3.8, c_nat + 2.8))
    h_nat = np.radians(49.5)
    h_p = float(np.arctan2(max(bp, 1.0), max(ap, 1.0))) if c_p > 2.0 else h_nat
    h_pes = float(np.clip(0.75 * h_p + 0.25 * h_nat, np.radians(41.0), np.radians(56.5)))
    a_pes = float(c_pes * np.cos(h_pes))
    b_pes = float(c_pes * np.sin(h_pes))
    return np.array([L_pes, a_pes, b_pes], dtype=np.float32)


def harmonize_base(base_rgba, photo, photo_lm, amount=1.0, pes_albedo=True):
    """Harmonize the base texture's bare skin (ears, neck, temples, scalp) to the photo's skin tone
    calibrated into PES 2021's in-game albedo gamut (pes_skin_target), preserving the base's high-frequency
    pores, shading and depth. When the photo is then projected and tone-matched (skin_match=75, base_color=5),
    both the face and surrounding ears/neck/arms land cleanly in natural in-game PES skin colors without
    studio overexposure, cold pale casts, or waxy donor color override."""
    if amount <= 0:
        return base_rgba
    hw = hair_weight(base_rgba)
    b_skin = hw < 0.2
    if b_skin.sum() < 500:
        return base_rgba
    sm = skin_mask(photo, photo_lm) > 0.5
    if sm.sum() < 500:
        return base_rgba
    p_lab = cv2.cvtColor(photo.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[sm]
    raw_lab = np.median(p_lab, axis=0)
    target_lab = pes_skin_target(raw_lab) if pes_albedo else raw_lab
    b_lab = cv2.cvtColor(base_rgba[:, :, :3].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    base_skin_lab = np.median(b_lab[b_skin], axis=0)

    d_lab = (target_lab - base_skin_lab) * np.clip(amount, 0, 1)
    skin_w = np.clip(1.0 - hw * 2.0, 0, 1)
    skin_w = cv2.GaussianBlur(skin_w, (0, 0), max(base_rgba.shape[0] / 256, 3))

    harm_lab = b_lab.copy()
    harm_lab[..., 0] = np.clip(harm_lab[..., 0] + d_lab[0] * skin_w, 0, 100)
    harm_lab[..., 1] = np.clip(harm_lab[..., 1] + d_lab[1] * skin_w, -127, 127)
    harm_lab[..., 2] = np.clip(harm_lab[..., 2] + d_lab[2] * skin_w, -127, 127)
    out = base_rgba.copy()
    out[:, :, :3] = np.clip(cv2.cvtColor(harm_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out


def match_tone(src, ref, w, amount, clamp_std=True):
    """Shift src's skin tone (Lab, over weight w) toward ref's by `amount` (0..1). Statistics of the skin
    only, and L by a ratio: with mean / spread of everything, the photo's dark brows, moustache and beard
    (gone from the cleaned base) made its spread look far wider and were squeezed to grey.
    `clamp_std=True` (photo -> base): clamps the std ratio so flat Konami bases (sr/ss=0.36) never flatten
    real facial bone contrast and blotchy bases (sr/ss=1.31) never amplify cheek redness."""
    s = cv2.cvtColor(src.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    r = cv2.cvtColor(ref.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    sel = w > 0.5
    if sel.sum() < 50:
        return src
    skin_s = sel & (s[..., 0] > np.median(s[..., 0][sel]) - 12)     # not hair / eyes / nostrils
    skin_r = sel & (r[..., 0] > np.median(r[..., 0][sel]) - 12)
    if skin_s.sum() < 50 or skin_r.sum() < 50:
        return src
    ms, ss = s[skin_s].mean(0), s[skin_s].std(0) + 1e-6
    mr, sr = r[skin_r].mean(0), r[skin_r].std(0) + 1e-6
    ratio = sr / ss
    if clamp_std:
        ratio = np.array([
            float(np.clip(ratio[0], 0.78, 1.04)),
            float(np.clip(ratio[1], 0.65, 0.96)),
            float(np.clip(ratio[2], 0.65, 0.96)),
        ], dtype=np.float32)
    g = 1 + amount * (ratio - 1)
    out = (s - ms) * g + ms + amount * (mr - ms)
    # L: skin shading scaled like the base's, but past 1.5 skin spreads below the skin (brows, moustache,
    # beard) at full depth: they stay as dark as in the photo
    d, t = s[..., 0] - ms[0], 1.5 * ss[0]
    out[..., 0] = ms[0] + amount * (mr[0] - ms[0]) + np.where(d > -t, d * g[0], -t * g[0] + (d + t))
    # colour likewise: the skin's shift toward the base's tone fades out over the next spread, so brows and beard
    # keep the photo's own colour (a pinker base turned dark brown brows red-brown: Luiz Gustavo, chroma 9 -> 19)
    k = np.clip(2 + d / t, 0, 1)[..., None]
    out[..., 1:] = s[..., 1:] + k * (out[..., 1:] - s[..., 1:])
    return np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB) * 255, 0, 255)


# face_bsm_alp's alpha is not a reliable hair mask (some bases are all white, ours is white over
# the whole upper face), so painted hair = alpha AND clearly darker / greyer than the cheek skin.
# shortcut: hair lighter than the skin (platinum, grey) isn't found; upgrade with the photo's hair
# segmentation baked into UV space if such bases need recoloring.
SKIN_BOX = (0.35, 0.65, 0.45, 0.70)  # UV box (u0, u1, v0, v1) that is cheek / nose skin on every layout


def hair_weight(tex_rgba):
    """(H, W) float32 0..1: how much each face_bsm_alp texel is painted hair (scalp, brows)."""
    h, w = tex_rgba.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(tex_rgba[:, :, :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    u0, u1, v0, v1 = SKIN_BOX
    skin = np.median(lab[int(v0 * h):int(v1 * h), int(u0 * w):int(u1 * w)].reshape(-1, 3), axis=0)
    darker = (skin[0] - lab[:, :, 0]) * 100 / 255                      # L in 0..100 units
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    skin_c = np.hypot(skin[1] - 128, skin[2] - 128)
    redder = np.maximum(chroma - skin_c, 0)   # lips: darker but redder
    greyer = np.maximum(skin_c - chroma, 0)   # black hair on dark skin: similar L, much less color
    score = darker + 1.2 * greyer - 0.6 * redder
    wgt = np.clip((score - 10) / 18, 0, 1)
    alpha = tex_rgba[:, :, 3].astype(np.float32) / 255
    if real_alpha(alpha):
        # blond / platinum / grey hair is lighter than the skin: trusted only inside the base's own
        # hair mask (on an all-white alpha, highlights would count); lips there are darker and redder
        wgt = np.maximum(wgt, np.clip((-darker - 2) / 10, 0, 1))
    wgt = cv2.GaussianBlur(wgt * wgt * (3 - 2 * wgt), (0, 0), max(1.0, w / 512))
    return (wgt * alpha).astype(np.float32)


def real_alpha(alpha):
    """face_bsm_alp's alpha is a real hair mask (dark on the cheeks), not all white (~2% of bases)."""
    h, w = alpha.shape
    u0, u1, v0, v1 = SKIN_BOX
    return alpha[int(v0 * h):int(v1 * h), int(u0 * w):int(u1 * w)].mean() < 0.3


def hair_mask(tex_rgba):
    """(H, W) 0..1 painted hair: the alpha hair mask when it is a real one (dark on the cheeks; it
    also catches light fades and black hair on dark skin), else hair_weight (all-white alpha, ~2%
    of bases) with whole areas filled in: black hair on dark skin scores only halfway texel by
    texel, which left a donor's scalp hair blotched with skin colour (hair.match_skin). Lips and
    nostrils fill in too; callers only look at the scalp."""
    alpha = tex_rgba[:, :, 3].astype(np.float32) / 255
    w = alpha.shape[1]
    if real_alpha(alpha):
        return alpha
    hw = hair_weight(tex_rgba)
    return np.maximum(hw, smoothstep(0.25, 0.45, cv2.GaussianBlur(hw, (0, 0), w / 128))).astype(np.float32)


def mouth_inside(verts, uvs, tris, P, size):
    """(size, size) 0..1: the inside of the mouth in UV. It is dark on the base; inside the beard zone beard.remove
    took that dark for beard and painted it cheek skin (a skin-coloured mouth when it opens in game). Found on the
    mesh: from the triangles in the lips' slit (behind their front, landmarks 13 / 14, between the corners 61 / 291),
    spread to neighbours while they stay behind that front and out of sight from the front (a render): the lips
    hide the inside, the skin round the mouth is seen (a plain depth test also took the chin fold and the cheeks by
    the corners, and the spread went round the corners onto them)."""
    m = np.zeros((size, size), np.float32)
    if np.isnan(P[[13, 14, 61, 291]]).any():
        return m
    c = verts[tris].mean(1)
    front, line = P[[13, 14], 2].mean(), P[[13, 14], 1].mean()
    x0, x1 = sorted(P[[61, 291], 0])
    seen = np.zeros(len(tris), bool)
    tid = raster.render(verts, uvs, tris, np.zeros((1, 1, 3), np.uint8), size=1024, fast=True)['tri_id']
    seen[np.unique(tid[tid >= 0])] = True
    behind = ((c[:, 2] < front - 0.002) & (c[:, 0] > x0 - 0.003) & (c[:, 0] < x1 + 0.003)
              & (np.abs(c[:, 1] - line) < 0.02) & ~seen)
    pad = 0.2 * (x1 - x0)
    seed = behind & (c[:, 0] > x0 + pad) & (c[:, 0] < x1 - pad) & (np.abs(c[:, 1] - line) < 0.004)
    if not seed.any():
        return m
    edges = {}
    for i, t in enumerate(tris):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges.setdefault((min(a, b), max(a, b)), []).append(i)
    nbr = [[] for _ in tris]
    for ts in edges.values():
        for i in ts:
            nbr[i] += [j for j in ts if j != i]
    inside = seed.copy()
    todo = list(np.nonzero(seed)[0])
    while todo:
        i = todo.pop()
        for j in nbr[i]:
            if behind[j] and not inside[j]:
                inside[j] = True
                todo.append(j)
    tri_id, _ = raster.uv_bake(uvs, tris, size)
    m[tri_id >= 0] = inside[tri_id[tri_id >= 0]]
    if m.mean() > 0.025:   # far more than a mouth (a base whose inside joins its head's): left as before
        return np.zeros_like(m)
    return cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 1.0)


def eye_mask(verts, uvs, P, size=256, groups=None, grow=1):
    """(size, size) uint8 0..255: the eye openings in UV (eyelid landmarks -> nearest vertex UV). The
    painted irises are dark and inside the alpha hair mask: without this the hair recolor tinted them.
    groups: other landmark outlines (brow_mask)."""
    import shape
    m = np.zeros((size, size), np.uint8)
    for eye in groups or (shape.EYE_R, shape.EYE_L):
        pts = P[eye][~np.isnan(P[eye, 0])]
        if len(pts) < 3:
            continue
        idx = np.linalg.norm(verts[None] - pts[:, None], axis=-1).argmin(1)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uvs[idx] % 1 * size).astype(np.int32)), 255)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(1, size // 128) * grow)


def brow_mask(verts, uvs, P, size=256):
    """The brows in UV (their own color set), a little wider than the landmark outline."""
    import shape
    return eye_mask(verts, uvs, P, size, (shape.BROWS[:10], shape.BROWS[10:]), grow=1)


def lip_mask(verts, uvs, P, size=256):
    """The lips in UV (for lip micro-normal creases & subtle lip moisture in face_srm)."""
    import beard
    return eye_mask(verts, uvs, P, size, (beard.LIPS_OUTER,), grow=1)


def nrm_channels(nrm_rgba):
    """Detect Konami PES 2021 normal-map XY channel indices:
    - (3, 1) for DXT5nm AG-packed bases (R~255 constant, X in Alpha, Y in Green; e.g. 60744)
    - (0, 1) for standard Konami RG-packed / BC5 bases (X in Red, Y in Green)."""
    arr = np.asarray(nrm_rgba)
    if (arr.ndim == 3 and arr.shape[2] >= 4
            and float(arr[..., 0].mean()) > 245.0
            and float(arr[..., 0].std()) < 2.0
            and float(arr[..., 3].std()) > 0.5):
        return 3, 1
    return 0, 1


def remap_nrm_layout(src_nrm, dst_nrm):
    """Convert `src_nrm` RGBA into the exact XY channel layout of `dst_nrm` (RG <-> DXT5nm AG)."""
    sxc, syc = nrm_channels(src_nrm)
    dxc, dyc = nrm_channels(dst_nrm)
    if (sxc, syc) == (dxc, dyc):
        return src_nrm
    out = np.zeros_like(src_nrm)
    if dxc == 3:  # target is DXT5nm (R=255, G=Y, B=0, A=X)
        out[..., 0] = 255
        out[..., 1] = src_nrm[..., syc]
        out[..., 2] = 0
        out[..., 3] = src_nrm[..., sxc]
    else:         # target is RG-packed (R=X, G=Y, B=0, A=255)
        out[..., 0] = src_nrm[..., sxc]
        out[..., 1] = src_nrm[..., syc]
        out[..., 2] = 0
        out[..., 3] = 255
    return out


def synthesize_face_nrm(tex_rgba, base_nrm_rgba, cover, bare_skin, verts, uvs, tris, P, ears=None):
    """Poin 4A: Photo-Driven Multi-Scale Micro-Normal Synthesis for PES 2021 Fox Engine (`face_nrm.ftex`).
    - Auto-detects BC5/RG vs DXT5nm/AG channel packing and upgrades 512px normal maps to 1024px when
      `tex_rgba >= 1024` for crisp skin pores, brow strands, and lip creases.
    - Softly erases mismatched old-base brow/lip/pore high-frequency bumps inside the photo region while
      keeping macro 3D face shading and ear/neck anatomy 100% intact.
    - Injects photo-calibrated micro-pores (carried seamlessly across outer side cheeks/jaw/temples too!),
      crisp eyebrow strand relief, vertical lip creases, and gentle natural facial folds."""
    sz = max(base_nrm_rgba.shape[0], min(tex_rgba.shape[0], 1024))
    nrm = cv2.resize(base_nrm_rgba, (sz, sz), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    xc, yc = nrm_channels(base_nrm_rgba)
    nx, ny = nrm[..., xc].copy(), nrm[..., yc].copy()

    tex_sz = cv2.resize(tex_rgba, (sz, sz), interpolation=cv2.INTER_AREA) if tex_rgba.shape[0] != sz else tex_rgba
    cov = cv2.resize(cover.astype(np.float32), (sz, sz), interpolation=cv2.INTER_LINEAR)
    bare = cv2.resize(bare_skin.astype(np.float32), (sz, sz), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(np.clip(tex_sz[..., :3], 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]

    # Build anatomical feature masks in UV space
    brow_m = cv2.resize(brow_mask(verts, uvs, P, size=256), (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    lip_m = cv2.resize(lip_mask(verts, uvs, P, size=256), (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    eye_m = cv2.resize(eye_mask(verts, uvs, P, size=256, grow=2), (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    sc = sz / 1024.0
    brow_w = cv2.GaussianBlur(cv2.dilate(brow_m, np.ones((int(round(9 * sc)) | 1,) * 2, np.uint8)), (0, 0), max(2.5 * sc, 1.5))
    lip_w = cv2.GaussianBlur(lip_m, (0, 0), max(2.0 * sc, 1.5))
    eye_prot = 1.0 - np.clip(cv2.GaussianBlur(eye_m, (0, 0), max(3.0 * sc, 2.0)) * 1.3, 0.0, 1.0)
    cov_w = smoothstep(0.22, 0.68, cov)
    bare_w = smoothstep(0.25, 0.68, bare)

    # Calibrate bump amplitude to the base's own Konami cheek normal roughness (clamped safely to [4.5, 8.8])
    sk_ref = (cov > 0.55) & (bare > 0.60) & (eye_m < 0.1) & (brow_m < 0.1) & (lip_m < 0.1)
    if int(sk_ref.sum()) > 300:
        hp_nx = nx - cv2.GaussianBlur(nx, (0, 0), max(2.5 * sc, 1.5))
        hp_ny = ny - cv2.GaussianBlur(ny, (0, 0), max(2.5 * sc, 1.5))
        base_std = float(np.clip(0.5 * (hp_nx[sk_ref].std() + hp_ny[sk_ref].std()), 4.5, 8.8))
    else:
        base_std = 6.2

    # 1. Softly clear mismatched old-base high-frequency relief (old brows/lips/pores) inside the photo region
    sig_lo = max(sz / 64.0, 4.0)
    nx_lo = cv2.GaussianBlur(nx, (0, 0), sig_lo)
    ny_lo = cv2.GaussianBlur(ny, (0, 0), sig_lo)
    clear_w = np.clip(np.maximum(0.80 * np.maximum(brow_w, lip_w), 0.52 * bare_w) * cov_w * eye_prot, 0.0, 0.85)
    nx = nx * (1.0 - clear_w) + nx_lo * clear_w
    ny = ny * (1.0 - clear_w) + ny_lo * clear_w

    # 2. Multi-scale photo heightfields (pores + medium anatomical detail) from CIELAB L
    L_s1 = cv2.GaussianBlur(L, (0, 0), max(0.8 * sc, 0.6))
    L_s2 = cv2.GaussianBlur(L, (0, 0), max(2.3 * sc, 1.4))
    L_s3 = cv2.GaussianBlur(L, (0, 0), max(5.6 * sc, 3.0))
    hp_pore = L_s1 - L_s2
    hp_med = L_s2 - L_s3

    # Reject outlier dark moles/specks in pore band so freckles never become craters
    if int(sk_ref.sum()) > 300:
        mad_p = float(np.median(np.abs(hp_pore[sk_ref] - np.median(hp_pore[sk_ref])))) * 1.4826 + 1e-4
        hp_pore_c = np.clip(hp_pore, -2.5 * mad_p, 2.5 * mad_p)
    else:
        hp_pore_c = np.clip(hp_pore, -2.5, 2.5)

    def _grad_norm(hfield, ref_mask, target_std, clip_max):
        gx = cv2.Sobel(hfield, cv2.CV_32F, 1, 0, ksize=3)
        gy = -cv2.Sobel(hfield, cv2.CV_32F, 0, 1, ksize=3)
        if int(ref_mask.sum()) > 100:
            s_ref = float(0.5 * (gx[ref_mask].std() + gy[ref_mask].std()))
        else:
            s_ref = float(0.5 * (gx.std() + gy.std()))
        gain = target_std / max(s_ref, 1e-3)
        return np.clip(gx * gain, -clip_max, clip_max), np.clip(gy * gain, -clip_max, clip_max)

    # 2a. Micro-pores (front photo bare skin + carried consistently onto synthesized side cheeks/jaw/temples!)
    gx_p, gy_p = _grad_norm(hp_pore_c, sk_ref, 0.78 * base_std, 13.0)
    # Build 3D lateral side-cheek mask (matches synthesize_side_skin bounds: stops cleanly before ears!)
    side_w = np.zeros((sz, sz), np.float32)
    try:
        tri_id, bary = raster.uv_bake(uvs, tris, sz)
        ys_n, xs_n = np.nonzero(tri_id >= 0)
        pos_n = (bary[ys_n, xs_n][:, :, None] * verts[tris[tri_id[ys_n, xs_n]]]).sum(1)
        cx_n = float(np.median(pos_n[:, 0]))
        if ears is not None:
            ea = np.asarray(ears, float)
            ear_y_n, ear_z_n = float(ea[:, 1].mean()), float(ea[:, 2].max())
        else:
            ear_y_n = float(np.nanmean(P[[234, 454], 1]))
            ear_z_n = float(np.nanmax(P[[234, 454], 2]))
        in_side = (
            smoothstep(ear_z_n - 0.006, ear_z_n + 0.014, pos_n[:, 2])
            * smoothstep(ear_y_n - 0.095, ear_y_n - 0.055, pos_n[:, 1])
            * (1.0 - smoothstep(ear_y_n + 0.042, ear_y_n + 0.072, pos_n[:, 1]))
            * smoothstep(0.032, 0.055, np.abs(pos_n[:, 0] - cx_n))
        )
        side_w[ys_n, xs_n] = in_side
        skin_free = np.clip(1.0 - hair_weight(tex_sz) * 1.4, 0.0, 1.0)
        side_w = cv2.GaussianBlur(side_w * (1.0 - cov_w) * skin_free, (0, 0), max(sz / 128.0, 2.5))
    except Exception:  # noqa: BLE001
        pass

    pore_w = np.clip(cov_w * bare_w * eye_prot + 0.52 * side_w, 0.0, 1.0)
    # Slightly soften base's mismatched side-cheek pores before replacing with photo's consistent pores
    if float((side_w > 0.1).sum()) > 100:
        side_clr = np.clip(0.45 * side_w, 0.0, 0.45)
        nx = nx * (1.0 - side_clr) + nx_lo * side_clr
        ny = ny * (1.0 - side_clr) + ny_lo * side_clr
    nx += gx_p * pore_w
    ny += gy_p * pore_w

    # 2b. Medium anatomical detail: crisp eyebrow strand relief, lip vertical creases, & gentle facial folds
    # (0.22 keeps youthful cheeks smooth under directional game light instead of etching photo lighting into wrinkles!)
    gx_m, gy_m = _grad_norm(hp_med, sk_ref, 0.22 * base_std, 7.0)
    nx += gx_m * (cov_w * bare_w * eye_prot)
    ny += gy_m * (cov_w * bare_w * eye_prot)

    brow_ref = (brow_m > 0.4) & (cov > 0.4)
    if int(brow_ref.sum()) > 60:
        gx_b, gy_b = _grad_norm(L_s1 - L_s3, brow_ref, 1.15 * base_std, 17.0)
        nx += gx_b * (brow_w * cov_w * eye_prot)
        ny += gy_b * (brow_w * cov_w * eye_prot)

    lip_ref = (lip_m > 0.4) & (cov > 0.4)
    if int(lip_ref.sum()) > 60:
        gx_l, gy_l = _grad_norm(L_s1 - L_s3, lip_ref, 1.05 * base_std, 15.0)
        nx += gx_l * (lip_w * cov_w)
        ny += gy_l * (lip_w * cov_w)

    nrm[..., xc] = np.clip(nx, 0.0, 255.0)
    nrm[..., yc] = np.clip(ny, 0.0, 255.0)
    return np.clip(nrm + 0.5, 0, 255).astype(np.uint8)


def synthesize_face_srm(tex_rgba, base_srm_rgba, cover, bare_skin, verts, uvs, tris, P, masks=None):
    """Poin 4B: Photo-Synced Specular / Roughness / SSS Map (`face_srm.ftex`) for PES 2021 Fox Engine.
    Fox Engine convention: R = specular intensity, G = roughness (higher = matte), B = subsurface/cavity.
    - Harmonizes overly chalky/oily base SRM into Konami's natural skin window and eliminates specular
      seams between the front photo face and side cheeks/jaw/neck.
    - Aligns matte hair/brows/beards, subtly moist lips, healthy T-zone specular (forehead/nose), and
      micro-pore roughness variation directly to the photo's anatomy."""
    sz = base_srm_rgba.shape[0]
    srm = base_srm_rgba.astype(np.float32).copy()
    tex_sz = cv2.resize(tex_rgba, (sz, sz), interpolation=cv2.INTER_AREA) if tex_rgba.shape[0] != sz else tex_rgba
    cov = cv2.resize(cover.astype(np.float32), (sz, sz), interpolation=cv2.INTER_LINEAR)
    bare = cv2.resize(bare_skin.astype(np.float32), (sz, sz), interpolation=cv2.INTER_LINEAR)

    brow_m = cv2.resize(brow_mask(verts, uvs, P, size=256), (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    lip_m = cv2.resize(lip_mask(verts, uvs, P, size=256), (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    eye_m = cv2.resize(eye_mask(verts, uvs, P, size=256, grow=1), (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    sc = sz / 512.0
    brow_w = cv2.GaussianBlur(brow_m, (0, 0), max(2.0 * sc, 1.2))
    lip_w = cv2.GaussianBlur(lip_m, (0, 0), max(2.0 * sc, 1.2))
    eye_prot = 1.0 - np.clip(cv2.GaussianBlur(eye_m, (0, 0), max(2.0 * sc, 1.2)) * 1.2, 0.0, 1.0)
    cov_w = smoothstep(0.22, 0.70, cov)

    parts_w = region_weights(tex_sz, masks)
    hair_w = np.clip(parts_w['scalp'] + parts_w['brow'] + parts_w['beard'], 0.0, 1.0)
    skin_free = np.clip(1.0 - hair_w * 1.4, 0.0, 1.0)

    # Calibrate healthy Konami skin baseline from clean bare cheeks
    sk_ref = (cov > 0.55) & (bare > 0.60) & (hair_w < 0.15) & (eye_m < 0.1) & (lip_m < 0.1)
    if int(sk_ref.sum()) < 200:
        sk_ref = skin_free > 0.8
    if int(sk_ref.sum()) < 100:
        return base_srm_rgba
    ref_R = float(np.median(srm[..., 0][sk_ref]))
    ref_G = float(np.median(srm[..., 1][sk_ref]))
    tgt_R = float(np.clip(ref_R, 82.0, 142.0))
    tgt_G = float(np.clip(ref_G, 166.0, 198.0))

    R, G = srm[..., 0], srm[..., 1]
    # 1. Clean stale old-base brow/beard/glossy patches inside photo face & harmonize outer bare skin (0 specular seam!)
    R_lo = cv2.GaussianBlur(R, (0, 0), max(sz / 32.0, 4.0))
    G_lo = cv2.GaussianBlur(G, (0, 0), max(sz / 32.0, 4.0))
    # Inside photo: blend old SRM toward calibrated target while keeping mild macro shading
    in_w = cov_w * eye_prot
    R = R * (1.0 - 0.65 * in_w) + tgt_R * (0.65 * in_w)
    G = G * (1.0 - 0.65 * in_w) + tgt_G * (0.65 * in_w)
    # Outside photo (side cheeks, jaw, neck): bring broad skin specular/roughness gently to match front face
    out_w = (1.0 - cov_w) * skin_free * 0.55
    R = R + np.clip(tgt_R - R_lo, -38.0, 38.0) * out_w
    G = G + np.clip(tgt_G - G_lo, -38.0, 38.0) * out_w

    # 2. Subtle natural T-zone specular (forehead center + nose bridge/tip) in 3D space
    try:
        tri_id, bary = raster.uv_bake(uvs, tris, sz)
        ys_s, xs_s = np.nonzero(tri_id >= 0)
        pos_s = (bary[ys_s, xs_s][:, :, None] * verts[tris[tri_id[ys_s, xs_s]]]).sum(1)
        cx_s = float(np.median(pos_s[:, 0]))
        nose_tip = P[1] if np.isfinite(P[1]).all() else np.array([cx_s, np.median(pos_s[:, 1]), np.percentile(pos_s[:, 2], 95)])
        brow_y = float(np.nanmean(P[list(BROWS), 1]))
        nose_d = np.hypot((pos_s[:, 0] - nose_tip[0]) / 0.018, (pos_s[:, 1] - (nose_tip[1] + 0.012)) / 0.032)
        fh_d = np.hypot((pos_s[:, 0] - cx_s) / 0.042, (pos_s[:, 1] - (brow_y + 0.028)) / 0.022)
        tz = np.maximum(np.exp(-0.5 * nose_d * nose_d), 0.75 * np.exp(-0.5 * fh_d * fh_d))
        tz_map = np.zeros((sz, sz), np.float32)
        tz_map[ys_s, xs_s] = tz
        tz_map = cv2.GaussianBlur(tz_map, (0, 0), max(sz / 64.0, 2.5)) * cov_w * skin_free * eye_prot
        R += 14.0 * tz_map
        G -= 10.0 * tz_map
    except Exception:  # noqa: BLE001
        pass

    # 3. Micro-pore roughness modulation from photo luminance so specular catches skin pores naturally
    L = cv2.cvtColor(np.clip(tex_sz[..., :3], 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 0]
    hp = L - cv2.GaussianBlur(L, (0, 0), max(2.2 * sc, 1.2))
    hp_n = np.clip(hp / max(float(hp[sk_ref].std()), 0.4), -2.0, 2.0)
    R += hp_n * (5.5 * skin_free * cov_w * eye_prot)
    G -= hp_n * (4.5 * skin_free * cov_w * eye_prot)

    # 4. Photo lips: subtly smoother & more reflective than matte cheek skin
    lip_eff = lip_w * cov_w * (1.0 - hair_w)
    R += 12.0 * lip_eff
    G -= 18.0 * lip_eff

    # 5. Photo brows, scalp hair & painted beard: authentically matte (low spec, high roughness)
    matte_w = np.clip(np.maximum(hair_w, brow_w * cov_w * np.clip((55.0 - L) / 25.0, 0.0, 1.0)), 0.0, 1.0)
    R = R * (1.0 - 0.62 * matte_w) + 22.0 * (0.62 * matte_w)
    G = G * (1.0 - 0.68 * matte_w) + 216.0 * (0.68 * matte_w)

    srm[..., 0] = np.clip(R, 4.0, 225.0)
    srm[..., 1] = np.clip(G, 110.0, 240.0)
    return np.clip(srm + 0.5, 0, 255).astype(np.uint8)


def region_weights(tex_rgba, masks):
    """Painted hair weight per color set {'scalp', 'brow', 'beard'} (their sum: how much a texel is
    hair). masks: load_masks arrays ('eyes' left out; 'brows', 'beardzone' = beard.zone), any size;
    without them all of it is scalp. The base's alpha marks scalp hair and brows but not the
    moustache / beard (taken off the base, painted by the photo), so inside the brow and beard masks
    the colour test alone decides."""
    masks = masks or {}
    hw = hair_weight_for(tex_rgba, masks.get('eyes'))

    def up(k):
        if not masks or k not in masks:
            return np.zeros_like(hw)
        a = cv2.resize(np.asarray(masks[k], np.float32) / 255, hw.shape[::-1], interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(a, (0, 0), max(1.0, hw.shape[1] / 512))
    brow = up('brows')
    beard = up('beardzone') * (1 - brow)
    face = hw
    if brow.any() or beard.any():
        opaque = np.dstack([tex_rgba[:, :, :3], np.full(hw.shape, 255, np.uint8)])
        face = np.maximum(hw, hair_weight_for(opaque, masks.get('eyes')))
    return {'scalp': hw * (1 - brow - beard), 'brow': face * brow, 'beard': face * beard}


def hair_weight_for(tex_rgba, eyes=None):
    """hair_weight without the eyes (eye_mask, any size) - what the hair recolor uses."""
    hw = hair_weight(tex_rgba)
    if eyes is not None:
        e = cv2.resize(eyes.astype(np.float32) / 255, hw.shape[::-1], interpolation=cv2.INTER_LINEAR)
        hw *= 1 - cv2.GaussianBlur(e, (0, 0), max(1.0, hw.shape[1] / 512))
    return hw


MASKS = ('eyes', 'brows', 'beardzone', 'ears')


def load_masks(fitcache):
    """UV masks stored in a fitcache_<id>.npz, its path or its arrays (eye_mask, brow_mask, beard zone, ear_mask);
    {} for older builds. A build from before ear_mask gets its ears from its base."""
    try:
        z = fitcache if isinstance(fitcache, dict) else np.load(fitcache)
    except OSError:
        return {}
    out = {k: z[k] for k in MASKS if k in z}
    if 'ears' not in out and 'base_dir' in z and base_ears(str(z['base_dir'])) is not None:
        out['ears'] = base_ears(str(z['base_dir']))
    return out


EAR_REACH = 16   # px at 1024: the ear area reaches this far past the pinna (Witan's spot lies under the lobe)
EAR_SPOT = 300   # px at 1024: a dark pocket smaller than this is a spot and filled; the ear's folds are larger
EAR_DEPTH = 4    # L*: a shallower pocket is the skin's grain and stays
EAR_ROUND = 0.6  # a pocket's texels / (2 pi x its spread round its middle), 1 for a disc: below it the pocket is a
                 # fold's crease (straight or curved; an ellipse longer than 3:1) and stays
EAR_HAIR = 0.75  # an ear area more than this much painted hair by colour is left as it is


def ear_mask(uvs, tris, size=256):
    """(size, size) uint8 255 on the pinnae of a base with the Konami template's UVs (models/ear_shape.npz n_ear /
    p_ear, ears.py), None for any other base: where clean_ears looks."""
    import hairmatch
    ref = np.load(hairmatch.TEMPLATE_UV)
    uvs, tris = np.asarray(uvs, np.float64), np.asarray(tris)
    if not hairmatch.is_template(uvs, ref):
        return None
    m = np.load(hairmatch.TEMPLATE_UV.with_name('ear_shape.npz'))
    d = np.linalg.norm(uvs[:, None] - ref[None], axis=-1)
    j = d.argmin(1)
    ear = (d[np.arange(len(j)), j] < 1e-3) & np.isin(j, np.concatenate([m['n_ear'], m['p_ear']]))
    out = np.zeros((size, size), np.uint8)
    for t in tris[ear[tris].all(1)]:
        cv2.fillConvexPoly(out, np.round(uvs[t] * size).astype(np.int32), 255)
    return out


@functools.lru_cache(maxsize=8)
def base_ears(base_dir):
    """ear_mask of the base in `base_dir`, None when it is no template base or cannot be read (moved, gone)."""
    try:
        import base
        b = base.load(base_dir)
    except Exception:  # noqa: BLE001
        return None
    return ear_mask(b['uvs'], b['tris'])


def clean_ears(tex_rgba, ears):
    """The base's small dark spots on and round its ears filled (option ear_clean). In the pinnae (ear_mask) widened
    by EAR_REACH, hair left out, the dark pockets of L* rise level by level until they spill over (an area
    closing): a pocket stops once it holds EAR_SPOT texels, runs out of the area or is not round enough (EAR_ROUND:
    a fold's crease), so the folds stay. Pockets shallower than EAR_DEPTH are the skin's grain and stay too. A
    filled texel is painted in from the skin round it (cv2.inpaint), its L* at least the spill level, or the
    crease's level when it spilled into one; every other texel stays byte-identical. An ear painted over with
    hair (EAR_HAIR of it by colour) is left as it is."""
    h, size = tex_rgba.shape[:2]
    r = max(1, round(EAR_REACH * size / 1024))
    area = cv2.dilate((cv2.resize(ears, (size, h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    area &= hair_mask(tex_rgba) < 0.1
    n, comp, stats, _ = cv2.connectedComponentsWithStats(area.astype(np.uint8), connectivity=8)
    if n < 2:
        return tex_rgba
    # the alpha does not mark a donor's long hair painted over the ears (it is 0 there): the colour test does
    painted = hair_weight(np.dstack([tex_rgba[:, :, :3], np.full(area.shape, 255, np.uint8)])) > 0.5
    spot = EAR_SPOT * (size / 1024) ** 2
    out = tex_rgba.copy()
    for k in range(1, n):
        x, y, w, h = stats[k, :4]
        sl = (slice(max(y - 1, 0), y + h + 1), slice(max(x - 1, 0), x + w + 1))
        ar = comp[sl] == k
        if painted[sl][ar].mean() > EAR_HAIR:
            continue
        rgb = np.ascontiguousarray(tex_rgba[sl][:, :, :3])
        L = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[:, :, 0]
        f = np.where(ar, L, -np.inf)
        yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]].astype(np.float64)
        level = np.full(L.shape, np.nan, np.float32)
        into_fold = np.zeros(L.shape, bool)   # a pocket that spills into a crease fills to the crease's level
        for t in np.arange(np.floor(L[ar].min()), L[ar].max() + 0.5, 0.5):
            m, cc, st, _ = cv2.connectedComponentsWithStats((f <= t).astype(np.uint8), connectivity=8)
            cnt = np.maximum(st[:, cv2.CC_STAT_AREA], 1).astype(np.float64)
            mo = [np.bincount(cc.ravel(), v.ravel(), m) / cnt for v in (xx, yy, xx * xx, yy * yy)]
            spread = mo[2] - mo[0] ** 2 + mo[3] - mo[1] ** 2 + 1 / 6
            skin = cnt >= spot
            skin[np.unique(cc[~ar])] = True
            # from 50 texels on (at 1024): a spot's first few texels can be any shape
            fold = ~skin & (cnt < EAR_ROUND * 2 * np.pi * spread) & (cnt >= spot / 6)
            skin[0] = fold[0] = False
            now = (skin | fold)[cc] & np.isnan(level)
            level[now] = t
            into_fold[now] = fold[cc][now]
        depth = np.where(ar, level - L, 0)
        fill = depth > 0.5
        n2, pk, st2, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), connectivity=8)
        deep = np.zeros(n2, bool)
        np.maximum.at(deep, pk[fill], depth[fill] >= EAR_DEPTH)
        fill &= deep[pk]
        if not fill.any():
            continue
        rgb = cv2.inpaint(rgb, fill.astype(np.uint8), max(3, round(3 * size / 1024)), cv2.INPAINT_TELEA)
        new = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        new[:, :, 0] = np.where(into_fold, level, np.maximum(new[:, :, 0], np.nan_to_num(level)))
        rgb = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2RGB) * 255 + 0.5, 0, 255).astype(np.uint8)
        out[sl][fill, :3] = rgb[fill]
    return out


def adjust(tex_rgba, opts, masks=None):
    """face_bsm_alp color correction (sRGB 0..1 math, mirrored in viewport.py's shader): skin
    correction on the skin, hair recolor on painted hair (hair_weight without the eyes), one color
    set each for scalp hair, brows and moustache / beard (region_weights; masks from load_masks)."""
    o = options(opts)
    if not any(o[k] for k in POST + HAIR):
        return tex_rgba
    if o['ear_clean'] and (masks or {}).get('ears') is not None:
        tex_rgba = clean_ears(tex_rgba, masks['ears'])
    c = tex_rgba[:, :, :3].astype(np.float32) / 255
    a = c + o['brightness'] / 255
    a = (a - 0.5) * (1 + o['contrast'] / 100) + 0.5
    luma = a @ np.array([0.299, 0.587, 0.114], np.float32)
    a = luma[..., None] + (a - luma[..., None]) * (1 + o['saturation'] / 100)
    a[..., 0] += o['warmth'] / 255
    a[..., 2] -= o['warmth'] / 255
    parts = region_weights(tex_rgba, masks)
    hw = sum(parts.values())
    mixed = c + (np.clip(a, 0, 1) - c) * (1 - hw[:, :, None])
    for part, w in parts.items():
        po = part_opts(o, part)
        if any(po.values()):
            mixed = mixed + (hair_color(c, po) - c) * w[:, :, None]
    out = tex_rgba.copy()
    out[:, :, :3] = np.clip(mixed * 255 + 0.5, 0, 255).astype(np.uint8)
    if o.get('aging', 0) > 0:
        import aging
        out = aging.apply_albedo(out, o['aging'], masks=masks)
    return out


def seam_correct(photo, base, cover, valid, alpha=None):
    """Shift the photo layer by a smooth offset that makes it meet the base along the seam
    (where the photo fades out) and blends that offset inward: removes the ring of different
    lighting / skin tone at the forehead, jaw and sides."""
    size = cover.shape[0]
    # outer edge only: holes inside the face (eyes, nostrils, under the chin) would sample the
    # base's own features; texels where the base is painted hair would darken the forehead
    solid = (cover > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
    outside = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.02 * size * size])
    solid = (~outside).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    band = cv2.dilate(solid, k, iterations=max(2, size // 64)) & (1 - cv2.erode(solid, k, iterations=max(2, size // 64)))
    base8 = np.clip(base, 0, 255).astype(np.uint8)
    hair = hair_weight(np.dstack([base8, np.full(cover.shape, 255, np.uint8)]))
    if alpha is not None:  # the base's hair mask: light (blond / grey) painted hair counts too
        hair = np.maximum(hair, hair_weight(np.dstack([base8, alpha])))
    # base texels that are plain skin: not hair-ish and not in shadow (hairline, brows, ears)
    lab_b = cv2.cvtColor(np.clip(base, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab_p = cv2.cvtColor(np.clip(photo, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L_b = lab_b[:, :, 0]
    plain = (hair < 0.05) & (L_b > np.median(L_b[band.astype(bool)]) - 8.0) if band.any() else hair < 0.05
    # Sample ONLY well-covered interior-side seam pixels (cover > 0.38) whose photo colour is plausible skin
    # (never grazing white/blue/black studio background rims at cover=0.08..0.35 which injected huge -G/-B
    # RGB offsets = neon orange cheek blotches on white-background photos like camarda!).
    d_raw = lab_b - lab_p
    skin_like = (np.abs(d_raw[..., 0]) < 24.0) & (np.abs(d_raw[..., 1]) < 14.0) & (np.abs(d_raw[..., 2]) < 14.0)
    ring = (band.astype(bool) & (cover > 0.38) & valid & plain & skin_like).astype(np.float32)
    if ring.sum() < 50:
        ring = (band.astype(bool) & (cover > 0.25) & valid & plain).astype(np.float32)
    if ring.sum() < 50:
        return photo
    # Compute smooth seam offset in CIELAB (not raw RGB) and clamp chromatic shifts tightly (+-6 Lab)
    # so boundary lighting correction matches seam brightness cleanly without ever injecting colour casts!
    sig = size / 32
    den = cv2.GaussianBlur(ring, (0, 0), sig)
    off = cv2.GaussianBlur(d_raw * ring[..., None], (0, 0), sig) / np.maximum(den, 1e-4)[..., None]
    off[..., 0] = np.clip(off[..., 0], -16.0, 16.0)
    off[..., 1] = np.clip(off[..., 1], -6.0, 6.0)
    off[..., 2] = np.clip(off[..., 2], -6.0, 6.0)
    reach = np.clip(den / 0.12, 0, 1) ** 1.3
    out_lab = lab_p + off * reach[..., None]
    out_lab[..., 0] = np.clip(out_lab[..., 0], 0.0, 100.0)
    return np.clip(cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)


def lift_around(photo, base, base_rgba, cover, valid):
    """Seamless Whole-Head Lab Skin Tone Field: brings ALL non-hair base skin outside the photo
    (outer cheeks, jawline, ears, temples, nape, AND lower neck) smoothly to the photo's real skin
    tone — removing both the jaw color ring AND the horizontal neck tone break where a 1/3 cutoff
    used to revert back to the base's old tone! Preserves 100% of Konami's anatomical shading & pores.
    Uses skin-only normalized blur (`lo_num / lo_den`) excluding BOTH alpha & RGB-painted hair so
    jet-black scalp/temple hair never drags `lo` down and creates a glowing white halo at the hairline!"""
    size = cover.shape[0]
    solid = ((cover > 0.6) & valid).astype(np.uint8)
    opaque_b = np.dstack([np.clip(base, 0, 255).astype(np.uint8), np.full(cover.shape, 255, np.uint8)])
    hw = np.maximum(hair_weight(base_rgba), hair_weight(opaque_b))
    skin = np.clip(1.0 - hw, 0.0, 1.0).astype(np.float32)
    skin_blur_w = np.clip(1.0 - hw * 1.6, 0.0, 1.0).astype(np.float32)
    k = max(3, size // 12) | 1
    band = solid.astype(bool) & ~cv2.erode(solid, np.ones((k, k), np.uint8)).astype(bool) & (skin > 0.95)
    if band.sum() < 200:
        return np.zeros_like(base)
    lab = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    target = np.median(lab(photo)[band], axis=0)
    sig = size / 32
    lo_den = cv2.GaussianBlur(skin_blur_w, (0, 0), sig)
    lo = np.where(lo_den[..., None] > 0.05,
                  cv2.GaussianBlur(base * skin_blur_w[..., None], (0, 0), sig) / np.maximum(lo_den[..., None], 1e-4),
                  base)
    lifted = cv2.cvtColor(target[None, None].astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0] * 255
    # beyond the photo's outer edge only: holes in it (mouth, eyes) keep the base's lips and lids
    n, comp, stats, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
    outside = np.isin(comp, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.02 * size * size])
    d = cv2.distanceTransform((outside).astype(np.uint8), cv2.DIST_L2, 5)
    # Smoothly stays 1.0 near face seam and holds a cohesive 0.85 global floor across ears & entire neck
    # (never reverting to the base's mismatched neck tone at d = size / 3!)
    fade = (0.85 + 0.15 * (1.0 - smoothstep(0, size / 2.5, d))) * outside
    fade = cv2.GaussianBlur(fade.astype(np.float32), (0, 0), max(2.0, size / 256.0))
    return np.clip(lifted - lo, -42, 42) * (fade * skin * (1 - cover))[..., None]


def synthesize_side_skin(blended, base, base_rgba, cover, bare_skin, pos, nrm, ys, xs, ears=None):
    """Intelligent 1-Photo Side-Cheek, Jaw & Temple Texture Synthesis (fast CPU multi-scale exemplar!).
    When only a frontal photo is available, projects the player's OWN clean cheek pores, fine grain,
    and subtle complexion texture smoothly outward onto the outer cheeks, jawline, and temples up to
    the front of the ears (automatically skipping areas already covered by real 3/4 or 90-deg side
    photos where `cover > 0.72`!). Never hallucinates fake moles or alters ear/neck anatomy."""
    size = cover.shape[0]
    # Only run on clean bare skin inside the front-photo cheek region
    valid_cheek = (cover > 0.65) & (bare_skin > 0.65)
    if int(valid_cheek.sum()) < 800:
        return base
    # Build UV-space 3D position map for cheek sampling & side-face targeting
    y_map = np.full((size, size), np.nan, np.float32)
    x_map = np.full((size, size), np.nan, np.float32)
    z_map = np.full((size, size), np.nan, np.float32)
    y_map[ys, xs] = pos[:, 1]
    x_map[ys, xs] = pos[:, 0]
    z_map[ys, xs] = pos[:, 2]

    cx = float(np.median(pos[:, 0]))
    if ears is not None:
        ears_a = np.asarray(ears, float)
        ear_y = float(ears_a[:, 1].mean())
        ear_z = float(ears_a[:, 2].max())
        ear_half = max(float(abs(ears_a[0, 0] - ears_a[1, 0]) * 0.5), 0.055)
    else:
        ear_y = float(np.percentile(pos[:, 1], 55))
        ear_z = float(np.percentile(pos[:, 2], 45))
        ear_half = 0.068

    # Sample the player's own clean cheek detail (between ear_y - 4.5 cm and ear_y + 1.5 cm, laterally 2.4..5.6 cm)
    cheek_zone = (valid_cheek & np.isfinite(y_map)
                  & (y_map > ear_y - 0.045) & (y_map < ear_y + 0.015)
                  & (np.abs(x_map - cx) > 0.022) & (np.abs(x_map - cx) < ear_half * 0.88))
    if int(cheek_zone.sum()) < 400:
        cheek_zone = valid_cheek

    # Decompose real cheek into high-freq pores (~10 px) & mid-freq natural complexion (~36 px)
    sig_hf = max(size / 180.0, 2.5)
    sig_mf = max(size / 48.0, 8.0)
    p_f = blended.astype(np.float32)
    blur_hf = cv2.GaussianBlur(p_f, (0, 0), sig_hf)
    blur_mf = cv2.GaussianBlur(p_f, (0, 0), sig_mf)
    hf_photo = p_f - blur_hf
    mf_photo = blur_hf - blur_mf

    # Reject outlier moles / blemishes / specular glints before building the seamless cheek exemplar tile!
    hf_std = float(np.std(hf_photo[cheek_zone]))
    mf_std = float(np.std(mf_photo[cheek_zone]))
    if hf_std < 0.5:
        return base
    hf_clean = np.clip(hf_photo, -2.3 * hf_std, 2.3 * hf_std)
    mf_clean = np.clip(mf_photo, -2.0 * mf_std, 2.0 * mf_std)

    # Extract cleanest dense cheek square patch (left or right side with highest valid pixel count)
    patch_sz = max(48, min(144, size // 14))
    best_patch = None
    best_cov = 0
    cy_i, cx_i = np.nonzero(cheek_zone)
    # Try both left & right cheek centroids in UV space
    for side_m in (x_map < cx, x_map >= cx):
        sm = cheek_zone & side_m
        if int(sm.sum()) < 200:
            continue
        sy_i, sx_i = np.nonzero(sm)
        my, mx = int(np.median(sy_i)), int(np.median(sx_i))
        y0 = max(0, min(size - patch_sz, my - patch_sz // 2))
        x0 = max(0, min(size - patch_sz, mx - patch_sz // 2))
        sc = int(cheek_zone[y0:y0 + patch_sz, x0:x0 + patch_sz].sum())
        if sc > best_cov:
            best_cov = sc
            best_patch = (y0, x0)
    if best_patch is None or best_cov < (patch_sz * patch_sz) * 0.35:
        return base

    y0, x0 = best_patch
    # Fill any tiny invalid corners of the sampled patch smoothly with 0 detail
    pm = cheek_zone[y0:y0 + patch_sz, x0:x0 + patch_sz].astype(np.float32)[..., None]
    pm = cv2.GaussianBlur(pm, (0, 0), 3.0)[..., None] if pm.ndim == 3 else pm
    p_hf = hf_clean[y0:y0 + patch_sz, x0:x0 + patch_sz] * pm
    p_mf = mf_clean[y0:y0 + patch_sz, x0:x0 + patch_sz] * pm

    # Make a 100% seamless periodic 2x2 mirror-blended tile (ZERO visible grid seams at any angle!)
    def _tile_seamless(patch):
        # 2x2 mirror flip creates C1-continuous periodic texture with zero edge jump
        q = np.concatenate([
            np.concatenate([patch, patch[:, ::-1]], axis=1),
            np.concatenate([patch[::-1, :], patch[::-1, ::-1]], axis=1),
        ], axis=0)
        reps_y = (size // q.shape[0]) + 2
        reps_x = (size // q.shape[1]) + 2
        tiled = np.tile(q, (reps_y, reps_x, 1))[:size, :size]
        # Subtle multi-scale jitter shift blend breaks any subtle mirror symmetry!
        sh = np.roll(np.roll(tiled, patch_sz // 2, axis=0), patch_sz // 3, axis=1)
        return 0.65 * tiled + 0.35 * sh

    synth_hf = _tile_seamless(p_hf)
    synth_mf = _tile_seamless(p_mf)

    # Target mask: outer cheeks, side jawline, and temples (strictly bare non-hair skin, stopping cleanly
    # in front of ear cartilage and above the collar, and fading to 0 wherever real photo already covers!)
    skin_free = np.clip(1.0 - hair_weight(base_rgba) * 1.4, 0.0, 1.0)
    side_w = np.zeros((size, size), np.float32)
    in_side_3d = (
        smoothstep(ear_z - 0.008, ear_z + 0.014, pos[:, 2])                     # stop cleanly before ear cartilage
        * smoothstep(ear_y - 0.105, ear_y - 0.065, pos[:, 1])                   # down to lower jawline/upper side-neck
        * (1.0 - smoothstep(ear_y + 0.042, ear_y + 0.072, pos[:, 1]))           # up to upper temple
        * smoothstep(0.032, 0.056, np.abs(pos[:, 0] - cx))                      # lateral side-face & cheeks
    )
    side_w[ys, xs] = in_side_3d
    # Blend only outside core photo coverage (fades smoothly from 0 inside photo to 1 on side cheeks!)
    uncov_w = smoothstep(0.75, 0.18, cover)
    w_syn = cv2.GaussianBlur(side_w * uncov_w * skin_free, (0, 0), max(size / 128.0, 3.0))
    if float((w_syn > 0.1).sum()) < 200:
        return base

    # Replace base's generic smooth/mismatched pores on side cheeks with player's own cheek pores + complexion,
    # while keeping 100% of the base's smooth anatomical 3D shading (`base_lo`)!
    b_f = base.astype(np.float32)
    b_blur_hf = cv2.GaussianBlur(b_f, (0, 0), sig_hf)
    b_blur_mf = cv2.GaussianBlur(b_f, (0, 0), sig_mf)
    b_hf = b_f - b_blur_hf
    b_mf = b_blur_hf - b_blur_mf
    # Blend: 80% player's synthesized pores + 20% base fine structure; 45% player's complexion variation + 55% base mid-shading
    new_side = b_blur_mf + (0.55 * b_mf + 0.45 * synth_mf) + (0.20 * b_hf + 0.80 * synth_hf)
    out = b_f * (1.0 - w_syn[..., None]) + new_side * w_syn[..., None]
    return np.clip(out, 0.0, 255.0)


def neutralize_shadow_cast(blended, base, cover, bare_skin, pos, nrm, ys, xs):
    """Remove burnt orange-brown directional cast shadows on steep nose sidewalls and angled bare skin
    (works on BOTH template AND non-template UV bases, leaving lips, brows, eyes, nostrils, and beard untouched!).
    Combines:
      1. 3D bilateral (x, y) mirror shadow equalization across the nose bridge & inner face (so non-template
         UV bases like 127249 get the exact same one-sided nose shadow removal as template UV bases!).
      2. Warm-chroma neutralization for shadowed orange skin (identified by warm a*/b* > 10 so dark nostrils,
         brows, and beards are never touched!)."""
    size = cover.shape[0]
    sk_map = (cover > 0.45) & (bare_skin > 0.55)
    if int(sk_map.sum()) < 400:
        return blended
    lab_p = cv2.cvtColor(np.clip(blended, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab_b = cv2.cvtColor(np.clip(base, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)

    # Estimate clean lit bare cheek skin reference (upper 50% lightness of bare skin = unshadowed cheek/forehead)
    L_sk = lab_p[..., 0][sk_map]
    lit = sk_map & (lab_p[..., 0] >= np.percentile(L_sk, 45)) & (lab_p[..., 0] <= np.percentile(L_sk, 92))
    if int(lit.sum()) < 150:
        lit = sk_map
    ref_L, ref_a, ref_b = np.median(lab_p[lit], axis=0)

    # Identify steep nose sidewalls in 3D space (|x - cx| < 2.8 cm, sideways normal |nrm_x| > 0.25, NOT downward nostrils!)
    cx = float(np.median(pos[:, 0]))
    nose_side = np.zeros((size, size), np.float32)
    steep_nose = (np.abs(pos[:, 0] - cx) < 0.028) & (np.abs(nrm[:, 0]) > 0.25) & (nrm[:, 2] > 0.12) & (nrm[:, 1] > -0.22)
    nose_side[ys, xs] = (steep_nose * np.clip((np.abs(nrm[:, 0]) - 0.25) / 0.28, 0.0, 1.0)).astype(np.float32)
    nose_side = cv2.GaussianBlur(nose_side, (0, 0), max(size / 128.0, 3.0))

    # 3D Bilateral (x, y) Mirror Lightness & Chroma Equalizer over the nose & inner cheek (works on ANY UV layout!)
    # Builds a fast 64x64 binned map of mean Lab in 3D (x - cx, y) on the nose-side zone so a dark orange shadow on
    # one side of the nose (e.g. x=+16mm: L=36, b=29) is lifted cleanly toward its lit mirror (x=-16mm: L=46, b=25)!
    cov_v = cover[ys, xs]
    lab_v = lab_p[ys, xs]
    # Warm-skin test: shadowed orange/brown nose sidewalls keep high warm chroma (a>10, b>10) even down to
    # ref_L - 35 (e.g. Pablo's left nose-wall cast shadow L=25.6, a=24.8, b=24.0!); dark hair/nostrils don't!
    warm_v = (cov_v > 0.40) & (nrm[:, 1] > -0.22) & (nrm[:, 2] > 0.15) & (lab_v[:, 0] > ref_L - 35.0) & (lab_v[:, 1] > 10.0) & (lab_v[:, 2] > 10.0)
    nose_3d = warm_v & (np.abs(pos[:, 0] - cx) < 0.032) & (np.abs(nrm[:, 0]) > 0.18)
    mirror_L = np.zeros((size, size), np.float32)
    mirror_a = np.zeros((size, size), np.float32)
    mirror_b = np.zeros((size, size), np.float32)
    mirror_w = np.zeros((size, size), np.float32)
    if int(nose_3d.sum()) > 150:
        nx = pos[nose_3d, 0] - cx
        ny = pos[nose_3d, 1]
        y0, y1 = float(np.percentile(ny, 2)), float(np.percentile(ny, 98))
        if y1 - y0 > 0.015:
            G = 48
            gx = np.clip(((nx + 0.032) / 0.064 * G).astype(int), 0, G - 1)
            gy = np.clip(((ny - y0) / (y1 - y0) * G).astype(int), 0, G - 1)
            cnt = np.zeros((G, G), np.float32)
            gsum = np.zeros((G, G, 3), np.float32)
            np.add.at(cnt, (gy, gx), 1.0)
            np.add.at(gsum, (gy, gx), lab_v[nose_3d])
            ok_g = cnt > 2.0
            gmean = np.where(ok_g[..., None], gsum / np.maximum(cnt[..., None], 1.0), 0.0)
            gmean_mir = gmean[:, ::-1]
            ok_both = ok_g & ok_g[:, ::-1]
            # Smooth in 3D grid space so mirror delta has zero block artifacts
            dL_g = np.where(ok_both, np.clip(gmean_mir[..., 0] - gmean[..., 0], 0.0, 26.0), 0.0)
            da_g = np.where(ok_both, np.clip(gmean[..., 1] - gmean_mir[..., 1], 0.0, 12.0), 0.0)
            db_g = np.where(ok_both, np.clip(gmean[..., 2] - gmean_mir[..., 2], 0.0, 14.0), 0.0)
            dL_g = cv2.GaussianBlur(dL_g, (0, 0), 1.5)
            da_g = cv2.GaussianBlur(da_g, (0, 0), 1.5)
            db_g = cv2.GaussianBlur(db_g, (0, 0), 1.5)
            # Sample back at every nose_3d texel
            mirror_L[ys[nose_3d], xs[nose_3d]] = dL_g[gy, gx]
            mirror_a[ys[nose_3d], xs[nose_3d]] = da_g[gy, gx]
            mirror_b[ys[nose_3d], xs[nose_3d]] = db_g[gy, gx]
            mirror_w[ys[nose_3d], xs[nose_3d]] = 1.0
            sig_m = max(size / 128.0, 3.0)
            mirror_L = cv2.GaussianBlur(mirror_L, (0, 0), sig_m)
            mirror_a = cv2.GaussianBlur(mirror_a, (0, 0), sig_m)
            mirror_b = cv2.GaussianBlur(mirror_b, (0, 0), sig_m)
            mirror_w = cv2.GaussianBlur(mirror_w, (0, 0), sig_m)

    cov_w = np.clip((cover - 0.20) / 0.35, 0.0, 1.0)
    bare_w = cv2.GaussianBlur(np.clip((bare_skin - 0.25) / 0.45, 0.0, 1.0) * cov_w, (0, 0), max(size / 256.0, 2.0))
    # Warm-skin gate protects dark eyebrows/beards/nostrils (low chroma) while ALLOWING deep dark-brown nose shadows (L down to ref_L - 35)!
    warm_chroma = np.clip((np.minimum(lab_p[..., 1], lab_p[..., 2]) - 8.0) / 6.0, 0.0, 1.0)
    is_skin_L = np.maximum(
        np.clip((lab_p[..., 0] - (ref_L - 16.0)) / 6.0, 0.0, 1.0),
        np.clip((lab_p[..., 0] - (ref_L - 35.0)) / 6.0, 0.0, 1.0) * warm_chroma,
    )
    shadow_d = np.clip((ref_L - lab_p[..., 0] - 1.5) / 10.0, 0.0, 1.0)
    nose_w = np.clip(nose_side * cov_w * is_skin_L, 0.0, 1.0)
    zone_w = np.clip(np.maximum(0.95 * nose_w, 0.55 * shadow_d * bare_w * is_skin_L), 0.0, 0.95)

    out_lab = lab_p.copy()
    # 1. Apply 3D bilateral mirror equalization on shadowed nose side (kills asymmetric one-sided orange streaks!)
    mw = np.clip(mirror_w * cov_w * is_skin_L, 0.0, 1.0)
    out_lab[..., 0] += mirror_L * (0.82 * mw)
    out_lab[..., 1] -= mirror_a * (0.75 * mw)
    out_lab[..., 2] -= mirror_b * (0.85 * mw)

    # 2. Pull remaining excess warm orange/red chromaticity smoothly toward clean cheek chroma
    ex_a = np.maximum(out_lab[..., 1] - (ref_a + 0.3), 0.0)
    ex_b = np.maximum(out_lab[..., 2] - (ref_b + 0.3), 0.0)
    out_lab[..., 1] -= ex_a * (0.90 * zone_w)
    out_lab[..., 2] -= ex_b * (0.92 * zone_w)

    # 3. Gently lift any remaining deep cast shadow on steep nose sidewalls toward natural gentle nose shading
    target_nose_L = np.maximum(lab_b[..., 0] - 0.5, ref_L - 3.5)
    dark_cast = np.maximum(target_nose_L - out_lab[..., 0], 0.0)
    out_lab[..., 0] += dark_cast * (0.68 * nose_w)

    return np.clip(cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0, 255)


def dampen_specular_glare(blended, cover, bare_skin):
    """Remove chalky white studio flash reflections & sweaty micro-specular dots on forehead/nose/cheekbones
    (e.g. Teja, Witan, 701961) while keeping 100% of dark skin pores crisp (`L - L_lo < 0` untouched!).
    Runs BEFORE match_tone and mirror_gain while flash sheen retains its +L* / desaturated-chroma signature
    and before mirror_gain can copy one-sided forehead glare across both sides."""
    size = blended.shape[0]
    sk = (cover > 0.55) & (bare_skin > 0.65)
    if int(sk.sum()) < 400:
        return blended
    lab = cv2.cvtColor(np.clip(blended, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    L_vals = L[sk]
    # Anchor on clean mid-lit bare skin (p20..p68) so bright flash zones never pull ref_L upward
    mid = sk & (L >= np.percentile(L_vals, 20)) & (L <= np.percentile(L_vals, 68))
    if int(mid.sum()) < 150:
        mid = sk
    ref_L = float(np.median(L[mid]))
    ref_a = float(np.median(a[mid]))
    ref_b = float(np.median(b[mid]))
    ref_C = float(np.hypot(ref_a, ref_b))
    sig_hf = max(size / 256.0, 1.5)
    L_lo = cv2.GaussianBlur(L, (0, 0), sig_hf)
    C_lo = cv2.GaussianBlur(C, (0, 0), sig_hf)
    # Gate by photo cover + warm-skin chroma (never excludes upper forehead near hairline where skin_mask erodes,
    # while still skipping grey hair/sclera/background; dark brows/hair/lips naturally have L < ref_L -> 0 weight)
    warm_skin = smoothstep(1.0, 5.0, a) * smoothstep(1.0, 5.0, b)
    gate = cv2.GaussianBlur(
        (smoothstep(0.30, 0.60, cover) * warm_skin).astype(np.float32),
        (0, 0), max(size / 180.0, 2.0),
    )
    dL_lo = L_lo - ref_L
    desat_lo = smoothstep(0.95 * ref_C, 0.72 * ref_C, C_lo)
    glare_lo = np.clip(np.maximum(desat_lo * smoothstep(2.0, 6.0, dL_lo), smoothstep(4.5, 10.0, dL_lo)), 0.0, 1.0)
    w_lo = np.clip(glare_lo * gate, 0.0, 0.90)
    # Also damp positive bright sweaty micro-specular dots (`L - L_lo > 0`) inside bright glare zones,
    # leaving dark skin pores (`L - L_lo < 0`) 100% untouched!
    dL_px = L - ref_L
    desat_px = smoothstep(0.95 * ref_C, 0.72 * ref_C, C)
    spike = np.maximum(L - L_lo, 0.0)
    w_sp = np.clip(smoothstep(2.0, 6.0, dL_px) * np.maximum(desat_px, smoothstep(4.5, 9.5, dL_px)) * gate, 0.0, 0.80)
    if float(w_lo.max()) < 0.06 and float(w_sp.max()) < 0.06:
        return blended
    bright_ex = np.maximum(L_lo - (ref_L + 2.2), 0.0)
    w_c = np.maximum(w_lo, 0.70 * w_sp)
    out_lab = lab.copy()
    out_lab[..., 0] = np.clip(L - 0.78 * bright_ex * w_lo - 0.70 * spike * w_sp, 0.0, 100.0)
    out_lab[..., 1] = a + np.maximum(ref_a - a, 0.0) * (0.78 * w_c)
    out_lab[..., 2] = b + np.maximum(ref_b - b, 0.0) * (0.78 * w_c)
    return np.clip(cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0, 255)


def flatten_base_interior(base_rgb, base_rgba, cover):
    """Neutralize blotchy painted cheek blush, white forehead patches, and beard-removed chin shadows
    inside the base's interior face zone BEFORE tone-matching & multiband blending so uneven base colors
    (like modded 165709 or harsh 60744) never bleed into the player's face while ears/neck stay untouched.
    Uses skin-only normalized blur (`lo_num / lo_den`) so dark scalp hair never contaminates `lo_b` along
    the forehead/temple hairline and creates a bright white halo (Marukawa on base 158636)."""
    size = cover.shape[0]
    opaque_b = np.dstack([np.clip(base_rgb, 0, 255).astype(np.uint8), np.full(cover.shape, 255, np.uint8)])
    hw = np.maximum(hair_weight(base_rgba), hair_weight(opaque_b))
    skin_free = np.clip(1.0 - hw * 1.4, 0.0, 1.0).astype(np.float32)
    sk = (skin_free > 0.85) & (cover > 0.25)
    if int(sk.sum()) < 300:
        return base_rgb
    lab_b = cv2.cvtColor(np.clip(base_rgb, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    tgt = np.median(lab_b[sk], axis=0)
    sig = max(size / 28.0, 8.0)
    lo_den = cv2.GaussianBlur(skin_free, (0, 0), sig)
    lo_b = np.where(lo_den[..., None] > 0.08,
                    cv2.GaussianBlur(lab_b * skin_free[..., None], (0, 0), sig) / np.maximum(lo_den[..., None], 1e-4),
                    lab_b)
    in_w = cv2.GaussianBlur(smoothstep(0.05, 0.45, cover).astype(np.float32), (0, 0), max(size / 64.0, 4.0)) * skin_free
    out_lab = lab_b.copy()
    out_lab[..., 0] += (tgt[0] - lo_b[..., 0]) * (0.55 * in_w)
    out_lab[..., 1] += (tgt[1] - lo_b[..., 1]) * (0.80 * in_w)
    out_lab[..., 2] += (tgt[2] - lo_b[..., 2]) * (0.80 * in_w)
    out_lab[..., 0] = np.clip(out_lab[..., 0], 0.0, 100.0)
    return np.clip(cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0, 255)


def dampen_studio_cast(blended, cover, bare_skin, nrm, ys, xs):
    """Poin 2 (v1.0.1): Damp localized extreme orange/amber studio lighting reflections on bare cheeks &
    forehead (e.g. camarda's orange studio bounce: b=36..38, a=31..32 vs clean forehead b=24.7, a=23.7)
    while leaving clean skin, natural rosy pink blush (high a, low b like simon), lips, eyes, brows,
    nostrils, and beards 100% untouched. Operates solely on Lab (a, b) so skin pores stay crisp."""
    size = blended.shape[0]
    sk_map = (cover > 0.55) & (bare_skin > 0.65)
    if int(sk_map.sum()) < 400:
        return blended
    lab_p = cv2.cvtColor(np.clip(blended, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L_sk = lab_p[..., 0][sk_map]
    C_sk = np.hypot(lab_p[..., 1][sk_map], lab_p[..., 2][sk_map])
    # Anchor clean bare-skin reference on well-lit, non-spiked skin (<= 65th pct chroma) so two orange
    # cheeks never pull the skin reference upward!
    clean = (
        sk_map
        & (lab_p[..., 0] >= np.percentile(L_sk, 25))
        & (lab_p[..., 0] <= np.percentile(L_sk, 92))
        & (np.hypot(lab_p[..., 1], lab_p[..., 2]) <= np.percentile(C_sk, 65))
    )
    if int(clean.sum()) < 150:
        clean = sk_map
    ref_L, ref_a, ref_b = np.median(lab_p[clean], axis=0)

    # Deadzone safely clears normal warm skin (Julian/Syahrul/Pablo b<=26) and rosy pink cheeks (simon b<=20)
    b_lim = max(float(ref_b) + 2.4, 24.8)
    a_lim = max(float(ref_a) + 2.8, 26.8)
    ex_b = np.maximum(lab_p[..., 2] - b_lim, 0.0)
    # Only damp high `a` when paired with warm/orange `b` spike (protects natural pink blush with low `b`!)
    warm_gate = smoothstep(1.8, 4.8, lab_p[..., 2] - float(ref_b))
    ex_a = np.maximum(lab_p[..., 1] - a_lim, 0.0) * warm_gate
    if float(ex_b.max()) < 0.8 and float(ex_a.max()) < 0.8:
        return blended

    # Gate strictly to bare lit upward/forward-facing face skin (never touches lips, eyes, brows, nostrils, beards)
    cov_w = np.clip((cover - 0.30) / 0.35, 0.0, 1.0)
    bare_w = np.clip((bare_skin - 0.35) / 0.40, 0.0, 1.0)
    up_map = np.zeros((size, size), np.float32)
    up_map[ys, xs] = smoothstep(-0.30, -0.05, nrm[:, 1]).astype(np.float32)
    lit_w = np.clip((lab_p[..., 0] - (float(ref_L) - 14.0)) / 6.0, 0.0, 1.0)
    sig = max(size / 160.0, 2.0)
    gate = cv2.GaussianBlur((cov_w * bare_w * up_map * lit_w).astype(np.float32), (0, 0), sig)

    # Smooth the excess delta slightly so micro-scale skin texture & pores stay 100% sharp
    sig_d = max(size / 192.0, 1.8)
    da = cv2.GaussianBlur((ex_a * gate).astype(np.float32), (0, 0), sig_d)
    db = cv2.GaussianBlur((ex_b * gate).astype(np.float32), (0, 0), sig_d)
    # Gently lift matching dark-orange dip ONLY where orange excess is active (smooths burnt cheek patches!)
    dip_L = np.maximum(float(ref_L) - 1.5 - lab_p[..., 0], 0.0) * smoothstep(0.8, 3.5, ex_b)
    dL = cv2.GaussianBlur((dip_L * gate).astype(np.float32), (0, 0), sig_d)

    out_lab = lab_p.copy()
    out_lab[..., 0] = np.clip(out_lab[..., 0] + dL * 0.42, 0.0, 100.0)
    out_lab[..., 1] -= da * 0.85
    out_lab[..., 2] -= db * 0.88
    return np.clip(cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0, 255)


def multiband(a, b, mask, levels=5):
    """Laplacian-pyramid blend of a over b (HxWx3 float) with mask (HxW, 1 = a): broad colour
    mixes over a wide band, fine detail switches over a narrow one (no ghosted base features)."""
    ga, gb, gm = [a], [b], [mask]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1])); gb.append(cv2.pyrDown(gb[-1])); gm.append(cv2.pyrDown(gm[-1]))
    out = ga[-1] * gm[-1][..., None] + gb[-1] * (1 - gm[-1][..., None])
    for i in range(levels - 1, -1, -1):
        sz = (ga[i].shape[1], ga[i].shape[0])
        la = ga[i] - cv2.pyrUp(ga[i + 1], dstsize=sz)
        lb = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=sz)
        m = gm[i][..., None]
        out = cv2.pyrUp(out, dstsize=sz) + la * m + lb * (1 - m)
    return out


def visible(verts, tris, M, toward, pix, depth, shape_hw, tol=0.004):
    """Self-occlusion test from the photo's camera: z-buffer the mesh at <=512 px and keep the
    texels within `tol` metres of the nearest surface (a 3/4 photo's nose must not paint the far
    cheek)."""
    s = 512 / max(shape_hw)
    size = int(max(shape_hw) * s) + 1
    pv = np.hstack([verts, np.ones((len(verts), 1))]) @ M.T * s
    vd = verts @ toward
    tri_id, bary = raster.rasterize(pv[:, 0], pv[:, 1], vd, tris, size)
    z = np.full(tri_id.shape, -np.inf)
    yy, xx = np.nonzero(tri_id >= 0)
    z[yy, xx] = (bary[yy, xx] * vd[tris[tri_id[yy, xx]]]).sum(1)
    px = np.clip((pix * s).astype(int), 0, size - 1)
    return depth >= z[px[:, 1], px[:, 0]] - tol


BLEND_SHARPNESS = 12   # facing**k blend weight between photos (3 averaged them: double brows)
FRONT_PRIORITY = 4     # weight factor of the main (frontal) photo


# brows and eyes (MediaPipe ids): only the main photo paints near these. Two photos never line up
# to the millimetre there, and a second brow shows up as a ghost brow.
FEATURES = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
            33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
            263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]


def erase_eye_openings(rgb, lm):
    """Replace white sclera, iris, pupil, and catchlight strictly INSIDE the photo's eye openings
    (`facediff.EYE_CONTOURS`) with clean upper/lower eyelid skin extrapolated from just outside each lid rim.
    PES 2021 renders separate 3D eyeballs behind the eyelid opening; without this, any 1-3 px vertical
    eyelid-mesh overhang (or inner blinking fold) projects a duplicate white sclera / dark iris strip onto
    the upper eyelid UV skin above the real 3D eyeball. Leaves every pixel outside the eye opening untouched!"""
    if lm is None:
        return rgb
    import facediff
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32).copy()
    mask_all = np.zeros((h, w), np.float32)
    fill_all = out.copy()
    for contour in facediff.EYE_CONTOURS:
        pts = lm[contour, :2]
        if np.isnan(pts).any():
            continue
        eye_w = float(pts[:, 0].max() - pts[:, 0].min())
        eye_h = float(pts[:, 1].max() - pts[:, 1].min())
        if eye_w < 6.0 or eye_h < 2.0:
            continue
        poly = np.zeros((h, w), np.uint8)
        cv2.fillPoly(poly, [np.round(pts).astype(np.int32)], 1)
        # Tiny vertical-only expansion (~5.5% of eye width, min 2 px) catches the bright anti-aliased sclera edge
        # right along the lash line (even on small low-res photos!) without trimming horizontally into eye corners.
        pad_v = max(2, int(round(eye_w * 0.055)))
        k_v = np.ones((2 * pad_v + 1, 3), np.uint8)
        em = cv2.dilate(poly, k_v)
        xs = np.nonzero(em.any(0))[0]
        if len(xs) < 3:
            continue
        s_top = max(3, int(round(eye_h * 0.55)))
        g_top = max(1, int(round(eye_h * 0.12)))
        s_bot = max(3, int(round(eye_h * 0.50)))
        g_bot = max(1, int(round(eye_h * 0.10)))
        top_cols = np.zeros((len(xs), 3), np.float32)
        bot_cols = np.zeros((len(xs), 3), np.float32)
        y_bounds = []
        for idx_x, x in enumerate(xs):
            ys = np.nonzero(em[:, x])[0]
            y0, y1 = int(ys[0]), int(ys[-1])
            y_bounds.append((x, y0, y1))
            ta, tb = max(0, y0 - s_top), max(1, y0 - g_top)
            if tb <= ta:
                ta, tb = max(0, y0 - 2), max(1, y0)
            ba, bb = min(h - 1, y1 + 1 + g_bot), min(h, y1 + 1 + s_bot)
            if bb <= ba:
                ba, bb = min(h - 1, y1 + 1), min(h, y1 + 3)
            top_cols[idx_x] = np.median(out[ta:tb, x], axis=0)
            bot_cols[idx_x] = np.median(out[ba:bb, x], axis=0)
        # Smooth eyelid colors horizontally so stray eyelashes/highlights never create vertical streaks
        sig_x = max(1.2, eye_w * 0.08)
        top_cols = cv2.GaussianBlur(top_cols[None, :, :], (0, 0), sig_x, borderType=cv2.BORDER_REPLICATE)[0]
        bot_cols = cv2.GaussianBlur(bot_cols[None, :, :], (0, 0), sig_x, borderType=cv2.BORDER_REPLICATE)[0]
        for idx_x, (x, y0, y1) in enumerate(y_bounds):
            tc, bc = top_cols[idx_x], bot_cols[idx_x]
            span = max(y1 - y0, 1)
            t = np.linspace(0.0, 1.0, span + 1, dtype=np.float32)[:, None]
            # Subtle natural inner-lid shadow (~90%) near the upper lash fold, matching Konami's native eyelid rim
            rim_shade = 1.0 - 0.10 * np.sin(np.pi * t)
            fill_all[y0:y1 + 1, x] = (tc * (1.0 - t) + bc * t) * rim_shade
        # Soft feather right at the eyelid rim so transition to real outer eyelid skin is invisible
        fe = cv2.GaussianBlur(em.astype(np.float32), (0, 0), max(1.0, eye_w * 0.025))
        fe = np.maximum(fe, poly.astype(np.float32))
        mask_all = np.maximum(mask_all, np.clip(fe, 0.0, 1.0))
    if not (mask_all > 0.01).any():
        return rgb
    res = out * (1.0 - mask_all[..., None]) + fill_all * mask_all[..., None]
    return np.clip(res + 0.5, 0, 255).astype(np.uint8)


def neutralize_socket_shadows(rgb, lm):
    """Poin 2: Natural under-eye / tear-trough, under-nose philtrum, and gentle smile-fold shadow neutralization
    in photo space (Lab L_low ONLY — high-frequency skin pores, eyelashes, brows, nostrils, lips, and beards
    stay 100% crisp with ZERO waxy look!)."""
    if lm is None:
        return rgb
    import beard
    import facediff
    import mouth
    import shape
    h, w = rgb.shape[:2]
    face_w = float(abs(lm[454, 0] - lm[234, 0]))
    if face_w < 40.0:
        return rgb

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_full = lab[..., 0] * (100.0 / 255.0)
    a_full = lab[..., 1] - 128.0
    b_full = lab[..., 2] - 128.0

    # Clean lit mid-cheek reference (upper half of bare cheek skin = natural unshadowed skin tone)
    yy, xx = np.mgrid[0:h, 0:w]
    cheek_m = np.zeros((h, w), bool)
    for idx in beard.CHEEK_SAMPLE:
        cheek_m |= np.hypot(xx - lm[idx, 0], yy - lm[idx, 1]) < 0.055 * face_w
    if int(cheek_m.sum()) < 40:
        return rgb
    chk_L_vals = L_full[cheek_m]
    lit_c = cheek_m & (L_full >= np.percentile(chk_L_vals, 35)) & (L_full <= np.percentile(chk_L_vals, 90))
    if int(lit_c.sum()) < 20:
        lit_c = cheek_m
    ref_L = float(np.median(L_full[lit_c]))
    ref_b = float(np.median(b_full[lit_c]))

    # Smooth lighting vs high-frequency pores/strands (ONLY lift L_low so pores stay 100% sharp!)
    sig_lo = max(2.2, 0.038 * face_w)
    L_low = cv2.GaussianBlur(L_full, (0, 0), sig_lo)

    # Protection mask: eyelashes / eye openings, eyebrows, lips, nostrils, and real moustache/beard hair
    prot = np.zeros((h, w), np.uint8)
    for contour in facediff.EYE_CONTOURS:
        pts = lm[contour, :2]
        if not np.isnan(pts).any():
            cv2.fillPoly(prot, [np.round(pts).astype(np.int32)], 1)
    k_eye = max(3, int(round(0.022 * face_w))) | 1
    prot_eye = cv2.dilate(prot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_eye, k_eye)))

    prot_feat = np.zeros((h, w), np.uint8)
    brows = list(shape.BROWS)
    for grp in (brows[:10], brows[10:], shape.LIPS):
        pts = lm[grp, :2]
        if not np.isnan(pts).any():
            cv2.fillConvexPoly(prot_feat, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    # Protect actual nostril openings near nose wings without blocking philtrum directly below
    for ni in (98, 327, 240, 460):
        if not np.isnan(lm[ni, :2]).any():
            cv2.circle(prot_feat, (int(round(lm[ni, 0])), int(round(lm[ni, 1]))), max(2, int(round(0.018 * face_w))), 1, -1)
    k_f = max(3, int(round(0.016 * face_w))) | 1
    prot_feat = cv2.dilate(prot_feat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_f, k_f)))

    # Exclude real beard / moustache pixels so under-nose / smile-fold lift never washes out facial hair
    fur, *_ = beard.photo_beard(rgb, lm)
    fur_prot = np.clip((fur - 0.15) / 0.25, 0.0, 1.0)
    allow = (1.0 - cv2.GaussianBlur(np.maximum(prot_eye, prot_feat).astype(np.float32), (0, 0), max(1.2, 0.012 * face_w)))
    allow = np.clip(allow * (1.0 - fur_prot), 0.0, 1.0)

    # 1. Under-eye tear-trough & inner-orbital socket shadow crescent (left + right)
    eye_zone = np.zeros((h, w), np.float32)
    UNDER_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 243, 233, 232, 231, 230, 229, 228, 31, 226]
    UNDER_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 463, 453, 452, 451, 450, 449, 448, 261, 446]
    INNER_R = [133, 173, 157, 158, 159, 65, 55, 193, 243]
    INNER_L = [362, 398, 384, 385, 386, 295, 285, 417, 463]
    for grp in (UNDER_R, UNDER_L, INNER_R, INNER_L):
        pts = lm[grp, :2]
        if not np.isnan(pts).any():
            cv2.fillConvexPoly(eye_zone, cv2.convexHull(np.round(pts).astype(np.int32)), 1.0)
    eye_zone = cv2.GaussianBlur(eye_zone, (0, 0), max(2.0, 0.022 * face_w)) * allow

    # 2. Under-nose cast shadow on philtrum (between nose base & upper lip)
    nose_zone = np.zeros((h, w), np.float32)
    PHILTRUM = [97, 2, 326, 393, 269, 267, 0, 37, 39, 167]
    pts_ph = lm[PHILTRUM, :2]
    if not np.isnan(pts_ph).any():
        cv2.fillConvexPoly(nose_zone, cv2.convexHull(np.round(pts_ph).astype(np.int32)), 1.0)
    nose_zone = cv2.GaussianBlur(nose_zone, (0, 0), max(1.8, 0.020 * face_w)) * allow

    # 3. Gentle nasolabial smile-fold shadow relaxation (stronger when smiling, subtle on deep resting folds)
    fold_zone = np.zeros((h, w), np.float32)
    lift_sm, _ = mouth.smile(lm)
    eye_d = float(np.linalg.norm(lm[33, :2] - lm[263, :2]))
    if eye_d > 15.0:
        for fold in mouth.FOLDS:
            pts_fd = lm[fold, :2]
            if not np.isnan(pts_fd).any():
                cv2.polylines(fold_zone, [np.round(pts_fd).astype(np.int32)], False, 1.0,
                              max(3, int(round(0.11 * eye_d))), cv2.LINE_AA)
        fold_zone = cv2.GaussianBlur(fold_zone, (0, 0), max(1.8, 0.032 * eye_d)) * allow
    fold_k = float(np.clip((lift_sm - 0.005) / 0.028, 0.34, 0.62))

    # Compute strictly smooth-band shadow dips below natural cheek lightness (prevents double-shading under 3D light!)
    dip_eye = np.clip(ref_L - 2.4 - L_low, 0.0, 20.0)
    dip_nose = np.clip(ref_L - 3.6 - L_low, 0.0, 20.0)
    # Local crease dip for nasolabial folds (compare fine-smoothed L against broader cheek surround!)
    L_broad = cv2.GaussianBlur(L_full, (0, 0), max(4.0, 0.11 * max(eye_d, 20.0)))
    L_fold_s = cv2.GaussianBlur(L_full, (0, 0), max(1.2, 0.016 * max(eye_d, 20.0)))
    dip_fold = np.clip(L_broad - L_fold_s - 1.5, 0.0, 14.0)

    dL = np.clip(0.62 * dip_eye * eye_zone + 0.54 * dip_nose * nose_zone + fold_k * dip_fold * fold_zone, 0.0, 12.5)
    if float(dL.max()) < 0.35:
        return rgb

    # Subtle cool/purplish under-eye dark-circle warmth recovery ONLY where eye shadow is noticeably blue-shifted
    cool_b = np.clip(ref_b - 2.0 - cv2.GaussianBlur(b_full, (0, 0), sig_lo), 0.0, 10.0)
    db = cool_b * np.clip(dip_eye / 9.0, 0.0, 1.0) * eye_zone * 0.45

    out_lab = lab.copy()
    out_lab[..., 0] = np.clip(out_lab[..., 0] + dL * (255.0 / 100.0), 0.0, 255.0)
    out_lab[..., 2] = np.clip(out_lab[..., 2] + db, 0.0, 255.0)
    return cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def upsample_small_photo(rgb, lm):
    """Poin 2: Crisp Lanczos upsampling + gentle luminance detail-restore for small/soft photos (face_w < 340 px).
    Returns (enhanced_rgb, scale_factor). Clean HD photos (face_w >= 340 px) return (rgb, 1.0) untouched."""
    if lm is None:
        return rgb, 1.0
    face_w = float(abs(lm[454, 0] - lm[234, 0]))
    if face_w >= 340.0 or face_w < 32.0:
        return rgb, 1.0
    h, w = rgb.shape[:2]
    sc = float(np.clip(380.0 / face_w, 1.25, 2.5))
    # Cap output dimension safely so huge panoramic crops with tiny faces never allocate giant buffers
    max_dim = max(h, w)
    if max_dim * sc > 2400:
        sc = max(1.0, 2400.0 / max_dim)
    if sc <= 1.05:
        return rgb, 1.0
    src = rgb
    # Light edge-preserving bilateral de-block ONLY on tiny/compressed faces (< 200 px) before upscaling
    if face_w < 200.0:
        src = cv2.bilateralFilter(src, 5, 14, 14)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    up = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    # Gentle luminance-only unsharp detail restore (clamped to prevent halos around brows/lips/edges)
    lab = cv2.cvtColor(up, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    blur = cv2.GaussianBlur(L, (0, 0), 1.15)
    strength = float(np.clip((340.0 - face_w) / 220.0, 0.18, 0.36))
    detail = np.clip((L - blur) * strength, -12.0, 12.0)
    lab[..., 0] = np.clip(L + detail, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB), sc


def project(verts, uvs, tris, base_tex_rgba, photos, opts=None, features=None, ears=None, side_out=None):
    """photos: [{'rgb', 'lm' (all 468), 'vis' (bool 468), 'points' (mesh points of lm[vis])}] or,
    for side views, [{'rgb', 'lm': None, 'M' (2x4 camera), 'toward'}]; the first is the main frontal
    photo. Each photo is projected through its own camera, kept where the surface faces it, lies on
    the person's face skin and is not hidden; each later photo is first brought to the colours of
    the ones before it where they overlap (same skin, different exposure), then they are blended,
    favouring the one looking at each texel most directly; the result is pulled to the base skin
    tone once. features: 3D points (reshaped mesh) of the FEATURES landmarks: near them only the
    main photo paints. ears: the ear landmarks 234 / 454 on the reshaped mesh (2, 3): no photo paints behind the
    front of the ears - the segmenter counts a photo's ears as face skin, and they seldom sit where the base's do
    (a pale patch with hard edges on the ear). base_tex_rgba HxWx4 uint8 -> (new texture HxWx4 uint8, coverage HxW,
    bare photo skin HxW 0..1 for mirror_gain).
    Single-photo invariant: when len(photos) == 1, every step matches single-front output bit-for-bit."""
    o = options(opts)
    multi = len(photos) > 1
    size = base_tex_rgba.shape[0]
    tri_id, bary = raster.uv_bake(uvs, tris, size)
    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    W = bary[ys, xs][:, :, None]
    pos = (W * verts[tris[t]]).sum(1)
    nrm = (W * vertex_normals(verts, tris)[tris[t]]).sum(1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-20
    base = base_tex_rgba[:, :, :3].astype(np.float32)
    lo = o['side_limit'] / 100
    only_main = np.zeros((size, size), np.float32)
    only_main_side = np.zeros((size, size), np.float32)
    only_main_tight = np.zeros((size, size), np.float32)
    near_feat_v = None
    if features is not None and len(features):
        d2 = np.full(len(pos), np.inf)
        for q in np.asarray(features):
            d2 = np.minimum(d2, ((pos - q) ** 2).sum(1))
        d_feat = np.sqrt(d2)
        near_feat_v = 1.0 - smoothstep(0.012, 0.024, d_feat)
        only_main[ys, xs] = 1 - smoothstep(0.010, 0.024, d_feat)
        # Side views stay strictly clear of eyes & brows wherever the front photo covers them (0% ghost brows!),
        # while the tight 18 mm inner core protects eyelids/brows even at the edge without carving a C-shaped hole on the temple!
        only_main_side[ys, xs] = 1 - smoothstep(0.018, 0.036, d_feat)
        only_main_tight[ys, xs] = 1 - smoothstep(0.012, 0.020, d_feat)
    # the front-most of the two ear landmarks, for both sides: they can sit 7 mm apart in depth, and the deeper one
    # let the photo paint the edge of that ear (a pale dash)
    ear_z = None
    ear_cx = float(np.median(pos[:, 0]))
    ear_half = 0.068
    ear_y_mean = float(np.percentile(pos[:, 1], 55))
    if ears is not None:   # protect the full 3D ear + lower hanging ear lobe laterally without cutting the inner jaw/neck
        ears = np.asarray(ears, float)
        import beard
        ear_cx = float(ears[:, 0].mean())
        ear_half = max(float(abs(ears[0, 0] - ears[1, 0]) * 0.5), 0.055)
        ear_y_mean = float(ears[:, 1].mean())
        in_ear_y = pos[:, 1] > ear_y_mean - beard.EAR_LOBE
        in_lobe_cap = (pos[:, 1] > ear_y_mean - (beard.EAR_LOBE + 0.016)) & (
            np.abs(pos[:, 0] - ear_cx) > ear_half - 0.014
        )
        ear_z = np.where(in_ear_y | in_lobe_cap, ears[:, 2].max(), -10.0)   # -10 m: no limit (inf made the smoothstep NaN)
    base_hair_m = hair_weight(base_tex_rgba) if multi else None
    num = np.zeros_like(base)
    den = np.zeros((size, size), np.float32)
    skin_num = np.zeros((size, size), np.float32)
    uncovered = np.ones((size, size), np.float32)
    side_uncov = np.ones((size, size), np.float32)
    front_rgb = front_w = front_bw = None
    num_ex = np.zeros_like(base) if multi else None
    den_ex = np.zeros((size, size), np.float32) if multi else None
    uncov_ex = np.ones((size, size), np.float32) if multi else None
    for i, ph in enumerate(photos):
        rgb, lm = ph['rgb'], ph['lm']
        is_side = (i > 0) and ('front_z' in ph)
        is_back = (i > 0) and bool(ph.get('back'))
        if 'M' in ph:
            M, toward = ph['M'], np.asarray(ph['toward'], float)
        else:
            w_cam = None
            if 'vis' in ph and ph['vis'] is not None and lm is not None:
                vis_idx = np.nonzero(ph['vis'])[0]
                import mouth, shape
                core = set(list(shape.EYE_R) + list(shape.EYE_L) + list(shape.NOSE_WINGS) + [1, 2, 4, 5, 6, 19, 94] + mouth.LIPS)
                w_cam = np.where(np.isin(vis_idx, list(core)), 3.0, 1.0)
            M, toward = fit_camera(ph['points'], lm[ph['vis']], weights=w_cam)
        facing = nrm @ toward
        pix = np.hstack([pos, np.ones((len(pos), 1))]) @ M.T
        seen = visible(verts, tris, M, toward, pix, pos @ toward, rgb.shape[:2])
        mx = np.full((size, size), -1, np.float32)
        my = np.full((size, size), -1, np.float32)
        mx[ys, xs], my[ys, xs] = pix[:, 0], pix[:, 1]
        proj_rgb = erase_eye_openings(rgb, lm) if (lm is not None and not is_side and not is_back) else rgb
        if lm is not None and not is_side and not is_back:
            proj_rgb = neutralize_socket_shadows(proj_rgb, lm)
            proj_rgb, up_sc = upsample_small_photo(proj_rgb, lm)
            if up_sc > 1.01:
                photo = cv2.remap(proj_rgb.astype(np.float32), mx * np.float32(up_sc), my * np.float32(up_sc),
                                  cv2.INTER_LINEAR, borderValue=0)
            else:
                photo = cv2.remap(proj_rgb.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        else:
            photo = cv2.remap(proj_rgb.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        if is_back:
            pm = back_photo_mask(rgb)
        elif is_side:
            # 90-deg side view: balanced shrink (3% + 4% edge margin) keeps jaw/cheek/side-beard full while
            # staying strictly clear of grazing nose/lip silhouette & under-jaw collar shadow edges!
            pm = photo_mask(rgb, lm, o, neck=True, shrink_override=min(o['shrink'], 3.0))
            k = max(3, int(0.040 * np.sqrt(max(float((pm > 0.5).sum()), 1.0)))) | 1
            pm = cv2.erode(pm, np.ones((k, k), np.uint8))
        else:
            pm = photo_mask(rgb, lm, o, neck=i > 0 or o['photo_neck'] > 0)
            if 'front_z' in ph:  # defensive fallback if ever i==0 with front_z
                k = int(0.08 * np.sqrt((pm > 0.5).sum())) | 1
                pm = cv2.erode(pm, np.ones((k, k), np.uint8))
        mask = cv2.remap(pm, mx, my, cv2.INTER_LINEAR, borderValue=0)
        w = np.zeros((size, size), np.float32)
        if is_back:
            # Strictly lower bare back-of-neck skin (below ear/nape hairline & clear of scalp hair!)
            tz_b = float(ph.get('tragus_z', ear_z.max() - 0.025 if ear_z is not None else 0.08))
            ey_b = float(ph.get('ear_y', ear_y_mean))
            nape_3d = (
                smoothstep(0.25, 0.55, facing) * seen
                * smoothstep(tz_b - 0.012, tz_b - 0.026, pos[:, 2])
                * smoothstep(ey_b - 0.008, ey_b - 0.026, pos[:, 1])
            )
            w[ys, xs] = nape_3d
            w = cv2.GaussianBlur(w, (0, 0), max(size / 256.0, 3.0)) * mask * smoothstep(0.18, 0.04, base_hair_m)
        elif is_side and ('tragus_z' in ph):
            # True 3D ear tragus protection + central front-face shield + clean under-jaw shadow fade:
            # - Central front-face shield (`side_lat`: 0 inside nose/eyes/mouth/chin center, ramping 0->1 across
            #   mid-cheek 32..48 mm) ensures 90-deg side photos NEVER project grazing nose-ridge/lip/moustache
            #   artifacts onto the steep nose bridge or mouth corners!
            # - Symmetric tragus gate (`tz_s + 2..11 mm` on ear pinna, smoothly `tz_s - 4..+9 mm` below ear lobe)
            #   unlocks crisp rear cheek & jaw-angle texture without jumping back into dark under-ear neck shadows!
            # - Clean under-jaw fade (`jaw_up`) keeps downward-facing jaw shadows smoothly harmonized with the neck!
            tz_s = float(ph['tragus_z'])
            ey_s = float(ph.get('ear_y', ear_y_mean))
            in_pinna = (pos[:, 1] > ey_s - 0.034) & (np.abs(pos[:, 0] - ear_cx) > ear_half - 0.016)
            ear_gate = np.where(
                in_pinna,
                smoothstep(tz_s + 0.002, tz_s + 0.011, pos[:, 2]),
                smoothstep(tz_s - 0.004, tz_s + 0.009, pos[:, 2]),
            )
            eye_ref = max(float(ph.get('eye_half', 0.042)), 0.036)
            side_lat = smoothstep(eye_ref * 0.78, eye_ref * 1.18, np.abs(pos[:, 0] - ear_cx))
            jaw_up = smoothstep(-0.32, 0.05, nrm[:, 1])
            w[ys, xs] = smoothstep(lo, lo + 0.35, facing) * seen * ear_gate * side_lat * jaw_up
            w = cv2.GaussianBlur(w, (0, 0), max(size / 256.0, 3.0)) * mask
        else:
            # Keep v0.1.7's generous facing reach (lo <= 0.08) specifically around the curved outer brow ridge
            # & eye corners so long eyebrows stay crisp to the tip while cheeks/jaw keep `side_limit=18`!
            if near_feat_v is not None and i == 0:
                lo_eff = lo * (1.0 - near_feat_v) + min(lo, 0.08) * near_feat_v
                w[ys, xs] = smoothstep(lo_eff, lo_eff + 0.35, facing) * seen
            else:
                w[ys, xs] = smoothstep(lo, lo + 0.35, facing) * seen
            fz = ph.get('front_z', ear_z)   # face only, not the ears (side views also respect the 3D ear/lobe capsule!)
            if fz is not None and ear_z is not None and 'front_z' in ph:
                fz = np.maximum(fz, ear_z)
            if fz is not None:
                w[ys, xs] *= smoothstep(fz - 0.002, fz + 0.016, pos[:, 2])   # wide 18 mm transition in front of ears prevents cheek seam
            w = cv2.GaussianBlur(w, (0, 0), max(size / 256.0, 3.0)) * mask  # scale-aware softness on occlusion/ear edge
        if not (w > 0.5).any():
            continue
        if lm is not None and o['delight3d'] > 0:   # side views: their skin is half background-lit cheek, left as is
            nimg = np.zeros((size, size, 3), np.float32)
            nimg[ys, xs] = nrm
            sk = cv2.remap(skin_mask(rgb, lm), mx, my, cv2.INTER_LINEAR, borderValue=0) * (w > 0.5)
            import beard
            fur = cv2.GaussianBlur(beard.photo_beard(rgb, lm)[0].astype(np.float32), (0, 0), 2)
            fur = cv2.remap(np.clip(fur * 2, 0, 1), mx, my, cv2.INTER_LINEAR, borderValue=0)
            photo, _ = delight_sh(photo, nimg, sk, o['delight3d'] / 100, fur)
        photo = delight(photo, w, o['delight'] / 100)
        cur_bare = None
        if i > 0:
            sk_src = side_skin_mask(rgb, include_body=is_back) if lm is None else skin_mask(rgb, lm)
            cur_bare = cv2.remap(sk_src, mx, my, cv2.INTER_LINEAR, borderValue=0)
        both = (w > 0.5) & (den > 1e-6)
        if i > 0 and (both.sum() > 250 or (is_back and (den > 1e-6).sum() > 500)):
            # Multi-angle seamless CIELAB exposure & color match: anchor strictly on clean bare-skin overlap
            # (never skewed by side beards or dark shadow rims!) and propagate the smooth CIELAB lighting delta
            # across the ENTIRE side cheek via push_pull (eliminates the 25-px decay seam!).
            from texedit import push_pull
            acc = num / np.maximum(den, 1e-6)[..., None]
            prev_bare = skin_num / np.maximum(den, 1e-6)
            both_skin = (w > 0.35) & (den > 0.15) & (prev_bare > 0.45) & (cur_bare > 0.45)
            ref_ov = both_skin if int(both_skin.sum()) > 300 else both
            if int(ref_ov.sum()) > 250:
                photo = match_tone(photo, acc, ref_ov.astype(np.float32), 1.0, clamp_std=False)
                acc_lab = cv2.cvtColor(np.clip(acc, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
                ph_lab = cv2.cvtColor(np.clip(photo, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
                diff_lab = acc_lab - ph_lab
                diff_lab[..., 0] = np.clip(diff_lab[..., 0], -14.0, 14.0)
                diff_lab[..., 1] = np.clip(diff_lab[..., 1], -7.0, 7.0)
                diff_lab[..., 2] = np.clip(diff_lab[..., 2], -7.0, 7.0)
                sm = min(size, 256)
                dl_sm = cv2.resize(diff_lab, (sm, sm), interpolation=cv2.INTER_AREA)
                ov_sm = cv2.resize(ref_ov.astype(np.float32), (sm, sm), interpolation=cv2.INTER_AREA)
                k_ov = (ov_sm > 0.25).astype(np.float32)
                if k_ov.sum() > 20:
                    prop_sm = cv2.GaussianBlur(push_pull(dl_sm, k_ov), (0, 0), max(sm / 28.0, 3.0))
                    prop_lab = cv2.resize(prop_sm, (size, size), interpolation=cv2.INTER_LINEAR)
                    prop_lab[..., 0] = np.clip(prop_lab[..., 0], -14.0, 14.0)
                    prop_lab[..., 1] = np.clip(prop_lab[..., 1], -7.0, 7.0)
                    prop_lab[..., 2] = np.clip(prop_lab[..., 2], -7.0, 7.0)
                    # Apply full chromatic alignment to bare skin and L-only alignment to dark beard/hair!
                    sk_gate = np.clip(cur_bare * 1.5, 0.25, 1.0)[..., None]
                    out_lab = ph_lab.copy()
                    out_lab[..., 0] = np.clip(out_lab[..., 0] + prop_lab[..., 0], 0.0, 100.0)
                    out_lab[..., 1:] = out_lab[..., 1:] + prop_lab[..., 1:] * sk_gate
                    photo = np.clip(cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)
            elif is_back:
                # Match back-of-neck skin cleanly to the accumulated face/side-neck bare skin median in CIELAB
                b_sel = (w > 0.35) & (cur_bare > 0.45)
                a_sel = (den > 0.25) & (prev_bare > 0.55)
                if int(b_sel.sum()) > 100 and int(a_sel.sum()) > 300:
                    acc_lab = cv2.cvtColor(np.clip(acc, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
                    ph_lab = cv2.cvtColor(np.clip(photo, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
                    delta = np.median(acc_lab[a_sel], axis=0) - np.median(ph_lab[b_sel], axis=0)
                    delta = np.array([np.clip(delta[0], -18.0, 18.0), np.clip(delta[1], -8.0, 8.0), np.clip(delta[2], -8.0, 8.0)], np.float32)
                    ph_lab = ph_lab + delta[None, None, :]
                    ph_lab[..., 0] = np.clip(ph_lab[..., 0], 0.0, 100.0)
                    photo = np.clip(cv2.cvtColor(ph_lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)
        # nearly winner-take-all per texel: averaging two slightly misaligned photos doubles brows
        # and eyelids; the main photo gets priority so the middle of the face comes from one photo
        f = np.zeros((size, size), np.float32)
        exp_k = BLEND_SHARPNESS if i == 0 else 10   # smooth crossfade on lateral cheeks while front stays locked!
        f[ys, xs] = np.clip(facing, 0, 1) ** exp_k * (FRONT_PRIORITY if i == 0 else (0.55 if is_back else 1.0))
        if i == 0 or is_back:
            prot_m = 0.0
        elif is_side:
            # Block side view around eyes/brows ONLY where front photo actually covers them (+ tight 18 mm eyelid core),
            # so the outer lateral temple gets crisp 90-deg temple skin instead of a C-shaped flat push_pull hole!
            front_has = smoothstep(0.05, 0.45, front_w) if front_w is not None else 1.0
            prot_m = np.maximum(only_main_side * front_has, only_main_tight)
        else:
            prot_m = only_main
        w_eff = w * (1.0 - prot_m)
        bw = w_eff * (f + 1e-4)
        num += photo * bw[..., None]
        den += bw
        if multi:
            if i == 0:
                front_rgb, front_w, front_bw = photo.copy(), w.copy(), bw.copy()
            else:
                num_ex += photo * bw[..., None]
                den_ex += bw
                uncov_ex *= 1.0 - np.clip(w_eff, 0.0, 1.0)
        if i == 0:
            if lm is not None:
                skin_num += cv2.remap(skin_mask(rgb, lm), mx, my, cv2.INTER_LINEAR, borderValue=0) * bw
        elif cur_bare is not None:
            skin_num += cur_bare * bw
        uncovered *= 1.0 - np.clip(w_eff if i > 0 else w, 0.0, 1.0)
        if i > 0 and not is_back:
            side_uncov *= 1.0 - np.clip(w_eff, 0.0, 1.0)
    cover = 1 - uncovered
    if side_out is not None:
        side_out['side_cover'] = (1.0 - side_uncov).astype(np.float32) if multi else np.zeros((size, size), np.float32)
    valid = den > 1e-6
    if multi and front_rgb is not None and (den_ex > 1e-6).any():
        # Seamless 5-level Laplacian multiband blend between Front (i==0) and Side/3/4/Back (i>0) photos:
        # blends broad illumination/exposure over ~64 px (0% visible curved temple/cheekbone seam arc!)
        # while switching high-frequency skin pores, moles & beard strands crisply with ZERO ghosting!
        from texedit import push_pull
        ex_cov = 1.0 - uncov_ex
        ex_raw = np.where(den_ex[..., None] > 1e-6, num_ex / np.maximum(den_ex, 1e-6)[..., None], front_rgb)
        sm_mb = min(size, 512)
        f_ok = (front_w > 0.35) & (front_bw > 1e-5)
        e_ok = (ex_cov > 0.30) & (den_ex > 1e-5)
        if int(f_ok.sum()) > 300 and int(e_ok.sum()) > 300:
            f_ext = cv2.resize(
                push_pull(cv2.resize(front_rgb, (sm_mb, sm_mb), interpolation=cv2.INTER_AREA),
                          (cv2.resize(f_ok.astype(np.float32), (sm_mb, sm_mb), interpolation=cv2.INTER_AREA) > 0.4).astype(np.float32)),
                (size, size), interpolation=cv2.INTER_LINEAR,
            )
            e_ext = cv2.resize(
                push_pull(cv2.resize(ex_raw, (sm_mb, sm_mb), interpolation=cv2.INTER_AREA),
                          (cv2.resize(e_ok.astype(np.float32), (sm_mb, sm_mb), interpolation=cv2.INTER_AREA) > 0.4).astype(np.float32)),
                (size, size), interpolation=cv2.INTER_LINEAR,
            )
            fw_s = smoothstep(0.20, 0.50, front_w)[..., None]
            ew_s = smoothstep(0.18, 0.45, ex_cov)[..., None]
            front_full = front_rgb * fw_s + f_ext * (1.0 - fw_s)
            extra_full = ex_raw * ew_s + e_ext * (1.0 - ew_s)
            m_side = (den_ex / np.maximum(front_bw + den_ex, 1e-6)).astype(np.float32)
            m_side = cv2.GaussianBlur(m_side, (0, 0), max(size / 180.0, 2.0))
            mb_fs = np.clip(multiband(extra_full.astype(np.float32), front_full.astype(np.float32), m_side, levels=5), 0.0, 255.0)
            blended = np.where(valid[..., None], mb_fs, base)
        else:
            blended = np.where(valid[..., None], num / np.maximum(den, 1e-6)[..., None], base)
    else:
        blended = np.where(valid[..., None], num / np.maximum(den, 1e-6)[..., None], base)
    bare_skin = np.where(valid, skin_num / np.maximum(den, 1e-6), 0).astype(np.float32)
    blended = dampen_specular_glare(blended, cover, bare_skin)
    base = flatten_base_interior(base, base_tex_rgba, cover)
    blended = match_tone(blended, base, cover, o['skin_match'] / 100)
    blended = base_lowfreq(blended, base, cover, o['base_color'] / 100)
    blended = neutralize_shadow_cast(blended, base, cover, bare_skin, pos, nrm, ys, xs)
    base = base + lift_around(blended, base, base_tex_rgba, cover, valid) * (o['seam'] / 100)
    if o['seam'] > 0:
        base = synthesize_side_skin(blended, base, base_tex_rgba, cover, bare_skin, pos, nrm, ys, xs, ears=ears)
    plain = base * (1 - cover[..., None]) + blended * cover[..., None]
    amt = o['seam'] / 100
    if amt > 0:
        from texedit import push_pull
        fixed = np.where(valid[..., None], seam_correct(blended, base, cover, valid, base_tex_rgba[:, :, 3]), base)
        # Extrapolate clean interior photo pixels across the outer rim before Laplacian pyramid blending so
        # grazing / rim-shadowed edge pixels never bleed into coarse pyramid bands as a dark cheek/temple line.
        core = (cover > 0.35) & valid
        if core.sum() > 500:
            ext = push_pull(fixed.astype(np.float32), core.astype(np.float32))
            ext_w = smoothstep(0.20, 0.45, cover)[..., None]
            fixed = fixed * ext_w + ext * (1.0 - ext_w)
        # 4-level Laplacian pyramid keeps the transition strictly at the outer seam (~16-24 px) so base
        # colours/shadows never bleed back into the inner cheeks, nose, forehead, or chin!
        mb = multiband(fixed.astype(np.float32), base, smoothstep(0.12, 0.62, cover).astype(np.float32), levels=4)
        outer = smoothstep(0.0, 0.25, cv2.GaussianBlur((cover > 0.02).astype(np.float32), (0, 0), max(size / 48.0, 4.0)))
        mb = base + (mb - base) * outer[..., None]
        plain = plain + (mb - plain) * amt
    plain = dampen_studio_cast(plain, cover, bare_skin, nrm, ys, xs)
    out = base_tex_rgba.copy()
    out[:, :, :3] = np.clip(plain, 0, 255).astype(np.uint8)
    return out, cover, bare_skin
