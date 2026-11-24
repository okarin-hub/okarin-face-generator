"""Pick a hair donor for a photo: compare hair silhouettes and colors in a face-aligned frame.

Photo: MediaPipe multiclass segmenter gives a hair mask. Base: its hair meshes (everything in
hair_high.fmdl except the scalp skin) are projected with the same framing the library render
used, so the stored landmarks line up. Both masks are warped into one canonical frame (eyes
level, fixed eye spacing) and compared by IoU; hair color is compared in Lab.

index: python hairmatch.py index <library dir> [workers]     (needs library.py index first)
flag:  python hairmatch.py flag <library dir> [template face dir | template_uv.npy] [workers]
rank:  python hairmatch.py rank <library dir> <photo> [top]
"""
import base64
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np

MODEL = Path(__file__).with_name('models') / 'selfie_multiclass_256x256.tflite'
# skin UVs of a Konami template face (from samples/00000): the reference for flag_templates
TEMPLATE_UV = Path(__file__).with_name('models') / 'template_uv.npy'
HAIR_CLASS = 1
W, H = 96, 128                 # canonical frame
EYE_MID, EYE_GAP = (0.5 * W, 0.42 * H), 0.24 * W
RENDER = 768                   # library.py renders bases at this size with raster.render framing
# hair index format: 2 = painted scalp hair (fades, buzz cuts) counts in the silhouette, not only the
# hair meshes; 3 = hair drawn with a skin material (hairshape.skin_hair) counts too. Older records
# are indexed again. 4 = 3D moustache / beard cards left out (a bearded donor's silhouette had a ring
# round the chin, so it lost to the photo's hair mask, which never counts the beard).
INDEX_VERSION = 4
# score = mean of the silhouette IoU above the brows and beside / below them (hair hanging at the
# sides): one IoU over the whole frame is ruled by the big top area, so a buzz cut beat a photo's
# side hair
BROW_Y = int(EYE_MID[1] - 0.35 * EYE_GAP)
# ... and a third over the forehead between the eyes, up from the brows: where the hairline / fringe is. Inside
# the top area it is too small to count, so a buzz cut with an open forehead beat a photo's low fringe
FOREHEAD = (BROW_Y - int(0.9 * EYE_GAP), BROW_Y, int(EYE_MID[0] - 0.6 * EYE_GAP), int(EYE_MID[0] + 0.6 * EYE_GAP))
# shortcut: lit photo hair reads a little brighter than unlit strand textures; fixed offset
# (OpenCV Lab 0-255) from two photos vs look-alike bases (L 52 strands already render black in
# game). Re-estimate if light/dark picks drift. Lightness is the main hair-color cue, so it
# keeps full weight.
PHOTO_HAIR_L_BIAS = 5.0
DARK_L = 45.0  # (OpenCV Lab) hair this dark or darker counts as the same black / near-black
_seg = None


def eye_centers(lm):
    return lm[[33, 133]].mean(0)[:2], lm[[263, 362]].mean(0)[:2]


def to_canonical(lm):
    """2x3 affine: image pixels -> canonical frame, from the eye centers."""
    a, b = eye_centers(lm)
    d = b - a
    s = EYE_GAP / np.linalg.norm(d)
    ang = np.arctan2(d[1], d[0])
    c, si = np.cos(-ang) * s, np.sin(-ang) * s
    R = np.array([[c, -si], [si, c]])
    t = np.array(EYE_MID) - R @ ((a + b) / 2)
    return np.hstack([R, t[:, None]])


def segment_hair(rgb):
    return segment(rgb, HAIR_CLASS)


def segment(rgb, cls):
    """Confidence mask (H, W) float32 of one selfie_multiclass class."""
    global _seg
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if _seg is None:
        _seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)), output_confidence_masks=True))
    res = _seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[:, :, :3])))
    return res.confidence_masks[cls].numpy_view().reshape(rgb.shape[:2]).astype(np.float32)


def lab_median(pixels):
    lab = cv2.cvtColor(np.asarray(pixels, np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(float)
    return np.median(lab, axis=0)


def photo_features(rgb, lm):
    hair = segment_hair(rgb)
    A = to_canonical(lm)
    mask = cv2.warpAffine(hair, A, (W, H), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.ones(hair.shape, np.float32), A, (W, H), flags=cv2.INTER_NEAREST)
    sel = hair > 0.7
    color = lab_median(rgb[sel]) if sel.sum() > 200 else None
    return mask, valid, color


def base_features(rec):
    """Canonical hair silhouette + hair color for one indexed base."""
    import base
    import fpk
    import raster
    from fmdl import Fmdl
    face_dir = Path(rec['path'])
    lm = np.frombuffer(base64.b64decode(rec['lm']), np.float16).reshape(468, 3).astype(float)
    b = base.load(face_dir)
    v = b['verts']
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    scale = RENDER * (1 - 2 * 0.08) / (hi - lo).max()   # same framing as raster.render
    center = (lo + hi) / 2
    hair = Fmdl(fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    A = to_canonical(lm)
    S = 4                                                # supersampling, averaged down at the end

    def canon(p):
        px = np.stack([(p[:, 0] - center[0]) * scale + RENDER / 2,
                       RENDER / 2 - (p[:, 1] - center[1]) * scale], 1)
        return (px @ A[:, :2].T + A[:, 2]) * S

    # depth of the head skin seen from the front: hair behind it is hidden, like in a photo
    sk = canon(v)
    tri_id, bary = raster.rasterize_fast(sk[:, 0], sk[:, 1], v[:, 2], b['tris'], H * S)
    skin_z = np.full(tri_id.shape, -np.inf)
    ys, xs = np.nonzero(tri_id >= 0)
    skin_z[ys, xs] = (bary[ys, xs] * v[b['tris'][tri_id[ys, xs]], 2]).sum(1)

    mask = np.zeros((H * S, H * S), np.uint8)
    # hair painted on the scalp skin (short cuts and fades are often only texture): the front-most
    # skin texel is hair when texproj.hair_weight says so; above the brows, or beside the face (the
    # sides of a fade) - not the brows or a beard
    import texproj
    hw = texproj.hair_mask(b['tex'])
    th, tw = hw.shape

    def painted_at(tid, bry, py, px, uvs, tris):
        uv = (bry[py, px][:, :, None] * uvs[tris[tid[py, px]]]).sum(1)
        return hw[np.clip((uv[:, 1] % 1 * th).astype(int), 0, th - 1), np.clip((uv[:, 0] % 1 * tw).astype(int), 0, tw - 1)] > 0.5

    painted = painted_at(tri_id, bary, ys, xs, b['uvs'], b['tris'])
    # scalp = outside the inner face (hull of brows, eyes, nose, mouth) and above the nose: brows and a
    # beard never count, the temples and the sides of a fade do (the face oval reaches the ears, too far)
    import shape
    inner = list(shape.BROWS) + shape.EYE_R + shape.EYE_L + shape.NOSE_WINGS + shape.LIPS
    pts = (lm[inner, :2] @ A[:, :2].T + A[:, 2]) * S
    oval = np.zeros_like(mask)
    cv2.fillConvexPoly(oval, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    oval = cv2.dilate(oval, np.ones((3 * S, 3 * S), np.uint8))
    nose_y = (lm[2, :2] @ A[:, :2].T + A[:, 2])[1] * S
    scalp = (oval[ys, xs] == 0) & (ys < nose_y)
    mask[ys[painted & scalp], xs[painted & scalp]] = 1
    # head shells (in hair_high, textured with face_bsm_alp): many patch faces paint the sides and back
    # of a short cut there, the face mesh covering only the face
    for m in hair.meshes:
        if not m['material'].startswith('fox_head_shell'):
            continue
        p = np.array(hair.positions(m))
        c = canon(p)
        t = np.array(hair.faces(m))
        tid, bry = raster.rasterize_fast(c[:, 0], c[:, 1], p[:, 2], t, H * S)
        sy, sx = np.nonzero(tid >= 0)
        z = (bry[sy, sx] * p[t[tid[sy, sx]], 2]).sum(1)
        seen = z >= skin_z[sy, sx] - 0.002                       # not behind the face skin
        hit = painted_at(tid, bry, sy, sx, np.array(hair.uvs(m)), t) & seen & (oval[sy, sx] == 0) & (sy < nose_y)
        mask[sy[hit], sx[hit]] = 1
    import hairshape
    import hair as hair_mod
    from fit import back_project
    r = raster.render(v, b['uvs'], b['tris'], b['tex'], size=256, fast=True)
    P = back_project(r, lm * (256 / RENDER), v, b['tris'])        # 3D landmarks, as donorstyle.py
    for m in hair.meshes:
        # scalp skin and head shells wrap the whole head (some even the face): not hair
        if m['material'].startswith(('fox_skin_mat', 'fox_head_shell')) and                 not hairshape.skin_hair(m['material'], m['textures'].get('Base_Tex_SRGB', '')):
            continue
        p = np.array(hair.positions(m))
        c = canon(p)
        ci = np.round(c * 16).astype(np.int32)
        faces = np.array(hair.faces(m), int)
        if m['material'].startswith('fox_hair') and len(faces):
            faces = faces[hair_mod.beard_faces(p, faces, v, P) == 0]   # beard / moustache cards: not hair
        for t in faces:  # one by one: a multi-polygon fill cancels overlapping cards
            t = list(t)
            x, y = c[t].mean(0).astype(int)
            hidden = 0 <= x < H * S and 0 <= y < H * S and p[t, 2].mean() < skin_z[y, x] - 0.002
            if not hidden:
                cv2.fillConvexPoly(mask, ci[t], 1, shift=4)
    mask = mask[:H * S, :W * S]
    mask = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    return mask, hair_color(face_dir, hair, b['tex'])


def hair_color(face_dir, hair_fmdl, face_rgba):
    """Median Lab of hair strands from the hair texture (strand texels = high alpha); falls back
    to the hair-masked scalp paint of face_bsm_alp."""
    import ftex
    import hair as hair_mod
    for name, data in hair_mod.donor_textures(face_dir, hair_fmdl).items():
        if 'bsm' not in name:
            continue
        try:
            rgba = np.asarray(ftex.to_image(data).convert('RGBA'))
        except ValueError:
            continue
        sel = rgba[:, :, 3] > 128
        if sel.sum() > 1000:
            return lab_median(rgba[:, :, :3][sel][::7])
    sel = face_rgba[:, :, 3] > 160
    return lab_median(face_rgba[:, :, :3][sel]) if sel.sum() > 500 else None


COLOR_FILE = 'hair_color.jsonl'   # hair colour as seen on the donor's front render (visible_color), one line per base


def visible_color(face_dir, size=320):
    """Median Lab of the hair as it shows on the donor's front render above the brows (rendered with and without
    its hair cards: what changed is hair; below the brows a beard would count). The strand texture's median read
    a blonde donor as dark (137158: L 32 against 65 seen) - its recolour then did nothing and the face came out
    blonde - and another the other way (181563: 51 against 40). None without hair there."""
    import portrait
    parts = portrait.load_scene(face_dir)
    full, frame = portrait.render(parts, size=size)
    cards = [p for p in parts if p.get('fmdl') == 'hair_high.fmdl' and not p['opaque']]
    if not cards:
        return None
    bare, _ = portrait.render([p for p in parts if not any(p is c for c in cards)], size=size, frame=frame)
    changed = np.abs(full - bare).sum(-1) > 0.15
    changed[int(size * 0.42):] = False        # above the brows (portrait framing: nose tip at 0.57 of the height)
    sel = changed & (full[..., 3] > 0.6)
    if sel.sum() < 150:
        return None
    rgb = np.clip(full[..., :3][sel] / full[..., 3][sel][:, None] * 255, 0, 255).astype(np.uint8)
    return lab_median(rgb)


def _color_one(path):
    try:
        c = visible_color(Path(path))
        return {'path': path, 'lab': None if c is None else np.round(c, 1).tolist()}
    except Exception as e:  # noqa: BLE001 (a broken base: no colour, the index's own stays)
        return {'path': path, 'skip': f'{type(e).__name__}: {e}'[:120]}


def index_colors(lib, workers=None):
    """visible_color of every template base not done yet -> <lib>/hair_color.jsonl (hairmatch.py colors <lib>)."""
    import library
    out = Path(lib) / COLOR_FILE
    done = {library.norm(r['path']) for r in library._read(out)}
    ok = template_paths(lib)
    todo = [r['path'] for r in library.load(lib) if library.norm(r['path']) not in done
            and (ok is None or library.norm(r['path']) in ok)]
    print(f'{len(todo)} bases to go', flush=True)
    with Pool(workers or library.default_workers()) as pool, out.open('a') as f:
        for i, rec in enumerate(pool.imap_unordered(_color_one, todo, chunksize=8), 1):
            f.write(json.dumps(rec) + '\n')
            if i % 200 == 0:
                f.flush()
                print(f'{i}/{len(todo)}', flush=True)


def _visible_colors(lib):
    """{normalised path: Lab} from hair_color.jsonl ({} before it is built)."""
    import library
    return {library.norm(r['path']): r['lab'] for r in library._read(Path(lib) / COLOR_FILE) if r.get('lab')}


LOOK_FILE = 'hair_look.jsonl'   # the donor's hair as the segmenter reads its front render (donor_look)
# score = (1 - LOOK_W) x silhouette from the meshes + LOOK_W x silhouette as the segmenter reads the donor's render:
# the photo's mask comes from the segmenter, the meshes' from geometry - measured alike, as beard3d.py does
LOOK_W = 0.2


def photo_rule(mask):
    """Hair (bool) from a canonical segmenter mask: above the brows > 0.5, below > 0.25 (long hair hanging beside
    the face gets low confidence)."""
    upper = np.zeros(mask.shape, bool)
    upper[:BROW_Y] = True
    return np.where(upper, mask > 0.5, mask > 0.25)


def donor_look(face_dir):
    """The donor's canonical hair mask (bool) read from its front render exactly as a photo's is."""
    import landmarks
    import portrait
    rgb = portrait.as_photo(face_dir)
    return photo_rule(photo_features(rgb, landmarks.detect(rgb))[0])


def _look_one(path):
    try:
        return {'path': path, 'look': base64.b64encode(np.packbits(donor_look(Path(path)))).decode()}
    except Exception as e:  # noqa: BLE001 (a broken base: the mesh silhouette alone)
        return {'path': path, 'skip': f'{type(e).__name__}: {e}'[:120]}


def index_looks(lib, workers=None):
    """donor_look of every template base not done yet -> <lib>/hair_look.jsonl (hairmatch.py looks <lib>)."""
    import library
    out = Path(lib) / LOOK_FILE
    done = {library.norm(r['path']) for r in library._read(out)}
    ok = template_paths(lib)
    todo = [r['path'] for r in library.load(lib) if library.norm(r['path']) not in done
            and (ok is None or library.norm(r['path']) in ok)]
    print(f'{len(todo)} bases to go', flush=True)
    with Pool(workers or library.default_workers()) as pool, out.open('a') as f:
        for i, rec in enumerate(pool.imap_unordered(_look_one, todo, chunksize=8), 1):
            f.write(json.dumps(rec) + '\n')
            if i % 200 == 0:
                f.flush()
                print(f'{i}/{len(todo)}', flush=True)


def _unpack_mask(s):
    return np.unpackbits(np.frombuffer(base64.b64decode(s), np.uint8))[:W * H].reshape(H, W).astype(bool)


def _looks(lib):
    """{normalised path: packed look mask} from hair_look.jsonl ({} before it is built)."""
    import library
    return {library.norm(r['path']): r['look'] for r in library._read(Path(lib) / LOOK_FILE) if r.get('look')}


def _index_one(rec):
    try:
        mask, color = base_features(rec)
        return {'id': rec['id'], 'path': rec['path'], 'mask': base64.b64encode(np.packbits(mask > 0.5)).decode(),
                'color_lab': None if color is None else color.round(1).tolist(), 'v': INDEX_VERSION}
    except Exception as e:
        return {'id': rec['id'], 'path': rec['path'], 'skip': f'{type(e).__name__}: {e}'[:120]}


def index(lib, workers=None):
    import library
    out = Path(lib) / 'hair_index.jsonl'
    done = {library.norm(r['path']) for r in library._read(out) if r.get('v', 1) >= INDEX_VERSION}
    todo = [r for r in library.load(lib, everything=True) if library.norm(r['path']) not in done]
    print(f'{len(todo)} bases to go', flush=True)
    with Pool(workers or library.default_workers()) as pool, out.open('a') as f:
        for i, rec in enumerate(pool.imap_unordered(_index_one, todo, chunksize=8), 1):
            f.write(json.dumps(rec) + '\n')
            if i % 200 == 0:
                f.flush()
                print(f'{i}/{len(todo)}', flush=True)


def skin_uvs(face_dir):
    """UVs of face_high's skin meshes, straight from the FMDL (no texture decoding)."""
    import fpk
    from fmdl import Fmdl
    fm = Fmdl(fpk.files((Path(face_dir) / '#Win' / 'face.fpk').read_bytes())['face_high.fmdl'])
    return np.array([uv for m in fm.meshes if m['material'] == 'fox_skin_mat' for uv in fm.uvs(m)])


def is_template(uvs, ref):
    """Same UV layout as the Konami template, in both directions (hair transfer needs it)."""
    if len(uvs) < 0.9 * len(ref) or len(uvs) > 1.1 * len(ref):
        return False
    d = np.linalg.norm(uvs[:, None] - ref[None], axis=-1)
    return bool(np.percentile(d.min(1), 95) < 1e-3 and np.percentile(d.min(0), 95) < 1e-3)


def _flag_one(args):
    import library
    rec, ref = args
    try:
        return library.norm(rec['path']), is_template(skin_uvs(rec['path']), ref)
    except Exception:
        return library.norm(rec['path']), False


def flag_templates(lib, ref=TEMPLATE_UV, workers=None):
    """Update <lib>/uv_template.json {normalized face folder: bool} for folders not flagged yet;
    ref is a known template face folder or a saved template_uv.npy."""
    import library
    f = Path(lib) / 'uv_template.json'
    flags = json.loads(f.read_text()) if f.exists() else {}
    ref = np.load(ref) if str(ref).endswith('.npy') else skin_uvs(ref)
    np.save(Path(lib) / 'template_uv.npy', ref)
    recs = [r for r in library.load(lib, everything=True) if library.norm(r['path']) not in flags]
    with Pool(workers or library.default_workers()) as pool:
        flags.update(pool.imap_unordered(_flag_one, [(r, ref) for r in recs], chunksize=32))
    f.write_text(json.dumps(flags))
    return flags


def template_paths(lib):
    """Normalized folders of template-UV bases (only they can donate hair), None if unflagged."""
    f = Path(lib) / 'uv_template.json'
    return {p for p, ok in json.loads(f.read_text()).items() if ok} if f.exists() else None


def rank(lib, rgb, lm, top=10, color_weight=0.3, exclude=()):  # colour: the hair sliders recolour; shape cannot be
    import library
    ok = template_paths(lib)  # only template-UV heads can donate hair (see hair.py)
    paths = {library.norm(r['path']): r for r in library.load(lib)
             if r['id'] not in exclude and (ok is None or library.norm(r['path']) in ok)}
    mask, valid, color = photo_features(rgb, lm)
    v = valid > 0.5  # ignore canonical pixels outside the photo (cropped hair)
    upper = v.copy()
    upper[BROW_Y:] = False
    # long hair hanging beside the face / neck (often pulled back, curly, thin) gets low confidence from the
    # segmenter: below the brows a lower bar, or it was dropped and a buzz cut matched "no hair there"
    pm = photo_rule(mask)
    fore = np.zeros_like(v)
    y0, y1, x0, x1 = FOREHEAD
    fore[y0:y1, x0:x1] = v[y0:y1, x0:x1]
    zones = (upper, v & ~upper, fore)

    def iou(a, b, z):
        u = ((a | b) & z).sum()
        if u < 20 and (a & z).sum() < 6:  # no hair there on either side: a match (not when the photo has some:
            return 1.0                    # a little hair by the ears is long hair pulled back)
        if z is zones[1] and HAIR_LEN == 'long':
            # long by hand: hair tied / slicked back, or cut off with the background, hides what hangs beside the
            # face - only the photo's own side hair has to be covered (Rabiot: the loose long donors were #800)
            return (a & b & z).sum() / max((a & z).sum(), 1) if (a & z).sum() >= 6 else 1.0
        return (a & b & z).sum() / max(u, 1)
    rows = []
    latest = {library.norm(r['path']): r for r in library._read(Path(lib) / 'hair_index.jsonl')}  # re-indexed: last wins
    seen = _visible_colors(lib)   # the colour the donor shows; the strand texture's median where not built yet
    looks = _looks(lib) if LOOK_W else {}
    for k, c in seen.items():
        if k in latest:
            latest[k] = {**latest[k], 'color_lab': c}
    for key, r in latest.items():
        if 'mask' not in r or key not in paths:
            continue
        bm = _unpack_mask(r['mask'])
        score = np.mean([iou(pm, bm, z) for z in zones])
        if key in looks:
            lk = _unpack_mask(looks[key])
            score = (1 - LOOK_W) * score + LOOK_W * np.mean([iou(pm, lk, z) for z in zones])
        cd = 0.0
        if color is not None and r['color_lab']:
            d = np.array(r['color_lab'], float) - (color - [PHOTO_HAIR_L_BIAS, 0, 0])
            # dark hair is dark: black strands (L ~17) and lit black hair in a photo (L ~40) are one colour
            d[0] = max(r['color_lab'][0], DARK_L) - max(color[0] - PHOTO_HAIR_L_BIAS, DARK_L)
            cd = float(np.linalg.norm(d) / 100)
        rows.append((score - color_weight * cd, score, cd, key))
    # nothing hangs beside the face in the photo: a donor with long hair tied back matched it from the front, and
    # showed a ponytail. Unless the length is said by hand (Panjang = long hair tied / slicked back)
    side = pm[:, :30].sum(1) + pm[:, 66:].sum(1)
    reach = np.nonzero(side >= 3)[0]
    short_photo = HAIR_LEN is None and (np.percentile(reach, 95) if len(reach) else 0) < SHORT_SIDE_ROW
    if HAIR_TYPE or HAIR_LEN or short_photo:  # donors of another kind (donorstyle categories) drop back, all of them
        style = _style_of(lib)

        def penalty(path):
            curly, length = style(path)
            p = 0.0
            if HAIR_TYPE and curly is not None:
                p += MANUAL_PENALTY * ((HAIR_TYPE == 'curly') != curly)
            if HAIR_LEN and length:
                p += MANUAL_PENALTY * (length not in LEN_GROUPS[HAIR_LEN])
            if short_photo and length == 'long':
                p += LONG_PENALTY
            return p
        rows = [(t - penalty(paths[k]['path']), s, cd, k) for t, s, cd, k in rows]
    rows.sort(reverse=True)
    # hair type: straight in the photo -> curly / braided / twisted donors drop back, and the other way round
    # (the silhouette alone took braids for long straight hair pulled back)
    if HAIR_TYPE:
        ph = {'straight': 1.0, 'curly': 0.0}.get(HAIR_TYPE)
    else:
        ph = photo_type(rgb, lm)
    cache = _type_cache(lib)
    typed = []
    for total, s, cd, key in rows[:max(40, top)]:
        st = strand_straightness(paths[key]['path'], cache)
        # "straight" said by hand is sure: donors between the bars (braids, dreadlocks 0.62-0.68) are not straight
        bar = STRAIGHT_DONOR if HAIR_TYPE == 'straight' else CURLY_DONOR
        clash = st is not None and ph is not None and ((ph > STRAIGHT_PHOTO and st < bar) or
                                                       (ph < CURLY_PHOTO and st > STRAIGHT_DONOR))
        typed.append((total - TYPE_PENALTY * clash, s, cd, key))
    _type_cache(lib, cache)
    rows = sorted(typed, reverse=True) + rows[len(typed):]
    return [{'id': paths[k]['id'], 'path': paths[k]['path'], 'iou': round(float(s), 3),
             'color_dist': round(cd * 100, 1), 'recolor': recolor_to(latest[k].get('color_lab'), color)}
            for _, s, cd, k in rows[:top]], mask


def _lab_to_rgb(lab):
    return cv2.cvtColor(np.array([[lab]], np.uint8), cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32) / 255


SCALP_MAX = 30   # most brightness / saturation put on the painted scalp hair (recolor_to)


def recolor_to(donor_lab, photo_lab):
    """Hair colour slider values (texproj hair_* and scalp_*: bright, sat, hue) that bring the donor's strand colour
    to the photo's hair colour, through texproj.hair_color itself; {} when unknown or both near-black. Colour weighs
    less in the ranking (0.3) because of this: the shape is the donor's, the colour the photo's."""
    import texproj
    if donor_lab is None or photo_lab is None:
        return {}
    want = np.array(photo_lab, float) - [PHOTO_HAIR_L_BIAS, 0, 0]
    # both near-black: nothing to do - unless the donor is dark but coloured (auburn 181563: L 41 at chroma 14 stayed
    # brown on black-haired Arema); black hair is grey-ish, chroma < 8
    if donor_lab[0] <= DARK_L and want[0] <= DARK_L and np.hypot(donor_lab[1] - 128, donor_lab[2] - 128) < 8:
        return {}
    src, dst = _lab_to_rgb(donor_lab), _lab_to_rgb(np.clip(want, 0, 255))
    e1, e2 = np.array([1, -1, 0]) / np.sqrt(2), np.array([1, 1, -2]) / np.sqrt(6)

    def hue(c):  # angle about the grey axis, the axis hair_color's hue rotates about
        v = c - c.mean()
        return np.degrees(np.arctan2(v @ e2, v @ e1)), np.linalg.norm(v)
    (ha, ca), (hb, cb) = hue(src), hue(dst)
    h = 0.0
    if ca > 0.03 and cb > 0.03:
        h = float(np.clip((hb - ha + 180) % 360 - 180, -90, 90))
        if hue(texproj.hair_color(src, {'hair_bright': 0, 'hair_sat': 0, 'hair_hue': h}))[0] - hb >                 hue(texproj.hair_color(src, {'hair_bright': 0, 'hair_sat': 0, 'hair_hue': -h}))[0] - hb:
            h = -h                                   # the rotation runs the other way round
    target = cv2.cvtColor(dst[None, None].astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]
    best = (np.inf, 0, 0)
    for b in range(-60, 101, 4):
        for sat in range(-90, 81, 10):
            got = texproj.hair_color(src, {'hair_bright': b, 'hair_sat': sat, 'hair_hue': h})
            d = np.linalg.norm(cv2.cvtColor(got[None, None].astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0] - target)
            if d < best[0]:
                best = (d, b, sat)
    _, b, sat = best
    out = {'bright': b, 'sat': sat, 'hue': int(round(h))}
    rec = {f'{part}_{k}': v for part in ('hair', 'scalp') for k, v in out.items() if v}
    for k in ('scalp_bright', 'scalp_sat'):   # painted scalp hair is strands over skin: lifted twice as light, the
        if k in rec:                          # skin in its soft edge came out a pale / orange line round the
            rec[k] = min(rec[k], SCALP_MAX)   # hairline (QC, Camarda: +100 / +70); the cards take the full change
    return rec


# straightness = how aligned the strands are (structure-tensor coherence, 0..1). Donors (their strand atlas):
# curls, braids, twists 0.33-0.41, cornrows 0.55, straight 0.69-0.94. Photos of straight hair read 0.72-0.86;
# shortcut: no curly photo was at hand to set CURLY_PHOTO, it is a guess - check it on curly / afro photos.
STRAIGHT_PHOTO, CURLY_PHOTO = 0.75, 0.55  # 0.75: dev/tune_rank.py, leave-one-out MRR 0.27 -> 0.33
# 0.6: braids / cornrows (0.5-0.6) are curly too; at 0.5 they passed for straight and a straight-haired photo got
# cornrows (adi: 173573, 0.546)
STRAIGHT_DONOR, CURLY_DONOR = 0.7, 0.6
TYPE_PENALTY = 0.15
TYPE_CACHE = 'hair_type.json'
HAIR_TYPE = None  # 'straight' / 'curly' set by hand (fit.py --hairtype): the photo's own reading is not used
# 'short' / 'medium' / 'long' set by hand (fit.py --hairlen): long hair pulled back or tied looks short from the front
HAIR_LEN = None
LEN_GROUPS = {'short': ('bald', 'buzz', 'short'), 'medium': ('medium',), 'long': ('long',)}
MANUAL_PENALTY = 0.3  # per mismatch (type, length); silhouette scores span ~0.3-0.8
# lowest side-hair row of the photo (canonical 96x128, eyes at 54) below which hair hangs beside the face: short
# cuts in the test set end at 49-59, medium / long loose hair at 65-95 (long hair tied back: 51, say it by hand)
SHORT_SIDE_ROW = 62
LONG_PENALTY = 0.15  # long donors when the photo shows short sides


def _style_of(lib):
    """-> f(donor path) = (curly or None, length or None) from the donor categories (donorstyle.py) with the picker's
    corrections; None = unknown. Curly = the picker's 'Keriting / kepang / gimbal'."""
    import donorstyle
    import library
    styles = donorstyle.load(lib)
    f = Path(lib) / donorstyle.OVERRIDES
    fixed = json.loads(f.read_text()) if f.exists() else {}

    def of(path):
        k = library.norm(path)
        st, ov = styles.get(k), fixed.get(k, {}).get('hair')
        if st is None and ov is None:
            return None, None
        st = st or {}
        return ov == 'curly' or bool(st.get('curly')), ov if ov in donorstyle.HAIR else st.get('hair')
    return of


def _coherence(gray, mask, sigma=2.0):
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), sigma) for a in (gx * gx, gy * gy, gx * gy))
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(tr, 1e-6)
    w = tr * mask
    return float((coh * w).sum() / w.sum()) if w.sum() > 1e-6 else None


# curls / braids / twists seen by a small AI model: DINOv2-small (Apache-2.0, int8 ONNX, CPU) on the photo's hair
# alone, aligned on the face, then a linear probe trained on the library's own donors (their renders, labelled curly
# by strand_straightness < 0.5; dev/hair_ai.py). Test set: 4 of 5 curly photos >= 0.6 (cisse, 238282, 701961,
# p270039), no straight one (max 0.55); the strand coherence read 238282 / 701961 as unsure, images (1) as straight.
AI_MODEL = Path(__file__).with_name('models') / 'dinov2_small_q.onnx'
AI_PROBE = Path(__file__).with_name('models') / 'curly_probe.npz'
CURLY_AI = 0.6
_ai = None


def hair_only(rgb, lm, k=3, size=224):
    """(size, size, 3) uint8: the photo's hair on grey in the canonical frame (k x), face / body / background out."""
    A = to_canonical(lm) * k
    w, h = W * k, H * k
    img = cv2.warpAffine(rgb, A, (w, h), flags=cv2.INTER_AREA, borderValue=(128, 128, 128))
    m = cv2.GaussianBlur(cv2.warpAffine(segment(rgb, HAIR_CLASS).astype(np.float32), A, (w, h)), (0, 0), 1.5)[..., None]
    sq = np.full((h, h, 3), 128, np.float32)
    sq[:, (h - w) // 2:(h - w) // 2 + w] = img * m + 128 * (1 - m)
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA).astype(np.uint8)


def photo_curly(rgb, lm):
    """0..1 how curly / braided the photo's hair looks to the AI model; None: no model / onnxruntime, or no hair."""
    global _ai
    if _ai is None:
        try:
            import onnxruntime as ort
            p = np.load(AI_PROBE)
            # CPU on purpose: one image is quick, and DirectML crashed on this int8 model
            _ai = (ort.InferenceSession(str(AI_MODEL), providers=['CPUExecutionProvider']), p['w'], float(p['b']))
        except Exception as e:  # noqa: BLE001  (an optional extra: the ranking works without it)
            print(f'AI hair reading off ({type(e).__name__}: {e})'[:160])
            _ai = False
    if not _ai or (segment_hair(rgb) > 0.6).sum() < 300:
        return None
    sess, w, b = _ai
    x = (hair_only(rgb, lm).astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    o = sess.run(None, {'pixel_values': x.transpose(2, 0, 1)[None].astype(np.float32)})[0]
    e = np.concatenate([o[0, 0], o[0, 1:].mean(0)])
    return float(1 / (1 + np.exp(-(e / np.linalg.norm(e)) @ w - b)))


def photo_type(rgb, lm):
    """How straight the photo's hair reads, 0 (curly) .. 1 (straight), None without hair: an AI reading of curls first
    (it only ever says "curly"), else the strand coherence. Between CURLY_PHOTO and STRAIGHT_PHOTO it is unsure."""
    c = photo_curly(rgb, lm)
    return 0.0 if c is not None and c >= CURLY_AI else photo_straightness(rgb, lm)


def type_reading(ph):
    """'curly' / 'straight' / 'unsure' for photo_type's value (None: no hair seen, 'unsure')."""
    if ph is None:
        return 'unsure'
    return 'curly' if ph < CURLY_PHOTO else ('straight' if ph > STRAIGHT_PHOTO else 'unsure')


def photo_straightness(rgb, lm):
    """Strand coherence of the photo's hair at a fixed scale (outer eye corners 90 px apart); None: too little."""
    k = 90 / max(np.linalg.norm(lm[33, :2] - lm[263, :2]), 1)
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.erode((segment_hair(small) > 0.6).astype(np.uint8), np.ones((5, 5), np.uint8))
    if m.sum() < 300:
        return None
    return _coherence(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), m.astype(np.float32))


def strand_straightness(face_dir, cache):
    """Strand coherence of a donor's hair-card atlas (None: no cards - painted hair). Cached per folder."""
    import fpk
    from fmdl import Fmdl
    key = str(face_dir)
    if key not in cache:
        vals = []
        try:
            hm = Fmdl(fpk.files((Path(face_dir) / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
            for n in {m['textures'].get('Base_Tex_SRGB', '') for m in hm.meshes if m['material'].startswith('fox_hair')}:
                f = Path(face_dir) / 'sourceimages' / '#windx11' / (Path(n).stem + '.ftex')
                if f.exists():
                    import ftex
                    im = np.asarray(ftex.to_image(f.read_bytes()).convert('RGBA'))
                    im = cv2.resize(im, (512, max(int(512 * im.shape[0] / im.shape[1]), 1)), interpolation=cv2.INTER_AREA)
                    c = _coherence(cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_RGB2GRAY),
                                   (im[..., 3] > 128).astype(np.float32))
                    if c is not None:
                        vals.append(c)
        except (OSError, KeyError, ValueError, AssertionError):
            pass
        cache[key] = round(float(np.mean(vals)), 3) if vals else None
    return cache[key]


def _type_cache(lib, data=None):
    """Read (data None) or write <lib>/hair_type.json."""
    f = Path(lib) / TYPE_CACHE
    if data is None:
        return json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps(data))
    return data


if __name__ == '__main__':
    if sys.argv[1] == 'index':
        index(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
    elif sys.argv[1] == 'looks':  # hairmatch.py looks <library dir> [workers]: donors' hair as the segmenter reads it
        index_looks(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
    elif sys.argv[1] == 'colors':  # hairmatch.py colors <library dir> [workers]: visible hair colours
        index_colors(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
    elif sys.argv[1] == 'flag':  # hairmatch.py flag <library dir> [template face dir | .npy] [workers]
        f = flag_templates(sys.argv[2], *sys.argv[3:4], *(int(a) for a in sys.argv[4:5]))
        print(f'{sum(f.values())} of {len(f)} bases use the template UV layout')
    else:
        from PIL import Image
        import landmarks
        rgb = np.asarray(Image.open(sys.argv[3]).convert('RGB'))
        rows, _ = rank(sys.argv[2], rgb, landmarks.detect(rgb), int(sys.argv[4]) if len(sys.argv) > 4 else 10)
        for i, r in enumerate(rows, 1):
            print(i, r)
