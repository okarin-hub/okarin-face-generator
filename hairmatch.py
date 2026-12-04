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
import threading

_seg = None
_seg_cache = {}
_seg_lock = threading.Lock()  # (shape, fast_hash) -> tuple of 6 float32 confidence masks (avoids 6-12 redundant TFLite runs per photo!)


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
    """Confidence mask (H, W) float32 of one selfie_multiclass class (cached across all 6 classes per image)."""
    global _seg
    arr = np.ascontiguousarray(rgb[:, :, :3])
    # Fast collision-free fingerprint (shape + strided sample + corners)
    step = max(1, arr.shape[0] // 32)
    key = (arr.shape, arr[::step, ::step].tobytes(), arr[-1, -1].tobytes())
    with _seg_lock:
        cached = _seg_cache.get(key)
        if cached is not None:
            return cached[cls].copy()
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if _seg is None:
            _seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)), output_confidence_masks=True))
        res = _seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
        masks = tuple(m.numpy_view().reshape(arr.shape[:2]).astype(np.float32).copy() for m in res.confidence_masks)
        if len(_seg_cache) >= 8:
            _seg_cache.pop(next(iter(_seg_cache)))
        _seg_cache[key] = masks
        return masks[cls].copy()


def lab_median(pixels):
    lab = cv2.cvtColor(np.asarray(pixels, np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(float)
    return np.median(lab, axis=0)


def photo_features(rgb, lm):
    hair = segment_hair(rgb)
    A = to_canonical(lm)
    mask = cv2.warpAffine(hair, A, (W, H), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.ones(hair.shape, np.float32), A, (W, H), flags=cv2.INTER_NEAREST)
    sel = hair > 0.7
    color = None
    if sel.sum() > 200:
        lab = cv2.cvtColor(np.asarray(rgb[sel], np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(float)
        # On thin/buzz cuts (e.g. nicola), pale scalp skin shines through short dark stubble, pulling
        # the overall median up to L~90 (light brown/blonde). Detect thin hair OR skin+stubble bimodal
        # luminance spread and sample the darkest 30% of pixels (actual hair follicles, like beard3d.recolor).
        top_area = int((mask[:BROW_Y] > 0.5).sum())
        p25, p50, p75 = (float(x) for x in np.percentile(lab[:, 0], [25, 50, 75]))
        # Guard thick blonde/light-brown hair with sunlit highlights (e.g. simon graves p25=58/p50=97/p75=136,
        # 116934015 p25=49/p50=74/p75=103): only sample the darkest 30% on thick hair when p25 is genuinely
        # dark stubble (<34) mixed with bright bare scalp (p75>95), never on golden/dirty blonde highlights!
        # Short hair takes the darkest pixels ONLY when it is dark stubble over pale scalp (`p50 < 140`,
        # `p75 < 170`, like nicola p15=67/p50~85): genuinely bleached platinum/white short hair (e.g. MV
        # p50=203, p75=219!) MUST use its true median instead of sampling the darkest 15% shadow roots!
        buzz_mix = (top_area < 1050 and float(np.percentile(lab[:, 0], 15)) > 45.0
                    and p50 < 140.0 and p75 < 170.0)
        if buzz_mix or (p75 - p25 > 36.0 and p25 < 34.0 and p75 > 95.0):
            pct = 15 if buzz_mix else 30
            cut = float(np.percentile(lab[:, 0], pct))
            dark = lab[lab[:, 0] <= cut]
            color = np.median(dark, axis=0) if len(dark) >= 30 else np.median(lab, axis=0)
            # Ultra-short dark buzz cuts over pale scalp skin (e.g. nicola): even the darkest 15% pixels
            # are a ~50/50 blend of skin + black stubble (L~60, cool bluish bokeh cast), which previously
            # triggered bright +100 / purple or silver-white recoloring on dark buzz donors. Compensate
            # luminance & neutralise cool cast so dark buzz reads cleanly as dark charcoal/black.
            if buzz_mix and (p75 - p25 > 25.0) and color[0] < 95.0 and np.hypot(color[1] - 128.0, color[2] - 128.0) < 8.0:
                color = np.array([
                    min(color[0] * 0.56, 38.0),
                    128.0 + (color[1] - 128.0) * 0.25,
                    128.0 + (color[2] - 128.0) * 0.25,
                ], dtype=float)
        else:
            color = np.median(lab, axis=0)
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
# score = (1 - lw) x silhouette from the meshes + lw x silhouette as the segmenter reads the donor's render:
# lw adapts to how well the segmenter saw the donor's hair (bald / thin scalp cuts rely on the mesh mask).
LOOK_W = 0.30
EMPTY_TAU = 50.0   # smooth decay (px) when a photo zone is empty instead of a cliff jump 1.0 -> 0.0 at 20 px
LONG_LOOSE_ROW = 78   # canonical side-hair row above which the photo clearly shows loose long hair
LONG_LOOSE_PENALTY = 0.12   # penalty on bald / buzz / short donors when photo shows loose long hair
PROFILE_W = 0.08   # weight of row/column projection cosine similarity (captures silhouette height & width balance)
THIN_TOP_AREA = 750   # canonical hair px above brows below which photo hair is very thin / buzz / nearly bald
THIN_TOP_PENALTY = 0.10   # penalty on medium/long donors when photo shows very thin/buzz top + short sides


def photo_rule(mask):
    """Hair (bool) from a canonical segmenter mask: above the brows > 0.5, below > 0.25 (long hair hanging beside
    the face gets low confidence)."""
    upper = np.zeros(mask.shape, bool)
    upper[:BROW_Y] = True
    return np.where(upper, mask > 0.5, mask > 0.25)


def donor_look(face_dir):
    """The donor's canonical hair mask (bool) read from its front render exactly as a photo's is.
    Rendered at size=256 (internal 512x512 -> 256x256, native to MediaPipe selfie_multiclass 256x256),
    4x faster than 512->1024 with identical 96x128 canonical mask accuracy."""
    import landmarks
    import portrait
    rgb = portrait.as_photo(face_dir, size=256)
    return photo_rule(photo_features(rgb, landmarks.detect(rgb))[0])


def _visual_one(path):
    """Read BOTH visible hair colour and donor_look in ONE load_scene pass (~5x faster library build!)."""
    import landmarks
    import portrait
    try:
        face_dir = Path(path)
        parts = portrait.load_scene(face_dir)
        # 1. Render wide portrait (size=256 -> internal 512x512) for MediaPipe donor_look
        _, ((cx, cy), s) = portrait.render(parts, size=64)
        nose_y = cy - 103 / portrait.MINI * 64 / s
        scale = s * 256 / 64 * 0.75
        frame = (np.array([cx, nose_y + 0.62 * 256 / scale]), scale * 2)
        full_w, _ = portrait.render(parts, size=512, frame=frame)
        im = np.asarray(portrait.to_image(full_w, 256))
        rgb = im[..., :3].copy()
        rgb[im[..., 3] < 128] = 235
        look_b64 = base64.b64encode(np.packbits(photo_rule(photo_features(rgb, landmarks.detect(rgb))[0]))).decode()
        # 2. Reuse full_w directly (downsampled to 256px) vs bare skin only (opaque, no slow hair card scan)
        col_lab = None
        cards = [p for p in parts if p.get('fmdl') == 'hair_high.fmdl' and not p['opaque']]
        if cards:
            full_c = full_w.reshape(256, 2, 256, 2, 4).mean((1, 3))
            bare_c, _ = portrait.render([p for p in parts if not any(p is c for c in cards)],
                                        size=256, frame=(frame[0], frame[1] / 2))
            changed = np.abs(full_c - bare_c).sum(-1) > 0.15
            changed[int(256 * 0.48):] = False
            sel = changed & (full_c[..., 3] > 0.6)
            if sel.sum() >= 100:
                c_rgb = np.clip(full_c[..., :3][sel] / full_c[..., 3][sel][:, None] * 255, 0, 255).astype(np.uint8)
                col_lab = np.round(lab_median(c_rgb), 1).tolist()
        return {'path': path, 'look': look_b64, 'lab': col_lab}
    except Exception as e:  # noqa: BLE001
        return {'path': path, 'skip': f'{type(e).__name__}: {e}'[:120]}


def index_visual(lib, workers=None):
    """Fast combined builder for BOTH hair_color.jsonl and hair_look.jsonl in a single pass per donor."""
    import library
    c_out, l_out = Path(lib) / COLOR_FILE, Path(lib) / LOOK_FILE
    done_c = {library.norm(r['path']) for r in library._read(c_out)}
    done_l = {library.norm(r['path']) for r in library._read(l_out)}
    ok = template_paths(lib)
    todo = [r['path'] for r in library.load(lib)
            if (library.norm(r['path']) not in done_c or library.norm(r['path']) not in done_l)
            and (ok is None or library.norm(r['path']) in ok)]
    print(f'visual hair index (color + look): {len(todo)} bases to go', flush=True)
    if not todo:
        return
    with Pool(workers or library.default_workers()) as pool, c_out.open('a') as fc, l_out.open('a') as fl:
        for i, rec in enumerate(pool.imap_unordered(_visual_one, todo, chunksize=8), 1):
            k = library.norm(rec['path'])
            if 'skip' in rec:
                if k not in done_c:
                    fc.write(json.dumps({'path': rec['path'], 'skip': rec['skip']}) + '\n')
                if k not in done_l:
                    fl.write(json.dumps({'path': rec['path'], 'skip': rec['skip']}) + '\n')
            else:
                if k not in done_c:
                    fc.write(json.dumps({'path': rec['path'], 'lab': rec['lab']}) + '\n')
                if k not in done_l:
                    fl.write(json.dumps({'path': rec['path'], 'look': rec['look']}) + '\n')
            if i % 200 == 0:
                fc.flush(); fl.flush()
                print(f'{i}/{len(todo)}', flush=True)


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


def rank(lib, rgb, lm, top=10, color_weight=0.28, exclude=()):  # colour: the hair sliders recolour; shape cannot be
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
        a_sum = (a & z).sum()
        u = ((a | b) & z).sum()
        if a_sum < 6:
            # Smooth decay when photo zone is empty (open forehead / no side hair): avoids a sharp cliff
            # dropping from 1.0 to 0.0 at 20 px that threw valid open-forehead donors down hundreds of ranks.
            return 1.0 if u < 20 else float(np.exp(-(u - 20.0) / EMPTY_TAU))
        if z is zones[1] and HAIR_LEN == 'long':
            # long by hand: hair tied / slicked back, or cut off with the background, hides what hangs beside the
            # face - only the photo's own side hair has to be covered (Rabiot: the loose long donors were #800)
            return (a & b & z).sum() / max(a_sum, 1)
        return (a & b & z).sum() / max(u, 1)
    rows = []
    latest = {library.norm(r['path']): r for r in library._read(Path(lib) / 'hair_index.jsonl')}  # re-indexed: last wins
    seen = _visible_colors(lib)   # the colour the donor shows; the strand texture's median where not built yet
    looks = _looks(lib) if LOOK_W else {}
    for k, c in seen.items():
        if k in latest:
            latest[k] = {**latest[k], 'color_lab': c}
    # Row/column projection profiles of photo hair mask for global height/width silhouette balance
    pm_row = pm.sum(1).astype(np.float32)
    pm_col = pm.sum(0).astype(np.float32)
    pm_row /= max(float(np.linalg.norm(pm_row)), 1e-6)
    pm_col /= max(float(np.linalg.norm(pm_col)), 1e-6)
    for key, r in latest.items():
        if 'mask' not in r or key not in paths:
            continue
        bm = _unpack_mask(r['mask'])
        score = float(np.mean([iou(pm, bm, z) for z in zones]))
        if key in looks:
            lk = _unpack_mask(looks[key])
            # Adaptive look weight: trust the segmenter's look mask less when it missed thin / bald scalp hair
            look_trust = min(float(lk.sum()) / max(float(bm.sum()) * 0.4, 250.0), 1.0)
            lw = LOOK_W * look_trust
            if lw > 0:
                score = (1.0 - lw) * score + lw * float(np.mean([iou(pm, lk, z) for z in zones]))
        if PROFILE_W > 0:
            br = bm.sum(1).astype(np.float32)
            bc = bm.sum(0).astype(np.float32)
            prof = 0.5 * (float(br @ pm_row) / max(float(np.linalg.norm(br)), 1e-6)
                          + float(bc @ pm_col) / max(float(np.linalg.norm(bc)), 1e-6))
            score = score + PROFILE_W * prof
        cd = 0.0
        if color is not None and r['color_lab']:
            d = np.array(r['color_lab'], float) - (color - [PHOTO_HAIR_L_BIAS, 0, 0])
            # dark hair is dark: black strands (L ~17) and lit black hair in a photo (L ~40) are one colour
            d[0] = max(r['color_lab'][0], DARK_L) - max(color[0] - PHOTO_HAIR_L_BIAS, DARK_L)
            cd = float(np.linalg.norm(d) / 100)
        rows.append((score - color_weight * cd, score, cd, key))

    # Global style & type consistency across ALL donors (not just top 40):
    # uses donor_style.json + hair_type.json so the right hair type / length is never buried below rank 40.
    side = pm[:, :30].sum(1) + pm[:, 66:].sum(1)
    reach = np.nonzero(side >= 3)[0]
    reach_p95 = float(np.percentile(reach, 95)) if len(reach) else 0.0
    short_photo = HAIR_LEN is None and reach_p95 < SHORT_SIDE_ROW
    thin_top_photo = short_photo and int(pm[:BROW_Y].sum()) < THIN_TOP_AREA
    long_loose_photo = HAIR_LEN is None and reach_p95 > LONG_LOOSE_ROW
    style = _style_of(lib)
    cache = _type_cache(lib)

    # Soft-continuous automatic curly / straight confidences when HAIR_TYPE is not forced manually
    curly_conf, straight_conf = 0.0, 0.0
    if not HAIR_TYPE:
        pc = photo_curly(rgb, lm)
        ps = photo_straightness(rgb, lm)
        if pc is not None:
            curly_from_ai = float(np.clip((pc - 0.56) / 0.10, 0.0, 1.0))
            # Combine strand coherence only when DINOv2 does not rule out curly/braids (pc >= 0.48):
            # keeps borderline short-curly photos (cisse: pc=0.60, ps=0.51) curly without penalising
            # volumetric afro donors (Pablo Oliviera: pc=0.36, ps=0.37 -> afro 34102, not dreads 138649).
            curly_from_coh = float(np.clip((0.55 - ps) / 0.10, 0.0, 1.0)) if (
                ps is not None and pc >= 0.48
            ) else 0.0
            curly_conf = max(curly_from_ai, curly_from_coh)
            # Only declare straight if strand coherence does not strongly say curly (ps >= 0.52)
            if ps is None or ps >= 0.52:
                str_from_ai = float(np.clip((0.46 - pc) / 0.16, 0.0, 1.0))
                str_from_coh = float(np.clip((ps - 0.72) / 0.10, 0.0, 1.0)) if ps is not None else 0.0
                ai_veto = float(np.clip((0.53 - pc) / 0.05, 0.0, 1.0))
                straight_conf = max(str_from_ai, str_from_coh * ai_veto)
        elif ps is not None:
            curly_conf = 1.0 if ps < CURLY_PHOTO else 0.0
            straight_conf = 1.0 if ps > STRAIGHT_PHOTO else 0.0

    adjusted = []
    for t, s, cd, k in rows:
        p_path = paths[k]['path']
        curly, length = style(p_path)
        p = 0.0
        if HAIR_TYPE and curly is not None:
            p += MANUAL_PENALTY * ((HAIR_TYPE == 'curly') != curly)
        if HAIR_LEN and length:
            p += MANUAL_PENALTY * (length not in LEN_GROUPS[HAIR_LEN])
        if short_photo and length == 'long':
            p += LONG_PENALTY
        elif thin_top_photo and length == 'medium':
            p += THIN_TOP_PENALTY
        elif long_loose_photo and length in ('bald', 'buzz', 'short'):
            p += LONG_LOOSE_PENALTY
        if not HAIR_TYPE and (curly_conf > 0 or straight_conf > 0):
            st = cache.get(str(p_path))
            is_curly_d = bool(curly) or (st is not None and st < CURLY_DONOR)
            is_straight_d = (not curly) and (st is None or st > STRAIGHT_DONOR)
            if curly_conf > 0 and is_straight_d:
                p += 0.16 * curly_conf
            if straight_conf > 0 and is_curly_d:
                p += 0.16 * straight_conf
        adjusted.append((t - p, s, cd, k))
    adjusted.sort(reverse=True)

    # Final fine-grained strand_straightness check on top candidates (for manual HAIR_TYPE or uncached donors)
    if HAIR_TYPE:
        ph = {'straight': 1.0, 'curly': 0.0}.get(HAIR_TYPE)
        typed = []
        for total, s, cd, key in adjusted[:max(40, top)]:
            st = strand_straightness(paths[key]['path'], cache)
            bar = STRAIGHT_DONOR if HAIR_TYPE == 'straight' else CURLY_DONOR
            clash = st is not None and ph is not None and ((ph > STRAIGHT_PHOTO and st < bar) or
                                                           (ph < CURLY_PHOTO and st > STRAIGHT_DONOR))
            typed.append((total - TYPE_PENALTY * clash, s, cd, key))
        _type_cache(lib, cache)
        adjusted = sorted(typed, reverse=True) + adjusted[len(typed):]

    return [{'id': paths[k]['id'], 'path': paths[k]['path'], 'iou': round(float(s), 3),
             'color_dist': round(cd * 100, 1), 'recolor': recolor_to(latest[k].get('color_lab'), color)}
            for _, s, cd, k in adjusted[:top]], mask


def _lab_to_rgb(lab):
    return cv2.cvtColor(np.array([[lab]], np.uint8), cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32) / 255


SCALP_MAX = 30   # most brightness / saturation put on the painted scalp hair (recolor_to)


def _dye_opts(donor_lab, want_lab):
    """Direct hair_dye + scalp_dye recolouring when multiplicative bright+sat cannot reach a coloured
    target from a near-black/neutral/off-hue donor (e.g. greenish base 179216 or black donor 172306 ->
    warm brown p270039). Uses true RGB luminance matching texproj.hair_color, preserves/boosts target
    chroma so warm brown never collapses to muted grey under 3D shading, and keeps scalp_dye unboosted
    so painted scalp/buzz cuts (higher texel luma than 3D strands) never blow out into silver-white."""
    src_rgb = _lab_to_rgb(np.clip(donor_lab, 0, 255))
    # Preserve full hue & chroma warmth against 3D rendering/specular desaturation (1.35x ab boost)
    w_boost = np.array(want_lab, float)
    w_boost[1] = np.clip(128.0 + (w_boost[1] - 128.0) * 1.35, 90.0, 175.0)
    w_boost[2] = np.clip(128.0 + (w_boost[2] - 128.0) * 1.35, 90.0, 175.0)
    want_rgb = _lab_to_rgb(np.clip(w_boost, 0, 255))
    src_luma = float(src_rgb @ np.array([0.299, 0.587, 0.114], np.float32))
    k = min(max(src_luma / 0.25, 0.22), 1.6) ** 0.8
    dye = want_rgb / k
    over = float(dye.max())
    dye = np.clip(dye / max(over, 1.0), 0.0, 1.0)
    to_hex = lambda c: (int(round(c[0] * 255)) << 16) | (int(round(c[1] * 255)) << 8) | int(round(c[2] * 255))
    hair_hex = to_hex(dye)
    scalp_hex = to_hex(np.clip(want_rgb, 0.0, 1.0))
    bright = int(min(60, round((over - 1.0) * 100))) if over > 1.0 else 0
    # 98% dye eliminates any residual greenish tint from donor/base texture (e.g. 179216 / 172306)
    rec = {'hair_dye': hair_hex, 'hair_dye_amount': 98, 'scalp_dye': scalp_hex, 'scalp_dye_amount': 55}
    if bright:
        rec['hair_bright'] = bright
        rec['scalp_bright'] = min(bright, SCALP_MAX)
    return rec


def recolor_to(donor_lab, photo_lab):
    """Hair colour slider values (texproj hair_* and scalp_*: bright, sat, hue, or dye when a near-black/
    neutral donor must move to a coloured/warmer target) that bring the donor's strand colour to the photo's
    hair colour, through texproj.hair_color itself; {} when unknown or both near-black."""
    import texproj
    if donor_lab is None or photo_lab is None:
        return {}
    want = np.array(photo_lab, float) - [PHOTO_HAIR_L_BIAS, 0, 0]
    donor_chroma = float(np.hypot(donor_lab[1] - 128.0, donor_lab[2] - 128.0))
    want_chroma = float(np.hypot(want[1] - 128.0, want[2] - 128.0))
    # both near-black: nothing to do unless the donor is noticeably warmer/more saturated than the photo
    # (e.g. chestnut-orange 159621 C=6.3 on neutral dark 78a0aab0 C=3.0, or auburn 181563 C=14 on black Arema).
    # For moderately warm dark donors (5 <= donor_chroma < 8), ONLY desaturate excess orange chroma without
    # lifting brightness into grey!
    if donor_lab[0] <= DARK_L and want[0] <= DARK_L:
        if donor_chroma < 5.0 or donor_chroma <= want_chroma + 2.0:
            return {}
        if donor_chroma < 8.0:
            sat_ratio = float(np.clip(want_chroma / max(donor_chroma, 1e-3), 0.25, 0.80))
            h_sat = int(np.clip(round((sat_ratio - 1.0) * 100.0), -65, -25))
            return {'hair_sat': h_sat, 'scalp_sat': max(h_sat, -SCALP_MAX)}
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
    # Only allow heavy desaturation (down to -90) for genuinely silver/white hair (photo L > 125, low chroma);
    # for dark / brown / black hair, keep sat >= -35 so dark hair never washes out into dead ash-grey (nicola, 78a0aab0).
    photo_chroma = float(np.hypot(photo_lab[1] - 128.0, photo_lab[2] - 128.0))
    is_silver = (photo_lab[0] > 125.0) and (photo_chroma < 8.0)
    min_sat = -90 if is_silver else -35
    max_b = 45 if want[0] <= 55.0 else 100
    best = (np.inf, 0, 0, None)
    for b in range(-60, max_b + 1, 4):
        for sat in range(min_sat, 81, 10):
            got = texproj.hair_color(src, {'hair_bright': b, 'hair_sat': sat, 'hair_hue': h})
            got_lab = cv2.cvtColor(got[None, None].astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]
            d = float(np.linalg.norm(got_lab - target))
            if d < best[0]:
                best = (d, b, sat, got_lab)
    best_d, b, sat, got_lab = best
    # When multiplicative bright+sat cannot reach a coloured/warm target from a neutral, very-dark, or
    # off-hue donor (e.g. neutral black donor 172306 or greenish base 179216 -> warm brown p270039),
    # use direct hair_dye instead! Never dye neutral dark/charcoal buzz cuts (want_chroma < 4.0) into grey!
    got_chroma = float(np.hypot(got_lab[1] - 128.0, got_lab[2] - 128.0)) if got_lab is not None else 0.0
    ab_err = float(np.hypot(got_lab[1] - target[1], got_lab[2] - target[2])) if got_lab is not None else 0.0
    need_dye = (not is_silver) and (want_chroma >= 4.0) and (
        (donor_lab[0] < 24.0 and want[0] > DARK_L) or
        (ab_err > 3.0) or
        (best_d > 7.5) or
        (got_chroma < 0.60 * want_chroma)
    )
    if need_dye:
        dye_rec = _dye_opts(donor_lab, want)
        got_d = texproj.hair_color(src, texproj.part_opts(texproj.options(dye_rec), 'hair'))
        d_dye = float(np.linalg.norm(cv2.cvtColor(got_d[None, None].astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0] - target))
        if d_dye < best_d:
            return dye_rec
    # Genuinely bleached platinum / silver-white photo hair (`photo_lab[0] > 155, chroma < 8`): when multiplicative
    # bright+sat leaves a darker donor still dull/grey-brown, lift cleanly using `hair_grey` (neutral silver lift)!
    grey_v = 0
    if is_silver and photo_lab[0] > 155.0 and got_lab is not None and (target[0] - got_lab[0]) > 14.0:
        best_g = (best_d, b, sat, 0)
        for g in (30, 50, 70, 85, 100):
            for bg in (b, min(100, b + 20), 60, 80, 100):
                got_g = texproj.hair_color(src, {'hair_bright': bg, 'hair_sat': min(sat, -40), 'hair_hue': h, 'hair_grey': g})
                gl = cv2.cvtColor(got_g[None, None].astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]
                dg = float(np.linalg.norm(gl - target))
                if dg < best_g[0]:
                    best_g = (dg, bg, min(sat, -40), g)
        _, b, sat, grey_v = best_g
    out = {'bright': b, 'sat': sat, 'hue': int(round(h)), 'grey': grey_v}
    rec = {f'{part}_{k}': v for part in ('hair', 'scalp') for k, v in out.items() if v}
    if 'scalp_grey' in rec:
        rec['scalp_grey'] = min(rec['scalp_grey'], 20)
    for k in ('scalp_bright', 'scalp_sat'):   # painted scalp hair is strands over skin: keep both positive AND negative
        if k in rec:                          # shifts bounded to [-SCALP_MAX, +SCALP_MAX] so buzz/hairline never turns grey
            rec[k] = int(np.clip(rec[k], -SCALP_MAX, SCALP_MAX))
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
            import ai_device
            p = np.load(AI_PROBE)
            # Dynamic-INT8 DINOv2 stays on CPU (~22ms; DirectML crashes natively on int8 ops)
            _ai = (ai_device.create_session(AI_MODEL, allow_gpu=False, name='curly_dinov2_int8'), p['w'], float(p['b']))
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
    elif sys.argv[1] == 'visual':  # hairmatch.py visual <library dir> [workers]: combined fast colors + looks
        index_visual(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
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
