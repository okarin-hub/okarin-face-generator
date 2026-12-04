"""High-resolution 512x512 19-class Semantic Face Parsing (BiSeNet ResNet18, CelebAMask-HQ).

Runs on DirectML GPU (~20 ms on RTX 3060 Ti) or CPU (~81 ms) via `ai_device.create_session`
with automatic CPU fallback and per-image LRU caching so a photo is parsed at most once per build.

19 CelebAMask-HQ classes (verified empirically on real portraits):
  0: bg      1: skin    2: l_brow  3: r_brow  4: l_eye   5: r_eye   6: glasses
  7: l_ear   8: r_ear   9: earring 10: nose   11: mouth  12: u_lip  13: l_lip
  14: neck   15: neck_l 16: cloth  17: hair   18: hat
"""
from collections import OrderedDict
from pathlib import Path
import threading
import cv2
import numpy as np

MODEL = Path(__file__).with_name('models') / 'faceparse' / 'resnet18.onnx'
SIZE = 512

BG = 0
SKIN = 1
L_BROW = 2
R_BROW = 3
L_EYE = 4
R_EYE = 5
GLASSES = 6
L_EAR = 7
R_EAR = 8
EARRING = 9
NOSE = 10
MOUTH = 11
U_LIP = 12
L_LIP = 13
NECK = 14
NECKLACE = 15
CLOTH = 16
HAIR = 17
HAT = 18

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

_SESS = None
_SESS_LOCK = threading.Lock()
_CACHE = OrderedDict()
_CACHE_LOCK = threading.Lock()
_MAX_CACHE = 4


def is_available() -> bool:
    return MODEL.is_file()


def _session():
    global _SESS
    if _SESS is None:
        with _SESS_LOCK:
            if _SESS is None:
                import ai_device
                _SESS = ai_device.create_session(MODEL, allow_gpu=True, name='faceparse_512')
    return _SESS


def _head_crop_box(rgb_shape, lm=None):
    """Square head crop box `(x0, y0, x1, y1)` matching CelebAMask-HQ framing (covers full hair, ears, neck)."""
    h, w = int(rgb_shape[0]), int(rgb_shape[1])
    if lm is not None and len(lm) >= 10:
        pts = np.asarray(lm[:, :2], np.float64)
        ok = np.isfinite(pts).all(1)
        if ok.sum() >= 10:
            pts = pts[ok]
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1) - 0.12 * (y1 - y0)
            r = max(x1 - x0, y1 - y0) * 0.92
            box = np.array([cx - r, cy - r, cx + r, cy + r]).round().astype(int)
            if box[2] - box[0] >= 32 and box[3] - box[1] >= 32:
                return tuple(int(v) for v in box)
    # Full square centered fallback when no landmarks are provided
    side = max(h, w)
    cx, cy = w * 0.5, h * 0.5
    x0 = int(round(cx - side * 0.5))
    y0 = int(round(cy - side * 0.5))
    return (x0, y0, x0 + side, y0 + side)


def _img_key(rgb, box):
    h, w = rgb.shape[:2]
    sy, sx = max(1, h // 16), max(1, w // 16)
    samp = rgb[::sy, ::sx, :3].tobytes()
    return (h, w, box, hash(samp))


def parse(rgb, lm=None):
    """Run 512x512 BiSeNet Face-Parsing on `rgb` (RGB uint8).

    Returns dict `{'prob': (19, 512, 512) float32, 'cls': (512, 512) uint8, 'box': (x0,y0,x1,y1), 'hw': (h,w)}`
    or `None` if model weights are unavailable.
    """
    if not is_available() or rgb is None:
        return None
    arr = np.ascontiguousarray(rgb[..., :3])
    h, w = arr.shape[:2]
    box = _head_crop_box((h, w), lm)
    key = _img_key(arr, box)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit

    x0, y0, x1, y1 = box
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    img = cv2.copyMakeBorder(arr, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else arr
    crop = img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    c512 = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    x = (c512.astype(np.float32) / 255.0 - _MEAN) / _STD
    inp = x.transpose(2, 0, 1)[None].astype(np.float32)

    logits = _session().run(['output'], {'input': inp})[0][0]  # (19, 512, 512)
    lg = logits.astype(np.float32)
    lg = lg - lg.max(axis=0, keepdims=True)
    ex = np.exp(lg)
    prob = (ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-8)).astype(np.float32)
    cls = prob.argmax(axis=0).astype(np.uint8)
    res = {'prob': prob, 'cls': cls, 'box': box, 'hw': (h, w)}

    with _CACHE_LOCK:
        _CACHE[key] = res
        while len(_CACHE) > _MAX_CACHE:
            _CACHE.popitem(last=False)
    return res


def _project_box(map_512, parse_box, query_box, fill=0.0):
    """Sample a 512x512 crop map directly into image coordinates `query_box = (qx0, qy0, qx1, qy1)`."""
    bx0, by0, bx1, by1 = parse_box
    qx0, qy0, qx1, qy1 = query_box
    qw, qh = int(qx1 - qx0), int(qy1 - qy0)
    if qw <= 0 or qh <= 0:
        return np.full((max(qh, 0), max(qw, 0)), fill, np.float32)
    bw = max(float(bx1 - bx0), 1.0)
    bh = max(float(by1 - by0), 1.0)
    # Affine mapping query pixel (x, y) -> 512x512 source pixel (sx, sy)
    # sx = (qx0 + x - bx0) * (SIZE / bw), sy = (qy0 + y - by0) * (SIZE / bh)
    sx = SIZE / bw
    sy = SIZE / bh
    M = np.array([
        [sx, 0.0, (qx0 - bx0) * sx],
        [0.0, sy, (qy0 - by0) * sy],
    ], dtype=np.float32)
    return cv2.warpAffine(
        map_512.astype(np.float32), M, (qw, qh),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float(fill),
    )


def class_prob(rgb, cls_ids, lm=None, box=None, sharp_argmax=False):
    """Return `(H, W)` float32 probability map for one class id or iterable of class ids.
    When `box = (x0, y0, x1, y1)` is given, returns only that crop region.
    When `sharp_argmax=True`, suppresses low-confidence background haze outside argmax class."""
    res = parse(rgb, lm=lm)
    if res is None:
        return None
    ids = (int(cls_ids),) if isinstance(cls_ids, (int, np.integer)) else tuple(int(c) for c in cls_ids)
    p = res['prob'][list(ids)].sum(axis=0)
    if sharp_argmax:
        # Remove soft ~0.10-0.25 background halo while preserving smooth anti-aliased boundary
        in_cls = np.isin(res['cls'], ids).astype(np.float32)
        in_soft = cv2.GaussianBlur(in_cls, (0, 0), 1.2)
        p = p * np.clip(in_soft * 1.4, 0.0, 1.0)
    h, w = res['hw']
    qbox = (0, 0, w, h) if box is None else box
    return np.clip(_project_box(p, res['box'], qbox, fill=0.0), 0.0, 1.0)


def ear_masks(rgb, box, lm=None):
    """Return `(ear_prob, earring_prob, hair_prob, skin_prob)` cropped to `box = (x0, y0, x1, y1)`,
    or `None` when the face-parsing model is unavailable.

    `earring_prob` isolates pixels where class `EARRING` dominates over `L_EAR/R_EAR` so hanging hoops
    and studs (e.g. Julian, Gabriel) are cleanly rejected without eroding specular highlights inside
    a bare earlobe.
    """
    res = parse(rgb, lm=lm)
    if res is None:
        return None
    prob, cls, pbox = res['prob'], res['cls'], res['box']
    ear_512 = np.clip(prob[L_EAR] + prob[R_EAR], 0.0, 1.0)
    raw_er = prob[EARRING]
    # True earring: strong EARRING confidence AND stronger than ear skin itself (or argmax == EARRING)
    er_512 = np.where((cls == EARRING) | ((raw_er > 0.35) & (raw_er > ear_512 * 0.90)), raw_er, 0.0).astype(np.float32)
    hair_512 = np.where((cls == HAIR) | (prob[HAIR] > 0.45), prob[HAIR], 0.0).astype(np.float32)
    skin_512 = np.clip(prob[SKIN] + prob[NECK] + ear_512, 0.0, 1.0)
    return (
        np.clip(_project_box(ear_512, pbox, box), 0.0, 1.0),
        np.clip(_project_box(er_512, pbox, box), 0.0, 1.0),
        np.clip(_project_box(hair_512, pbox, box), 0.0, 1.0),
        np.clip(_project_box(skin_512, pbox, box), 0.0, 1.0),
    )


def hair_prob(rgb, lm=None):
    """Crisp 512px-derived full-image hair probability `(H, W)` float32, or `None` if unavailable."""
    return class_prob(rgb, HAIR, lm=lm, sharp_argmax=True)


def earring_prob(rgb, lm=None):
    """Full-image earring probability `(H, W)` float32, or `None` if unavailable."""
    res = parse(rgb, lm=lm)
    if res is None:
        return None
    prob, cls, pbox = res['prob'], res['cls'], res['box']
    ear_512 = prob[L_EAR] + prob[R_EAR]
    er_512 = np.where((cls == EARRING) | ((prob[EARRING] > 0.35) & (prob[EARRING] > ear_512 * 0.90)),
                      prob[EARRING], 0.0).astype(np.float32)
    h, w = res['hw']
    return np.clip(_project_box(er_512, pbox, (0, 0, w, h)), 0.0, 1.0)


def refine_hair_skin(rgb, hair_mp, skin_mp, lm=None):
    """Refine MediaPipe 256px `(hair_mp, skin_mp)` with 512px BiSeNet Face-Parsing (cached, ~20 ms GPU / ~80 ms CPU).

    Preserves MediaPipe's portrait crown spikes while:
      - Clearing blurry 256px hair bleed over confident bare forehead/temple skin, ears & eyebrows;
      - Reinforcing clean 512px skin edges;
      - Returning `(hair_refined, skin_refined, earring_mask)` (or `(hair_mp, skin_mp, None)` if unavailable).
    """
    res = parse(rgb, lm=lm)
    if res is None:
        return hair_mp, skin_mp, None
    prob, cls, pbox = res['prob'], res['cls'], res['box']
    h, w = res['hw']
    qbox = (0, 0, w, h)

    fp_h = np.where((cls == HAIR) | (prob[HAIR] > 0.45), prob[HAIR], 0.0).astype(np.float32)
    fp_s = np.clip(prob[SKIN], 0.0, 1.0)
    fp_e = np.clip(prob[L_EAR] + prob[R_EAR], 0.0, 1.0)
    fp_b = np.clip(prob[L_BROW] + prob[R_BROW], 0.0, 1.0)
    fp_er = np.where((cls == EARRING) & (prob[EARRING] > 0.55), prob[EARRING], 0.0).astype(np.float32)

    # Clear blurry MediaPipe hair bleed where BiSeNet 512 is confident it is bare skin, ear, or eyebrow
    non_hair_512 = np.maximum(np.maximum(fp_s, fp_e), fp_b)
    clear_512 = np.clip(((non_hair_512 - 0.50) / 0.30) * (1.0 - np.clip(fp_h / 0.25, 0.0, 1.0)), 0.0, 1.0)

    clear_w = np.clip(_project_box(clear_512, pbox, qbox), 0.0, 1.0)
    skin_w = np.clip(_project_box(fp_s, pbox, qbox), 0.0, 1.0)
    er_w = np.clip(_project_box(fp_er, pbox, qbox), 0.0, 1.0)

    hm = hair_mp.astype(np.float32)
    sm = skin_mp.astype(np.float32)
    if hm.shape != (h, w):
        hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    if sm.shape != (h, w):
        sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)

    hm_ref = np.clip(hm * (1.0 - clear_w), 0.0, 1.0).astype(np.float32)
    sm_ref = np.clip(np.maximum(sm, skin_w * (1.0 - hm_ref)), 0.0, 1.0).astype(np.float32)
    er_bin = (er_w > 0.50) if float(er_w.max()) > 0.50 else None
    return hm_ref, sm_ref, er_bin
