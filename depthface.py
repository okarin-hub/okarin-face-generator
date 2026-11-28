"""Face depth from one photo (v2 phase 3): Depth Anything V2 Small (Apache-2.0, models/depth, ONNX on the CPU) reads
the relative depth of the face; at the 468 landmarks it gives how far each one stands out (nose, brows, chin) beyond
what a front photo shows. Its output is disparity-like (larger = nearer) and unscaled: the caller fits it to metres.
"""
from pathlib import Path
import numpy as np
import cv2

MODEL = Path(__file__).with_name('models') / 'depth' / 'model.onnx'
SIZE = 518
_sess = None


def _session():
    global _sess
    if _sess is None:
        import os
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        env_t = os.environ.get('OKARIN_ORT_THREADS', '').strip()
        so.intra_op_num_threads = max(1, int(env_t)) if env_t.isdigit() else max(1, min(8, (os.cpu_count() or 4) // 2))
        so.inter_op_num_threads = 1
        _sess = ort.InferenceSession(str(MODEL), sess_options=so, providers=['CPUExecutionProvider'])
    return _sess


def depth_map(rgb, lm):
    """(crop depth HxW float32, crop box (x0, y0, x1, y1)) for the face: a square crop round the landmarks with 25%
    margin, at SIZE px, ImageNet normalised."""
    x0, y0 = lm[:, :2].min(0)
    x1, y1 = lm[:, :2].max(0)
    c, r = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), max(x1 - x0, y1 - y0) * 0.625
    box = np.array([c[0] - r, c[1] - r, c[0] + r, c[1] + r]).round().astype(int)
    h, w = rgb.shape[:2]
    pad = max(0, -box[0], -box[1], box[2] - w, box[3] - h)
    img = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else rgb
    crop = img[box[1] + pad:box[3] + pad, box[0] + pad:box[2] + pad]
    x = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    d = _session().run(None, {'pixel_values': x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    return d, box


def landmark_depth(rgb, lm):
    """(468,) relative depth (disparity-like, larger = nearer) at each landmark, bilinear from depth_map."""
    d, box = depth_map(rgb, lm)
    s = SIZE / (box[2] - box[0])
    xy = ((lm[:, :2] - box[:2]) * s).astype(np.float32)
    return cv2.remap(d, xy[:, 0:1], xy[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]


def to_metres(rel, z_ref, ok):
    """rel (468,) relative depth fitted to z_ref (468, metres, a reference face's landmark depth) by a least-squares
    scale + offset over the ok landmarks -> (468,) metres. The fit keeps the overall depth range of the reference;
    what differs is the shape of the depth across the face."""
    A = np.stack([rel[ok], np.ones(ok.sum())], 1)
    k, b = np.linalg.lstsq(A, z_ref[ok], rcond=None)[0]
    return rel * k + b


CALIB = MODEL.with_name('calib.npz')   # dev/depth_calib.py: ridge regression fitted on library bases' true depth


def features(rel, lm, valid):
    """The regression's input for one face: its 2D landmark shape (centred, unit RMS, y up) and the model's reading
    (inverse, z-scored) at the valid landmarks."""
    xy = lm[valid, :2] * [1, -1]
    xy = xy - xy.mean(0)
    xy = xy / np.sqrt((xy ** 2).sum(1).mean())
    a = 1 / np.maximum(rel[valid], 1e-3)
    return np.concatenate([xy.ravel(), (a - a.mean()) / a.std()])


def predict(rgb, lm):
    """(468,) each landmark's depth in metres relative to the face's mean landmark depth, as the calibration reads it
    from one front view (NaN for landmarks it does not cover); None without a calibration."""
    if not CALIB.exists():
        return None
    c = np.load(CALIB)
    valid = c['valid']
    x = features(landmark_depth(rgb, lm), lm, valid)
    out = np.full(468, np.nan)
    out[valid] = (x - c['mx']) @ c['W'] + c['my']
    return out
