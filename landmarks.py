"""MediaPipe FaceLandmarker wrapper: RGB image -> (468, 3) landmarks in pixels (z in x-pixel units)."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

MODEL = Path(__file__).with_name('models') / 'face_landmarker.task'
_detector = None


def load_photo(path):
    """A photo file as RGB uint8; a cut-out (transparent background) on a light backdrop, as the donor renders are
    read: the RGB under its transparent pixels is junk (635336: green), and dropping the alpha painted it under the
    chin and along the neck."""
    im = Image.open(path)
    if im.mode in ('RGBA', 'LA', 'P') and 'A' in im.convert('RGBA').getbands():
        im = Image.alpha_composite(Image.new('RGBA', im.size, (235, 235, 235, 255)), im.convert('RGBA'))
    return np.asarray(im.convert('RGB'))


import threading

_detector = None
_det_lock = threading.Lock()


def _detect(rgb):
    global _detector
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    rgb = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    with _det_lock:
        if _detector is None:
            _detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)), num_faces=1))
        res = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    h, w = rgb.shape[:2]
    return np.array([(p.x * w, p.y * h, p.z * w) for p in res.face_landmarks[0][:468]])


def detect(rgb):
    """(468, 3) landmarks of the face in the photo; ValueError('no face found') when there is none.
    The detector only finds faces that fill a fair part of the picture: a small face (full-body shot, a big
    photo) is looked for in windows of the photo, a face cut at the edges gets a border first."""
    import cv2
    rgb = np.ascontiguousarray(np.asarray(rgb)[:, :, :3], dtype=np.uint8)
    lm = _detect(rgb)
    if lm is not None:
        return lm
    h, w = rgb.shape[:2]
    p = max(h, w) // 4
    lm = _detect(cv2.copyMakeBorder(rgb, p, p, p, p, cv2.BORDER_REPLICATE))
    if lm is not None:
        return lm - [p, p, 0]
    for f in (0.6, 0.4, 0.25):
        s = int(min(h, w) * f)
        if s < 96:
            break
        ys = np.unique(np.r_[np.arange(0, h - s + 1, s // 2), h - s])
        xs = np.unique(np.r_[np.arange(0, w - s + 1, s // 2), w - s])
        for y in ys:
            for x in xs:
                lm = _detect(rgb[y:y + s, x:x + s])
                if lm is None:
                    continue
                lm = lm + [x, y, 0]
                # once more on the face with a margin round it: the landmarks at the face's own scale
                (x0, y0), (x1, y1) = lm[:, :2].min(0), lm[:, :2].max(0)
                m = max(x1 - x0, y1 - y0)
                X0, Y0, X1, Y1 = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(w, x1 + m)), int(min(h, y1 + m))
                again = _detect(rgb[Y0:Y1, X0:X1])
                return again + [X0, Y0, 0] if again is not None else lm
    raise ValueError('no face found')


def irises(rgb):
    """(2, 2) pixel centres of the two irises (MediaPipe's 10 iris landmarks, 468-477), or None (no face found on
    the whole picture: the windowed search of detect() is not repeated)."""
    global _detector
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    arr = np.ascontiguousarray(np.asarray(rgb)[:, :, :3], dtype=np.uint8)
    with _det_lock:
        if _detector is None:
            _detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL)), num_faces=1))
        res = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
    if not res.face_landmarks or len(res.face_landmarks[0]) < 478:
        return None
    h, w = arr.shape[:2]
    p = np.array([(q.x * w, q.y * h) for q in res.face_landmarks[0][468:478]])
    return np.stack([p[:5].mean(0), p[5:].mean(0)])


def draw(rgb, lm):
    im = Image.fromarray(np.asarray(rgb)[:, :, :3]).convert('RGB')
    dr = ImageDraw.Draw(im)
    r = max(1, im.width // 400)
    for x, y, _ in lm:
        dr.ellipse((x - r, y - r, x + r, y + r), fill=(0, 255, 120))
    return im
