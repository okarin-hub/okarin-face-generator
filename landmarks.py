"""MediaPipe FaceLandmarker wrapper: RGB image -> (468, 3) landmarks in pixels (z in x-pixel units)."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

MODEL = Path(__file__).with_name('models') / 'face_landmarker.task'
_detector = None


def detect(rgb):
    global _detector
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if _detector is None:
        _detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)), num_faces=1))
    rgb = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    res = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        raise ValueError('no face found')
    h, w = rgb.shape[:2]
    return np.array([(p.x * w, p.y * h, p.z * w) for p in res.face_landmarks[0][:468]])


def draw(rgb, lm):
    im = Image.fromarray(np.asarray(rgb)[:, :, :3]).convert('RGB')
    dr = ImageDraw.Draw(im)
    r = max(1, im.width // 400)
    for x, y, _ in lm:
        dr.ellipse((x - r, y - r, x + r, y + r), fill=(0, 255, 120))
    return im
