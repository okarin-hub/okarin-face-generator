"""Side views: jaw underside gap and ear position error (mm) of a generated face against its 90-degree
photos, measured like silhouette.py does it (same cameras), on the final mesh (ear shift included).

usage: side_eval.py <base dir> <fitcache.npz> <front photo> <side photos...>
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import base, fit, landmarks, shape, silhouette, texproj

b = base.load(sys.argv[1])
c = dict(np.load(sys.argv[2]))
P, ok = c['P'], c['ok']
field, _ = shape.build_field(c, None)
v = b['verts']
deformed = v + field(v)
inner = ok.copy()
inner[texproj.FACE_OVAL] = False
lm0 = landmarks.detect(np.asarray(Image.open(sys.argv[3]).convert('RGB')))
M0, _ = texproj.fit_camera(P[inner] + field(P[inner]), lm0[inner])
s_front = np.sqrt(abs(np.linalg.det(M0[:, :2])))
nose = np.argsort(np.linalg.norm(v - P[1], axis=1))[:6]
front_z = min(P[fit.EAR_L, 2], P[fit.EAR_R, 2]) + 0.01
for path in sys.argv[4:]:
    rgb = np.asarray(Image.open(path).convert('RGB'))
    kind, _, side = silhouette.classify(rgb)
    if kind != 'profile':
        continue
    person, skin = silhouette.segment(rgb)
    M, tilt, _ = silhouette.anchored_profile_camera(P, v, deformed, side, nose, rgb, s_front, person, skin)
    s = np.linalg.norm(M[1, :3])
    face_px = 0.12 * s
    chin = np.hstack([deformed[0] * 0 + P[152] + field(P[152][None])[0], 1.0]) @ M.T
    pts, vecs = silhouette.underjaw_corrections(b, deformed, M, rgb, side, chin, face_px, front_z - 0.03)
    jaw = np.linalg.norm(vecs, axis=1).mean() * 1000 if len(vecs) else float('nan')
    ear = silhouette.ear_offset(P, v, deformed, M, rgb, side, face_px)
    e = 'not found' if ear is None else f'{np.linalg.norm(ear[1]) * 1000:4.1f} mm (back {-ear[1][2] * 1000:+.1f}, up {ear[1][1] * 1000:+.1f})'
    print(f'{Path(path).stem:6s} tilt {tilt:+.0f}  under-jaw gap {jaw:4.1f} mm ({len(vecs)} cols)  ear error {e}')
