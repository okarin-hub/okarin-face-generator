"""Sculpt brush logic check without OpenGL (the GPU writes are stubbed, the camera is built as paintGL does): grab,
mirror, smooth, inflate, beard target and undo on a copy of a build. usage: python dev\\sculpt_check.py <work dir> <id>"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMatrix4x4, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication(sys.argv)
import viewport  # noqa: E402

work, pid = Path(sys.argv[1]), sys.argv[2]
tmp = Path(tempfile.mkdtemp(prefix='okarin_sculpt_'))
shutil.copytree(work / pid, tmp / pid)
v = viewport.Viewport()
v.resize(600, 600)
v.load(tmp / pid, work / f'fitcache_{pid}.npz', work / f'texraw_{pid}.png', work / f'hairraw_{pid}_')
v.gpu = [None] * len(v.parts)
v.makeCurrent = v.doneCurrent = lambda: None
v._write = lambda p, g: p.__setitem__('cur', p['nosc'] + v._sculpt_delta(p))
v.set_sliders({})
proj = QMatrix4x4()
proj.perspective(28.0, 1.0, 0.05, 10.0)
mv = QMatrix4x4()
mv.translate(0, 0, -v.dist)
mv.translate(-v.center)
v._mv = np.array(mv.data(), np.float64).reshape(4, 4).T
v._mvp = np.array((proj * mv).data(), np.float64).reshape(4, 4).T


def ev(t, x, y, buttons=Qt.LeftButton, mods=Qt.NoModifier):
    return QMouseEvent(t, QPointF(x, y), QPointF(x, y), Qt.LeftButton, buttons, mods)


def stroke(x, y, steps=8, dy=4, mods=Qt.NoModifier):
    v._cursor = QPointF(x, y)
    v.mousePressEvent(ev(QEvent.MouseButtonPress, x, y))
    for k in range(1, steps + 1):
        v.mouseMoveEvent(ev(QEvent.MouseMove, x, y + dy * k, Qt.NoButton, mods))
    v.mouseReleaseEvent(ev(QEvent.MouseButtonRelease, x, y + dy * steps))


def total():
    return sum(float(np.abs(a).sum()) for a in v.sculpt.values())


hair = [p for p in v.parts if v._eligible(p) is not None] if v.brush else []
v.brush = {'radius': 60, 'strength': 0.7, 'mode': 'grab', 'target': 'hair', 'mirror': False, 'points': True}
hair = [p for p in v.parts if v._eligible(p) is not None]
assert hair, 'no hair parts'
sx, sy, _, ok = v._project(np.asarray(hair[0]['cur'], np.float64))
x0, y0 = float(np.median(sx[ok])), float(np.percentile(sy[ok], 25))
results = {}

stroke(x0, y0)
results['grab moved (mm)'] = round(max(float(np.abs(a).max()) for a in v.sculpt.values()) * 1000, 1)
v.undo_sculpt()
assert total() == 0, 'undo did not restore'
results['undo'] = 'ok'

v.brush['mirror'] = True
g = v._brush_weights(x0 + 40, y0)
results['mirror points'] = sum(len(i) for _, i, _ in g['mirror']) if g else 0
v.brush['mirror'] = False

v.brush['mode'] = 'inflate'
stroke(x0, y0, steps=5, dy=2)
results['inflate (mm)'] = round(max(float(np.abs(a).max()) for a in v.sculpt.values()) * 1000, 2)
v.clear_sculpt()

v.brush['mode'] = 'grab'
stroke(x0, y0)
before = max(float(np.abs(np.diff(a, axis=0)).max()) for a in v.sculpt.values())
v.brush['mode'] = 'smooth'
stroke(x0, y0, steps=6, dy=1)
after = max(float(np.abs(np.diff(a, axis=0)).max()) for a in v.sculpt.values())
results['smooth: largest jump between points (mm)'] = (round(before * 1000, 2), round(after * 1000, 2))
v.clear_sculpt()

v.brush['target'] = 'beard'
results['beard target parts'] = sum(1 for p in v.parts if v._eligible(p) is not None)
key = QApplication.instance()
from PySide6.QtGui import QKeyEvent  # noqa: E402
v.brush['target'], v.brush['mode'] = 'hair', 'grab'
stroke(x0, y0)
v.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Z, Qt.ControlModifier))
results['ctrl+z'] = 'ok' if total() == 0 else 'FAILED'
print(results)
shutil.rmtree(tmp, ignore_errors=True)
