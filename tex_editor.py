"""2D texture editor canvas for face_bsm_alp or a hair strand texture (Photoshop-style brushes on an
edit layer). Strand textures are shown over a checkerboard where they are transparent (alpha = strand
coverage); face_bsm_alp's alpha is a hair mask, not transparency, so it is shown as is.

Left drag paints with the current tool; Alt+click sets the clone source (Stamp) or picks a
color (Kuas warna); right/middle drag pans; wheel zooms around the cursor; Ctrl+Z / Ctrl+Y.
Edits go to a texedit layer (see texedit.py), so they survive regeneration.
"""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget
import texedit

TOOLS = {'clone': 'Stamp / clone', 'smooth': 'Haluskan', 'color': 'Kuas warna',
         'eyedrop': 'Pipet warna', 'base': 'Kulit base (hapus foto)',
         'restore': 'Kembalikan (hapus editan)', 'tattoo': 'Tempel gambar (tato)',
         'beard': 'Janggut (preset)', 'pan': 'Geser kanvas', 'zoom': 'Zoom'}


class TexCanvas(QWidget):
    edited = Signal()        # a stroke finished (layer changed)
    color_picked = Signal(tuple)
    tool_shortcut = Signal(str)
    radius_changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.raw = self.base = self.layer = self.vis = None
        self.qimg = None
        self.tool, self.radius, self.hardness, self.opacity = 'clone', 18, 0.5, 0.8
        self.color = (180, 140, 120)
        self.scale, self.pan = 1.0, QPointF(0, 0)
        self.src = None            # clone source (texels)
        self.offset = None         # clone offset for the current stroke
        self.cursor = None
        self.last = None
        self.drag = None
        self.undo, self.redo = [], []
        self.dirty = False
        self.checker = False       # show alpha as transparency (hair strand textures)
        self.show_labels = True    # the position guide (labels) on / off
        self.clip = None           # 0..1 texels the model uses (arm / thigh): paint only there
        self.stamp_img, self.stamp_q = None, None   # tattoo picture (texedit.tattoo_image) + its preview
        self.stamp_w, self.stamp_h, self.stamp_angle = 256, 256, 0.0   # tattoo width / height in texels
        self.stamp_back = False    # 3D tattoos: repeat on the far side, a full ring (texedit.decal back)

    # ---- data ---------------------------------------------------------------------------
    def set_textures(self, raw_rgba, base_rgba, layer=None, checker=False, clip=None):
        self.raw, self.base, self.checker = raw_rgba, base_rgba, checker
        self.clip = None if clip is None else clip.astype(np.float32) / 255
        self.tmap = None           # body.texel_map: tattoos go on the 3D surface (arm / thigh)
        self.labels = []           # (text, x 0..1, y 0..1) drawn on the texture: which part is where
        self.layer = layer or texedit.new_layer(*raw_rgba.shape[:2])
        self.undo, self.redo, self.dirty, self.src = [], [], False, None
        self.vis = texedit.composite(self.raw, self.layer)[:, :, :3].copy()
        self._refresh()
        self.fit()

    def set_raw(self, raw_rgba):
        """New texture under the same layer (hair colors changed), keeping undo and the view."""
        self.raw = self.base = raw_rgba
        self.vis = texedit.composite(self.raw, self.layer)[:, :, :3].copy()
        self._refresh()

    def set_stamp(self, rgba):
        self.stamp_img = np.ascontiguousarray(rgba)
        self.stamp_q = QImage(self.stamp_img.data, rgba.shape[1], rgba.shape[0], 4 * rgba.shape[1],
                              QImage.Format_RGBA8888).copy()
        self.update()

    def set_layer(self, layer, undo=True):
        """A whole new layer (a beard preset), one undo step unless undo is False (the same preset re-applied)."""
        if undo:
            self._push_undo()
        self.layer = layer
        self.vis = texedit.composite(self.raw, self.layer)[:, :, :3].copy()
        self.dirty = True
        self._refresh()
        self.edited.emit()

    def composite_rgba(self):
        return texedit.composite(self.raw, self.layer)

    def has_edits(self):
        return self.layer is not None and bool(self.layer['mask'].any())

    def clear_edits(self):
        if self.layer is None:
            return
        self._push_undo()
        self.layer = texedit.new_layer(*self.raw.shape[:2])
        self.vis = self.raw[:, :, :3].copy()
        self.dirty = True
        self._refresh()
        self.edited.emit()

    # ---- view ---------------------------------------------------------------------------
    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not getattr(self, 'user_view', False):  # keep the whole texture in view as the window grows
            self.fit()

    def fit(self):
        self.user_view = False
        if self.vis is None:
            return
        h, w = self.vis.shape[:2]
        self.scale = min(self.width() / w, self.height() / h)
        self.pan = QPointF((self.width() - w * self.scale) / 2, (self.height() - h * self.scale) / 2)
        self.update()

    def to_tex(self, p):
        return (p.x() - self.pan.x()) / self.scale, (p.y() - self.pan.y()) / self.scale

    def _shown(self, y0, y1, x0, x1):
        """What the screen shows of vis in a box: strands over a checkerboard where transparent."""
        v = self.vis[y0:y1, x0:x1]
        if self.clip is not None:  # unused texels dimmed: they never show in game
            return (v * (0.35 + 0.65 * self.clip[y0:y1, x0:x1, None]) + 0.5).astype(np.uint8)
        if not self.checker:
            return v
        return (v * self._a[y0:y1, x0:x1] + self._bg[y0:y1, x0:x1] + 0.5).astype(np.uint8)

    def _refresh(self, box=None):
        """Whole image, or only the box a dab touched: the screen image shares memory with self.disp,
        so a dab costs its box, not the texture (a full rebuild per dab lagged on 2048 px atlases)."""
        h, w = self.vis.shape[:2]
        if box is None or getattr(self, 'disp', None) is None or self.disp.shape[:2] != (h, w):
            if self.checker:
                yy, xx = np.mgrid[0:h, 0:w] // max(max(h, w) // 64, 1)
                self._a = self.raw[:, :, 3:].astype(np.float32) / 255
                self._bg = np.where(((yy + xx) % 2)[..., None] == 0, 70, 105).astype(np.float32) * (1 - self._a)
            self.disp = np.ascontiguousarray(self._shown(0, h, 0, w))
            self.qimg = QImage(self.disp.data, w, h, 3 * w, QImage.Format_RGB888)  # no copy: self.disp keeps it
        else:
            x0, y0, x1, y1 = box
            raw, m = self.raw[y0:y1, x0:x1, :3].astype(np.float32), self.layer['mask'][y0:y1, x0:x1, None] / 255
            self.vis[y0:y1, x0:x1] = np.clip(raw * (1 - m) + self.layer['rgb'][y0:y1, x0:x1] * m + 0.5, 0, 255)
            self.disp[y0:y1, x0:x1] = self._shown(y0, y1, x0, x1)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 25, 28))
        if self.qimg is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter, 'Belum ada tekstur. Jalankan Generate dulu.')
            return
        h, w = self.vis.shape[:2]
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 1)
        p.drawImage(QRectF(self.pan.x(), self.pan.y(), w * self.scale, h * self.scale), self.qimg)
        if self.cursor is not None and self.tool == 'tattoo' and self.stamp_q is not None:
            ih, iw = self.stamp_img.shape[:2]
            p.save()
            p.translate(self.cursor)
            p.rotate(-self.stamp_angle)  # cv2 angles turn counter-clockwise, Qt's clockwise
            p.scale(self.stamp_w * self.scale / iw, self.stamp_h * self.scale / ih)
            p.setOpacity(0.6)
            p.drawImage(QPointF(-iw / 2, -ih / 2), self.stamp_q)
            p.restore()
        elif self.cursor is not None and self.tool not in ('beard', 'eyedrop', 'pan', 'zoom'):
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(230, 60, 156), 1.5))
            p.drawEllipse(self.cursor, self.radius * self.scale, self.radius * self.scale)
        if self.labels and self.show_labels:  # centred on their point, on a dark tag so they read anywhere
            h, w = self.vis.shape[:2]
            fm = p.fontMetrics()
            for text, fx, fy in self.labels:
                tw, th = fm.horizontalAdvance(text) + 10, fm.height() + 4
                cx, cy = self.pan.x() + fx * w * self.scale, self.pan.y() + fy * h * self.scale
                x0, y0 = self.pan.x(), self.pan.y()  # kept inside the texture (edge points: scalp, neck back)
                r = QRectF(min(max(cx - tw / 2, x0), x0 + w * self.scale - tw),
                           min(max(cy - th / 2, y0), y0 + h * self.scale - th), tw, th)
                p.fillRect(r, QColor(0, 0, 0, 150))
                p.setPen(QColor(255, 220, 90))
                p.drawText(r, Qt.AlignCenter, text)
        if self.tool == 'clone' and self.src is not None:
            sx = self.pan.x() + self.src[0] * self.scale
            sy = self.pan.y() + self.src[1] * self.scale
            if self.offset is not None and self.cursor is not None:  # source follows the brush
                sx = self.cursor.x() + self.offset[0] * self.scale
                sy = self.cursor.y() + self.offset[1] * self.scale
            p.setPen(QPen(QColor(80, 200, 255), 1.5))
            p.drawLine(QPointF(sx - 8, sy), QPointF(sx + 8, sy))
            p.drawLine(QPointF(sx, sy - 8), QPointF(sx, sy + 8))

    # ---- painting -----------------------------------------------------------------------
    def _push_undo(self):
        self.undo.append({k: v.copy() for k, v in self.layer.items()})
        self.undo = self.undo[-20:]
        self.redo.clear()

    def _restore(self, src, dst):
        if not src:
            return
        dst.append({k: v.copy() for k, v in self.layer.items()})
        self.layer = src.pop()
        self.vis = texedit.composite(self.raw, self.layer)[:, :, :3].copy()
        self.dirty = True
        self._refresh()
        self.edited.emit()

    def do_undo(self):
        self._restore(self.undo, self.redo)

    def do_redo(self):
        self._restore(self.redo, self.undo)

    def _dab(self, x, y):
        box = texedit.dab(self.layer, self.vis, self.tool, x, y, self.radius, self.hardness, self.opacity,
                          color=self.color, offset=self.offset, base=self.base, clip=self.clip)
        if box:
            self._refresh(box)

    def _stroke_to(self, x, y):
        lx, ly = self.last
        dist = np.hypot(x - lx, y - ly)
        step = max(1.0, self.radius * 0.25)
        for t in np.arange(step, dist + 1e-6, step) / max(dist, 1e-6):
            self._dab(lx + (x - lx) * t, ly + (y - ly) * t)
        self.last = (x, y) if dist >= step else self.last

    def mousePressEvent(self, e):
        if self.vis is None:
            return
        x, y = self.to_tex(e.position())
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.drag = e.position()
            return
        alt = bool(e.modifiers() & Qt.AltModifier)
        if alt and self.tool == 'clone':
            self.src, self.offset = (int(x), int(y)), None  # new source; offset set by next stroke
            self.update()
            return
        if (alt and self.tool == 'color') or self.tool == 'eyedrop':
            xi, yi = int(np.clip(x, 0, self.vis.shape[1] - 1)), int(np.clip(y, 0, self.vis.shape[0] - 1))
            self.color = tuple(int(c) for c in self.vis[yi, xi])
            self.color_picked.emit(self.color)
            return
        if self.tool == 'pan':
            self.drag = e.position()
            return
        if self.tool == 'zoom':
            f = (1 / 1.25) if alt else 1.25
            self.user_view = True
            c = e.position()
            self.pan = c - (c - self.pan) * f
            self.scale *= f
            self.update()
            return
        if self.tool == 'beard':  # presets are picked in the panel, not painted
            return
        if self.tool == 'tattoo':  # one click, one tattoo
            self.place_tattoo(x, y)
            return
        if self.tool == 'clone':
            if self.src is None:
                return  # needs Alt+click first
            if self.offset is None:  # aligned, like Photoshop: offset kept until the next Alt+click
                self.offset = (int(self.src[0] - x), int(self.src[1] - y))
        self._push_undo()
        self.last = (x, y)
        self._dab(x, y)

    def place_tattoo(self, x, y):
        """The loaded tattoo at texel (x, y): on the 3D surface when there is a texel map, else flat. Also
        called for a click on the 3D view (Viewport.picked)."""
        if self.stamp_img is None or self.vis is None:
            return False
        self._push_undo()
        if self.tmap is not None:  # on the model: carries on across the panel seams
            box = texedit.decal(self.layer, self.vis, self.stamp_img, x, y, (self.stamp_w, self.stamp_h), self.stamp_angle,
                                self.opacity, self.tmap, self.clip, self.stamp_back)
        else:
            box = texedit.stamp(self.layer, self.vis, self.stamp_img, x, y, (self.stamp_w, self.stamp_h), self.stamp_angle,
                                self.opacity, self.clip)
        if box:
            self._refresh(box)
            self.dirty = True
            self.edited.emit()
        else:
            self.undo.pop()  # nothing placed: no empty undo step
        return bool(box)

    def mouseMoveEvent(self, e):
        self.cursor = e.position()
        if self.drag is not None:
            self.pan += e.position() - self.drag
            self.user_view = True
            self.drag = e.position()
        elif self.last is not None:
            self._stroke_to(*self.to_tex(e.position()))
        self.update()

    def mouseReleaseEvent(self, e):
        if self.drag is not None:
            self.drag = None
            return
        if self.last is not None:
            self.last = None
            self.dirty = True
            self.edited.emit()

    def leaveEvent(self, e):
        self.cursor = None
        self.update()

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.user_view = True
        c = e.position()
        self.pan = c - (c - self.pan) * f
        self.scale *= f
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Z and e.modifiers() & Qt.ControlModifier:
            self.do_undo()
        elif e.key() == Qt.Key_Y and e.modifiers() & Qt.ControlModifier:
            self.do_redo()
        elif e.key() == Qt.Key_BracketRight:
            self.radius = min(self.radius + 2, 200); self.radius_changed.emit(self.radius); self.update()
        elif e.key() == Qt.Key_BracketLeft:
            self.radius = max(self.radius - 2, 2); self.radius_changed.emit(self.radius); self.update()
        elif not (e.modifiers() & (Qt.ControlModifier | Qt.AltModifier)):
            sc = {Qt.Key_S: 'clone', Qt.Key_R: 'smooth', Qt.Key_B: 'color', Qt.Key_I: 'eyedrop',
                  Qt.Key_E: 'base', Qt.Key_H: 'restore', Qt.Key_T: 'tattoo', Qt.Key_G: 'beard',
                  Qt.Key_Space: 'pan', Qt.Key_Z: 'zoom'}.get(e.key())
            if sc:
                self.tool_shortcut.emit(sc)
                return
            super().keyPressEvent(e)
        else:
            super().keyPressEvent(e)
