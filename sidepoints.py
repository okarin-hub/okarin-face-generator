"""Dialog: the user clicks silhouette.SIDE_POINTS (nose tip, outer eye corner, under the chin, front of the ear canal) on
a 90-degree side photo, in any order (fit.solve sorts them).
They lock that photo's camera (head tilt, scale, position) so its profile outline can shape the face (fit.solve,
side_points); without them the camera was guessed from the outline itself."""
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

import lang
import silhouette

COLORS = ('#ff3b6b', '#3bd1ff', '#ffd23b', '#7dff6b')


class _Canvas(QLabel):
    """The photo fitted into the label; clicks are kept in the photo's own pixels."""

    def __init__(self, path, on_change):
        super().__init__()
        self.src = QPixmap(path)
        self.points = []
        self.on_change = on_change
        self.setMinimumSize(560, 560)
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.CrossCursor)

    def _frame(self):
        """(scale, x offset, y offset) of the photo inside the label."""
        s = min(self.width() / self.src.width(), self.height() / self.src.height())
        return s, (self.width() - self.src.width() * s) / 2, (self.height() - self.src.height() * s) / 2

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or len(self.points) >= len(silhouette.SIDE_POINTS):
            return
        s, ox, oy = self._frame()
        x, y = (e.position().x() - ox) / s, (e.position().y() - oy) / s
        if 0 <= x < self.src.width() and 0 <= y < self.src.height():
            self.points.append((x, y))
            self.update()
            self.on_change()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        s, ox, oy = self._frame()
        p.drawPixmap(int(ox), int(oy), int(self.src.width() * s), int(self.src.height() * s), self.src)
        for k, (x, y) in enumerate(self.points):
            p.setPen(QPen(QColor(COLORS[k]), 2))
            c = QPointF(ox + x * s, oy + y * s)
            p.drawEllipse(c, 7, 7)
            p.drawLine(c - QPointF(12, 0), c + QPointF(12, 0))
            p.drawLine(c - QPointF(0, 12), c + QPointF(0, 12))
            p.drawText(c + QPointF(10, -10), str(k + 1))
        p.end()


class SidePointsDialog(QDialog):
    """exec() == Accepted -> self.points: [(x, y)] * 4 in photo pixels."""

    def __init__(self, path, parent=None, points=None):
        super().__init__(parent)
        self.setWindowTitle(lang.T('Tandai titik foto samping'))
        self.canvas = _Canvas(path, self._update)
        self.canvas.points = [tuple(p) for p in (points or [])][:len(silhouette.SIDE_POINTS)]
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        reset = QPushButton(lang.T('Ulangi'))
        reset.clicked.connect(self._reset)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(reset)
        row.addStretch()
        row.addWidget(self.buttons)
        lay = QVBoxLayout(self)
        lay.addWidget(self.hint)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(row)
        self.resize(820, 860)
        self._update()

    @property
    def points(self):
        return [list(map(float, p)) for p in self.canvas.points]

    def _reset(self):
        self.canvas.points = []
        self.canvas.update()
        self._update()

    def _update(self):
        n, total = len(self.canvas.points), len(silhouette.SIDE_POINTS)
        names = [lang.T(x) for x in silhouette.SIDE_POINTS]
        steps = '  ·  '.join(f'{k + 1}. {"✔ " if k < n else ""}{t}' for k, t in enumerate(names))
        nxt = (lang.T('Klik:') + f' {names[n]}') if n < total else lang.T('Selesai - klik OK.')
        self.hint.setText(f'{steps}\n{nxt}  ' + lang.T('(sudut mata: ujung luar mata yang terlihat; bawah dagu: titik '
                                                     'terbawah dagu, bukan leher; telinga: tonjolan kecil di depan '
                                                     'lubang telinga)'))
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(n == total)
