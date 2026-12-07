"""Okarin Face Generator GUI: photo -> PES 2021 face, in four steps (Foto, Generate, Preview, Pasang).

Runs in any Python with PySide6. The heavy work (MediaPipe ranking, fitting, rendering,
export) runs as subprocesses of the pipeline Python set in Pengaturan, so the window stays
responsive and the two environments don't need the same packages.
"""
import json
import os
import re
import sys
from pathlib import Path
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QIcon, QIntValidator, QKeySequence, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget)
import hairshape
import icons
import lang
import shape  # slider definitions + live re-solve (numpy); MediaPipe work runs in the pipeline Python
import texproj  # option defaults only (imports cv2, present in both environments)
import viewport
from version import VERSION

# packaged (PyInstaller): user data next to the exe, pipeline steps run by OkarinFaceGeneratorWorker.exe
FROZEN = getattr(sys, 'frozen', False)
BEARD_AUTO_ROLE = 0x0102  # on the beard list: a pick of the ranking (beard3d), its 3D cards only (fit.py auto:<dir>)
RECOLOR_ROLE = 0x0101  # Qt.UserRole + 1 on the hair list: that donor's colour slider values (hairmatch.recolor_to)
APP = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
BUNDLE = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
WORKER = APP / 'OkarinFaceGeneratorWorker.exe'


def _asset(rel):
    for root in (BUNDLE, APP):
        p = root / rel
        if p.is_file():
            return p
    return BUNDLE / rel


def _app_icon():
    for rel in ('packaging/app_icon.ico', 'packaging/app_logo.png'):
        p = _asset(rel)
        if p.is_file():
            return QIcon(str(p))
    return QIcon()
SETTINGS = APP / 'gui_settings.json'
WORK = APP / 'work'
PROJECTS = APP / 'proyek'   # saved faces: work files of one ID + its photos + the GUI state (Simpan / Buka proyek)
PROJECT_FILE = 'proyek.json'
NOISE = re.compile(r'W0000|I0000|InitGoogle|absl::|inference_feedback|TensorFlow|XNNPACK|^\s*$')
# 5 selectable accent themes: key -> (display name, accent, hover, on_accent_text, soft_bg, disabled_bg)
THEMES = {
    'cobalt':  ('Cobalt Blue',    '#3b82f6', '#2563eb', '#ffffff', 'rgba(59, 130, 246, 0.16)', '#1d365f'),
    'emerald': ('Emerald Studio', '#10b981', '#059669', '#08130e', 'rgba(16, 185, 129, 0.16)', '#123d30'),
    'crimson': ('Crimson Red',    '#e11d48', '#be123c', '#ffffff', 'rgba(225, 29, 72, 0.16)',  '#4c1423'),
    'amber':   ('Amber Pro',      '#f59e0b', '#d97706', '#161106', 'rgba(245, 158, 11, 0.16)', '#4b330c'),
    'slate':   ('Monochrome',     '#e2e8f0', '#cbd5e1', '#0f1115', 'rgba(226, 232, 240, 0.14)', '#333946'),
}


def build_style(theme_key='cobalt'):
    """Modern minimalist Studio Dark QSS with configurable accent palette (5 themes)."""
    _, accent, hover, on_acc, soft, dis_bg = THEMES.get(theme_key, THEMES['cobalt'])
    return f"""
QWidget {{ background: #0f1115; color: #edf0f5; font-size: 9.5pt; }}
QMainWindow {{ background: #0f1115; }}
QMenuBar {{ background: #161920; color: #b7becd; border-bottom: 1px solid #282d3a; padding: 2px 6px; }}
QMenuBar::item {{ background: transparent; padding: 5px 10px; border-radius: 5px; }}
QMenuBar::item:selected {{ background: #232834; color: #edf0f5; }}
QMenu {{ background: #1a1e27; color: #edf0f5; border: 1px solid #2d3342; border-radius: 8px; padding: 5px; }}
QMenu::item {{ padding: 6px 24px 6px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: {soft}; color: #edf0f5; }}
QMenu::separator {{ height: 1px; background: #282d3a; margin: 4px 8px; }}
QStatusBar {{ background: #161920; color: #8b93a6; border-top: 1px solid #282d3a; font-size: 8.5pt; }}
QStatusBar::item {{ border: none; }}
QWidget#sidebar {{ background: #161920; border-right: 1px solid #282d3a; }}
QWidget#sidebar QLabel {{ background: transparent; }}
QLabel#brandBadge {{ background: {accent}; color: {on_acc}; font-weight: bold; font-size: 10.5pt;
    border-radius: 6px; }}
QLabel#brandName {{ font-weight: bold; font-size: 10pt; letter-spacing: 1px; color: #edf0f5; }}
QLabel#verPill {{ background: #1c2029; color: #8b93a6; border: 1px solid #282d3a; border-radius: 5px;
    padding: 1px 6px; font-size: 8pt; }}
QLabel#navSection {{ color: #5e6678; font-size: 8pt; font-weight: bold; letter-spacing: 1px; padding: 6px 8px 2px 8px; }}
QPushButton#navBtn {{ background: transparent; color: #8b93a6; border: 1px solid transparent; border-radius: 7px;
    padding: 8px 10px; text-align: left; font-size: 9.5pt; }}
QPushButton#navBtn:hover {{ background: #1c2029; color: #edf0f5; border-color: transparent; }}
QPushButton#navBtn:checked {{ background: {soft}; color: #edf0f5; border: 1px solid {accent}; font-weight: 600; }}
QFrame#playerCard {{ background: #1c2029; border: 1px solid #282d3a; border-radius: 8px; }}
QFrame#playerCard QLabel {{ background: transparent; }}
QWidget#headerBar {{ background: #161920; border-bottom: 1px solid #282d3a; }}
QWidget#headerBar QLabel {{ background: transparent; }}
QLabel#pageTitle {{ font-size: 11pt; font-weight: 600; color: #edf0f5; }}
QLabel#playerPill {{ background: #1c2029; color: #cbd2e0; border: 1px solid #282d3a; border-radius: 12px;
    padding: 3px 10px; font-size: 8.5pt; }}
QWidget#logBar {{ background: #161920; border-top: 1px solid #282d3a; }}
QPushButton#logToggle {{ background: transparent; border: none; color: #8b93a6; padding: 2px 8px; font-size: 8.5pt; }}
QPushButton#logToggle:hover {{ color: #edf0f5; background: #1c2029; border-radius: 4px; }}
QTabWidget#mainTabs::pane {{ border: none; background: #0f1115; }}
QTabWidget::pane {{ border: 1px solid #282d3a; border-radius: 8px; background: #161920; top: -1px; }}
QTabBar::tab {{ background: #161920; padding: 7px 14px; color: #8b93a6; border-bottom: 2px solid transparent;
    margin-right: 2px; }}
QTabBar::tab:hover:!selected {{ color: #edf0f5; }}
QTabBar::tab:selected {{ color: #edf0f5; border-bottom: 2px solid {accent}; font-weight: 600; }}
QPushButton {{ background: #1c2029; color: #edf0f5; border: 1px solid #2b3140; padding: 7px 14px; border-radius: 7px; }}
QPushButton:hover {{ border-color: {accent}; background: #232834; }}
QPushButton:pressed {{ background: #161920; }}
QPushButton:focus {{ border-color: {accent}; }}
QPushButton:disabled {{ color: #5b6273; border-color: #232732; background: #14171d; }}
QPushButton#primary {{ background: {accent}; color: {on_acc}; font-weight: 600; border: none; }}
QPushButton#primary:hover {{ background: {hover}; }}
QPushButton#primary:disabled {{ background: {dis_bg}; color: #8b93a6; }}
QPushButton:checked {{ background: {accent}; color: {on_acc}; font-weight: 600; border-color: {accent}; }}
QToolButton {{ background: #1c2029; border: 1px solid #2b3140; border-radius: 6px; padding: 0px; font-size: 12pt; }}
QToolButton:hover, QToolButton:focus {{ border-color: {accent}; }}
QToolButton:checked {{ background: {accent}; color: {on_acc}; }}
QLineEdit, QComboBox, QPlainTextEdit, QListWidget, QSpinBox {{ background: #14171e; border: 1px solid #2b3140;
    padding: 5px 8px; border-radius: 7px; selection-background-color: {accent}; selection-color: {on_acc}; }}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus, QListWidget:focus {{ border-color: {accent}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: #1a1e27; border: 1px solid #2d3342; border-radius: 6px;
    selection-background-color: {soft}; selection-color: #edf0f5; }}
QListWidget::item {{ padding: 4px; border-radius: 5px; }}
QListWidget::item:selected {{ background: {soft}; color: #edf0f5; border: 1px solid {accent}; }}
QListWidget::item:hover:!selected {{ background: #1c2029; }}
QGroupBox {{ background: #161920; border: 1px solid #282d3a; border-radius: 9px; margin-top: 14px;
    padding: 12px 10px 8px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: {accent}; font-weight: 600;
    background: #161920; }}
QGroupBox QLabel, QGroupBox QCheckBox, QGroupBox QRadioButton {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; background: #2b3140; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {accent}; border: 2px solid #0f1115; width: 13px; height: 13px;
    margin: -6px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: #ffffff; border: 2px solid {accent}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; border: 1px solid #485063;
    background: #14171e; border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px 0; }}
QScrollBar::handle:vertical {{ background: #2d3342; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {accent}; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0 2px; }}
QScrollBar::handle:horizontal {{ background: #2d3342; border-radius: 4px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: {accent}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollArea {{ border: none; background: transparent; }}
QSplitter::handle {{ background: #282d3a; }}
QSplitter::handle:hover {{ background: {accent}; }}
QToolTip {{ background: #1a1e27; color: #edf0f5; border: 1px solid {accent}; border-radius: 5px; padding: 5px 8px; }}
QLabel#drop {{ border: 2px dashed #32394a; border-radius: 10px; color: #8b93a6; background: #14171e; }}
QLabel#hint {{ color: #8b93a6; font-size: 8.5pt; }}
/* v1.0.0 Studio Editor Components (Design 1 + Collapsible Sidebar + Blender/Photoshop Toolbars) */
QWidget#toolRail {{ background: #13161e; border-right: 1px solid #252b38; }}
QWidget#contextBar {{ background: #161a23; border-bottom: 1px solid #252b38; }}
QFrame#studioCard {{ background: #161920; border: 1px solid #282d3a; border-radius: 10px; }}
QFrame#studioCard QLabel, QFrame#studioCard QCheckBox, QFrame#studioCard QRadioButton {{ background: transparent; }}
QFrame#beardCard {{ background: #161d2b; border: 1px solid {accent}; border-radius: 10px; }}
QFrame#beardCard QLabel, QFrame#beardCard QCheckBox {{ background: transparent; }}
QLabel#sectionTag {{ color: #7e889c; font-size: 8pt; font-weight: 700; letter-spacing: 0.8px; }}
QLabel#statusOk {{ background: rgba(16, 185, 129, 0.16); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45);
    border-radius: 6px; padding: 2px 8px; font-size: 8pt; font-weight: 600; }}
QLabel#statusWarn {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.5);
    border-radius: 6px; padding: 2px 8px; font-size: 8pt; font-weight: 600; }}
QPushButton#sideToggle {{ background: #1c2029; color: #cbd2e0; border: 1px solid #2b3140; border-radius: 6px;
    padding: 4px; min-width: 32px; max-width: 34px; min-height: 26px; }}
QPushButton#sideToggle:hover {{ border-color: {accent}; color: #ffffff; background: #232834; }}
QPushButton#toolBtn, QToolButton#toolBtn {{ background: transparent; color: #9aa3b5; border: 1px solid transparent; border-radius: 7px;
    padding: 3px 1px 2px 1px; font-size: 7pt; font-weight: 700; min-width: 38px; max-width: 38px; min-height: 40px; max-height: 40px; }}
QPushButton#toolBtn:hover, QToolButton#toolBtn:hover {{ background: #1e2433; color: #ffffff; border-color: #2e374a; }}
QPushButton#toolBtn:checked, QToolButton#toolBtn:checked {{ background: {accent}; color: {on_acc}; border: 1px solid {accent}; font-weight: 700; }}
QToolButton#toolBtnIcon {{ background: transparent; color: #9aa3b5; border: 1px solid transparent; border-radius: 7px;
    padding: 2px; min-width: 38px; max-width: 38px; min-height: 34px; max-height: 34px; }}
QToolButton#toolBtnIcon:hover {{ background: #1e2433; color: #ffffff; border-color: #2e374a; }}
QToolButton#toolBtnIcon:checked {{ background: {accent}; color: {on_acc}; border: 1px solid {accent}; }}
QPushButton#toolBtnSafe, QToolButton#toolBtnSafe {{ background: rgba(245, 158, 11, 0.20); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.55);
    border-radius: 7px; padding: 3px 1px 2px 1px; font-size: 7pt; font-weight: 700; min-width: 38px; max-width: 38px; min-height: 40px; max-height: 40px; }}
QPushButton#toolBtnSafe:checked, QToolButton#toolBtnSafe:checked {{ background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.65); }}
QPushButton#camBtn {{ background: #1b202b; color: #9aa3b5; border: 1px solid #293040; border-radius: 6px;
    padding: 3px 7px; font-size: 8.5pt; }}
QPushButton#camBtn:hover {{ color: #ffffff; border-color: {accent}; background: #232a3a; }}
QPushButton#camBtn:checked {{ background: {accent}; color: {on_acc}; border-color: {accent}; font-weight: 600; }}
QPushButton#segBtn {{ background: #141821; color: #9aa3b5; border: 1px solid #282f3f; border-radius: 6px;
    padding: 5px 10px; font-size: 8.5pt; }}
QPushButton#segBtn:hover {{ color: #ffffff; border-color: {accent}; }}
QPushButton#segBtn:checked {{ background: {accent}; color: {on_acc}; border-color: {accent}; font-weight: 600; }}
QPushButton#swatchChip {{ border-radius: 11px; border: 2px solid #2e3648; min-width: 22px; max-width: 22px;
    min-height: 22px; max-height: 22px; padding: 0px; }}
QPushButton#swatchChip:hover {{ border-color: #ffffff; }}
QPushButton#dangerBtn {{ background: #2c191f; color: #fca5a5; border: 1px solid #6b2532; border-radius: 6px; padding: 4px 10px; font-size: 8.5pt; }}
QPushButton#dangerBtn:hover {{ background: #422029; border-color: #e11d48; }}
QPushButton#collapseBtn {{ background: #181c26; color: #9aa3b5; border: 1px solid #282d3a; border-radius: 7px;
    padding: 6px 10px; text-align: left; font-weight: 600; font-size: 8.5pt; }}
QPushButton#collapseBtn:hover {{ color: #edf0f5; border-color: {accent}; }}
QProgressBar {{ background: #14171e; border: 1px solid #2b3140; border-radius: 6px; text-align: center;
    color: #edf0f5; font-size: 8pt; font-weight: 600; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 5px; }}
"""


STYLE = build_style('cobalt')


PERSISTENT_SCRIPTS = {'fit', 'portrait', 'export', 'texedit'}
WORKER_SENTINEL = '__OKARIN_DONE__'


class PersistentWorker(QObject):
    """Long-lived pipeline worker process (`worker_daemon.py`) that keeps MediaPipe, Depth Anything V2,
    DINOv2, FLAME, hair bank, and library index warm in RAM across steps and across Batch players."""

    def __init__(self, parent, py_getter, threads=None, gpu_getter=None):
        super().__init__(parent)
        self._py_getter = py_getter
        self._threads = threads
        self._gpu_getter = gpu_getter
        self._proc = None
        self._buf = ''
        self._req_id = 0
        self._active = None  # (req_id, on_line, on_done)

    def is_running(self):
        return self._active is not None

    def ensure_started(self):
        if self._proc is not None and self._proc.state() != QProcess.NotRunning:
            return
        self._buf = ''
        proc = QProcess(self)
        proc.setWorkingDirectory(str(APP))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        gpu_mode = (self._gpu_getter() if callable(self._gpu_getter) else 'auto') or 'auto'
        env.insert('OKARIN_GPU', str(gpu_mode))
        if self._threads:
            env.insert('OKARIN_WORKER_THREADS', str(self._threads))
            env.insert('OKARIN_ORT_THREADS', str(self._threads))
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._on_stdout)
        proc.finished.connect(self._on_exit)
        self._proc = proc
        if FROZEN:
            proc.start(str(WORKER), ['--run', 'worker_daemon.py'])
        else:
            proc.start(self._py_getter(), ['worker_daemon.py'])

    def submit(self, args, on_line, on_done):
        self.ensure_started()
        self._req_id += 1
        rid = self._req_id
        self._active = (rid, on_line, on_done)
        payload = json.dumps({'id': rid, 'args': [str(a) for a in args]}) + '\n'
        self._proc.write(payload.encode('utf-8'))

    def _on_stdout(self):
        if self._proc is None:
            return
        chunk = bytes(self._proc.readAllStandardOutput()).decode('utf-8', 'replace')
        self._buf += chunk
        while '\n' in self._buf:
            line, self._buf = self._buf.split('\n', 1)
            line = line.rstrip('\r')
            if line.startswith(WORKER_SENTINEL + ' '):
                parts = line.split()
                if len(parts) >= 3 and self._active is not None:
                    try:
                        rid, code = int(parts[1]), int(parts[2])
                    except ValueError:
                        continue
                    if rid == self._active[0]:
                        _, _, cb = self._active
                        self._active = None
                        cb(code)
            elif self._active is not None:
                self._active[1](line)

    def _on_exit(self, code, _status):
        if self._buf.strip() and self._active is not None:
            self._active[1](self._buf.strip())
        self._buf = ''
        self._proc = None
        if self._active is not None:
            _, _, cb = self._active
            self._active = None
            cb(code if code != 0 else 1)

    def kill(self):
        self._active = None
        proc = self._proc
        self._proc = None
        if proc is not None and proc.state() != QProcess.NotRunning:
            proc.kill()
            proc.waitForFinished(1000)

    def shutdown(self):
        proc = self._proc
        if proc is None or proc.state() == QProcess.NotRunning:
            self._proc = None
            self._active = None
            return
        if self._active is not None:
            self.kill()
            return
        self._proc = None
        try:
            proc.write(b'{"cmd":"quit"}\n')
            proc.closeWriteChannel()
            if not proc.waitForFinished(1500):
                proc.kill()
                proc.waitForFinished(500)
        except Exception:  # noqa: BLE001
            proc.kill()


def load_settings():
    s = {'python': sys.executable, 'library': str(APP / 'library'), 'out_root': str(APP / 'HASIL'),
         'cpk_root': '', 'theme': 'cobalt'}
    if SETTINGS.exists():
        s.update(json.loads(SETTINGS.read_text(encoding='utf-8')))
    return s



class CheckValue(QCheckBox):
    """Checkbox with the slider interface (value / setValue 0-1) the option dicts use."""
    def value(self):
        return int(self.isChecked())

    def setValue(self, v):
        self.setChecked(bool(v))


class BeardSwitch(QCheckBox):
    """Tri-state beard/moustache switch (-1 = auto from photo, 0 = explicit OFF, 1 = explicit ON).
    Visually displays the real detected state after Generate via set_detected(bool) without overriding
    auto mode until the user explicitly toggles it."""
    def __init__(self, text):
        super().__init__(text)
        self._auto = True
        self.clicked.connect(self._user_toggled)

    def _user_toggled(self, _checked):
        self._auto = False

    def value(self):
        return -1 if self._auto else int(self.isChecked())

    def setValue(self, v):
        iv = int(v)
        self.blockSignals(True)
        if iv < 0:
            self._auto = True
            self.setChecked(False)
        else:
            self._auto = False
            self.setChecked(bool(iv))
        self.blockSignals(False)

    def set_detected(self, active):
        """Reflect detected build state visually in auto mode (or keep explicit user value)."""
        if self._auto:
            self.blockSignals(True)
            self.setChecked(bool(active))
            self.blockSignals(False)

class ComboValue(QComboBox):
    """Combo box with the slider interface (value / setValue = item index) the option dicts use."""
    def value(self):
        return max(self.currentIndex(), 0)

    def setValue(self, v):
        self.setCurrentIndex(int(v))


class HairGenValue(QWidget):
    """Segmented Hair Mode selector (Donor Library | AI Hybrid 3D): value 0 or 2. AI Adaptif (1) is gone from the
    UI; an old project's 1 opens as AI Hybrid 3D. `chk` and the hidden `dir_box` (comb direction, used only by the
    from-scratch fallback) stay for the option dicts."""
    from PySide6.QtCore import Signal
    changed = Signal()

    def __init__(self):
        super().__init__()
        from PySide6.QtWidgets import QButtonGroup
        import hairgen
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        seg = QHBoxLayout()
        seg.setSpacing(4)
        self._seg_group = QButtonGroup(self)
        self._seg_group.setExclusive(True)
        self.seg_btns = {}
        for val, label, tip in (
            (0, 'Donor Library', 'Pakai model rambut donor langsung dari library sesuai kandidat.'),
            (2, 'AI Hybrid 3D ★', 'Pilih topologi Konami terbaik (12.186 varian), lepas headband, sculpt 3D & warna sinkron.')
        ):
            b = QPushButton(label, objectName='segBtn')
            b.setCheckable(True)
            b.setChecked(val == 0)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, v=val: self.setValue(v))
            self._seg_group.addButton(b, val)
            self.seg_btns[val] = b
            seg.addWidget(b, 1)
        lay.addLayout(seg)
        self.chk = QCheckBox('Generate rambut dengan AI (dari foto)')
        self.chk.hide()
        self.dir_box = ComboValue()
        for label in hairgen.DIRS:
            self.dir_box.addItem(label)
        self.dir_box.hide()
        self.chk.toggled.connect(self._on_change)

    def _on_change(self, *_):
        v = self.value()
        for val, b in self.seg_btns.items():
            b.blockSignals(True)
            b.setChecked(val == v)
            b.blockSignals(False)
        self.changed.emit()

    def value(self):
        return 2 if self.chk.isChecked() else 0

    def setValue(self, v):
        self.chk.blockSignals(True)
        self.chk.setChecked(int(v) > 0)
        self.chk.blockSignals(False)
        self._on_change()


class ColorValue(QPushButton):
    """Color button with the slider interface (value / setValue 0xRRGGBB) the option dicts use."""
    from PySide6.QtCore import Signal
    changed = Signal()

    def __init__(self, text):
        super().__init__(text)
        self._rgb = 0
        self.clicked.connect(self._pick)

    def value(self):
        return self._rgb

    def setValue(self, v):
        self._rgb = int(v)
        r, g, b = (self._rgb >> 16) & 255, (self._rgb >> 8) & 255, self._rgb & 255
        self.setStyleSheet(f'background: rgb({r},{g},{b}); color: {"#17181b" if r + g + b > 380 else "#f0f0f0"};')
        self.changed.emit()

    def _pick(self):
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog
        c = QColorDialog.getColor(QColor((self._rgb >> 16) & 255, (self._rgb >> 8) & 255, self._rgb & 255), self)
        if c.isValid():
            self.setValue((c.red() << 16) | (c.green() << 8) | c.blue())


class FitLabel(QLabel):
    """Shows a pixmap scaled to the label's current size, rescaling whenever it resizes."""

    def __init__(self, text=''):
        super().__init__(text)
        self.setAlignment(Qt.AlignCenter)
        # without this the label asks for its current pixmap's size: every resize grows the window
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(1, 1)
        self.src = None

    def set_image(self, path):
        self.src = QPixmap(str(path))
        self._fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        if self.src and not self.src.isNull():
            self.setPixmap(self.src.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class DropLabel(FitLabel):
    """Photo drop zone; calls on_files([paths]) for dropped images (one or several)."""

    def __init__(self, on_files):
        super().__init__('Tarik & lepas foto wajah di sini (boleh beberapa sekaligus)\n'
                         'foto depan + foto ¾ / samping 90° · jpg / png / webp')
        self.setObjectName('drop')
        self.setMinimumSize(320, 360)
        self.setAcceptDrops(True)
        self.on_files = on_files

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls()]
        paths = [p for p in paths if p.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        if paths:
            self.on_files(paths)


def _switch_work_variant(work_dir, player_id, tag):
    """Pure-stdlib Dual-Mode variant swap (ZERO pipeline/matplotlib imports so GUI & frozen exe never crash)."""
    import shutil
    work_dir = Path(work_dir)
    vdir = work_dir / f'_variants_{player_id}' / tag
    src_face = vdir / player_id
    if not src_face.exists():
        return None
    dst_face = work_dir / player_id
    if dst_face.exists():
        shutil.rmtree(dst_face)
    shutil.copytree(src_face, dst_face)
    for nm in (f'fitcache_{player_id}.npz', f'texraw_{player_id}.png', f'nrmraw_{player_id}.png'):
        p = vdir / nm
        if p.exists():
            shutil.copy2(p, work_dir / nm)
    for p in work_dir.glob(f'hairraw_{player_id}_*.png'):
        p.unlink(missing_ok=True)
    for p in vdir.glob(f'hairraw_{player_id}_*.png'):
        shutil.copy2(p, work_dir / p.name)
    mpath = work_dir / f'variants_{player_id}.json'
    meta = json.loads(mpath.read_text(encoding='utf-8')) if mpath.exists() else {'variants': {}}
    meta['active'] = tag
    mpath.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def work_files(pid, saved=False):
    """Every work file of one face: its build folder, optional Dual-Mode `_variants_<id>` folder, and
    <kind>_<id>.* / <kind>_<id>_<part>.* files. saved: the ones a project keeps - not prehair_<id>.pkl."""
    files = set(WORK.glob(f'*_{pid}.*')) | set(WORK.glob(f'*_{pid}_*.*'))
    if saved:
        files = {f for f in files if f.suffix != '.pkl'}
    dirs = [d for d in (WORK / pid, WORK / f'_variants_{pid}') if d.is_dir()]
    return dirs + sorted(files)


def write_project_files(pid, name, photos, state):
    """proyek/<name> (<id>)/: the face's work files, its photos [(path, kind, off_front[, side points])] and state (the GUI's, see
    Main.save_project) -> the folder. The old copy goes only once the new one is complete."""
    import shutil
    from export import safe_name
    dst = PROJECTS / safe_name(f'{name or pid} ({pid})')
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / 'work').mkdir(parents=True)
    (tmp / 'foto').mkdir()
    for f in work_files(pid, saved=True):
        (shutil.copytree if f.is_dir() else shutil.copy2)(f, tmp / 'work' / f.name)
    shots = []
    for i, (src, kind, off, *pts) in enumerate(photos):
        src = Path(src)
        n = f'{i:02d}_{src.name}'
        if src.exists():
            shutil.copy2(src, tmp / 'foto' / n)
        shots.append({'file': n, 'kind': kind, 'off_front': off, **({'side_points': pts[0]} if pts and pts[0] else {})})
    (tmp / PROJECT_FILE).write_text(json.dumps({**state, 'photos': shots}, indent=1), encoding='utf-8')
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return dst


class Main(QMainWindow):
    NAV_ITEMS = (
        ('01   Foto & Profil',    '01 · Foto & Identitas Pemain',  'workflow'),
        ('02   Generate',         '02 · Generate & Pemilihan Model', 'workflow'),
        ('03   Bentuk & Tekstur', '03 · Bentuk 3D & Tekstur',      'workflow'),
        ('04   Edit Tekstur',     '04 · Editor Tekstur UV & Tato', 'workflow'),
        ('05   Preview 3D',       '05 · Preview Akhir & Miniface', 'workflow'),
        ('06   Pasang ke Game',   '06 · Export & Pasang ke PES 2021', 'workflow'),
        ('07   Pengaturan',       '07 · Pengaturan & Library',     'system'),
    )
    NAV_ICONS = (
        'nav_photo',
        'nav_generate',
        'nav_shape',
        'nav_editor',
        'nav_preview',
        'nav_install',
        'nav_settings',
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'Okarin Face Generator {VERSION} — foto ke face PES 2021')
        ico = _app_icon()
        if not ico.isNull():
            self.setWindowIcon(ico)
        self.resize(1340, 840)
        self.s = load_settings()
        self.photo, self.extra_photos = None, []
        self._main_manual = False  # the user picked the main photo: don't auto-pick the most frontal one
        self.ranks = {'bases': [], 'hairs': []}
        self.tex = {}
        self.proc = None
        self._worker = None
        self.queue = []

        self.tabs = QTabWidget(objectName='mainTabs')
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().hide()
        self.tabs.addTab(self._tab_photo(), '01  FOTO')
        self.gen_tab = self._tab_generate()
        self.tabs.addTab(self.gen_tab, '02  GENERATE')
        self.tabs.addTab(self._tab_shape(), '03  BENTUK && TEKSTUR')  # && = literal & in Qt labels
        self.tabs.addTab(self._tab_editor(), '04  EDIT TEKSTUR')
        self.preview_tab = self._tab_preview()
        self.tabs.addTab(self.preview_tab, '05  PREVIEW')
        self.tabs.addTab(self._tab_install(), '06  PASANG KE GAME')
        self.tabs.addTab(self._tab_settings(), '07  PENGATURAN')

        # Left collapsible navigation sidebar + top header bar + collapsible bottom log drawer
        root = QWidget()
        root_lay = QHBoxLayout(root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)
        self.sidebar = self._build_sidebar()
        root_lay.addWidget(self.sidebar)

        stage = QWidget()
        stage_lay = QVBoxLayout(stage)
        stage_lay.setContentsMargins(0, 0, 0, 0)
        stage_lay.setSpacing(0)
        stage_lay.addWidget(self._build_header_bar())

        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMinimumHeight(90)
        self.log.hide()
        self._split = QSplitter(Qt.Vertical)
        self._split.addWidget(self.tabs)
        self._split.addWidget(self.log)
        self._split.setStretchFactor(0, 1)
        self._split.setStretchFactor(1, 0)
        stage_lay.addWidget(self._split, 1)
        root_lay.addWidget(stage, 1)
        self.setCentralWidget(root)

        self._build_menubar()
        self.log_toggle_btn = QPushButton('Tampilkan Log', objectName='logToggle')
        icons.set_icon(self.log_toggle_btn, 'chevron_up', role='muted', size=14)
        self.log_toggle_btn.clicked.connect(lambda: self._toggle_log())
        self.statusBar().addPermanentWidget(self.log_toggle_btn)

        self.tabs.currentChanged.connect(self._sync_nav)
        self.name.textChanged.connect(self._sync_player_badge)
        self.pid.textChanged.connect(self._sync_player_badge)
        self._sync_nav(0)
        self._sync_player_badge()
        self._toggle_sidebar(self.s.get('sidebar_visible', True), save=False)
        self._apply_theme(self.s.get('theme', 'cobalt'), save=False)
        self.statusBar().showMessage('Siap. Tambahkan foto depan untuk memulai.')

    def _build_sidebar(self):
        from PySide6.QtWidgets import QButtonGroup
        side = QWidget(objectName='sidebar')
        side.setFixedWidth(220)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(10, 12, 10, 12)
        lay.setSpacing(4)

        brand = QHBoxLayout()
        brand.setContentsMargins(4, 0, 4, 8)
        logo_p = _asset('packaging/app_logo.png')
        if logo_p.is_file():
            badge = QLabel()
            badge.setFixedSize(28, 28)
            badge.setAlignment(Qt.AlignCenter)
            badge.setPixmap(QPixmap(str(logo_p)).scaled(28, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            badge = QLabel('O', objectName='brandBadge')
            badge.setFixedSize(26, 26)
            badge.setAlignment(Qt.AlignCenter)
        title = QLabel('OKARIN', objectName='brandName')
        ver = QLabel(f'v{VERSION}', objectName='verPill')
        brand.addWidget(badge)
        brand.addWidget(title)
        brand.addStretch()
        brand.addWidget(ver)
        lay.addLayout(brand)

        self.nav_btns = []
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        lay.addWidget(QLabel('ALUR KERJA', objectName='navSection'))
        sys_added = False
        for i, (label, _title, section) in enumerate(self.NAV_ITEMS):
            if section == 'system' and not sys_added:
                sep = QFrame()
                sep.setFrameShape(QFrame.HLine)
                sep.setStyleSheet('color: #282d3a; margin: 6px 4px;')
                lay.addWidget(sep)
                lay.addWidget(QLabel('SISTEM', objectName='navSection'))
                sys_added = True
            b = QPushButton(label.replace('&', '&&'), objectName='navBtn')
            b.setCheckable(True)
            icons.set_icon(b, self.NAV_ICONS[i], role='nav', size=16)
            b.clicked.connect(lambda _c=False, idx=i: self.tabs.setCurrentIndex(idx))
            self._nav_group.addButton(b, i)
            self.nav_btns.append(b)
            lay.addWidget(b)

        lay.addStretch()
        card = QFrame(objectName='playerCard')
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(3)
        self.side_player_name = QLabel('Belum ada pemain')
        self.side_player_name.setStyleSheet('font-weight: 600; font-size: 9pt;')
        self.side_player_meta = QLabel('ID — · 0 foto')
        self.side_player_meta.setObjectName('hint')
        cl.addWidget(self.side_player_name)
        cl.addWidget(self.side_player_meta)
        lay.addWidget(card)
        return side

    def _build_header_bar(self):
        bar = QWidget(objectName='headerBar')
        bar.setFixedHeight(46)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(10, 6, 14, 6)
        lay.setSpacing(10)
        self.side_toggle_btn = QPushButton('', objectName='sideToggle')
        icons.set_icon(self.side_toggle_btn, 'sidebar_collapse', role='default', size=16)
        self.side_toggle_btn.setToolTip('Sembunyikan / tampilkan menu navigasi kiri (Ctrl+\\)')
        self.side_toggle_btn.clicked.connect(lambda: self._toggle_sidebar())
        lay.addWidget(self.side_toggle_btn)
        self.page_title = QLabel(self.NAV_ITEMS[0][1], objectName='pageTitle')
        lay.addWidget(self.page_title)
        self.btn_back_batch = QPushButton('Kembali ke Batch', objectName='camBtn')
        icons.set_icon(self.btn_back_batch, 'arrow_left', role='default', size=14)
        self.btn_back_batch.setToolTip('Kembali ke jendela Generate Massal (perubahan yang disimpan otomatis tersinkron)')
        self.btn_back_batch.clicked.connect(self.open_batch)
        self.btn_back_batch.hide()
        lay.addWidget(self.btn_back_batch)
        lay.addStretch()
        self.player_pill = QLabel('●  Belum ada foto', objectName='playerPill')
        lay.addWidget(self.player_pill)
        btn_save = QPushButton('Simpan')
        icons.set_icon(btn_save, 'save', role='default', size=15)
        btn_save.setToolTip('Simpan proyek face saat ini (Ctrl+S)')
        btn_save.clicked.connect(lambda: self.save_project())
        btn_exp = QPushButton('Export Face', objectName='primary')
        icons.set_icon(btn_exp, 'export', role='primary', size=15)
        btn_exp.setToolTip('Buka halaman Export & Pasang ke Game')
        btn_exp.clicked.connect(lambda: self.tabs.setCurrentIndex(5))
        lay.addWidget(btn_save)
        lay.addWidget(btn_exp)
        return bar

    def _build_menubar(self):
        mb = self.menuBar()

        m_file = mb.addMenu('File')
        a_new = QAction('Proyek Baru', self)
        a_new.setShortcut(QKeySequence('Ctrl+N'))
        a_new.triggered.connect(self._new_project)
        a_open = QAction('Buka Proyek…', self)
        a_open.setShortcut(QKeySequence('Ctrl+O'))
        a_open.triggered.connect(lambda: self.open_project())
        a_save = QAction('Simpan Proyek', self)
        a_save.setShortcut(QKeySequence('Ctrl+S'))
        a_save.triggered.connect(lambda: self.save_project())
        a_batch = QAction('Generate Massal (Excel / CSV)…', self)
        a_batch.setShortcut(QKeySequence('Ctrl+B'))
        a_batch.triggered.connect(self.open_batch)
        a_stor = QAction('Manajemen Penyimpanan (Hasil / Work / Proyek)…', self)
        a_stor.setShortcut(QKeySequence('Ctrl+Shift+M'))
        a_stor.triggered.connect(lambda: self.open_storage_manager(0))
        a_exp = QAction('Export & Pasang ke Game', self)
        a_exp.setShortcut(QKeySequence('Ctrl+E'))
        a_exp.triggered.connect(self.export)
        a_quit = QAction('Keluar', self)
        a_quit.triggered.connect(self.close)
        for act in (a_new, a_open, a_save):
            m_file.addAction(act)
        m_file.addSeparator()
        m_file.addAction(a_batch)
        m_file.addAction(a_stor)
        m_file.addSeparator()
        m_file.addAction(a_exp)
        m_file.addAction(a_quit)

        m_edit = mb.addMenu('Edit')
        a_rshape = QAction('Reset Bentuk 3D', self)
        a_rshape.triggered.connect(lambda: [s.setValue(0) for s in self.sliders.values()])
        a_rtex = QAction('Reset Tekstur', self)
        a_rtex.triggered.connect(self._reset_tex_controls)
        a_rhair = QAction('Reset Rambut', self)
        a_rhair.triggered.connect(self._reset_hair_controls)
        for act in (a_rshape, a_rtex, a_rhair):
            m_edit.addAction(act)

        m_lib = mb.addMenu('Library')
        a_build = QAction('Bangun / Perbarui Library', self)
        a_build.triggered.connect(self.build_library)
        a_src = QAction('Kelola Sumber Base…', self)
        a_src.triggered.connect(lambda: self.tabs.setCurrentIndex(6))
        m_lib.addAction(a_build)
        m_lib.addAction(a_src)

        m_view = mb.addMenu('Tampilan')
        self.act_sidebar = QAction('Tampilkan Menu Navigasi Kiri', self, checkable=True)
        self.act_sidebar.setChecked(True)
        self.act_sidebar.setShortcut(QKeySequence('Ctrl+\\'))
        self.act_sidebar.triggered.connect(lambda checked: self._toggle_sidebar(checked))
        m_view.addAction(self.act_sidebar)
        self.act_log = QAction('Tampilkan Panel Log Proses', self, checkable=True)
        self.act_log.setShortcut(QKeySequence('Ctrl+`'))
        self.act_log.triggered.connect(lambda checked: self._toggle_log(checked))
        m_view.addAction(self.act_log)
        m_view.addSeparator()
        m_theme = m_view.addMenu('Tema Warna')
        self._theme_group = QActionGroup(self)
        self._theme_group.setExclusive(True)
        self.theme_actions = {}
        for key, (label, *_rest) in THEMES.items():
            act = QAction(label, self, checkable=True)
            act.triggered.connect(lambda _c=False, k=key: self._apply_theme(k))
            self._theme_group.addAction(act)
            m_theme.addAction(act)
            self.theme_actions[key] = act

        m_help = mb.addMenu('Bantuan')
        a_guide = QAction('Panduan Singkat', self)
        a_guide.triggered.connect(lambda: QMessageBox.information(self, 'Panduan Singkat',
            '1. Foto & Profil: tambahkan foto wajah depan yang terang, isi Nama & Face ID.\n'
            '2. Generate: klik BUAT FACE OTOMATIS (atau centang Rambut AI dari foto).\n'
            '3. Bentuk & Tekstur: haluskan bentuk 3D, warna kulit, rambut, atau sculpt.\n'
            '4. Edit Tekstur: perbaiki detail wajah, tato lengan/paha, atau janggut.\n'
            '5. Preview & Pasang: cek 3 sudut + lengan/paha, lalu klik EXPORT.'))
        a_about = QAction('Tentang Okarin', self)
        a_about.triggered.connect(lambda: QMessageBox.information(self, 'Tentang Okarin',
            f'Okarin Face Generator {VERSION}\nFoto → Face PES 2021 (offline CPU, FLAME 2023 + Depth Anything V2 + AI Hair Hybrid 3D).'))
        m_help.addAction(a_guide)
        m_help.addAction(a_about)

    def _new_project(self):
        self.photo_list.clear()
        self.name.clear()
        self.pid.clear()
        self._sync_photos()
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage('Proyek baru siap. Tambahkan foto depan.')

    def _sync_nav(self, idx):
        if 0 <= idx < len(self.nav_btns):
            self.nav_btns[idx].setChecked(True)
            self.page_title.setText(lang.T(self.NAV_ITEMS[idx][1]))

    def _sync_player_badge(self):
        nm = self.name.text().strip() or lang.T('Belum ada pemain')
        pid = self.pid.text().strip() or '—'
        n_ph = self.photo_list.count() if hasattr(self, 'photo_list') else 0
        self.side_player_name.setText(nm)
        self.side_player_meta.setText(lang.T('ID {pid} · {n} foto').format(pid=pid, n=n_ph))
        self.player_pill.setText(f'●  {nm}  ·  ID {pid}' if self.photo else lang.T('●  Belum ada foto'))

    def _toggle_sidebar(self, show=None, save=True):
        vis = (not self.sidebar.isVisible()) if show is None else bool(show)
        self.sidebar.setVisible(vis)
        if hasattr(self, 'side_toggle_btn'):
            icons.set_icon(self.side_toggle_btn, 'sidebar_collapse' if vis else 'sidebar_expand', role='default', size=16)
            self.side_toggle_btn.setToolTip(lang.T('Sembunyikan menu navigasi kiri (Ctrl+\\)' if vis else
                                                   'Tampilkan menu navigasi kiri (Ctrl+\\)'))
        if hasattr(self, 'act_sidebar'):
            self.act_sidebar.setChecked(vis)
        if save:
            self._save('sidebar_visible', vis)

    def _toggle_log(self, show=None):
        vis = (not self.log.isVisible()) if show is None else bool(show)
        self.log.setVisible(vis)
        if vis:
            self._split.setSizes([660, 140])
        if hasattr(self, 'act_log'):
            self.act_log.setChecked(vis)
        if hasattr(self, 'log_toggle_btn'):
            icons.set_icon(self.log_toggle_btn, 'chevron_down' if vis else 'chevron_up', role='muted', size=14)
            self.log_toggle_btn.setText(lang.T('Sembunyikan Log' if vis else 'Tampilkan Log'))

    def _apply_theme(self, key, save=True):
        if key not in THEMES:
            key = 'cobalt'
        _, accent, _hover, on_acc, *_ = THEMES[key]
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_style(key))
        icons.apply_theme(accent, on_acc)
        if hasattr(self, 'theme_actions') and key in self.theme_actions:
            self.theme_actions[key].setChecked(True)
        if hasattr(self, 'theme_box'):
            self.theme_box.blockSignals(True)
            self.theme_box.setCurrentIndex(max(0, self.theme_box.findData(key)))
            self.theme_box.blockSignals(False)
        if save:
            self._save('theme', key)
            self.statusBar().showMessage(f"Tema warna: {THEMES[key][0]}")

    # ---- tabs -------------------------------------------------------------------------
    def _tab_photo(self):
        """Tab 01 (Design 1 Studio): large portrait drop stage + horizontal photo filmstrip on the left,
        clean player identity & AI 3D solver cards on the right."""
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QListView, QListWidget
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(14)

        # Left 7/12: Studio Photo Stage + Quick Action Bar + Horizontal Filmstrip
        left = QVBoxLayout()
        left.setSpacing(10)
        stage_card = QFrame(objectName='studioCard')
        sl = QVBoxLayout(stage_card)
        sl.setContentsMargins(10, 10, 10, 10)
        sl.setSpacing(8)
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self.photo_stage_badge = QLabel('Belum ada foto utama', objectName='playerPill')
        top_bar.addWidget(self.photo_stage_badge)
        top_bar.addStretch()
        pick = QPushButton('Tambah Foto…', objectName='primary')
        icons.set_icon(pick, 'photo_plus', role='primary', size=15)
        pick.clicked.connect(self.pick_photo)
        main_btn = QPushButton('Jadikan Utama')
        icons.set_icon(main_btn, 'star', role='default', size=15)
        main_btn.clicked.connect(self.make_main_photo)
        side_pts_btn = QPushButton('Titik Samping 90°…')
        icons.set_icon(side_pts_btn, 'target', role='default', size=15)
        side_pts_btn.setToolTip('Untuk foto samping 90°: klik ujung hidung, sudut luar mata, bawah dagu dan depan lubang '
                                'telinga (urutan bebas). Sudut kamera foto samping (miring kepala, skala) jadi pasti, '
                                'dan garis profilnya ikut membentuk wajah. Tanpa titik, kamera foto samping dicari otomatis.')
        side_pts_btn.clicked.connect(self.mark_side_points)
        rm = QPushButton('Hapus', objectName='dangerBtn')
        icons.set_icon(rm, 'trash', role='danger', size=14)
        rm.clicked.connect(self.remove_photo)
        for b in (pick, main_btn, side_pts_btn, rm):
            top_bar.addWidget(b)
        sl.addLayout(top_bar)
        self.drop = DropLabel(self.add_photos)
        sl.addWidget(self.drop, 1)
        left.addWidget(stage_card, 1)

        strip_card = QFrame(objectName='studioCard')
        stl = QVBoxLayout(strip_card)
        stl.setContentsMargins(10, 8, 10, 8)
        stl.setSpacing(5)
        sh = QHBoxLayout()
        sh.addWidget(QLabel('SUDUT FOTO DIUNGGAH', objectName='sectionTag'))
        sh.addStretch()
        photos_note = QLabel('Utama (★ depan) · Tambahan: ¾ (±30–60°) & samping 90° kiri/kanan')
        photos_note.setObjectName('hint')
        sh.addWidget(photos_note)
        stl.addLayout(sh)
        self.photo_list = QListWidget()
        self.photo_list.setViewMode(QListView.IconMode)
        self.photo_list.setFlow(QListView.LeftToRight)
        self.photo_list.setWrapping(False)
        self.photo_list.setMovement(QListView.Static)
        self.photo_list.setIconSize(QSize(72, 72))
        self.photo_list.setGridSize(QSize(156, 98))
        self.photo_list.setSpacing(4)
        self.photo_list.setFixedHeight(114)
        self.photo_list.currentRowChanged.connect(self._on_photo_selected)
        stl.addWidget(self.photo_list)
        left.addWidget(strip_card)
        lay.addLayout(left, 7)

        # Right 5/12: Project bar + Player Identity card + AI 3D Solver card + Next CTA
        side = QVBoxLayout()
        side.setSpacing(10)
        proj_card = QFrame(objectName='studioCard')
        pl = QHBoxLayout(proj_card)
        pl.setContentsMargins(10, 8, 10, 8)
        pl.setSpacing(8)
        opn = QPushButton('Buka Proyek…')
        icons.set_icon(opn, 'folder_open', role='default', size=15)
        opn.setToolTip('Buka face yang pernah disimpan (otomatis tiap export, atau lewat Simpan proyek) untuk diedit lagi.')
        opn.clicked.connect(lambda: self.open_project())
        self.btn_open_project = opn
        sav = QPushButton('Simpan Proyek')
        icons.set_icon(sav, 'save', role='default', size=15)
        sav.setToolTip('Simpan face ini (foto, pilihan, slider, warna, editan tekstur) ke folder proyek.')
        sav.clicked.connect(lambda: self.save_project())
        pl.addWidget(opn, 1)
        pl.addWidget(sav, 1)
        side.addWidget(proj_card)

        id_card = QFrame(objectName='studioCard')
        il = QVBoxLayout(id_card)
        il.setContentsMargins(12, 10, 12, 12)
        il.setSpacing(8)
        il.addWidget(QLabel('IDENTITAS PEMAIN', objectName='sectionTag'))
        self.name = QLineEdit(placeholderText='Nama pemain')
        self.pid = QLineEdit(placeholderText='Face ID / Player ID, contoh 100117')
        self.pid.setValidator(QIntValidator(1, 999999999))
        form = QFormLayout()
        form.setSpacing(8)
        form.addRow('Nama', self.name)
        form.addRow('Face ID', self.pid)
        il.addLayout(form)
        self.btn_pick_pid = QPushButton('Cari ID dari Player.bin…')
        icons.set_icon(self.btn_pick_pid, 'database_search', role='default', size=15)
        self.btn_pick_pid.setToolTip('Opsional: cari & isi otomatis Nama + Face ID dari file Player.bin patch Anda '
                                     '(atur path Player.bin di Tab 07 Pengaturan, atau tetap isi manual di atas).')
        self.btn_pick_pid.clicked.connect(self._open_player_bin_picker)
        il.addWidget(self.btn_pick_pid)
        id_hint = QLabel('Isi manual Nama & Face ID, atau pilih otomatis dari Player.bin patch (Tab 07).')
        id_hint.setObjectName('hint')
        id_hint.setWordWrap(True)
        il.addWidget(id_hint)
        side.addWidget(id_card)

        solver_card = QFrame(objectName='studioCard')
        svl = QVBoxLayout(solver_card)
        svl.setContentsMargins(12, 10, 12, 12)
        svl.setSpacing(6)
        svl.addWidget(QLabel('ENGINE PEMBACAAN BENTUK 3D', objectName='sectionTag'))
        self.shape_opts = QVBoxLayout()
        self.shape_opts.setSpacing(6)
        svl.addLayout(self.shape_opts)
        side.addWidget(solver_card)

        side.addStretch()
        nxt = QPushButton('Lanjut ke Generate', objectName='primary')
        icons.set_icon(nxt, 'arrow_right', role='primary', size=16)
        nxt.setMinimumHeight(40)
        nxt.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        side.addWidget(nxt)
        lay.addLayout(side, 5)
        return w

    def _on_photo_selected(self, r):
        if r < 0 or r >= self.photo_list.count():
            return
        item = self.photo_list.item(r)
        self.drop.set_image(item.data(Qt.UserRole))
        if hasattr(self, 'photo_stage_badge'):
            self.photo_stage_badge.setText(item.text() or Path(item.data(Qt.UserRole)).name)

    def _tab_generate(self):
        """Tab 02 (Design 1 Studio): unified top command bar + split config cards & 3-card preview + candidate strip."""
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QListView, QListWidget
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(10)

        # Top Unified Studio Command Bar
        cmd_card = QFrame(objectName='studioCard')
        cmd = QHBoxLayout(cmd_card)
        cmd.setContentsMargins(10, 8, 10, 8)
        cmd.setSpacing(8)
        self.btn_auto = QPushButton('BUAT FACE OTOMATIS', objectName='primary')
        icons.set_icon(self.btn_auto, 'bolt', role='primary', size=16)
        self.btn_auto.setMinimumHeight(36)
        self.btn_auto.setToolTip('Satu klik: memilih base & rambut paling mirip, membentuk mesh 3D FLAME, '
                                 'memproyeksikan foto, memproses jenggot & bola mata, lalu merender preview.')
        self.btn_auto.clicked.connect(self.auto)
        self.btn_regen = QPushButton('Generate Ulang Pilihan')
        icons.set_icon(self.btn_regen, 'refresh', role='default', size=15)
        self.btn_regen.clicked.connect(self.generate)
        self.btn_next = QPushButton('Next Base ›')
        self.btn_next.clicked.connect(self.next_base)
        self.btn_batch = QPushButton('Generate Massal…')
        icons.set_icon(self.btn_batch, 'batch', role='default', size=15)
        self.btn_batch.setToolTip('Banyak pemain sekaligus, satu foto depan per pemain; nama & Face ID bisa dari '
                                  'daftar Excel / CSV. Tiap face disimpan sebagai proyek.')
        self.btn_batch.clicked.connect(self.open_batch)
        cmd.addWidget(self.btn_auto, 2)
        cmd.addWidget(self.btn_regen, 1)
        cmd.addWidget(self.btn_next)
        cmd.addStretch()
        cmd.addWidget(self.btn_batch)
        lay.addWidget(cmd_card)

        # Middle Split: Left Config Cards (5) | Right 3 Preview Cards + Quick Candidate Strip (7)
        split = QHBoxLayout()
        split.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(10)
        self.base_box = QComboBox()
        self.hair_box = QComboBox()
        self.beard_box = QComboBox()
        self.beard_box.addItem('Dari rambut (hair base)', '')
        self.pick_btns = {}

        def _picker_row(box, kind):
            pick = QPushButton('Manual…')
            pick.setFixedWidth(82)
            pick.clicked.connect(lambda _c=False, kind=kind: self.pick_manual(kind))
            self.pick_btns[kind] = pick
            r = QHBoxLayout()
            r.setSpacing(6)
            r.addWidget(box, 1)
            r.addWidget(pick)
            return r

        # Card 1: Base Face & 3D Beard
        base_card = QFrame(objectName='studioCard')
        bl = QVBoxLayout(base_card)
        bl.setContentsMargins(12, 10, 12, 10)
        bl.setSpacing(8)
        bl.addWidget(QLabel('BASE FACE & JENGGOT 3D', objectName='sectionTag'))
        bf = QFormLayout()
        bf.setSpacing(7)
        bf.addRow('Base face', _picker_row(self.base_box, 'base'))
        bf.addRow('Jenggot 3D', _picker_row(self.beard_box, 'beard'))
        bl.addLayout(bf)
        self.base_note = QLabel('Base ini memakai mesh kepala khusus (bukan template Konami): rambut donor tidak bisa '
                                'dipindahkan ke base ini, jadi rambut bawaan base yang dipakai. Pilih base lain untuk '
                                'memakai rambut donor.')
        self.base_note.setWordWrap(True)
        self.base_note.setStyleSheet('color: #f0b429;')
        self.base_note.hide()
        self.beard_note = QLabel('Kumis & jenggot 3D diambil dari base ini. On / off dan warnanya bisa diatur di Tab 03 → Tekstur & Jenggot.')
        self.beard_note.setWordWrap(True)
        self.beard_note.setObjectName('hint')
        self.beard_note.hide()
        bl.addWidget(self.base_note)
        bl.addWidget(self.beard_note)
        left.addWidget(base_card)

        # Card 2: Hair Mode & Filters
        hair_card = QFrame(objectName='studioCard')
        hl = QVBoxLayout(hair_card)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(8)
        hl.addWidget(QLabel('MODE RAMBUT & FILTER', objectName='sectionTag'))
        self.hair_ai = HairGenValue()
        self.hair_ai.setValue(texproj.DEFAULTS['hair_gen'])
        self.hair_ai.dir_box.setValue(texproj.DEFAULTS['hair_gen_dir'])
        self.tex['hair_gen'] = self.hair_ai
        self.tex['hair_gen_dir'] = self.hair_ai.dir_box
        self.hair_ai.changed.connect(self._sync_hair_mode)
        hl.addWidget(self.hair_ai)
        hf = QFormLayout()
        hf.setSpacing(7)
        hf.addRow('Donor rambut', _picker_row(self.hair_box, 'hair'))
        self.hair_type = QComboBox()
        for label, key in (('Otomatis (dari foto)', ''), ('Lurus / bergelombang', 'straight'),
                           ('Keriting / kepang / gimbal', 'curly')):
            self.hair_type.addItem(label, key)
        self.hair_type.setToolTip('Bila rambut foto terbaca salah (mis. gimbal terbaca lurus), pilih jenisnya lalu klik '
                                  'BUAT FACE OTOMATIS lagi.')
        self.hair_len = QComboBox()
        for label, key in (('Otomatis (dari foto)', ''), ('Pendek / cepak', 'short'), ('Sedang', 'medium'),
                           ('Panjang (terurai / diikat / ke belakang)', 'long')):
            self.hair_len.addItem(label, key)
        self.hair_len.setToolTip('Rambut panjang yang diikat atau disisir ke belakang terlihat pendek dari depan: pilih '
                                 'panjangnya lalu klik BUAT FACE OTOMATIS lagi.')
        hf.addRow('Jenis rambut', self.hair_type)
        hf.addRow('Panjang', self.hair_len)
        hl.addLayout(hf)
        self.hair_multi_view = CheckValue('Ikuti siluet rambut foto samping/belakang (gondrong/mullet)')
        self.hair_multi_view.setValue(texproj.DEFAULTS['hair_multi_view'])
        self.hair_multi_view.setToolTip(
            'Opsional (MATI bawaan): aktifkan khusus jika Anda mengunggah foto samping 90° / belakang 180° '
            'dan ingin siluet rambut 3D panjang / mullet / ponytail ikut dibentuk mengikuti foto samping & belakang.'
        )
        self.tex['hair_multi_view'] = self.hair_multi_view
        hl.addWidget(self.hair_multi_view)
        self.hair_rb = CheckValue('Kualitas tinggi (Dual: Non-Rakit & Rakit — bisa pilih hasil terbaik)')
        self.hair_rb.setValue(texproj.DEFAULTS['hair_rb'])
        self.hair_rb.setToolTip(
            'AI Hybrid 3D Dual-Mode: membangun versi Non-Rakit sekaligus versi Rakit (membandingkan kandidat teratas, '
            'rakitan 2/3-bagian & bentuk ke foto), lalu menyimpan keduanya agar Anda bisa membandingkan dan memilih '
            'hasil yang paling cocok di Tab 05 Preview atau Tab 03 3D. Hanya saat "AI pilih otomatis".'
        )
        self.tex['hair_rb'] = self.hair_rb
        hl.addWidget(self.hair_rb)
        self.rakit_manual_btn = QPushButton('🧩  Rakit Manual 2-Bagian…')
        self.rakit_manual_btn.setToolTip(
            'Gabungkan 2 donor rambut secara manual pada face yang sudah dibuat: pilih donor Atas/Poni (Cap) '
            'dan donor Samping/Belakang (mode Two-Block/Fade atau Mullet).'
        )
        self.rakit_manual_btn.clicked.connect(self.open_rakit_manual)
        hl.addWidget(self.rakit_manual_btn)
        self.hair_hint = QLabel('Jenis rambut di foto tidak terbaca pasti. Bila keriting / bergelombang tebal, pilih '
                                'Jenis rambut "Keriting" (dan Panjang rambut) lalu klik BUAT FACE OTOMATIS lagi.')
        self.hair_hint.setWordWrap(True)
        self.hair_hint.setObjectName('hint')
        self.hair_hint.hide()
        hl.addWidget(self.hair_hint)
        note = QLabel('Otomatis: 5 kandidat terbaik dari library. Manual: cari ID di seluruh library atau folder face mana pun.')
        note.setWordWrap(True)
        note.setObjectName('hint')
        hl.addWidget(note)
        hl.addStretch()
        left.addWidget(hair_card, 1)
        split.addLayout(left, 5)

        # Right: 3-Card Asset Preview Stage + Quick Candidate Strip
        right = QVBoxLayout()
        right.setSpacing(10)
        prev = QHBoxLayout()
        prev.setSpacing(8)
        self.pick_views = {}
        for kind, title in (('base', 'BASE FACE TERPILIH'), ('hair', 'RAMBUT TERPILIH'),
                            ('beard', 'KUMIS & JENGGOT 3D')):
            card = QFrame(objectName='studioCard')
            col = QVBoxLayout(card)
            col.setContentsMargins(8, 8, 8, 8)
            col.setSpacing(6)
            cap = QLabel(title, objectName='sectionTag')
            cap.setAlignment(Qt.AlignCenter)
            img = FitLabel('—')
            img.setMinimumSize(170, 190)
            img.setStyleSheet('background: #141822; border: 1px solid #262d3d; border-radius: 7px;')
            col.addWidget(cap)
            col.addWidget(img, 1)
            prev.addWidget(card, 1)
            self.pick_views[kind] = img
        right.addLayout(prev, 1)

        strip_box = QFrame(objectName='studioCard')
        sbl = QVBoxLayout(strip_box)
        sbl.setContentsMargins(10, 8, 10, 8)
        sbl.setSpacing(4)
        sbl.addWidget(QLabel('KANDIDAT RAMBUT CEPAT (KLIK UNTUK GANTI INSTAN)', objectName='sectionTag'))
        self.hair_strip = QListWidget()
        self.hair_strip.setViewMode(QListView.IconMode)
        self.hair_strip.setFlow(QListView.LeftToRight)
        self.hair_strip.setWrapping(False)
        self.hair_strip.setMovement(QListView.Static)
        self.hair_strip.setIconSize(QSize(80, 80))
        self.hair_strip.setSpacing(4)
        self.hair_strip.setFixedHeight(132)
        self.hair_strip.setToolTip('Kandidat rambut: klik untuk langsung memasangnya (warna ikut foto). Wajah dari '
                                   'generate terakhir dipakai lagi, jadi cepat.')
        self.hair_strip.itemClicked.connect(lambda it: self._use_hair(it.data(Qt.UserRole)))
        self.hair_strip.hide()
        sbl.addWidget(self.hair_strip)
        right.addWidget(strip_box)

        # Quick 3D Beard Candidate Strip (auto-shown when beard3d ranks 3D beard candidates)
        self.beard_strip_box = QFrame(objectName='studioCard')
        bbl = QVBoxLayout(self.beard_strip_box)
        bbl.setContentsMargins(10, 8, 10, 8)
        bbl.setSpacing(4)
        bbl.addWidget(QLabel('KANDIDAT JENGGOT 3D CEPAT (KLIK UNTUK GANTI)', objectName='sectionTag'))
        self.beard_strip = QListWidget()
        self.beard_strip.setViewMode(QListView.IconMode)
        self.beard_strip.setFlow(QListView.LeftToRight)
        self.beard_strip.setWrapping(False)
        self.beard_strip.setMovement(QListView.Static)
        self.beard_strip.setIconSize(QSize(74, 74))
        self.beard_strip.setSpacing(4)
        self.beard_strip.setFixedHeight(124)
        self.beard_strip.setToolTip('Kandidat jenggot & kumis 3D terbaik: klik untuk langsung memasangnya ke wajah.')
        self.beard_strip.itemClicked.connect(lambda it: self._use_beard(it.data(Qt.UserRole)))
        bbl.addWidget(self.beard_strip)
        self.beard_strip_box.hide()
        right.addWidget(self.beard_strip_box)
        split.addLayout(right, 7)

        lay.addLayout(split, 1)

        self.base_box.currentIndexChanged.connect(lambda _i: self._base_changed())
        self.base_box.currentIndexChanged.connect(lambda _i: self._pick_preview('base'))
        self.hair_box.currentIndexChanged.connect(lambda _i: self._pick_preview('hair'))
        self.hair_box.currentIndexChanged.connect(lambda _i: self._hair_recolor())
        self.hair_box.currentIndexChanged.connect(lambda _i: self._pick_preview('beard'))
        self.beard_box.currentIndexChanged.connect(lambda _i: self._pick_preview('beard'))
        self.beard_box.currentIndexChanged.connect(lambda _i: self.beard_note.setVisible(bool(self.beard_box.currentData())))
        return w

    def _is_template(self, path):
        """Konami template UV layout (only such heads take a donor's hair): the library's flags
        (uv_template.json), else checked on the face itself. None when it cannot be told."""
        if not path:
            return None
        import hairmatch
        import library
        try:
            ok = hairmatch.template_paths(self.lib.text())
            if ok is not None and library.norm(path) in ok:  # flagged when the library was built
                return True
            ref = Path(self.lib.text()) / 'template_uv.npy'
            import numpy as np
            ref = np.load(ref if ref.exists() else hairmatch.TEMPLATE_UV)
            return hairmatch.is_template(hairmatch.skin_uvs(path), ref)
        except Exception:
            return None

    def _sync_hair_mode(self):
        """Toggle donor hair picker vs AI hair-from-photo in Tab 02 (locked altogether on non-template bases)."""
        fixed = self._is_template(self.base_box.currentData()) is False
        ai = bool(self.hair_ai.value())
        self.hair_ai.setEnabled(not fixed)
        # AI hair: the first item means "the AI picks the topology"; any other donor is used as the
        # topology the AI sculpts and colours to the photo (a better look-alike than the AI's own pick)
        if self.hair_box.count():
            self.hair_box.setItemText(0, lang.T('AI pilih otomatis (dari foto)') if ai and not fixed
                                      else lang.T('Bawaan base (tidak dipindah)'))
        if ai != getattr(self, '_hair_ai_was', None) and self.hair_box.count() > 1:
            if ai and self.hair_box.currentIndex() == 1:
                self.hair_box.setCurrentIndex(0)
            elif not ai and self.hair_box.currentIndex() == 0 and getattr(self, '_hair_ai_was', None):
                self.hair_box.setCurrentIndex(1)
        self._hair_ai_was = ai
        self.hair_box.setEnabled(not fixed)
        self.pick_btns['hair'].setEnabled(not fixed)
        if hasattr(self, 'rakit_manual_btn'):
            self.rakit_manual_btn.setEnabled(not fixed)
        if hasattr(self, 'hair_strip'):
            self.hair_strip.setEnabled(not fixed)
        self._pick_preview('hair')

    def _base_changed(self):
        """A base with its own head mesh cannot take a donor's hair: say so, and lock the hair choice."""
        ok = self._is_template(self.base_box.currentData())
        fixed = ok is False
        self.base_note.setVisible(fixed)
        self._sync_hair_mode()
        self.beard_box.setEnabled(not fixed)
        self.pick_btns['beard'].setEnabled(not fixed)
        if hasattr(self, 'beard_strip'):
            self.beard_strip.setEnabled(not fixed)
        self._pick_preview('beard')

    def _pick_preview(self, kind):
        """Front render of the chosen base / hair donor (the picker's cached thumbnail; made in the
        background the first time). Hair "bawaan base" shows the base's own."""
        box = {'base': self.base_box, 'hair': self.hair_box, 'beard': self.beard_box}[kind]
        view = self.pick_views[kind]
        if (kind == 'hair' and hasattr(self, 'hair_ai') and self.hair_ai.isEnabled() and self.hair_ai.value()
                and not self.hair_box.currentData()):
            view.src = None
            view.setPixmap(QPixmap())
            view.setText(lang.T('Rambut AI (dari foto)'))
            return
        path = box.currentData() or ''
        if kind in ('hair', 'beard') and not path:  # from the hair base / the base itself
            path = (self.hair_box.currentData() if kind == 'beard' else '') or self.base_box.currentData() or ''
        if kind in ('hair', 'beard') and not box.isEnabled():  # own head mesh: the base's own is used
            path = self.base_box.currentData() or ''
        if not path:
            view.src = None
            view.setText('—')
            return
        thumbs = Path(self.lib.text()) / 'thumbs'
        thumb = thumbs / f'{Path(path).name}.jpg'
        if thumb.exists():
            view.set_image(thumb)
            return
        import picker
        thumbs.mkdir(parents=True, exist_ok=True)
        view.src = None
        view.setText(lang.T('Merender pratinjau…'))
        job = picker.pool().submit(picker.make_thumb, path, str(thumb))

        def done():
            if not job.done():
                return QTimer.singleShot(300, done)
            if box.currentData() == path or (kind != 'base' and not box.currentData()):
                if thumb.exists():
                    view.set_image(thumb)
                else:
                    view.setText(lang.T('Pratinjau tidak tersedia'))
        QTimer.singleShot(300, done)

    def _fill_hair_strip(self):
        """Pictures of the ranked hair donors (the picker's cached front renders; made in the background)."""
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QListWidgetItem
        import picker
        self.hair_strip.clear()
        thumbs = Path(self.lib.text()) / 'thumbs'
        thumbs.mkdir(parents=True, exist_ok=True)
        waiting = []
        for i, h in enumerate(self.ranks.get('hairs', []), 1):
            item = QListWidgetItem(f"#{i}  {h['id']}")
            item.setData(Qt.UserRole, i)
            self.hair_strip.addItem(item)
            thumb = thumbs / f"{Path(h['path']).name}.jpg"
            if thumb.exists():
                item.setIcon(QIcon(QPixmap(str(thumb))))
            else:
                waiting.append((item, thumb, picker.pool().submit(picker.make_thumb, h['path'], str(thumb))))
        self.hair_strip.setVisible(self.hair_strip.count() > 0)

        def done():
            left = []
            for item, thumb, job in waiting:
                if not job.done():
                    left.append((item, thumb, job))
                elif thumb.exists():
                    item.setIcon(QIcon(QPixmap(str(thumb))))
            waiting[:] = left
            if waiting:
                QTimer.singleShot(400, done)
        if waiting:
            QTimer.singleShot(400, done)

    def _use_hair(self, index):
        """A hair candidate from the strip: chosen (its colour to the photo's) and put on right away."""
        if self.queue or self._is_busy_proc():  # (proc stays set when done)
            self.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        self.hair_box.setCurrentIndex(index)
        self.generate()

    def _fill_beard_strip(self):
        """Clickable thumbnail strip of top ranked 3D beard donors (auto-hidden for clean-shaven faces)."""
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QListWidgetItem
        import picker
        if not hasattr(self, 'beard_strip'):
            return
        self.beard_strip.clear()
        beards = self.ranks.get('beards') or []
        if not beards:
            self.beard_strip_box.hide()
            return
        thumbs = Path(self.lib.text()) / 'thumbs'
        thumbs.mkdir(parents=True, exist_ok=True)
        # Entry 0: keep hair base / no separate 3D beard donor
        none_it = QListWidgetItem(lang.T('Bawaan'))
        none_it.setData(Qt.UserRole, 0)
        none_it.setToolTip(lang.T('Pakai kumis & jenggot bawaan donor rambut (tanpa donor jenggot 3D terpisah).'))
        self.beard_strip.addItem(none_it)
        waiting = []
        for i, bd in enumerate(beards, 1):
            item = QListWidgetItem(f"#{i}  {bd['id']}")
            item.setData(Qt.UserRole, i)
            item.setToolTip(f"#{i}  ID {bd['id']}  ·  {lang.T('kecocokan')} {bd.get('score', '')}")
            self.beard_strip.addItem(item)
            thumb = thumbs / f"{Path(bd['path']).name}.jpg"
            if thumb.exists():
                item.setIcon(QIcon(QPixmap(str(thumb))))
            else:
                waiting.append((item, thumb, picker.pool().submit(picker.make_thumb, bd['path'], str(thumb))))
        self.beard_strip_box.show()

        def done():
            left = []
            for item, thumb, job in waiting:
                if not job.done():
                    left.append((item, thumb, job))
                elif thumb.exists():
                    item.setIcon(QIcon(QPixmap(str(thumb))))
            waiting[:] = left
            if waiting:
                QTimer.singleShot(400, done)
        if waiting:
            QTimer.singleShot(400, done)

    def _use_beard(self, index):
        """Apply a 3D beard candidate clicked in Tab 02 beard_strip immediately."""
        if self.queue or self._is_busy_proc():
            self.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        if 0 <= int(index) < self.beard_box.count():
            self.beard_box.setCurrentIndex(int(index))
            self.generate()

    def _face_key(self):
        """What the face of a build depends on, the hair aside: when it is the same as the last full generate's,
        another hair needs only the hair step (fit.py hair)."""
        tex = {k: v for k, v in self.tex_values().items()
               if k not in texproj.HAIR + texproj.OMBRE + texproj.EYE + texproj.POST + texproj.HAIR_GEN}
        return json.dumps([self.base_box.currentData(), self.photo, list(self.extra_photos), self.side_points(),
                           self.beard_box.currentData() if self.beard_box.isEnabled() else '',
                           {k: s.value() for k, s in self.sliders.items() if s.value()}, tex], sort_keys=True)

    def _hair_recolor(self):
        """The hair colour sliders (3D strands, painted scalp) set to bring the chosen donor's colour to the photo's
        (hairmatch.recolor_to, from the ranking or, for a manual pick, pick_manual); the base's own hair: its own."""
        rec = self.hair_box.currentData(RECOLOR_ROLE) or {}
        self._syncing_hair_col = True
        try:
            for part in ('hair', 'scalp'):
                for k in ('bright', 'sat', 'hue'):
                    key = f'{part}_{k}'
                    if key in self.tex:
                        self.tex[key].setValue(int(rec.get(key, 0)))
                dk, ak = f'{part}_dye', f'{part}_dye_amount'
                if dk in self.tex and ak in self.tex:
                    if dk in rec and rec.get(ak, 0):
                        self.tex[dk].setValue(int(rec[dk]))
                        self.tex[ak].setValue(int(rec[ak]))
                    else:
                        self.tex[dk].setValue(int(texproj.DEFAULTS[dk]))
                        self.tex[ak].setValue(0)
            if 'hair_color_user' in self.tex:
                self.tex['hair_color_user'].setValue(0)
            if 'hair_fade' in self.tex:
                self.tex['hair_fade'].setValue(texproj.DEFAULTS['hair_fade'])
        finally:
            self._syncing_hair_col = False

    def _visible_hair_colors(self):
        """hairmatch.visible_color of every donor (library/hair_color.jsonl), read once per library."""
        import hairmatch
        lib = self.lib.text()
        if getattr(self, '_hair_cols', (None,))[0] != lib:
            self._hair_cols = (lib, hairmatch._visible_colors(lib))
        return self._hair_cols[1]

    def pick_manual(self, kind):
        import library
        import hairmatch
        import picker
        recs = [{'id': r['id'], 'path': r['path']} for r in library.load(self.lib.text())]
        if kind in ('hair', 'beard'):  # only template-UV heads can donate hair / a beard
            ok = hairmatch.template_paths(self.lib.text())
            recs = [r for r in recs if ok is None or library.norm(r['path']) in ok]
        # hair: the best matches to the photo first (the ranking's order), the rest by ID
        order = {i: n for n, i in enumerate(self.ranks.get('hair_order') or [])} if kind == 'hair' else {}
        title = {'base': 'Pilih base face', 'hair': 'Pilih rambut (donor)',
                 'beard': 'Pilih kumis & jenggot 3D (donor)'}[kind]
        dlg = picker.Picker(self, title, sorted(recs, key=lambda r: (order.get(r['id'], len(order)), r['id'])),
                            Path(self.lib.text()) / 'thumbs', kind)
        if dlg.exec() and dlg.path:
            if self.hair_box.count() == 0:
                self.hair_box.addItem('Bawaan base (tidak dipindah)', '')
            box, at = {'base': (self.base_box, 0), 'hair': (self.hair_box, 1),  # after "bawaan" / "dari rambut"
                       'beard': (self.beard_box, 1)}[kind]
            box.insertItem(at, f'manual  ·  {Path(dlg.path).name}', dlg.path)
            if kind == 'hair':   # its colour to the photo's, as a ranked donor's (before the index change applies it)
                col = self._visible_hair_colors().get(library.norm(dlg.path))
                box.setItemData(at, hairmatch.recolor_to(col, self.ranks.get('photo_hair_lab')), RECOLOR_ROLE)
            box.setCurrentIndex(at)
            self.statusBar().showMessage(f'{title}: {Path(dlg.path).name}. Klik "Generate ulang dengan pilihan ini".')

    def _tab_shape(self):
        """Tab 03 (Design 1 Blender Studio): Top camera & brush context bar, Left vertical Blender Sculpt
        toolbar (with Front Faces Only 180° lock + Wireframe mesh toggle), Full-bleed 3D Viewport,
        and Right 3-tab Studio Inspector (Overhauled Sliders, Texture & Beard, Hair & Color)."""
        from PySide6.QtWidgets import QButtonGroup, QMenu
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.view = viewport.Viewport()
        self.view.sculpted.connect(self._sculpt_saved)

        # ---- Top Blender-Style Context Header Bar (Camera Presets | Compare | Active Sculpt Brush) ----
        ctx = QWidget(objectName='contextBar')
        ctx_l = QHBoxLayout(ctx)
        ctx_l.setContentsMargins(10, 6, 10, 6)
        ctx_l.setSpacing(6)
        cam_lbl = QLabel('Kamera:')
        cam_lbl.setObjectName('hint')
        ctx_l.addWidget(cam_lbl)
        for cname, ckey in (('Depan', 'front'), ('¾', 'three_quarter'), ('L 90°', 'left'),
                            ('R 90°', 'right'), ('180°', 'back')):
            cb = QPushButton(cname, objectName='camBtn')
            cb.clicked.connect(lambda _c=False, k=ckey: self.view.set_camera_view(k))
            ctx_l.addWidget(cb)
        self.light_box = QComboBox()
        self.light_box.setToolTip('Pratinjau pencahayaan Fox Engine PES 2021 (Studio, Stadion Siang, Stadion Malam).')
        for llbl, lkey in (('Studio', 'studio'), ('Siang', 'day'), ('Malam', 'night')):
            self.light_box.addItem(llbl, lkey)
        self.light_box.setFixedWidth(84)
        self.light_box.currentIndexChanged.connect(
            lambda _i: [v.set_lighting(self.light_box.currentData()) for v in self.views()]
        )
        ctx_l.addWidget(self.light_box)
        self.btn_before_after = QPushButton('B/A', checkable=True, objectName='camBtn')
        icons.set_icon(self.btn_before_after, 'split_view', role='checkable', size=14)
        self.btn_before_after.setToolTip('Belah layar Sebelum / Sesudah (seret garis tengah di viewport 3D untuk membandingkan editan live vs hasil awal).')
        self.btn_before_after.toggled.connect(self._toggle_before_after)
        ctx_l.addWidget(self.btn_before_after)
        self.btn_blender_obj = QPushButton('Blender', objectName='camBtn')
        icons.set_icon(self.btn_blender_obj, 'blender_obj', role='default', size=14)
        self.btn_blender_obj.setToolTip('Blender Bridge: Export mesh wajah & rambut ke .obj (dengan tekstur) atau Import hasil sculpt .obj dari Blender.')
        obj_menu = QMenu(self.btn_blender_obj)
        act_exp_obj = obj_menu.addAction(lang.T('Export .obj ke Blender…'))
        act_exp_obj.triggered.connect(self._export_blender_obj)
        act_imp_obj = obj_menu.addAction(lang.T('Import .obj dari Blender…'))
        act_imp_obj.triggered.connect(self._import_blender_obj)
        self.btn_blender_obj.setMenu(obj_menu)
        ctx_l.addWidget(self.btn_blender_obj)
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setStyleSheet('color: #2b3140; margin: 2px 3px;')
        ctx_l.addWidget(sep1)
        ctx_l.addLayout(self._compare_bar(self.view, compact=True))
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.VLine)
        sep2.setStyleSheet('color: #2b3140; margin: 2px 3px;')
        ctx_l.addWidget(sep2)

        # Dynamic Sculpt Brush Controls (inside top bar!)
        self.sculpt_btn = QPushButton('Mode sculpt', checkable=True)
        self.sculpt_btn.hide()
        self.sculpt_mode = QComboBox()
        for label, key in (('Geser (Grab)', 'grab'), ('Tekan / tarik (Draw)', 'draw'),
                           ('Kembungkan (Inflate)', 'inflate'), ('Haluskan (Smooth)', 'smooth')):
            self.sculpt_mode.addItem(label, key)
        self.sculpt_mode.hide()
        self.sculpt_mirror = QCheckBox('Simetri kiri-kanan')
        self.sculpt_mirror.hide()
        self.sculpt_points = QCheckBox('Tampilkan titik')
        self.sculpt_points.setChecked(True)
        self.sculpt_points.hide()

        self.sculpt_top_bar = QWidget()
        stb = QHBoxLayout(self.sculpt_top_bar)
        stb.setContentsMargins(0, 0, 0, 0)
        stb.setSpacing(6)
        self.sculpt_mode_pill = QLabel('ORBIT')
        self.sculpt_mode_pill.setObjectName('playerPill')
        self.sculpt_target = QComboBox()
        for label, key in (('Kepala (Kulit)', 'head'), ('Rambut 3D', 'hair'),
                           ('Kumis & Jenggot 3D', 'beard'), ('Rambut + Jenggot', 'all')):
            self.sculpt_target.addItem(label, key)
        self.sculpt_target.setFixedWidth(134)
        rad_row, self.sculpt_radius = self._val_slider(10, 250, 60, 'px')
        rad_row.setMaximumWidth(120)
        str_row, self.sculpt_strength = self._val_slider(5, 100, 70, '%')
        str_row.setMaximumWidth(110)
        btn_rst_sc = QPushButton('Reset Sculpt', objectName='camBtn')
        btn_rst_sc.setToolTip('Reset sculpt pada sasaran yang aktif (Shift+klik: reset semua sculpt)')
        def _do_reset_sculpt():
            if QApplication.keyboardModifiers() & Qt.ShiftModifier:
                self.view.clear_sculpt()
            else:
                self.view.clear_sculpt(self.sculpt_target.currentData())
        btn_rst_sc.clicked.connect(_do_reset_sculpt)
        stb.addWidget(self.sculpt_mode_pill)
        stb.addWidget(self.sculpt_target)
        stb.addWidget(QLabel('R:'))
        stb.addWidget(rad_row)
        stb.addWidget(QLabel('K:'))
        stb.addWidget(str_row)
        stb.addWidget(btn_rst_sc)
        ctx_l.addWidget(self.sculpt_top_bar)
        outer.addWidget(ctx)

        # ---- Middle 3-Column Blender Workspace: Left Tool Rail | Center 3D Viewport | Right Inspector ----
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Left Vertical Blender Sculpt Tool Rail (52px)
        rail = QWidget(objectName='toolRail')
        rail.setFixedWidth(52)
        rl = QVBoxLayout(rail)
        rl.setContentsMargins(6, 8, 6, 8)
        rl.setSpacing(5)
        self._sculpt_rail_group = QButtonGroup(self)
        self._sculpt_rail_group.setExclusive(True)
        self.sculpt_rail_btns = {}
        for key, ico_name, lbl, tip in (
            ('orbit',   'orbit',   '',  'Mode Orbit Kamera (Putar & Lihat 3D)'),
            ('grab',    'grab',    'G', 'Sculpt Grab — Geser / Tarik Mesh'),
            ('draw',    'draw',    'D', 'Sculpt Draw — Timbul / Cekung (Shift = masuk)'),
            ('inflate', 'inflate', 'I', 'Sculpt Inflate — Kembungkan / Kempiskan (Shift)'),
            ('smooth',  'smooth',  'S', 'Sculpt Smooth — Haluskan Permukaan'),
        ):
            b = QToolButton(objectName='toolBtn' if lbl else 'toolBtnIcon')
            b.setCheckable(True)
            b.setChecked(key == 'orbit')
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon if lbl else Qt.ToolButtonIconOnly)
            if lbl:
                b.setText(lbl)
            icons.set_icon(b, ico_name, role='rail', size=17 if lbl else 18)
            b.setToolTip(tip)
            self._sculpt_rail_group.addButton(b)
            self.sculpt_rail_btns[key] = b
            rl.addWidget(b, 0, Qt.AlignHCenter)
            if key == 'orbit':
                sp = QFrame()
                sp.setFrameShape(QFrame.HLine)
                sp.setStyleSheet('color: #282f40; margin: 3px 2px;')
                rl.addWidget(sp)

        sp_t = QFrame()
        sp_t.setFrameShape(QFrame.HLine)
        sp_t.setStyleSheet('color: #282f40; margin: 4px 2px;')
        rl.addWidget(sp_t)

        # Safety & Blender Overlay Toggles: Front Faces Only (180° lock), Wireframe Mesh, Mirror X, Vertex Dots!
        self.sculpt_front_only = QToolButton(objectName='toolBtnSafe')
        self.sculpt_front_only.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.sculpt_front_only.setText('180°')
        self.sculpt_front_only.setCheckable(True)
        self.sculpt_front_only.setChecked(True)
        icons.set_icon(self.sculpt_front_only, 'shield_open', role='rail_safe', size=17, checked_name='shield_lock')
        self.sculpt_front_only.setToolTip('Front Faces Only (AKTIF): Mengunci titik di sisi berlawanan 180° agar tidak ikut tergeser.\n'
                                          'Klik untuk mematikan jika ingin menggeser sisi depan & belakang (180°) sekaligus.')
        self.sculpt_wireframe = QToolButton(objectName='toolBtn')
        self.sculpt_wireframe.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.sculpt_wireframe.setText('WIRE')
        self.sculpt_wireframe.setCheckable(True)
        self.sculpt_wireframe.setChecked(False)
        icons.set_icon(self.sculpt_wireframe, 'wireframe', role='rail', size=17)
        self.sculpt_wireframe.setToolTip('Tampilkan Jaring Mesh (Wireframe ala Blender)')
        self.sculpt_mirror_btn = QToolButton(objectName='toolBtn')
        self.sculpt_mirror_btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.sculpt_mirror_btn.setText('SYM')
        self.sculpt_mirror_btn.setCheckable(True)
        icons.set_icon(self.sculpt_mirror_btn, 'symmetry', role='rail', size=17)
        self.sculpt_mirror_btn.setToolTip('Simetri Kiri-Kanan (Mirror X)')
        self.sculpt_points_btn = QToolButton(objectName='toolBtn')
        self.sculpt_points_btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.sculpt_points_btn.setText('PTS')
        self.sculpt_points_btn.setCheckable(True)
        self.sculpt_points_btn.setChecked(True)
        icons.set_icon(self.sculpt_points_btn, 'vertices', role='rail', size=17)
        self.sculpt_points_btn.setToolTip('Tampilkan Titik Vertex saat Sculpt')
        for b in (self.sculpt_front_only, self.sculpt_wireframe, self.sculpt_mirror_btn, self.sculpt_points_btn):
            rl.addWidget(b, 0, Qt.AlignHCenter)

        rl.addStretch()
        b_undo = QToolButton(objectName='toolBtnIcon')
        b_undo.setToolButtonStyle(Qt.ToolButtonIconOnly)
        icons.set_icon(b_undo, 'undo', role='rail', size=17)
        b_undo.setToolTip('Undo Bentuk / Warna / Sculpt (Ctrl+Z)')
        b_undo.clicked.connect(self.undo_tab3)
        b_redo = QToolButton(objectName='toolBtnIcon')
        b_redo.setToolButtonStyle(Qt.ToolButtonIconOnly)
        icons.set_icon(b_redo, 'redo', role='rail', size=17)
        b_redo.setToolTip('Redo Bentuk / Warna / Sculpt (Ctrl+Y)')
        b_redo.clicked.connect(self.redo_tab3)
        rl.addWidget(b_undo, 0, Qt.AlignHCenter)
        rl.addWidget(b_redo, 0, Qt.AlignHCenter)
        self._t3_undo, self._t3_redo, self._t3_restoring = [], [], False
        from PySide6.QtGui import QShortcut
        QShortcut(QKeySequence('Ctrl+Z'), w, self.undo_tab3, context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence('Ctrl+Y'), w, self.redo_tab3, context=Qt.WidgetWithChildrenShortcut)
        body.addWidget(rail)

        # Center 3D Viewport + Bottom Status & Shortcut Strip
        center = QVBoxLayout()
        center.setContentsMargins(0, 0, 0, 0)
        center.setSpacing(0)
        center.addWidget(self.view, 1)
        vp_bar = QWidget(objectName='logBar')
        vbl = QHBoxLayout(vp_bar)
        vbl.setContentsMargins(10, 4, 10, 4)
        vbl.setSpacing(6)
        self.sculpt_status_ico = QLabel()
        self.sculpt_status_ico.setFixedSize(16, 16)
        self.sculpt_status_ico.setAlignment(Qt.AlignCenter)
        icons.set_icon(self.sculpt_status_ico, 'shield_lock', role='ok', size=15)
        vbl.addWidget(self.sculpt_status_ico)
        self.sculpt_status_pill = QLabel('Front Faces Only ON (180° terkunci)', objectName='statusOk')
        vbl.addWidget(self.sculpt_status_pill)
        hint = QLabel('Putar: seret (Sculpt: Alt+seret/tengah) · Geser: klik kanan · Zoom: roda · [ ] = radius · 2× klik = depan')
        hint.setObjectName('hint')
        vbl.addWidget(hint, 1)
        center.addWidget(vp_bar)
        body.addLayout(center, 1)

        # Wire up Blender Sculpt Rail <-> Viewport & Hidden Compat Widgets
        def _apply_sculpt_brush(*_):
            on = self.sculpt_btn.isChecked()
            mode_k = self.sculpt_mode.currentData() or 'grab'
            fo = self.sculpt_front_only.isChecked()
            wire = self.sculpt_wireframe.isChecked()
            self.view.set_wireframe(wire)
            icons.set_icon(self.sculpt_status_ico, 'shield_lock' if fo else 'shield_open',
                           role='ok' if fo else 'warn', size=15)
            self.sculpt_status_pill.setText(
                lang.T('Front Faces Only ON (180° terkunci)') if fo else
                lang.T('Tembus 180° AKTIF (sisi berlawanan ikut bergerak)')
            )
            self.sculpt_status_pill.setObjectName('statusOk' if fo else 'statusWarn')
            self.sculpt_status_pill.style().unpolish(self.sculpt_status_pill)
            self.sculpt_status_pill.style().polish(self.sculpt_status_pill)
            # Sync rail active button
            target_key = mode_k if on else 'orbit'
            if target_key in self.sculpt_rail_btns:
                self.sculpt_rail_btns[target_key].blockSignals(True)
                self.sculpt_rail_btns[target_key].setChecked(True)
                self.sculpt_rail_btns[target_key].blockSignals(False)
            self.sculpt_mode_pill.setText(f'SCULPT · {mode_k.upper()}' if on else 'ORBIT')
            self.view.set_sculpt_brush({
                'radius': self.sculpt_radius.value(),
                'strength': self.sculpt_strength.value() / 100,
                'mode': mode_k,
                'target': self.sculpt_target.currentData(),
                'mirror': self.sculpt_mirror.isChecked(),
                'points': self.sculpt_points.isChecked(),
                'front_only': fo,
                'wireframe': wire,
            } if on else None)

        for k, b in self.sculpt_rail_btns.items():
            if k == 'orbit':
                b.clicked.connect(lambda _c=False: self.sculpt_btn.setChecked(False))
            else:
                def _pick_mode(_c=False, mk=k):
                    idx = self.sculpt_mode.findData(mk)
                    if idx >= 0:
                        self.sculpt_mode.setCurrentIndex(idx)
                    if not self.sculpt_btn.isChecked():
                        self.sculpt_btn.setChecked(True)
                    else:
                        _apply_sculpt_brush()
                b.clicked.connect(_pick_mode)

        self.sculpt_mirror_btn.toggled.connect(lambda c: self.sculpt_mirror.setChecked(c))
        self.sculpt_mirror.toggled.connect(lambda c: (self.sculpt_mirror_btn.setChecked(c), _apply_sculpt_brush()))
        self.sculpt_points_btn.toggled.connect(lambda c: self.sculpt_points.setChecked(c))
        self.sculpt_points.toggled.connect(lambda c: (self.sculpt_points_btn.setChecked(c), _apply_sculpt_brush()))
        self.sculpt_btn.toggled.connect(_apply_sculpt_brush)
        self.sculpt_radius.valueChanged.connect(_apply_sculpt_brush)
        self.sculpt_strength.valueChanged.connect(_apply_sculpt_brush)
        self.sculpt_mode.currentIndexChanged.connect(_apply_sculpt_brush)
        self.sculpt_target.currentIndexChanged.connect(_apply_sculpt_brush)
        self.sculpt_front_only.toggled.connect(_apply_sculpt_brush)
        self.sculpt_wireframe.toggled.connect(_apply_sculpt_brush)
        self.view.radius_step.connect(lambda d: self.sculpt_radius.setValue(
            max(self.sculpt_radius.minimum(), min(self.sculpt_radius.maximum(), self.sculpt_radius.value() + d))))

        # ---- Right Docked Studio Inspector (3 Clean Tabs: Bentuk | Tekstur | Rambut) ----
        insp_wrap = QWidget()
        insp_wrap.setMinimumWidth(416)
        insp_wrap.setMaximumWidth(470)
        il = QVBoxLayout(insp_wrap)
        il.setContentsMargins(6, 6, 8, 8)
        il.setSpacing(6)

        # Sub-tab 1: Overhauled Shape Sliders (Search Bar + Esensial / Semua Toggle!)
        shape_pane = QWidget()
        spl = QVBoxLayout(shape_pane)
        spl.setContentsMargins(4, 6, 4, 4)
        spl.setSpacing(6)
        sf_row = QHBoxLayout()
        sf_row.setSpacing(6)
        self.slider_search = QLineEdit(placeholderText='Cari slider (mis. hidung, telinga, rahang)…')
        self.slider_search.setClearButtonEnabled(True)
        self.btn_sl_mode = QPushButton('Esensial', checkable=True)
        self.btn_sl_mode.setChecked(False)
        self.btn_sl_mode.setFixedWidth(84)
        self.btn_sl_mode.setToolTip('Esensial: slider inti paling sering dipakai. Klik untuk tampilkan semua slider detail.')
        sf_row.addWidget(self.slider_search, 1)
        sf_row.addWidget(self.btn_sl_mode)
        spl.addLayout(sf_row)

        area = QScrollArea(widgetResizable=True)
        inner = QWidget()
        col = QVBoxLayout(inner)
        col.setContentsMargins(2, 2, 4, 4)
        col.setSpacing(6)
        self.sliders = {}
        self._slider_rows = []
        groups = {}
        group_boxes = {}
        for key, (group, label) in [(k, v[:2]) for k, v in shape.SLIDERS.items()] + list(shape.HEAD.items()):
            if group not in groups:
                box = QGroupBox(group.replace('&', '&&'))
                col.addWidget(box)
                groups[group] = QVBoxLayout(box)
                groups[group].setSpacing(4)
                group_boxes[group] = box
            s = QSlider(Qt.Horizontal, minimum=-2 * shape.limit(key), maximum=2 * shape.limit(key))
            s.setMinimumWidth(90)
            val = QLabel('+0.0')
            val.setFixedWidth(36)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            s.sliderPressed.connect(self._t3_push_undo)
            s.valueChanged.connect(lambda x, val=val: val.setText(f'{x / 2:+.1f}'))
            s.valueChanged.connect(lambda _x: [v.set_sliders(self.slider_values()) for v in self.views()])  # live 3D
            row_w = QWidget()
            row = QHBoxLayout(row_w)
            row.setContentsMargins(0, 1, 0, 1)
            row.setSpacing(4)
            lbl_w = QLabel(label)
            lbl_w.setMinimumWidth(128)
            lbl_w.setWordWrap(True)
            row.addWidget(lbl_w, 1)
            row.addWidget(s, 1)
            row.addWidget(val)
            row.addWidget(self._reset_btn(s, 0))
            groups[group].addWidget(row_w)
            self.sliders[key] = s
            self._slider_rows.append((key, group, label.lower(), row_w, key in shape.ESSENTIAL))
        col.addStretch()
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(inner)
        spl.addWidget(area, 1)

        def _filter_sliders(*_):
            q = self.slider_search.text().strip().lower()
            show_all = self.btn_sl_mode.isChecked()
            self.btn_sl_mode.setText(lang.T('Semua') if show_all else lang.T('Esensial'))
            vis_grp = {g: False for g in group_boxes}
            for key, grp, lbl_l, rw, is_ess in self._slider_rows:
                show = (q in lbl_l or q in grp.lower() or q in key) if q else (show_all or is_ess)
                rw.setVisible(show)
                if show:
                    vis_grp[grp] = True
            for g, box in group_boxes.items():
                box.setVisible(vis_grp[g])

        self.slider_search.textChanged.connect(_filter_sliders)
        self.btn_sl_mode.toggled.connect(_filter_sliders)
        _filter_sliders()

        side = QTabWidget()
        side.tabBar().setExpanding(True)
        side.tabBar().setUsesScrollButtons(False)
        side.addTab(shape_pane, 'Bentuk')
        side.addTab(self._tex_panel(), 'Tekstur')
        side.addTab(self._hair_panel(), 'Rambut')
        il.addWidget(side, 1)

        # Sticky Footer: APPLY + Reset
        foot = QHBoxLayout()
        foot.setSpacing(6)
        self.btn_apply = QPushButton('TERAPKAN', objectName='primary')
        self.btn_apply.setMinimumHeight(34)
        self.btn_apply.clicked.connect(self.generate)
        reset = QPushButton('Reset Bentuk')
        reset.setStyleSheet('padding: 6px 8px;')
        reset.clicked.connect(lambda: (self._t3_push_undo(), [s.setValue(0) for s in self.sliders.values()]))
        reset_tex = QPushButton('Reset Tekstur')
        reset_tex.setStyleSheet('padding: 6px 8px;')
        reset_tex.clicked.connect(lambda: (self._t3_push_undo(), self._reset_tex_controls()))
        foot.addWidget(self.btn_apply, 2)
        foot.addWidget(reset, 1)
        foot.addWidget(reset_tex, 1)
        il.addLayout(foot)

        body.addWidget(insp_wrap)
        outer.addLayout(body, 1)
        return w

    def _compare_bar(self, view, compact=False):
        """Tampilan: free 3D | photo overlay (with model/photo transparency) | side by side."""
        mode = QComboBox()
        for label, key in (('3D bebas', ('free', 0)), ('Bandingkan: tumpuk foto', ('overlay', 0)),
                           ('Bandingkan: berdampingan', ('side', 0)),
                           ('Bandingkan: tumpuk foto samping', ('overlay', 1)),
                           ('Bandingkan: berdampingan foto samping', ('side', 1))):
            mode.addItem(label, key)
        if compact:
            mode.setMaximumWidth(175)
        alpha = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=50)
        alpha.setToolTip('Transparansi foto di atas model')
        alpha.setMaximumWidth(90 if compact else 140)

        def apply(*_):
            key, cam = mode.currentData()
            view.set_compare(key, alpha.value() / 100, cam)
            if key != 'free' and not view.can_compare():
                self.statusBar().showMessage('Bandingkan foto samping butuh Generate dengan foto samping 90°.' if cam else
                                             'Bandingkan butuh hasil Generate terbaru (kamera foto belum ada).')
            alpha.setEnabled(key == 'overlay')
        mode.currentIndexChanged.connect(apply)
        alpha.valueChanged.connect(apply)
        alpha.setEnabled(False)
        row = QHBoxLayout()
        row.setSpacing(5)
        if not compact:
            row.addWidget(QLabel('Tampilan'))
        row.addWidget(mode, 1)
        row.addWidget(QLabel('Foto'))
        row.addWidget(alpha)
        return row

    def views(self):
        return [v for v in (getattr(self, 'view', None), getattr(self, 'edit_view', None)) if v is not None]

    @staticmethod
    def _val_slider(lo, hi, val, unit='', scale=1):
        """Slider + its value shown beside it -> (row widget, slider). scale: value shown = slider / scale."""
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        s = QSlider(Qt.Horizontal, minimum=lo, maximum=hi, value=val)
        lab = QLabel()
        lab.setFixedWidth(52)
        lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        show = lambda x: lab.setText(f'{x / scale:g}{unit}')  # noqa: E731
        s.valueChanged.connect(show)
        show(val)
        h.addWidget(s, 1)
        h.addWidget(lab)
        return row, s

    def _tab_editor(self):
        """Tab 04 (Design 1 Photoshop Studio): Full-width top dynamic Context Options Bar, Left vertical
        Photoshop icon toolbar (with shortcuts & color chip), Center 2D UV Canvas, and Right resizable
        Live 3D Preview + Contextual Drawer (Layers / Tattoo / Beard Presets)."""
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QButtonGroup, QColorDialog, QGridLayout, QListView, QListWidget
        import tex_editor
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.canvas = tex_editor.TexCanvas()
        self.edit_target, self.edit_layers, self.edit_dirty = 'face', {}, set()

        # ---- TOP PHOTOSHOP-STYLE DYNAMIC CONTEXT OPTIONS BAR ----
        top = QWidget(objectName='contextBar')
        tl_top = QHBoxLayout(top)
        tl_top.setContentsMargins(10, 6, 10, 6)
        tl_top.setSpacing(8)

        self.edit_box = QComboBox()
        self.edit_box.setMinimumWidth(180)
        self.edit_box.addItem('Wajah (face_bsm_alp)', 'face')
        self.edit_box.currentIndexChanged.connect(self._switch_edit)
        tl_top.addWidget(self.edit_box)

        self.thigh_box = QComboBox()
        for label, f in (('Kaus kaki standar', 'thigh_middle.fmdl'), ('Kaus kaki pendek', 'thigh_short.fmdl'),
                         ('Kaus kaki panjang', 'thigh_long.fmdl')):
            self.thigh_box.addItem(label, f)
        self.thigh_box.setToolTip('Model kaki di preview & untuk tempel tato; di game mengikuti Panjang Kaus Kaki.')
        self.thigh_box.currentIndexChanged.connect(
            lambda _i: self.edit_target == 'thigh' and (self._stash_edit(), self._show_edit('thigh')))
        self.thigh_box.hide()
        tl_top.addWidget(self.thigh_box)

        sep_t = QFrame()
        sep_t.setFrameShape(QFrame.VLine)
        sep_t.setStyleSheet('color: #2b3140; margin: 2px 2px;')
        tl_top.addWidget(sep_t)

        # Dynamic Options Stack (Page 0: Brush/Clone/Smooth/Color/Base/Restore, Page 1: Tattoo, Page 2: Beard, Page 3: Pan/Zoom)
        self.ps_opts_stack = QStackedWidget()
        self.ps_opts_stack.setMaximumHeight(36)

        # Page 0: Brush options
        self.brush_box = QWidget()
        bl0 = QHBoxLayout(self.brush_box)
        bl0.setContentsMargins(0, 0, 0, 0)
        bl0.setSpacing(8)
        self.ps_tool_badge = QLabel('Stamp (S)', objectName='playerPill')
        bl0.addWidget(self.ps_tool_badge)
        for label, attr, lo, hi, val, scale, unit in (('Ukuran', 'radius', 2, 150, 18, 1, 'px'),
                                                      ('Keras', 'hardness', 0, 100, 50, 100, '%'),
                                                      ('Opacity', 'opacity', 5, 100, 80, 100, '%')):
            row_s, s = self._val_slider(lo, hi, val, unit)
            row_s.setMaximumWidth(132)
            s.valueChanged.connect(lambda x, attr=attr, scale=scale: setattr(self.canvas, attr, x / scale if scale > 1 else x))
            bl0.addWidget(QLabel(label))
            bl0.addWidget(row_s)
            if attr == 'radius':
                self.brush_radius_slider = s
            elif attr == 'opacity':
                self.opacity_slider = s
        self.swatch = QPushButton('Warna')
        self.swatch.setFixedWidth(68)
        self.swatch.setStyleSheet('background: rgb(180,140,120); color: #17181b;')

        def pick_color():
            c = QColorDialog.getColor(parent=self)
            if c.isValid():
                self._set_swatch((c.red(), c.green(), c.blue()))
        self.swatch.clicked.connect(pick_color)
        self.canvas.color_picked.connect(self._set_swatch)
        self.canvas.radius_changed.connect(lambda r: hasattr(self, 'brush_radius_slider') and self.brush_radius_slider.setValue(min(150, max(2, r))))
        bl0.addWidget(self.swatch)
        self.ps_tool_tip = QLabel('Alt+Klik = sumber')
        self.ps_tool_tip.setObjectName('hint')
        bl0.addWidget(self.ps_tool_tip)
        bl0.addStretch()
        self.ps_opts_stack.addWidget(self.brush_box)

        # Page 1: Tattoo options
        self.tat_box = QWidget()
        tl1 = QHBoxLayout(self.tat_box)
        tl1.setContentsMargins(0, 0, 0, 0)
        tl1.setSpacing(6)
        load = QPushButton('Muat Tato…', objectName='camBtn')
        icons.set_icon(load, 'folder_open', role='default', size=14)

        def load_tattoo():
            f, _ = QFileDialog.getOpenFileName(self, 'Gambar tato', '', 'Gambar (*.png *.jpg *.jpeg *.webp *.bmp)')
            if f:
                import texedit
                from PIL import Image as PImage
                ink = texedit.tattoo_image(PImage.open(f))
                self.canvas.set_stamp(ink)
                ih, iw = ink.shape[:2]
                side = max(self.tat_sliders['stamp_w'].value(), self.tat_sliders['stamp_h'].value())
                self._tat_ratio, self._tat_syncing = ih / iw, True
                self.tat_sliders['stamp_w'].setValue(round(side * iw / max(ih, iw)))
                self.tat_sliders['stamp_h'].setValue(round(side * ih / max(ih, iw)))
                self._tat_syncing = False
                self.tool_buttons['tattoo'].click()
        load.clicked.connect(load_tattoo)
        tl1.addWidget(load)
        self.tat_sliders = {}
        for label, attr, lo, hi, val, unit in (('W', 'stamp_w', 16, 2048, 256, ''), ('H', 'stamp_h', 16, 2048, 256, ''),
                                               ('Putar', 'stamp_angle', -180, 180, 0, '°')):
            row_t, s = self._val_slider(lo, hi, val, unit)
            row_t.setMaximumWidth(115)
            s.valueChanged.connect(lambda x, attr=attr: (setattr(self.canvas, attr, x), self.canvas.update()))
            tl1.addWidget(QLabel(label))
            tl1.addWidget(row_t)
            self.tat_sliders[attr] = s
        self.tat_chain = QPushButton('', checkable=True, checked=True, objectName='camBtn')
        icons.set_icon(self.tat_chain, 'unlink', role='checkable', size=14, checked_name='link')
        self.tat_chain.setFixedWidth(32)
        self.tat_chain.setToolTip('Terkunci: lebar & tinggi proporsional')
        tl1.addWidget(self.tat_chain)
        self._tat_ratio = 1.0

        def chained(src, dst, to_dst):
            if not self.tat_chain.isChecked() or getattr(self, '_tat_syncing', False):
                return
            self._tat_syncing = True
            self.tat_sliders[dst].setValue(round(to_dst(self.tat_sliders[src].value())))
            self._tat_syncing = False
        self.tat_sliders['stamp_w'].valueChanged.connect(lambda _x: chained('stamp_w', 'stamp_h', lambda v: v * self._tat_ratio))
        self.tat_sliders['stamp_h'].valueChanged.connect(lambda _x: chained('stamp_h', 'stamp_w', lambda v: v / self._tat_ratio))
        self.tat_chain.toggled.connect(lambda on: on and setattr(
            self, '_tat_ratio', self.tat_sliders['stamp_h'].value() / max(self.tat_sliders['stamp_w'].value(), 1)))
        ring = QCheckBox('Lingkar penuh')
        ring.setToolTip('Wajah/leher, lengan, paha: tato depan diulang ke sisi belakang.')
        ring.toggled.connect(lambda on: setattr(self.canvas, 'stamp_back', on))
        tl1.addWidget(ring)
        tl1.addStretch()
        self.ps_opts_stack.addWidget(self.tat_box)

        # Page 2: Beard preset options bar
        beard_bar = QWidget()
        bb2 = QHBoxLayout(beard_bar)
        bb2.setContentsMargins(0, 0, 0, 0)
        bb2.setSpacing(8)
        bb2.addWidget(QLabel('Preset Janggut (G):', objectName='playerPill'))
        row_bt, self.beard_thick = self._val_slider(0, 150, 100, '%')
        row_bt.setMaximumWidth(150)
        bb2.addWidget(QLabel('Ketebalan'))
        bb2.addWidget(row_bt)
        self._beard_timer = QTimer(self, singleShot=True, interval=150)
        self._beard_timer.timeout.connect(lambda: self._beard_apply(None))
        self.beard_thick.valueChanged.connect(lambda _x: self._beard_timer.start())
        bare = QPushButton('Tanpa Jenggot (Kulit Bersih)', objectName='dangerBtn')
        icons.set_icon(bare, 'clean_shave', role='danger', size=14)
        bare.clicked.connect(lambda: self._beard_apply(''))
        bb2.addWidget(bare)
        bb2.addStretch()
        self.ps_opts_stack.addWidget(beard_bar)

        # Page 3: Pan / Zoom options bar
        nav_bar = QWidget()
        nb3 = QHBoxLayout(nav_bar)
        nb3.setContentsMargins(0, 0, 0, 0)
        nb3.setSpacing(8)
        nb3.addWidget(QLabel('Navigasi Kanvas', objectName='playerPill'))
        nb3.addWidget(QLabel('Geser: seret kanvas · Zoom: klik untuk perbesar, Alt+klik perkecil · Roda mouse = zoom'))
        nb3.addStretch()
        self.ps_opts_stack.addWidget(nav_bar)

        # Page 4: Sports Tape / Kinesio Accessories options bar
        tape_bar = QWidget()
        tb4 = QHBoxLayout(tape_bar)
        tb4.setContentsMargins(0, 0, 0, 0)
        tb4.setSpacing(6)
        tb4.addWidget(QLabel('Tape / Perban (A)', objectName='playerPill'))
        self.tape_part_arm = QPushButton('Lengan / Tangan', checkable=True, objectName='camBtn')
        self.tape_part_thigh = QPushButton('Paha / Lutut', checkable=True, objectName='camBtn')
        self.tape_part_arm.clicked.connect(lambda: self._tape_switch_part('arm'))
        self.tape_part_thigh.clicked.connect(lambda: self._tape_switch_part('thigh'))
        tb4.addWidget(self.tape_part_arm)
        tb4.addWidget(self.tape_part_thigh)
        row_tw, self.tape_width = self._val_slider(70, 140, 100, '%')
        row_tw.setMaximumWidth(135)
        tb4.addWidget(QLabel('Lebar'))
        tb4.addWidget(row_tw)
        btn_tape_top = QPushButton('Pasang ke Layer', objectName='primary')
        icons.set_icon(btn_tape_top, 'bandage', role='primary', size=14)
        btn_tape_top.clicked.connect(lambda: self._tape_apply(new_layer=False))
        tb4.addWidget(btn_tape_top)
        tb4.addStretch()
        self.ps_opts_stack.addWidget(tape_bar)

        tl_top.addWidget(self.ps_opts_stack, 1)

        # Right side of top Photoshop bar: UV Guide, Fit, Undo, Redo, Save
        guide = QPushButton('Panduan UV', checkable=True, checked=True, objectName='camBtn')
        guide.toggled.connect(lambda on: (setattr(self.canvas, 'show_labels', on), self.canvas.update()))
        b_fit = QPushButton('Fit', objectName='camBtn')
        b_fit.clicked.connect(self.canvas.fit)
        b_u = QPushButton('', objectName='camBtn')
        icons.set_icon(b_u, 'undo', role='default', size=15)
        b_u.setToolTip('Undo (Ctrl+Z)')
        b_u.clicked.connect(self.canvas.do_undo)
        b_r = QPushButton('', objectName='camBtn')
        icons.set_icon(b_r, 'redo', role='default', size=15)
        b_r.setToolTip('Redo (Ctrl+Y)')
        b_r.clicked.connect(self.canvas.do_redo)
        self.btn_save_edit = QPushButton('SIMPAN EDITAN', objectName='primary')
        icons.set_icon(self.btn_save_edit, 'save', role='primary', size=15)
        self.btn_save_edit.clicked.connect(self.save_edits)
        for b in (guide, b_fit, b_u, b_r, self.btn_save_edit):
            tl_top.addWidget(b)
        outer.addWidget(top)

        # ---- WORKSPACE BODY: Left Vertical Photoshop Toolbar | Center 2D Canvas | Right 3D + Drawer ----
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Left Vertical Photoshop Icon Toolbar (52px)
        ps_rail = QWidget(objectName='toolRail')
        ps_rail.setFixedWidth(52)
        prl = QVBoxLayout(ps_rail)
        prl.setContentsMargins(6, 8, 6, 8)
        prl.setSpacing(4)
        group = QButtonGroup(w)
        group.setExclusive(True)
        self.tool_buttons = {}
        ps_icons = {
            'clone':   ('clone',      'S', 'Stamp / Clone (S) — Alt+Klik titik sumber lalu sapukan'),
            'smooth':  ('blur_drop',  'R', 'Haluskan / Smooth (R)'),
            'color':   ('draw',       'B', 'Kuas Warna (B) — Alt+Klik = Pipet'),
            'eyedrop': ('eyedropper', 'I', 'Pipet Warna / Eyedropper (I)'),
            'base':    ('eraser',     'E', 'Kulit Base / Hapus Foto (E)'),
            'restore': ('history',    'H', 'Kembalikan Asli / Hapus Editan (H)'),
            'tattoo':  ('tattoo',     'T', 'Tempel Gambar / Tato (T)'),
            'beard':   ('beard',      'G', 'Preset Janggut Library (G)'),
            'tape':    ('bandage',    'A', 'Aksesoris Sports Tape / Perban Tangan & Kaki (A)'),
            'pan':     ('grab',       '',  'Geser Kanvas (Space)'),
            'zoom':    ('zoom_in',    '',  'Zoom Kanvas (Z)'),
        }
        for i, (key, label) in enumerate(tex_editor.TOOLS.items()):
            ico_name, lbl, tip = ps_icons.get(key, ('draw', label[:2], label))
            b = QToolButton(objectName='toolBtn' if lbl else 'toolBtnIcon')
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon if lbl else Qt.ToolButtonIconOnly)
            if lbl:
                b.setText(lbl)
            icons.set_icon(b, ico_name, role='rail', size=17 if lbl else 18)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, key=key: self._set_tool(key))
            self.tool_buttons[key] = b
            group.addButton(b)
            prl.addWidget(b, 0, Qt.AlignHCenter)
            if key in ('restore', 'tape'):
                sp = QFrame()
                sp.setFrameShape(QFrame.HLine)
                sp.setStyleSheet('color: #282f40; margin: 3px 2px;')
                prl.addWidget(sp)
        prl.addStretch()
        self.rail_swatch = QPushButton('')
        self.rail_swatch.setFixedSize(28, 28)
        self.rail_swatch.setToolTip('Warna kuas aktif (klik untuk pilih warna)')
        self.rail_swatch.setStyleSheet('background: rgb(180,140,120); border: 2px solid #ffffff; border-radius: 5px;')
        self.rail_swatch.clicked.connect(pick_color)
        prl.addWidget(self.rail_swatch, 0, Qt.AlignHCenter)
        self.canvas.tool_shortcut.connect(lambda k: k in self.tool_buttons and (self.tool_buttons[k].setChecked(True), self._set_tool(k)))
        body.addWidget(ps_rail)

        # Right Dock: Live 3D View (top) + Contextual Drawer (bottom: Layers / Tattoo / Beard Presets!)
        self.edit_view = viewport.Viewport()
        self.edit_view.setMinimumSize(280, 260)
        self.canvas.edited.connect(self._edited)
        right_top = QWidget()
        rtl = QVBoxLayout(right_top)
        rtl.setContentsMargins(6, 6, 6, 4)
        rtl.setSpacing(4)
        rtl.addLayout(self._compare_bar(self.edit_view))
        self.body_view = viewport.Viewport()
        self.edit_view.picked.connect(self._picked_3d)
        self.body_view.picked.connect(self._picked_3d)
        self.edit_view.hovered.connect(self._hover_3d)
        self.body_view.hovered.connect(self._hover_3d)
        self.edit_stack = QStackedWidget()
        self.edit_stack.addWidget(self.edit_view)
        self.edit_stack.addWidget(self.body_view)
        rtl.addWidget(self.edit_stack, 1)

        # Bottom Contextual Drawer
        self.ps_drawer_stack = QStackedWidget()
        # Drawer Page 0: Photoshop-Style Multi-Layer Stack & Info
        p0 = QWidget()
        p0l = QVBoxLayout(p0)
        p0l.setContentsMargins(8, 6, 8, 8)
        p0l.setSpacing(6)
        hdr0 = QHBoxLayout()
        hdr0.setSpacing(4)
        l_ico = QLabel()
        l_ico.setFixedSize(15, 15)
        icons.set_icon(l_ico, 'layers', role='accent', size=14)
        hdr0.addWidget(l_ico)
        hdr0.addWidget(QLabel('LAYER EDITAN', objectName='sectionTag'))
        hdr0.addStretch()
        btn_l_add = QPushButton('+ Layer', objectName='camBtn')
        icons.set_icon(btn_l_add, 'plus', role='default', size=13)
        btn_l_add.setToolTip('Tambah layer kosong baru di atas layer aktif (non-destruktif)')
        btn_l_add.clicked.connect(lambda: self.canvas.add_layer())
        btn_l_dup = QPushButton('', objectName='camBtn')
        icons.set_icon(btn_l_dup, 'copy', role='default', size=13)
        btn_l_dup.setFixedWidth(28)
        btn_l_dup.setToolTip('Duplikat layer aktif')
        btn_l_dup.clicked.connect(lambda: self.canvas.duplicate_layer())
        btn_l_up = QPushButton('', objectName='camBtn')
        icons.set_icon(btn_l_up, 'chevron_up', role='default', size=13)
        btn_l_up.setFixedWidth(26)
        btn_l_up.setToolTip('Naikkan urutan layer')
        btn_l_up.clicked.connect(lambda: self.canvas.move_layer(self.canvas.active_idx, +1))
        btn_l_dn = QPushButton('', objectName='camBtn')
        icons.set_icon(btn_l_dn, 'chevron_down', role='default', size=13)
        btn_l_dn.setFixedWidth(26)
        btn_l_dn.setToolTip('Turunkan urutan layer')
        btn_l_dn.clicked.connect(lambda: self.canvas.move_layer(self.canvas.active_idx, -1))
        btn_l_del = QPushButton('', objectName='dangerBtn')
        icons.set_icon(btn_l_del, 'trash', role='danger', size=13)
        btn_l_del.setFixedWidth(28)
        btn_l_del.setToolTip('Hapus layer aktif')
        btn_l_del.clicked.connect(lambda: self.canvas.delete_layer())
        for b in (btn_l_add, btn_l_dup, btn_l_up, btn_l_dn, btn_l_del):
            hdr0.addWidget(b)
        p0l.addLayout(hdr0)

        op_row = QHBoxLayout()
        op_row.setSpacing(6)
        op_row.addWidget(QLabel('Opacity layer'))
        row_lo, self.layer_opacity_slider = self._val_slider(0, 100, 100, '%')
        self.layer_opacity_slider.sliderPressed.connect(lambda: self.canvas.raw is not None and self.canvas._push_undo())
        self.layer_opacity_slider.valueChanged.connect(self._on_layer_opacity_changed)
        op_row.addWidget(row_lo, 1)
        clr = QPushButton('Bersihkan', objectName='dangerBtn')
        clr.setToolTip('Hapus semua goresan di seluruh layer tekstur ini')
        clr.clicked.connect(self.canvas.clear_edits)
        op_row.addWidget(clr)
        p0l.addLayout(op_row)

        self.layer_list = QListWidget()
        self.layer_list.setMinimumHeight(86)
        self.layer_list.setMaximumHeight(135)
        self.layer_list.setToolTip('Klik untuk memilih layer aktif · Centang = tampil/sembunyi · 2× klik = ganti nama.')
        self.layer_list.currentRowChanged.connect(self._on_layer_row_selected)
        self.layer_list.itemChanged.connect(self._on_layer_item_changed)
        self.layer_list.itemDoubleClicked.connect(self._on_layer_double_clicked)
        self.canvas.stack_changed.connect(self._sync_layer_list)
        p0l.addWidget(self.layer_list)

        self.hair_note = QLabel('Rambut: satu titik tekstur dipakai banyak helai sekaligus. Bila kumis/jenggot 3D dipakai, separuh kanan atlas adalah salinan kumis & jenggot.')
        self.hair_note.setWordWrap(True)
        self.hair_note.setObjectName('hint')
        self.hair_note.hide()
        self.body_note = QLabel('')
        self.body_note.setWordWrap(True)
        self.body_note.setObjectName('hint')
        self.body_note.hide()
        self.btn_open_tape = QPushButton('Aksesoris Tape / Perban (A)', objectName='camBtn')
        icons.set_icon(self.btn_open_tape, 'bandage', role='default', size=14)
        self.btn_open_tape.setToolTip('Pasang sports tape / perban tangan & kinesio tape kaki pada layer terpisah')
        self.btn_open_tape.clicked.connect(lambda: self.tool_buttons['tape'].click())
        self.btn_open_tape.hide()
        p0l.addWidget(self.hair_note)
        p0l.addWidget(self.body_note)
        p0l.addWidget(self.btn_open_tape)
        help_ = QLabel('Pintasan: S = Stamp (Alt+klik) · R = Haluskan · B = Kuas · I = Pipet · E = Base · H = Asli · T = Tato · G = Janggut · A = Tape · [ ] = Ukuran · Ctrl+Z/Y.')
        help_.setWordWrap(True)
        help_.setObjectName('hint')
        p0l.addWidget(help_)
        self.ps_drawer_stack.addWidget(p0)

        # Drawer Page 1: Tattoo Guidance
        p1 = QWidget()
        p1l = QVBoxLayout(p1)
        p1l.setContentsMargins(8, 6, 8, 8)
        p1l.setSpacing(6)
        p1l.addWidget(QLabel('TEMPEL TATO / GAMBAR (T)', objectName='sectionTag'))
        thint = QLabel('1. Klik "Muat Tato…" di bar atas (PNG transparan atau latar polos — latar dibuang otomatis).\n'
                       '2. Atur ukuran W/H, rotasi, dan Opacity.\n'
                       '3. Klik langsung pada model 3D di atas atau di tekstur 2D untuk menempelkan tato.')
        thint.setWordWrap(True)
        thint.setObjectName('hint')
        p1l.addWidget(thint)
        row_to, s_to = self._val_slider(5, 100, 80, '%')
        s_to.valueChanged.connect(lambda x: self.opacity_slider.value() != x and self.opacity_slider.setValue(x))
        self.opacity_slider.valueChanged.connect(lambda x: s_to.value() != x and s_to.setValue(x))
        tf = QFormLayout()
        tf.addRow('Opacity tato', row_to)
        p1l.addLayout(tf)
        p1l.addStretch()
        self.ps_drawer_stack.addWidget(p1)

        # Drawer Page 2: Beard Presets Gallery
        self.beard_group = QGroupBox('Galeri Preset Janggut Library')
        bl = QVBoxLayout(self.beard_group)
        bl.setContentsMargins(6, 8, 6, 6)
        bl.setSpacing(5)
        self.beard_list = QListWidget()
        self.beard_list.setViewMode(QListView.IconMode)
        self.beard_list.setIconSize(QSize(92, 68))
        self.beard_list.setResizeMode(QListView.Adjust)
        self.beard_list.setMovement(QListView.Static)
        self.beard_list.setSpacing(3)
        self.beard_list.itemClicked.connect(lambda it: self._beard_apply(it.data(Qt.UserRole)))
        bl.addWidget(self.beard_list, 1)
        self.beard_hint = QLabel('Klik jenggot dari library untuk pasang instan (live di 3D). Atur Ketebalan di bar atas; Ctrl+Z batal.')
        self.beard_hint.setWordWrap(True)
        self.beard_hint.setObjectName('hint')
        bl.addWidget(self.beard_hint)
        self.ps_drawer_stack.addWidget(self.beard_group)

        # Drawer Page 3: Sports Tape / Hand Bandage & Kinesio Tape Accessories
        import tape as _tape_mod
        tape_scroll = QScrollArea(widgetResizable=True)
        tape_scroll.setFrameShape(QFrame.NoFrame)
        p3 = QWidget()
        p3l = QVBoxLayout(p3)
        p3l.setContentsMargins(8, 6, 8, 8)
        p3l.setSpacing(6)
        thdr = QHBoxLayout()
        thdr.setSpacing(5)
        t_ico = QLabel()
        t_ico.setFixedSize(15, 15)
        icons.set_icon(t_ico, 'bandage', role='accent', size=14)
        thdr.addWidget(t_ico)
        thdr.addWidget(QLabel('AKSESORIS TAPE / PERBAN (A)', objectName='sectionTag'))
        thdr.addStretch()
        p3l.addLayout(thdr)

        tform = QFormLayout()
        tform.setSpacing(5)
        self.tape_side = QComboBox()
        for code, lbl in _tape_mod.SIDES:
            self.tape_side.addItem(lbl, code)
        self.tape_preset = QComboBox()
        self.tape_preset.currentIndexChanged.connect(lambda _i: self._update_tape_finger_box())
        tform.addRow('Sisi', self.tape_side)
        tform.addRow('Model', self.tape_preset)
        p3l.addLayout(tform)

        # Finger selection sub-panel (shown only when preset == 'fingers' on arm)
        self.tape_finger_box = QWidget()
        fbl = QVBoxLayout(self.tape_finger_box)
        fbl.setContentsMargins(0, 2, 0, 2)
        fbl.setSpacing(4)
        frow = QHBoxLayout()
        frow.setSpacing(6)
        self.tape_finger_checks = {}
        for fkey, flbl in _tape_mod.FINGERS:
            cb = QCheckBox(flbl)
            cb.setChecked(fkey in ('ring', 'pinky'))
            self.tape_finger_checks[fkey] = cb
            frow.addWidget(cb)
        frow.addStretch()
        fbl.addLayout(frow)
        rrow = QHBoxLayout()
        rrow.setSpacing(6)
        rrow.addWidget(QLabel('Jumlah lilitan'))
        self.tape_rings = QComboBox()
        self.tape_rings.addItem('1 Ring (standar)', 1)
        self.tape_rings.addItem('2 Ring (perban ganda)', 2)
        rrow.addWidget(self.tape_rings, 1)
        fbl.addLayout(rrow)
        self.tape_finger_box.hide()
        p3l.addWidget(self.tape_finger_box)

        # Quick color swatches + custom RGB picker
        crow = QHBoxLayout()
        crow.setSpacing(4)
        crow.addWidget(QLabel('Warna'))
        self._tape_color = _tape_mod.COLORS[0][1]
        self.tape_color_btns = []
        for cname, rgb in _tape_mod.COLORS:
            sb = QPushButton('')
            sb.setFixedSize(22, 22)
            sb.setToolTip(cname)
            sb.clicked.connect(lambda _c=False, rgb=rgb: self._set_tape_color(rgb))
            self.tape_color_btns.append((sb, rgb))
            crow.addWidget(sb)
        self.tape_custom_btn = QPushButton('Custom…', objectName='camBtn')
        self.tape_custom_btn.setToolTip('Pilih warna tape bebas (RGB)')

        def _pick_tape_color():
            r, g, b = self._tape_color
            c = QColorDialog.getColor(QColor(r, g, b), parent=self)
            if c.isValid():
                self._set_tape_color((c.red(), c.green(), c.blue()))
        self.tape_custom_btn.clicked.connect(_pick_tape_color)
        crow.addWidget(self.tape_custom_btn)
        crow.addStretch()
        p3l.addLayout(crow)
        self._set_tape_color(self._tape_color)

        # Action buttons: apply/update, stack new layer, remove active tape layer
        arow = QHBoxLayout()
        arow.setSpacing(5)
        btn_t_apply = QPushButton('Pasang / Perbarui Tape', objectName='primary')
        icons.set_icon(btn_t_apply, 'bandage', role='primary', size=14)
        btn_t_apply.clicked.connect(lambda: self._tape_apply(new_layer=False))
        btn_t_add = QPushButton('+ Layer Baru', objectName='camBtn')
        btn_t_add.setToolTip('Tambah sebagai layer tape baru agar bisa menggabungkan beberapa tape (mis. pergelangan + jari)')
        btn_t_add.clicked.connect(lambda: self._tape_apply(new_layer=True))
        btn_t_del = QPushButton('Hapus', objectName='dangerBtn')
        btn_t_del.setToolTip('Hapus layer tape yang sedang aktif')
        btn_t_del.clicked.connect(self._tape_remove)
        arow.addWidget(btn_t_apply, 2)
        arow.addWidget(btn_t_add, 1)
        arow.addWidget(btn_t_del)
        p3l.addLayout(arow)

        self.tape_thigh_note = QLabel('Catatan kaki: tekstur kaki per pemain (thigh_bsm) tampil di game yang terpasang Thighmod / Leg Tattoo Mod; tape lengan & tangan (arm_bsm) langsung tampil di semua game.')
        self.tape_thigh_note.setWordWrap(True)
        self.tape_thigh_note.setObjectName('hint')
        self.tape_thigh_note.hide()
        p3l.addWidget(self.tape_thigh_note)

        thint3 = QLabel('Dipasang pada layer terpisah (non-destruktif, aman bersama tato). Atur Opacity atau sembunyikan di panel Layer; Ctrl+Z batal.')
        thint3.setWordWrap(True)
        thint3.setObjectName('hint')
        p3l.addWidget(thint3)
        p3l.addStretch()
        tape_scroll.setWidget(p3)
        self.ps_drawer_stack.addWidget(tape_scroll)

        right_split = QSplitter(Qt.Vertical)
        right_split.addWidget(right_top)
        right_split.addWidget(self.ps_drawer_stack)
        right_split.setStretchFactor(0, 3)
        right_split.setStretchFactor(1, 2)
        right_split.setSizes([420, 260])

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.canvas)
        split.addWidget(right_split)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([780, 440])
        split.setChildrenCollapsible(False)
        body.addWidget(split, 1)
        outer.addLayout(body, 1)
        return w

    def _set_tool(self, key):
        """Pick a Photoshop tool: switches Top Context Options Bar + Right Contextual Drawer dynamically."""
        self.canvas.tool = key
        for v in (self.edit_view, self.body_view):
            v.hover_pick = key == 'tattoo'
        if key != 'tattoo':
            self._hover_3d('', 0.0, 0.0)
        # Update Top Options Bar & Right Contextual Drawer
        if key == 'tattoo':
            self.ps_opts_stack.setCurrentIndex(1)
            self.ps_drawer_stack.setCurrentIndex(1)
        elif key == 'beard':
            self.ps_opts_stack.setCurrentIndex(2)
            self.ps_drawer_stack.setCurrentIndex(2)
            if self.edit_target != 'face':
                self.edit_box.setCurrentIndex(self.edit_box.findData('face'))
            self._beard_presets()
        elif key == 'tape':
            self.ps_opts_stack.setCurrentIndex(4)
            self.ps_drawer_stack.setCurrentIndex(3)
            if self.edit_target not in self.BODY:
                for p in ('arm', 'thigh'):
                    idx = self.edit_box.findData(p)
                    if idx >= 0:
                        self.edit_box.setCurrentIndex(idx)
                        break
            self._refresh_tape_panel()
        elif key in ('pan', 'zoom'):
            self.ps_opts_stack.setCurrentIndex(3)
            self.ps_drawer_stack.setCurrentIndex(0)
        else:
            self.ps_opts_stack.setCurrentIndex(0)
            self.ps_drawer_stack.setCurrentIndex(0)
            badges = {'clone': ('Stamp (S)', 'Alt+Klik = titik sumber'),
                      'smooth': ('Haluskan (R)', 'Sapukan untuk melembutkan'),
                      'color': ('Kuas Warna (B)', 'Alt+Klik = pipet warna'),
                      'eyedrop': ('Pipet Warna (I)', 'Klik di kanvas untuk ambil warna'),
                      'base': ('Kulit Base (E)', 'Hapus proyeksi foto → kulit base'),
                      'restore': ('Kembalikan (H)', 'Hapus goresan editan')}
            b_txt, tip_txt = badges.get(key, (key, ''))
            self.ps_tool_badge.setText(lang.T(b_txt))
            self.ps_tool_tip.setText(lang.T(tip_txt))
            self.swatch.setVisible(key in ('color', 'eyedrop'))
        self.canvas.update()

    def _beard_presets(self):
        """Fill the Janggut grid from <library>/beard_presets (built once by the pipeline: beard.py presets),
        and say when this build's base has its own UV layout (the presets would land in the wrong place)."""
        import numpy as np
        folder = Path(self.lib.text()) / 'beard_presets'
        if not (folder / 'index.json').exists():
            label = 'Membuat preset jenggot dari library (sekali saja)'
            step = (label, ['beard.py', 'presets', self.lib.text()], lambda _o: self._beard_presets())
            if self.proc and self.proc.state() != QProcess.NotRunning:
                if all(q[0] != label for q in self.queue):
                    self.queue.append(step)
            else:
                self.run([step])
            return
        if getattr(self, '_beard_folder', None) != folder:  # (re)load: first time, or another library
            from PySide6.QtGui import QIcon
            from PySide6.QtWidgets import QListWidgetItem
            from PIL import Image as PImage
            self._beard_folder, self._beard_index = folder, json.loads((folder / 'index.json').read_text())
            self._beard_region = np.asarray(PImage.open(folder / 'region.png')).astype(np.float32) / 255
            self.beard_list.clear()
            for p in self._beard_index['presets']:
                pm = QPixmap(str(folder / p['file']))
                pm = pm.copy(0, pm.height() // 4, pm.width(), pm.height() * 3 // 4)  # mouth and chin
                item = QListWidgetItem(QIcon(pm.scaled(self.beard_list.iconSize(), Qt.KeepAspectRatio,
                                                       Qt.SmoothTransformation)), '')
                item.setData(Qt.UserRole, p['file'])
                item.setToolTip(lang.T('Dari base') + ' ' + Path(p['source']).name)
                self.beard_list.addItem(item)
        ok = True
        try:
            fc = np.load(WORK / f'fitcache_{self.pid.text()}.npz')
            auto = str(fc['beard_preset']) if 'beard_preset' in fc else ''
            for i in range(self.beard_list.count()):  # the one Generate picked for this photo
                if self.beard_list.item(i).data(Qt.UserRole) == auto:
                    self.beard_list.setCurrentRow(i)
                    self.beard_list.scrollToItem(self.beard_list.item(i))
            base = str(fc['base_dir'])
            import hairmatch
            import library
            tpl = hairmatch.template_paths(self.lib.text())
            ok = tpl is None or library.norm(base) in tpl
        except (OSError, KeyError):
            pass  # an older build: assume the usual layout
        self.beard_list.setEnabled(ok)
        if not ok:
            self.statusBar().showMessage(lang.T('Base face ini memakai UV sendiri: preset jenggot tidak pas di sini.'))

    def _beard_apply(self, file):
        """Put a beard preset on the face layer. file '' = no beard (the face's own cleared to skin); None =
        the last pick again (thickness changed): re-applied to the layer it was first put on, no new undo."""
        import numpy as np
        import texedit
        from PIL import Image as PImage
        c = self.canvas
        if self.edit_target != 'face' or c.raw is None or getattr(self, '_beard_index', None) is None:
            return
        st = getattr(self, '_beard_state', None)
        again = st is not None and c.layer is st['made']
        if file is None:
            if not again:
                return
            file = st['file']
        keep = st['keep'] if again else {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in c.layer.items()}
        if file:
            donor = np.asarray(PImage.open(self._beard_folder / file).convert('RGBA'))
        else:
            donor = np.zeros(self._beard_region.shape + (4,), np.uint8)
        layer = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in keep.items()}
        texedit.beard_preset(layer, c.raw, donor, self._beard_region, self._beard_index['box'],
                             self.beard_thick.value() / 100, c.base)
        c.set_layer(layer, undo=not again)
        self._beard_state = {'keep': keep, 'made': layer, 'file': file}

    def _set_tape_color(self, rgb):
        self._tape_color = tuple(int(c) for c in rgb)
        for btn, b_rgb in getattr(self, 'tape_color_btns', []):
            r, g, b = b_rgb
            sel = b_rgb == self._tape_color
            bdr = '2px solid #ffffff' if sel else '1px solid #4a5568'
            btn.setStyleSheet(f'background: rgb({r},{g},{b}); border: {bdr}; border-radius: 5px;')
        if hasattr(self, 'tape_custom_btn'):
            r, g, b = self._tape_color
            preset_hit = any(b_rgb == self._tape_color for _, b_rgb in self.tape_color_btns)
            if not preset_hit:
                fg = '#17181b' if r + g + b > 380 else '#f0f0f0'
                self.tape_custom_btn.setStyleSheet(f'background: rgb({r},{g},{b}); color: {fg}; border: 2px solid #ffffff;')
            else:
                self.tape_custom_btn.setStyleSheet('')

    def _tape_switch_part(self, part):
        idx = self.edit_box.findData(part)
        if idx >= 0:
            self.edit_box.setCurrentIndex(idx)
        else:
            self.statusBar().showMessage(lang.T('Tekstur lengan / paha belum tersedia. Jalankan Generate dulu.'))
        self._refresh_tape_panel()

    def _update_tape_finger_box(self):
        if hasattr(self, 'tape_finger_box'):
            self.tape_finger_box.setVisible(
                self.edit_target == 'arm' and self.tape_preset.currentData() == 'fingers')

    def _refresh_tape_panel(self):
        if not hasattr(self, 'tape_preset'):
            return
        import tape as _tape_mod
        part = self.edit_target if self.edit_target in self.BODY else 'arm'
        if hasattr(self, 'tape_part_arm'):
            self.tape_part_arm.setChecked(part == 'arm')
            self.tape_part_thigh.setChecked(part == 'thigh')
        if hasattr(self, 'tape_thigh_note'):
            self.tape_thigh_note.setVisible(part == 'thigh')
        want = _tape_mod.ARM_PRESETS if part == 'arm' else _tape_mod.THIGH_PRESETS
        if getattr(self, '_tape_panel_part', None) != part:
            self._tape_panel_part = part
            self.tape_preset.blockSignals(True)
            self.tape_preset.clear()
            for code, lbl in want:
                self.tape_preset.addItem(lang.T(lbl), code)
            self.tape_preset.blockSignals(False)
        self._update_tape_finger_box()

    def _tape_apply(self, new_layer=False):
        """Render selected 3D-mapped sports tape / kinesio preset onto a dedicated non-destructive layer."""
        import tape as _tape_mod
        c = self.canvas
        if self.edit_target not in self.BODY:
            self._tape_switch_part('arm')
        if self.edit_target not in self.BODY or c.raw is None:
            self.statusBar().showMessage(lang.T('Pilih tekstur Lengan atau Paha dulu (jalankan Generate jika belum ada).'))
            return
        preset = self.tape_preset.currentData()
        side = self.tape_side.currentData() or 'right'
        width = self.tape_width.value() / 100.0 if hasattr(self, 'tape_width') else 1.0
        sel_fingers = tuple(k for k, cb in self.tape_finger_checks.items() if cb.isChecked()) or ('ring', 'pinky')
        rings = int(self.tape_rings.currentData() or 1)
        self.statusBar().showMessage(lang.T('Memasang aksesoris tape 3D…'))
        QApplication.processEvents()
        layer = _tape_mod.render_layer(
            self.lib.text(), self.edit_target, c.raw.shape[:2], preset=preset,
            side=side, color=self._tape_color, width=width,
            fingers=sel_fingers, finger_rings=rings,
        )
        if layer is None:
            self.statusBar().showMessage(lang.T('Model 3D lengan / paha belum tersedia (cek library\\skin atau Tab 07).'))
            return
        cur = c.layer
        replace_active = (not new_layer) and (cur is not None) and str(cur.get('name', '')).startswith('Tape:')
        if replace_active:
            c.set_layer(layer, undo=True)
        else:
            c._push_undo()
            c.layers.append(layer)
            c.active_idx = len(c.layers) - 1
            c._rebuild_vis()
            c.dirty = True
            c._refresh()
            c.edited.emit()
            c.stack_changed.emit()
        self.statusBar().showMessage(f"{lang.T('Tape dipasang:')} {layer['name']} · {lang.T('Klik SIMPAN EDITAN untuk menerapkan ke file face.')}")

    def _tape_remove(self):
        c = self.canvas
        if c.raw is None or not c.layers:
            return
        cur = c.layer
        if cur is not None and str(cur.get('name', '')).startswith('Tape:'):
            if len(c.layers) > 1:
                c.delete_layer(c.active_idx)
            else:
                c.clear_edits()
            self.statusBar().showMessage(lang.T('Layer tape dihapus.'))
        else:
            # Find topmost Tape layer if another layer is currently selected
            for idx in range(len(c.layers) - 1, -1, -1):
                if str(c.layers[idx].get('name', '')).startswith('Tape:'):
                    if len(c.layers) > 1:
                        c.delete_layer(idx)
                    else:
                        c.clear_edits()
                    self.statusBar().showMessage(lang.T('Layer tape dihapus.'))
                    return
            self.statusBar().showMessage(lang.T('Belum ada layer tape di tekstur ini.'))

    def _set_swatch(self, rgb):
        self.canvas.color = tuple(rgb)
        r, g, b = tuple(rgb)
        fg = '#17181b' if r + g + b > 380 else '#f0f0f0'
        self.swatch.setStyleSheet(f'background: rgb({r},{g},{b}); color: {fg};')
        if hasattr(self, 'rail_swatch'):
            self.rail_swatch.setStyleSheet(f'background: rgb({r},{g},{b}); border: 2px solid #ffffff; border-radius: 5px;')

    def _sync_layer_list(self):
        """Sync Tab 04 Photoshop Layers QListWidget (top layer at row 0) with self.canvas.layers."""
        from PySide6.QtWidgets import QListWidgetItem
        if not hasattr(self, 'layer_list'):
            return
        self._syncing_layers = True
        try:
            self.layer_list.clear()
            layers = getattr(self.canvas, 'layers', [])
            n = len(layers)
            for disp_row, idx in enumerate(range(n - 1, -1, -1)):
                L = layers[idx]
                op_pct = int(round(float(L.get('opacity', 1.0)) * 100))
                has_px = ' ●' if L['mask'].any() else ''
                it = QListWidgetItem(f"{L.get('name', f'Layer {idx + 1}')}  ({op_pct}%){has_px}")
                it.setData(Qt.UserRole, idx)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                it.setCheckState(Qt.Checked if L.get('visible', True) else Qt.Unchecked)
                self.layer_list.addItem(it)
                if idx == self.canvas.active_idx:
                    self.layer_list.setCurrentRow(disp_row)
            if layers and hasattr(self, 'layer_opacity_slider'):
                cur_op = int(round(float(layers[self.canvas.active_idx].get('opacity', 1.0)) * 100))
                self.layer_opacity_slider.blockSignals(True)
                self.layer_opacity_slider.setValue(cur_op)
                self.layer_opacity_slider.blockSignals(False)
        finally:
            self._syncing_layers = False

    def _on_layer_row_selected(self, row):
        if getattr(self, '_syncing_layers', False) or row < 0:
            return
        it = self.layer_list.item(row)
        if it is not None:
            idx = int(it.data(Qt.UserRole))
            self.canvas.set_active_layer(idx)
            if 0 <= idx < len(self.canvas.layers):
                op_pct = int(round(float(self.canvas.layers[idx].get('opacity', 1.0)) * 100))
                self.layer_opacity_slider.blockSignals(True)
                self.layer_opacity_slider.setValue(op_pct)
                self.layer_opacity_slider.blockSignals(False)

    def _on_layer_item_changed(self, item):
        if getattr(self, '_syncing_layers', False) or item is None:
            return
        idx = int(item.data(Qt.UserRole))
        self.canvas.set_layer_visible(idx, item.checkState() == Qt.Checked)

    def _on_layer_opacity_changed(self, val):
        if getattr(self, '_syncing_layers', False) or not self.canvas.layers:
            return
        self.canvas.set_layer_opacity(self.canvas.active_idx, val / 100.0)
        self._sync_layer_list()

    def _on_layer_double_clicked(self, item):
        from PySide6.QtWidgets import QInputDialog
        if item is None:
            return
        idx = int(item.data(Qt.UserRole))
        if not (0 <= idx < len(self.canvas.layers)):
            return
        cur = self.canvas.layers[idx].get('name', f'Layer {idx + 1}')
        nm, ok = QInputDialog.getText(self, lang.T('Ganti nama layer'), lang.T('Nama layer:'), text=cur)
        if ok and nm.strip():
            self.canvas.rename_layer(idx, nm.strip())

    def _edited(self):
        self._sync_layer_list()
        if self.edit_target in self.BODY:  # the approximate arm / thigh preview
            self.body_view.set_texture(f'{self.edit_target}.ftex', self.canvas.composite_rgba())
            self.statusBar().showMessage('Editan belum disimpan: klik SIMPAN EDITAN (atau TERAPKAN / EXPORT).')
            return
        rgba = self.canvas.composite_rgba()
        name = 'face_bsm_alp.ftex' if self.edit_target == 'face' else f'{self.edit_target}.ftex'
        for v in self.views():
            v.set_texture(name, rgba, final=True)
        self.statusBar().showMessage('Editan belum disimpan: klik SIMPAN EDITAN (atau TERAPKAN / EXPORT).')

    @staticmethod
    def _rgba(path):
        from PIL import Image as PImage
        import numpy as np
        return np.asarray(PImage.open(path).convert('RGBA'))

    def _hair_names(self, pid):
        """Hair strand textures of this build (post_hair keeps them as hairraw_<id>_<name>.png); left-overs
        of an earlier donor (no such texture in the build any more) are skipped."""
        texdir = WORK / pid / 'sourceimages' / '#windx11'
        names = (f.stem[len(f'hairraw_{pid}_'):] for f in WORK.glob(f'hairraw_{pid}_*.png'))
        return sorted(n for n in names if (texdir / f'{n}.ftex').exists())

    def _load_editor(self, pid):
        """Feed the texture editor with this build's textures (face + hair strands) and saved multi-layer stacks."""
        import texedit
        if not (WORK / f'texraw_{pid}.png').exists():
            return
        self.edit_layers = {
            'face': texedit.load_stack(WORK / f'texedit_{pid}.npz', default_names=texedit.DEFAULT_FACE_LAYERS)
        }
        self.edit_dirty = set()
        names = self._hair_names(pid)
        for n in names:
            raw = self._rgba(WORK / f'hairraw_{pid}_{n}.png')
            self.edit_layers[n] = texedit.load_stack(texedit.hair_layer_path(WORK, pid, n), raw)  # None: other donor
        self._push_hair_edits(live=False)
        body = [p for p in self.BODY if (WORK / f'{p}raw_{pid}.png').exists()]
        for p in body:  # arm / thigh skins for tattoos (body.py)
            self.edit_layers[p] = texedit.load_stack(texedit.hair_layer_path(WORK, pid, p),
                                                     self._rgba(WORK / f'{p}raw_{pid}.png'))
        face_flat = texedit.flatten_stack(self.edit_layers['face']) if self.edit_layers['face'] is not None else None
        if face_flat is not None and face_flat['mask'].any():
            col_face = self._face_colored(pid)
            for v in self.views():
                v.set_skin_texture(texedit.composite(col_face, face_flat), final=True)
        target = self.edit_target if self.edit_target in ['face'] + names + body else 'face'
        self.edit_box.blockSignals(True)
        self.edit_box.clear()
        self.edit_box.addItem('Wajah (face_bsm_alp)', 'face')
        for n in names:
            self.edit_box.addItem(lang.T(f'Rambut: {n}'), n)
        for p in body:
            self.edit_box.addItem(self.BODY[p], p)
        self.edit_box.setCurrentIndex(self.edit_box.findData(target))
        self.edit_box.blockSignals(False)
        self._show_edit(target)

    BODY = {'arm': 'Lengan (arm_bsm) - tato & tape tangan', 'thigh': 'Paha (thigh_bsm) - tato & kinesio (perlu Thighmod)'}

    def _show_edit(self, target):
        pid = self.pid.text()
        if target in self.BODY:  # clean skin in the player's tone; written only once painted on
            raw = self._rgba(WORK / f'{target}raw_{pid}.png')
            import body
            meshes = body.model_parts(self.lib.text(), target)  # the game's models (tab 07), if fetched
            if meshes:
                mask = body.uv_mask(meshes, *raw.shape[:2])  # all variants: any of them may be worn
            else:
                mfile = WORK / f'{target}mask_{pid}.png'
                mask = self._rgba(mfile)[:, :, 0] if mfile.exists() else None
            variant = self.thigh_box.currentData() if target == 'thigh' and meshes else None
            shown = body.model_parts(self.lib.text(), target, variant) if variant else meshes  # the shorts' thighs
            self.canvas.set_textures(raw, raw, self.edit_layers.get(target), clip=mask)
            self._body_preview(target, mask, shown)
            # the layout is the player seen from the front: the texture's left half is his right side
            # (hand_l sits at +x and uses the right half); short / long shorts put both legs on the left half
            limb = lang.T('Lengan') if target == 'arm' else lang.T('Kaki')
            if variant and body.legs_share_half(self.lib.text(), variant):  # this game's model mirrors the legs
                self.canvas.labels = [(lang.T('Kedua kaki (dicerminkan)'), 0.25, 0.02),
                                      (lang.T('Tidak dipakai kaus kaki ini'), 0.75, 0.02)]
            else:
                self.canvas.labels = [(f"{limb} {lang.T('KANAN pemain')}", 0.25, 0.02),
                                      (f"{limb} {lang.T('KIRI pemain')}", 0.75, 0.02)]
            if target == 'arm':  # hands and fingers below the arm panels (hand_r / hand_l UVs)
                self.canvas.labels += [(lang.T('Tangan KANAN pemain'), 0.25, 0.64),
                                       (lang.T('Tangan KIRI pemain'), 0.75, 0.64)]
            surf = (shown if variant else body.surface(meshes, target)) if meshes else \
                [(v * (0.7 / raw.shape[0]), uv, t) for v, uv, t in body.preview_mesh(mask, target)] if mask is not None else []
            key = (target, raw.shape, bool(meshes), variant)
            if surf and getattr(self, '_tmap_key', None) != key:  # texel -> 3D point, once per texture
                self._tmap, self._tmap_key = body.texel_map(surf, *raw.shape[:2]), key
            self.canvas.tmap = self._tmap if surf else None
        elif target == 'face':
            raw, base = WORK / f'texraw_{pid}.png', WORK / f'texbase_{pid}.png'
            if raw.exists() and base.exists():
                import body
                import texedit
                img = self._face_colored(pid, raw)
                base_img = self._face_colored(pid, base)
                self.canvas.set_textures(img, base_img, self.edit_layers.get('face'),
                                         default_layers=texedit.DEFAULT_FACE_LAYERS)
                fpk = WORK / pid / '#Win' / 'face.fpk'  # tattoos wrap round the neck: the build's skin in 3D
                key = ('face', pid, img.shape, fpk.stat().st_mtime if fpk.exists() else 0)
                if fpk.exists() and getattr(self, '_tmap_key', None) != key:
                    self._tmap, self._tmap_key = body.texel_map(body.skin_surface(WORK / pid), *img.shape[:2]), key
                self.canvas.tmap = self._tmap if fpk.exists() else None
                if fpk.exists():
                    self.canvas.labels = [(lang.T(k), x, y) for k, x, y in body.face_guides(self._tmap[0])]
        else:  # the atlas as it shows with the current hair colors: paint lands on what you see
            raw = self._hair_colored(pid, target)
            self.canvas.set_textures(raw, raw, self.edit_layers.get(target), checker=True)
            import texedit
            if target in texedit.split_atlases(WORK / f'fitcache_{pid}.npz'):  # fit.split_atlas: right half beard
                self.canvas.labels = [(lang.T('Helai rambut'), 0.25, 0.02), (lang.T('Salinan kumis & jenggot'), 0.75, 0.02)]
            else:
                self.canvas.labels = [(lang.T('Helai rambut (dipakai banyak helai sekaligus)'), 0.5, 0.02)]
        self.edit_target = target
        body_part = target in self.BODY
        self.hair_note.setVisible(target not in self.BODY and target != 'face')
        self.edit_stack.setCurrentWidget(self.body_view if body_part else self.edit_view)
        self.body_note.setVisible(body_part)
        if hasattr(self, 'btn_open_tape'):
            self.btn_open_tape.setVisible(body_part)
        self.thigh_box.setVisible(target == 'thigh')
        self._refresh_tape_panel()

    def _face_colored(self, pid, path=None):
        """Face texture with live Tab 03 skin/scalp/brow/beard adjustments (texproj.adjust) applied,
        so Tab 04 2D Canvas, Tab 03 3D Viewport, and Tab 05 Preview ALWAYS show identical hair/scalp colors."""
        raw = self._rgba(path or (WORK / f'texraw_{pid}.png'))
        masks = texproj.load_masks(WORK / f'fitcache_{pid}.npz')
        return texproj.adjust(raw, self.tex_values(), masks)

    def _hair_colored(self, pid, name):
        import texedit
        split = name in texedit.split_atlases(WORK / f'fitcache_{pid}.npz')
        return texproj.recolor_hair_texture(self._rgba(WORK / f'hairraw_{pid}_{name}.png'), self.tex_values(),
                                            texproj.strand_part(name), split)

    def _push_hair_edits(self, live=True):
        """Edited strand textures to the 3D views as in game (colors first, edits on top). live: the
        canvas holds the newest layer of its texture (not while a build is being loaded)."""
        import texedit
        pid = self.pid.text()
        for n, layer in self.edit_layers.items():
            if n == 'face' or layer is None or not (WORK / f'hairraw_{pid}_{n}.png').exists():
                continue
            if live and n == self.edit_target and self.canvas.raw is not None:
                layer = self.canvas.flattened_layer()
            else:
                layer = texedit.flatten_stack(layer)
            rgba = texedit.composite(self._hair_colored(pid, n), layer)
            for v in self.views():
                v.set_texture(f'{n}.ftex', rgba, final=True)

    def _hair_color_changed(self):
        """Hair/skin colors moved: edited textures and the Tab 04 canvas follow (debounced)."""
        if not hasattr(self, '_hair_timer'):
            from PySide6.QtCore import QTimer
            self._hair_timer = QTimer(self, singleShot=True, interval=250)
            self._hair_timer.timeout.connect(self._apply_hair_color)
        self._hair_timer.start()

    def _apply_hair_color(self):
        pid = self.pid.text()
        if self.canvas.raw is not None:
            if self.edit_target == 'face' and (WORK / f'texraw_{pid}.png').exists():
                self.canvas.set_raw(self._face_colored(pid))
            elif self.edit_target != 'face' and (WORK / f'hairraw_{pid}_{self.edit_target}.png').exists():
                self.canvas.set_raw(self._hair_colored(pid, self.edit_target))
        import texedit
        face_raw = (self.canvas.flattened_layer() if (self.edit_target == 'face' and self.canvas.raw is not None)
                    else texedit.flatten_stack(self.edit_layers.get('face')))
        if face_raw is not None and face_raw['mask'].any() and (WORK / f'texraw_{pid}.png').exists():
            rgba = texedit.composite(self._face_colored(pid), face_raw)
            for v in self.views():
                v.set_skin_texture(rgba, final=True)
        self._push_hair_edits()

    def _hover_3d(self, tex_name, u, v):
        """Tattoo tool resting on the 3D model: the tattoo shown there (a throw-away copy of the layer), so
        its wrap can be judged before the click. Off the model / another part: the real texture back."""
        c = self.canvas
        want = 'face_bsm_alp.ftex' if self.edit_target == 'face' else f'{self.edit_target}.ftex'
        view = self.body_view if self.edit_target in self.BODY else self.edit_view
        final = True  # canvas raw is already color-adjusted for both face & hair!
        if c.tool != 'tattoo' or c.stamp_img is None or c.raw is None or tex_name != want:
            if getattr(self, '_ghost', False):
                self._ghost = False
                view.set_texture(want, c.composite_rgba(), final=final)
            return
        import cv2
        import numpy as np
        import texedit
        h, w = c.raw.shape[:2]
        # the ink goes on an empty layer over the current texture: only its box is composed, the rest of the
        # (2048 px) texture is the current one, built once per edit (composing all of it each time lagged)
        key = (id(c.layer), int(c.layer['mask'].sum()), id(c.raw))
        if getattr(self, '_ghost_base_key', None) != key:
            self._ghost_base, self._ghost_base_key = c.composite_rgba(), key
        size = (c.stamp_w, c.stamp_h)
        if c.tmap is not None:
            # a preview only: on every 2nd texel (a quarter of the work), scaled back up; the click places it
            # at full resolution. The half texel map is kept: decal caches its points per map object
            if getattr(self, '_tmap_lo_src', None) is not c.tmap[0]:
                self._tmap_lo_src, self._tmap_lo = c.tmap[0], (c.tmap[0][::2, ::2], c.tmap[1][::2, ::2])
            lo = texedit.new_layer(*self._tmap_lo[0].shape[:2])
            box = texedit.decal(lo, c.vis[::2, ::2], c.stamp_img, u * w / 2, v * h / 2, (size[0] / 2, size[1] / 2),
                                c.stamp_angle, c.opacity, self._tmap_lo, None if c.clip is None else c.clip[::2, ::2],
                                c.stamp_back)
            layer = texedit.new_layer(h, w)
            if box:
                x0, y0, x1, y1 = box
                X0, Y0, X1, Y1 = 2 * x0, 2 * y0, min(w, 2 * x1), min(h, 2 * y1)
                for k in ('rgb', 'mask'):
                    up = cv2.resize(lo[k][y0:y1, x0:x1], (2 * (x1 - x0), 2 * (y1 - y0)), interpolation=cv2.INTER_LINEAR)
                    layer[k][Y0:Y1, X0:X1] = up[:Y1 - Y0, :X1 - X0]
                box = X0, Y0, X1, Y1
        else:
            layer = texedit.new_layer(h, w)
            box = texedit.stamp(layer, c.vis, c.stamp_img, u * w, v * h, size, c.stamp_angle, c.opacity, c.clip)
        if box:
            x0, y0, x1, y1 = box
            ghost = self._ghost_base.copy()
            m = layer['mask'][y0:y1, x0:x1, None].astype(np.float32) / 255
            ghost[y0:y1, x0:x1, :3] = (ghost[y0:y1, x0:x1, :3] * (1 - m) + layer['rgb'][y0:y1, x0:x1] * m + 0.5).astype(np.uint8)
            self._ghost = True
            view.set_texture(want, ghost, final=final)

    def _picked_3d(self, tex_name, u, v):
        """Click on the 3D model (no drag) with the tattoo tool: place it at that point of the texture being
        edited (face skin, arms, thighs)."""
        if self.canvas.tool != 'tattoo' or self.canvas.raw is None:
            return
        want = 'face_bsm_alp.ftex' if self.edit_target == 'face' else f'{self.edit_target}.ftex'
        if tex_name != want:
            self.statusBar().showMessage(lang.T('Klik di bagian yang sedang diedit (pilih teksturnya dulu).'))
            return
        h, w = self.canvas.raw.shape[:2]
        if self.canvas.stamp_img is None:
            self.statusBar().showMessage(lang.T('Muat gambar tato dulu.'))
        elif not self.canvas.place_tattoo(u * w, v * h):
            self.statusBar().showMessage(lang.T('Tato tidak bisa ditempel di titik itu.'))
        else:
            self._ghost = False  # the placed tattoo is the texture now (pushed by _edited)

    def _body_preview(self, part, mask, models=()):
        """The game's arm / hand / thigh models (body.model_parts) with the canvas texture, or without
        them the layout's panels wrapped as tubes (body.preview_mesh)."""
        import numpy as np
        import body
        self.body_note.setText(lang.T('Model 3D lengan / paha aktif. Seret = putar, roda = zoom, T = tempel tato, A = pasang sports tape / kinesio.') if models else
                               lang.T('Preview perkiraan: tiap panel dibungkus jadi tabung. Untuk model asli, isi '
                                      'folder Data game di tab 07 lalu klik "Ambil model lengan & paha".'))
        if models:
            meshes, k = models, 1.0
        elif mask is not None:
            meshes, k = body.preview_mesh(mask, part), 0.7 / mask.shape[0]  # texture pixels -> roughly metres
        else:
            return
        if not meshes:
            return
        parts = [{'v': v * k, 'uv': uv, 't': t, 'tex': self.canvas.composite_rgba(), 'tex_name': f'{part}.ftex'}
                 for v, uv, t in meshes]
        allv = np.vstack([p['v'] for p in parts])
        c = (allv.min(0) + allv.max(0)) / 2
        span = float(np.ptp(allv, axis=0).max())
        self.body_view.load_parts(parts, (float(c[0]), float(c[1]), float(c[2])), span * 2.2)

    def _stash_edit(self):
        """The canvas's layer stack and unsaved state into edit_layers / edit_dirty (per texture)."""
        if self.canvas.layers:
            self.edit_layers[self.edit_target] = self.canvas.layers
        if self.canvas.dirty:
            self.edit_dirty.add(self.edit_target)
            self.canvas.dirty = False

    def _switch_edit(self, i):
        if i < 0 or self.canvas.raw is None:
            return
        self._stash_edit()
        self._show_edit(self.edit_box.itemData(i))

    def _edits_dirty(self):
        return self.canvas.dirty or bool(self.edit_dirty)

    def _save_layers(self, pid):
        """Write every texture edit layer of this ID (face: texedit_<id>.npz, hair: texedit_<id>_<name>.npz)."""
        import texedit
        self._stash_edit()
        face = self.edit_layers.get('face')
        if face is not None:  # also a cleared one: the old file would bring the edits back
            texedit.save_layer(WORK / f'texedit_{pid}.npz', face)
        hair = []
        for n, layer in self.edit_layers.items():
            raw = WORK / f'hairraw_{pid}_{n}.png'
            if n == 'face' or layer is None or not raw.exists():
                continue
            texedit.save_layer(texedit.hair_layer_path(WORK, pid, n), layer, self._rgba(raw))  # also cleared ones
            hair.append(n)
        body = []
        for p in self.BODY:
            raw = WORK / f'{p}raw_{pid}.png'
            if self.edit_layers.get(p) is not None and raw.exists():
                texedit.save_layer(texedit.hair_layer_path(WORK, pid, p), self.edit_layers[p], self._rgba(raw))
                body.append(p)
        self.edit_dirty.clear()
        return face is not None, hair, body

    def _save_layer_steps(self):
        """Save the edit layer (if any) and return the pipeline steps that bake it into the build."""
        pid = self.pid.text()
        face, hair, body = self._save_layers(pid)
        if not (face or hair or body):
            return []
        tfile = WORK / f'tex_{pid}.json'
        tfile.write_text(json.dumps(self.tex_values()), encoding='utf-8')
        steps = []
        if face:
            lfile = WORK / f'texedit_{pid}.npz'
            steps.append(('Menyimpan editan tekstur', ['texedit.py', 'bake', WORK / pid, WORK / f'texraw_{pid}.png',
                                                       lfile if lfile.exists() else '-', tfile], None))
        for n in hair:  # strands are baked with the current hair color (what the 3D view shows)
            import texedit
            steps.append((f'Menyimpan editan tekstur rambut {n}',
                          ['texedit.py', 'bakehair', WORK / pid, WORK / f'hairraw_{pid}_{n}.png',
                           texedit.hair_layer_path(WORK, pid, n), tfile], None))
        for p in body:  # arm / thigh tattoos into the face folder (or out of it when cleared)
            import texedit
            steps.append((f'Menyimpan tato {p}', ['texedit.py', 'bakebody', WORK / pid, WORK / f'{p}raw_{pid}.png',
                                                  texedit.hair_layer_path(WORK, pid, p), p, WORK / f'fitcache_{pid}.npz'], None))
        return steps + [('Merender preview', ['portrait.py', WORK / pid, WORK / f'preview_{pid}.png', WORK / f'mini_{pid}.png'],
                         lambda _o: self._show_preview(pid, reload_3d=False))]

    def save_edits(self):
        if not self.pid.text() or not (WORK / self.pid.text() / '#Win' / 'face.fpk').exists():
            QMessageBox.warning(self, 'Edit tekstur', 'Belum ada face untuk ID ini. Jalankan Generate dulu.')
            return
        self.run(self._save_layer_steps())

    # key: (group, label, min, max) — values and defaults as in texproj.DEFAULTS
    TEX_CONTROLS = {
        'delight':    ('Penempelan foto (diterapkan saat TERAPKAN)', 'Hapus bayangan foto (%)', 0, 100),
        'delight3d':  ('Penempelan foto (diterapkan saat TERAPKAN)', 'Hapus bayangan dari bentuk 3D (%)', 0, 100),
        'skin_match': ('Penempelan foto (diterapkan saat TERAPKAN)', 'Warna kulit ikut base (%)', 0, 100),
        'base_color': ('Penempelan foto (diterapkan saat TERAPKAN)', 'Kekuatan warna base (%)', 0, 100),
        'feather':    ('Penempelan foto (diterapkan saat TERAPKAN)', 'Kehalusan sambungan', 0, 12),
        'shrink':     ('Penempelan foto (diterapkan saat TERAPKAN)', 'Perkecil area foto', 0, 15),
        'forehead':   ('Penempelan foto (diterapkan saat TERAPKAN)', 'Batas dahi (tinggi)', 0, 40),
        'side_limit': ('Penempelan foto (diterapkan saat TERAPKAN)', 'Batas sisi wajah', 0, 60),
        'seam':       ('Penempelan foto (diterapkan saat TERAPKAN)', 'Sambungan halus otomatis (%)', 0, 100),
        'photo_beard': ('Penempelan foto (diterapkan saat TERAPKAN)', 'Hapus kumis & jenggot foto (%)', 0, 100),
        'beard_fill': ('Penempelan foto (diterapkan saat TERAPKAN)', 'Jenggot foto sampai rahang & bawah dagu (%)', 0, 150),
        'photo_neck': ('Penempelan foto (diterapkan saat TERAPKAN)', 'Leher dari foto, mis. tato leher (%)', 0, 100),
        'brightness': ('Warna kulit (Live)', 'Kecerahan', -40, 40),
        'contrast':   ('Warna kulit (Live)', 'Kontras (%)', -50, 50),
        'saturation': ('Warna kulit (Live)', 'Saturasi (%)', -60, 60),
        'warmth':     ('Warna kulit (Live)', 'Hangat / dingin', -30, 30),
        'aging':      ('Warna kulit (Live)', 'Penuaan / keriput (%)', 0, 100),
        'eye_amount': ('Warna mata / iris', 'Kekuatan iris (%)', 0, 100),
        'eye_bright': ('Warna mata / iris', 'Kecerahan iris (%)', -50, 50),
    }
    EYE_PRESETS = {'Coklat tua': 0x3B2416, 'Coklat': 0x6B4423, 'Hazel': 0x8A6A2A, 'Hijau': 0x4E7A3C,
                   'Biru': 0x3D6FA8, 'Abu-abu': 0x7C8590, 'Hitam': 0x1C1714}

    def _tex_panel(self):
        """Tab 03 → Tekstur & Jenggot: Dedicated active Beard & Moustache ON/OFF card at top,
        live skin color card, iris color card, and collapsible advanced Photo Projection controls."""
        area = QScrollArea(widgetResizable=True)
        inner = QWidget()
        inner.setMaximumWidth(392)
        col = QVBoxLayout(inner)
        col.setContentsMargins(4, 6, 4, 6)
        col.setSpacing(8)

        # ---- 1. DEDICATED ACTIVE BEARD & MOUSTACHE CARD (Point 6!) ----
        bcard = QFrame(objectName='beardCard')
        bcl = QVBoxLayout(bcard)
        bcl.setContentsMargins(10, 10, 10, 10)
        bcl.setSpacing(6)
        bhdr = QHBoxLayout()
        bhdr.setSpacing(6)
        b_ico = QLabel()
        b_ico.setFixedSize(16, 16)
        icons.set_icon(b_ico, 'beard', role='accent', size=15)
        bhdr.addWidget(b_ico)
        bhdr.addWidget(QLabel('KUMIS & JENGGOT (ON / OFF)', objectName='sectionTag'))
        bhdr.addStretch()
        self.beard_status_lbl = QLabel('Auto dari foto', objectName='statusOk')
        bhdr.addWidget(self.beard_status_lbl)
        bcl.addLayout(bhdr)

        self.beard_switches = {}
        for key, label, tip in (
            ('show_beard_2d',     'Jenggot 2D (Tekstur wajah)',
             'Menyalakan / mematikan jenggot tekstur (2D) secara independen. Klik TERAPKAN untuk menerapkan.'),
            ('show_moustache_2d', 'Kumis 2D (Tekstur atas bibir)',
             'Menyalakan / mematikan kumis tekstur (2D) terpisah dari jenggot.'),
            ('show_beard_3d',     'Jenggot 3D (Mesh helai)',
             'Menyalakan / mematikan helai jenggot 3D (termasuk yang terpasang otomatis saat Generate).'),
            ('show_moustache_3d', 'Kumis 3D (Mesh helai)',
             'Menyalakan / mematikan helai kumis 3D secara terpisah.'),
        ):
            sw = BeardSwitch(label)
            sw.setValue(texproj.DEFAULTS[key])
            sw.setToolTip(tip)
            bcl.addWidget(sw)
            self.tex[key] = sw
            self.beard_switches[key] = sw

        # Beard fill thickness slider + library preset toggle + 1-click Clean Shave button
        bf_row = QHBoxLayout()
        s_bf = QSlider(Qt.Horizontal, minimum=0, maximum=150)
        s_bf.setValue(texproj.DEFAULTS['beard_fill'])
        v_bf = QLabel(str(s_bf.value()) + '%')
        v_bf.setFixedWidth(38)
        s_bf.valueChanged.connect(lambda x, v=v_bf: v.setText(f'{x}%'))
        bf_row.addWidget(QLabel('Ketebalan'))
        bf_row.addWidget(s_bf, 1)
        bf_row.addWidget(v_bf)
        bf_row.addWidget(self._reset_btn(s_bf, texproj.DEFAULTS['beard_fill']))
        bcl.addLayout(bf_row)
        self.tex['beard_fill'] = s_bf

        bp = CheckValue('Preset jenggot library otomatis')
        bp.setValue(texproj.DEFAULTS['beard_preset'])
        bp.setToolTip('Bila foto berjenggot / berkumis, jenggot tekstur Konami dari library yang bentuknya paling mirip dipasang.')
        bcl.addWidget(bp)
        self.tex['beard_preset'] = bp

        btn_shave = QPushButton('Cukur Bersih Semua (2D & 3D)', objectName='dangerBtn')
        icons.set_icon(btn_shave, 'clean_shave', role='danger', size=14)
        btn_shave.setToolTip('Mematikan seluruh kumis & jenggot (2D maupun 3D). Klik TERAPKAN untuk menyimpan.')
        def _clean_shave():
            for k in ('show_beard_2d', 'show_moustache_2d', 'show_beard_3d', 'show_moustache_3d'):
                self.tex[k].setValue(0)
            self.beard_status_lbl.setText(lang.T('Dimatikan (klik TERAPKAN)'))
            self.beard_status_lbl.setObjectName('statusWarn')
            self.beard_status_lbl.style().unpolish(self.beard_status_lbl)
            self.beard_status_lbl.style().polish(self.beard_status_lbl)
        btn_shave.clicked.connect(_clean_shave)
        bcl.addWidget(btn_shave)
        col.addWidget(bcard)

        # ---- 2. LIVE SKIN COLOR & IRIS COLOR CARDS ----
        groups = {}
        adv_box = QWidget()
        adv_form = QFormLayout(adv_box)
        adv_form.setContentsMargins(8, 6, 8, 6)
        adv_form.setSpacing(6)
        adv_box.hide()

        for key, (group, label, lo, hi) in self.TEX_CONTROLS.items():
            if key == 'beard_fill':
                continue  # already placed prominently inside the Beard Card above
            s = QSlider(Qt.Horizontal, minimum=lo, maximum=hi)
            s.setValue(texproj.DEFAULTS[key])
            s.setMinimumWidth(85)
            val = QLabel(str(s.value()))
            val.setFixedWidth(30)
            s.valueChanged.connect(lambda x, val=val: val.setText(str(x)))
            if key in texproj.POST:
                s.valueChanged.connect(lambda _x: ([v.set_color(self.tex_values()) for v in self.views()],
                                                   self._hair_color_changed()))
            row = QHBoxLayout()
            row.setSpacing(4)
            row.addWidget(s)
            row.addWidget(val)
            row.addWidget(self._reset_btn(s, texproj.DEFAULTS[key]))
            if group.startswith('Penempelan foto'):
                adv_form.addRow(label, row)
            else:
                if group not in groups:
                    box = QGroupBox(group.replace('&', '&&'))
                    col.addWidget(box)
                    fl_g = QFormLayout(box)
                    fl_g.setRowWrapPolicy(QFormLayout.DontWrapRows)
                    fl_g.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
                    fl_g.setHorizontalSpacing(6)
                    groups[group] = fl_g
                groups[group].addRow(label, row)
            self.tex[key] = s
            if key == 'aging':
                s.setToolTip('Tambahkan keriput & penuaan kulit anatomis (dahi, sudut mata, kantung mata, lipatan senyum & normal map 3D) '
                             'meski foto asli masih muda/mulus. Live di 3D; klik TERAPKAN untuk menyimpan.')
            if key in texproj.EYE:
                s.valueChanged.connect(lambda _x: self._eye_preview())

        ec = CheckValue('Bersihkan noda telinga base')
        ec.setValue(texproj.DEFAULTS['ear_clean'])
        ec.setToolTip('Menghapus noda gelap kecil bawaan base di telinga & sekitarnya; lipatan telinga tetap. '
                      'Live di 3D; klik TERAPKAN untuk menyimpan.')
        ec.toggled.connect(lambda _x: ([v.set_color(self.tex_values()) for v in self.views()],
                                       self._hair_color_changed()))
        groups['Warna kulit (Live)'].addRow(ec)
        self.tex['ear_clean'] = ec

        self._eye_panel(groups['Warna mata / iris'])

        # ---- 3. COLLAPSIBLE ADVANCED PHOTO PROJECTION SECTION ----
        cm = CheckValue('Tutup mulut terbuka & netralkan senyum di foto')
        cm.setValue(texproj.DEFAULTS['close_mouth'])
        adv_form.addRow(cm)
        self.tex['close_mouth'] = cm
        bf = CheckValue('Paksa jenggot tekstur (walau foto tidak berjenggot)')
        bf.setValue(texproj.DEFAULTS['beard_force'])
        adv_form.addRow(bf)
        self.tex['beard_force'] = bf

        adv_btn = QPushButton('Pengaturan Penempelan Foto (Lanjutan)', objectName='collapseBtn', checkable=True)
        icons.set_icon(adv_btn, 'chevron_right', role='muted', size=14, checked_name='chevron_down')
        adv_btn.toggled.connect(adv_box.setVisible)
        col.addWidget(adv_btn)
        col.addWidget(adv_box)

        # AI 3D Shape Options (placed into Tab 01's Engine Bentuk 3D card!)
        ad = CheckValue('Kedalaman wajah dari AI (Depth Anything V2)')
        ad.setValue(texproj.DEFAULTS['ai_depth'])
        ad.setToolTip('Membaca kedalaman hidung, dahi & dagu langsung dari foto depan.')
        self.shape_opts.addWidget(ad)
        self.tex['ai_depth'] = ad
        fm = CheckValue('Model kepala 3D FLAME 2023 (anatomi rapat)')
        fm.setValue(texproj.DEFAULTS['face_model'])
        fm.setToolTip('Menyesuaikan bentuk kepala 3D FLAME ke semua foto yang diunggah.')
        self.shape_opts.addWidget(fm)
        self.tex['face_model'] = fm
        ss = CheckValue('Solver profil foto samping 90° (Huber)')
        ss.setValue(texproj.DEFAULTS['side_shape'])
        ss.setToolTip('Hidup: garis profil foto samping 90° ikut membentuk dahi, hidung, bibir, dan dagu secara halus.')
        self.shape_opts.addWidget(ss)
        self.tex['side_shape'] = ss
        es = CheckValue('Bentuk telinga dari foto depan')
        es.setValue(texproj.DEFAULTS['ear_shape'])
        es.setToolTip('Garis luar telinga di foto depan membentuk daun telinga. Kedua telinga harus terlihat dan wajah menghadap '
                      'depan; kalau tidak, telinga base dipakai. Cek di 3D: anting besar bisa terbaca sebagai cuping.')
        self.shape_opts.addWidget(es)
        self.tex['ear_shape'] = es

        col.addStretch()
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(inner)
        return area

    def _eye_panel(self, form):
        """Iris color button + presets and a preview of the eyeball texture (not shown in the 3D view)."""
        btn = ColorValue('Pilih warna iris')
        btn.setValue(texproj.DEFAULTS['eye_color'])
        btn.changed.connect(self._eye_preview)
        # a colour chosen with the strength still at 0 % changed nothing in the files: use it
        btn.changed.connect(lambda *_: 'eye_amount' in self.tex and self.tex['eye_amount'].value() == 0
                            and self.tex['eye_amount'].setValue(100))
        presets = QComboBox()
        presets.addItem('Preset…', None)
        for name, rgb in self.EYE_PRESETS.items():
            presets.addItem(name, rgb)
        presets.activated.connect(lambda i: presets.itemData(i) is not None and btn.setValue(presets.itemData(i)))
        row = QHBoxLayout()
        row.addWidget(btn)
        row.addWidget(presets)
        form.addRow('Warna iris', row)
        self.tex['eye_color'] = btn
        own = CheckValue('Bola mata sendiri (warna iris penuh)')
        own.setValue(texproj.DEFAULTS['own_eyes'])
        own.setToolTip('Wajah membawa bola mata sendiri seperti face patch: seluruh iris memakai warna di atas (mata menatap lurus, tidak melirik). Tanpa ini '
                       'game memakai bola matanya sendiri dan hanya pinggiran iris yang ikut warna; tengahnya dari data '
                       'pemain (Edit).')
        form.addRow(own)
        self.tex['own_eyes'] = own
        self.eye_view = QLabel('Pratinjau mata muncul setelah Generate.')
        self.eye_view.setFixedHeight(140)
        self.eye_view.setAlignment(Qt.AlignCenter)
        form.addRow(self.eye_view)
        hint = QLabel('Bola mata digambar game dari tekstur mata; tidak tampil di 3D. Cek hasil akhir di game.')
        hint.setWordWrap(True)
        hint.setObjectName('hint')
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        form.addRow(hint)

    def _eye_preview(self):
        """Eye texture of this build (eyeraw_<id>.png) with the current eye color."""
        f = WORK / f'eyeraw_{self.pid.text()}.png'
        if not hasattr(self, 'eye_view') or not f.exists():
            return
        from PySide6.QtGui import QImage
        import numpy as np
        rgba = np.ascontiguousarray(texproj.recolor_eye(self._rgba(f), self.tex_values()))
        img = QImage(rgba.data, rgba.shape[1], rgba.shape[0], 4 * rgba.shape[1], QImage.Format_RGBA8888).copy()
        self.eye_view.setPixmap(QPixmap.fromImage(img).scaled(136, 136, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    COLOR_SLIDERS = {'bright': ('Kecerahan', -60, 100), 'sat': ('Saturasi', -90, 80),
                     'hue': ('Hue / geser warna', -180, 180), 'contrast': ('Kontras', -50, 80),
                     'grey': ('Uban / abu-abu', 0, 100), 'dye_amount': ('Kekuatan warna pilihan (%)', 0, 100)}
    COLOR_PARTS = {'hair': 'Warna rambut 3D (helai)', 'scalp': 'Warna rambut cat di kulit kepala (tekstur)',
                   'beard3d': 'Warna kumis & jenggot 3D (helai)', 'beard': 'Warna kumis & jenggot cat (tekstur)',
                   'brow': 'Warna alis'}

    def _hair_panel(self):
        """Tab 03 → Rambut & Warna: Quick color swatch bar (synced with Option B auto-color!),
        curated non-redundant hair shape sliders, and per-part hair/scalp/beard/brow color controls."""
        area = QScrollArea(widgetResizable=True)
        inner = QWidget()
        inner.setMaximumWidth(392)
        col = QVBoxLayout(inner)
        col.setContentsMargins(4, 6, 4, 6)
        col.setSpacing(8)
        self.hair = {}

        def color(mark_user=False):
            if mark_user and not getattr(self, '_syncing_hair_col', False):
                if 'hair_color_user' in self.tex:
                    self.tex['hair_color_user'].setValue(1)
                if hasattr(self, 'hair_sync_ico'):
                    icons.set_icon(self.hair_sync_ico, 'palette', role='warn', size=14)
                if hasattr(self, 'hair_sync_badge'):
                    self.hair_sync_badge.setText(lang.T('Warna kustom (klik TERAPKAN)'))
                    self.hair_sync_badge.setObjectName('statusWarn')
                    self.hair_sync_badge.style().unpolish(self.hair_sync_badge)
                    self.hair_sync_badge.style().polish(self.hair_sync_badge)
            for v in self.views():
                v.set_color(self.tex_values())
            self._hair_color_changed()

        # Dual-Mode Hair Variant Switcher (Tab 03 Hair Inspector — synced with Tab 05 Preview!)
        self.variant_card_edit = QFrame(objectName='studioCard')
        vel = QVBoxLayout(self.variant_card_edit)
        vel.setContentsMargins(10, 8, 10, 8)
        vel.setSpacing(6)
        vel.addWidget(QLabel('VERSI RAMBUT (NON-RAKIT vs RAKIT)', objectName='sectionTag'))
        ve_row = QHBoxLayout()
        ve_row.setSpacing(6)
        self.var_edit_btns = {}
        for vtag, vtitle in (('nonrakit', 'Non-Rakit'), ('rakit', 'Rakit (AI)')):
            vb = QPushButton(vtitle, checkable=True, objectName='camBtn')
            vb.setMinimumHeight(32)
            vb.clicked.connect(lambda _c=False, t=vtag: self._select_hair_variant(t))
            ve_row.addWidget(vb, 1)
            self.var_edit_btns[vtag] = vb
        vel.addLayout(ve_row)
        self.variant_card_edit.hide()
        col.addWidget(self.variant_card_edit)

        # Quick Hair Color Swatches Bar (1-click instant color!)
        sw_card = QFrame(objectName='studioCard')
        swl = QVBoxLayout(sw_card)
        swl.setContentsMargins(10, 8, 10, 8)
        swl.setSpacing(6)
        sw_hdr = QHBoxLayout()
        sw_hdr.setSpacing(5)
        sw_hdr.addWidget(QLabel('WARNA CEPAT RAMBUT 3D', objectName='sectionTag'))
        sw_hdr.addStretch()
        self.hair_sync_ico = QLabel()
        self.hair_sync_ico.setFixedSize(15, 15)
        icons.set_icon(self.hair_sync_ico, 'check_circle', role='ok', size=14)
        sw_hdr.addWidget(self.hair_sync_ico)
        self.hair_sync_badge = QLabel('Warna sinkron', objectName='statusOk')
        sw_hdr.addWidget(self.hair_sync_badge)
        swl.addLayout(sw_hdr)
        sw_row = QHBoxLayout()
        sw_row.setSpacing(6)
        for name, hexv, brt, sat in (
            ('Hitam Pekat', 0x161618, -32, -45), ('Coklat Tua', 0x3b2618, -10, 0),
            ('Coklat', 0x6e4826, 0, 0), ('Pirang', 0xc29b58, 12, 5),
            ('Merah / Auburn', 0x8c3420, 0, 15), ('Abu / Silver', 0x9ca3af, 10, -60),
        ):
            b = QPushButton('', objectName='swatchChip')
            b.setToolTip(name)
            b.setStyleSheet(f'background: #{hexv:06x}; border-radius: 11px; border: 2px solid #2e3648; min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px;')
            def _pick_sw(_c=False, hv=hexv, br=brt, st=sat):
                self._syncing_hair_col = True
                try:
                    for pfx in ('hair', 'scalp'):
                        if f'{pfx}_dye' in self.tex:
                            self.tex[f'{pfx}_dye'].setValue(hv)
                            self.tex[f'{pfx}_dye_amount'].setValue(92 if pfx == 'hair' else 72)
                            self.tex[f'{pfx}_bright'].setValue(br)
                            self.tex[f'{pfx}_sat'].setValue(st)
                            self.tex[f'{pfx}_hue'].setValue(0)
                            self.tex[f'{pfx}_grey'].setValue(0)
                finally:
                    self._syncing_hair_col = False
                color(mark_user=True)
            b.clicked.connect(_pick_sw)
            sw_row.addWidget(b)
        sw_row.addStretch()
        swl.addLayout(sw_row)
        # Side Taper Fade override selector (0=Auto from photo, 1=Off, 2=Low, 3=Mid, 4=High)
        fade_row = QHBoxLayout()
        fade_row.setSpacing(6)
        fade_row.addWidget(QLabel('Fade samping'))
        self.hair_fade_box = ComboValue()
        for flbl in ('Otomatis (dari foto)', 'Mati (tanpa fade)', 'Low Taper Fade', 'Mid Taper Fade', 'High Taper Fade'):
            self.hair_fade_box.addItem(flbl)
        self.hair_fade_box.setValue(texproj.DEFAULTS['hair_fade'])
        self.hair_fade_box.setToolTip('Atur tingkat potongan taper fade di sisi kiri/kanan & tengkuk (AI Hybrid 3D). Klik TERAPKAN untuk menerapkan.')
        self.tex['hair_fade'] = self.hair_fade_box
        fade_row.addWidget(self.hair_fade_box, 1)
        swl.addLayout(fade_row)
        # Hair horizontal direction / manual mirror (0=Auto from photo, 1=Original donor, 2=Mirrored L<->R)
        mir_row = QHBoxLayout()
        mir_row.setSpacing(6)
        mir_row.addWidget(QLabel('Arah rambut'))
        self.hair_mirror_box = ComboValue()
        for mlbl in ('Otomatis (ikut foto)', 'Asli donor (tanpa mirror)', 'Mirror (kiri ↔ kanan)'):
            self.hair_mirror_box.addItem(mlbl)
        self.hair_mirror_box.setValue(texproj.DEFAULTS['hair_mirror'])
        self.hair_mirror_box.setToolTip(
            'Arah belahan / sisiran rambut: Otomatis mengikuti foto, atau paksa Asli / Mirror kiri ↔ kanan. '
            'Klik "↔ Balik" untuk langsung membalik rambut model saat ini.'
        )
        self.tex['hair_mirror'] = self.hair_mirror_box
        mir_row.addWidget(self.hair_mirror_box, 1)
        self.btn_mirror_hair = QPushButton('↔ Balik', objectName='camBtn')
        self.btn_mirror_hair.setToolTip('Langsung balik arah belahan / sisiran rambut kiri ↔ kanan pada model saat ini')
        self.btn_mirror_hair.clicked.connect(lambda: self._mirror_hair_now())
        mir_row.addWidget(self.btn_mirror_hair)
        swl.addLayout(mir_row)
        col.addWidget(sw_card)

        # Two-Tone / Ombre Hair Color Card (Live root-to-tip gradient!)
        omb_card = QGroupBox('Warna 2-Tone / Ombre (Akar → Ujung)')
        omb_f = QFormLayout(omb_card)
        omb_f.setSpacing(5)
        omb_col = ColorValue('Pilih warna ujung rambut (Ombre)')
        omb_col.setValue(texproj.DEFAULTS['hair_ombre_color'])
        self.tex['hair_ombre_color'] = omb_col
        omb_amt = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=0)
        omb_amt.setMinimumWidth(110)
        omb_amt_v = QLabel('0%')
        omb_amt_v.setFixedWidth(36)
        omb_amt.sliderPressed.connect(self._t3_push_undo)
        omb_amt.valueChanged.connect(lambda x, v=omb_amt_v: v.setText(f'{x}%'))
        omb_amt.valueChanged.connect(lambda _x: color(mark_user=True))
        omb_col.changed.connect(lambda *_: (self._t3_push_undo(), omb_amt.value() == 0 and omb_amt.setValue(75), color(mark_user=True)))
        self.tex['hair_ombre_amount'] = omb_amt
        r_oa = QHBoxLayout(); r_oa.addWidget(omb_amt); r_oa.addWidget(omb_amt_v); r_oa.addWidget(self._reset_btn(omb_amt, 0))
        omb_sp = QSlider(Qt.Horizontal, minimum=15, maximum=85, value=texproj.DEFAULTS['hair_ombre_split'])
        omb_sp.setMinimumWidth(110)
        omb_sp_v = QLabel(f"{texproj.DEFAULTS['hair_ombre_split']}%")
        omb_sp_v.setFixedWidth(36)
        omb_sp.sliderPressed.connect(self._t3_push_undo)
        omb_sp.valueChanged.connect(lambda x, v=omb_sp_v: v.setText(f'{x}%'))
        omb_sp.valueChanged.connect(lambda _x: color(mark_user=True))
        self.tex['hair_ombre_split'] = omb_sp
        r_os = QHBoxLayout(); r_os.addWidget(omb_sp); r_os.addWidget(omb_sp_v); r_os.addWidget(self._reset_btn(omb_sp, texproj.DEFAULTS['hair_ombre_split']))
        omb_f.addRow('Warna ujung', omb_col)
        omb_f.addRow('Kuat ombre', r_oa)
        omb_f.addRow('Batas akar/ujung', r_os)
        col.addWidget(omb_card)

        for title, items, store, live in [
                ('Bentuk rambut (ringkas, mm / %)', hairshape.GUI_SLIDERS, self.hair,
                 lambda: [v.set_sliders(self.slider_values()) for v in self.views()]),
                ('Bentuk kumis & jenggot 3D (mm)', hairshape.BEARD, self.hair,
                 lambda: [v.set_sliders(self.slider_values()) for v in self.views()])] + [
                (title, {f'{part}_{k}': v for k, v in self.COLOR_SLIDERS.items()}, self.tex,
                 (lambda p=part: color(mark_user=p in ('hair', 'scalp'))))
                for part, title in self.COLOR_PARTS.items()]:
            box = QGroupBox(title.replace('&', '&&'))
            form = QFormLayout(box)
            for key, (label, lo, hi) in items.items():
                s = QSlider(Qt.Horizontal, minimum=lo, maximum=hi, value=0)
                s.setMinimumWidth(120)
                val = QLabel('0')
                val.setFixedWidth(34)
                s.sliderPressed.connect(self._t3_push_undo)
                s.valueChanged.connect(lambda x, val=val: val.setText(f'{x:+d}' if x else '0'))
                s.valueChanged.connect(lambda _x, live=live: live())
                row = QHBoxLayout()
                row.addWidget(s)
                row.addWidget(val)
                row.addWidget(self._reset_btn(s, 0))
                form.addRow(label, row)
                store[key] = s
                if key.endswith('_dye_amount'):
                    dye = ColorValue('Pilih warna (cat rambut)')
                    dye.setValue(texproj.DEFAULTS[key[:-len('_amount')]])
                    dye.changed.connect(lambda live=live: live())
                    dye.changed.connect(lambda s=s: s.value() == 0 and s.setValue(100))
                    form.addRow('Warna pilihan', dye)
                    store[key[:-len('_amount')]] = dye
            col.addWidget(box)

        # Keep donor_moustache, donor_beard & hair_color_user registered cleanly in self.tex
        for key, label in (('donor_moustache', 'Pakai kumis 3D bawaan donor rambut'),
                           ('donor_beard', 'Pakai jenggot 3D bawaan donor rambut'),
                           ('hair_color_user', 'Warna rambut kustom')):
            cb = CheckValue(label)
            cb.setValue(texproj.DEFAULTS[key])
            cb.hide()
            self.tex[key] = cb

        reset = QPushButton('Reset Bentuk & Warna Rambut')
        reset.clicked.connect(self._reset_hair_controls)
        col.addWidget(reset)
        col.addStretch()
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(inner)
        return area

    def _reset_hair_controls(self):
        """Reset all hair shape + hair/scalp/beard/brow color sliders and restore auto Option B color lock."""
        self._syncing_hair_col = True
        try:
            for s in self.hair.values():
                s.setValue(0)
            for k in texproj.HAIR + texproj.OMBRE:
                if k in self.tex:
                    self.tex[k].setValue(texproj.DEFAULTS[k])
            if 'hair_color_user' in self.tex:
                self.tex['hair_color_user'].setValue(0)
            if 'hair_fade' in self.tex:
                self.tex['hair_fade'].setValue(texproj.DEFAULTS['hair_fade'])
        finally:
            self._syncing_hair_col = False
        if hasattr(self, 'hair_sync_ico'):
            icons.set_icon(self.hair_sync_ico, 'check_circle', role='ok', size=14)
        if hasattr(self, 'hair_sync_badge'):
            self.hair_sync_badge.setText(lang.T('Warna sinkron'))
            self.hair_sync_badge.setObjectName('statusOk')
            self.hair_sync_badge.style().unpolish(self.hair_sync_badge)
            self.hair_sync_badge.style().polish(self.hair_sync_badge)
        for v in self.views():
            v.set_color(self.tex_values())
            v.set_sliders(self.slider_values())
        self._hair_color_changed()

    def _reset_tex_controls(self):
        """Reset skin/projection/beard texture settings to defaults and refresh live views & badges."""
        for k, s in self.tex.items():
            if k not in texproj.HAIR + texproj.OMBRE + texproj.HAIR_GEN:
                s.setValue(texproj.DEFAULTS[k])
        if hasattr(self, 'beard_status_lbl'):
            self.beard_status_lbl.setText(lang.T('Auto dari foto'))
            self.beard_status_lbl.setObjectName('statusOk')
            self.beard_status_lbl.style().unpolish(self.beard_status_lbl)
            self.beard_status_lbl.style().polish(self.beard_status_lbl)
        for v in self.views():
            v.set_color(self.tex_values())
        self._hair_color_changed()

    def _sculpt_box(self):
        """Sculpt the 3D hair by hand (viewport.py brush): drag points in the 3D view of this tab."""
        box = QGroupBox('Sculpt 3D: kepala, rambut, kumis & jenggot (seperti Blender)')
        lay = QVBoxLayout(box)
        self.sculpt_btn = QPushButton('Mode sculpt', checkable=True)
        lay.addWidget(self.sculpt_btn)
        form = QFormLayout()
        row, self.sculpt_radius = self._val_slider(10, 250, 60, ' px')
        form.addRow('Ukuran kuas', row)
        row, self.sculpt_strength = self._val_slider(5, 100, 70, '%')
        form.addRow('Kekuatan', row)
        self.sculpt_mode = QComboBox()
        for label, key in (('Geser (Grab)', 'grab'), ('Tekan / tarik (Draw; Shift = masuk)', 'draw'),
                           ('Haluskan (Smooth)', 'smooth'), ('Kembungkan (Inflate; Shift = kempiskan)', 'inflate')):
            self.sculpt_mode.addItem(label, key)
        form.addRow('Kuas', self.sculpt_mode)
        self.sculpt_target = QComboBox()
        for label, key in (('Kepala (kulit wajah, leher, kulit kepala)', 'head'), ('Rambut', 'hair'),
                           ('Kumis & jenggot 3D', 'beard'), ('Rambut + kumis & jenggot', 'all')):
            self.sculpt_target.addItem(label, key)
        form.addRow('Sasaran', self.sculpt_target)
        self.sculpt_mirror = QCheckBox('Simetri kiri-kanan')
        self.sculpt_points = QCheckBox('Tampilkan titik')
        self.sculpt_points.setChecked(True)
        form.addRow(self.sculpt_mirror)
        form.addRow(self.sculpt_points)
        lay.addLayout(form)
        acts = QHBoxLayout()
        undo, redo = QPushButton('Undo'), QPushButton('Redo')
        icons.set_icon(undo, 'undo', role='default', size=14)
        icons.set_icon(redo, 'redo', role='default', size=14)
        reset, reset_all = QPushButton('Reset sasaran ini'), QPushButton('Reset semua sculpt')
        for b in (undo, redo, reset, reset_all):
            acts.addWidget(b)
        lay.addLayout(acts)
        hint = QLabel('Mode sculpt aktif: titik biru = yang bisa digerakkan, pink = yang kena kuas (oranye = sisi '
                      'simetri). Klik kiri + seret di 3D (paling kuat di tengah, memudar ke tepi; hanya lapisan '
                      'terdepan). Kepala: rambut, kumis & jenggot, bulu mata dan bola mata ikut bergeser bersama '
                      'kulit di bawahnya. Putar: Alt + seret atau klik tengah; geser tampilan: klik kanan; '
                      'Ctrl+Z = undo, Ctrl+Y = redo. Disimpan otomatis per ID; dipakai saat TERAPKAN / EXPORT.')
        hint.setWordWrap(True)
        hint.setObjectName('hint')
        lay.addWidget(hint)

        def brush(*_):
            on = self.sculpt_btn.isChecked()
            self.view.set_sculpt_brush({'radius': self.sculpt_radius.value(),
                                        'strength': self.sculpt_strength.value() / 100,
                                        'mode': self.sculpt_mode.currentData(), 'target': self.sculpt_target.currentData(),
                                        'mirror': self.sculpt_mirror.isChecked(),
                                        'points': self.sculpt_points.isChecked()} if on else None)
        self.sculpt_btn.toggled.connect(brush)
        self.sculpt_radius.valueChanged.connect(brush)
        self.sculpt_strength.valueChanged.connect(brush)
        self.sculpt_mode.currentIndexChanged.connect(brush)
        self.sculpt_target.currentIndexChanged.connect(brush)
        self.sculpt_mirror.toggled.connect(brush)
        self.sculpt_points.toggled.connect(brush)
        undo.clicked.connect(lambda: self.view.undo_sculpt())   # the 3D view is made after this panel
        redo.clicked.connect(lambda: self.view.redo_sculpt())
        reset.clicked.connect(lambda: self.view.clear_sculpt(self.sculpt_target.currentData()))
        reset_all.clicked.connect(lambda: self.view.clear_sculpt())
        return box

    def _sculpt_tab(self):
        area = QScrollArea(widgetResizable=True)
        inner = QWidget()
        col = QVBoxLayout(inner)
        col.addWidget(self._sculpt_box())
        col.addStretch()
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(inner)
        return area

    @staticmethod
    def _sculpt_file(pid, built=False):
        return WORK / f'{"sculptbuilt" if built else "sculpt"}_{pid}.npz'

    @staticmethod
    def _sculpt_load(f):
        import numpy as np
        if not f.exists():
            return {}
        with np.load(f) as z:
            return {k.replace('__', ':'): z[k] for k in z.files}

    def _toggle_before_after(self, on):
        """Toggle live Before/After split-screen wipe on Tab 03 3D Viewport."""
        if on and self.view.mode != 'free':
            self.view.set_compare('free')
        self.view.set_before_after(on, reset_split=True)
        self.statusBar().showMessage(
            lang.T('Belah layar Sebelum / Sesudah AKTIF — seret garis tengah ke kiri/kanan di viewport 3D.') if on
            else lang.T('Belah layar Sebelum / Sesudah dimatikan.')
        )

    def _t3_snapshot(self):
        return {
            'sliders': {k: s.value() for k, s in self.sliders.items()},
            'hair': {k: s.value() for k, s in getattr(self, 'hair', {}).items()},
            'tex': {k: s.value() for k, s in self.tex.items()},
            'sculpt': {k: v.copy() for k, v in self.view.sculpt.items()},
        }

    def _t3_push_undo(self):
        if getattr(self, '_t3_restoring', False):
            return
        self._t3_undo.append(self._t3_snapshot())
        self._t3_undo = self._t3_undo[-40:]
        self._t3_redo.clear()

    def _t3_apply_snap(self, snap):
        self._t3_restoring = True
        self._syncing_hair_col = True
        try:
            for k, v in snap.get('sliders', {}).items():
                if k in self.sliders:
                    self.sliders[k].blockSignals(True)
                    self.sliders[k].setValue(v)
                    self.sliders[k].blockSignals(False)
            for k, v in snap.get('hair', {}).items():
                if k in getattr(self, 'hair', {}):
                    self.hair[k].blockSignals(True)
                    self.hair[k].setValue(v)
                    self.hair[k].blockSignals(False)
            for k, v in snap.get('tex', {}).items():
                if k in self.tex:
                    self.tex[k].blockSignals(True)
                    self.tex[k].setValue(v)
                    self.tex[k].blockSignals(False)
            self.view.sculpt = {k: a.copy() for k, a in snap.get('sculpt', {}).items()}
            for v in self.views():
                if v is not self.view:
                    v.sculpt = {k: a.copy() for k, a in self.view.sculpt.items()}
                v.set_sliders(self.slider_values())
                v.set_color(self.tex_values())
        finally:
            self._syncing_hair_col = False
            self._t3_restoring = False
        self._hair_color_changed()

    def undo_tab3(self):
        """Unified Tab 03 Undo: reverts either the latest Sculpt stroke OR Slider/Color edit."""
        if self.view.sculpt_undo:
            self._t3_redo.append(self._t3_snapshot())
            self.view.undo_sculpt()
            return
        if not getattr(self, '_t3_undo', None):
            return
        self._t3_redo.append(self._t3_snapshot())
        self._t3_apply_snap(self._t3_undo.pop())
        self.statusBar().showMessage(lang.T('Undo Tab 03 diterapkan.'))

    def redo_tab3(self):
        """Unified Tab 03 Redo: reapplies the latest undone Sculpt stroke or Slider/Color edit."""
        if not getattr(self, '_t3_redo', None):
            if self.view.sculpt_redo:
                self.view.redo_sculpt()
            return
        self._t3_undo.append(self._t3_snapshot())
        self._t3_apply_snap(self._t3_redo.pop())
        self.statusBar().showMessage(lang.T('Redo Tab 03 diterapkan.'))

    def _export_blender_obj(self):
        """Export current built face_high + hair_high + textures to Wavefront .obj/.mtl for Blender."""
        pid = self.pid.text().strip()
        face_dir = WORK / pid
        if not pid or not (face_dir / '#Win' / 'face.fpk').exists():
            QMessageBox.warning(self, lang.T('Blender Bridge'), lang.T('Belum ada face untuk ID ini. Jalankan Generate dulu.'))
            return
        from export import safe_name
        default_dir = Path(self.out_root.text() or str(WORK))
        default_name = f"{safe_name(self.name.text() or pid)}_{pid}.obj"
        obj_path, _ = QFileDialog.getSaveFileName(
            self, lang.T('Export .obj ke Blender'), str(default_dir / default_name), 'Wavefront OBJ (*.obj)'
        )
        if not obj_path:
            return
        import objbridge
        overrides = {
            self.view.sculpt_key(p): p['cur']
            for p in getattr(self.view, 'parts', []) if 'cur' in p and p.get('fmdl') in ('face_high.fmdl', 'hair_high.fmdl')
        }
        try:
            res = objbridge.export_obj(face_dir, obj_path, mesh_overrides=overrides)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, lang.T('Blender Bridge'), str(e))
            return
        msg = lang.T('OBJ diekspor ({m} mesh, {v} vertex, {t} tekstur):').format(
            m=res['meshes'], v=res['verts'], t=res['textures']) + f"\n{res['obj']}"
        self.statusBar().showMessage(lang.T('Export .obj ke Blender selesai.'))
        self.log.appendPlainText(msg)
        QMessageBox.information(
            self, lang.T('Export .obj ke Blender'),
            msg + '\n\n' + lang.T('Tips Blender: aktifkan "Keep Vertex Order" saat Import & Export OBJ agar bisa diimpor balik ke Okarin.')
        )

    def _import_blender_obj(self):
        """Import Blender-sculpted .obj vertices back into face.fpk and refresh live 3D views."""
        pid = self.pid.text().strip()
        face_dir = WORK / pid
        if not pid or not (face_dir / '#Win' / 'face.fpk').exists():
            QMessageBox.warning(self, lang.T('Blender Bridge'), lang.T('Belum ada face untuk ID ini. Jalankan Generate dulu.'))
            return
        obj_path, _ = QFileDialog.getOpenFileName(
            self, lang.T('Import .obj dari Blender'), str(Path(self.out_root.text() or str(WORK))), 'Wavefront OBJ (*.obj)'
        )
        if not obj_path:
            return
        import objbridge
        try:
            res = objbridge.import_obj(obj_path, face_dir, out_root=WORK, player_id=pid)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, lang.T('Import .obj gagal'), str(e))
            return
        msg = lang.T('Import .obj selesai: {m} mesh diperbarui ({v} vertex, maks {mm} mm).').format(
            m=res['meshes_updated'], v=res['verts_moved'], mm=res['max_delta_mm'])
        self.log.appendPlainText(msg)
        self.statusBar().showMessage(msg)
        self.run([('Merender preview', ['portrait.py', face_dir, WORK / f'preview_{pid}.png', WORK / f'mini_{pid}.png'],
                   lambda _o: self._show_preview(pid, reload_3d=True))])

    def _sculpt_saved(self):
        """A sculpt stroke: offsets written for this ID (fit.post_hair bakes them) and shown in the other 3D views."""
        import numpy as np
        pid = self.pid.text()
        if not pid:
            return
        f = self._sculpt_file(pid)
        data = {k.replace(':', '__'): v for k, v in self.view.sculpt.items() if np.abs(v).max() > 1e-6}
        if data:
            np.savez_compressed(f, **data)
        elif f.exists():
            f.unlink()
        for v in self.views():
            if v is not self.view:
                v.sculpt = {k: a.copy() for k, a in self.view.sculpt.items()}
                v.set_sliders(self.slider_values())
        self.statusBar().showMessage(lang.T('Sculpt disimpan; klik TERAPKAN untuk memasukkannya ke file face.'))

    def built_tex_opts(self, pid):
        """Texture options the current build was made with (hair color is baked into strands)."""
        import numpy as np
        f = WORK / f'fitcache_{pid}.npz'
        if f.exists():
            z = np.load(f)
            if 'tex_opts' in z:
                return json.loads(str(z['tex_opts']))
        return {}

    @staticmethod
    def _reset_btn(slider, default):
        """Small vector reset button resetting one slider to its default."""
        b = QToolButton()
        icons.set_icon(b, 'reset_ccw', role='muted', size=13)
        b.setToolTip('Reset slider ini')
        b.setFixedSize(24, 24)
        b.clicked.connect(lambda: slider.setValue(default))
        return b

    def slider_values(self):
        out = {k: s.value() / 2 for k, s in self.sliders.items() if s.value()}
        out.update({k: s.value() for k, s in getattr(self, 'hair', {}).items() if s.value()})
        return out

    def tex_values(self):
        return {k: s.value() for k, s in self.tex.items()}

    def _tab_preview(self):
        """Tab 05 (Design 1 Studio Showcase): Framed 3-angle turnaround + arms/thighs + visual Miniface card."""
        from PySide6.QtWidgets import QButtonGroup, QRadioButton
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(12)

        # Left 9/12: Dual-Mode Hair Variant Picker (when both Non-Rakit & Rakit exist) + Head Turnaround + Body Preview
        views = QVBoxLayout()
        views.setSpacing(10)

        self.variant_card_prev = QFrame(objectName='studioCard')
        vpl = QVBoxLayout(self.variant_card_prev)
        vpl.setContentsMargins(10, 8, 10, 8)
        vpl.setSpacing(6)
        vp_hdr = QHBoxLayout()
        vp_hdr.setSpacing(6)
        vp_hdr.addWidget(QLabel('PILIH VERSI RAMBUT (AI HYBRID 3D)', objectName='sectionTag'))
        vp_hdr.addStretch()
        vp_hint = QLabel('Klik untuk mengganti instan di 3D, Editor & Export')
        vp_hint.setObjectName('hint')
        vp_hdr.addWidget(vp_hint)
        vpl.addLayout(vp_hdr)
        vp_row = QHBoxLayout()
        vp_row.setSpacing(8)
        self.var_prev_btns = {}
        self.var_prev_thumbs = {}
        self.var_prev_titles = {}
        self.var_prev_subs = {}
        for vtag, vtitle in (('nonrakit', 'Non-Rakit (Cepat)'), ('rakit', 'Rakit (AI Hybrid)')):
            btn = QPushButton(checkable=True, objectName='camBtn')
            btn.setMinimumHeight(70)
            btn.setStyleSheet(
                'QPushButton { text-align: left; padding: 6px 10px; border-radius: 8px; '
                'background: #141822; border: 1.5px solid #2b3346; }'
                'QPushButton:hover { border-color: #5b6d92; background: #1a2030; }'
                'QPushButton:checked { border: 2px solid #e63c9c; background: #1d1a2c; }'
            )
            bl = QHBoxLayout(btn)
            bl.setContentsMargins(6, 4, 8, 4)
            bl.setSpacing(10)
            th = QLabel()
            th.setFixedSize(56, 56)
            th.setAlignment(Qt.AlignCenter)
            th.setStyleSheet('background: #0f131c; border: 1px solid #282f40; border-radius: 6px;')
            bl.addWidget(th)
            txt_col = QVBoxLayout()
            txt_col.setSpacing(2)
            t_lbl = QLabel(vtitle)
            t_lbl.setStyleSheet('font-weight: 700; font-size: 12.5px; background: transparent; border: none;')
            s_lbl = QLabel('—')
            s_lbl.setObjectName('hint')
            s_lbl.setStyleSheet('font-size: 11px; background: transparent; border: none;')
            txt_col.addWidget(t_lbl)
            txt_col.addWidget(s_lbl)
            bl.addLayout(txt_col, 1)
            btn.clicked.connect(lambda _c=False, t=vtag: self._select_hair_variant(t))
            vp_row.addWidget(btn, 1)
            self.var_prev_btns[vtag] = btn
            self.var_prev_thumbs[vtag] = th
            self.var_prev_titles[vtag] = t_lbl
            self.var_prev_subs[vtag] = s_lbl
        vpl.addLayout(vp_row)
        self.variant_card_prev.hide()
        views.addWidget(self.variant_card_prev)

        head_card = QFrame(objectName='studioCard')
        hcl = QVBoxLayout(head_card)
        hcl.setContentsMargins(10, 8, 10, 10)
        hcl.setSpacing(6)
        hh = QHBoxLayout()
        hh.setSpacing(5)
        hh.addWidget(QLabel('TURNAROUND KEPALA (DEPAN · ¾ · SAMPING 90°)', objectName='sectionTag'))
        hh.addStretch()
        p_ico = QLabel()
        p_ico.setFixedSize(15, 15)
        icons.set_icon(p_ico, 'check_circle', role='ok', size=14)
        hh.addWidget(p_ico)
        self.preview_sync_pill = QLabel('Warna sinkron dengan Tab 03', objectName='statusOk')
        hh.addWidget(self.preview_sync_pill)
        self.btn_mirror_prev = QPushButton('↔ Mirror Rambut', objectName='camBtn')
        self.btn_mirror_prev.setToolTip('Balik arah belahan / sisiran rambut kiri ↔ kanan pada hasil saat ini')
        self.btn_mirror_prev.clicked.connect(lambda: self._mirror_hair_now())
        hh.addWidget(self.btn_mirror_prev)
        hcl.addLayout(hh)
        self.preview = FitLabel('Belum ada face. Jalankan Generate dulu.')
        self.preview.setMinimumHeight(280)
        hcl.addWidget(self.preview, 1)
        views.addWidget(head_card, 3)

        body_card = QFrame(objectName='studioCard')
        bcl = QVBoxLayout(body_card)
        bcl.setContentsMargins(10, 8, 10, 10)
        bcl.setSpacing(4)
        bcl.addWidget(QLabel('LENGAN & PAHA (SKIN MATCH & TATO)', objectName='sectionTag'))
        self.body_preview = FitLabel(lang.T('Tangan & kaki muncul di sini setelah Generate (perlu model lengan / '
                                            'paha di tab 07).'))
        self.body_preview.setMinimumHeight(145)
        bcl.addWidget(self.body_preview, 1)
        views.addWidget(body_card, 2)
        lay.addLayout(views, 9)

        # Right 3/12: Miniface Selector Card + Quick Export CTA
        right = QVBoxLayout()
        right.setSpacing(10)
        mcard = QFrame(objectName='studioCard')
        box = QVBoxLayout(mcard)
        box.setContentsMargins(12, 10, 12, 12)
        box.setSpacing(8)
        head = QLabel('MINIFACE (MENU GAME)', objectName='sectionTag')
        head.setStyleSheet('color: #e63c9c;')
        box.addWidget(head)
        self.mini_src = QButtonGroup(self)
        self.mini, self.mini_photo = QLabel(), QLabel('Belum ada.\nDibuat saat Generate.')
        for i, (lab, title) in enumerate(((self.mini, 'Render sistem (3D)'),
                                          (self.mini_photo, 'Potongan foto asli (latar dihapus)'))):
            lab.setFixedSize(180, 180)
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet('background: #141822; border: 1px solid #282f40; border-radius: 8px;')
            rb = QRadioButton(title)
            self.mini_src.addButton(rb, i)
            box.addWidget(rb)
            box.addWidget(lab, 0, Qt.AlignHCenter)
        self.mini_src.button(1 if self.s.get('mini_source') == 'photo' else 0).setChecked(True)
        self.mini_src.idToggled.connect(lambda i, on: on and self._save('mini_source', 'photo' if i else 'render'))
        note = QLabel('Pilihan ini dipakai saat EXPORT.')
        note.setObjectName('hint')
        box.addWidget(note)
        box.addStretch()
        right.addWidget(mcard, 1)

        btn_go_exp = QPushButton('EXPORT & PASANG KE GAME', objectName='primary')
        icons.set_icon(btn_go_exp, 'export', role='primary', size=16)
        btn_go_exp.setMinimumHeight(40)
        btn_go_exp.clicked.connect(lambda: self.tabs.setCurrentIndex(5))
        right.addWidget(btn_go_exp)
        lay.addLayout(right, 3)
        return w

    def _render_body_preview(self, pid):
        """Arms + hands and legs (the game's models, tab 07) with this build's arm / thigh texture and its
        tattoos, front and back, into tab 05. Without the models nothing is shown."""
        import numpy as np
        import body
        import portrait
        import texedit
        from PIL import Image as PImage
        out = WORK / f'bodyprev_{pid}.png'
        rows = []
        for part, variant in (('arm', None), ('thigh', 'thigh_middle.fmdl')):
            raw = WORK / f'{part}raw_{pid}.png'
            meshes = body.model_parts(self.lib.text(), part, variant)
            if not raw.exists() or not meshes:
                continue
            img = self._rgba(raw)
            layer = self.edit_layers.get(part) if self.edit_layers else None
            layer = texedit.flatten_stack(layer) if layer is not None else texedit.load_layer(texedit.hair_layer_path(WORK, pid, part), img)
            tex = texedit.composite(img, layer)
            # arms stand out sideways in the model: each arm turned to hang down, front view; legs front + back
            if part == 'arm':
                views = [(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float), lambda v: v[:, 0] < 0),
                         (np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float), lambda v: v[:, 0] > 0)]
            else:
                views = [(np.eye(3), None), (np.diag([-1.0, 1.0, -1.0]), None)]
            for rot, side in views:
                parts = []
                for v, uv, t in meshes:
                    keep = np.ones(len(t), bool) if side is None else side(v)[t].all(1)
                    if keep.any():
                        parts.append({'v': v @ rot.T, 'uv': uv, 't': t[keep], 'tex': tex, 'tex_name': part,
                                      'material': 'fox_skin_mat', 'opaque': True})
                if not parts:
                    continue
                used = np.vstack([p['v'][np.unique(p['t'])] for p in parts])
                c = (used.min(0) + used.max(0)) / 2
                sc = 640 * 0.92 / float(np.ptp(used[:, :2], axis=0).max())
                im, _ = portrait.render(parts, np.eye(3), size=640, frame=(np.array([c[0], c[1] + 320 / sc]), sc))
                rows.append(portrait.to_image(im, 320))
        if not rows:
            return
        sheet = PImage.new('RGB', (320 * len(rows), 320), (70, 72, 78))
        for i, im in enumerate(rows):
            sheet.paste(im, (320 * i, 0), im.getchannel('A'))
        sheet.save(out)
        self.body_preview.set_image(out)

    def _tab_install(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.out_root = self._path_row(lay, 'Folder hasil (export)', 'out_root')
        self.cpk_root = self._path_row(lay, 'Folder cpk Sider (berisi Asset\\…), mis. livecpk\\faces', 'cpk_root')
        self.do_install = QCheckBox('Install langsung ke game (face lama disimpan sebagai <ID>.bak)')
        self.do_install.setChecked(True)
        lay.addWidget(self.do_install)
        row = QHBoxLayout()
        self.btn_export = QPushButton('EXPORT', objectName='primary')
        self.btn_export.clicked.connect(self.export)
        self.btn_restore = QPushButton('Kembalikan backup')
        self.btn_restore.clicked.connect(self.restore)
        opn = QPushButton('Buka folder hasil')
        opn.clicked.connect(lambda: os.startfile(self.out_root.text()) if Path(self.out_root.text()).exists() else None)
        btn_mgr = QPushButton('Kelola Hasil / Work / Proyek…')
        btn_mgr.setToolTip('Lihat ukuran disk & hapus file lama di Proyek, Work, atau Hasil Export agar penyimpanan tidak penuh.')
        btn_mgr.clicked.connect(lambda: self.open_storage_manager(2))
        for b in (self.btn_export, self.btn_restore, opn, btn_mgr):
            row.addWidget(b)
        lay.addLayout(row)
        note = QLabel('Python, library, sumber base dan bahasa ada di tab 07 PENGATURAN.')
        note.setObjectName('hint')
        lay.addWidget(note)
        lay.addStretch()
        return w

    def _tab_settings(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        cfg = QGroupBox('Pengaturan')
        cl = QVBoxLayout(cfg)
        if FROZEN:  # the worker exe runs the pipeline
            self.py = QLineEdit(str(WORKER))
        else:
            self.py = self._path_row(cl, 'Python pipeline (venv dengan MediaPipe)', 'python', file=True)
        self.lib = self._path_row(cl, 'Folder library (index.jsonl, hair_index.jsonl)', 'library')
        self.lib.editingFinished.connect(lambda: self._refresh_skin_bundle_status())
        self.game_data = self._path_row(cl, 'Folder game atau Data-nya (opsional — ganti model 3D lengan & paha dari patch Sider)', 'game_data')
        fetch = QPushButton('Ambil model lengan && paha')  # && : a single & would be a shortcut underline
        fetch.setToolTip('Opsional: model 3D & template kulit bersih sudah aktif otomatis dari library\\skin. '
                         'Gunakan tombol ini hanya bila ingin memakai model custom dari patch Sider (sider.ini / Data CPK).')
        fetch.clicked.connect(self._fetch_body_models)
        cl.addWidget(fetch)
        self.skin_bundle_info = QLabel('')
        self.skin_bundle_info.setWordWrap(True)
        cl.addWidget(self.skin_bundle_info)
        self._refresh_skin_bundle_status()
        cl.addWidget(QLabel('Database pemain PES (Player.bin — opsional, sesuai patch)'))
        pb_row = QHBoxLayout()
        self.player_bin = QLineEdit(self.s.get('player_bin', ''))
        self.player_bin.setPlaceholderText('Kosong = isi Face ID manual di Tab 01 (atau pilih Player.bin patch Anda)')
        self.player_bin.editingFinished.connect(lambda: self._set_player_bin(self.player_bin.text()))
        pb_browse = QPushButton('…')
        pb_browse.setFixedWidth(40)
        pb_browse.clicked.connect(self._browse_player_bin)
        pb_clear = QPushButton('Bersihkan')
        pb_clear.setToolTip('Kosongkan Player.bin (kembali ke input Face ID manual saja).')
        pb_clear.clicked.connect(lambda: self._set_player_bin(''))
        pb_row.addWidget(self.player_bin, 1)
        pb_row.addWidget(pb_browse)
        pb_row.addWidget(pb_clear)
        cl.addLayout(pb_row)
        self.player_bin_info = QLabel('')
        self.player_bin_info.setObjectName('hint')
        self.player_bin_info.setWordWrap(True)
        cl.addWidget(self.player_bin_info)
        self._refresh_player_bin_status()
        cl.addWidget(QLabel('Tema warna aksen'))
        self.theme_box = QComboBox()
        for code, (tname, *_rest) in THEMES.items():
            self.theme_box.addItem(tname, code)
        self.theme_box.setCurrentIndex(max(0, self.theme_box.findData(self.s.get('theme', 'cobalt'))))
        self.theme_box.currentIndexChanged.connect(lambda _i: self._apply_theme(self.theme_box.currentData()))
        cl.addWidget(self.theme_box)
        cl.addWidget(QLabel('Bahasa / Language'))
        self.lang_box = QComboBox()
        for code, name in lang.NAMES.items():
            self.lang_box.addItem(name, code)
        self.lang_box.setCurrentIndex(max(0, self.lang_box.findData(self.s.get('lang', 'id'))))
        self.lang_box.currentIndexChanged.connect(self._set_lang)
        cl.addWidget(self.lang_box)
        cl.addWidget(QLabel('Akselerasi AI (GPU / CPU)'))
        self.gpu_box = QComboBox()
        self.gpu_box.addItem('Otomatis (GPU DirectML jika tersedia — direkomendasikan)', 'auto')
        self.gpu_box.addItem('CPU saja (kompatibilitas maksimal)', 'cpu')
        self.gpu_box.setToolTip(
            'Mempercepat model AI ONNX (Depth Anything V2, PES-HairNet, dll.) di GPU NVIDIA/AMD/Intel lewat DirectML. '
            'Otomatis mundur ke CPU bila GPU atau DirectML tidak tersedia.'
        )
        self.gpu_box.setCurrentIndex(max(0, self.gpu_box.findData(self.s.get('gpu_mode', 'auto'))))
        self.gpu_box.currentIndexChanged.connect(self._set_gpu_mode)
        cl.addWidget(self.gpu_box)
        self.gpu_info = QLabel('')
        self.gpu_info.setWordWrap(True)
        cl.addWidget(self.gpu_info)
        self._refresh_gpu_status()
        btn_stor = QPushButton('Manajemen Penyimpanan (Proyek / Work / Hasil)…')
        btn_stor.setToolTip('Cek penggunaan ruang disk folder proyek\\, work\\, dan HASIL\\; bersihkan cache sementara atau hapus proyek/export lama.')
        btn_stor.clicked.connect(lambda: self.open_storage_manager(0))
        cl.addWidget(btn_stor)
        lay.addWidget(cfg)
        lay.addWidget(self._sources_box())
        lay.addStretch()
        area = QScrollArea(widgetResizable=True)
        area.setWidget(w)
        return area

    def open_storage_manager(self, start_tab=0):
        """Open Storage & Workspace Manager dialog (Proyek, Work, Hasil Export)."""
        if self._is_busy_proc():
            QMessageBox.warning(self, lang.T('Manajemen Penyimpanan'),
                                lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        import storage_mgr
        out_dir = Path(self.out_root.text().strip() or str(APP / 'HASIL'))
        dlg = storage_mgr.StorageManagerDialog(
            PROJECTS, WORK, out_dir, active_pid=self.pid.text().strip(), parent=self,
        )
        if 0 <= int(start_tab) < dlg.tabs.count():
            dlg.tabs.setCurrentIndex(int(start_tab))
        if dlg.exec() and dlg.chosen_project:
            self.open_project(dlg.chosen_project)

    def _fetch_body_models(self):
        """Copy the game's arm / hand / thigh models into the library (read only from the game)."""
        import body
        if not self.game_data.text() or not self.lib.text():
            QMessageBox.warning(self, 'Model lengan & paha', 'Isi folder Data game dan folder library dulu.')
            return
        self.statusBar().showMessage('Membaca data game…')
        QApplication.processEvents()
        try:
            n, src = body.fetch_models(self.game_data.text(), self.lib.text())
        except (ValueError, OSError) as e:
            QMessageBox.warning(
                self, lang.T('Model lengan & paha'),
                f"{lang.T('Model tidak bisa diambil:')} {e}\n\n"
                + lang.T('Pastikan memilih folder game atau folder Data (mis. eFootball PES 2021\\Data). '
                         'Bila data game terenkripsi, preview perkiraan tetap dipakai.'),
            )
            return
        self.statusBar().showMessage(f'{n} model lengan / tangan / paha disalin ke library.')
        if src:
            QMessageBox.information(self, lang.T('Model lengan & paha'), lang.T(
                'Model diambil dari patch Sider (yang digambar game):') + '\n' + str(src))
        else:
            QMessageBox.warning(self, lang.T('Model lengan & paha'), lang.T(
                'Tidak ada patch Sider (sider.ini / common_package.fpk) di folder ini: model diambil dari CPK Data '
                'bawaan. Bila game memakai patch model, kaki di tab 04 bisa berbeda dari di game (mis. mirror).'))
        if self.edit_target in self.BODY:
            self._show_edit(self.edit_target)
        self._refresh_skin_bundle_status()

    def _refresh_skin_bundle_status(self):
        """Show active status of bundled library/skin templates & 3D body models in Tab 07."""
        if not hasattr(self, 'skin_bundle_info'):
            return
        import body
        lib_txt = self.lib.text() if hasattr(self, 'lib') else ''
        dirs = body._bundled_skin_dirs(lib_txt)
        tpls = body._bundled_skin_templates(lib_txt)
        n_arm, n_th = len(tpls.get('arm', [])), len(tpls.get('thigh', []))
        has_3d = bool(body.model_parts(lib_txt, 'arm')) and bool(body.model_parts(lib_txt, 'thigh'))
        sider_dir = (Path(lib_txt) / body.MODEL_DIR) if lib_txt else None
        sider_n = len(list(sider_dir.glob('*.fmdl'))) if (sider_dir and sider_dir.is_dir()) else 0
        if dirs and (n_arm or n_th) and has_3d:
            self.skin_bundle_info.setObjectName('statusOk')
            if sider_n > 0:
                msg = (f"✓ {lang.T('Library kulit bawaan aktif')} ({dirs[0].name}: {n_arm} arm, {n_th} thigh) · "
                       f"{lang.T('Model 3D memakai override patch Sider')} ({sider_n} .fmdl).")
            else:
                msg = (f"✓ {lang.T('Library kulit & model 3D lengan/paha aktif otomatis dari')} {dirs[0]} "
                       f"({n_arm} arm, {n_th} thigh + 6 model 3D). "
                       f"{lang.T('Folder game & tombol Ambil bersifat opsional.')}")
        elif has_3d:
            self.skin_bundle_info.setObjectName('statusOk')
            msg = f"✓ {lang.T('Model 3D lengan & paha aktif')} ({sider_n} .fmdl)."
        else:
            self.skin_bundle_info.setObjectName('hint')
            msg = lang.T('Library kulit bawaan belum ditemukan — isi folder game lalu klik Ambil, atau tambahkan folder library\\skin.')
        self.skin_bundle_info.setText(msg)
        self.skin_bundle_info.style().unpolish(self.skin_bundle_info)
        self.skin_bundle_info.style().polish(self.skin_bundle_info)

    def _gpu_mode(self):
        if hasattr(self, 'gpu_box'):
            return self.gpu_box.currentData() or 'auto'
        return self.s.get('gpu_mode', 'auto') or 'auto'

    def _set_gpu_mode(self):
        mode = self._gpu_mode()
        self._save('gpu_mode', mode)
        self._refresh_gpu_status()
        if self._worker is not None and not self._worker.is_running():
            self._worker.shutdown()
        if getattr(self, '_batch', None) is not None and not self._batch._active_rows():
            self._batch.shutdown_workers()

    def _refresh_gpu_status(self):
        if not hasattr(self, 'gpu_info'):
            return
        import ai_device
        mode = self._gpu_mode()
        gpu = ai_device.primary_gpu()
        py_txt = self.py.text() if hasattr(self, 'py') else ''
        has_dml = ai_device.worker_has_dml(worker_py=py_txt, frozen=FROZEN, exe_dir=APP)
        g_label = (f"{gpu['name']} ({gpu['vram_gb']:.0f} GB)" if (gpu and gpu.get('vram_gb', 0) >= 0.5)
                   else (gpu['name'] if gpu else ''))
        if mode == 'cpu':
            self.gpu_info.setObjectName('hint')
            extra = f" ({lang.T('GPU terdeteksi')}: {g_label})" if g_label else ''
            msg = f"{lang.T('Mode CPU aktif (GPU dimatikan manual).')}{extra}"
        elif has_dml and g_label:
            self.gpu_info.setObjectName('statusOk')
            msg = f"✓ {lang.T('Akselerasi GPU DirectML aktif')}: {g_label} · {lang.T('otomatis fallback ke CPU bila perlu.')}"
        elif has_dml:
            self.gpu_info.setObjectName('statusOk')
            msg = f"✓ {lang.T('DirectML siap dipakai (otomatis fallback ke CPU bila perlu).')}"
        else:
            self.gpu_info.setObjectName('hint')
            extra = f" {lang.T('GPU terdeteksi')}: {g_label}." if g_label else ''
            msg = f"{lang.T('DirectML belum terpasang di worker — berjalan di CPU.')}{extra}"
        self.gpu_info.setText(msg)
        self.gpu_info.style().unpolish(self.gpu_info)
        self.gpu_info.style().polish(self.gpu_info)

    # ---- optional PES Player.bin ID lookup ---------------------------------------------
    def _browse_player_bin(self):
        p = QFileDialog.getOpenFileName(
            self, lang.T('Pilih file Player.bin / daftar pemain'), self.player_bin.text(),
            'PES Player.bin (*.bin);;Daftar pemain (*.bin *.csv *.xlsx *.txt);;Semua (*.*)',
        )[0]
        if p:
            self._set_player_bin(p)

    def _set_player_bin(self, path):
        path = (path or '').strip()
        self.player_bin.setText(path)
        self._save('player_bin', path)
        self._refresh_player_bin_status()

    def _load_player_db(self, silent=True):
        import roster
        p = (self.player_bin.text() if hasattr(self, 'player_bin') else self.s.get('player_bin', '')).strip()
        if not p:
            return None
        if not Path(p).is_file():
            if not silent:
                QMessageBox.warning(self, 'Player.bin', lang.T('File Player.bin tidak ditemukan:') + f'\n{p}')
            return None
        try:
            return roster.read(p)
        except Exception as e:  # noqa: BLE001
            if not silent:
                QMessageBox.warning(self, 'Player.bin', lang.T('Daftar tidak bisa dibaca:') + f'\n{e}')
            return None

    def _refresh_player_bin_status(self):
        if not hasattr(self, 'player_bin_info'):
            return
        p = self.player_bin.text().strip()
        if not p:
            self.player_bin_info.setText(lang.T('Kosong = isi Nama & Face ID secara manual di Tab 01.'))
            return
        if not Path(p).is_file():
            self.player_bin_info.setText(lang.T('File Player.bin tidak ditemukan — cek kembali path di atas.'))
            return
        try:
            import roster
            n = len(roster.read(p))
            self.player_bin_info.setText(lang.T('{n} pemain siap dicari dari Player.bin (bisa ganti kapan saja sesuai patch).').format(n=f'{n:,}'))
        except Exception as e:  # noqa: BLE001
            self.player_bin_info.setText(lang.T('Player.bin tidak bisa dibaca:') + f' {e}')

    def pick_player_dialog(self, initial_query='', parent=None):
        """Reusable instant searchable Player.bin dialog shared by Tab 01 and Batch Generate.
        Returns {'id', 'name', 'shirt'} or None if cancelled."""
        from PySide6.QtWidgets import QAbstractItemView, QDialog, QHeaderView, QTableWidget, QTableWidgetItem
        import roster
        owner = parent or self
        players = self._load_player_db(silent=False)
        if players is None:
            if not self.player_bin.text().strip():
                if QMessageBox.question(
                        owner, lang.T('Pilih Player.bin'),
                        lang.T('File Player.bin belum diatur di Tab 07 Pengaturan.\n'
                               'Mau pilih file Player.bin patch Anda sekarang?')) == QMessageBox.Yes:
                    self._browse_player_bin()
                    players = self._load_player_db(silent=False)
            if players is None:
                return None
        dlg = QDialog(owner)
        dlg.setWindowTitle(lang.T('Cari Player ID dari Player.bin'))
        dlg.resize(620, 480)
        lay = QVBoxLayout(dlg)
        top = QHBoxLayout()
        q_edit = QLineEdit()
        q_edit.setPlaceholderText(lang.T('Ketik nama pemain, nama punggung, atau Face ID…'))
        cnt = QLabel(lang.T('{n} pemain').format(n=f'{len(players):,}'))
        cnt.setObjectName('hint')
        chg = QPushButton(lang.T('Ganti file…'))
        icons.set_icon(chg, 'folder_open', role='default', size=14)
        top.addWidget(q_edit, 1)
        top.addWidget(cnt)
        top.addWidget(chg)
        lay.addLayout(top)
        tbl = QTableWidget(0, 3)
        tbl.setHorizontalHeaderLabels([lang.T('Face ID'), lang.T('Nama pemain'), lang.T('Nama punggung')])
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.verticalHeader().hide()
        lay.addWidget(tbl, 1)
        foot = QHBoxLayout()
        foot.addStretch()
        btn_cancel = QPushButton(lang.T('Batal'))
        btn_pick = QPushButton(lang.T('Pilih Pemain'), objectName='primary')
        btn_cancel.clicked.connect(dlg.reject)
        foot.addWidget(btn_cancel)
        foot.addWidget(btn_pick)
        lay.addLayout(foot)

        state = {'players': players, 'rows': [], 'picked': None}

        def fill():
            res = roster.search(state['players'], q_edit.text(), limit=150)
            state['rows'] = res
            tbl.setRowCount(len(res))
            for i, pl in enumerate(res):
                tbl.setItem(i, 0, QTableWidgetItem(pl['id']))
                tbl.setItem(i, 1, QTableWidgetItem(pl['name']))
                tbl.setItem(i, 2, QTableWidgetItem(pl.get('shirt', '')))
            if res:
                tbl.selectRow(0)
            btn_pick.setEnabled(bool(res))

        def pick_selected():
            r = tbl.currentRow()
            if 0 <= r < len(state['rows']):
                state['picked'] = state['rows'][r]
                dlg.accept()

        def change_file():
            self._browse_player_bin()
            new_p = self._load_player_db(silent=False)
            if new_p is not None:
                state['players'] = new_p
                cnt.setText(lang.T('{n} pemain').format(n=f'{len(new_p):,}'))
                fill()

        q_edit.textChanged.connect(lambda _t: fill())
        tbl.cellDoubleClicked.connect(lambda _r, _c: pick_selected())
        btn_pick.clicked.connect(pick_selected)
        chg.clicked.connect(change_file)
        seed = (initial_query or '').strip()
        if seed and not seed.lower().startswith(('front', 'depan', 'img', 'photo', 'foto', 'media')):
            q_edit.setText(seed)
        else:
            fill()
        q_edit.setFocus()
        q_edit.selectAll()
        dlg.exec()
        return state['picked']

    def _open_player_bin_picker(self):
        seed = self.name.text().strip() or (Path(self.photo).stem if self.photo else '')
        pl = self.pick_player_dialog(initial_query=seed, parent=self)
        if pl:
            self.name.setText(pl['name'])
            self.pid.setText(pl['id'])
            self.statusBar().showMessage(lang.T('Pemain dipilih dari Player.bin:') + f" {pl['name']} ({pl['id']})")

    def _try_autofill_from_player_bin(self, paths):
        if not paths or self.pid.text().strip():
            return
        players = self._load_player_db(silent=True)
        if not players:
            return
        import roster
        for p in paths:
            pl = roster.best_match_one(players, p)
            if pl:
                if not self.name.text().strip():
                    self.name.setText(pl['name'])
                self.pid.setText(pl['id'])
                self.statusBar().showMessage(lang.T('ID otomatis dari Player.bin:') + f" {pl['name']} ({pl['id']})")
                return

    # ---- base sources -----------------------------------------------------------------
    def _sources_box(self):
        """Folders the bases are read from (library.sources.json): tick = used, order = priority
        when an ID exists in several; new folders need "Bangun / perbarui library" once."""
        from PySide6.QtWidgets import QListWidget
        box = QGroupBox('Sumber base (face yang dipakai sebagai dasar)')
        col = QVBoxLayout(box)
        hint = QLabel('Centang folder yang dipakai. Urutan atas = prioritas bila ID sama ada di beberapa folder. '
                      'Boleh folder face\\real atau folder cpk (berisi Asset\\…). '
                      'Folder baru harus diindeks sekali lewat "Bangun / perbarui library".')
        hint.setObjectName('hint')
        hint.setWordWrap(True)
        col.addWidget(hint)
        self.src_list = QListWidget()
        self.src_list.setMinimumHeight(90)
        self.src_list.setMaximumHeight(260)
        self.src_list.itemChanged.connect(lambda *_: self._save_sources())
        col.addWidget(self.src_list)
        row = QHBoxLayout()
        b_add = QPushButton('Tambah folder…')
        icons.set_icon(b_add, 'folder_open', role='default', size=14)
        b_add.clicked.connect(self._add_source)
        b_rm = QPushButton('Hapus')
        icons.set_icon(b_rm, 'trash', role='default', size=14)
        b_rm.clicked.connect(self._remove_source)
        b_up = QPushButton('')
        icons.set_icon(b_up, 'chevron_up', role='default', size=14)
        b_up.setToolTip('Naikkan prioritas')
        b_up.setFixedWidth(34)
        b_up.clicked.connect(lambda: self._move_source(-1))
        b_dn = QPushButton('')
        icons.set_icon(b_dn, 'chevron_down', role='default', size=14)
        b_dn.setToolTip('Turunkan prioritas')
        b_dn.setFixedWidth(34)
        b_dn.clicked.connect(lambda: self._move_source(1))
        for b in (b_add, b_rm, b_up, b_dn):
            row.addWidget(b)
        row.addStretch()
        self.btn_index = QPushButton('Bangun / perbarui library')
        icons.set_icon(self.btn_index, 'refresh', role='default', size=14)
        self.btn_index.clicked.connect(self.build_library)
        row.addWidget(self.btn_index)
        col.addLayout(row)
        self.lib.editingFinished.connect(self._load_sources)
        self._load_sources()
        return box

    def _load_sources(self):
        import library
        from PySide6.QtWidgets import QListWidgetItem
        counts = {}
        for r in library.load(self.lib.text(), everything=True) if Path(self.lib.text()).exists() else []:
            k = library.norm(Path(r['path']).parent)
            counts[k] = counts.get(k, 0) + 1
        self.src_list.blockSignals(True)
        self.src_list.clear()
        for src in library.sources(self.lib.text()):
            n = counts.get(library.norm(library.face_root(src['path'])), 0)
            item = QListWidgetItem(lang.T(f"{src['path']}    ({n} base terindeks)" if n else
                                          f"{src['path']}    (belum diindeks)"))
            item.setData(Qt.UserRole, src['path'])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if src.get('enabled', True) else Qt.Unchecked)
            self.src_list.addItem(item)
        self.src_list.blockSignals(False)

    def _save_sources(self):
        import library
        library.save_sources(self.lib.text(), [
            {'path': self.src_list.item(i).data(Qt.UserRole),
             'enabled': self.src_list.item(i).checkState() == Qt.Checked}
            for i in range(self.src_list.count())])

    def _add_source(self):
        import library
        d = QFileDialog.getExistingDirectory(self, 'Folder sumber base (face\\real atau folder cpk)',
                                             self.cpk_root.text())
        if not d:
            return
        root = library.face_root(d)
        if not any((x / '#Win' / 'face.fpk').exists() for x in root.iterdir() if x.is_dir() and x.name.isdigit()):
            QMessageBox.warning(self, 'Sumber base', f'Tidak ada folder face (<ID>\\#Win\\face.fpk) di\n{root}')
            return
        if any(library.norm(library.face_root(self.src_list.item(i).data(Qt.UserRole))) == library.norm(root)
               for i in range(self.src_list.count())):
            return
        self._save_sources()
        library.save_sources(self.lib.text(), library.sources(self.lib.text()) + [{'path': str(root), 'enabled': True}])
        self._load_sources()
        if QMessageBox.question(self, 'Sumber base', 'Folder ditambahkan. Indeks sekarang? '
                                '(bisa lama untuk ribuan face; bisa dilanjutkan bila terputus)') == QMessageBox.Yes:
            self.build_library()

    def _remove_source(self):
        row = self.src_list.currentRow()
        if row >= 0:
            self.src_list.takeItem(row)
            self._save_sources()  # its index records stay, so adding it back needs no re-index

    def _move_source(self, step):
        row = self.src_list.currentRow()
        if 0 <= row + step < self.src_list.count() and row >= 0:
            item = self.src_list.takeItem(row)
            self.src_list.insertItem(row + step, item)
            self.src_list.setCurrentRow(row + step)
            self._save_sources()

    def build_library(self):
        """Index new folders of the enabled sources (resumable), then hair silhouettes and UV flags."""
        self._save_sources()
        lib = self.lib.text()
        srcs = [self.src_list.item(i).data(Qt.UserRole) for i in range(self.src_list.count())
                if self.src_list.item(i).checkState() == Qt.Checked]
        if not srcs:
            QMessageBox.warning(self, 'Library', 'Centang minimal satu sumber base.')
            return
        steps = [(f'Mengindeks base: {src}', ['library.py', 'index', src, lib], None) for src in srcs]
        steps += [('Mengindeks siluet rambut', ['hairmatch.py', 'index', lib], None),
                  ('Menandai base template UV', ['hairmatch.py', 'flag', lib],
                   lambda _o: self._load_sources()),
                  # after the flags: categories are made for template-UV donors only
                  ('Mengelompokkan donor rambut & jenggot', ['donorstyle.py', 'build', lib], None),
                  # combined single-pass visual reader (visible hair colour + look mask, ~5x faster than 2 passes)
                  ('Membaca warna & tampilan rambut donor', ['hairmatch.py', 'visual', lib], None),
                  ('Mengindeks jenggot 3D', ['beard3d.py', 'index', lib], None),
                  ('Membuat preset jenggot', ['beard.py', 'presets', lib], None)]
        self.run(steps)

    def _set_lang(self):
        self._save('lang', self.lang_box.currentData())
        # unsaved texture edits would be lost by a restart: then it applies on the next start
        if not self._edits_dirty() and QMessageBox.question(
                self, 'Bahasa / Language', 'Bahasa diganti. Mulai ulang aplikasi sekarang?') == QMessageBox.Yes:
            QProcess.startDetached(sys.executable, sys.argv)
            self.close()

    def _path_row(self, parent, label, key, file=False):
        parent.addWidget(QLabel(label))
        row = QHBoxLayout()
        edit = QLineEdit(self.s.get(key, ''))
        edit.editingFinished.connect(lambda: self._save(key, edit.text()))
        btn = QPushButton('…')
        btn.setFixedWidth(40)

        def browse():
            p = (QFileDialog.getOpenFileName(self, label, edit.text())[0] if file
                 else QFileDialog.getExistingDirectory(self, label, edit.text()))
            if p:
                edit.setText(p)
                self._save(key, p)
        btn.clicked.connect(browse)
        row.addWidget(edit)
        row.addWidget(btn)
        parent.addLayout(row)
        return edit

    def _save(self, key, value):
        self.s[key] = value
        SETTINGS.write_text(json.dumps(self.s, indent=2), encoding='utf-8')
        if key == 'library':
            self._refresh_skin_bundle_status()
        elif key == 'python':
            self._refresh_gpu_status()

    # ---- photo ------------------------------------------------------------------------
    def pick_photo(self):
        paths = QFileDialog.getOpenFileNames(self, 'Tambah foto', '', 'Foto (*.jpg *.jpeg *.png *.webp)')[0]
        if paths:
            self.add_photos(paths)

    def photos(self):
        return [self.photo_list.item(i).data(Qt.UserRole) for i in range(self.photo_list.count())]

    WARN = Qt.UserRole + 3      # photo quality warnings (silhouette.quality), for the main photo
    WARN_TEXT = {'noface': 'tidak ada wajah orang di foto (gambar / desain?)',
                 'small': 'wajah terlalu kecil / resolusi rendah', 'blur': 'foto buram',
                 'light': 'cahaya tidak rata (satu sisi gelap)', 'turned': 'kepala tidak menghadap lurus'}
    KIND = Qt.UserRole + 1      # what the pipeline saw in the photo ('depan', '¾ kiri', ...)
    OFF_FRONT = Qt.UserRole + 2  # how far from looking straight at the camera (0 = frontal)
    SIDEPTS = Qt.UserRole + 4   # side photo: the 3 points the user clicked (sidepoints.py), or None

    def mark_side_points(self):
        row = self.photo_list.currentRow()
        if row < 0:
            self.statusBar().showMessage(lang.T('Pilih dulu foto samping di daftar.'))
            return
        item = self.photo_list.item(row)
        import sidepoints
        dlg = sidepoints.SidePointsDialog(item.data(Qt.UserRole), self, item.data(self.SIDEPTS))
        if dlg.exec():
            item.setData(self.SIDEPTS, dlg.points)
            self._sync_photos()

    def side_points(self):
        """{photo path: 3 clicked [x, y]} for the extra photos that have them."""
        out = {}
        for i in range(1, self.photo_list.count()):
            pts = self.photo_list.item(i).data(self.SIDEPTS)
            if pts:
                out[self.photo_list.item(i).data(Qt.UserRole)] = pts
        return out

    @staticmethod
    def _photo_item(p):
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QListWidgetItem
        item = QListWidgetItem(QIcon(QPixmap(p).scaled(72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation)), '')
        item.setData(Qt.UserRole, p)
        return item

    def add_photos(self, paths):
        """Add photos, then let the pipeline split contact sheets, label each photo and pick the
        most frontal one as the main photo (fit.py prep)."""
        have = set(self.photos())
        new = [p for p in dict.fromkeys(paths) if p not in have]
        for p in new:
            self.photo_list.addItem(self._photo_item(p))
        self._sync_photos()
        self.photo_list.setCurrentRow(self.photo_list.count() - 1)
        if new:
            self._try_autofill_from_player_bin(new)
            step = ('Membaca foto', ['fit.py', 'prep', WORK / 'photos', *new], self._prepped)
            if self.queue or self._is_busy_proc():
                self.queue.append(step)
            else:
                self.run([step])

    def _prepped(self, out):
        line = next((l for l in out.splitlines() if l.startswith('PREP_JSON')), None)
        if not line:
            return
        rows = json.loads(line[len('PREP_JSON '):])
        names = {'front': 'depan', 'back': 'belakang (diabaikan)'}
        for src in dict.fromkeys(r['source'] for r in rows):
            group = [r for r in rows if r['source'] == src]
            paths = self.photos()
            if src not in paths:
                continue  # removed while it was being read
            at = paths.index(src)
            if [r['path'] for r in group] != [src]:  # a contact sheet: one entry per head
                self.photo_list.takeItem(at)
                for k, r in enumerate(group):
                    self.photo_list.insertItem(at + k, self._photo_item(r['path']))
            for r in group:
                item = self.photo_list.item(self.photos().index(r['path']))
                side = 'kiri' if r['side'] < 0 else 'kanan'
                item.setData(self.KIND, names.get(r['kind']) or
                             (f'¾ {side}' if r['kind'] == 'turned' else f'samping {side}'))
                item.setData(self.OFF_FRONT, r['off_front'])
                item.setData(self.WARN, r.get('warn') or [])
        if not self._main_manual:  # the photo looking most straight at the camera leads
            cands = [(self.photo_list.item(i).data(self.OFF_FRONT), i) for i in range(self.photo_list.count())
                     if self.photo_list.item(i).data(self.OFF_FRONT) is not None]
            if cands and min(cands)[1] != 0:
                self.photo_list.insertItem(0, self.photo_list.takeItem(min(cands)[1]))
        self._sync_photos()
        self.photo_list.setCurrentRow(0)

    def set_photo(self, path):
        """Make `path` the main photo (adding it if needed)."""
        self.add_photos([path])
        row = self.photos().index(path)
        self.photo_list.insertItem(0, self.photo_list.takeItem(row))
        self._sync_photos()
        self.photo_list.setCurrentRow(0)

    def make_main_photo(self):
        row = self.photo_list.currentRow()
        if row > 0:
            self._main_manual = True
            self.set_photo(self.photos()[row])

    def remove_photo(self):
        row = self.photo_list.currentRow()
        if row >= 0:
            self.photo_list.takeItem(row)
            self._sync_photos()

    def _sync_photos(self):
        paths = self.photos()
        self.photo = paths[0] if paths else None
        self.extra_photos = paths[1:]
        for i in range(self.photo_list.count()):
            item = self.photo_list.item(i)
            name = Path(item.data(Qt.UserRole)).name
            if item.data(self.KIND):
                name = f'{item.data(self.KIND)} · {name}'
            if item.data(self.SIDEPTS):
                name = f'{name} · titik ✔'
            warn = (item.data(self.WARN) or []) if i == 0 else []
            item.setText((f'★ utama · {name}' if i == 0 else f'tambahan · {name}') + (' · ⚠' if warn else ''))
            item.setToolTip('\n'.join(['⚠ ' + lang.T(self.WARN_TEXT[w]) for w in warn] +
                                       ([lang.T('Foto depan terbaik: menghadap lurus, cahaya rata, tajam, wajah besar '
                                                '(mis. foto profil resmi / studio).')] if warn else [])))
        # the name follows the main photo until the user types their own
        if self.photo and (not self.name.text() or self.name.text() == getattr(self, '_auto_name', None)):
            self._auto_name = Path(self.photo).stem
            self.name.setText(self._auto_name)
        if not paths:
            self._main_manual = False
            self.drop.src = None
            self.drop.setPixmap(QPixmap())
        if hasattr(self, 'photo_stage_badge'):
            cur = self.photo_list.currentRow()
            it = self.photo_list.item(cur) if 0 <= cur < self.photo_list.count() else (self.photo_list.item(0) if paths else None)
            self.photo_stage_badge.setText(it.text() if it is not None else lang.T('Belum ada foto utama'))
        warn = (self.photo_list.item(0).data(self.WARN) or []) if paths else []
        self.statusBar().showMessage((f'{len(paths)} foto · utama: {Path(self.photo).name}' +
                                      (' · ⚠ ' + ', '.join(lang.T(self.WARN_TEXT[w]) for w in warn) if warn else ''))
                                     if paths else 'Belum ada foto.')
        if hasattr(self, 'side_player_name'):
            self._sync_player_badge()

    def _ready(self):
        if not self.photo:
            QMessageBox.warning(self, 'Foto', 'Tambahkan foto depan dulu (tab Foto).')
            return False
        if not self.pid.text():
            QMessageBox.warning(self, 'ID', 'Isi Face ID / Player ID dulu (tab Foto).')
            return False
        return True

    # ---- subprocess queue -------------------------------------------------------------
    def _is_busy_proc(self):
        return bool((self.proc and self.proc.state() != QProcess.NotRunning)
                    or (self._worker and self._worker.is_running()))

    def _get_worker(self):
        if self._worker is None:
            self._worker = PersistentWorker(self, lambda: self.py.text(), gpu_getter=self._gpu_mode)
        return self._worker

    def run(self, steps):
        """steps: [(label, [script, args...], on_done(output) or None)], run one after another."""
        self.queue = list(steps)
        self._busy(True)
        self._next()

    def _next(self):
        if not self.queue:
            self._busy(False)
            return
        label, args, on_done = self.queue.pop(0)
        self.statusBar().showMessage(label + '…')
        self.log.appendPlainText(f'── {label}')
        self.out = []
        stem = Path(str(args[0])).stem if args else ''
        if stem in PERSISTENT_SCRIPTS:
            self._get_worker().submit(args, self._read_line, lambda code: self._done(code, label, on_done))
            return
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(APP))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert('OKARIN_GPU', str(self._gpu_mode()))
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(lambda code, _s: self._done(code, label, on_done))
        if FROZEN:
            self.proc.start(str(WORKER), ['--run'] + [str(a) for a in args])
        else:
            self.proc.start(self.py.text(), [str(a) for a in args])

    def _read_line(self, line):
        self.out.append(line)
        if not NOISE.search(line) and not line.startswith('RANK_JSON'):
            self.log.appendPlainText(line)

    def _read(self):
        for line in bytes(self.proc.readAllStandardOutput()).decode('utf-8', 'replace').splitlines():
            self._read_line(line)

    def _done(self, code, label, on_done):
        if code != 0:
            self.queue = []
            self._busy(False)
            self._toggle_log(True)
            self.statusBar().showMessage(f'{label} gagal (lihat log).')
            if any('no face found' in line for line in self.out):  # the commonest one: say what to do
                QMessageBox.critical(self, 'Gagal', lang.T(
                    'Wajah tidak ditemukan di foto utama. Pakai foto wajah dari depan yang jelas dan terang, tanpa '
                    'kacamata hitam / masker; foto yang dipotong di sekitar kepala paling aman.'))
            else:
                QMessageBox.critical(self, 'Gagal', f'{label} gagal. Detail ada di log bawah.')
            return
        if on_done:
            on_done('\n'.join(self.out))
        self._next()

    def _busy(self, busy):
        for b in (self.btn_auto, self.btn_regen, self.btn_next, self.btn_export, self.btn_restore, self.btn_apply,
                  self.btn_save_edit, self.btn_index):
            b.setEnabled(not busy)
        if not busy:
            self.statusBar().showMessage('Selesai.')

    # ---- actions ----------------------------------------------------------------------
    def auto(self):
        if not self._ready():
            return
        if not (Path(self.lib.text()) / 'index.jsonl').exists():
            QMessageBox.warning(self, 'Library', 'Library base masih kosong. Buka tab 07 PENGATURAN, tambahkan folder '
                                'face (mis. livecpk\\faces), lalu klik "Bangun / perbarui library".')
            self.tabs.setCurrentIndex(self.tabs.count() - 1)
            return
        # a fresh automatic run starts a new face: texture edits of the previous one don't apply
        for f in [WORK / f'texedit_{self.pid.text()}.npz'] + list(WORK.glob(f'texedit_{self.pid.text()}_*.npz')):
            f.unlink(missing_ok=True)
        self.canvas.layer, self.edit_layers, self.edit_dirty = None, {}, set()
        self._built = self._pending_built = None
        (WORK / f'prehair_{self.pid.text()}.pkl').unlink(missing_ok=True)
        # ... nor its shape / hair sliders and colours (they leaked into every next face: hair_y, hair_contrast);
        # the projection settings (shading, base colour, beard handling) are the user's preferences and stay
        self._syncing_hair_col = True
        try:
            for s in list(self.sliders.values()) + list(getattr(self, 'hair', {}).values()):
                s.setValue(0)
            for k in ('brightness', 'contrast', 'saturation', 'warmth', 'aging', 'eye_color', 'eye_amount', 'eye_bright',
                      'show_beard_2d', 'show_moustache_2d', 'show_beard_3d', 'show_moustache_3d',
                      'hair_color_user', 'hair_fade') + texproj.HAIR:
                if k in self.tex:
                    self.tex[k].setValue(texproj.DEFAULTS[k])
        finally:
            self._syncing_hair_col = False
        self.run([('Memilih base & rambut dari library',
                   ['fit.py', 'rank', self.photo, self.pid.text(), self.lib.text()] + self._hair_hint(), self._ranked)])

    def _ranked(self, out):
        line = next(l for l in out.splitlines() if l.startswith('RANK_JSON'))
        self.ranks = json.loads(line[len('RANK_JSON '):])
        if not self.ranks['bases']:  # fit.py would get 'None' as the base folder
            QMessageBox.warning(self, 'Library', lang.T('Tidak ada base yang bisa dipakai di library. Buka tab 07 '
                                                        'PENGATURAN lalu klik "Bangun / perbarui library".'))
            return
        self.base_box.clear()
        for i, b in enumerate(self.ranks['bases'], 1):
            self.base_box.addItem(f"#{i}  base {b['id']}  ·  bentuk {b['shape_score']}  ·  kulit {b['skin_dist']}"
                                  + (lang.T('  ·  ⚠ dahi menonjol (bisa tampak di atas rambut tipis)') if b.get('horn') else ''),
                                  b['path'])
        self.hair_box.clear()
        self.hair_box.addItem('Bawaan base (tidak dipindah)', '')
        for i, h in enumerate(self.ranks['hairs'], 1):
            self.hair_box.addItem(f"#{i}  rambut {h['id']}  ·  siluet {h['iou']}  ·  warna {h['color_dist']}", h['path'])
            self.hair_box.setItemData(i, h.get('recolor') or {}, RECOLOR_ROLE)
        ai_auto = self.hair_ai.isEnabled() and bool(self.hair_ai.value())   # AI hair: the AI's own pick first
        self.hair_box.setCurrentIndex(1 if self.ranks['hairs'] and not ai_auto else 0)
        self._sync_hair_mode()
        self.hair_hint.setVisible(self.ranks.get('hair_read') == 'unsure' and not self.hair_type.currentData())
        self._fill_hair_strip()
        self.beard_box.setCurrentIndex(0)  # a new face: the moustache / beard from its hair again
        for i in range(self.beard_box.count() - 1, 0, -1):
            self.beard_box.removeItem(i)
        # 3D moustache / beard bases most like the photo's beard (beard3d.rank); the first one is used
        for i, bd in enumerate(self.ranks.get('beards') or [], 1):
            self.beard_box.addItem(f"#{i}  jenggot {bd['id']}  ·  kecocokan {bd['score']}", bd['path'])
            self.beard_box.setItemData(i, True, BEARD_AUTO_ROLE)
        if self.beard_box.count() > 1:
            self.beard_box.setCurrentIndex(1)
        self._fill_beard_strip()
        self.queue[:0] = self._generate_steps()

    def _selected_hair(self):
        """Hair donor path for fit.py; with AI hair, the first item ('') is 'auto' (the AI picks the topology)."""
        h = self.hair_box.currentData() or ''
        if not h and hasattr(self, 'hair_ai') and self.hair_ai.isEnabled() and self.hair_ai.value():
            h = 'auto'
        return h

    def _hair_hint(self):
        """The hair type and length chosen by hand, for every fit.py step: the saved Mode 2 pick is keyed on both."""
        kind, length = self.hair_type.currentData(), self.hair_len.currentData()
        return (['--hairtype', kind] if kind else []) + (['--hairlen', length] if length else [])

    def _generate_steps(self):
        pid = self.pid.text()
        key = self._face_key()
        if key == getattr(self, '_built', None) and (WORK / f'prehair_{pid}.pkl').exists():
            return self._hair_steps(pid)
        self._pending_built = key
        args = ['fit.py', self.base_box.currentData(), self.photo, WORK, pid, self.lib.text()]
        hint = self._hair_hint()
        h = self._selected_hair()
        if h:
            args.append(h)
        if self.beard_box.currentData() and self.beard_box.isEnabled():
            auto = 'auto:' if self.beard_box.currentData(BEARD_AUTO_ROLE) else ''
            args += ['--beard', auto + self.beard_box.currentData()]
        for p in self.extra_photos:  # 3/4 / side views: depth + side texture
            args += ['--extra', p]
        if self.side_points():   # side photos with clicked points: their camera, and their profile shapes the face
            pfile = WORK / f'sidepts_{pid}.json'
            pfile.write_text(json.dumps(self.side_points()), encoding='utf-8')
            args += ['--sidepts', pfile]
        if self.slider_values():
            sfile = WORK / f'sliders_{pid}.json'
            sfile.write_text(json.dumps(self.slider_values()), encoding='utf-8')
            args += ['--sliders', sfile]
        if self.tex_values() != texproj.DEFAULTS:
            tfile = WORK / f'tex_{pid}.json'
            tfile.write_text(json.dumps(self.tex_values()), encoding='utf-8')
            args += ['--tex', tfile]
        lfile = WORK / f'texedit_{pid}.npz'
        self._save_layers(pid)  # keep texture edits on regenerate (hair ones: post_hair reads them)
        if lfile.exists():
            args += ['--texedit', lfile]
        face = WORK / pid
        return [('Membuat face', args + hint, None),
                ('Merender preview', ['portrait.py', face, WORK / f'preview_{pid}.png', WORK / f'mini_{pid}.png',
                                      '--photo', self.photo, WORK / f'miniphoto_{pid}.png'],
                 lambda _o: self._show_preview(pid))]

    def _hair_steps(self, pid):
        """Only the hair step, on the face of the last full generate (same base, photo, shape and texture
        settings): another donor and its colour, the hair sliders, then the preview."""
        args = ['fit.py', 'hair', WORK, pid, self._selected_hair(), self.lib.text()]
        args += self._hair_hint()   # also the strands of the hair grown from the photo (hairgen.material)
        if self.slider_values():
            sfile = WORK / f'sliders_{pid}.json'
            sfile.write_text(json.dumps(self.slider_values()), encoding='utf-8')
            args += ['--sliders', sfile]
        tfile = WORK / f'tex_{pid}.json'
        tfile.write_text(json.dumps(self.tex_values()), encoding='utf-8')
        args += ['--tex', tfile]
        lfile = WORK / f'texedit_{pid}.npz'
        self._save_layers(pid)
        if lfile.exists():
            args += ['--texedit', lfile]
        face = WORK / pid
        return [('Mengganti rambut', args, None),
                ('Merender preview', ['portrait.py', face, WORK / f'preview_{pid}.png', WORK / f'mini_{pid}.png',
                                      '--photo', self.photo, WORK / f'miniphoto_{pid}.png'],
                 lambda _o: self._show_preview(pid))]

    def _rakit_steps(self, pid, cap_dir, side_dir, mode='twoblock'):
        """Manual 2-part hair assembly (fit.py rakit) on top of the current generated face, then preview."""
        args = ['fit.py', 'rakit', WORK, pid, cap_dir, side_dir, mode, self.lib.text()]
        args += self._hair_hint()
        if self.slider_values():
            sfile = WORK / f'sliders_{pid}.json'
            sfile.write_text(json.dumps(self.slider_values()), encoding='utf-8')
            args += ['--sliders', sfile]
        tfile = WORK / f'tex_{pid}.json'
        tfile.write_text(json.dumps(self.tex_values()), encoding='utf-8')
        args += ['--tex', tfile]
        lfile = WORK / f'texedit_{pid}.npz'
        self._save_layers(pid)
        if lfile.exists():
            args += ['--texedit', lfile]
        face = WORK / pid
        return [('Merakit rambut manual', args, None),
                ('Merender preview', ['portrait.py', face, WORK / f'preview_{pid}.png', WORK / f'mini_{pid}.png',
                                      '--photo', self.photo, WORK / f'miniphoto_{pid}.png'],
                 lambda _o: self._show_preview(pid))]

    def _mirror_steps(self, pid, mode='toggle'):
        """Fast manual horizontal mirror (fit.py mirror) of the active hair without full regenerate."""
        args = ['fit.py', 'mirror', WORK, pid, str(mode), self.lib.text()]
        args += self._hair_hint()
        if self.slider_values():
            sfile = WORK / f'sliders_{pid}.json'
            sfile.write_text(json.dumps(self.slider_values()), encoding='utf-8')
            args += ['--sliders', sfile]
        tfile = WORK / f'tex_{pid}.json'
        tfile.write_text(json.dumps(self.tex_values()), encoding='utf-8')
        args += ['--tex', tfile]
        lfile = WORK / f'texedit_{pid}.npz'
        self._save_layers(pid)
        if lfile.exists():
            args += ['--texedit', lfile]

        def _on_mirrored(lines):
            for ln in lines or ():
                if ln.startswith('HAIR_MIRROR_STATE '):
                    st_val = 2 if ln.split()[-1] == '1' else 1
                    if hasattr(self, 'hair_mirror_box'):
                        self.hair_mirror_box.blockSignals(True)
                        self.hair_mirror_box.setValue(st_val)
                        self.hair_mirror_box.blockSignals(False)

        face = WORK / pid
        return [('Membalik arah rambut (Mirror)', args, _on_mirrored),
                ('Merender preview', ['portrait.py', face, WORK / f'preview_{pid}.png', WORK / f'mini_{pid}.png',
                                      '--photo', self.photo, WORK / f'miniphoto_{pid}.png'],
                 lambda _o: self._show_preview(pid))]

    def _mirror_hair_now(self):
        """1-click instant manual horizontal flip (Kiri <-> Kanan) of the active built hair."""
        if self.queue or self._is_busy_proc():
            self.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        pid = self.pid.text().strip()
        if not pid or not (WORK / f'prehair_{pid}.pkl').exists():
            QMessageBox.information(
                self, lang.T('Mirror Rambut'),
                lang.T('Buat face terlebih dahulu (BUAT FACE OTOMATIS) sebelum membalik arah rambut.'),
            )
            return
        self.run(self._mirror_steps(pid, 'toggle'))

    def open_rakit_manual(self):
        """Tab 02 dialog: manually combine 2 Konami hair donors (Top/Fringe Cap + Sides/Back) onto current face."""
        if self.queue or self._is_busy_proc():
            self.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        pid = self.pid.text().strip()
        if not pid or not (WORK / f'prehair_{pid}.pkl').exists():
            QMessageBox.information(
                self, lang.T('Rakit Manual 2-Bagian'),
                lang.T('Buat face terlebih dahulu (BUAT FACE OTOMATIS) sebelum memakai Rakit Manual 2-Bagian.'),
            )
            return
        import hairmatch
        import library
        import picker
        from PySide6.QtWidgets import QDialog

        recs = [{'id': r['id'], 'path': r['path']} for r in library.load(self.lib.text())]
        ok = hairmatch.template_paths(self.lib.text())
        recs = [r for r in recs if ok is None or library.norm(r['path']) in ok]
        order = {i: n for n, i in enumerate(self.ranks.get('hair_order') or [])}
        sorted_recs = sorted(recs, key=lambda r: (order.get(r['id'], len(order)), r['id']))
        thumbs = Path(self.lib.text()) / 'thumbs'

        dlg = QDialog(self)
        dlg.setWindowTitle('Rakit Manual 2-Bagian')
        dlg.setMinimumWidth(460)
        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)
        intro = QLabel(
            'Pilih 2 donor rambut berbeda dari library untuk digabungkan ke face saat ini '
            '(warna diselaraskan otomatis ke donor Atas/Poni).'
        )
        intro.setWordWrap(True)
        intro.setObjectName('hint')
        lay.addWidget(intro)

        chosen = {'cap': self.hair_box.currentData() or '', 'side': ''}
        form = QFormLayout()
        form.setSpacing(8)
        lbls = {}
        go_btn = QPushButton('⚡  Rakit & Pasang', objectName='primary')

        def _sync_go():
            c, s = chosen['cap'], chosen['side']
            go_btn.setEnabled(bool(c and s and Path(c).name != Path(s).name))

        def _pick_slot(slot, title):
            p_dlg = picker.Picker(dlg, title, sorted_recs, thumbs, 'hair')
            if p_dlg.exec() and p_dlg.path:
                chosen[slot] = p_dlg.path
                lbls[slot].setText(f'ID {Path(p_dlg.path).name}')
                _sync_go()

        for slot, row_lbl, pick_title in (
            ('cap', 'Atas / Poni (Cap)', 'Pilih donor Atas / Poni (Cap)'),
            ('side', 'Samping / Belakang', 'Pilih donor Samping / Belakang'),
        ):
            r = QHBoxLayout()
            r.setSpacing(6)
            lb = QLabel(f'ID {Path(chosen[slot]).name}' if chosen[slot] else 'Belum dipilih')
            lbls[slot] = lb
            btn = QPushButton('Pilih…')
            btn.setFixedWidth(82)
            btn.clicked.connect(lambda _c=False, sl=slot, tt=pick_title: _pick_slot(sl, tt))
            r.addWidget(lb, 1)
            r.addWidget(btn)
            form.addRow(row_lbl, r)

        mode_box = QComboBox()
        mode_box.addItem('Two-Block / Fade (atas penuh + samping & tengkuk)', 'twoblock')
        mode_box.addItem('Mullet / Panjang (poni atas + samping & ekor)', 'mullet')
        form.addRow('Pola sambungan', mode_box)
        lay.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton('Batal')
        cancel_btn.clicked.connect(dlg.reject)
        go_btn.clicked.connect(dlg.accept)
        btns.addWidget(cancel_btn)
        btns.addWidget(go_btn)
        lay.addLayout(btns)
        _sync_go()
        lang.translate(dlg)
        if dlg.exec() == QDialog.Accepted:
            if Path(chosen['cap']).name == Path(chosen['side']).name:
                QMessageBox.warning(
                    self, lang.T('Rakit Manual 2-Bagian'),
                    lang.T('Donor Atas/Poni dan Samping/Belakang sama — pilih dua donor berbeda untuk merakit.'),
                )
                return
            self.run(self._rakit_steps(pid, chosen['cap'], chosen['side'], mode_box.currentData()))

    def open_batch(self):
        import batch
        if getattr(self, '_batch', None) is None:
            self._batch = batch.BatchDialog(self)
        self._batch.show()
        self._batch.raise_()
        self._batch.activateWindow()
        if hasattr(self._batch, 'refresh_selected_preview'):
            self._batch.refresh_selected_preview()

    def generate(self):
        if not self._ready() or self.base_box.count() == 0:
            return
        self.run(self._generate_steps())

    def next_base(self):
        if self.base_box.count() == 0:
            return self.auto()
        self.base_box.setCurrentIndex((self.base_box.currentIndex() + 1) % self.base_box.count())
        self.generate()

    def _sync_from_fitcache(self, pid, sync_colors=True):
        """Sync Option B / pipeline auto-computed hair colors & detected 2D/3D beard states from fitcache_<id>.npz
        back into GUI controls so Tab 03 Viewport, Tab 04 Canvas, and Tab 05 Preview ALWAYS match 100%."""
        import numpy as np
        cache = WORK / f'fitcache_{pid}.npz'
        if not cache.exists():
            return
        try:
            with np.load(cache) as fc:
                built_tex = json.loads(str(fc['tex_opts'])) if 'tex_opts' in fc else {}
                hb2 = bool(int(fc['has_painted_beard'])) if 'has_painted_beard' in fc else False
                hm2 = bool(int(fc['has_painted_moustache'])) if 'has_painted_moustache' in fc else False
                hb3 = bool(int(fc['has_3d_beard'])) if 'has_3d_beard' in fc else False
                hm3 = bool(int(fc['has_3d_moustache'])) if 'has_3d_moustache' in fc else False
        except (OSError, ValueError, KeyError):
            return
        # 1. Sync hair / scalp / beard3d colors baked by Option B or auto-recolor back into Tab 03 color widgets!
        if sync_colors:
            self._syncing_hair_col = True
            try:
                for k in texproj.HAIR + texproj.OMBRE + ('hair_color_user',):
                    if k in self.tex and k in built_tex:
                        w = self.tex[k]
                        w.blockSignals(True)
                        w.setValue(int(built_tex[k]))
                        w.blockSignals(False)
            finally:
                self._syncing_hair_col = False
            if hasattr(self, 'hair_sync_ico'):
                icons.set_icon(self.hair_sync_ico, 'check_circle', role='ok', size=14)
            if hasattr(self, 'hair_sync_badge'):
                is_usr = bool(built_tex.get('hair_color_user', 0))
                self.hair_sync_badge.setText(lang.T('Warna kustom aktif' if is_usr else 'Warna sinkron'))
                self.hair_sync_badge.setObjectName('statusOk')
                self.hair_sync_badge.style().unpolish(self.hair_sync_badge)
                self.hair_sync_badge.style().polish(self.hair_sync_badge)
        # 2. Sync real detected 2D/3D beard & moustache states into Tab 03 Beard Card switches!
        if hasattr(self, 'beard_switches'):
            for k, val in (('show_beard_2d', hb2), ('show_moustache_2d', hm2),
                           ('show_beard_3d', hb3), ('show_moustache_3d', hm3)):
                if k in self.beard_switches:
                    self.beard_switches[k].set_detected(val)
            if hasattr(self, 'beard_status_lbl'):
                parts = []
                if hb2 or hb3:
                    parts.append(lang.T('Jenggot'))
                if hm2 or hm3:
                    parts.append(lang.T('Kumis'))
                txt = f"{lang.T('Aktif:')} {' & '.join(parts)}" if parts else lang.T('Tanpa jenggot')
                self.beard_status_lbl.setText(txt)
                self.beard_status_lbl.setObjectName('statusOk' if parts else 'playerPill')
                self.beard_status_lbl.style().unpolish(self.beard_status_lbl)
                self.beard_status_lbl.style().polish(self.beard_status_lbl)

    def _show_preview(self, pid, reload_3d=True):
        if getattr(self, '_pending_built', None) is not None:
            self._built, self._pending_built = self._pending_built, None
        skip_col = getattr(self, '_skip_color_sync', False)
        self._skip_color_sync = False
        cache = WORK / f'fitcache_{pid}.npz'
        if reload_3d and cache.exists():  # live 3D views of this build, shaped by the current sliders
            self._sync_from_fitcache(pid, sync_colors=not skip_col)
            for v in self.views():
                v.load(WORK / pid, cache, WORK / f'texraw_{pid}.png', WORK / f'hairraw_{pid}_')
                v.set_sliders(self.slider_values())
                v.set_sculpt(self._sculpt_load(self._sculpt_file(pid)), self._sculpt_load(self._sculpt_file(pid, True)))
                v.set_color(self.tex_values())
            self._load_editor(pid)
        self.preview.set_image(WORK / f'preview_{pid}.png')
        try:
            self._render_body_preview(pid)
        except Exception as e:  # a preview only: never break the build's display
            self.log.appendPlainText(f'body preview: {e}')
        self._eye_preview()
        self.mini.setPixmap(QPixmap(str(WORK / f'mini_{pid}.png')))
        photo_mini = WORK / f'miniphoto_{pid}.png'
        if photo_mini.exists():
            self.mini_photo.setPixmap(QPixmap(str(photo_mini)))
        else:
            self.mini_photo.setText('Wajah tidak\nterdeteksi di foto')
        if self.tabs.currentWidget() is self.gen_tab:  # stay where the user is shaping / editing
            self.tabs.setCurrentWidget(self.preview_tab)
        self._refresh_variant_picker(pid)
        # Auto-sync edits made via TERAPKAN (Tab 03) or SIMPAN EDITAN (Tab 04) back into active Batch session!
        self._sync_batch_edit_link(pid)

    def _refresh_variant_picker(self, pid):
        """Show/sync the Dual-Mode Non-Rakit vs Rakit variant cards in Tab 05 & Tab 03 when both exist."""
        if not hasattr(self, 'variant_card_prev'):
            return
        mpath = WORK / f'variants_{pid}.json'
        if not pid or not mpath.exists():
            self.variant_card_prev.hide()
            if hasattr(self, 'variant_card_edit'):
                self.variant_card_edit.hide()
            return
        try:
            meta = json.loads(mpath.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            self.variant_card_prev.hide()
            if hasattr(self, 'variant_card_edit'):
                self.variant_card_edit.hide()
            return
        variants = meta.get('variants') or {}
        if not ({'nonrakit', 'rakit'} <= set(variants)):
            self.variant_card_prev.hide()
            if hasattr(self, 'variant_card_edit'):
                self.variant_card_edit.hide()
            return
        active = meta.get('active', 'rakit')
        self.variant_card_prev.show()
        if hasattr(self, 'variant_card_edit'):
            self.variant_card_edit.show()
        for tag, base_title in (('nonrakit', 'Non-Rakit (Cepat)'), ('rakit', 'Rakit (AI Hybrid)')):
            info = variants.get(tag) or {}
            is_act = (tag == active)
            lbl = info.get('label', '')
            sc = info.get('score')
            kind_txt = lang.T('Gabungan') if info.get('assembled') else lang.T('Donor')
            sub = f'{kind_txt} {lbl}' if lbl else ''
            if sc is not None:
                sub += f" · {lang.T('skor')} {float(sc):.3f}"
            if is_act:
                sub += f" · {lang.T('Aktif')}"
            self.var_prev_titles[tag].setText(lang.T(base_title))
            self.var_prev_subs[tag].setText(sub)
            btn = self.var_prev_btns[tag]
            btn.blockSignals(True)
            btn.setChecked(is_act)
            btn.blockSignals(False)
            th_path = WORK / f'_variants_{pid}' / tag / 'thumb.png'
            if not th_path.exists() and info.get('thumb'):
                th_path = Path(info['thumb'])
            if th_path.exists():
                px = QPixmap(str(th_path)).scaled(54, 54, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.var_prev_thumbs[tag].setPixmap(px)
            if hasattr(self, 'var_edit_btns') and tag in self.var_edit_btns:
                eb = self.var_edit_btns[tag]
                short_t = lang.T('Non-Rakit') if tag == 'nonrakit' else lang.T('Rakit (AI)')
                eb.setText(f'{short_t} ({lbl})' if lbl else short_t)
                eb.blockSignals(True)
                eb.setChecked(is_act)
                eb.blockSignals(False)

    def _select_hair_variant(self, tag):
        """Instantly switch the active face work files between saved Dual-Mode Non-Rakit and Rakit results."""
        pid = self.pid.text().strip()
        if not pid:
            return
        if self.queue or self._is_busy_proc():
            self._refresh_variant_picker(pid)
            self.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        mpath = WORK / f'variants_{pid}.json'
        if not mpath.exists():
            return
        try:
            cur = json.loads(mpath.read_text(encoding='utf-8')).get('active')
        except (OSError, ValueError):
            cur = None
        if cur == tag:
            self._refresh_variant_picker(pid)
            return
        res = _switch_work_variant(WORK, pid, tag)
        if not res:
            return
        cache = WORK / f'fitcache_{pid}.npz'
        if cache.exists():
            self._sync_from_fitcache(pid, sync_colors=True)
            for v in self.views():
                v.load(WORK / pid, cache, WORK / f'texraw_{pid}.png', WORK / f'hairraw_{pid}_')
                v.set_sliders(self.slider_values())
                v.set_sculpt(self._sculpt_load(self._sculpt_file(pid)), self._sculpt_load(self._sculpt_file(pid, True)))
                v.set_color(self.tex_values())
            self._load_editor(pid)
        self._refresh_variant_picker(pid)
        lbl = lang.T('Non-Rakit') if tag == 'nonrakit' else lang.T('Rakit (AI Hybrid)')
        self.statusBar().showMessage(f"{lang.T('Versi rambut aktif:') } {lbl}")
        face = WORK / pid
        pargs = ['portrait.py', face, WORK / f'preview_{pid}.png', WORK / f'mini_{pid}.png']
        if self.photo:
            pargs += ['--photo', self.photo, WORK / f'miniphoto_{pid}.png']
        self.run([('Merender preview', pargs, lambda _o: self._show_preview(pid, reload_3d=False))])

    def _sync_batch_edit_link(self, pid, saved_dir=None):
        link = getattr(self, '_batch_edit_link', None)
        if not link or getattr(self, '_syncing_batch_proj', False):
            return
        dlg, row_item, link_pid = link
        if str(pid) != str(link_pid):
            return
        self._syncing_batch_proj = True
        try:
            dst = saved_dir if saved_dir is not None else self.save_project(auto=True)
            if dst and dlg is not None:
                try:
                    dlg.on_studio_edited(row_item, dst)
                except RuntimeError:
                    self._batch_edit_link = None
        finally:
            self._syncing_batch_proj = False

    def export(self):
        pid = self.pid.text()
        if not (WORK / pid / '#Win' / 'face.fpk').exists():
            QMessageBox.warning(self, 'Export', 'Belum ada face untuk ID ini. Jalankan Generate dulu.')
            return
        args = ['export.py', WORK / pid, self.name.text() or pid, pid, self.out_root.text()]
        if self.do_install.isChecked():
            if not self.cpk_root.text():
                QMessageBox.warning(self, 'Install', 'Isi folder cpk Sider dulu.')
                return
            args += ['--install', self.cpk_root.text()]
        if self.mini_src.checkedId() == 1:
            photo_mini = WORK / f'miniphoto_{pid}.png'
            if not photo_mini.exists():
                QMessageBox.warning(self, 'Miniface', 'Potongan foto belum ada (Generate ulang dulu), '
                                    'atau pilih "Render sistem".')
                return
            args += ['--mini', photo_mini]
        if self._unapplied():  # tab 03 changes (hair / iris colour, sliders) not yet in the files: apply them first
            self.statusBar().showMessage(lang.T('Perubahan yang belum diterapkan dipakai dulu, lalu export.'))
            steps = self._generate_steps()
        else:
            steps = self._save_layer_steps() if self._edits_dirty() else []  # unsaved texture edits first
        self.run(steps + [('Export' + (' + install' if self.do_install.isChecked() else ''), args,
                           lambda _o: self.save_project(auto=True))])  # what went to the game can be reopened

    def _unapplied(self):
        """True when the sliders / texture settings now differ from the ones the current build was made with
        (they show live in 3D, but only TERAPKAN writes them: exporting used to install the old files)."""
        import numpy as np
        cache = WORK / f'fitcache_{self.pid.text()}.npz'
        if not cache.exists():
            return False
        try:
            fc = np.load(cache)
            built_sl = {k: v for k, v in json.loads(str(fc['sliders']) or '{}').items() if v}
            built_tex = {**texproj.DEFAULTS, **json.loads(str(fc['tex_opts']) or '{}')}
        except (OSError, ValueError, KeyError):
            return False
        now_sl = {k: v for k, v in self.slider_values().items() if v}
        # sculpt strokes after the build: shown live in 3D, written only by TERAPKAN (export left them out)
        sculpt = any(np.abs(self.view._own_delta(p)).max() > 1e-6 for p in getattr(self.view, 'parts', []))
        return now_sl != built_sl or {**texproj.DEFAULTS, **self.tex_values()} != built_tex or sculpt

    def restore(self):
        if not self.pid.text() or not self.cpk_root.text():
            QMessageBox.warning(self, 'Kembalikan', 'Isi ID dan folder cpk Sider dulu.')
            return
        if QMessageBox.question(self, 'Kembalikan backup',
                                f'Kembalikan face & miniface asli untuk ID {self.pid.text()}?') == QMessageBox.Yes:
            self.run([('Mengembalikan backup', ['export.py', '--restore', self.pid.text(), self.cpk_root.text()], None)])

    # ---- projects: a face saved to reopen and edit later --------------------------------------------------------
    @staticmethod
    def _work_files(pid, saved=False):
        return work_files(pid, saved)

    def save_project(self, auto=False):
        """The face of this ID into proyek/<name> (<id>)/: its work files, its photos and the GUI state (choices,
        sliders, colours). auto (after an export): no dialogs. -> the project folder or None."""
        import shutil
        from export import safe_name
        pid = self.pid.text()
        if not pid or not (WORK / pid / '#Win' / 'face.fpk').exists():
            if not auto:
                QMessageBox.warning(self, 'Simpan proyek', 'Belum ada face untuk ID ini. Jalankan Generate dulu.')
            return None
        self._save_layers(pid)  # texture edits not yet saved go along as layers
        photos = [(self.photo_list.item(i).data(Qt.UserRole), self.photo_list.item(i).data(self.KIND),
                   self.photo_list.item(i).data(self.OFF_FRONT), self.photo_list.item(i).data(self.SIDEPTS))
                  for i in range(self.photo_list.count())]
        boxes = {}
        for k, box in (('base', self.base_box), ('hair', self.hair_box), ('beard', self.beard_box)):
            boxes[k] = {'index': box.currentIndex(),
                        'items': [[box.itemText(i), box.itemData(i), box.itemData(i, RECOLOR_ROLE)] for i in range(box.count())]}
        state = {'version': VERSION, 'pid': pid, 'name': self.name.text(), 'ranks': self.ranks,
                 'boxes': boxes, 'hair_type': self.hair_type.currentData(), 'hair_len': self.hair_len.currentData(),
                 'sliders': {k: s.value() for k, s in self.sliders.items()},
                 'hair': {k: s.value() for k, s in getattr(self, 'hair', {}).items()}, 'tex': self.tex_values()}
        dst = write_project_files(pid, self.name.text(), photos, state)
        msg = lang.T('Proyek disimpan:') + f' {dst}'
        self.statusBar().showMessage(msg)
        self.log.appendPlainText(msg)
        if not auto:
            self._sync_batch_edit_link(pid, saved_dir=dst)
        return dst

    def open_project(self, folder=None, confirm=True, target_tab=None, from_batch=None):
        """Reopen a saved face: its work files back into work/, its photos, choices, sliders and colours in the
        GUI, the build shown in 3D / preview / texture editor, ready to edit, apply and export again."""
        import shutil
        import numpy as np
        if self._is_busy_proc():
            QMessageBox.warning(self, 'Buka proyek', 'Tunggu proses yang sedang berjalan selesai dulu.')
            return
        if folder is None:
            PROJECTS.mkdir(exist_ok=True)
            folder = QFileDialog.getExistingDirectory(self, 'Buka proyek face', str(PROJECTS))
            if not folder:
                return
        d = Path(folder)
        try:
            st = json.loads((d / PROJECT_FILE).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            QMessageBox.warning(self, 'Buka proyek', lang.T('Bukan folder proyek (tidak ada proyek.json):') + f'\n{d}')
            return
        pid = str(st.get('pid', ''))
        if not re.fullmatch(r'\d{1,10}', pid):  # it names files to delete in work: an ID, nothing else
            QMessageBox.warning(self, 'Buka proyek', lang.T('Bukan folder proyek (tidak ada proyek.json):') + f'\n{d}')
            return
        if confirm and self._work_files(pid) and QMessageBox.question(
                self, 'Buka proyek', lang.T('Hasil yang ada di work untuk ID ini akan diganti isi proyek. Lanjutkan?')
                + f'\nID {pid}') != QMessageBox.Yes:
            return
        for f in self._work_files(pid):
            shutil.rmtree(f) if f.is_dir() else f.unlink()
        import fnmatch
        mine = (pid, f'_variants_{pid}', f'*_{pid}.*', f'*_{pid}_*.*')   # only this ID's work files; never a pickle, in any case or depth

        def no_pickle(_dir, names):
            return [n for n in names if n.lower().endswith('.pkl')]
        for f in (d / 'work').iterdir():
            if no_pickle(None, [f.name]) or not any(fnmatch.fnmatch(f.name, m) for m in mine):
                continue
            if f.is_dir():
                shutil.copytree(f, WORK / f.name, ignore=no_pickle)
            else:
                shutil.copy2(f, WORK / f.name)

        self.photo_list.clear()
        for p in st['photos']:
            item = self._photo_item(str(d / 'foto' / Path(p['file']).name))
            item.setData(self.KIND, p.get('kind'))
            item.setData(self.OFF_FRONT, p.get('off_front'))
            pts = p.get('side_points')
            if (isinstance(pts, list) and len(pts) in (3, 4) and all(isinstance(q, list) and len(q) == 2 and
                                                                all(isinstance(c, (int, float)) for c in q) for q in pts)):
                item.setData(self.SIDEPTS, [[float(c) for c in q] for q in pts])
            self.photo_list.addItem(item)
        self._main_manual = True
        self.pid.setText(pid)
        self._sync_photos()
        self.name.setText(st.get('name') or pid)
        self.photo_list.setCurrentRow(0)
        # the build remembers its main photo (3D Bandingkan): the project's copy now
        cache = WORK / f'fitcache_{pid}.npz'
        if cache.exists() and self.photo:
            try:
                with np.load(cache, allow_pickle=False) as z:  # plain arrays only: no code from a project file
                    data = {k: z[k] for k in z.files}
                data['photo'] = np.array(self.photo)
                np.savez_compressed(cache, **data)
            except ValueError as e:
                self.log.appendPlainText(f'fitcache: {e}')

        self.ranks = st.get('ranks') or {'bases': [], 'hairs': []}
        for k, box in (('base', self.base_box), ('hair', self.hair_box), ('beard', self.beard_box)):
            b = st['boxes'][k]
            box.blockSignals(True)
            box.clear()
            for i, (text, data, recolor) in enumerate(b['items']):
                box.addItem(text, data)
                if recolor:
                    box.setItemData(i, recolor, RECOLOR_ROLE)
            box.setCurrentIndex(b['index'])
            box.blockSignals(False)
        self._base_changed()
        self._pick_preview('base')
        self._fill_hair_strip()
        self._fill_beard_strip()
        for box, key in ((self.hair_type, 'hair_type'), (self.hair_len, 'hair_len')):
            box.setCurrentIndex(max(0, box.findData(st.get(key) or '')))
        for group, src in ((self.sliders, st.get('sliders', {})), (getattr(self, 'hair', {}), st.get('hair', {}))):
            for k, s in group.items():
                s.setValue(int(src.get(k, 0)))
        self._syncing_hair_col = True
        try:
            for k, v in st.get('tex', {}).items():  # after the hair choice: its recolour must not override the saved colours
                if k in self.tex:
                    self.tex[k].setValue(v)
        finally:
            self._syncing_hair_col = False
        self._built = self._pending_built = None  # no prehair in a project: the next generate is a full one
        self._skip_color_sync = True
        self._batch_edit_link = None  # suppress auto-sync during initial load
        self._show_preview(pid)
        if target_tab is not None and 0 <= int(target_tab) < self.tabs.count():
            self.tabs.setCurrentIndex(int(target_tab))
        else:
            self.tabs.setCurrentWidget(self.preview_tab)
        if from_batch is not None:
            dlg, row_item = from_batch
            self._batch_edit_link = (dlg, row_item, pid)
            if hasattr(self, 'btn_back_batch'):
                self.btn_back_batch.show()
        else:
            if hasattr(self, 'btn_back_batch'):
                self.btn_back_batch.hide()
        msg = lang.T('Proyek dibuka:') + f' {d.name}'
        self.statusBar().showMessage(msg)
        self.log.appendPlainText(msg)

    def closeEvent(self, e):
        if getattr(self, '_worker', None) is not None:
            self._worker.shutdown()
        b = getattr(self, '_batch', None)
        if b is not None and hasattr(b, 'shutdown_workers'):
            b.shutdown_workers()
        super().closeEvent(e)


def install_error_report(win=None):
    """Any uncaught error in the GUI (a slot, a timer, a button): written to work/gui_errors.log, shown in the
    log panel and in a dialog, and the busy state cleared. The GUI runs without a console (pythonw / the exe),
    so an error used to vanish and a queued step simply never started (generate stuck, nothing said)."""
    import datetime
    import traceback

    def hook(kind, value, tb):
        text = ''.join(traceback.format_exception(kind, value, tb))
        try:
            with open(WORK / 'gui_errors.log', 'a', encoding='utf-8') as f:
                f.write(f'--- {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n{text}\n')
        except OSError:
            pass
        sys.__stderr__ and sys.__stderr__.write(text)
        if win is None:
            return
        try:
            win.log.appendPlainText(text)
            if getattr(win, 'queue', None):
                win.queue = []
            win._busy(False)
            QMessageBox.critical(win, lang.T('Kesalahan'), lang.T(
                'Terjadi kesalahan di aplikasi. Langkah yang sedang berjalan dihentikan; detail ada di log bawah '
                'dan di file gui_errors.log (folder work).') + f'\n\n{kind.__name__}: {value}')
        except Exception:  # the report itself must never raise
            pass
    sys.excepthook = hook
    return hook


def main():
    WORK.mkdir(exist_ok=True)
    if sys.platform == 'win32':
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('Okarin.FaceGenerator.1')
        except Exception:  # noqa: BLE001
            pass
    app = QApplication(sys.argv)
    ico = _app_icon()
    if not ico.isNull():
        app.setWindowIcon(ico)
    s = load_settings()
    app.setStyleSheet(build_style(s.get('theme', 'cobalt')))
    lang.install(s.get('lang', 'id'))
    install_error_report()           # errors while the window is being built: at least logged
    win = Main()
    install_error_report(win)
    lang.translate(win)
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
