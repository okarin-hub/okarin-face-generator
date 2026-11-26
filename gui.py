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
from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QIntValidator, QKeySequence, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget)
import hairshape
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
WORKER = APP / 'OkarinFaceGeneratorWorker.exe'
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
"""


STYLE = build_style('cobalt')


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

class ComboValue(QComboBox):
    """Combo box with the slider interface (value / setValue = item index) the option dicts use."""
    def value(self):
        return max(self.currentIndex(), 0)

    def setValue(self, v):
        self.setCurrentIndex(int(v))


class HairGenValue(QWidget):
    """AI hair-from-photo toggle (checkbox + mode & comb direction) with the option dict value/setValue (0-2) interface."""
    from PySide6.QtCore import Signal
    changed = Signal()

    def __init__(self):
        super().__init__()
        import hairgen
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.chk = QCheckBox('Generate rambut dengan AI (dari foto)')
        self.chk.setToolTip('Centang untuk membuat rambut 3D otomatis mengikuti siluet foto (tanpa memilih model donor). '
                            'Hapus centang untuk memakai model rambut donor dari library.')
        lay.addWidget(self.chk)
        self.opts = QWidget()
        row = QHBoxLayout(self.opts)
        row.setContentsMargins(20, 0, 0, 0)
        row.setSpacing(6)
        self.mode = QComboBox()
        for label in ('AI Adaptif (3D Sculpt + Hairline)', 'AI Generatif 3D (Sintesis Rambut Penuh)'):
            self.mode.addItem(label)
        self.mode.setToolTip('AI Adaptif: membentuk ulang siluet 3D donor (atas, samping, poni) & garis rambut dahi '
                             'mengikuti foto. AI Generatif 3D: membangun mesh rambut 3D multi-lapis penuh (cap + '
                             'helai dalam + helai luar) langsung mengikuti bentuk, tekstur, dan fade foto.')
        self.dir_box = ComboValue()
        for label in hairgen.DIRS:
            self.dir_box.addItem(label)
        self.dir_box.setToolTip('Arah sisiran rambut AI (otomatis membaca alur helai foto, atau pilih arah manual).')
        row.addWidget(QLabel('Mode'))
        row.addWidget(self.mode, 1)
        row.addWidget(QLabel('Arah sisiran'))
        row.addWidget(self.dir_box, 1)
        lay.addWidget(self.opts)
        self.opts.setVisible(False)
        self.chk.toggled.connect(self._on_change)
        self.mode.currentIndexChanged.connect(self._on_change)

    def _on_change(self, *_):
        self.opts.setVisible(self.chk.isChecked())
        self.dir_box.setEnabled(self.chk.isChecked())
        self.changed.emit()

    def value(self):
        return (self.mode.currentIndex() + 1) if self.chk.isChecked() else 0

    def setValue(self, v):
        v = int(v)
        self.chk.blockSignals(True)
        self.mode.blockSignals(True)
        self.chk.setChecked(v > 0)
        if v in (1, 2):
            self.mode.setCurrentIndex(v - 1)
        self.chk.blockSignals(False)
        self.mode.blockSignals(False)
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


def work_files(pid, saved=False):
    """Every work file of one face: its build folder and <kind>_<id>.* / <kind>_<id>_<part>.* files. saved: the
    ones a project keeps - not prehair_<id>.pkl (a pickle: a project from someone else could run code with it;
    without it the first hair change after opening is a full generate)."""
    files = set(WORK.glob(f'*_{pid}.*')) | set(WORK.glob(f'*_{pid}_*.*'))
    if saved:
        files = {f for f in files if f.suffix != '.pkl'}
    return ([WORK / pid] if (WORK / pid).is_dir() else []) + sorted(files)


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

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'Okarin Face Generator {VERSION} — foto ke face PES 2021')
        self.resize(1340, 840)
        self.s = load_settings()
        self.photo, self.extra_photos = None, []
        self._main_manual = False  # the user picked the main photo: don't auto-pick the most frontal one
        self.ranks = {'bases': [], 'hairs': []}
        self.tex = {}
        self.proc = None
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

        # Left navigation sidebar + top header bar + collapsible bottom log drawer
        root = QWidget()
        root_lay = QHBoxLayout(root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)
        root_lay.addWidget(self._build_sidebar())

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
        self.log_toggle_btn = QPushButton('▲ Tampilkan Log', objectName='logToggle')
        self.log_toggle_btn.clicked.connect(lambda: self._toggle_log())
        self.statusBar().addPermanentWidget(self.log_toggle_btn)

        self.tabs.currentChanged.connect(self._sync_nav)
        self.name.textChanged.connect(self._sync_player_badge)
        self.pid.textChanged.connect(self._sync_player_badge)
        self._sync_nav(0)
        self._sync_player_badge()
        self._apply_theme(self.s.get('theme', 'cobalt'), save=False)
        self.statusBar().showMessage('Siap. Tambahkan foto depan untuk memulai.')

    def _build_sidebar(self):
        from PySide6.QtWidgets import QButtonGroup
        side = QWidget(objectName='sidebar')
        side.setFixedWidth(226)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(10, 12, 10, 12)
        lay.setSpacing(4)

        brand = QHBoxLayout()
        brand.setContentsMargins(4, 0, 4, 8)
        badge = QLabel('O', objectName='brandBadge')
        badge.setFixedSize(26, 26)
        badge.setAlignment(Qt.AlignCenter)
        title = QLabel('OKARIN', objectName='brandName')
        ver = QLabel(VERSION, objectName='verPill')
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
        bar.setFixedHeight(48)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 6, 16, 6)
        lay.setSpacing(10)
        self.page_title = QLabel(self.NAV_ITEMS[0][1], objectName='pageTitle')
        lay.addWidget(self.page_title)
        lay.addStretch()
        self.player_pill = QLabel('●  Belum ada foto', objectName='playerPill')
        lay.addWidget(self.player_pill)
        btn_save = QPushButton('Simpan')
        btn_save.setToolTip('Simpan proyek face saat ini (Ctrl+S)')
        btn_save.clicked.connect(lambda: self.save_project())
        btn_exp = QPushButton('Export Face', objectName='primary')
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
        a_exp = QAction('Export & Pasang ke Game', self)
        a_exp.setShortcut(QKeySequence('Ctrl+E'))
        a_exp.triggered.connect(self.export)
        a_quit = QAction('Keluar', self)
        a_quit.triggered.connect(self.close)
        for act in (a_new, a_open, a_save):
            m_file.addAction(act)
        m_file.addSeparator()
        m_file.addAction(a_batch)
        m_file.addSeparator()
        m_file.addAction(a_exp)
        m_file.addAction(a_quit)

        m_edit = mb.addMenu('Edit')
        a_rshape = QAction('Reset Bentuk 3D', self)
        a_rshape.triggered.connect(lambda: [s.setValue(0) for s in self.sliders.values()])
        a_rtex = QAction('Reset Tekstur', self)
        a_rtex.triggered.connect(lambda: [s.setValue(texproj.DEFAULTS[k]) for k, s in self.tex.items()
                                          if k not in texproj.HAIR + texproj.HAIR_GEN])
        a_rhair = QAction('Reset Rambut', self)
        a_rhair.triggered.connect(lambda: [s.setValue(0) for _k, s in list(self.hair.items()) +
                                           [(k, self.tex[k]) for k in texproj.HAIR]])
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
            f'Okarin Face Generator {VERSION}\nFoto → Face PES 2021 (offline CPU, FLAME 2023 + Depth Anything V2).'))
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
        nm = self.name.text().strip() or 'Belum ada pemain'
        pid = self.pid.text().strip() or '—'
        n_ph = self.photo_list.count() if hasattr(self, 'photo_list') else 0
        self.side_player_name.setText(nm)
        self.side_player_meta.setText(f'ID {pid} · {n_ph} foto')
        self.player_pill.setText(f'●  {nm}  ·  ID {pid}' if self.photo else '●  Belum ada foto')

    def _toggle_log(self, show=None):
        vis = (not self.log.isVisible()) if show is None else bool(show)
        self.log.setVisible(vis)
        if vis:
            self._split.setSizes([660, 140])
        if hasattr(self, 'act_log'):
            self.act_log.setChecked(vis)
        if hasattr(self, 'log_toggle_btn'):
            self.log_toggle_btn.setText(lang.T('▼ Sembunyikan Log' if vis else '▲ Tampilkan Log'))

    def _apply_theme(self, key, save=True):
        if key not in THEMES:
            key = 'cobalt'
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_style(key))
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
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QListWidget
        w = QWidget()
        lay = QHBoxLayout(w)
        self.drop = DropLabel(self.add_photos)
        lay.addWidget(self.drop, 2)
        side = QVBoxLayout()
        proj = QHBoxLayout()
        opn = QPushButton('Buka proyek…')
        opn.setToolTip('Buka face yang pernah disimpan (otomatis tiap export, atau lewat Simpan proyek) untuk diedit lagi.')
        opn.clicked.connect(lambda: self.open_project())  # clicked(bool) would come in as the folder
        self.btn_open_project = opn
        sav = QPushButton('Simpan proyek')
        sav.setToolTip('Simpan face ini (foto, pilihan, slider, warna, editan tekstur) ke folder proyek.')
        sav.clicked.connect(lambda: self.save_project())
        proj.addWidget(opn)
        proj.addWidget(sav)
        side.addLayout(proj)
        pick = QPushButton('Tambah foto…')
        pick.clicked.connect(self.pick_photo)
        self.photo_list = QListWidget()
        self.photo_list.setIconSize(QSize(72, 72))
        self.photo_list.setMaximumHeight(260)
        self.photo_list.currentRowChanged.connect(
            lambda r: self.drop.set_image(self.photo_list.item(r).data(Qt.UserRole)) if r >= 0 else None)
        row = QHBoxLayout()
        main_btn = QPushButton('Jadikan utama')
        main_btn.clicked.connect(self.make_main_photo)
        rm = QPushButton('Hapus foto')
        rm.clicked.connect(self.remove_photo)
        side_pts_btn = QPushButton('Tandai titik samping…')
        side_pts_btn.setToolTip('Untuk foto samping 90°: klik ujung hidung, sudut luar mata, bawah dagu dan depan lubang '
                                'telinga (urutan bebas). Sudut kamera foto samping (miring kepala, skala) jadi pasti, '
                                'dan garis profilnya ikut membentuk wajah. Tanpa titik, kamera foto samping dicari otomatis.')
        side_pts_btn.clicked.connect(self.mark_side_points)
        row.addWidget(main_btn)
        row.addWidget(side_pts_btn)
        row.addWidget(rm)
        photos_note = QLabel('Foto utama (★, depan) dipakai untuk memilih base & rambut dan untuk '
                             'Bandingkan. Foto tambahan: ¾ (±30–60°) kiri/kanan dan samping 90° kiri/kanan. '
                             'Foto ¾ & samping 90° ikut membentuk profil wajah (dahi, hidung, bibir, dagu) '
                             'dan memberi tekstur sisi wajah. Foto belakang diabaikan.')
        photos_note.setWordWrap(True)
        # how the face shape is read, chosen before Generate; filled by _tab_shape (the options live in self.tex)
        shape_box = QGroupBox('Pembacaan bentuk wajah')
        self.shape_opts = QVBoxLayout(shape_box)
        self.name = QLineEdit(placeholderText='Nama pemain')
        self.pid = QLineEdit(placeholderText='Face ID / Player ID, contoh 100117')
        self.pid.setValidator(QIntValidator(1, 999999999))
        nxt = QPushButton('Lanjut ke Generate →', objectName='primary')
        nxt.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        form = QFormLayout()
        form.addRow('Nama', self.name)
        form.addRow('ID', self.pid)
        side.addWidget(pick)
        side.addWidget(self.photo_list)
        side.addLayout(row)
        side.addWidget(photos_note)
        side.addWidget(shape_box)
        side.addLayout(form)
        side.addWidget(QLabel('ID = pemain di PES 2021 yang wajahnya akan diganti.'))
        side.addStretch()
        side.addWidget(nxt)
        lay.addLayout(side, 1)
        return w

    def _tab_generate(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        info = QLabel('Satu klik: memilih base dan rambut paling mirip dari library, membentuk mesh '
                      'mengikuti 468 titik wajah, memproyeksikan foto ke tekstur, menghapus berewok '
                      'base, menggeser bola mata, lalu merender preview.')
        info.setWordWrap(True)
        self.btn_auto = QPushButton('⚡  BUAT FACE OTOMATIS', objectName='primary')
        self.btn_auto.clicked.connect(self.auto)
        self.base_box = QComboBox()
        self.hair_box = QComboBox()
        # the 3D moustache / beard: the hair base's own, or another base's (fit.py --beard)
        self.beard_box = QComboBox()
        self.beard_box.addItem('Dari rambut (hair base)', '')
        self.btn_regen = QPushButton('Generate ulang dengan pilihan ini')
        self.btn_regen.clicked.connect(self.generate)
        self.btn_next = QPushButton('NEXT ›  base berikutnya')
        self.btn_batch = QPushButton('Generate massal (banyak pemain)…')
        self.btn_batch.setToolTip('Banyak pemain sekaligus, satu foto depan per pemain; nama & Face ID bisa dari '
                                  'daftar Excel / CSV. Tiap face disimpan sebagai proyek.')
        self.btn_batch.clicked.connect(self.open_batch)
        self.btn_next.clicked.connect(self.next_base)
        form = QFormLayout()
        self.pick_btns = {}
        for label, box, kind in (('Base face', self.base_box, 'base'), ('Rambut', self.hair_box, 'hair'),
                                 ('Kumis & jenggot 3D', self.beard_box, 'beard')):
            pick = QPushButton('Pilih manual…')
            pick.clicked.connect(lambda _c=False, kind=kind: self.pick_manual(kind))
            self.pick_btns[kind] = pick
            r = QHBoxLayout()
            r.addWidget(box, 1)
            r.addWidget(pick)
            form.addRow(label, r)
            if kind == 'hair':
                self.hair_ai = HairGenValue()
                self.hair_ai.setValue(texproj.DEFAULTS['hair_gen'])
                self.hair_ai.dir_box.setValue(texproj.DEFAULTS['hair_gen_dir'])
                self.tex['hair_gen'] = self.hair_ai
                self.tex['hair_gen_dir'] = self.hair_ai.dir_box
                self.hair_ai.changed.connect(self._sync_hair_mode)
                form.addRow('', self.hair_ai)
        # the photo's hair type read wrong (curls in a small photo, slicked-back hair): say it, and the ranking
        # keeps donors of that kind first (hairmatch.rank hair_type)
        self.hair_type = QComboBox()
        for label, key in (('Otomatis (dari foto)', ''), ('Lurus / bergelombang', 'straight'),
                           ('Keriting / kepang / gimbal', 'curly')):
            self.hair_type.addItem(label, key)
        self.hair_type.setToolTip('Bila rambut foto terbaca salah (mis. gimbal terbaca lurus), pilih jenisnya lalu klik '
                                  'BUAT FACE OTOMATIS lagi.')
        form.addRow('Jenis rambut', self.hair_type)
        # long hair pulled back or tied looks short from the front: say it (hairmatch.HAIR_LEN)
        self.hair_len = QComboBox()
        for label, key in (('Otomatis (dari foto)', ''), ('Pendek / cepak', 'short'), ('Sedang', 'medium'),
                           ('Panjang (terurai / diikat / ke belakang)', 'long')):
            self.hair_len.addItem(label, key)
        self.hair_len.setToolTip('Rambut panjang yang diikat atau disisir ke belakang terlihat pendek dari depan: pilih '
                                 'panjangnya lalu klik BUAT FACE OTOMATIS lagi.')
        form.addRow('Panjang rambut', self.hair_len)
        # the curl reading is unsure (curls on a light background read thin and short: Betinho got a buzz cut)
        self.hair_hint = QLabel('Jenis rambut di foto tidak terbaca pasti. Bila keriting / bergelombang tebal, pilih '
                                'Jenis rambut "Keriting" (dan Panjang rambut) lalu klik BUAT FACE OTOMATIS lagi.')
        self.hair_hint.setWordWrap(True)
        self.hair_hint.setObjectName('hint')
        self.hair_hint.hide()
        form.addRow('', self.hair_hint)
        row = QHBoxLayout()
        row.addWidget(self.btn_regen)
        row.addWidget(self.btn_next)
        note = QLabel('Otomatis: 5 kandidat terbaik dari library. Manual: cari ID di seluruh library '
                      '(dengan pratinjau) atau ambil folder face mana pun, lalu Generate ulang.')
        note.setWordWrap(True)
        note.setObjectName('hint')
        # the chosen base and hair donor, side by side, so the choice can be checked before generating
        prev = QHBoxLayout()
        self.pick_views = {}
        for kind, title in (('base', 'Base face terpilih'), ('hair', 'Rambut terpilih'),
                            ('beard', 'Kumis & jenggot terpilih')):
            col = QVBoxLayout()
            cap = QLabel(title)
            cap.setAlignment(Qt.AlignCenter)
            img = FitLabel('—')
            img.setMinimumSize(200, 200)
            img.setStyleSheet('background: #1c2029; border: 1px solid #282d3a; border-radius: 8px;')
            col.addWidget(cap)
            col.addWidget(img, 1)
            prev.addLayout(col, 1)
            self.pick_views[kind] = img
        self.base_note = QLabel('Base ini memakai mesh kepala khusus (bukan template Konami): rambut donor tidak bisa '
                                'dipindahkan ke base ini, jadi rambut bawaan base yang dipakai. Pilih base lain untuk '
                                'memakai rambut donor.')
        self.base_note.setWordWrap(True)
        self.base_note.setStyleSheet('color: #f0b429;')
        self.base_note.hide()
        self.base_box.currentIndexChanged.connect(lambda _i: self._base_changed())
        self.base_box.currentIndexChanged.connect(lambda _i: self._pick_preview('base'))
        self.hair_box.currentIndexChanged.connect(lambda _i: self._pick_preview('hair'))
        self.hair_box.currentIndexChanged.connect(lambda _i: self._hair_recolor())
        self.hair_box.currentIndexChanged.connect(lambda _i: self._pick_preview('beard'))
        self.beard_box.currentIndexChanged.connect(lambda _i: self._pick_preview('beard'))
        self.beard_note = QLabel('Kumis & jenggot 3D diambil dari base ini (kumis / jenggot 3D rambut base diganti). '
                                 'On / off dan warnanya tetap di tab 03 → Rambut.')
        self.beard_note.setWordWrap(True)
        self.beard_note.setObjectName('hint')
        self.beard_note.hide()
        self.beard_box.currentIndexChanged.connect(lambda _i: self.beard_note.setVisible(bool(self.beard_box.currentData())))
        lay.addWidget(info)
        lay.addWidget(self.btn_auto)
        lay.addWidget(self.btn_batch)
        lay.addLayout(form)
        # the hair candidates as pictures: a click puts that hair on (quick: the face of the last generate stays)
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QListView, QListWidget
        self.hair_strip = QListWidget()
        self.hair_strip.setViewMode(QListView.IconMode)
        self.hair_strip.setFlow(QListView.LeftToRight)
        self.hair_strip.setWrapping(False)
        self.hair_strip.setMovement(QListView.Static)
        self.hair_strip.setIconSize(QSize(96, 96))
        self.hair_strip.setSpacing(3)
        self.hair_strip.setFixedHeight(140)
        self.hair_strip.setToolTip('Kandidat rambut: klik untuk langsung memasangnya (warna ikut foto). Wajah dari '
                                   'generate terakhir dipakai lagi, jadi cepat.')
        self.hair_strip.itemClicked.connect(lambda it: self._use_hair(it.data(Qt.UserRole)))
        self.hair_strip.hide()
        lay.addWidget(self.hair_strip)
        lay.addLayout(row)
        lay.addWidget(note)
        lay.addWidget(self.base_note)
        lay.addWidget(self.beard_note)
        lay.addLayout(prev, 1)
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
        self.hair_box.setEnabled(not fixed and not ai)
        self.pick_btns['hair'].setEnabled(not fixed and not ai)
        if hasattr(self, 'hair_strip'):
            self.hair_strip.setEnabled(not fixed and not ai)
        self._pick_preview('hair')

    def _base_changed(self):
        """A base with its own head mesh cannot take a donor's hair: say so, and lock the hair choice."""
        ok = self._is_template(self.base_box.currentData())
        fixed = ok is False
        self.base_note.setVisible(fixed)
        self._sync_hair_mode()
        self.beard_box.setEnabled(not fixed)
        self.pick_btns['beard'].setEnabled(not fixed)
        self._pick_preview('beard')

    def _pick_preview(self, kind):
        """Front render of the chosen base / hair donor (the picker's cached thumbnail; made in the
        background the first time). Hair "bawaan base" shows the base's own."""
        box = {'base': self.base_box, 'hair': self.hair_box, 'beard': self.beard_box}[kind]
        view = self.pick_views[kind]
        if kind == 'hair' and hasattr(self, 'hair_ai') and self.hair_ai.isEnabled() and self.hair_ai.value():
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
        if self.queue or (self.proc and self.proc.state() != QProcess.NotRunning):  # (proc stays set when done)
            self.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        self.hair_box.setCurrentIndex(index)
        self.generate()

    def _face_key(self):
        """What the face of a build depends on, the hair aside: when it is the same as the last full generate's,
        another hair needs only the hair step (fit.py hair)."""
        tex = {k: v for k, v in self.tex_values().items()
               if k not in texproj.HAIR + texproj.EYE + texproj.POST + texproj.HAIR_GEN}
        return json.dumps([self.base_box.currentData(), self.photo, list(self.extra_photos), self.side_points(),
                           self.beard_box.currentData() if self.beard_box.isEnabled() else '',
                           {k: s.value() for k, s in self.sliders.items() if s.value()}, tex], sort_keys=True)

    def _hair_recolor(self):
        """The hair colour sliders (3D strands, painted scalp) set to bring the chosen donor's colour to the photo's
        (hairmatch.recolor_to, from the ranking or, for a manual pick, pick_manual); the base's own hair: its own."""
        rec = self.hair_box.currentData(RECOLOR_ROLE) or {}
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
        """Bentuk (one slider per shape.py key, 0.5 mm steps) and Tekstur (texproj options) side
        by side with the live 3D viewport; Terapkan regenerates with --sliders / --tex."""
        w = QWidget()
        outer = QVBoxLayout(w)
        info = QLabel('Bentuk & warna kulit langsung terlihat di 3D. Pengaturan "Penempelan foto" dan '
                      'file final dibuat ulang saat TERAPKAN (base & rambut yang sedang dipilih).')
        info.setWordWrap(True)
        outer.addWidget(info)
        area = QScrollArea(widgetResizable=True)
        inner = QWidget()
        col = QVBoxLayout(inner)
        self.sliders = {}
        groups = {}
        for key, (group, label) in [(k, v[:2]) for k, v in shape.SLIDERS.items()] + list(shape.HEAD.items()):
            if group not in groups:
                box = QGroupBox(group.replace('&', '&&'))  # a lone & is a Qt mnemonic marker
                col.addWidget(box)
                groups[group] = QFormLayout(box)
            s = QSlider(Qt.Horizontal, minimum=-2 * shape.limit(key), maximum=2 * shape.limit(key))
            s.setMinimumWidth(150)
            val = QLabel('+0.0')
            val.setFixedWidth(42)
            s.valueChanged.connect(lambda x, val=val: val.setText(f'{x / 2:+.1f}'))
            s.valueChanged.connect(lambda _x: [v.set_sliders(self.slider_values()) for v in self.views()])  # live 3D
            row = QHBoxLayout()
            row.addWidget(s)
            row.addWidget(val)
            row.addWidget(self._reset_btn(s, 0))
            groups[group].addRow(label, row)
            self.sliders[key] = s
        col.addStretch()
        area.setWidget(inner)
        side = QTabWidget()
        side.setMinimumWidth(460)
        side.addTab(area, 'Bentuk')
        side.addTab(self._tex_panel(), 'Tekstur')
        side.addTab(self._hair_panel(), 'Rambut')
        side.addTab(self._sculpt_tab(), 'Sculpt')
        self.view = viewport.Viewport()
        self.view.sculpted.connect(self._sculpt_saved)
        hint = QLabel('Seret = putar · roda mouse = zoom · klik ganda = tampak depan.')
        hint.setWordWrap(True)
        right = QVBoxLayout()
        right.addLayout(self._compare_bar(self.view))
        right.addWidget(self.view, 1)
        right.addWidget(hint)
        body = QHBoxLayout()
        body.addWidget(side)
        body.addLayout(right, 1)
        outer.addLayout(body, 1)
        row = QHBoxLayout()
        self.btn_apply = QPushButton('TERAPKAN', objectName='primary')
        self.btn_apply.clicked.connect(self.generate)
        reset = QPushButton('Reset bentuk')
        reset.clicked.connect(lambda: [s.setValue(0) for s in self.sliders.values()])
        reset_tex = QPushButton('Reset tekstur')
        reset_tex.clicked.connect(lambda: [s.setValue(texproj.DEFAULTS[k]) for k, s in self.tex.items()
                                           if k not in texproj.HAIR + texproj.HAIR_GEN])
        row.addWidget(self.btn_apply, 2)
        row.addWidget(reset, 1)
        row.addWidget(reset_tex, 1)
        outer.addLayout(row)
        return w

    def _compare_bar(self, view):
        """Tampilan: free 3D | photo overlay (with model/photo transparency) | side by side."""
        mode = QComboBox()
        for label, key in (('3D bebas', ('free', 0)), ('Bandingkan: tumpuk foto', ('overlay', 0)),
                           ('Bandingkan: berdampingan', ('side', 0)),
                           ('Bandingkan: tumpuk foto samping', ('overlay', 1)),
                           ('Bandingkan: berdampingan foto samping', ('side', 1))):
            mode.addItem(label, key)
        alpha = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=50)
        alpha.setToolTip('Transparansi foto di atas model')
        alpha.setMaximumWidth(160)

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
        """Photoshop-style texture editing on an edit layer (tex_editor.TexCanvas). Left: what is edited, the
        tools, the active tool's settings (brush or tattoo), actions; middle: the texture; right: 3D."""
        from PySide6.QtWidgets import QButtonGroup, QColorDialog, QGridLayout
        import tex_editor
        w = QWidget()
        outer = QHBoxLayout(w)
        outer.setContentsMargins(4, 4, 4, 4)
        tools = QVBoxLayout()
        tools.setSpacing(8)
        self.canvas = tex_editor.TexCanvas()
        self.edit_target, self.edit_layers, self.edit_dirty = 'face', {}, set()

        # -- what is edited
        pick = QGroupBox('Tekstur')
        pl = QVBoxLayout(pick)
        self.edit_box = QComboBox()
        self.edit_box.addItem('Wajah (face_bsm_alp)', 'face')
        self.edit_box.currentIndexChanged.connect(self._switch_edit)
        pl.addWidget(self.edit_box)
        # which thigh model the game shows depends on the socks (in game: Panjang Kaus Kaki): one leg each on
        # the texture's halves (standard) or both legs on its left half (short socks: most leg, long: least)
        self.thigh_box = QComboBox()
        for label, f in (('Kaus kaki standar', 'thigh_middle.fmdl'), ('Kaus kaki pendek', 'thigh_short.fmdl'),
                         ('Kaus kaki panjang', 'thigh_long.fmdl')):
            self.thigh_box.addItem(label, f)
        self.thigh_box.setToolTip('Model kaki di preview & untuk tempel tato; di game mengikuti Panjang Kaus Kaki. '
                                  'Label di tekstur menunjukkan kaki mana yang memakai tiap separuh (dari model game).')
        self.thigh_box.currentIndexChanged.connect(
            lambda _i: self.edit_target == 'thigh' and (self._stash_edit(), self._show_edit('thigh')))
        self.thigh_box.hide()
        pl.addWidget(self.thigh_box)
        guide = QCheckBox('Tampilkan panduan posisi')
        guide.setChecked(True)
        guide.toggled.connect(lambda on: (setattr(self.canvas, 'show_labels', on), self.canvas.update()))
        pl.addWidget(guide)
        self.hair_note = QLabel('Rambut: satu titik tekstur dipakai banyak helai sekaligus, jadi cat berlaku untuk semua '
                                'helai dengan pola itu (mis. warnai sisi ujung helai = ujung semua rambut). Bila kumis / '
                                'jenggot 3D dipakai, separuh kanan atlas adalah salinan khusus kumis & jenggot.')
        self.hair_note.setWordWrap(True)
        self.hair_note.setObjectName('hint')
        self.hair_note.hide()
        pl.addWidget(self.hair_note)
        tools.addWidget(pick)

        # -- tools: a compact grid; the settings below follow the tool
        group = QButtonGroup(w)
        box = QGroupBox('Alat')
        grid = QGridLayout(box)
        grid.setSpacing(4)
        self.tool_buttons = {}
        for i, (key, label) in enumerate(tex_editor.TOOLS.items()):
            b = QPushButton(label, checkable=True)
            b.setChecked(i == 0)
            b.clicked.connect(lambda _c=False, key=key: self._set_tool(key))
            self.tool_buttons[key] = b
            group.addButton(b)
            grid.addWidget(b, i // 2, i % 2)
        tools.addWidget(box)

        self.brush_box = QGroupBox('Kuas')
        fl = QFormLayout(self.brush_box)
        for label, attr, lo, hi, val, scale, unit in (('Ukuran', 'radius', 2, 150, 18, 1, ' px'),
                                                      ('Kekerasan', 'hardness', 0, 100, 50, 100, ''),
                                                      ('Opacity', 'opacity', 5, 100, 80, 100, '')):
            row, s = self._val_slider(lo, hi, val, '%' if scale == 100 else unit)
            s.valueChanged.connect(lambda x, attr=attr, scale=scale: setattr(self.canvas, attr, x / scale if scale > 1 else x))
            fl.addRow(label, row)
            if attr == 'opacity':
                self.opacity_slider = s
        self.swatch = QPushButton('Warna kuas')
        self.swatch.setStyleSheet('background: rgb(180,140,120); color: #17181b;')

        def pick_color():
            c = QColorDialog.getColor(parent=self)
            if c.isValid():
                self._set_swatch((c.red(), c.green(), c.blue()))
        self.swatch.clicked.connect(pick_color)
        self.canvas.color_picked.connect(self._set_swatch)
        fl.addRow(self.swatch)
        tools.addWidget(self.brush_box)

        self.tat_box = QGroupBox('Tato')
        tl = QFormLayout(self.tat_box)
        load = QPushButton('Muat gambar tato…')

        def load_tattoo():
            f, _ = QFileDialog.getOpenFileName(self, 'Gambar tato', '', 'Gambar (*.png *.jpg *.jpeg *.webp *.bmp)')
            if f:
                import texedit
                from PIL import Image as PImage
                ink = texedit.tattoo_image(PImage.open(f))
                self.canvas.set_stamp(ink)
                ih, iw = ink.shape[:2]  # start at the picture's own proportions, the longer side as before
                side = max(self.tat_sliders['stamp_w'].value(), self.tat_sliders['stamp_h'].value())
                self._tat_ratio, self._tat_syncing = ih / iw, True  # the chain keeps this picture's proportion
                self.tat_sliders['stamp_w'].setValue(round(side * iw / max(ih, iw)))
                self.tat_sliders['stamp_h'].setValue(round(side * ih / max(ih, iw)))
                self._tat_syncing = False
                self.tool_buttons['tattoo'].click()
        load.clicked.connect(load_tattoo)
        tl.addRow(load)
        self.tat_sliders = {}
        for label, attr, lo, hi, val, unit in (('Lebar', 'stamp_w', 16, 2048, 256, ' px'), ('Tinggi', 'stamp_h', 16, 2048, 256, ' px'),
                                               ('Putar', 'stamp_angle', -180, 180, 0, '°')):
            row, s = self._val_slider(lo, hi, val, unit)
            s.valueChanged.connect(lambda x, attr=attr: (setattr(self.canvas, attr, x), self.canvas.update()))
            tl.addRow(label, row)
            self.tat_sliders[attr] = s
        self.tat_chain = QPushButton('🔗 Lebar-tinggi terkunci', checkable=True, checked=True)
        self.tat_chain.setToolTip('Terkunci: lebar dan tinggi berubah bersama (proporsi tetap). Lepas untuk ukuran bebas.')
        self.tat_chain.toggled.connect(lambda on: self.tat_chain.setText(
            lang.T('🔗 Lebar-tinggi terkunci') if on else lang.T('⛓ Lebar-tinggi bebas')))
        tl.addRow(self.tat_chain)
        self._tat_ratio = 1.0  # height / width while chained

        def chained(src, dst, to_dst):
            if not self.tat_chain.isChecked() or getattr(self, '_tat_syncing', False):
                return
            self._tat_syncing = True  # moving the other slider must not move this one back
            self.tat_sliders[dst].setValue(round(to_dst(self.tat_sliders[src].value())))
            self._tat_syncing = False
        self.tat_sliders['stamp_w'].valueChanged.connect(lambda _x: chained('stamp_w', 'stamp_h', lambda v: v * self._tat_ratio))
        self.tat_sliders['stamp_h'].valueChanged.connect(lambda _x: chained('stamp_h', 'stamp_w', lambda v: v / self._tat_ratio))
        self.tat_chain.toggled.connect(lambda on: on and setattr(  # lock the proportion it has now
            self, '_tat_ratio', self.tat_sliders['stamp_h'].value() / max(self.tat_sliders['stamp_w'].value(), 1)))
        row, s = self._val_slider(5, 100, 80, '%')  # the brush opacity, mirrored here for the tattoo
        s.valueChanged.connect(lambda x: self.opacity_slider.value() != x and self.opacity_slider.setValue(x))
        self.opacity_slider.valueChanged.connect(lambda x: s.value() != x and s.setValue(x))
        tl.addRow('Opacity', row)
        ring = QCheckBox('Ulang di belakang (lingkar penuh)')
        ring.setToolTip('Wajah/leher, lengan, paha: tato depan diulang di sisi belakang, lebar otomatis setengah keliling '
                        'di titik klik (tinggi mengikuti rasio Lebar/Tinggi), jadi depan & belakang bertemu di samping.')
        ring.toggled.connect(lambda on: setattr(self.canvas, 'stamp_back', on))
        tl.addRow(ring)
        hint = QLabel('Klik di tekstur atau langsung di model 3D untuk menempel. PNG transparan, atau gambar di latar '
                      'polos (latar dibuang otomatis).')
        hint.setWordWrap(True)
        hint.setObjectName('hint')
        tl.addRow(hint)
        self.tat_box.hide()
        tools.addWidget(self.tat_box)

        # -- Janggut (preset): the library's beards in a grid; a click puts one on the face, live in 3D
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QListView, QListWidget
        self.beard_group = QGroupBox('Janggut')
        bl = QVBoxLayout(self.beard_group)
        self.beard_list = QListWidget()
        self.beard_list.setViewMode(QListView.IconMode)
        self.beard_list.setIconSize(QSize(104, 78))
        self.beard_list.setResizeMode(QListView.Adjust)
        self.beard_list.setMovement(QListView.Static)
        self.beard_list.setSpacing(3)
        self.beard_list.setMinimumHeight(380)
        self.beard_list.itemClicked.connect(lambda it: self._beard_apply(it.data(Qt.UserRole)))
        bl.addWidget(self.beard_list)
        bf = QFormLayout()
        row, self.beard_thick = self._val_slider(0, 150, 100, '%')
        bf.addRow('Ketebalan', row)
        bl.addLayout(bf)
        self._beard_timer = QTimer(self, singleShot=True, interval=150)  # re-apply once the slider rests
        self._beard_timer.timeout.connect(lambda: self._beard_apply(None))
        self.beard_thick.valueChanged.connect(lambda _x: self._beard_timer.start())
        bare = QPushButton('Tanpa jenggot (kulit bersih)')
        bare.clicked.connect(lambda: self._beard_apply(''))
        bl.addWidget(bare)
        self.beard_hint = QLabel('Klik salah satu jenggot dari library: jenggot wajah ini diganti, warnanya mengikuti kulit '
                                 '(dan slider Warna kumis & jenggot di tab 03). Ketebalan mengatur kepekatan. Ctrl+Z '
                                 'membatalkan; SIMPAN EDITAN (atau TERAPKAN / EXPORT) memakainya di game.')
        self.beard_hint.setWordWrap(True)
        self.beard_hint.setObjectName('hint')
        bl.addWidget(self.beard_hint)
        self.beard_group.hide()
        tools.addWidget(self.beard_group)

        # -- actions
        acts = QGridLayout()
        acts.setSpacing(4)
        for i, (label, fn) in enumerate((('↶  Undo', self.canvas.do_undo), ('↷  Redo', self.canvas.do_redo),
                                         ('Hapus semua editan', self.canvas.clear_edits), ('Lihat seluruh tekstur', self.canvas.fit))):
            b = QPushButton(label)
            b.clicked.connect(fn)
            acts.addWidget(b, i // 2, i % 2)
        tools.addLayout(acts)
        self.btn_save_edit = QPushButton('SIMPAN EDITAN', objectName='primary')
        self.btn_save_edit.clicked.connect(self.save_edits)
        tools.addWidget(self.btn_save_edit)
        tips = QToolButton(text='Tips dan pintasan', checkable=True)
        tips.setToolButtonStyle(Qt.ToolButtonTextOnly)
        help_ = QLabel('Stamp: Alt+klik titik sumber, lalu sapukan di area yang cacat. Kuas warna: Alt+klik = pipet. '
                       'Kulit base: hapus foto di area itu. Kembalikan: hapus editan. Klik kanan/tengah + seret = geser, '
                       'roda = zoom, [ ] = ukuran kuas, Ctrl+Z / Ctrl+Y. Editan ikut dipakai saat TERAPKAN bentuk.')
        help_.setWordWrap(True)
        help_.setObjectName('hint')
        help_.hide()
        tips.toggled.connect(help_.setVisible)
        tools.addWidget(tips)
        tools.addWidget(help_)
        tools.addStretch()
        inner = QWidget()
        inner.setLayout(tools)
        panel = QScrollArea(widgetResizable=True)
        panel.setWidget(inner)
        panel.setMinimumWidth(240)

        # -- texture | 3D, resizable against each other; both grow with the window
        self.edit_view = viewport.Viewport()
        self.edit_view.setMinimumSize(280, 280)
        self.canvas.edited.connect(self._edited)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addLayout(self._compare_bar(self.edit_view))
        self.body_view = viewport.Viewport()  # arms / thighs (game models or the approximate tubes)
        self.edit_view.picked.connect(self._picked_3d)  # a click on the model places the tattoo there
        self.body_view.picked.connect(self._picked_3d)
        self.edit_view.hovered.connect(self._hover_3d)  # ... and resting on it shows where it would go
        self.body_view.hovered.connect(self._hover_3d)
        self.edit_stack = QStackedWidget()
        self.edit_stack.addWidget(self.edit_view)
        self.edit_stack.addWidget(self.body_view)
        rl.addWidget(self.edit_stack, 1)
        self.body_note = QLabel('')
        self.body_note.setWordWrap(True)
        self.body_note.setObjectName('hint')
        self.body_note.hide()
        rl.addWidget(self.body_note)
        split = QSplitter(Qt.Horizontal)  # panel | texture | 3D: every border can be dragged
        split.addWidget(panel)
        split.addWidget(self.canvas)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 3)
        split.setStretchFactor(2, 2)
        split.setSizes([320, 900, 600])
        split.setChildrenCollapsible(False)
        outer.addWidget(split, 1)
        return w

    def _set_tool(self, key):
        """Pick a tool; its settings show (brush settings, or the tattoo box for Tempel gambar)."""
        self.canvas.tool = key
        for v in (self.edit_view, self.body_view):
            v.hover_pick = key == 'tattoo'
        if key != 'tattoo':
            self._hover_3d('', 0.0, 0.0)
        self.brush_box.setVisible(key not in ('tattoo', 'beard'))
        self.tat_box.setVisible(key == 'tattoo')
        self.beard_group.setVisible(key == 'beard')
        if key == 'beard':
            if self.edit_target != 'face':  # presets are for the face texture
                self.edit_box.setCurrentIndex(self.edit_box.findData('face'))
            self._beard_presets()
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
        keep = st['keep'] if again else {k: v.copy() for k, v in c.layer.items()}
        if file:
            donor = np.asarray(PImage.open(self._beard_folder / file).convert('RGBA'))
        else:
            donor = np.zeros(self._beard_region.shape + (4,), np.uint8)
        layer = {k: v.copy() for k, v in keep.items()}
        texedit.beard_preset(layer, c.raw, donor, self._beard_region, self._beard_index['box'],
                             self.beard_thick.value() / 100, c.base)
        c.set_layer(layer, undo=not again)
        self._beard_state = {'keep': keep, 'made': layer, 'file': file}

    def _set_swatch(self, rgb):
        self.canvas.color = tuple(rgb)
        self.swatch.setStyleSheet(f'background: rgb{tuple(rgb)}; color: #17181b;')

    def _edited(self):
        if self.edit_target in self.BODY:  # the approximate arm / thigh preview
            self.body_view.set_texture(f'{self.edit_target}.ftex', self.canvas.composite_rgba())
            self.statusBar().showMessage('Editan belum disimpan: klik SIMPAN EDITAN (atau TERAPKAN / EXPORT).')
            return
        rgba = self.canvas.composite_rgba()
        name = 'face_bsm_alp.ftex' if self.edit_target == 'face' else f'{self.edit_target}.ftex'
        for v in self.views():
            v.set_texture(name, rgba, final=self.edit_target != 'face')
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
        """Feed the texture editor with this build's textures (face + hair strands) and saved layers."""
        import texedit
        if not (WORK / f'texraw_{pid}.png').exists():
            return
        self.edit_layers, self.edit_dirty = {'face': texedit.load_layer(WORK / f'texedit_{pid}.npz')}, set()
        names = self._hair_names(pid)
        for n in names:
            raw = self._rgba(WORK / f'hairraw_{pid}_{n}.png')
            self.edit_layers[n] = texedit.load_layer(texedit.hair_layer_path(WORK, pid, n), raw)  # None: other donor
        self._push_hair_edits(live=False)
        body = [p for p in self.BODY if (WORK / f'{p}raw_{pid}.png').exists()]
        for p in body:  # arm / thigh skins for tattoos (body.py)
            self.edit_layers[p] = texedit.load_layer(texedit.hair_layer_path(WORK, pid, p),
                                                     self._rgba(WORK / f'{p}raw_{pid}.png'))
        if self.edit_layers['face'] is not None:
            raw = self._rgba(WORK / f'texraw_{pid}.png')
            for v in self.views():
                v.set_skin_texture(texedit.composite(raw, self.edit_layers['face']))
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

    BODY = {'arm': 'Lengan (arm_bsm) - tato lengan', 'thigh': 'Paha (thigh_bsm) - perlu Thighmod di game'}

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
                img = self._rgba(raw)
                self.canvas.set_textures(img, self._rgba(base), self.edit_layers.get('face'))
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
        self.thigh_box.setVisible(target == 'thigh')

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
                layer = self.canvas.layer
            rgba = texedit.composite(self._hair_colored(pid, n), layer)
            for v in self.views():
                v.set_texture(f'{n}.ftex', rgba, final=True)

    def _hair_color_changed(self):
        """Hair colors moved: edited strand textures and the canvas follow (debounced, recolor is slow)."""
        if not hasattr(self, '_hair_timer'):
            from PySide6.QtCore import QTimer
            self._hair_timer = QTimer(self, singleShot=True, interval=250)
            self._hair_timer.timeout.connect(self._apply_hair_color)
        self._hair_timer.start()

    def _apply_hair_color(self):
        pid = self.pid.text()
        if self.edit_target != 'face' and self.canvas.raw is not None and (WORK / f'hairraw_{pid}_{self.edit_target}.png').exists():
            self.canvas.set_raw(self._hair_colored(pid, self.edit_target))
        self._push_hair_edits()

    def _hover_3d(self, tex_name, u, v):
        """Tattoo tool resting on the 3D model: the tattoo shown there (a throw-away copy of the layer), so
        its wrap can be judged before the click. Off the model / another part: the real texture back."""
        c = self.canvas
        want = 'face_bsm_alp.ftex' if self.edit_target == 'face' else f'{self.edit_target}.ftex'
        view = self.body_view if self.edit_target in self.BODY else self.edit_view
        final = self.edit_target != 'face'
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
        self.body_note.setText(lang.T('Model lengan / paha dari data game. Seret = putar, roda = zoom, klik = tempel tato.') if models else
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
        """The canvas's layer and unsaved state into edit_layers / edit_dirty (per texture)."""
        if self.canvas.layer is not None:
            self.edit_layers[self.edit_target] = self.canvas.layer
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
        'brightness': ('Warna kulit keseluruhan (langsung)', 'Kecerahan', -40, 40),
        'contrast':   ('Warna kulit keseluruhan (langsung)', 'Kontras (%)', -50, 50),
        'saturation': ('Warna kulit keseluruhan (langsung)', 'Saturasi (%)', -60, 60),
        'warmth':     ('Warna kulit keseluruhan (langsung)', 'Hangat / dingin', -30, 30),
        'eye_amount': ('Warna mata / iris (diterapkan saat TERAPKAN)', 'Kekuatan warna iris (%)', 0, 100),
        'eye_bright': ('Warna mata / iris (diterapkan saat TERAPKAN)', 'Kecerahan iris (%)', -50, 50),
    }
    EYE_PRESETS = {'Coklat tua': 0x3B2416, 'Coklat': 0x6B4423, 'Hazel': 0x8A6A2A, 'Hijau': 0x4E7A3C,
                   'Biru': 0x3D6FA8, 'Abu-abu': 0x7C8590, 'Hitam': 0x1C1714}

    def _tex_panel(self):
        area = QScrollArea(widgetResizable=True)
        inner = QWidget()
        col = QVBoxLayout(inner)
        groups = {}
        for key, (group, label, lo, hi) in self.TEX_CONTROLS.items():
            if group not in groups:
                box = QGroupBox(group.replace('&', '&&'))  # a lone & is a Qt mnemonic marker
                col.addWidget(box)
                groups[group] = QFormLayout(box)
            s = QSlider(Qt.Horizontal, minimum=lo, maximum=hi)
            s.setValue(texproj.DEFAULTS[key])
            s.setMinimumWidth(150)
            val = QLabel(str(s.value()))
            val.setFixedWidth(36)
            s.valueChanged.connect(lambda x, val=val: val.setText(str(x)))
            if key in texproj.POST:
                s.valueChanged.connect(lambda _x: [v.set_color(self.tex_values()) for v in self.views()])  # live 3D
            row = QHBoxLayout()
            row.addWidget(s)
            row.addWidget(val)
            row.addWidget(self._reset_btn(s, texproj.DEFAULTS[key]))
            groups[group].addRow(label, row)
            self.tex[key] = s
            if key in texproj.EYE:
                s.valueChanged.connect(lambda _x: self._eye_preview())
        self._eye_panel(groups['Warna mata / iris (diterapkan saat TERAPKAN)'])
        cm = CheckValue('Tutup mulut terbuka & netralkan senyum di foto')
        cm.setValue(texproj.DEFAULTS['close_mouth'])
        groups['Penempelan foto (diterapkan saat TERAPKAN)'].addRow(cm)
        self.tex['close_mouth'] = cm
        ad = CheckValue('Kedalaman wajah dari AI (dari foto depan; v2)')
        ad.setValue(texproj.DEFAULTS['ai_depth'])
        ad.setToolTip('Foto depan tidak membawa kedalaman: mancung hidung, dahi dan dagu dari samping ikut base. '
                      'Model AI kedalaman (Depth Anything V2 Small) membacanya dari foto depan, dikalibrasi pada 300 base '
                      '(galat profil 20-35% lebih kecil); dipakai juga bila ada foto ¾ / samping.')
        self.shape_opts.addWidget(ad)
        self.tex['ai_depth'] = ad
        fm = CheckValue('Bentuk wajah dari model kepala 3D FLAME (v2)')
        fm.setValue(texproj.DEFAULTS['face_model'])
        fm.setToolTip('Model kepala statistik FLAME 2023 Open (CC-BY-4.0) disesuaikan ke titik wajah semua foto (dan '
                      'kedalaman AI), lalu perubahan bentuknya dipindah ke base secara rapat - bukan hanya di titik '
                      'wajah. Hasilnya selalu bentuk wajah manusia yang wajar.')
        self.shape_opts.addWidget(fm)
        self.tex['face_model'] = fm
        ss = CheckValue('Bentuk profil dari foto samping 90°')
        ss.setValue(texproj.DEFAULTS['side_shape'])
        ss.setToolTip('Hidup: garis profil foto samping 90° kiri/kanan ikut membentuk dahi, hidung, bibir, dan dagu '
                      'secara halus lewat FLAME (kamera otomatis Huber + kompensasi kemiringan kepala, atau dikunci '
                      'manual lewat Tandai titik samping). Mati: foto samping hanya untuk tekstur dan Bandingkan.')
        self.shape_opts.addWidget(ss)
        self.tex['side_shape'] = ss
        bf = CheckValue('Paksa jenggot tekstur (walau foto terbaca tidak berjenggot)')
        bf.setValue(texproj.DEFAULTS['beard_force'])
        bf.setToolTip('Biasanya otomatis: kumis / jenggot dibuat di tekstur hanya bila foto berjenggot (dagu / rahang '
                      'jelas lebih gelap dari pipi). Centang untuk stubble tipis yang tidak terdeteksi.')
        groups['Penempelan foto (diterapkan saat TERAPKAN)'].addRow(bf)
        self.tex['beard_force'] = bf
        bp = CheckValue('Jenggot foto diganti preset library yang paling mirip')
        bp.setValue(texproj.DEFAULTS['beard_preset'])
        bp.setToolTip('Bila foto berjenggot / berkumis, jenggot tekstur Konami dari library yang bentuknya paling mirip '
                      'dipasang (seperti tab 04 → Janggut). Matikan untuk memakai jenggot hasil lukisan dari foto.')
        groups['Penempelan foto (diterapkan saat TERAPKAN)'].addRow(bp)
        self.tex['beard_preset'] = bp
        note = QLabel('Warna kulit hanya mengubah kulit (area rambut pada masker alpha tidak ikut). '
                      'Hapus bayangan meratakan gelap-terang dari lampu foto; naikkan bila wajah tampak '
                      'belang dengan leher. Kehalusan sambungan melebarkan gradasi tepi foto.')
        note.setWordWrap(True)
        col.addWidget(note)
        col.addStretch()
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
        own = CheckValue('Bola mata sendiri (warna iris penuh di game; mata menatap lurus, tidak melirik)')
        own.setValue(texproj.DEFAULTS['own_eyes'])
        own.setToolTip('Wajah membawa bola mata sendiri seperti face patch: seluruh iris memakai warna di atas. Tanpa ini '
                       'game memakai bola matanya sendiri dan hanya pinggiran iris yang ikut warna; tengahnya dari data '
                       'pemain (Edit).')
        form.addRow(own)
        self.tex['own_eyes'] = own
        self.eye_view = QLabel('Pratinjau mata muncul setelah Generate.')
        self.eye_view.setFixedHeight(140)
        self.eye_view.setAlignment(Qt.AlignCenter)
        form.addRow(self.eye_view)
        hint = QLabel('Bola mata digambar game dari tekstur mata di folder face; tidak tampil di 3D di atas. '
                      'Game mungkin juga memakai warna mata dari data pemain: cek hasilnya di game.')
        hint.setWordWrap(True)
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
        """Hair shape (hairshape.py, live) and hair color (texproj hair_*, live); TERAPKAN bakes them."""
        area = QScrollArea(widgetResizable=True)
        inner = QWidget()
        col = QVBoxLayout(inner)
        self.hair = {}
        def color():
            for v in self.views():
                v.set_color(self.tex_values())
            self._hair_color_changed()
        for title, items, store, live in [
                ('Bentuk rambut (mm / %)', {k: v for k, v in hairshape.SLIDERS.items()}, self.hair,
                 lambda: [v.set_sliders(self.slider_values()) for v in self.views()]),
                ('Bentuk kumis & jenggot 3D (mm)', hairshape.BEARD, self.hair,
                 lambda: [v.set_sliders(self.slider_values()) for v in self.views()])] + [
                (title, {f'{part}_{k}': v for k, v in self.COLOR_SLIDERS.items()}, self.tex, color)
                for part, title in self.COLOR_PARTS.items()]:
            box = QGroupBox(title.replace('&', '&&'))
            form = QFormLayout(box)
            for key, (label, lo, hi) in items.items():
                s = QSlider(Qt.Horizontal, minimum=lo, maximum=hi, value=0)
                s.setMinimumWidth(150)
                val = QLabel('0')
                val.setFixedWidth(36)
                s.valueChanged.connect(lambda x, val=val: val.setText(f'{x:+d}' if x else '0'))
                s.valueChanged.connect(lambda _x, live=live: live())
                row = QHBoxLayout()
                row.addWidget(s)
                row.addWidget(val)
                row.addWidget(self._reset_btn(s, 0))
                form.addRow(label, row)
                store[key] = s
                if key.endswith('_dye_amount'):  # the colour of choice for that strength
                    dye = ColorValue('Pilih warna (cat rambut)')
                    dye.setValue(texproj.DEFAULTS[key[:-len('_amount')]])
                    dye.changed.connect(lambda live=live: live())
                    # a colour chosen with the strength at 0 % would do nothing: use it
                    dye.changed.connect(lambda s=s: s.value() == 0 and s.setValue(100))
                    form.addRow('Warna pilihan', dye)
                    store[key[:-len('_amount')]] = dye
            col.addWidget(box)
        beard = QGroupBox('Kumis && jenggot 3D (diterapkan saat TERAPKAN)')
        bl = QVBoxLayout(beard)
        for key, label in (('donor_moustache', 'Pakai kumis 3D dari donor rambut / base'),
                           ('donor_beard', 'Pakai jenggot 3D dari donor rambut / base')):
            cb = CheckValue(label)
            cb.setValue(texproj.DEFAULTS[key])
            bl.addWidget(cb)
            self.tex[key] = cb
        col.addWidget(beard)
        reset = QPushButton('Reset rambut')
        reset.clicked.connect(lambda: [s.setValue(0) for k, s in list(self.hair.items()) +
                                       [(k, self.tex[k]) for k in texproj.HAIR]])
        note = QLabel('Bentuk & warna langsung terlihat di 3D; file final dibuat saat TERAPKAN. '
                      'Akar rambut di kulit kepala tetap; ujung/bagian luar yang paling bergerak. '
                      'Tekstur rambut yang diwarnai disimpan sebagai DXT5.')
        note.setWordWrap(True)
        col.addWidget(reset)
        col.addWidget(note)
        col.addStretch()
        area.setWidget(inner)
        return area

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
        undo, redo = QPushButton('↶  Undo'), QPushButton('↷  Redo')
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
        """Small ↺ button resetting one slider to its default."""
        b = QToolButton(text='↺')
        b.setToolTip('Reset slider ini')
        b.setFixedWidth(26)
        b.clicked.connect(lambda: slider.setValue(default))
        return b

    def slider_values(self):
        out = {k: s.value() / 2 for k, s in self.sliders.items() if s.value()}
        out.update({k: s.value() for k, s in getattr(self, 'hair', {}).items() if s.value()})
        return out

    def tex_values(self):
        return {k: s.value() for k, s in self.tex.items()}

    def _tab_preview(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.preview = FitLabel('Belum ada face. Jalankan Generate dulu.')
        self.preview.setMinimumHeight(300)
        from PySide6.QtWidgets import QButtonGroup, QRadioButton
        row = QHBoxLayout()
        box = QVBoxLayout()
        head = QLabel('Miniface (menu)')
        head.setStyleSheet('color: #e63c9c; font-weight: bold;')
        box.addWidget(head)
        self.mini_src = QButtonGroup(self)
        self.mini, self.mini_photo = QLabel(), QLabel('Belum ada.\nDibuat saat Generate.')
        for i, (lab, title) in enumerate(((self.mini, 'Render sistem (3D)'),
                                          (self.mini_photo, 'Potongan foto asli (latar dihapus)'))):
            lab.setFixedSize(180, 180)
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet('background: #2a2c31; border-radius: 6px;')
            rb = QRadioButton(title)
            self.mini_src.addButton(rb, i)
            box.addWidget(rb)
            box.addWidget(lab)
        self.mini_src.button(1 if self.s.get('mini_source') == 'photo' else 0).setChecked(True)
        self.mini_src.idToggled.connect(lambda i, on: on and self._save('mini_source', 'photo' if i else 'render'))
        note = QLabel('Pilihan ini dipakai saat EXPORT.')
        note.setObjectName('hint')
        box.addWidget(note)
        box.addStretch()
        views = QVBoxLayout()
        views.addWidget(self.preview, 3)
        self.body_preview = FitLabel(lang.T('Tangan & kaki muncul di sini setelah Generate (perlu model lengan / '
                                            'paha di tab 07).'))
        self.body_preview.setMinimumHeight(160)
        views.addWidget(self.body_preview, 2)
        row.addLayout(views, 1)
        row.addLayout(box)
        lay.addLayout(row)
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
            layer = layer if layer is not None else texedit.load_layer(texedit.hair_layer_path(WORK, pid, part), img)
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
        for b in (self.btn_export, self.btn_restore, opn):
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
        self.game_data = self._path_row(cl, 'Folder game atau Data-nya (model 3D lengan & paha untuk tab 04), mis. '
                                            'Football Life 2027/Data', 'game_data')
        fetch = QPushButton('Ambil model lengan && paha')  # && : a single & would be a shortcut underline
        fetch.setToolTip('Model diambil dari patch yang dipasang lewat Sider (sider.ini: cpk.root, mis. New Model_Global) '
                         'karena itu yang digambar game; hanya bila tidak ada, dari CPK di folder Data.')
        fetch.clicked.connect(self._fetch_body_models)
        cl.addWidget(fetch)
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
        lay.addWidget(cfg)
        lay.addWidget(self._sources_box())
        lay.addStretch()
        area = QScrollArea(widgetResizable=True)
        area.setWidget(w)
        return area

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
            QMessageBox.warning(self, 'Model lengan & paha', f'Model tidak bisa diambil: {e}\n\n'
                                'Data game ini mungkin terenkripsi; preview perkiraan tetap dipakai.')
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
        buttons = [('Tambah folder…', self._add_source), ('Hapus', self._remove_source),
                   ('▲', lambda: self._move_source(-1)), ('▼', lambda: self._move_source(1))]
        for text, fn in buttons:
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        self.btn_index = QPushButton('Bangun / perbarui library')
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
            step = ('Membaca foto', ['fit.py', 'prep', WORK / 'photos', *new], self._prepped)
            if self.queue or (self.proc and self.proc.state() != QProcess.NotRunning):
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
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(APP))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(lambda code, _s: self._done(code, label, on_done))
        if FROZEN:
            self.proc.start(str(WORKER), ['--run'] + [str(a) for a in args])
        else:
            self.proc.start(self.py.text(), [str(a) for a in args])

    def _read(self):
        for line in bytes(self.proc.readAllStandardOutput()).decode('utf-8', 'replace').splitlines():
            self.out.append(line)
            if not NOISE.search(line) and not line.startswith('RANK_JSON'):
                self.log.appendPlainText(line)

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
        for s in list(self.sliders.values()) + list(getattr(self, 'hair', {}).values()):
            s.setValue(0)
        for k in ('brightness', 'contrast', 'saturation', 'warmth', 'eye_color', 'eye_amount', 'eye_bright') + texproj.HAIR:
            if k in self.tex:
                self.tex[k].setValue(texproj.DEFAULTS[k])
        kind, length = self.hair_type.currentData(), self.hair_len.currentData()
        self.run([('Memilih base & rambut dari library',
                   ['fit.py', 'rank', self.photo, self.pid.text(), self.lib.text()] + (['--hairtype', kind] if kind else []) +
                   (['--hairlen', length] if length else []),
                   self._ranked)])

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
        self.hair_box.setCurrentIndex(1 if self.ranks['hairs'] else 0)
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
        self.queue[:0] = self._generate_steps()

    def _selected_hair(self):
        """Hair donor path for fit.py: when AI hair-from-photo is checked and 'bawaan base' is selected,
        supply a template donor / 'auto' so hairgen can run."""
        h = self.hair_box.currentData() or ''
        if not h and hasattr(self, 'hair_ai') and self.hair_ai.isEnabled() and self.hair_ai.value():
            h = (self.hair_box.itemData(1) if self.hair_box.count() > 1 else '') or 'auto'
        return h

    def _generate_steps(self):
        pid = self.pid.text()
        key = self._face_key()
        if key == getattr(self, '_built', None) and (WORK / f'prehair_{pid}.pkl').exists():
            return self._hair_steps(pid)
        self._pending_built = key
        args = ['fit.py', self.base_box.currentData(), self.photo, WORK, pid, self.lib.text()]
        hint = ['--hairtype', self.hair_type.currentData()] if self.hair_type.currentData() else []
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
        if self.hair_type.currentData():   # also the strands of the hair grown from the photo (hairgen.material)
            args += ['--hairtype', self.hair_type.currentData()]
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

    def open_batch(self):
        import batch
        if getattr(self, '_batch', None) is None:
            self._batch = batch.BatchDialog(self)
        self._batch.show()
        self._batch.raise_()

    def generate(self):
        if not self._ready() or self.base_box.count() == 0:
            return
        self.run(self._generate_steps())

    def next_base(self):
        if self.base_box.count() == 0:
            return self.auto()
        self.base_box.setCurrentIndex((self.base_box.currentIndex() + 1) % self.base_box.count())
        self.generate()

    def _show_preview(self, pid, reload_3d=True):
        if getattr(self, '_pending_built', None) is not None:
            self._built, self._pending_built = self._pending_built, None
        cache = WORK / f'fitcache_{pid}.npz'
        if reload_3d and cache.exists():  # live 3D views of this build, shaped by the current sliders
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
        return dst

    def open_project(self, folder=None):
        """Reopen a saved face: its work files back into work/, its photos, choices, sliders and colours in the
        GUI, the build shown in 3D / preview / texture editor, ready to edit, apply and export again."""
        import shutil
        import numpy as np
        if self.proc and self.proc.state() != QProcess.NotRunning:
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
        if self._work_files(pid) and QMessageBox.question(
                self, 'Buka proyek', lang.T('Hasil yang ada di work untuk ID ini akan diganti isi proyek. Lanjutkan?')
                + f'\nID {pid}') != QMessageBox.Yes:
            return
        for f in self._work_files(pid):
            shutil.rmtree(f) if f.is_dir() else f.unlink()
        import fnmatch
        mine = (pid, f'*_{pid}.*', f'*_{pid}_*.*')   # only this ID's work files; never a pickle, in any case or depth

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
        for box, key in ((self.hair_type, 'hair_type'), (self.hair_len, 'hair_len')):
            box.setCurrentIndex(max(0, box.findData(st.get(key) or '')))
        for group, src in ((self.sliders, st.get('sliders', {})), (getattr(self, 'hair', {}), st.get('hair', {}))):
            for k, s in group.items():
                s.setValue(int(src.get(k, 0)))
        for k, v in st.get('tex', {}).items():  # after the hair choice: its recolour must not override the saved colours
            if k in self.tex:
                self.tex[k].setValue(v)
        self._built = self._pending_built = None  # no prehair in a project: the next generate is a full one
        self._show_preview(pid)
        self.tabs.setCurrentWidget(self.preview_tab)
        msg = lang.T('Proyek dibuka:') + f' {d.name}'
        self.statusBar().showMessage(msg)
        self.log.appendPlainText(msg)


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
    app = QApplication(sys.argv)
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
