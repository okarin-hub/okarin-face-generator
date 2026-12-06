"""Generate Massal Pro (tab 02): batch face generator with full Studio parity + Live 3D QC Inspector.

Supports:
- 1 front photo, 2-4 multi-angle photos per player (folder-per-player import or per-row angle editor),
  and 2x2 / multi-view contact sheets (auto-split & classified via `fit.py prep`).
- Drag-and-drop of photos or player folders directly onto the table.
- Optional PES 2021 Player.bin (from Tab 07 Settings) + Excel / CSV / TXT auto-matching AND per-row
  instant searchable Player.bin ID lookup (while manual typing stays 100% available).
- Full Studio pipeline options: Hair Mode (Donor Library / AI Hybrid 3D), Side Fade,
  Automatic 3D Beard (--beard auto), 3D Engine (AI Depth + FLAME 2023 + 90 deg Side Solver),
  Own Eyeballs, Miniface source (3D Render vs Photo Crop), and Output mode (Project only / Export ZIP /
  Export + Install to Sider).
- Live 3D QC Inspector right pane (interactive 3D orbit + Compare Side-by-Side/Overlay + Turnaround &
  Miniface + Pop-out 3D window) with Lightroom-style keyboard QC (Up/Down + Space to Approve), 1-click
  round-trip editing in Tab 03 (3D Shape) or Tab 04 (Texture Studio) with auto-sync back into Batch,
  per-row re-run, and selective post-QC Batch Export / Install.
"""
import json
import os
import shutil
from pathlib import Path
from PySide6.QtCore import QEvent, QProcess, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QLabel, QListView, QListWidget, QListWidgetItem,
                               QMenu, QMessageBox, QProgressBar, QPushButton, QSlider, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)
import gui
import icons
import lang
import roster
import texproj
import viewport

PHOTO, ANGLES, NAME, PID, PICK_ID, STATUS, OPEN = range(7)
PHOTOS_ROLE = Qt.UserRole + 1   # list[str] of all angle photos attached to a row
DONE_ROLE = Qt.UserRole + 2     # bool: row already succeeded (for resume/skip)
PROJECT_ROLE = Qt.UserRole + 3  # str: saved project directory path
QC_ROLE = Qt.UserRole + 4       # str: '' | 'approved' | 'edited' | 'exported'
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def _list_images(folder: Path):
    """Sorted list of image file paths directly inside `folder`."""
    return [str(p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]


def _make_cam_compare_bar(view: viewport.Viewport, compact: bool = True):
    """Compact camera presets + wireframe + photo Compare bar for Batch 3D Inspector / Pop-out."""
    wrap = QWidget()
    vl = QVBoxLayout(wrap)
    vl.setContentsMargins(0, 0, 0, 0)
    vl.setSpacing(4)

    r1 = QHBoxLayout()
    r1.setSpacing(4)
    for lbl, preset in (('Depan', 'front'), ('¾', 'three_quarter'), ('L 90°', 'left'),
                        ('R 90°', 'right'), ('180°', 'back')):
        b = QPushButton(lang.T(lbl), objectName='camBtn')
        b.clicked.connect(lambda _c=False, p=preset: view.set_camera_view(p))
        r1.addWidget(b)
    b_wire = QPushButton('WIRE', objectName='camBtn', checkable=True)
    b_wire.setToolTip(lang.T('Tampilkan Jaring Mesh (Wireframe ala Blender)'))
    b_wire.toggled.connect(view.set_wireframe)
    r1.addWidget(b_wire)
    light_box = QComboBox()
    light_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    light_box.setMinimumContentsLength(6)
    light_box.setToolTip(lang.T('Pratinjau pencahayaan Fox Engine PES 2021 (Studio, Stadion Siang, Stadion Malam).'))
    for llbl, lkey in (('Studio', 'studio'), ('Siang', 'day'), ('Malam', 'night')):
        light_box.addItem(lang.T(llbl), lkey)
    light_box.currentIndexChanged.connect(lambda _i: view.set_lighting(light_box.currentData()))
    r1.addWidget(light_box)
    r1.addStretch()
    vl.addLayout(r1)

    r2 = QHBoxLayout()
    r2.setSpacing(5)
    mode = QComboBox()
    mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    mode.setMinimumContentsLength(14)
    for label, key in (('3D bebas', ('free', 0)), ('Bandingkan: berdampingan', ('side', 0)),
                       ('Bandingkan: tumpuk foto', ('overlay', 0)),
                       ('Bandingkan: berdampingan foto samping', ('side', 1)),
                       ('Bandingkan: tumpuk foto samping', ('overlay', 1))):
        mode.addItem(lang.T(label), key)
    alpha = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=50)
    alpha.setMaximumWidth(86 if compact else 140)
    alpha.setEnabled(False)

    def _apply(*_):
        key, cam = mode.currentData()
        view.set_compare(key, alpha.value() / 100, cam)
        alpha.setEnabled(key == 'overlay')

    mode.currentIndexChanged.connect(_apply)
    alpha.valueChanged.connect(_apply)
    r2.addWidget(mode, 1)
    r2.addWidget(QLabel(lang.T('Foto')))
    r2.addWidget(alpha)
    vl.addLayout(r2)
    return wrap, mode


class Popout3DDialog(QDialog):
    """Large pop-out 3D inspection window for rotating & comparing a Batch-generated player closely."""
    def __init__(self, batch_dlg, row_item, title: str, face_dir: Path, cache_path: Path, is_approved: bool):
        super().__init__(batch_dlg)
        self.batch_dlg = batch_dlg
        self.row_item = row_item
        self.setWindowTitle(lang.T('Inspeksi 3D') + f' — {title}')
        self.resize(880, 700)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        self.view = viewport.Viewport()
        self.view.setMinimumSize(560, 480)
        bar, _mode = _make_cam_compare_bar(self.view, compact=False)
        lay.addWidget(bar)
        lay.addWidget(self.view, 1)

        try:
            self.view.load(face_dir, cache_path)
            self.view.set_camera_view('front')
        except Exception as e:  # noqa: BLE001
            lay.addWidget(QLabel(f'3D preview error: {e}'))

        foot = QHBoxLayout()
        foot.setSpacing(8)
        hint = QLabel(lang.T('Putar: seret kiri · Geser: klik kanan · Zoom: roda mouse · 2× klik = reset'))
        hint.setObjectName('hint')
        foot.addWidget(hint, 1)

        self.btn_ok = QPushButton(lang.T('Lulus QC'), checkable=True, checked=is_approved, objectName='camBtn')
        icons.set_icon(self.btn_ok, 'check', role='checkable', size=14)
        self.btn_ok.toggled.connect(self._on_approve)

        b_3d = QPushButton(lang.T('Edit 3D'))
        icons.set_icon(b_3d, 'nav_shape', role='default', size=14)
        b_3d.clicked.connect(lambda: (self.accept(), self.batch_dlg._open_row_in_studio(self.row_item, 2)))

        b_tex = QPushButton(lang.T('Edit Tekstur'))
        icons.set_icon(b_tex, 'nav_editor', role='default', size=14)
        b_tex.clicked.connect(lambda: (self.accept(), self.batch_dlg._open_row_in_studio(self.row_item, 3)))

        b_close = QPushButton(lang.T('Tutup'), objectName='primary')
        b_close.clicked.connect(self.accept)

        for b in (self.btn_ok, b_3d, b_tex, b_close):
            foot.addWidget(b)
        lay.addLayout(foot)

    def _on_approve(self, on: bool):
        r = self.batch_dlg._row_of_item(self.row_item)
        if r >= 0:
            self.batch_dlg._set_row_approved(r, on)


class AngleEditorDialog(QDialog):
    """Manage 1-4 angle photos (front, 3/4, 90 deg left/right, 180 deg back, or 2x2 sheet) for one batch player."""
    def __init__(self, parent, player_name: str, photos: list):
        super().__init__(parent)
        self.setWindowTitle(lang.T('Kelola Sudut Foto') + (f' — {player_name}' if player_name else ''))
        self.resize(620, 420)
        self._photos = list(dict.fromkeys(photos))

        lay = QVBoxLayout(self)
        hint = QLabel(lang.T('Tambahkan 1 foto depan, 2–4 foto multi-sudut (depan + samping 90° kiri/kanan + belakang 180°), '
                             'atau 1 lembar contact sheet 2×2. Sudut depan & samping akan dideteksi otomatis saat Generate.'))
        hint.setWordWrap(True)
        hint.setObjectName('hint')
        lay.addWidget(hint)

        bar = QHBoxLayout()
        btn_add = QPushButton(lang.T('Tambah Foto…'), objectName='primary')
        icons.set_icon(btn_add, 'photo_plus', role='primary', size=14)
        btn_add.clicked.connect(self._add)
        btn_rm = QPushButton(lang.T('Hapus Foto'), objectName='dangerBtn')
        icons.set_icon(btn_rm, 'trash', role='danger', size=14)
        btn_rm.clicked.connect(self._remove)
        bar.addWidget(btn_add)
        bar.addWidget(btn_rm)
        bar.addStretch()
        lay.addLayout(bar)

        self.lst = QListWidget()
        self.lst.setViewMode(QListView.IconMode)
        self.lst.setResizeMode(QListView.Adjust)
        self.lst.setMovement(QListView.Static)
        self.lst.setIconSize(QSize(108, 108))
        self.lst.setGridSize(QSize(140, 146))
        self.lst.setSpacing(6)
        lay.addWidget(self.lst, 1)

        foot = QHBoxLayout()
        self.cnt_lbl = QLabel('')
        self.cnt_lbl.setObjectName('hint')
        foot.addWidget(self.cnt_lbl)
        foot.addStretch()
        b_cancel = QPushButton(lang.T('Batal'))
        b_cancel.clicked.connect(self.reject)
        b_ok = QPushButton(lang.T('Simpan Sudut'), objectName='primary')
        b_ok.clicked.connect(self._accept)
        foot.addWidget(b_cancel)
        foot.addWidget(b_ok)
        lay.addLayout(foot)
        self._refresh()

    def _refresh(self):
        self.lst.clear()
        for p in self._photos:
            pm = QPixmap(p).scaled(108, 108, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            it = QListWidgetItem(QIcon(pm), Path(p).name)
            it.setData(Qt.UserRole, p)
            it.setToolTip(p)
            self.lst.addItem(it)
        self.cnt_lbl.setText(lang.T('{n} foto terpasang').format(n=len(self._photos)))

    def _add(self):
        start = str(Path(self._photos[0]).parent) if self._photos else ''
        files = QFileDialog.getOpenFileNames(
            self, lang.T('Tambah foto sudut'), start, 'Foto (*.jpg *.jpeg *.png *.webp *.bmp)'
        )[0]
        for f in files:
            if f not in self._photos:
                self._photos.append(f)
        self._refresh()

    def _remove(self):
        row = self.lst.currentRow()
        if 0 <= row < len(self._photos):
            if len(self._photos) <= 1:
                QMessageBox.information(self, lang.T('Kelola Sudut Foto'),
                                        lang.T('Minimal harus ada 1 foto untuk setiap pemain.'))
                return
            self._photos.pop(row)
            self._refresh()

    def _accept(self):
        if not self._photos:
            return
        self.accept()

    def photos(self):
        return list(self._photos)


class BatchDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle(lang.T('Generate Massal'))
        self.resize(1340, 760)
        self.setAcceptDrops(True)
        self.proc, self.queue, self.row = None, [], None
        self._workers = []        # persistent worker pool (1 or 2 hot worker_daemon processes)
        self._worker_cfg = None   # (n_workers, threads_per_worker)
        self._slots = {}          # slot_id -> {'row', 'queue', 'ctx', 'out', 'worker'}
        self.done_ok, self.done_bad = 0, 0
        self._row_prepared = {}   # row_index -> [(path, kind_label, off_front), ...]
        self._total_todo = 0
        self._cur_ctx = None      # per-row runtime context dict
        self._mode = 'generate'   # 'generate' | 'export'
        self._insp_key = None     # (pid, mtime_ns) currently loaded in Live 3D Inspector

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        note = QLabel(lang.T('Tarik & lepas foto (1 foto depan, lembar 2×2 4-sisi) atau folder pemain (berisi 2–4 sudut per pemain). '
                             'Setelah selesai, klik baris (↑ / ↓) untuk inspeksi 3D di kanan, tekan Spasi untuk Lulus QC, atau klik Edit 3D / Edit Tekstur.'))
        note.setWordWrap(True)
        note.setObjectName('hint')
        root.addWidget(note)

        # ---- Split Workspace: Left Queue & Settings | Right Live 3D QC Inspector ----
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(6)

        left_w = QWidget()
        lay = QVBoxLayout(left_w)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(8)

        # Top Action Toolbar
        top = QHBoxLayout()
        top.setSpacing(6)
        btn_add_ph = QPushButton(lang.T('Tambah Foto…'), objectName='primary')
        icons.set_icon(btn_add_ph, 'photo_plus', role='primary', size=15)
        btn_add_ph.setToolTip(lang.T('Tambah 1 foto depan atau lembar 2×2 per pemain (bisa pilih banyak file sekaligus).'))
        btn_add_ph.clicked.connect(self.add_photos)

        btn_add_dir = QPushButton(lang.T('Tambah Folder Pemain…'))
        icons.set_icon(btn_add_dir, 'folder_open', role='default', size=15)
        btn_add_dir.setToolTip(lang.T('Pilih folder berisi subfolder per pemain (tiap subfolder berisi 1–4 foto sudut), '
                                      'atau pilih 1 folder pemain yang berisi beberapa sudut foto.'))
        btn_add_dir.clicked.connect(self.add_player_folders)

        btn_match = QPushButton(lang.T('Cocokkan ID…'))
        icons.set_icon(btn_match, 'database_search', role='default', size=15)
        btn_match.setToolTip(lang.T('Cocokkan Nama & Face ID otomatis dari Player.bin (Tab 07) atau file Excel / CSV / TXT.'))
        match_menu = QMenu(btn_match)
        act_pb = match_menu.addAction(lang.T('Cocokkan dari Player.bin (Tab 07)'))
        act_pb.triggered.connect(self.match_from_settings_player_bin)
        act_file = match_menu.addAction(lang.T('Muat file lain (Player.bin / Excel / CSV)…'))
        act_file.triggered.connect(self.load_list)
        btn_match.setMenu(match_menu)

        btn_rm = QPushButton(lang.T('Hapus Baris'), objectName='dangerBtn')
        icons.set_icon(btn_rm, 'trash', role='danger', size=14)
        btn_rm.clicked.connect(self.remove_rows)

        for b in (btn_add_ph, btn_add_dir, btn_match, btn_rm):
            top.addWidget(b)
        top.addStretch()
        lay.addLayout(top)

        # Studio Pipeline Options Card
        opt_card = QFrame(objectName='studioCard')
        ocl = QVBoxLayout(opt_card)
        ocl.setContentsMargins(10, 7, 10, 7)
        ocl.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel(lang.T('Mode rambut:')))
        self.hair_mode_box = QComboBox()
        for label, val in (('Donor Library', 0), ('AI Hybrid 3D ★', 2)):
            self.hair_mode_box.addItem(lang.T(label), val)
        init_hg = main.tex['hair_gen'].value() if hasattr(main, 'tex') and 'hair_gen' in main.tex else 2
        self.hair_mode_box.setCurrentIndex(max(0, self.hair_mode_box.findData(init_hg)))
        row1.addWidget(self.hair_mode_box)

        row1.addWidget(QLabel(lang.T('Fade samping:')))
        self.fade_box = QComboBox()
        for flbl in ('Otomatis (dari foto)', 'Mati (tanpa fade)', 'Low Taper Fade', 'Mid Taper Fade', 'High Taper Fade'):
            self.fade_box.addItem(lang.T(flbl))
        init_fade = main.tex['hair_fade'].value() if hasattr(main, 'tex') and 'hair_fade' in main.tex else 0
        self.fade_box.setCurrentIndex(max(0, min(4, int(init_fade))))
        self.fade_box.setEnabled(self.hair_mode_box.currentData() == 2)
        self.hair_mode_box.currentIndexChanged.connect(
            lambda _i: self.fade_box.setEnabled(self.hair_mode_box.currentData() == 2)
        )
        row1.addWidget(self.fade_box)

        self.chk_beard3d = QCheckBox(lang.T('Jenggot 3D'))
        self.chk_beard3d.setChecked(True)
        self.chk_beard3d.setToolTip(lang.T('Jika foto berjenggot/berkumis, otomatis pilih & pasang helai jenggot 3D terbaik (sama seperti Tab 02).'))
        row1.addWidget(self.chk_beard3d)

        self.chk_3d_engine = QCheckBox(lang.T('Engine 3D AI'))
        self.chk_3d_engine.setChecked(True)
        self.chk_3d_engine.setToolTip(lang.T('Aktifkan seluruh mesin bentuk 3D (Depth Anything V2, FLAME 2023, dan solver profil 90° Huber).'))
        row1.addWidget(self.chk_3d_engine)

        self.chk_own_eyes = QCheckBox(lang.T('Mata sendiri'))
        self.chk_own_eyes.setToolTip(lang.T('Wajah membawa bola mata sendiri (warna iris penuh).'))
        init_eyes = bool(main.tex['own_eyes'].value()) if hasattr(main, 'tex') and 'own_eyes' in main.tex else False
        self.chk_own_eyes.setChecked(init_eyes)
        row1.addWidget(self.chk_own_eyes)

        self.chk_hair_mv = QCheckBox(lang.T('Rambut 90°/180°'))
        self.chk_hair_mv.setChecked(False)
        self.chk_hair_mv.setToolTip(lang.T('Opsional (MATI bawaan): aktifkan khusus rambut gondrong/mullet/ponytail yang punya foto samping/belakang.'))
        row1.addWidget(self.chk_hair_mv)
        self.chk_hair_rb = QCheckBox(lang.T('Rambut kualitas tinggi'))
        self.chk_hair_rb.setChecked(False)
        self.chk_hair_rb.setToolTip(lang.T('AI Hybrid 3D: kandidat rambut teratas dibuat semua, juga rambut rakitan; yang siluetnya paling mirip foto dipakai, lalu poni, volume & ekornya dibentuk ke foto (+±2 menit per wajah).'))
        row1.addWidget(self.chk_hair_rb)
        row1.addStretch()
        ocl.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel(lang.T('Setelah selesai:')))
        self.output_mode = QComboBox()
        self.output_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.output_mode.setMinimumContentsLength(20)
        self.output_mode.addItem(lang.T('Simpan Proyek saja (proyek\\)'), 0)
        self.output_mode.addItem(lang.T('Simpan Proyek + Export ZIP (HASIL\\)'), 1)
        self.output_mode.addItem(lang.T('Simpan Proyek + Export & Install ke Game (Sider)'), 2)
        row2.addWidget(self.output_mode)

        # Hidden backward-compatible checkbox synced with output_mode == 2
        self.install = QCheckBox()
        self.install.hide()
        self.install.toggled.connect(lambda on: self.output_mode.setCurrentIndex(2 if on else 0))
        self.output_mode.currentIndexChanged.connect(
            lambda _i: (self.install.blockSignals(True),
                        self.install.setChecked(self.output_mode.currentData() == 2),
                        self.install.blockSignals(False))
        )

        row2.addWidget(QLabel(lang.T('Miniface:')))
        self.mini_mode = QComboBox()
        self.mini_mode.addItem(lang.T('Render sistem (3D)'), 'render')
        self.mini_mode.addItem(lang.T('Potongan foto asli'), 'photo')
        init_mini = main.s.get('mini_source', 'render') if hasattr(main, 's') else 'render'
        self.mini_mode.setCurrentIndex(1 if init_mini == 'photo' else 0)
        row2.addWidget(self.mini_mode)

        row2.addWidget(QLabel(lang.T('Paralel:')))
        self.workers_box = QComboBox()
        self.workers_box.addItem(lang.T('1 worker'), 1)
        self.workers_box.addItem(lang.T('2 worker ★'), 2)
        self.workers_box.setToolTip(lang.T('1 worker: hemat RAM (model AI tetap hangat di RAM). '
                                           '2 worker ★: proses 2 pemain sekaligus (~2× lebih cepat, butuh RAM ≥ 8 GB).'))
        row2.addWidget(self.workers_box)

        self.chk_skip_done = QCheckBox(lang.T('Lewati Selesai'))
        self.chk_skip_done.setChecked(True)
        self.chk_skip_done.setToolTip(lang.T('Saat klik Generate lagi, baris berstatus Selesai tidak diulang (cocok untuk melanjutkan antrean).'))
        row2.addWidget(self.chk_skip_done)
        row2.addStretch()
        ocl.addLayout(row2)
        lay.addWidget(opt_card)

        # Main Batch Queue Table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            lang.T('Foto / Folder'),
            lang.T('Sudut'),
            lang.T('Nama pemain'),
            lang.T('Face ID'),
            '',
            lang.T('Status'),
            '',
        ])
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(PHOTO, QHeaderView.Stretch)
        hdr.setSectionResizeMode(ANGLES, QHeaderView.Fixed)
        hdr.setSectionResizeMode(NAME, QHeaderView.Interactive)
        hdr.setSectionResizeMode(PID, QHeaderView.Fixed)
        hdr.setSectionResizeMode(PICK_ID, QHeaderView.Fixed)
        hdr.setSectionResizeMode(STATUS, QHeaderView.Fixed)
        hdr.setSectionResizeMode(OPEN, QHeaderView.Fixed)
        self.table.setColumnWidth(ANGLES, 88)
        self.table.setColumnWidth(NAME, 175)
        self.table.setColumnWidth(PID, 98)
        self.table.setColumnWidth(PICK_ID, 38)
        self.table.setColumnWidth(STATUS, 138)
        self.table.setColumnWidth(OPEN, 74)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setDefaultSectionSize(50)
        self.table.setIconSize(QSize(42, 42))
        self.table.currentCellChanged.connect(lambda r, _c, _pr, _pc: self._inspect_row(r))
        self.table.itemChanged.connect(lambda it: it.column() in (NAME, PID) and it.row() == self.table.currentRow()
                                       and self._inspect_row(it.row(), force=False))
        self.table.installEventFilter(self)
        lay.addWidget(self.table, 1)

        split.addWidget(left_w)

        # ---- Right Pane: Live 3D QC Inspector Card ----
        insp_card = QFrame(objectName='studioCard')
        insp_card.setMinimumWidth(400)
        il = QVBoxLayout(insp_card)
        il.setContentsMargins(10, 8, 10, 10)
        il.setSpacing(6)

        ihdr = QHBoxLayout()
        ihdr.setSpacing(6)
        self.insp_title = QLabel(lang.T('INSPEKSI 3D & QC'), objectName='sectionTag')
        self.insp_badge = QLabel(lang.T('Belum dipilih'), objectName='playerPill')
        self.btn_popout = QPushButton(lang.T('Perbesar 3D'), objectName='camBtn')
        icons.set_icon(self.btn_popout, 'maximize', role='default', size=14)
        self.btn_popout.setToolTip(lang.T('Buka jendela pop-up 3D ukuran besar untuk memutar & membandingkan wajah lebih leluasa.'))
        self.btn_popout.setEnabled(False)
        self.btn_popout.clicked.connect(self._open_popout_3d)
        ihdr.addWidget(self.insp_title, 1)
        ihdr.addWidget(self.insp_badge)
        ihdr.addWidget(self.btn_popout)
        il.addLayout(ihdr)

        self.insp_tabs = QTabWidget()
        self.insp_tabs.tabBar().setExpanding(True)

        # Inspector Tab 0: Live 3D Viewport
        tab_3d = QWidget()
        t3l = QVBoxLayout(tab_3d)
        t3l.setContentsMargins(4, 6, 4, 4)
        t3l.setSpacing(6)
        self.insp_stack = QStackedWidget()

        empty_w = QLabel(lang.T('Pilih baris berstatus Selesai untuk memutar hasil 3D secara langsung di sini.\n\n'
                                '• Seret kiri = putar 360° · Roda = zoom · Klik kanan = geser\n'
                                '• Panah ↑ / ↓ = pindah pemain cepat\n'
                                '• Spasi = tandai Lulus QC'))
        empty_w.setAlignment(Qt.AlignCenter)
        empty_w.setWordWrap(True)
        empty_w.setObjectName('hint')
        self.insp_stack.addWidget(empty_w)

        live_w = QWidget()
        ll = QVBoxLayout(live_w)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(5)
        self.insp_view = viewport.Viewport()
        self.insp_view.setMinimumSize(300, 300)
        cam_bar, self._insp_cmp_mode = _make_cam_compare_bar(self.insp_view, compact=True)
        ll.addWidget(cam_bar)
        ll.addWidget(self.insp_view, 1)
        self.insp_stack.addWidget(live_w)
        t3l.addWidget(self.insp_stack, 1)
        self.insp_tabs.addTab(tab_3d, lang.T('3D Live'))

        # Inspector Tab 1: Turnaround & Miniface
        tab_2d = QWidget()
        t2l = QVBoxLayout(tab_2d)
        t2l.setContentsMargins(6, 6, 6, 6)
        t2l.setSpacing(6)
        self.insp_turnaround = gui.FitLabel(lang.T('Belum ada preview turnaround.'))
        self.insp_turnaround.setMinimumHeight(210)
        t2l.addWidget(self.insp_turnaround, 1)
        mrow = QHBoxLayout()
        mrow.setSpacing(8)
        self.insp_mini_3d = QLabel(lang.T('Miniface 3D'))
        self.insp_mini_ph = QLabel(lang.T('Miniface Foto'))
        for ml in (self.insp_mini_3d, self.insp_mini_ph):
            ml.setFixedSize(130, 130)
            ml.setAlignment(Qt.AlignCenter)
            ml.setStyleSheet('background: #141822; border: 1px solid #282f40; border-radius: 7px;')
            mrow.addWidget(ml)
        t2l.addLayout(mrow)
        self.insp_tabs.addTab(tab_2d, lang.T('Turnaround · Miniface'))
        il.addWidget(self.insp_tabs, 1)

        # 4-Button QC Action Bar (Approve · Edit 3D · Edit Texture · Re-run Row)
        qc_row1 = QHBoxLayout()
        qc_row1.setSpacing(6)
        self.btn_qc_ok = QPushButton(lang.T('Lulus QC'), checkable=True, objectName='camBtn')
        icons.set_icon(self.btn_qc_ok, 'check', role='checkable', size=15)
        self.btn_qc_ok.setMinimumHeight(32)
        self.btn_qc_ok.setToolTip(lang.T('Tandai pemain ini Lulus QC & siap untuk Export massal (pintasan: Spasi di tabel).'))
        self.btn_qc_ok.clicked.connect(lambda checked: self._set_row_approved(self.table.currentRow(), checked))

        self.btn_qc_rerun = QPushButton(lang.T('Ulang Baris'))
        icons.set_icon(self.btn_qc_rerun, 'refresh', role='default', size=14)
        self.btn_qc_rerun.setMinimumHeight(32)
        self.btn_qc_rerun.setToolTip(lang.T('Generate ulang khusus baris pemain ini saja (mengikuti sudut & pengaturan saat ini).'))
        self.btn_qc_rerun.clicked.connect(self._rerun_selected_row)
        self.btn_qc_mirror = QPushButton(lang.T('↔ Mirror Rambut'), objectName='camBtn')
        self.btn_qc_mirror.setMinimumHeight(32)
        self.btn_qc_mirror.clicked.connect(self._mirror_row_hair)
        qc_row1.addWidget(self.btn_qc_ok, 1)
        qc_row1.addWidget(self.btn_qc_rerun, 1)
        qc_row1.addWidget(self.btn_qc_mirror, 1)
        il.addLayout(qc_row1)

        qc_row2 = QHBoxLayout()
        qc_row2.setSpacing(6)
        self.btn_qc_3d = QPushButton(lang.T('Edit 3D (Tab 03)'))
        icons.set_icon(self.btn_qc_3d, 'nav_shape', role='default', size=15)
        self.btn_qc_3d.setMinimumHeight(32)
        self.btn_qc_3d.setToolTip(lang.T('Buka langsung di Tab 03 Bentuk & Tekstur (sculpt, slider, rambut, jenggot). Simpan/TERAPKAN otomatis tersinkron ke Batch.'))
        self.btn_qc_3d.clicked.connect(lambda: self._open_selected_in_studio(2))

        self.btn_qc_tex = QPushButton(lang.T('Edit Tekstur (Tab 04)'))
        icons.set_icon(self.btn_qc_tex, 'nav_editor', role='default', size=15)
        self.btn_qc_tex.setMinimumHeight(32)
        self.btn_qc_tex.setToolTip(lang.T('Buka langsung di Tab 04 Editor Tekstur UV & Tato (Clone Stamp, Smooth, Tato, Janggut). SIMPAN EDITAN otomatis tersinkron ke Batch.'))
        self.btn_qc_tex.clicked.connect(lambda: self._open_selected_in_studio(3))
        qc_row2.addWidget(self.btn_qc_3d, 1)
        qc_row2.addWidget(self.btn_qc_tex, 1)
        il.addLayout(qc_row2)

        # Dual-Mode hair ("Kualitas tinggi"): use this row's Non-Rakit or Rakit build, as Tab 03 / Tab 05 do
        self.insp_var_row = QWidget()
        vrl = QHBoxLayout(self.insp_var_row)
        vrl.setContentsMargins(0, 0, 0, 0)
        vrl.setSpacing(6)
        self.insp_var_btns = {}
        for tag, title in (('nonrakit', 'Non-Rakit'), ('rakit', 'Rakit (AI)')):
            b = QPushButton(lang.T(title), checkable=True, objectName='camBtn')
            b.setMinimumHeight(30)
            b.clicked.connect(lambda _c=False, t=tag: self._select_row_variant(t))
            vrl.addWidget(b, 1)
            self.insp_var_btns[tag] = b
        self.insp_var_row.hide()
        il.addWidget(self.insp_var_row)

        for b in (self.btn_qc_ok, self.btn_qc_3d, self.btn_qc_tex, self.btn_qc_rerun, self.btn_qc_mirror):
            b.setEnabled(False)

        split.addWidget(insp_card)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([830, 470])
        root.addWidget(split, 1)

        # ---- Progress Bar & Bottom Action Row ----
        self.progress = QProgressBar()
        self.progress.setFixedHeight(16)
        self.progress.setTextVisible(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat(lang.T('Siap'))
        root.addWidget(self.progress)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self.summary = QLabel('')
        self.summary.setObjectName('hint')
        bottom.addWidget(self.summary, 1)

        self.btn_export_qc = QPushButton(lang.T('Export Lulus QC (0)'))
        icons.set_icon(self.btn_export_qc, 'export', role='default', size=15)
        self.btn_export_qc.setMinimumHeight(34)
        self.btn_export_qc.setEnabled(False)
        self.btn_export_qc.setToolTip(lang.T('Export / Install massal semua pemain yang sudah ditandai Lulus QC (atau semua yang Selesai).'))
        exp_menu = QMenu(self.btn_export_qc)
        self._act_exp_zip = exp_menu.addAction(lang.T('Export ZIP ke HASIL\\'))
        self._act_exp_zip.triggered.connect(lambda: self.start_export_qc(install=False))
        self._act_exp_sider = exp_menu.addAction(lang.T('Export & Install ke Game (Sider)'))
        self._act_exp_sider.triggered.connect(lambda: self.start_export_qc(install=True))
        self.btn_export_qc.setMenu(exp_menu)

        self.btn_stop = QPushButton(lang.T('Hentikan'))
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_stop.setEnabled(False)

        self.btn_run = QPushButton(lang.T('GENERATE SEMUA'), objectName='primary')
        icons.set_icon(self.btn_run, 'bolt', role='primary', size=16)
        self.btn_run.setMinimumHeight(36)
        self.btn_run.clicked.connect(lambda _c=False: self.start())

        bottom.addWidget(self.btn_export_qc)
        bottom.addWidget(self.btn_stop)
        bottom.addWidget(self.btn_run)
        root.addLayout(bottom)

    # ---- Keyboard QC Shortcut (Space = Approve) & Drag-Drop ----------------------------
    def eventFilter(self, obj, ev):
        if obj is self.table and ev.type() == QEvent.KeyPress and ev.key() == Qt.Key_Space:
            r = self.table.currentRow()
            if r >= 0 and self.table.item(r, PHOTO) and self.table.item(r, PHOTO).data(DONE_ROLE):
                cur = self.table.item(r, PHOTO).data(QC_ROLE) == 'approved'
                self._set_row_approved(r, not cur)
                return True
        return super().eventFilter(obj, ev)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        files, dirs = [], []
        for u in e.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_dir():
                dirs.append(p)
            elif p.is_file() and p.suffix.lower() in IMG_EXTS:
                files.append(str(p))
        for d in dirs:
            self._import_folder(d)
        if files:
            self._add_photo_paths(files)

    # ---- Rows & Multi-Angle Helpers ----------------------------------------------------
    def _row(self, photo, name='', pid='', auto_match=False):
        """Add one player row. `photo` may be a single file path or a list of 1-4 angle photo paths."""
        plist = [str(p) for p in photo] if isinstance(photo, (list, tuple)) else [str(photo)]
        plist = list(dict.fromkeys(plist))
        if not plist:
            return -1
        lead = plist[0]
        r = self.table.rowCount()
        self.table.insertRow(r)

        disp_name = name or (Path(lead).parent.name if len(plist) > 1 else Path(lead).stem)
        it = QTableWidgetItem(
            QIcon(QPixmap(lead).scaled(42, 42, Qt.KeepAspectRatio, Qt.SmoothTransformation)),
            Path(lead).name if len(plist) == 1 else f'{Path(lead).parent.name}/ ({len(plist)} file)'
        )
        it.setData(Qt.UserRole, lead)
        it.setData(PHOTOS_ROLE, plist)
        it.setData(DONE_ROLE, False)
        it.setData(PROJECT_ROLE, '')
        it.setData(QC_ROLE, '')
        it.setToolTip('\n'.join(plist))
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, PHOTO, it)

        b_ang = QPushButton(self._angle_label(len(plist)), objectName='camBtn')
        b_ang.setFixedHeight(30)
        b_ang.setToolTip(lang.T('Klik untuk menambah / menghapus sudut foto pemain ini (depan, ¾, 90° kiri/kanan, 180° belakang).'))
        b_ang.clicked.connect(lambda _c=False, item=it: self._edit_row_angles(item))
        ang_wrap = QWidget()
        al = QHBoxLayout(ang_wrap)
        al.setContentsMargins(5, 0, 5, 0)
        al.setAlignment(Qt.AlignCenter)
        al.addWidget(b_ang)
        self.table.setCellWidget(r, ANGLES, ang_wrap)

        self.table.setItem(r, NAME, QTableWidgetItem(disp_name))
        self.table.setItem(r, PID, QTableWidgetItem(str(pid or '')))

        b_pick = QToolButton()
        icons.set_icon(b_pick, 'search', role='default', size=14)
        b_pick.setToolTip(lang.T('Cari & pilih Face ID pemain ini dari Player.bin'))
        b_pick.setFixedSize(28, 28)
        b_pick.clicked.connect(lambda _c=False, item=it: self._pick_row_id(item))
        wrap = QWidget()
        wl = QHBoxLayout(wrap)
        wl.setContentsMargins(4, 0, 4, 0)
        wl.setAlignment(Qt.AlignCenter)
        wl.addWidget(b_pick)
        self.table.setCellWidget(r, PICK_ID, wrap)

        st = QTableWidgetItem(lang.T('Menunggu'))
        st.setFlags(st.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, STATUS, st)

        if auto_match and not str(pid or '').strip():
            self._autofill_row_from_player_bin(r)
        return r

    @staticmethod
    def _angle_label(n: int, split: bool = False) -> str:
        if split:
            return lang.T('{n} sudut ★').format(n=n)
        return lang.T('1 foto') if n == 1 else lang.T('{n} sudut').format(n=n)

    def _row_of_item(self, item):
        return self.table.row(item) if item is not None else -1

    def row_photos(self, r: int) -> list:
        it = self.table.item(r, PHOTO)
        if it is None:
            return []
        pl = it.data(PHOTOS_ROLE)
        if isinstance(pl, list) and pl:
            return list(pl)
        lead = it.data(Qt.UserRole)
        return [lead] if lead else []

    def photos(self):
        """Primary photo path per row (backward compatible)."""
        return [self.table.item(r, PHOTO).data(Qt.UserRole) for r in range(self.table.rowCount())]

    def _active_rows(self):
        return {s['row'] for s in self._slots.values() if s.get('row') is not None}

    def _sync_active_row(self):
        act = self._active_rows()
        self.row = min(act) if act else None

    def _edit_row_angles(self, photo_item):
        r = self._row_of_item(photo_item)
        if r < 0 or r in self._active_rows():
            return
        cur = self.row_photos(r)
        nm = self.table.item(r, NAME).text().strip()
        dlg = AngleEditorDialog(self, nm, cur)
        if dlg.exec() == QDialog.Accepted:
            new_list = dlg.photos()
            lead = new_list[0]
            photo_item.setIcon(QIcon(QPixmap(lead).scaled(42, 42, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
            photo_item.setText(Path(lead).name if len(new_list) == 1 else f'{Path(lead).name} (+{len(new_list) - 1})')
            photo_item.setData(Qt.UserRole, lead)
            photo_item.setData(PHOTOS_ROLE, new_list)
            photo_item.setData(DONE_ROLE, False)
            photo_item.setData(QC_ROLE, '')
            photo_item.setToolTip('\n'.join(new_list))
            cell_w = self.table.cellWidget(r, ANGLES)
            btn = cell_w if isinstance(cell_w, QPushButton) else (cell_w.findChild(QPushButton) if cell_w else None)
            if isinstance(btn, QPushButton):
                btn.setText(self._angle_label(len(new_list)))
            self._status(r, 'Menunggu')
            self._refresh_export_qc_btn()

    def _pick_row_id(self, photo_item):
        r = self._row_of_item(photo_item)
        if r < 0 or r in self._active_rows():
            return
        seed = self.table.item(r, NAME).text().strip() or Path(photo_item.data(Qt.UserRole)).stem
        pl = self.main.pick_player_dialog(initial_query=seed, parent=self)
        if pl:
            self.table.item(r, NAME).setText(pl['name'])
            self.table.item(r, PID).setText(pl['id'])

    def _autofill_row_from_player_bin(self, r: int):
        if not hasattr(self.main, '_load_player_db'):
            return
        players = self.main._load_player_db(silent=True)
        if not players:
            return
        nm = self.table.item(r, NAME).text().strip()
        lead = self.table.item(r, PHOTO).data(Qt.UserRole)
        for cand in (nm, lead):
            if not cand:
                continue
            pl = roster.best_match_one(players, cand)
            if pl:
                self.table.item(r, NAME).setText(pl['name'])
                self.table.item(r, PID).setText(pl['id'])
                return

    def _add_photo_paths(self, paths):
        have = set(self.photos())
        added = 0
        for p in paths:
            if p not in have:
                self._row(p, auto_match=True)
                have.add(p)
                added += 1
        if added:
            self.summary.setText(lang.T('{n} pemain di antrean.').format(n=self.table.rowCount()))

    def add_photos(self):
        paths = QFileDialog.getOpenFileNames(
            self, lang.T('Tambah foto'), '', 'Foto (*.jpg *.jpeg *.png *.webp *.bmp)'
        )[0]
        self._add_photo_paths(paths)

    def _import_folder(self, root: Path):
        """Import either a squad folder (each subfolder = 1 multi-angle player) or a single player folder."""
        subdirs = [d for d in sorted(root.iterdir()) if d.is_dir()]
        sub_players = [(d.name, _list_images(d)) for d in subdirs]
        sub_players = [(nm, imgs) for nm, imgs in sub_players if imgs]
        have = set(self.photos())
        added = 0
        if sub_players:
            for nm, imgs in sub_players:
                if imgs[0] not in have:
                    self._row(imgs, name=nm, auto_match=True)
                    have.add(imgs[0])
                    added += 1
        else:
            imgs = _list_images(root)
            if imgs and imgs[0] not in have:
                self._row(imgs, name=root.name, auto_match=True)
                added += 1
        return added

    def add_player_folders(self):
        d = QFileDialog.getExistingDirectory(self, lang.T('Pilih folder pemain (atau folder berisi subfolder per pemain)'))
        if not d:
            return
        added = self._import_folder(Path(d))
        if added:
            self.summary.setText(lang.T('{n} pemain di antrean ({a} ditambahkan dari folder).')
                                 .format(n=self.table.rowCount(), a=added))
        else:
            QMessageBox.information(self, lang.T('Tambah Folder Pemain'),
                                    lang.T('Tidak ada foto baru yang ditemukan di folder tersebut.'))

    def remove_rows(self):
        act = self._active_rows()
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            if r not in act:
                self.table.removeRow(r)
        self.summary.setText(lang.T('{n} pemain di antrean.').format(n=self.table.rowCount()))
        self._refresh_export_qc_btn()
        self._inspect_row(self.table.currentRow(), force=True)

    def _apply_roster_players(self, players):
        if not self.table.rowCount():
            QMessageBox.information(self, 'Player.bin / Excel / CSV',
                                    lang.T('Tambahkan foto atau folder pemain ke tabel dulu sebelum mencocokkan ID.'))
            return
        keys, row_by_key = [], {}
        for r in range(self.table.rowCount()):
            nm = self.table.item(r, NAME).text().strip()
            ph = self.table.item(r, PHOTO).data(Qt.UserRole)
            k = nm or Path(ph).stem
            if k in row_by_key:
                k = ph
            keys.append(k)
            row_by_key[k] = r
        found = roster.match(players, keys)
        matched = 0
        for k, pl in found.items():
            r = row_by_key[k]
            self.table.item(r, NAME).setText(pl['name'])
            self.table.item(r, PID).setText(pl['id'])
            matched += 1
        QMessageBox.information(
            self, 'Player.bin / Excel / CSV',
            lang.T('{n} pemain di daftar, {m} dari {k} baris cocok (nama & ID terisi).')
            .format(n=f'{len(players):,}', m=matched, k=self.table.rowCount()),
        )

    def match_from_settings_player_bin(self):
        players = self.main._load_player_db(silent=False) if hasattr(self.main, '_load_player_db') else None
        if players is None:
            if hasattr(self.main, 'player_bin') and not self.main.player_bin.text().strip():
                if QMessageBox.question(
                        self, lang.T('Pilih Player.bin'),
                        lang.T('File Player.bin belum diatur di Tab 07 Pengaturan.\n'
                               'Mau pilih file Player.bin patch Anda sekarang?')) == QMessageBox.Yes:
                    self.main._browse_player_bin()
                    players = self.main._load_player_db(silent=False)
            if players is None:
                return
        self._apply_roster_players(players)

    def load_list(self):
        start_dir = self.main.s.get('player_bin', '') if hasattr(self.main, 's') else ''
        f = QFileDialog.getOpenFileName(
            self, lang.T('Daftar pemain (Player.bin / Excel / CSV)'), start_dir,
            'Daftar (*.bin *.xlsx *.csv *.txt)'
        )[0]
        if not f:
            return
        try:
            players = roster.read(f)
        except (OSError, ValueError, KeyError, IndexError) as e:
            QMessageBox.warning(self, 'Player.bin / Excel / CSV', lang.T('Daftar tidak bisa dibaca:') + f'\n{e}')
            return
        self._apply_roster_players(players)

    # ---- Live 3D QC Inspector & Studio Round-Trip --------------------------------------
    def _row_work_root(self, r: int):
        """Return (work_root Path, pid str) holding this row's built face & preview files."""
        if r < 0 or r >= self.table.rowCount():
            return None, ''
        it = self.table.item(r, PHOTO)
        pid = self.table.item(r, PID).text().strip()
        if not pid:
            return None, ''
        pdir = it.data(PROJECT_ROLE) if it else ''
        if pdir:
            pw = Path(pdir) / 'work'
            if (pw / pid / '#Win' / 'face.fpk').exists() and (pw / f'fitcache_{pid}.npz').exists():
                return pw, pid
        if (gui.WORK / pid / '#Win' / 'face.fpk').exists() and (gui.WORK / f'fitcache_{pid}.npz').exists():
            return gui.WORK, pid
        return None, pid

    def _inspect_row(self, r: int, force: bool = False):
        """Load the clicked row into the right-hand Live 3D & Turnaround QC Inspector (read-only)."""
        self.insp_var_row.hide()
        if r < 0 or r >= self.table.rowCount():
            self.insp_title.setText(lang.T('INSPEKSI 3D & QC'))
            self.insp_badge.setText(lang.T('Belum dipilih'))
            self.insp_stack.setCurrentIndex(0)
            for b in (self.btn_popout, self.btn_qc_ok, self.btn_qc_3d, self.btn_qc_tex, self.btn_qc_rerun,
                      self.btn_qc_mirror):
                b.setEnabled(False)
            self._insp_key = None
            return

        it = self.table.item(r, PHOTO)
        nm = self.table.item(r, NAME).text().strip() or '—'
        pid = self.table.item(r, PID).text().strip() or '—'
        done = bool(it.data(DONE_ROLE))
        qc = it.data(QC_ROLE) or ''
        self.insp_title.setText(f'{nm}  ·  ID {pid}')
        self.btn_qc_rerun.setEnabled(self.row is None)

        qc_labels = {
            'approved': ('✔ Lulus QC', 'statusOk'),
            'exported': ('✔ Ter-export', 'statusOk'),
            'edited': ('✎ Diedit', 'statusWarn'),
        }
        if qc in qc_labels:
            blbl, bobj = qc_labels[qc]
        elif done:
            blbl, bobj = ('Selesai', 'playerPill')
        else:
            blbl, bobj = (self.table.item(r, STATUS).text(), 'playerPill')
        self.insp_badge.setText(lang.T(blbl))
        self.insp_badge.setObjectName(bobj)
        self.insp_badge.style().unpolish(self.insp_badge)
        self.insp_badge.style().polish(self.insp_badge)

        self.btn_qc_ok.blockSignals(True)
        self.btn_qc_ok.setChecked(qc in ('approved', 'exported'))
        self.btn_qc_ok.blockSignals(False)

        wroot, wpid = self._row_work_root(r)
        ready = done and (wroot is not None)
        for b in (self.btn_popout, self.btn_qc_ok, self.btn_qc_3d, self.btn_qc_tex):
            b.setEnabled(ready)
        why = self._row_mirror_block(r) if ready else 'Belum ada preview. Jalankan Generate dulu.'
        self.btn_qc_mirror.setEnabled(not why)
        self.btn_qc_mirror.setToolTip(lang.T(why or 'Balik arah belahan / sisiran rambut kiri ↔ kanan pada hasil saat ini'))

        if not ready:
            self.insp_stack.setCurrentIndex(0)
            self.insp_turnaround.setPixmap(QPixmap())
            self.insp_turnaround.setText(lang.T('Belum ada preview. Jalankan Generate dulu.'))
            self.insp_mini_3d.setPixmap(QPixmap())
            self.insp_mini_3d.setText(lang.T('Miniface 3D'))
            self.insp_mini_ph.setPixmap(QPixmap())
            self.insp_mini_ph.setText(lang.T('Miniface Foto'))
            self._insp_key = None
            return

        self._refresh_row_variants(wroot, wpid)
        fpk_p = wroot / wpid / '#Win' / 'face.fpk'
        cache_p = wroot / f'fitcache_{wpid}.npz'
        key = (str(fpk_p), fpk_p.stat().st_mtime_ns if fpk_p.exists() else 0)
        if force or key != self._insp_key:
            self._insp_key = key
            try:
                self.insp_view.load(wroot / wpid, cache_p)
                self.insp_view.set_camera_view('front')
                if hasattr(self, '_insp_cmp_mode'):
                    self._insp_cmp_mode.setCurrentIndex(0)
                self.insp_stack.setCurrentIndex(1)
            except Exception:  # noqa: BLE001 (dummy fpk in headless tests)
                self.insp_stack.setCurrentIndex(0)

            prev = wroot / f'preview_{wpid}.png'
            if prev.exists():
                self.insp_turnaround.set_image(prev)
            else:
                self.insp_turnaround.setPixmap(QPixmap())
                self.insp_turnaround.setText(lang.T('Belum ada preview turnaround.'))
            m3d = wroot / f'mini_{wpid}.png'
            mph = wroot / f'miniphoto_{wpid}.png'
            if m3d.exists():
                self.insp_mini_3d.setPixmap(QPixmap(str(m3d)).scaled(124, 124, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                self.insp_mini_3d.setPixmap(QPixmap())
                self.insp_mini_3d.setText(lang.T('Miniface 3D'))
            if mph.exists():
                self.insp_mini_ph.setPixmap(QPixmap(str(mph)).scaled(124, 124, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                self.insp_mini_ph.setPixmap(QPixmap())
                self.insp_mini_ph.setText(lang.T('Miniface Foto'))

    def _refresh_row_variants(self, wroot: Path, pid: str):
        """The Non-Rakit / Rakit buttons, shown when this row's face was built both ways (variants_<id>.json)."""
        try:
            meta = json.loads((wroot / f'variants_{pid}.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        if not ({'nonrakit', 'rakit'} <= set(meta.get('variants') or {})):
            return
        for tag, b in self.insp_var_btns.items():
            b.setChecked(meta.get('active', 'rakit') == tag)
        self.insp_var_row.show()

    def _select_row_variant(self, tag: str):
        """Make the row's Non-Rakit or Rakit build its active face, then render the preview and miniface again
        (export reads the miniface)."""
        r = self.table.currentRow()
        wroot, pid = self._row_work_root(r)
        if wroot is None:
            return
        if self.row is not None or self.main.queue or self.main._is_busy_proc():
            self.main.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
        else:
            in_step = wroot != gui.WORK and _same_face(pid, wroot.parent)
            if gui._switch_work_variant(wroot, pid, tag):
                if in_step:   # the batch's own work copy follows, so Mirror still finds it in step with the project
                    gui._switch_work_variant(gui.WORK, pid, tag)
                self.main.run([('Merender preview', ['portrait.py', wroot / pid, wroot / f'preview_{pid}.png',
                                                     wroot / f'mini_{pid}.png'],
                                lambda _o: self.refresh_selected_preview())])
        self._inspect_row(r, force=True)

    def _row_mirror_block(self, r: int) -> str:
        """Why Mirror cannot run on this row ('' = it can). It runs `fit.py mirror` on gui.WORK, which holds the
        face's prehair_<id>.pkl: only while WORK's face is the project's, and only for a project the batch wrote. A
        Studio save carries slider / texture / colour edits this mirror would drop (Tab 03 has its own Mirror)."""
        it = self.table.item(r, PHOTO)
        pid = self.table.item(r, PID).text().strip()
        proj = it.data(PROJECT_ROLE) if it else ''
        if not (proj and pid and it.data(DONE_ROLE)):
            return 'Belum ada preview. Jalankan Generate dulu.'
        if not ((gui.WORK / f'prehair_{pid}.pkl').exists() and _same_face(pid, Path(proj))):
            return 'Cache hilang: Ulang Baris dulu.'
        try:
            state = json.loads((Path(proj) / gui.PROJECT_FILE).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return 'Cache hilang: Ulang Baris dulu.'
        if state.get('sliders') != {}:   # batch.write_project writes none; a Studio save lists every slider
            return 'Proyek ini disimpan dari Studio: pakai Mirror di Tab 03.'
        return ''

    def _mirror_row_hair(self):
        """Flip the row's hair left <-> right as Tab 03's Mirror does, render its preview and miniface again (export
        reads the miniface), then put the face back into the row's project."""
        r = self.table.currentRow()
        if self.row is not None or self.main.queue or self.main._is_busy_proc():
            self.main.statusBar().showMessage(lang.T('Tunggu proses yang sedang berjalan selesai dulu.'))
            return
        why = self._row_mirror_block(r)
        if why:
            self.main.statusBar().showMessage(lang.T(why))
            return
        W, pid = gui.WORK, self.table.item(r, PID).text().strip()
        proj = Path(self.table.item(r, PHOTO).data(PROJECT_ROLE))

        def _back(_o):
            _replace_project_work(pid, proj)
            self.refresh_selected_preview()
        self.main.run([('Membalik arah rambut (Mirror)', ['fit.py', 'mirror', W, pid, 'toggle', self.main.lib.text()], None),
                       ('Merender preview', ['portrait.py', W / pid, W / f'preview_{pid}.png', W / f'mini_{pid}.png'],
                        _back)])

    def refresh_selected_preview(self):
        """Force-reload the currently inspected row (called when returning from Studio Tab 03/04)."""
        self._inspect_row(self.table.currentRow(), force=True)

    def _open_popout_3d(self):
        r = self.table.currentRow()
        wroot, wpid = self._row_work_root(r)
        if wroot is None:
            return
        it = self.table.item(r, PHOTO)
        nm = self.table.item(r, NAME).text().strip() or wpid
        is_app = (it.data(QC_ROLE) in ('approved', 'exported'))
        dlg = Popout3DDialog(self, it, f'{nm} ({wpid})', wroot / wpid, wroot / f'fitcache_{wpid}.npz', is_app)
        dlg.exec()

    def _set_row_approved(self, r: int, approved: bool):
        if r < 0 or r >= self.table.rowCount():
            return
        it = self.table.item(r, PHOTO)
        if not it or not it.data(DONE_ROLE):
            return
        it.setData(QC_ROLE, 'approved' if approved else '')
        self._status(r, '✔ Lulus QC' if approved else 'Selesai', True)
        self._refresh_export_qc_btn()
        if r == self.table.currentRow():
            self._inspect_row(r, force=False)

    def _open_selected_in_studio(self, target_tab: int):
        r = self.table.currentRow()
        if r < 0 or r >= self.table.rowCount():
            return
        self._open_row_in_studio(self.table.item(r, PHOTO), target_tab)

    def _open_row_in_studio(self, photo_item, target_tab: int):
        r = self._row_of_item(photo_item)
        if r < 0:
            return
        pdir = photo_item.data(PROJECT_ROLE)
        if not pdir or not Path(pdir).exists():
            QMessageBox.warning(self, lang.T('Generate Massal'), lang.T('Folder proyek belum tersedia untuk baris ini.'))
            return
        self.main.open_project(Path(pdir), confirm=False, target_tab=target_tab, from_batch=(self, photo_item))
        self.main.raise_()
        self.main.activateWindow()
        self.hide()

    def on_studio_edited(self, photo_item, new_proj_dir: Path):
        """Auto-sync callback from Main Window whenever user saves TERAPKAN (Tab 03) or SIMPAN EDITAN (Tab 04)."""
        r = self._row_of_item(photo_item)
        if r < 0:
            return
        photo_item.setData(PROJECT_ROLE, str(new_proj_dir))
        photo_item.setData(DONE_ROLE, True)
        if photo_item.data(QC_ROLE) != 'approved':
            photo_item.setData(QC_ROLE, 'edited')
            self._status(r, '✎ Diedit', ok='warn')
        self._refresh_export_qc_btn()
        if r == self.table.currentRow():
            self._inspect_row(r, force=True)

    def _approved_or_done_rows(self):
        approved = [r for r in range(self.table.rowCount())
                    if self.table.item(r, PHOTO).data(DONE_ROLE)
                    and self.table.item(r, PHOTO).data(QC_ROLE) == 'approved']
        if approved:
            return approved, True
        done = [r for r in range(self.table.rowCount()) if self.table.item(r, PHOTO).data(DONE_ROLE)]
        return done, False

    def _refresh_export_qc_btn(self):
        rows, is_app = self._approved_or_done_rows()
        n = len(rows)
        lbl = (lang.T('Export Lulus QC ({n})') if is_app else lang.T('Export Selesai ({n})')).format(n=n)
        self.btn_export_qc.setText(lbl)
        self.btn_export_qc.setEnabled(n > 0 and self.row is None)

    # ---- Pipeline Options Snapshot -----------------------------------------------------
    def _batch_tex_opts(self):
        """Build authoritative tex_opts dict for batch runs (full parity with Tab 01/02/03)."""
        base_tex = dict(self.main.tex_values()) if hasattr(self.main, 'tex_values') else dict(texproj.DEFAULTS)
        for k in ('brightness', 'contrast', 'saturation', 'warmth', 'eye_color', 'eye_amount', 'eye_bright',
                  'show_beard_2d', 'show_moustache_2d', 'show_beard_3d', 'show_moustache_3d',
                  'hair_color_user', 'aging') + texproj.HAIR + texproj.OMBRE:   # aging: 0, as a single generate
            base_tex[k] = texproj.DEFAULTS[k]
        hg = int(self.hair_mode_box.currentData() or 0)
        eng = 1 if self.chk_3d_engine.isChecked() else 0
        base_tex.update({
            'hair_gen': hg,
            'hair_fade': int(self.fade_box.currentIndex()) if hg == 2 else 0,
            'hair_multi_view': 1 if (hg == 2 and self.chk_hair_mv.isChecked()) else 0,
            'hair_rb': 1 if (hg == 2 and self.chk_hair_rb.isChecked()) else 0,
            'ai_depth': eng,
            'face_model': eng,
            'side_shape': eng,
            'own_eyes': 1 if self.chk_own_eyes.isChecked() else 0,
        })
        return base_tex

    # ---- Run Queue (Generate & Post-QC Export) -----------------------------------------
    def _status(self, r, text, ok=None):
        it = self.table.item(r, STATUS)
        it.setText(lang.T(text))
        if ok is True:
            it.setForeground(QColor('#4ade80'))
        elif ok is False:
            it.setForeground(QColor('#f87171'))
        elif ok == 'warn':
            it.setForeground(QColor('#fbbf24'))
        else:
            it.setForeground(QColor('#cbd5e1'))

    def _set_running_ui(self, running: bool):
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_qc_rerun.setEnabled((not running) and self.table.currentRow() >= 0)
        self._refresh_export_qc_btn()

    def _rerun_selected_row(self):
        r = self.table.currentRow()
        if r < 0 or self.row is not None:
            return
        self.start(only_rows=[r])

    def start(self, only_rows=None):
        if isinstance(only_rows, bool):
            only_rows = None
        rows = []
        skip_done = self.chk_skip_done.isChecked() and only_rows is None
        cand_rows = list(only_rows) if only_rows is not None else list(range(self.table.rowCount()))
        for r in cand_rows:
            if skip_done and self.table.item(r, PHOTO).data(DONE_ROLE):
                continue
            pid = self.table.item(r, PID).text().strip()
            if not pid.isdigit():
                QMessageBox.warning(self, lang.T('Generate Massal'),
                                    lang.T('Baris {r}: isi Face ID (angka) dulu.').format(r=r + 1))
                return
            rows.append(r)
        if not rows:
            if self.table.rowCount() and skip_done:
                QMessageBox.information(self, lang.T('Generate Massal'),
                                        lang.T('Semua baris sudah berstatus Selesai. Hapus centang "Lewati baris yang sudah Selesai" untuk mengulang.'))
            return
        if not (Path(self.main.lib.text()) / 'index.jsonl').exists():
            QMessageBox.warning(self, 'Library', lang.T('Library base masih kosong. Bangun library di tab 07 dulu.'))
            return
        ids = [self.table.item(r, PID).text().strip() for r in rows]
        if len(set(ids)) != len(ids):
            QMessageBox.warning(self, lang.T('Generate Massal'), lang.T('Ada Face ID yang dipakai dua kali.'))
            return
        if self.output_mode.currentData() == 2 and not self.main.cpk_root.text():
            QMessageBox.warning(self, 'Install', lang.T('Isi folder cpk Sider di tab 06 dulu.'))
            return
        busy = [i for i in ids if self.main._work_files(i)]
        if only_rows is None and busy and QMessageBox.question(self, lang.T('Generate Massal'), lang.T(
                'Hasil yang ada di work untuk ID ini akan diganti: {ids}. Lanjutkan?').format(ids=', '.join(busy))) \
                != QMessageBox.Yes:
            return

        self._mode = 'generate'
        self.todo, self.done_ok, self.done_bad = rows, 0, 0
        self._total_todo = len(rows)
        self._tex_snapshot = self._batch_tex_opts()
        self.progress.setRange(0, self._total_todo)
        self.progress.setValue(0)
        self.progress.setFormat(f'0 / {self._total_todo}')
        self._set_running_ui(True)
        for r in rows:
            self.table.item(r, PHOTO).setData(DONE_ROLE, False)
            self.table.item(r, PHOTO).setData(QC_ROLE, '')
            self._status(r, 'Menunggu')
        self._launch_pool()

    def start_export_qc(self, install: bool = False):
        """Export (and optionally install to Sider) all Approved rows — or all Done rows if none approved yet."""
        if self.row is not None:
            return
        rows, is_app = self._approved_or_done_rows()
        if not rows:
            return
        if install and not self.main.cpk_root.text():
            QMessageBox.warning(self, 'Install', lang.T('Isi folder cpk Sider di tab 06 dulu.'))
            return
        if not is_app and QMessageBox.question(
                self, lang.T('Export Massal'),
                lang.T('Belum ada baris ditandai Lulus QC. Export semua {n} pemain yang berstatus Selesai?').format(n=len(rows))
        ) != QMessageBox.Yes:
            return
        self._mode = 'export'
        self._export_install = bool(install)
        self.todo, self.done_ok, self.done_bad = list(rows), 0, 0
        self._total_todo = len(rows)
        self.progress.setRange(0, self._total_todo)
        self.progress.setValue(0)
        self.progress.setFormat(f'0 / {self._total_todo}')
        self._set_running_ui(True)
        self._launch_pool()

    def _ensure_workers(self, n_want: int):
        n_want = max(1, min(2, int(n_want)))
        threads = max(2, (os.cpu_count() or 4) // 2) if n_want > 1 else None
        gpu_mode = self.main._gpu_mode() if hasattr(self.main, '_gpu_mode') else 'auto'
        cfg = (n_want, threads, gpu_mode)
        if self._worker_cfg != cfg:
            self.shutdown_workers()
            self._workers = [gui.PersistentWorker(self, lambda: self.main.py.text(), threads=threads,
                                                  gpu_getter=getattr(self.main, '_gpu_mode', None))
                             for _ in range(n_want)]
            self._worker_cfg = cfg
        return self._workers

    def _launch_pool(self):
        n_want = int(self.workers_box.currentData() or 1)
        if self._mode == 'export' and getattr(self, '_export_install', False):
            n_want = 1  # Sider cpk install writes to shared destination: stay strictly sequential
        n_run = max(1, min(n_want, len(self.todo)))
        workers = self._ensure_workers(n_run)
        self._slots = {}
        for sid in range(n_run):
            self._next_row(sid, workers[sid])

    def shutdown_workers(self):
        for w in self._workers:
            w.shutdown()
        self._workers = []
        self._worker_cfg = None

    def stop(self):
        stopped_rows = sorted(self._active_rows())
        self.todo, self.queue = [], []
        self._slots = {}
        self.row = None
        for w in self._workers:
            w.kill()
        if self.proc and self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
        for r in stopped_rows:
            if 0 <= r < self.table.rowCount():
                self._status(r, 'Dihentikan')
        if stopped_rows:
            self._update_progress(lang.T('Dihentikan'))
        self._set_running_ui(False)

    def _update_progress(self, cur_label=''):
        done = self.done_ok + self.done_bad
        if self._total_todo > 0:
            self.progress.setValue(done)
            if not cur_label and self._slots:
                cur_label = ' + '.join(s['ctx']['name'] for s in self._slots.values() if s.get('ctx'))
            tail = f' · {cur_label}' if cur_label else ''
            self.progress.setFormat(f'{done} / {self._total_todo}{tail}')
        n_app = sum(1 for r in range(self.table.rowCount())
                    if self.table.item(r, PHOTO).data(QC_ROLE) in ('approved', 'exported'))
        base_msg = lang.T('{ok} berhasil, {bad} gagal.').format(ok=self.done_ok, bad=self.done_bad)
        self.summary.setText(f'{base_msg}  ·  {n_app} ' + lang.T('Lulus QC') if n_app else base_msg)

    def _next_row(self, sid=0, worker=None):
        if not self.todo:
            self._slots.pop(sid, None)
            self._sync_active_row()
            if not self._slots:
                self._cur_ctx = None
                self._set_running_ui(False)
                self._update_progress(lang.T('Selesai'))
            else:
                self._update_progress()
            return
        r = self.todo.pop(0)
        pid = self.table.item(r, PID).text().strip()
        name = self.table.item(r, NAME).text().strip() or pid
        W = gui.WORK
        if worker is None:
            worker = self._workers[sid] if sid < len(self._workers) else self._ensure_workers(1)[0]
        slot = {'sid': sid, 'worker': worker, 'row': r, 'queue': [], 'ctx': None, 'out': []}
        self._slots[sid] = slot
        self._sync_active_row()

        if self._mode == 'export':
            wroot, _ = self._row_work_root(r)
            if wroot is None:
                self._fail(sid, r, 'Export (face tidak ditemukan)')
                return
            face_dir = wroot / pid
            args = ['export.py', face_dir, name or pid, pid, self.main.out_root.text()]
            if self._export_install:
                args += ['--install', self.main.cpk_root.text()]
            if self.mini_mode.currentData() == 'photo':
                mp = wroot / f'miniphoto_{pid}.png'
                if mp.exists():
                    args += ['--mini', mp]
            slot['ctx'] = {'r': r, 'pid': pid, 'name': name}
            self._cur_ctx = slot['ctx']
            self._update_progress()
            lbl = 'Export + install' if self._export_install else 'Export ZIP'
            slot['queue'] = [(lbl, args, None)]
            self._step(sid)
            return

        raw_photos = self.row_photos(r)
        for f in [W / f'texedit_{pid}.npz', W / f'prehair_{pid}.pkl', W / f'sculpt_{pid}.npz',
                  W / f'sculptbuilt_{pid}.npz'] + list(W.glob(f'texedit_{pid}_*.npz')):
            f.unlink(missing_ok=True)
        slot['ctx'] = {'r': r, 'pid': pid, 'name': name, 'raw_photos': raw_photos}
        self._cur_ctx = slot['ctx']
        self._update_progress()
        prep_dir = W / 'photos' / f'batch_{pid}'
        slot['queue'] = [('Membaca sudut foto', ['fit.py', 'prep', prep_dir, *raw_photos],
                          lambda lines, s=slot: self._on_prep_done(lines, s))]
        self._step(sid)

    def _build_face_queue(self, r: int, pid: str, name: str, main_photo: str, extra_photos: list):
        W = gui.WORK
        tfile = W / f'tex_{pid}.json'
        tfile.write_text(json.dumps(self._tex_snapshot), encoding='utf-8')
        fit_args = ['fit.py', 'auto', main_photo, W, pid, self.main.lib.text(), 'auto']
        if self.chk_beard3d.isChecked():
            fit_args += ['--beard', 'auto']
        for ep in extra_photos:
            fit_args += ['--extra', ep]
        fit_args += ['--tex', tfile]

        steps = [
            ('Membuat face', fit_args, None),
            ('Merender preview', ['portrait.py', W / pid, W / f'preview_{pid}.png', W / f'mini_{pid}.png',
                                  '--photo', main_photo, W / f'miniphoto_{pid}.png'], None),
        ]
        out_mode = self.output_mode.currentData()
        if out_mode in (1, 2):
            def _make_export_args():
                args = ['export.py', W / pid, name or pid, pid, self.main.out_root.text()]
                if out_mode == 2:
                    args += ['--install', self.main.cpk_root.text()]
                if self.mini_mode.currentData() == 'photo':
                    mp = W / f'miniphoto_{pid}.png'
                    if mp.exists():
                        args += ['--mini', mp]
                return args
            steps.append(('Export + install' if out_mode == 2 else 'Export ZIP', _make_export_args, None))
        return steps

    def _on_prep_done(self, out_lines, slot=None):
        ctx = slot['ctx'] if slot is not None else self._cur_ctx
        if not ctx:
            return
        r, pid, name, raw_photos = ctx['r'], ctx['pid'], ctx['name'], ctx['raw_photos']
        line = next((l for l in out_lines if l.startswith('PREP_JSON')), None)
        names_map = {'front': 'depan', 'back': 'belakang (180°)'}
        ordered = []
        if line:
            rows = json.loads(line[len('PREP_JSON '):])
            if rows:
                cands = [(i, row.get('off_front')) for i, row in enumerate(rows) if row.get('off_front') is not None]
                lead_idx = min(cands, key=lambda t: t[1])[0] if cands else 0
                reordered = [rows[lead_idx]] + [row for i, row in enumerate(rows) if i != lead_idx]
                for row in reordered:
                    side = 'kiri' if row.get('side', 0) < 0 else 'kanan'
                    k = row.get('kind', '')
                    k_lbl = names_map.get(k) or (f'¾ {side}' if k == 'turned' else (f'samping {side}' if k else 'depan'))
                    ordered.append((row['path'], k_lbl, row.get('off_front')))
        if not ordered:
            ordered = [(p, 'depan' if i == 0 else '', 0.0 if i == 0 else None) for i, p in enumerate(raw_photos)]

        self._row_prepared[r] = ordered
        main_photo = ordered[0][0]
        extra_photos = [p for p, _k, _o in ordered[1:]]

        was_split = len(ordered) > len(raw_photos)
        cell_w = self.table.cellWidget(r, ANGLES)
        btn = cell_w if isinstance(cell_w, QPushButton) else (cell_w.findChild(QPushButton) if cell_w else None)
        if isinstance(btn, QPushButton):
            btn.setText(self._angle_label(len(ordered), split=was_split))
        q = slot['queue'] if slot is not None else self.queue
        q[:0] = self._build_face_queue(r, pid, name, main_photo, extra_photos)

    def _step(self, sid=0):
        slot = self._slots.get(sid)
        if slot is None:
            return
        r = slot['row']
        if not slot['queue']:
            it = self.table.item(r, PHOTO)
            if self._mode == 'export':
                it.setData(QC_ROLE, 'exported')
                self._status(r, '✔ Terpasang' if self._export_install else '✔ Ter-export', True)
                self.done_ok += 1
                self._update_progress()
                if r == self.table.currentRow():
                    self._inspect_row(r, force=False)
                self._next_row(sid, slot['worker'])
                return

            pid = self.table.item(r, PID).text().strip()
            name = self.table.item(r, NAME).text().strip()
            photos_meta = self._row_prepared.get(r) or [(p, 'depan' if i == 0 else '', 0.0 if i == 0 else None)
                                                        for i, p in enumerate(self.row_photos(r))]
            try:
                d = write_project(pid, name, photos_meta)
            except (OSError, ValueError, KeyError) as e:
                self._fail(sid, r, f'proyek: {e}')
                return
            it.setData(DONE_ROLE, True)
            it.setData(PROJECT_ROLE, str(d))
            self._status(r, 'Selesai', True)
            b = QPushButton(lang.T('Buka'))
            b.setFixedHeight(30)
            icons.set_icon(b, 'folder_open', role='default', size=13)
            b.setToolTip(lang.T('Buka proyek ini di jendela utama (Tab 03 Bentuk & Tekstur)'))
            b.clicked.connect(lambda _c=False, item=it: self._open_row_in_studio(item, 2))
            ow = QWidget()
            ol = QHBoxLayout(ow)
            ol.setContentsMargins(4, 0, 4, 0)
            ol.setAlignment(Qt.AlignCenter)
            ol.addWidget(b)
            self.table.setCellWidget(r, OPEN, ow)
            self.done_ok += 1
            self._refresh_export_qc_btn()
            self._update_progress()
            # Auto-show first completed player in the right Live 3D Inspector!
            if self._insp_key is None or self.table.currentRow() == r:
                self.table.selectRow(r)
                self._inspect_row(r, force=True)
            self._next_row(sid, slot['worker'])
            return

        label, args_spec, on_done = slot['queue'].pop(0)
        args = args_spec() if callable(args_spec) else args_spec
        self._status(r, label + '…')
        slot['out'] = []

        def _finished(code):
            if sid not in self._slots or self._slots[sid] is not slot:
                return
            if code != 0:
                self._fail(sid, r, label)
                return
            if on_done is not None:
                try:
                    on_done(list(slot['out']))
                except Exception as e:  # noqa: BLE001
                    self._fail(sid, r, f'{label}: {e}')
                    return
            self._step(sid)

        slot['worker'].submit(args, lambda ln: slot['out'].append(ln), _finished)

    def _fail(self, sid, r, what):
        slot = self._slots.get(sid)
        out = slot['out'] if slot else []
        why = next((l for l in reversed(out) if l.strip()), '') if out else ''
        self._status(r, 'Gagal', False)
        self.table.item(r, STATUS).setToolTip(f'{what}: {why}')
        self.main.log.appendPlainText(f'Generate massal, baris {r + 1} gagal ({what}): {why}')
        self.done_bad += 1
        self._update_progress()
        self._next_row(sid, slot['worker'] if slot else None)

    def closeEvent(self, e):
        if self.row is not None and QMessageBox.question(
                self, lang.T('Generate Massal'), lang.T('Generate massal masih berjalan. Hentikan?')) != QMessageBox.Yes:
            e.ignore()
            return
        self.stop()
        self.shutdown_workers()
        super().closeEvent(e)


def _same_face(pid, proj):
    """True when gui.WORK still holds the face saved in the project folder proj (byte-identical face.fpk)."""
    try:
        return ((gui.WORK / pid / '#Win' / 'face.fpk').read_bytes()
                == (Path(proj) / 'work' / pid / '#Win' / 'face.fpk').read_bytes())
    except OSError:
        return False


def _replace_project_work(pid, proj):
    """proj/work <- this face's work files in gui.WORK (no prehair pickle, as a project keeps them); the old copy
    goes only once the new one is complete."""
    proj = Path(proj)
    new, old, cur = proj / 'work.tmp', proj / 'work.old', proj / 'work'
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir()
    for f in gui.work_files(pid, saved=True):
        (shutil.copytree if f.is_dir() else shutil.copy2)(f, new / f.name)
    shutil.rmtree(old, ignore_errors=True)
    cur.rename(old)
    try:
        new.rename(cur)
    except OSError:
        old.rename(cur)
        raise
    shutil.rmtree(old, ignore_errors=True)


def write_project(pid, name, photo):
    """A project for a face built outside the main window (batch): its work files, all angle photos,
    and full Studio state (base, hair donor, AI hair mode, engine & colour opts) -> project folder."""
    import numpy as np
    if isinstance(photo, (list, tuple)):
        photos_meta = []
        for i, entry in enumerate(photo):
            if isinstance(entry, (list, tuple)):
                photos_meta.append((entry[0], entry[1] if len(entry) > 1 else '', entry[2] if len(entry) > 2 else None))
            else:
                photos_meta.append((str(entry), 'depan' if i == 0 else '', 0.0 if i == 0 else None))
    else:
        photos_meta = [(str(photo), 'depan', 0.0)]

    with np.load(gui.WORK / f'fitcache_{pid}.npz', allow_pickle=False) as z:
        base_dir = str(z['base_dir'])
        hair_dir = str(z['hair_dir']) if 'hair_dir' in z.files else ''
        tex = {**texproj.DEFAULTS, **json.loads(str(z['tex_opts']) or '{}')}
    hair_items = [['Bawaan base (tidak dipindah)', '', None]]
    if hair_dir:
        hair_items.append([f'rambut {Path(hair_dir).name}', hair_dir, None])
    state = {
        'version': gui.VERSION,
        'pid': pid,
        'name': name or pid,
        'ranks': {'bases': [], 'hairs': []},
        'boxes': {
            'base': {'index': 0, 'items': [[f'base {Path(base_dir).name}', base_dir, None]]},
            'hair': {'index': len(hair_items) - 1, 'items': hair_items},
            'beard': {'index': 0, 'items': [['Dari rambut (hair base)', '', None]]},
        },
        'hair_type': '',
        'hair_len': '',
        'sliders': {},
        'hair': {},
        'tex': tex,
    }
    return gui.write_project_files(pid, name or pid, photos_meta, state)
