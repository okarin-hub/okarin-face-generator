"""Manual base / hair donor picker: search the indexed library by ID, list or thumbnail grid,
preview, or pick any folder. Missing thumbnails render in worker processes, visible ones first."""
import os
import queue
from pathlib import Path
from PySide6.QtCore import QSize, QThread, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListView, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QVBoxLayout)
import icons

ICON = 112
LOADED = Qt.UserRole + 1  # item already shows its real thumbnail
# donor categories (donorstyle.py, built with the library): label per key, for the hair and the 3D beard picker
CATEGORIES = {
    'hair': {'bald': 'Botak', 'buzz': 'Cepak / buzz', 'short': 'Pendek', 'medium': 'Sedang', 'long': 'Panjang',
             'curly': 'Keriting / kepang / gimbal'},
    'beard': {'none': 'Tanpa jenggot 3D', 'moustache': 'Kumis', 'goatee': 'Kambing', 'short': 'Jenggot pendek',
              'full': 'Jenggot penuh', 'long': 'Jenggot panjang'},
}


def make_thumb(face_dir, thumb):
    import portrait
    from PIL import Image
    img, _ = portrait.render(portrait.load_scene(face_dir), size=768)
    im = portrait.to_image(img, 384)
    bg = Image.new('RGB', im.size, (70, 72, 79))  # viewport grey instead of black
    bg.paste(im, mask=im.getchannel('A'))
    bg.save(thumb, quality=88)


_pool = None


def pool():
    """Render processes, shared by every picker dialog: the render is GIL-bound Python, so a
    thread would stall the UI and use one core. Started once (Windows spawn takes a second)."""
    global _pool
    if _pool is None:
        from concurrent.futures import ProcessPoolExecutor
        _pool = ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) - 1)))
    return _pool


class ThumbWorker(QThread):
    """Renders queued (id, face_dir) thumbnails in pool(); done(id) once the jpg exists (or failed)."""
    done = Signal(str)

    def __init__(self, thumbs):
        super().__init__()
        self.thumbs, self.q, self.stop = thumbs, queue.Queue(), False

    def want(self, jobs):
        while True:  # only the latest view matters
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        for j in jobs:
            self.q.put(j)

    def run(self):
        from concurrent.futures import FIRST_COMPLETED, wait
        ex = pool()
        busy = {}  # future -> id
        while not self.stop:
            while len(busy) < ex._max_workers + 2:  # keep every process fed
                try:
                    rid, path = self.q.get_nowait()
                except queue.Empty:
                    break
                t = self.thumbs / f'{rid}.jpg'
                if t.exists() or (self.thumbs / f'{rid}.fail').exists() or rid in busy.values():
                    self.done.emit(rid)
                    continue
                busy[ex.submit(make_thumb, path, t)] = rid
            if not busy:
                self.msleep(50)
                continue
            finished, _ = wait(list(busy), timeout=0.1, return_when=FIRST_COMPLETED)
            for f in finished:
                rid = busy.pop(f)
                if f.exception() is not None:  # unreadable texture format etc.: don't retry
                    (self.thumbs / f'{rid}.fail').touch()
                self.done.emit(rid)
        for f in busy:
            f.cancel()


class Picker(QDialog):
    """records: [{'id', 'path'}]; thumbs: folder for cached front renders (made on first view)."""
    grid_mode = False  # remembered for the session

    def __init__(self, parent, title, records, thumbs, kind=None):
        super().__init__(parent)
        self.kind = kind if kind in CATEGORIES else None
        self.styles, self.overrides = self._load_styles(Path(thumbs).parent) if self.kind else ({}, {})
        self.setWindowTitle(title)
        self.resize(1000, 640)
        self.records, self.thumbs, self.path = records, Path(thumbs), None
        self.thumbs.mkdir(parents=True, exist_ok=True)
        self.items = {}
        self.blank = QPixmap(ICON, ICON)
        self.blank.fill(Qt.darkGray)
        self.worker = ThumbWorker(self.thumbs)
        self.worker.done.connect(self._thumb_ready)
        self.worker.start()
        self.timer = QTimer(self, singleShot=True, interval=250)  # don't preview while scrolling
        self.timer.timeout.connect(self._show)
        self.vis_timer = QTimer(self, singleShot=True, interval=120)
        self.vis_timer.timeout.connect(self._load_visible)

        self.search = QLineEdit(placeholderText=f'cari ID… ({len(records)} tersedia)')
        self.search.textChanged.connect(self._filter)
        self.btn_list = QPushButton('List', checkable=True)
        icons.set_icon(self.btn_list, 'list_view', role='checkable', size=15)
        self.btn_grid = QPushButton('Grid', checkable=True)
        icons.set_icon(self.btn_grid, 'grid_view', role='checkable', size=15)
        group = QButtonGroup(self)
        for b in (self.btn_list, self.btn_grid):
            group.addButton(b)
        self.list = QListWidget(uniformItemSizes=True)
        self.list.currentItemChanged.connect(lambda *_: self.timer.start())
        self.list.itemDoubleClicked.connect(lambda *_: self._accept_current())
        self.list.verticalScrollBar().valueChanged.connect(lambda *_: self.vis_timer.start())
        self.preview = QLabel('Pilih base untuk melihat pratinjau')
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(340, 400)
        use = QPushButton('Pakai', objectName='primary')
        use.clicked.connect(self._accept_current)
        folder = QPushButton('Dari folder…')
        folder.clicked.connect(self._from_folder)
        cancel = QPushButton('Batal')
        cancel.clicked.connect(self.reject)

        bar = QHBoxLayout()
        bar.addWidget(self.search, 1)
        if self.kind:  # filter by donor category, and correct a wrong one
            self.category = QComboBox()
            self.category.addItem('Semua kategori', '')
            for key, label in CATEGORIES[self.kind].items():
                n = sum(1 for r in records if self._category(r) == key or (key == 'curly' and self._curly(r)))
                self.category.addItem(f'{label} ({n})', key)
            self.category.currentIndexChanged.connect(lambda _i: self._filter(self.search.text()))
            fix = QPushButton('Koreksi kategori…')
            fix.setToolTip('Kategori ditebak otomatis; bila salah untuk base terpilih, koreksi di sini (tersimpan).')
            fix.clicked.connect(self._correct)
            bar.addWidget(self.category)
            bar.addWidget(fix)
        bar.addWidget(self.btn_list)
        bar.addWidget(self.btn_grid)
        left = QVBoxLayout()
        left.addLayout(bar)
        left.addWidget(self.list)
        top = QHBoxLayout()
        top.addLayout(left, 3)
        top.addWidget(self.preview, 2)
        buttons = QHBoxLayout()
        buttons.addWidget(folder)
        buttons.addStretch()
        buttons.addWidget(use)
        buttons.addWidget(cancel)
        lay = QVBoxLayout(self)
        lay.addLayout(top, 1)
        lay.addLayout(buttons)

        self._filter('')
        (self.btn_grid if Picker.grid_mode else self.btn_list).setChecked(True)
        self._set_mode(Picker.grid_mode)
        self.btn_grid.toggled.connect(self._set_mode)
        import lang
        lang.translate(self)

    def _set_mode(self, grid):
        Picker.grid_mode = grid
        lw = self.list
        if grid:
            lw.setViewMode(QListView.IconMode)
            lw.setIconSize(QSize(ICON, ICON))
            lw.setGridSize(QSize(ICON + 16, ICON + 26))
            lw.setResizeMode(QListView.Adjust)
            lw.setMovement(QListView.Static)
            lw.setWrapping(True)
        else:
            lw.setViewMode(QListView.ListMode)
            lw.setIconSize(QSize(36, 36))
            lw.setGridSize(QSize())
            lw.setWrapping(False)
        if lw.currentItem():
            lw.scrollToItem(lw.currentItem())
        self.vis_timer.start()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.vis_timer.start()

    # ---- donor categories --------------------------------------------------------------
    @staticmethod
    def _load_styles(lib):
        import json
        out = []
        for name in ('donor_style.json', 'donor_style_overrides.json'):
            f = Path(lib) / name
            try:
                out.append(json.loads(f.read_text()) if f.exists() else {})
            except (OSError, ValueError):
                out.append({})
        return out[0], out[1]

    @staticmethod
    def _key(path):
        import library
        return library.norm(path)

    def _category(self, r):
        k = self._key(r['path'])
        fixed = self.overrides.get(k, {}).get(self.kind)
        return fixed or self.styles.get(k, {}).get('hair' if self.kind == 'hair' else 'beard')

    def _curly(self, r):
        k = self._key(r['path'])
        if self.overrides.get(k, {}).get('hair') == 'curly':
            return True
        return bool(self.styles.get(k, {}).get('curly'))

    def _wanted(self, r):
        want = self.category.currentData() if self.kind else ''
        if not want:
            return True
        return self._curly(r) if want == 'curly' else self._category(r) == want

    def _correct(self):
        import json
        item = self.list.currentItem()
        if item is None:
            return
        labels = CATEGORIES[self.kind]
        names = list(labels.values())
        current = self._category({'path': item.data(Qt.UserRole)})
        text, ok = QInputDialog.getItem(self, 'Kategori', f'Base {item.text()}:', names,
                                        names.index(labels[current]) if current in labels else 0, False)
        if not ok:
            return
        key = next(k for k, v in labels.items() if v == text)
        self.overrides.setdefault(self._key(item.data(Qt.UserRole)), {})[self.kind] = key
        f = self.thumbs.parent / 'donor_style_overrides.json'
        tmp = f.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.overrides, indent=1))
        os.replace(tmp, f)
        self._filter(self.search.text())

    def _filter(self, text):
        self.list.clear()
        self.items = {}
        for r in self.records:
            if text.strip() in r['id'] and self._wanted(r):
                item = QListWidgetItem(QIcon(self.blank), r['id'])
                item.setData(Qt.UserRole, r['path'])
                self.list.addItem(item)
                self.items[r['id']] = item
                if self.list.count() >= 3000:  # plenty for browsing; search narrows the rest
                    break
        self.vis_timer.start()

    def _icon_for(self, rid):
        t = self.thumbs / f'{rid}.jpg'
        if not t.exists():
            return None
        pm = QPixmap(str(t))
        side = min(pm.width(), pm.height())  # square crop around the head
        pm = pm.copy((pm.width() - side) // 2, (pm.height() - side) // 2, side, side)
        return QIcon(pm.scaled(ICON, ICON, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _set_icon(self, item):
        icon = self._icon_for(item.text())
        if icon:
            item.setIcon(icon)
            item.setData(LOADED, True)
        return icon

    def _load_visible(self):
        """Icons for the items on screen (and one screen ahead); queue the missing renders."""
        vp = self.list.viewport().rect()
        vp = vp.adjusted(0, 0, 0, vp.height())
        jobs = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(LOADED) or not self.list.visualItemRect(item).intersects(vp):
                continue
            if not self._set_icon(item) and not (self.thumbs / f'{item.text()}.fail').exists():
                jobs.append((item.text(), item.data(Qt.UserRole)))
        cur = self.list.currentItem()
        if cur is not None and not (self.thumbs / f'{cur.text()}.jpg').exists():
            jobs.insert(0, (cur.text(), cur.data(Qt.UserRole)))
        self.worker.want(jobs)

    def _thumb_ready(self, rid):
        item = self.items.get(rid)
        if item is not None:
            self._set_icon(item)
        cur = self.list.currentItem()
        if cur is not None and cur.text() == rid:
            self._show()

    def _show(self):
        item = self.list.currentItem()
        if not item:
            return
        rid = item.text()
        if (self.thumbs / f'{rid}.fail').exists():
            self.preview.setText(f'{rid}\nPratinjau gagal (tekstur tidak terbaca)')
            return
        thumb = self.thumbs / f'{rid}.jpg'
        if not thumb.exists():
            self.preview.setText(f'{rid}\nMerender pratinjau…')
            self.worker.want([(rid, item.data(Qt.UserRole))])  # _thumb_ready shows it
            return
        self.preview.setPixmap(QPixmap(str(thumb)).scaled(self.preview.size(), Qt.KeepAspectRatio,
                                                         Qt.SmoothTransformation))

    def _accept_current(self):
        item = self.list.currentItem()
        if item:
            self.path = item.data(Qt.UserRole)
            self.accept()

    def _from_folder(self):
        d = QFileDialog.getExistingDirectory(self, 'Folder face (berisi #Win\\face.fpk)')
        if not d:
            return
        if not (Path(d) / '#Win' / 'face.fpk').exists():
            QMessageBox.warning(self, 'Folder', 'Folder ini tidak berisi #Win\\face.fpk.')
            return
        self.path = d
        self.accept()

    def done(self, r):
        self.worker.stop = True
        self.worker.wait(10000)
        super().done(r)
