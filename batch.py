"""Generate Massal (tab 02): many players in one go, one front photo each. Names and IDs typed in, or from an
Excel / CSV list matched to the photo file names (roster.py). Each row: automatic generate (best base + hair),
preview, saved as a project (proyek\\<Name> (<ID>)) so it can be opened and edited in the main window; optionally
exported / installed. A failed row is marked and the rest go on.
"""
import json
from pathlib import Path
from PySide6.QtCore import QProcess, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QHeaderView, QAbstractItemView)
import gui
import lang
import roster

PHOTO, NAME, PID, STATUS, OPEN = range(5)


class BatchDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle(lang.T('Generate Massal'))
        self.resize(1100, 640)
        self.proc, self.queue, self.row = None, [], None
        lay = QVBoxLayout(self)
        note = QLabel(lang.T('Satu foto depan per pemain. Isi Nama & ID, atau muat daftar Excel / CSV (nama + Face ID) '
                             'yang dicocokkan dengan nama file foto. Tiap face dibuat otomatis (base & rambut terbaik) '
                             'dan disimpan sebagai proyek: buka dengan "Buka" untuk mengedit, lalu export.'))
        note.setWordWrap(True)
        lay.addWidget(note)
        top = QHBoxLayout()
        for label, fn in (('Tambah foto…', self.add_photos), ('Muat Excel / CSV…', self.load_list),
                          ('Hapus baris', self.remove_rows)):
            b = QPushButton(lang.T(label))
            b.clicked.connect(fn)
            top.addWidget(b)
        top.addStretch()
        self.install = QCheckBox(lang.T('Export + pasang ke game setelah dibuat'))
        top.addWidget(self.install)
        lay.addLayout(top)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([lang.T(h) for h in ('Foto', 'Nama pemain', 'Face ID', 'Status', '')])
        self.table.horizontalHeader().setSectionResizeMode(PHOTO, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setDefaultSectionSize(52)
        from PySide6.QtCore import QSize
        self.table.setIconSize(QSize(44, 44))
        lay.addWidget(self.table)
        bottom = QHBoxLayout()
        self.summary = QLabel('')
        bottom.addWidget(self.summary, 1)
        self.btn_stop = QPushButton(lang.T('Batal'))
        self.btn_stop.clicked.connect(self.stop)
        self.btn_stop.setEnabled(False)
        self.btn_run = QPushButton(lang.T('Generate semua'), objectName='primary')
        self.btn_run.clicked.connect(self.start)
        bottom.addWidget(self.btn_stop)
        bottom.addWidget(self.btn_run)
        lay.addLayout(bottom)

    # ---- rows ---------------------------------------------------------------------------
    def _row(self, photo, name='', pid=''):
        r = self.table.rowCount()
        self.table.insertRow(r)
        it = QTableWidgetItem(QIcon(QPixmap(photo).scaled(44, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation)),
                              Path(photo).name)
        it.setData(Qt.UserRole, photo)
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, PHOTO, it)
        self.table.setItem(r, NAME, QTableWidgetItem(name or Path(photo).stem))
        self.table.setItem(r, PID, QTableWidgetItem(pid))
        st = QTableWidgetItem(lang.T('Menunggu'))
        st.setFlags(st.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(r, STATUS, st)

    def photos(self):
        return [self.table.item(r, PHOTO).data(Qt.UserRole) for r in range(self.table.rowCount())]

    def add_photos(self):
        paths = QFileDialog.getOpenFileNames(self, lang.T('Tambah foto'), '', 'Foto (*.jpg *.jpeg *.png *.webp)')[0]
        have = set(self.photos())
        for p in paths:
            if p not in have:
                self._row(p)

    def remove_rows(self):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            if r != self.row:
                self.table.removeRow(r)

    def load_list(self):
        start_dir = self.main.s.get('player_bin', '') if hasattr(self.main, 's') else ''
        f = QFileDialog.getOpenFileName(self, lang.T('Daftar pemain (Player.bin / Excel / CSV)'), start_dir,
                                        'Daftar (*.bin *.xlsx *.csv *.txt)')[0]
        if not f:
            return
        try:
            players = roster.read(f)
        except (OSError, ValueError, KeyError, IndexError) as e:
            QMessageBox.warning(self, 'Player.bin / Excel / CSV', lang.T('Daftar tidak bisa dibaca:') + f'\n{e}')
            return
        found = roster.match(players, self.photos())
        for r in range(self.table.rowCount()):
            pl = found.get(self.table.item(r, PHOTO).data(Qt.UserRole))
            if pl:
                self.table.item(r, NAME).setText(pl['name'])
                self.table.item(r, PID).setText(pl['id'])
        QMessageBox.information(self, 'Player.bin / Excel / CSV', lang.T('{n} pemain di daftar, {m} dari {k} foto cocok (nama & ID terisi).')
                                .format(n=len(players), m=len(found), k=self.table.rowCount()))

    # ---- run ----------------------------------------------------------------------------
    def _status(self, r, text, ok=None):
        it = self.table.item(r, STATUS)
        it.setText(lang.T(text))
        if ok is not None:
            it.setForeground(Qt.green if ok else Qt.red)

    def start(self):
        rows = []
        for r in range(self.table.rowCount()):
            pid = self.table.item(r, PID).text().strip()
            if not pid.isdigit():
                QMessageBox.warning(self, lang.T('Generate Massal'),
                                    lang.T('Baris {r}: isi Face ID (angka) dulu.').format(r=r + 1))
                return
            rows.append(r)
        if not rows:
            return
        if not (Path(self.main.lib.text()) / 'index.jsonl').exists():
            QMessageBox.warning(self, 'Library', lang.T('Library base masih kosong. Bangun library di tab 07 dulu.'))
            return
        ids = [self.table.item(r, PID).text().strip() for r in rows]
        if len(set(ids)) != len(ids):
            QMessageBox.warning(self, lang.T('Generate Massal'), lang.T('Ada Face ID yang dipakai dua kali.'))
            return
        if self.install.isChecked() and not self.main.cpk_root.text():
            QMessageBox.warning(self, 'Install', lang.T('Isi folder cpk Sider di tab 06 dulu.'))
            return
        busy = [i for i in ids if self.main._work_files(i)]
        if busy and QMessageBox.question(self, lang.T('Generate Massal'), lang.T(
                'Hasil yang ada di work untuk ID ini akan diganti: {ids}. Lanjutkan?').format(ids=', '.join(busy))) \
                != QMessageBox.Yes:
            return
        self.todo, self.done_ok, self.done_bad = rows, 0, 0
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        for r in rows:
            self._status(r, 'Menunggu')
        self._next_row()

    def stop(self):
        self.todo, self.queue = [], []
        if self.proc and self.proc.state() != QProcess.NotRunning:
            self.proc.kill()

    def _next_row(self):
        if not self.todo:
            self.row = None
            self.btn_run.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.summary.setText(lang.T('{ok} berhasil, {bad} gagal.').format(ok=self.done_ok, bad=self.done_bad))
            return
        r = self.row = self.todo.pop(0)
        photo = self.table.item(r, PHOTO).data(Qt.UserRole)
        pid, name = self.table.item(r, PID).text().strip(), self.table.item(r, NAME).text().strip()
        W = gui.WORK
        self.queue = [('Membuat face', ['fit.py', 'auto', photo, W, pid, self.main.lib.text(), 'auto']),
                      ('Merender preview', ['portrait.py', W / pid, W / f'preview_{pid}.png', W / f'mini_{pid}.png',
                                            '--photo', photo, W / f'miniphoto_{pid}.png'])]
        if self.install.isChecked():
            self.queue.append(('Export + install', ['export.py', W / pid, name or pid, pid, self.main.out_root.text(),
                                                    '--install', self.main.cpk_root.text()]))
        self._step()

    def _step(self):
        r = self.row
        if not self.queue:
            pid = self.table.item(r, PID).text().strip()
            try:
                d = write_project(pid, self.table.item(r, NAME).text().strip(), self.table.item(r, PHOTO).data(Qt.UserRole))
            except (OSError, ValueError, KeyError) as e:
                self._fail(r, f'proyek: {e}')
                return
            self._status(r, 'Selesai', True)
            b = QPushButton(lang.T('Buka'))
            b.clicked.connect(lambda _c=False, d=d: (self.main.open_project(d), self.raise_()))
            self.table.setCellWidget(r, OPEN, b)
            self.done_ok += 1
            self._next_row()
            return
        label, args = self.queue.pop(0)
        self._status(r, label + '…')
        self.out = []
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(gui.APP))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(
            lambda: self.out.extend(bytes(self.proc.readAllStandardOutput()).decode('utf-8', 'replace').splitlines()))
        self.proc.finished.connect(lambda code, _s: self._step() if code == 0 else self._fail(r, label))
        if gui.FROZEN:
            self.proc.start(str(gui.WORKER), ['--run'] + [str(a) for a in args])
        else:
            self.proc.start(self.main.py.text(), [str(a) for a in args])

    def _fail(self, r, what):
        why = next((l for l in reversed(self.out) if l.strip()), '') if getattr(self, 'out', None) else ''
        self._status(r, 'Gagal', False)
        self.table.item(r, STATUS).setToolTip(f'{what}: {why}')
        self.main.log.appendPlainText(f'Generate massal, baris {r + 1} gagal ({what}): {why}')
        self.done_bad += 1
        self._next_row()

    def closeEvent(self, e):
        if self.row is not None and QMessageBox.question(
                self, lang.T('Generate Massal'), lang.T('Generate massal masih berjalan. Hentikan?')) != QMessageBox.Yes:
            e.ignore()
            return
        self.stop()
        super().closeEvent(e)


def write_project(pid, name, photo):
    """A project for a face built outside the main window (batch): its work files, its photo and a state with what
    the build recorded (base, hair donor, the colours it was made with) -> the project folder."""
    import numpy as np
    import texproj
    with np.load(gui.WORK / f'fitcache_{pid}.npz', allow_pickle=False) as z:
        base_dir = str(z['base_dir'])
        hair_dir = str(z['hair_dir']) if 'hair_dir' in z.files else ''
        tex = {**texproj.DEFAULTS, **json.loads(str(z['tex_opts']) or '{}')}
    hair_items = [['Bawaan base (tidak dipindah)', '', None]]
    if hair_dir:
        hair_items.append([f'rambut {Path(hair_dir).name}', hair_dir, None])
    state = {'version': gui.VERSION, 'pid': pid, 'name': name or pid, 'ranks': {'bases': [], 'hairs': []},
             'boxes': {'base': {'index': 0, 'items': [[f'base {Path(base_dir).name}', base_dir, None]]},
                       'hair': {'index': len(hair_items) - 1, 'items': hair_items},
                       'beard': {'index': 0, 'items': [['Dari rambut (hair base)', '', None]]}},
             'hair_type': '', 'hair_len': '', 'sliders': {}, 'hair': {}, 'tex': tex}
    return gui.write_project_files(pid, name or pid, [(photo, 'depan', 0.0)], state)
