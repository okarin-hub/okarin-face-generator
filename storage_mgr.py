"""Storage & Workspace Manager dialog for Okarin Face Generator (Proyek, Work, Hasil Export).

Lets users inspect disk usage across `proyek/`, `work/`, and `HASIL/`, open saved projects or
folders directly in Explorer, clean temporary work caches in 1 click, and safely multi-select
delete old projects/work/exports with strict root-boundary path guards and confirmation dialogs.

Pure stdlib + PySide6 + lang (zero heavy pipeline imports).
"""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

try:
    from PySide6.QtCore import QSize, Qt, QUrl
    from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
    from PySide6.QtWidgets import (
        QAbstractItemView, QDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
        QLineEdit, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
        QTabWidget, QVBoxLayout, QWidget,
    )
except ImportError:  # headless pipeline venv without PySide6 (pure-stdlib scanners/path-jail still work!)
    QDialog = QTableWidgetItem = QWidget = object  # type: ignore[assignment,misc]

import lang


def format_bytes(n: int) -> str:
    n = max(0, int(n))
    if n < 1024:
        return f'{n} B'
    if n < 1024 ** 2:
        return f'{n / 1024:.1f} KB'
    if n < 1024 ** 3:
        return f'{n / 1024 ** 2:.1f} MB'
    return f'{n / 1024 ** 3:.2f} GB'


def _fmt_time(ts: float) -> str:
    if not ts:
        return '-'
    try:
        return datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M')
    except (OSError, ValueError, OverflowError):
        return '-'


def path_size(p: Path) -> int:
    """Recursive byte size of file or directory (safe against broken symlinks/permissions)."""
    try:
        if not p.exists():
            return 0
        if p.is_file():
            return p.stat().st_size
        total = 0
        for root, _dirs, files in os.walk(p):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
        return total
    except OSError:
        return 0


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _thumb(folder: Path, pid: str) -> Path | None:
    """The face's small render (portrait.py's mini_<id>.png), kept in work/ and in every saved project."""
    p = Path(folder) / f'mini_{pid}.png'
    return p if pid and p.is_file() else None


def scan_projects(projects_dir: Path) -> list[dict]:
    """Scan `proyek/` for saved player projects (and incomplete `.tmp` folders)."""
    d = Path(projects_dir)
    if not d.is_dir():
        return []
    items = []
    for entry in sorted(d.iterdir(), key=lambda x: x.name.lower()):
        if not entry.is_dir():
            continue
        pj = entry / 'proyek.json'
        pid, name, detail = '', entry.name, lang.T('Folder proyek')
        is_tmp = entry.name.lower().endswith('.tmp')
        if pj.is_file():
            try:
                st = json.loads(pj.read_text(encoding='utf-8'))
                pid = str(st.get('pid', ''))
                nm = str(st.get('name', '')).strip()
                name = f'{nm} ({pid})' if (nm and pid) else (nm or entry.name)
                n_ph = len(st.get('photos') or [])
                detail = f"ID {pid} · {n_ph} {lang.T('foto')}" if pid else f"{n_ph} {lang.T('foto')}"
            except (OSError, ValueError):
                detail = lang.T('Proyek (proyek.json rusak)')
        elif is_tmp:
            detail = lang.T('Sisa simpan sementara (.tmp)')
        items.append({
            'kind': 'project',
            'name': name,
            'pid': pid,
            'detail': detail,
            'size': path_size(entry),
            'mtime': _mtime(entry),
            'primary': entry,
            'paths': [entry],
            'can_open': pj.is_file(),
            'is_temp': is_tmp,
            'thumb': _thumb(entry / 'work', pid),
        })
    items.sort(key=lambda x: x['size'], reverse=True)
    return items


_WORK_PID_PAT = re.compile(r'^(?:[a-zA-Z]+)_(\d{1,10})(?:_.*)?\.\w+$')
_WORK_VAR_PAT = re.compile(r'^_variants_(\d{1,10})$')


def scan_work(work_dir: Path, active_pid: str = '') -> list[dict]:
    """Scan `work/` grouping per-player build folders + caches (`prehair`, `texraw`, `_variants`, etc.)
    and separating temporary/orphan entries (`hq_hair_*`, `photos/`, `debug_*`)."""
    d = Path(work_dir)
    if not d.is_dir():
        return []
    by_pid: dict[str, list[Path]] = {}
    temps: list[Path] = []
    others: list[Path] = []

    for entry in d.iterdir():
        nm = entry.name
        if nm.startswith('hq_hair_') or nm in ('photos', 'debug') or nm.startswith('debug_') or nm.endswith('.tmp'):
            temps.append(entry)
            continue
        if entry.is_dir() and re.fullmatch(r'\d{1,10}', nm):
            by_pid.setdefault(nm, []).append(entry)
            continue
        mv = _WORK_VAR_PAT.match(nm)
        if mv and entry.is_dir():
            by_pid.setdefault(mv.group(1), []).append(entry)
            continue
        mf = _WORK_PID_PAT.match(nm)
        if mf:
            by_pid.setdefault(mf.group(1), []).append(entry)
            continue
        others.append(entry)

    items = []
    for pid, paths in by_pid.items():
        sz = sum(path_size(p) for p in paths)
        mt = max((_mtime(p) for p in paths), default=0.0)
        has_build = any(p.is_dir() and p.name == pid for p in paths)
        has_var = any(p.is_dir() and p.name == f'_variants_{pid}' for p in paths)
        has_pkl = any(p.name == f'prehair_{pid}.pkl' for p in paths)
        tags = []
        if active_pid and pid == str(active_pid):
            tags.append(lang.T('Aktif'))
        if has_build:
            tags.append('Face')
        if has_var:
            tags.append('Dual')
        if has_pkl:
            tags.append('Cache')
        primary = next((p for p in paths if p.is_dir() and p.name == pid), d)
        items.append({
            'kind': 'work',
            'name': f'ID {pid}',
            'pid': pid,
            'detail': f"{len(paths)} {lang.T('file/folder')} ({', '.join(tags) if tags else 'work'})",
            'size': sz,
            'mtime': mt,
            'primary': primary,
            'paths': sorted(paths, key=lambda p: p.name),
            'is_active': bool(active_pid and pid == str(active_pid)),
            'is_temp': False,
            'thumb': _thumb(d, pid),
        })

    if temps:
        items.append({
            'kind': 'work',
            'name': lang.T('Cache & File Sementara (temp/debug/photos)'),
            'pid': '',
            'detail': f"{len(temps)} {lang.T('item sementara (aman dihapus)')}",
            'size': sum(path_size(p) for p in temps),
            'mtime': max((_mtime(p) for p in temps), default=0.0),
            'primary': d,
            'paths': sorted(temps, key=lambda p: p.name),
            'is_active': False,
            'is_temp': True,
        })

    for entry in others:
        items.append({
            'kind': 'work',
            'name': entry.name,
            'pid': '',
            'detail': lang.T('Folder lain') if entry.is_dir() else lang.T('File lain'),
            'size': path_size(entry),
            'mtime': _mtime(entry),
            'primary': entry,
            'paths': [entry],
            'is_active': False,
            'is_temp': entry.name.lower().endswith('.log'),
        })

    items.sort(key=lambda x: x['size'], reverse=True)
    return items


def scan_exports(out_root: Path) -> list[dict]:
    """Scan `HASIL/` for exported face folders and ZIP archives."""
    d = Path(out_root)
    if not d.is_dir():
        return []
    items = []
    for entry in sorted(d.iterdir(), key=lambda x: x.name.lower()):
        if entry.is_dir():
            detail = lang.T('Folder Export (CPK)')
        elif entry.suffix.lower() == '.zip':
            detail = lang.T('Arsip ZIP')
        else:
            detail = lang.T('File')
        items.append({
            'kind': 'export',
            'name': entry.name,
            'pid': '',
            'detail': detail,
            'size': path_size(entry),
            'mtime': _mtime(entry),
            'primary': entry,
            'paths': [entry],
            'is_temp': False,
        })
    items.sort(key=lambda x: x['size'], reverse=True)
    return items


def find_work_cleanup_paths(work_dir: Path) -> list[Path]:
    """Safe 1-click work cache cleanup targets: `hq_hair_*`, `debug_*.png`, `photos/`, `*.tmp`, `prehair_*.pkl`."""
    d = Path(work_dir)
    if not d.is_dir():
        return []
    targets = []
    for entry in d.iterdir():
        nm = entry.name
        if (nm.startswith('hq_hair_') or nm.startswith('debug_') or nm == 'photos'
                or nm.endswith('.tmp') or (nm.startswith('prehair_') and nm.endswith('.pkl'))):
            targets.append(entry)
    return sorted(targets, key=lambda p: p.name)


def _rmtree_readonly(func, path, _exc_info):
    """Clear Windows read-only attribute and retry removal during shutil.rmtree."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def delete_paths(paths: list[Path], allowed_roots: list[Path]) -> tuple[int, int, list[str]]:
    """Safely delete `paths`, strictly verifying every resolved path stays INSIDE `allowed_roots`
    and is NEVER one of the roots themselves. Returns `(deleted_count, freed_bytes, errors)`."""
    roots = []
    for r in allowed_roots:
        try:
            roots.append(Path(r).resolve())
        except OSError:
            pass
    deleted, freed, errs = 0, 0, []
    for raw in paths:
        p = Path(raw)
        try:
            rp = p.resolve()
        except OSError as e:
            errs.append(f'{p.name}: {e}')
            continue
        ok = False
        for r in roots:
            try:
                rp.relative_to(r)
                if rp != r:
                    ok = True
                    break
            except ValueError:
                continue
        if not ok:
            errs.append(f'{p}: {lang.T("ditolak (di luar folder aman)")}')
            continue
        if not p.exists():
            continue
        sz = path_size(p)
        try:
            if p.is_dir():
                shutil.rmtree(p, onerror=_rmtree_readonly)
            else:
                try:
                    p.unlink()
                except PermissionError:
                    os.chmod(p, stat.S_IWRITE)
                    p.unlink()
            deleted += 1
            freed += sz
        except OSError as e:
            errs.append(f'{p.name}: {e}')
    return deleted, freed, errs


def _open_in_explorer(path: Path):
    p = Path(path)
    target = p if p.exists() else p.parent
    if sys.platform == 'win32':
        try:
            if target.is_file():
                subprocess.Popen(['explorer', '/select,', str(target)])
            else:
                os.startfile(str(target))
            return
        except OSError:
            pass
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(target if target.is_dir() else target.parent)))


class _SizeItem(QTableWidgetItem):
    """QTableWidgetItem sorting numerically by raw byte size."""
    def __init__(self, nbytes: int):
        super().__init__(format_bytes(nbytes))
        self._bytes = int(nbytes)
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other):
        if isinstance(other, _SizeItem):
            return self._bytes < other._bytes
        return super().__lt__(other)


class _StorageTab(QWidget):
    """One category tab inside StorageManagerDialog (Proyek / Work / Hasil)."""

    def __init__(self, kind: str, root_dir: Path, parent_dlg: 'StorageManagerDialog'):
        super().__init__()
        self.kind = kind
        self.root_dir = Path(root_dir)
        self.parent_dlg = parent_dlg
        self.items: list[dict] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        # Path bar + open root folder
        top = QHBoxLayout()
        self.path_lbl = QLabel(str(self.root_dir), objectName='hint')
        self.path_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        btn_root = QPushButton(lang.T('Buka Folder'))
        btn_root.clicked.connect(lambda: _open_in_explorer(self.root_dir))
        top.addWidget(self.path_lbl, 1)
        top.addWidget(btn_root)
        lay.addLayout(top)

        # Table: Checkbox+Name | Detail | Size | Modified
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels([
            lang.T('Nama / ID'), lang.T('Keterangan'), lang.T('Ukuran'), lang.T('Terakhir Diubah'),
        ])
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setSortingEnabled(True)
        self._icons: dict = {}   # (file, mtime) -> QIcon: the search box rebuilds the rows on every key
        if kind in ('project', 'work'):
            self.tbl.setIconSize(QSize(40, 40))
            self.tbl.verticalHeader().setDefaultSectionSize(44)
        hdr = self.tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tbl.itemChanged.connect(lambda _it: self._update_sel_button())
        if kind == 'project':
            self.tbl.cellDoubleClicked.connect(lambda _r, c: self._load_selected_project() if c > 0 else None)
        lay.addWidget(self.tbl, 1)

        # Action bar
        bar = QHBoxLayout()
        btn_all = QPushButton(lang.T('Pilih Semua'))
        btn_all.clicked.connect(lambda: self._set_all_checked(True))
        btn_none = QPushButton(lang.T('Batal Pilih'))
        btn_none.clicked.connect(lambda: self._set_all_checked(False))
        btn_exp = QPushButton(lang.T('Tampilkan di Explorer'))
        btn_exp.clicked.connect(self._open_selected)
        bar.addWidget(btn_all)
        bar.addWidget(btn_none)
        bar.addWidget(btn_exp)

        if kind == 'project':
            self.btn_load = QPushButton(lang.T('Muat Proyek'))
            self.btn_load.setObjectName('accentBtn')
            self.btn_load.clicked.connect(self._load_selected_project)
            bar.addWidget(self.btn_load)
        elif kind == 'work':
            self.btn_clean = QPushButton(lang.T('Bersihkan Cache & Temp'))
            self.btn_clean.setToolTip(lang.T(
                'Menghapus sisa temp (hq_hair_*, debug_*, work/photos, prehair_*.pkl) tanpa menghapus proyek tersimpan.'
            ))
            self.btn_clean.clicked.connect(self.parent_dlg._clean_work_cache)
            bar.addWidget(self.btn_clean)

        bar.addStretch()
        self.btn_del = QPushButton(lang.T('Hapus Terpilih'), objectName='dangerBtn')
        self.btn_del.clicked.connect(self._delete_checked)
        bar.addWidget(self.btn_del)
        lay.addLayout(bar)
        self._update_sel_button()

    def set_items(self, items: list[dict], query: str = ''):
        self.items = list(items)
        q = (query or '').strip().lower()
        vis = [it for it in self.items if not q or q in it['name'].lower() or q in it['detail'].lower()]
        self.tbl.blockSignals(True)
        self.tbl.setSortingEnabled(False)
        self.tbl.setRowCount(len(vis))
        for r, it in enumerate(vis):
            c0 = QTableWidgetItem(it['name'])
            c0.setFlags(c0.flags() | Qt.ItemIsUserCheckable)
            c0.setCheckState(Qt.Unchecked)
            c0.setData(Qt.UserRole, it)
            if it.get('thumb'):
                key = (str(it['thumb']), _mtime(it['thumb']))
                if key not in self._icons:
                    self._icons[key] = QIcon(QPixmap(key[0]).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                c0.setIcon(self._icons[key])
            c1 = QTableWidgetItem(it['detail'])
            c2 = _SizeItem(it['size'])
            c3 = QTableWidgetItem(_fmt_time(it['mtime']))
            self.tbl.setItem(r, 0, c0)
            self.tbl.setItem(r, 1, c1)
            self.tbl.setItem(r, 2, c2)
            self.tbl.setItem(r, 3, c3)
        self.tbl.setSortingEnabled(True)
        self.tbl.blockSignals(False)
        self._update_sel_button()

    def checked_items(self) -> list[dict]:
        out = []
        for r in range(self.tbl.rowCount()):
            it0 = self.tbl.item(r, 0)
            if it0 and it0.checkState() == Qt.Checked:
                data = it0.data(Qt.UserRole)
                if data:
                    out.append(data)
        return out

    def _selected_item(self):
        r = self.tbl.currentRow()
        if r < 0:
            chk = self.checked_items()
            return chk[0] if chk else None
        it0 = self.tbl.item(r, 0)
        return it0.data(Qt.UserRole) if it0 else None

    def _set_all_checked(self, checked: bool):
        st = Qt.Checked if checked else Qt.Unchecked
        self.tbl.blockSignals(True)
        for r in range(self.tbl.rowCount()):
            it0 = self.tbl.item(r, 0)
            if it0:
                it0.setCheckState(st)
        self.tbl.blockSignals(False)
        self._update_sel_button()

    def _update_sel_button(self):
        chk = self.checked_items()
        if chk:
            sz = sum(x['size'] for x in chk)
            self.btn_del.setEnabled(True)
            self.btn_del.setText(f"{lang.T('Hapus Terpilih')} ({len(chk)} · {format_bytes(sz)})")
        else:
            self.btn_del.setEnabled(False)
            self.btn_del.setText(lang.T('Hapus Terpilih'))

    def _open_selected(self):
        it = self._selected_item()
        _open_in_explorer(it['primary'] if it else self.root_dir)

    def _load_selected_project(self):
        it = self._selected_item()
        if not it or not it.get('can_open'):
            QMessageBox.information(self, lang.T('Manajemen Penyimpanan'),
                                    lang.T('Pilih proyek valid yang ingin dibuka dulu.'))
            return
        self.parent_dlg.chosen_project = it['primary']
        self.parent_dlg.accept()

    def _delete_checked(self):
        chk = self.checked_items()
        if not chk:
            return
        self.parent_dlg._confirm_and_delete(chk)


class StorageManagerDialog(QDialog):
    """Unified Storage & Workspace Manager for `proyek/`, `work/`, and `HASIL/`."""

    def __init__(self, projects_dir: Path, work_dir: Path, exports_dir: Path,
                 active_pid: str = '', parent=None):
        super().__init__(parent)
        self.projects_dir = Path(projects_dir)
        self.work_dir = Path(work_dir)
        self.exports_dir = Path(exports_dir)
        self.active_pid = str(active_pid or '').strip()
        self.chosen_project: Path | None = None
        self.changed = False

        self.setWindowTitle(lang.T('Manajemen Penyimpanan (Proyek / Work / Hasil)'))
        self.resize(860, 560)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # Summary header bar
        hdr = QFrame(objectName='card')
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(10, 8, 10, 8)
        self.summary_lbl = QLabel('')
        self.summary_lbl.setWordWrap(True)
        btn_ref = QPushButton(lang.T('Muat Ulang'))
        btn_ref.clicked.connect(self.refresh)
        hl.addWidget(self.summary_lbl, 1)
        hl.addWidget(btn_ref)
        root.addWidget(hdr)

        # Search filter
        sr = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(lang.T('Cari nama pemain, ID, atau file…'))
        self.search.textChanged.connect(self._apply_filter)
        sr.addWidget(self.search, 1)
        root.addLayout(sr)

        # 3 category tabs
        self.tabs = QTabWidget()
        self.tab_proj = _StorageTab('project', self.projects_dir, self)
        self.tab_work = _StorageTab('work', self.work_dir, self)
        self.tab_exp = _StorageTab('export', self.exports_dir, self)
        self.tabs.addTab(self.tab_proj, lang.T('Proyek'))
        self.tabs.addTab(self.tab_work, lang.T('Work'))
        self.tabs.addTab(self.tab_exp, lang.T('Hasil Export'))
        root.addWidget(self.tabs, 1)

        # Close row
        foot = QHBoxLayout()
        self.note_lbl = QLabel(
            lang.T('Tips: menghapus file di Work tidak menghapus Proyek tersimpan maupun Hasil Export.'),
            objectName='hint',
        )
        btn_close = QPushButton(lang.T('Tutup'))
        btn_close.clicked.connect(self.reject)
        foot.addWidget(self.note_lbl, 1)
        foot.addWidget(btn_close)
        root.addLayout(foot)

        self._raw = {'project': [], 'work': [], 'export': []}
        self.refresh()

    def refresh(self):
        self._raw['project'] = scan_projects(self.projects_dir)
        self._raw['work'] = scan_work(self.work_dir, active_pid=self.active_pid)
        self._raw['export'] = scan_exports(self.exports_dir)

        sp = sum(x['size'] for x in self._raw['project'])
        sw = sum(x['size'] for x in self._raw['work'])
        se = sum(x['size'] for x in self._raw['export'])
        tot = sp + sw + se
        self.summary_lbl.setText(
            f"<b>{lang.T('Total Penggunaan Disk')}: {format_bytes(tot)}</b>  ·  "
            f"{lang.T('Proyek')}: {format_bytes(sp)} ({len(self._raw['project'])})  ·  "
            f"{lang.T('Work')}: {format_bytes(sw)} ({len(self._raw['work'])})  ·  "
            f"{lang.T('Hasil Export')}: {format_bytes(se)} ({len(self._raw['export'])})"
        )
        self.tabs.setTabText(0, f"{lang.T('Proyek')} ({len(self._raw['project'])})")
        self.tabs.setTabText(1, f"{lang.T('Work')} ({len(self._raw['work'])})")
        self.tabs.setTabText(2, f"{lang.T('Hasil Export')} ({len(self._raw['export'])})")
        self._apply_filter()

    def _apply_filter(self):
        q = self.search.text()
        self.tab_proj.set_items(self._raw['project'], q)
        self.tab_work.set_items(self._raw['work'], q)
        self.tab_exp.set_items(self._raw['export'], q)

    def _allowed_roots(self) -> list[Path]:
        return [self.projects_dir, self.work_dir, self.exports_dir]

    def _confirm_and_delete(self, items: list[dict]):
        paths = [p for it in items for p in it['paths']]
        total_sz = sum(it['size'] for it in items)
        has_active = any(it.get('is_active') for it in items)
        names_preview = '\n'.join(f"• {it['name']} ({format_bytes(it['size'])})" for it in items[:8])
        if len(items) > 8:
            names_preview += f"\n… +{len(items) - 8} {lang.T('lainnya')}"
        warn = (f"\n\n⚠ {lang.T('Perhatian: salah satu item adalah ID pemain yang sedang aktif di editor.')}"
                if has_active else '')
        msg = (f"{lang.T('Hapus permanen')} {len(items)} {lang.T('item terpilih')} "
               f"({format_bytes(total_sz)})?\n\n{names_preview}{warn}")
        if QMessageBox.question(self, lang.T('Konfirmasi Hapus'), msg,
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        deleted, freed, errs = delete_paths(paths, self._allowed_roots())
        self.changed = self.changed or (deleted > 0)
        self.refresh()
        if errs:
            QMessageBox.warning(
                self, lang.T('Sebagian gagal dihapus'),
                f"{lang.T('Berhasil dihapus')}: {deleted} ({format_bytes(freed)})\n\n" + '\n'.join(errs[:10]),
            )
        else:
            QMessageBox.information(
                self, lang.T('Selesai'),
                f"{lang.T('Berhasil menghapus')} {deleted} {lang.T('file/folder')} · "
                f"{lang.T('Ruang bebas')}: {format_bytes(freed)}.",
            )

    def _clean_work_cache(self):
        targets = find_work_cleanup_paths(self.work_dir)
        if not targets:
            QMessageBox.information(self, lang.T('Bersihkan Cache & Temp'),
                                    lang.T('Folder Work sudah bersih — tidak ada file cache sementara.'))
            return
        sz = sum(path_size(p) for p in targets)
        msg = (f"{lang.T('Bersihkan')} {len(targets)} {lang.T('file/folder cache sementara di Work')} "
               f"({format_bytes(sz)})?\n\n"
               f"{lang.T('Proyek tersimpan di proyek\\ dan Hasil Export di HASIL\\ tidak tersentuh.')}")
        if QMessageBox.question(self, lang.T('Bersihkan Cache & Temp'), msg,
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        deleted, freed, errs = delete_paths(targets, [self.work_dir])
        self.changed = self.changed or (deleted > 0)
        self.refresh()
        if errs:
            QMessageBox.warning(self, lang.T('Sebagian gagal dihapus'), '\n'.join(errs[:10]))
        else:
            QMessageBox.information(
                self, lang.T('Selesai'),
                f"{lang.T('Cache dibersihkan:')} {deleted} {lang.T('item')} · {lang.T('Ruang bebas')}: {format_bytes(freed)}.",
            )
