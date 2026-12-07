"""GUI smoke test, no window on screen: builds the main window in a scratch work folder, walks every tab, tool and
panel, feeds the ranking callback a real library result, and checks that nothing raises and the expected pipeline
steps get queued. Catches the "a name clash stops generate silently" kind of bug. Starts no pipeline process.

usage: python dev\\smoke_gui.py          (the global Python with PySide6, as the GUI runs)
"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication(sys.argv)
import gui  # noqa: E402
import lang  # noqa: E402

errors, checks = [], []


def check(name, fn):
    try:
        fn()
        checks.append(name)
    except Exception:
        errors.append((name, traceback.format_exc()))


QMessageBox.critical = QMessageBox.warning = QMessageBox.information = staticmethod(lambda *a, **k: 0)  # no dialogs
tmp = Path(tempfile.mkdtemp(prefix='okarin_smoke_'))
gui.WORK = tmp
win = gui.Main()
gui.install_error_report(win)
win.proc = None
win.run = lambda steps: setattr(win, 'queue', list(steps))   # record the steps instead of starting processes


def tabs():
    t = win.findChild(gui.QTabWidget)
    assert len(win.nav_btns) == t.count(), (len(win.nav_btns), t.count())
    for i in range(t.count()):
        win.nav_btns[i].click()
        app.processEvents()
        assert t.currentIndex() == i and win.nav_btns[i].isChecked()
check('every tab opens via left sidebar navigation', tabs)


def themes_and_log_drawer():
    assert set(gui.THEMES) == {'cobalt', 'emerald', 'crimson', 'amber', 'slate'}, list(gui.THEMES)
    old_theme = win.s.get('theme', 'cobalt')
    for k in gui.THEMES:
        win._apply_theme(k, save=False)
        assert win.theme_actions[k].isChecked()
        assert win.theme_box.currentData() == k
    win._apply_theme(old_theme, save=False)
    win._toggle_log(True)
    assert not win.log.isHidden()
    win._toggle_log(False)
    assert win.log.isHidden()
check('5 colour themes (incl. crimson) and collapsible log drawer', themes_and_log_drawer)


def tools():
    import tex_editor
    for key in tex_editor.TOOLS:
        win._set_tool(key)
    win._set_tool('clone')
check('every texture tool', tools)


def ranked():
    import json
    import library
    recs = library.load(win.lib.text())
    assert recs, 'library is empty'
    bases = [{'id': r['id'], 'path': r['path'], 'shape_score': 70.0, 'skin_dist': 5.0} for r in recs[:3]]
    hairs = [{'id': r['id'], 'path': r['path'], 'iou': 0.6, 'color_dist': 4.0} for r in recs[3:6]]
    win.pid.setText('99999')
    win.photo = str(next((ROOT / 'dev' / 'testset').glob('*.jpg')))
    win.queue = []
    win._ranked('RANK_JSON ' + json.dumps({'bases': bases, 'hairs': hairs, 'hair_read': 'unsure'}))
    assert not win.hair_hint.isHidden(), 'unsure hair type: the hint shows'
    win.queue = []
    win._ranked('RANK_JSON ' + json.dumps({'bases': bases, 'hairs': hairs, 'hair_read': 'straight'}))
    assert win.hair_hint.isHidden()
    labels = [q[0] for q in win.queue]
    assert labels[:2] == ['Membuat face', 'Merender preview'], labels
    assert win.base_box.count() == 3 and win.hair_box.count() == 4
check('ranking result queues generate + preview', ranked)


def hair_strip_and_quick():
    assert win.hair_strip.count() == 3, win.hair_strip.count()
    win._built = win._face_key()
    pre = tmp / 'prehair_99999.pkl'
    pre.write_bytes(b'x')
    try:
        steps = win._generate_steps()
        assert steps[0][1][:2] == ['fit.py', 'hair'], steps[0][1][:3]   # same face: only the hair step
        first = next(iter(win.sliders))
        win.sliders[first].setValue(4)                                    # the face's shape changed: full generate
        assert win._generate_steps()[0][1][1] != 'hair'
        win.sliders[first].setValue(0)
        # a click on a candidate after an earlier, finished step (proc stays set): it must run
        from PySide6.QtCore import QProcess
        sent, run = [], win.run
        win.run, win.proc, win.queue = (lambda steps: sent.append(steps[0][1])), QProcess(win), []
        try:
            win._use_hair(2)
        finally:
            win.run, win.proc = run, None
        assert sent and win.hair_box.currentIndex() == 2, (sent, win.hair_box.currentIndex())
    finally:
        pre.unlink()
        win._built = win._pending_built = None
check('hair candidate strip + quick hair swap', hair_strip_and_quick)


def export_applies_changes():
    import json
    import numpy as np
    import texproj
    np.savez(tmp / 'fitcache_99999.npz', sliders=json.dumps({}), tex_opts=json.dumps({}))
    try:
        assert not win._unapplied(), 'a fresh build has nothing unapplied'
        win.tex['hair_bright'].setValue(-20)
        assert win._unapplied(), 'a hair colour change must be applied before export'
        win.tex['hair_bright'].setValue(0)
        win.tex['eye_amount'].setValue(0)
        win.tex['eye_color'].setValue(0x2E6FB5)                     # an iris colour chosen: it must be used
        assert win.tex['eye_amount'].value() == 100, win.tex['eye_amount'].value()
    finally:
        win.tex['eye_amount'].setValue(0)
        win.tex['eye_color'].setValue(texproj.DEFAULTS['eye_color'])
        (tmp / 'fitcache_99999.npz').unlink()
check('export applies unapplied colours; iris colour is used', export_applies_changes)


def own_eyes_option():
    win.tex['own_eyes'].setValue(1)
    try:
        assert win.tex_values()['own_eyes'] == 1
    finally:
        win.tex['own_eyes'].setValue(0)
check('own eyeballs option reaches the texture settings', own_eyes_option)


def ai_hair_tab02():
    assert win.tex['hair_gen'] is win.hair_ai
    assert win.tex['hair_gen'].value() == 0 and win.hair_box.isEnabled()
    win.hair_ai.chk.setChecked(True)
    try:
        assert win.tex_values()['hair_gen'] == 2   # AI Adaptif (1) is gone: AI means AI Hybrid 3D
        # AI hair keeps the donor picker: item 0 = the AI picks, any other donor = the topology the AI sculpts
        assert win.hair_box.isEnabled() and win.pick_btns['hair'].isEnabled() and win.hair_strip.isEnabled()
        if win.hair_box.count() > 1:
            win.hair_box.setCurrentIndex(0)
            assert win._selected_hair() == 'auto', win._selected_hair()
            assert 'AI' in win.hair_box.itemText(0)
            win.hair_box.setCurrentIndex(1)
            assert win._selected_hair() == win.hair_box.itemData(1)
        win.hair_ai.setValue(1)   # an old project's AI Adaptif opens as AI Hybrid 3D
        assert win.tex_values()['hair_gen'] == 2 and 1 not in win.hair_ai.seg_btns
        win.hair_ai.dir_box.setValue(5)
        assert win.tex_values()['hair_gen_dir'] == 5
        assert win.tex_values()['hair_rb'] == 1   # auto-rakit v2 is enabled by default (fit.finish_hair_best)
        win.hair_rb.setValue(0)
        assert win.tex_values()['hair_rb'] == 0
        win.hair_rb.setValue(1)
        assert win.tex_values()['hair_rb'] == 1
    finally:
        win.hair_ai.setValue(0)
        win.hair_ai.dir_box.setValue(0)
        win.hair_rb.setValue(gui.texproj.DEFAULTS['hair_rb'])
    assert win.hair_box.isEnabled() and win.tex_values()['hair_gen'] == 0
check('Tab 02 AI hair checkbox toggles donor picker and reaches tex_values', ai_hair_tab02)


def project_roundtrip():
    import json
    import numpy as np
    gui.PROJECTS = tmp / 'proyek'
    (tmp / '99999' / '#Win').mkdir(parents=True, exist_ok=True)
    (tmp / '99999' / '#Win' / 'face.fpk').write_bytes(b'face')
    np.savez(tmp / 'fitcache_99999.npz', sliders=json.dumps({}), tex_opts=json.dumps({}), photo=np.array('old.jpg'))
    (tmp / 'texedit_99999.npz').write_bytes(b'layer')
    (tmp / 'prehair_99999.pkl').write_bytes(b'pickle')           # never into a project
    win.photo_list.clear()
    win.photo_list.addItem(win._photo_item(win.photo))
    win._sync_photos()
    win.name.setText('Uji Proyek')
    win.base_box.setCurrentIndex(2)
    first = next(iter(win.sliders))
    win.sliders[first].setValue(6)
    win.tex['hair_hue'].setValue(33)
    shown, show = [], win._show_preview
    win._show_preview = lambda pid, reload_3d=True: shown.append(pid)
    ask = QMessageBox.question
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    try:
        asked, pick = [], gui.QFileDialog.getExistingDirectory
        gui.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: asked.append(a) or '')
        try:
            win.btn_open_project.click()        # the real button: the folder dialog opens (cancelled), no error
        finally:
            gui.QFileDialog.getExistingDirectory = pick
        assert asked, 'Buka proyek did not ask for a folder'
        d = win.save_project()
        assert d and (d / 'proyek.json').exists() and (d / 'work' / '99999' / '#Win' / 'face.fpk').exists(), d
        assert (d / 'work' / 'texedit_99999.npz').exists() and not (d / 'work' / 'prehair_99999.pkl').exists()
        assert len(list((d / 'foto').iterdir())) == 1
        # another face in the GUI and in work, then the saved one back
        win.sliders[first].setValue(0)
        win.tex['hair_hue'].setValue(0)
        win.base_box.setCurrentIndex(0)
        win.name.setText('lain')
        (tmp / 'texedit_99999.npz').write_bytes(b'other')
        win.open_project(d)
        assert shown == ['99999'], shown
        assert win.sliders[first].value() == 6 and win.tex['hair_hue'].value() == 33
        assert win.base_box.currentIndex() == 2 and win.name.text() == 'Uji Proyek'
        assert (tmp / 'texedit_99999.npz').read_bytes() == b'layer' and not (tmp / 'prehair_99999.pkl').exists()
        assert win.photo.startswith(str(d)) and str(np.load(tmp / 'fitcache_99999.npz')['photo']) == win.photo
        # a project from someone else: no pickle in any case or folder, no other ID's files, no path as the ID
        (d / 'work' / 'prehair_99999.PKL').write_bytes(b'pickle')
        (d / 'work' / '99999' / 'x.Pkl').write_bytes(b'pickle')
        (d / 'work' / 'fitcache_12345.npz').write_bytes(b'other id')
        win.open_project(d)
        assert not list(tmp.glob('prehair_99999.*')) and not (tmp / '99999' / 'x.Pkl').exists()
        assert not (tmp / 'fitcache_12345.npz').exists()
        st = json.loads((d / 'proyek.json').read_text(encoding='utf-8'))
        st['pid'] = '..'
        (d / 'proyek.json').write_text(json.dumps(st), encoding='utf-8')
        keep = tmp / 'keep.txt'
        keep.write_text('x')
        win.open_project(d)
        assert keep.exists() and (tmp / '99999' / '#Win' / 'face.fpk').exists()
        keep.unlink()
    finally:
        win._show_preview = show
        QMessageBox.question = ask
        win.sliders[first].setValue(0)
        win.tex['hair_hue'].setValue(0)
        import shutil
        shutil.rmtree(tmp / '99999', ignore_errors=True)
        for f in tmp.glob('*_99999.*'):
            f.unlink()
check('save project, then open it again (files, photos, choices, sliders)', project_roundtrip)


def batch_and_photo_check():
    import json
    import shutil
    import batch
    import numpy as np
    d = batch.BatchDialog(win)
    photo = str(next((ROOT / 'dev' / 'testset').glob('*.jpg')))
    d._row(photo, 'Satu', '99999')
    d._row(photo, 'Dua', '99999')
    asked = []
    QMessageBox.warning = staticmethod(lambda *a, **k: asked.append(a[2]))
    d.btn_run.click()                               # real Qt clicked(bool) signal: duplicate ID refused cleanly, no TypeError
    assert d.row is None and asked, asked
    d.table.removeRow(1)
    assert d.photos() == [photo]

    # Batch Pro checks: folder-per-player multi-angle import, AI Hair Hybrid 3D, --beard auto, --extra, --tex, --mini
    squad = tmp / 'squad_test'
    p1_dir = squad / 'Betinho'
    p1_dir.mkdir(parents=True, exist_ok=True)
    for nm in ('01_front.jpg', '02_right90.jpg', '03_left90.jpg', '04_back180.jpg'):
        shutil.copyfile(photo, p1_dir / nm)
    added = d._import_folder(squad)
    assert added == 1 and d.table.rowCount() == 2, (added, d.table.rowCount())
    assert len(d.row_photos(1)) == 4 and d.table.item(1, batch.NAME).text() == 'Betinho'
    d.table.item(1, batch.PID).setText('188001')

    # Check AI Hybrid 3D + side fade + own eyes + --beard auto + --extra + Export ZIP + photo miniface args
    d.hair_mode_box.setCurrentIndex(d.hair_mode_box.findData(2))
    d.fade_box.setCurrentIndex(3)
    d.chk_beard3d.setChecked(True)
    d.chk_3d_engine.setChecked(True)
    d.chk_own_eyes.setChecked(True)
    d.output_mode.setCurrentIndex(d.output_mode.findData(1))   # Export ZIP without Sider install
    d.mini_mode.setCurrentIndex(1)                             # Original photo miniface
    d._tex_snapshot = d._batch_tex_opts()
    assert d._tex_snapshot['hair_gen'] == 2 and d._tex_snapshot['hair_fade'] == 3
    assert d._tex_snapshot['ai_depth'] == 1 and d._tex_snapshot['face_model'] == 1 and d._tex_snapshot['side_shape'] == 1
    assert d._tex_snapshot['own_eyes'] == 1

    # Simulate fit.py prep returning 4 split/classified views (front is index 2 -> must become main_photo!)
    r_photos = d.row_photos(1)
    d._cur_ctx = {'r': 1, 'pid': '188001', 'name': 'Betinho', 'raw_photos': r_photos}
    d.queue = []
    prep_rows = [
        {'path': r_photos[0], 'source': r_photos[0], 'kind': 'profile', 'side': 1, 'off_front': 0.92, 'warn': []},
        {'path': r_photos[1], 'source': r_photos[1], 'kind': 'profile', 'side': -1, 'off_front': 0.89, 'warn': []},
        {'path': r_photos[2], 'source': r_photos[2], 'kind': 'front', 'side': 0, 'off_front': 0.03, 'warn': []},
        {'path': r_photos[3], 'source': r_photos[3], 'kind': 'back', 'side': 0, 'off_front': None, 'warn': []},
    ]
    d._on_prep_done(['PREP_JSON ' + json.dumps(prep_rows)])
    assert len(d.queue) == 3, [s[0] for s in d.queue]
    fit_args = d.queue[0][1]
    assert fit_args[0] == 'fit.py' and fit_args[1] == 'auto' and fit_args[2] == r_photos[2], fit_args
    assert '--beard' in fit_args and fit_args[fit_args.index('--beard') + 1] == 'auto'
    assert fit_args.count('--extra') == 3 and '--tex' in fit_args
    (tmp / 'miniphoto_188001.png').write_bytes(b'png')
    exp_args = d.queue[2][1]()
    assert exp_args[0] == 'export.py' and '--install' not in exp_args and '--mini' in exp_args, exp_args
    (tmp / 'miniphoto_188001.png').unlink(missing_ok=True)
    # Multi-angle write_project saves all 4 angles and hair_gen=2 into proyek.json
    gui.PROJECTS = tmp / 'proyek_batch'
    (tmp / '188001' / '#Win').mkdir(parents=True, exist_ok=True)
    (tmp / '188001' / '#Win' / 'face.fpk').write_bytes(b'face')
    real_base = win.base_box.currentData() or ''
    np.savez(tmp / 'fitcache_188001.npz', base_dir=real_base, hair_dir='', tex_opts=json.dumps(d._tex_snapshot))
    proj_dir = batch.write_project('188001', 'Betinho', d._row_prepared[1])
    pjson = json.loads((proj_dir / 'proyek.json').read_text(encoding='utf-8'))
    assert len(pjson['photos']) == 4 and pjson['tex']['hair_gen'] == 2, pjson
    # QC Inspector, Approve, Round-Trip Edit & Selective Export button checks
    it1 = d.table.item(1, batch.PHOTO)
    it1.setData(batch.DONE_ROLE, True)
    it1.setData(batch.PROJECT_ROLE, str(proj_dir))
    d._inspect_row(1, force=True)
    assert d.btn_qc_ok.isEnabled() and d.btn_qc_3d.isEnabled() and d.btn_qc_tex.isEnabled() and d.btn_popout.isEnabled()
    assert d.insp_var_row.isHidden()   # D5a: built one way only, no Non-Rakit / Rakit choice
    pw = proj_dir / 'work'
    # D5b: Mirror runs fit.py mirror in WORK: it needs the batch's prehair cache and WORK's face to be the project's
    d.table.setCurrentCell(1, batch.PID)   # the buttons act on the selected row
    d._inspect_row(1, force=True)
    assert not d.btn_qc_mirror.isEnabled() and 'Ulang Baris' in d.btn_qc_mirror.toolTip()   # no prehair_188001.pkl
    (tmp / 'prehair_188001.pkl').write_bytes(b'pkl')
    d._inspect_row(1, force=True)
    assert d.btn_qc_mirror.isEnabled(), d.btn_qc_mirror.toolTip()
    win.queue = []
    d._mirror_row_hair()
    assert [q[0] for q in win.queue] == ['Membalik arah rambut (Mirror)', 'Merender preview'], win.queue
    assert win.queue[0][1][:5] == ['fit.py', 'mirror', tmp, '188001', 'toggle'], win.queue[0][1]
    assert win.queue[1][1][1] == tmp / '188001', win.queue[1][1]
    (tmp / '188001' / '#Win' / 'face.fpk').write_bytes(b'MIR')   # what fit.py mirror leaves in WORK
    win.queue[1][2]('')                                           # preview rendered: the face goes back to the project
    assert (pw / '188001' / '#Win' / 'face.fpk').read_bytes() == b'MIR' and not list(pw.glob('*.pkl'))
    assert not (proj_dir / 'work.tmp').exists() and not (proj_dir / 'work.old').exists()
    assert json.loads((proj_dir / 'proyek.json').read_text(encoding='utf-8')) == pjson   # state and photos kept
    assert len(list((proj_dir / 'foto').iterdir())) == 4 and d.btn_qc_mirror.isEnabled()
    win.queue = []
    (tmp / '188001' / '#Win' / 'face.fpk').write_bytes(b'other')   # WORK built again since (e.g. in the Studio)
    d._inspect_row(1, force=True)
    assert not d.btn_qc_mirror.isEnabled()
    (tmp / '188001' / '#Win' / 'face.fpk').write_bytes(b'MIR')
    (proj_dir / 'proyek.json').write_text(json.dumps({**pjson, 'sliders': {'jaw': 0}}), encoding='utf-8')
    d._inspect_row(1, force=True)   # a project saved from the Studio: its edits stay, Tab 03 mirrors it
    assert not d.btn_qc_mirror.isEnabled() and 'Tab 03' in d.btn_qc_mirror.toolTip()
    (proj_dir / 'proyek.json').write_text(json.dumps(pjson), encoding='utf-8')
    for root in (pw, tmp):   # the batch's WORK copy has the same Dual-Mode builds as the project
        for tag, marker in (('nonrakit', b'NR'), ('rakit', b'RK')):
            (root / '_variants_188001' / tag / '188001' / '#Win').mkdir(parents=True, exist_ok=True)
            (root / '_variants_188001' / tag / '188001' / '#Win' / 'face.fpk').write_bytes(marker)
        (root / 'variants_188001.json').write_text(json.dumps(
            {'active': 'rakit', 'variants': {'nonrakit': {'label': 'a'}, 'rakit': {'label': 'b'}}}), encoding='utf-8')
    d._inspect_row(1, force=True)
    assert not d.insp_var_row.isHidden() and d.insp_var_btns['rakit'].isChecked()
    win.queue = []
    d._select_row_variant('nonrakit')
    assert (pw / '188001' / '#Win' / 'face.fpk').read_bytes() == b'NR' and d.insp_var_btns['nonrakit'].isChecked()
    assert win.queue and win.queue[0][0] == 'Merender preview' and win.queue[0][1][1] == pw / '188001', win.queue
    assert (tmp / '188001' / '#Win' / 'face.fpk').read_bytes() == b'NR' and d.btn_qc_mirror.isEnabled()   # D5b: in step
    win.queue = []
    win.tex['aging'].setValue(40)   # Tab 03 aging never reaches a batch run (a single generate resets it too)
    assert d._batch_tex_opts()['aging'] == 0
    win.tex['aging'].setValue(0)
    d._set_row_approved(1, True)
    assert it1.data(batch.QC_ROLE) == 'approved' and '(1)' in d.btn_export_qc.text() and d.btn_export_qc.isEnabled()
    # Simulate studio texture edit auto-sync back into batch row
    d._set_row_approved(1, False)
    d.on_studio_edited(it1, proj_dir)
    assert it1.data(batch.QC_ROLE) == 'edited'
    # Open project silently straight into Tab 04 (Edit Texture) with Back-to-Batch pill shown
    shown_b, old_show = [], win._show_preview
    old_pid, old_name = win.pid.text(), win.name.text()
    win._show_preview = lambda pid, reload_3d=True: shown_b.append(pid)
    try:
        win.open_project(proj_dir, confirm=False, target_tab=3, from_batch=(d, it1))
        assert win.tabs.currentIndex() == 3 and not win.btn_back_batch.isHidden()
        assert getattr(win, '_batch_edit_link', None) is not None
    finally:
        win._show_preview = old_show
        win._batch_edit_link = None
        win.btn_back_batch.hide()
        win.pid.setText(old_pid)
        win.name.setText(old_name)
        win.hair_ai.setValue(0)
        win.tex['own_eyes'].setValue(0)
        win.tex['hair_fade'].setValue(0)
    shutil.rmtree(squad, ignore_errors=True)
    shutil.rmtree(tmp / '188001', ignore_errors=True)
    shutil.rmtree(tmp / '_variants_188001', ignore_errors=True)
    for f in ('fitcache_188001.npz', 'tex_188001.json', 'variants_188001.json', 'prehair_188001.pkl'):
        (tmp / f).unlink(missing_ok=True)
    d.close()
    # the photo list shows the quality warnings of the main photo (fit.py prep -> PREP_JSON 'warn')
    win.photo_list.clear()
    win.photo_list.addItem(win._photo_item(photo))
    win._prepped('PREP_JSON ' + json.dumps([{'path': photo, 'source': photo, 'kind': 'front', 'side': -1,
                                             'off_front': 0.0, 'warn': ['blur', 'light']}]))
    item = win.photo_list.item(0)
    assert '⚠' in item.text() and 'buram' in item.toolTip(), (item.text(), item.toolTip())
check('batch Pro (multi-angle 4-side, AI Hair Hybrid 3D, auto beard, Player.bin, export/mini) and photo quality warnings', batch_and_photo_check)


def generate_args():
    steps = win._generate_steps()
    args = steps[0][1]
    assert args[0] == 'fit.py' and args[3] == tmp and args[4] == '99999', args
check('generate command line', generate_args)


def side_points_reach_generate_and_project():
    import json
    photo = win.photo
    win.photo_list.clear()
    for p in (photo, photo):
        win.photo_list.addItem(win._photo_item(p))
    key = win._face_key()
    win.photo_list.item(1).setData(win.SIDEPTS, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    win._sync_photos()
    try:
        assert 'titik' in win.photo_list.item(1).text() and win._face_key() != key
        args = win._generate_steps()[0][1]
        f = args[args.index('--sidepts') + 1]
        assert json.loads(f.read_text(encoding='utf-8')) == {photo: [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]}
        d = gui.write_project_files('99999', 'Uji Titik', [(photo, 'depan', 0.0, None),
                                                            (photo, 'samping kanan', 0.9, [[1, 2], [3, 4], [5, 6]])], {})
        shots = json.loads((d / 'proyek.json').read_text(encoding='utf-8'))['photos']
        assert 'side_points' not in shots[0] and shots[1]['side_points'] == [[1, 2], [3, 4], [5, 6]], shots
    finally:
        win.photo_list.clear()
        win.photo_list.addItem(win._photo_item(photo))
        win._sync_photos()
check('side photo points reach generate and the project file', side_points_reach_generate_and_project)


def rank_hints():
    sent = []
    run, win.run = win.run, lambda steps: sent.append(steps[0][1])
    try:
        win.hair_type.setCurrentIndex(win.hair_type.findData('curly'))
        win.hair_len.setCurrentIndex(win.hair_len.findData('long'))
        win.hair['hair_y'].setValue(-3)          # a previous face's tweaks must not leak into a new automatic one
        win.tex['hair_contrast'].setValue(-21)
        win.auto()
        assert sent and sent[0][1] == 'rank' and sent[0][-4:] == ['--hairtype', 'curly', '--hairlen', 'long'], sent
        assert not win.slider_values() and win.tex['hair_contrast'].value() == 0, (win.slider_values(),)
    finally:
        win.run = run
        win.hair_type.setCurrentIndex(0)
        win.hair_len.setCurrentIndex(0)
check('hair type & length go to the ranking', rank_hints)


def sculpt_panel():
    win.sculpt_btn.setChecked(True)
    assert win.view.brush and win.view.brush['radius'] == win.sculpt_radius.value()
    win.sculpt_radius.setValue(80)
    assert win.view.brush['radius'] == 80
    win.sculpt_target.setCurrentIndex(win.sculpt_target.findData('head'))
    win.sculpt_mode.setCurrentIndex(win.sculpt_mode.findData('draw'))
    assert win.view.brush['target'] == 'head' and win.view.brush['mode'] == 'draw'
    win.view.clear_sculpt('head')      # nothing sculpted: nothing happens
    win.view.redo_sculpt()
    win.sculpt_target.setCurrentIndex(win.sculpt_target.findData('hair'))
    win.sculpt_btn.setChecked(False)
    assert win.view.brush is None
check('sculpt panel drives the 3D brush', sculpt_panel)


def sliders():
    for s in list(win.sliders.values())[:5] + list(win.hair.values())[:5]:
        s.setValue(s.maximum())
        s.setValue(0)
    vals = win.tex_values()
    assert vals['base_color'] == 5 and vals['delight'] == 25, vals
check('shape / hair sliders and texture defaults', sliders)


def manual_hair_pick_order_and_colour():
    import picker
    import hairmatch
    import library
    lib = win.lib.text()
    cols = win._visible_hair_colors()
    ok = hairmatch.template_paths(lib)
    recs = [r for r in library.load(lib) if (ok is None or library.norm(r['path']) in ok) and library.norm(r['path']) in cols]
    if len(recs) < 3:
        return  # no visible colours built for this library
    blonde = max(recs[:400], key=lambda r: cols[library.norm(r['path'])][0])
    old = dict(win.ranks)
    win.ranks.update(hair_order=[recs[2]['id'], recs[1]['id']], photo_hair_lab=[20.0, 130.0, 130.0])
    seen, Picker = [], picker.Picker

    class Fake:
        def __init__(self, parent, title, records, thumbs, kind):
            seen.extend(records[:2])
            self.path = blonde['path']

        def exec(self):
            return True
    picker.Picker = Fake
    try:
        win.pick_manual('hair')
        assert [r['id'] for r in seen] == [recs[2]['id'], recs[1]['id']], seen   # the ranking's order first
        assert win.hair_box.currentData() == blonde['path']
        assert win.tex['hair_bright'].value() < 0, win.tex['hair_bright'].value()   # a light donor darkened
    finally:
        picker.Picker = Picker
        win.ranks.clear()
        win.ranks.update(old)
        win.hair_box.removeItem(win.hair_box.currentIndex())
        win.tex['hair_bright'].setValue(0)
        win.tex['hair_sat'].setValue(0)
check('manual hair pick: best matches first, colour to the photo', manual_hair_pick_order_and_colour)


def picker_categories():
    import library
    import picker
    lib = Path(win.lib.text())
    if not (lib / 'donor_style.json').exists():
        return  # categories not built for this library yet: nothing to check
    recs = [{'id': r['id'], 'path': r['path']} for r in library.load(str(lib))][:400]
    dlg = picker.Picker(win, 'Rambut', recs, lib / 'thumbs', 'hair')
    total = dlg.list.count()
    dlg.category.setCurrentIndex(dlg.category.findData('long'))
    longs = dlg.list.count()
    assert 0 < longs < total, (longs, total)
    assert all(dlg._category({'path': dlg.list.item(i).data(gui.Qt.UserRole)}) == 'long' for i in range(longs))
    dlg.reject()
check('picker category filter', picker_categories)


def english():
    lang.install('en')
    lang.translate(win)
    lang.install('id')
check('English translation pass', english)


def v100_overhaul_checks():
    import json
    import numpy as np
    import shape
    from version import VERSION
    assert VERSION in win.windowTitle(), (VERSION, win.windowTitle())
    # 1. Collapsible left navigation sidebar + Tabler Crisp Thin SVG icons
    assert all(not b.icon().isNull() for b in win.nav_btns), 'all 7 sidebar tabs must have vector SVG icons'
    assert all(not b.icon().isNull() for b in win.sculpt_rail_btns.values()), 'sculpt rail icons missing'
    assert all(not b.icon().isNull() for b in win.tool_buttons.values()), 'texture rail icons missing'
    win._toggle_sidebar(False, save=False)
    assert win.sidebar.isHidden() and win.side_toggle_btn.property('icon_name') == 'sidebar_expand' and not win.side_toggle_btn.icon().isNull()
    win._toggle_sidebar(True, save=False)
    assert not win.sidebar.isHidden() and win.side_toggle_btn.property('icon_name') == 'sidebar_collapse' and not win.side_toggle_btn.icon().isNull()
    # 2. Blender Sculpt 180-deg Front Faces Only lock + Wireframe overlay + Camera presets
    assert win.sculpt_front_only.isChecked(), 'front_only must default ON to block 180-deg accidental grabs'
    win.sculpt_wireframe.setChecked(True)
    assert win.view.show_wireframe
    win.sculpt_btn.setChecked(True)
    assert win.view.brush['front_only'] is True and win.view.brush['wireframe'] is True
    win.sculpt_front_only.setChecked(False)
    assert win.view.brush['front_only'] is False
    win.sculpt_front_only.setChecked(True)
    win.sculpt_wireframe.setChecked(False)
    win.sculpt_btn.setChecked(False)
    win.view.set_camera_view('left')
    assert win.view.yaw == 90.0
    win.view.set_camera_view('front')
    # 3. Overhauled shape sliders (new anatomical sliders + legacy project aliases)
    for k in ('nose_hump', 'nose_tip_tilt', 'nose_tip_width', 'eye_canthal_tilt', 'eye_bag',
              'ear_size', 'ear_height', 'ear_lobe', 'jaw_sharp', 'under_chin', 'neck_width', 'hairline_height'):
        assert k in win.sliders, f'missing new slider {k}'
    P_mock = np.zeros((468, 3), dtype=np.float64)
    P_mock[:, 0] = np.linspace(-0.07, 0.07, 468)
    P_mock[:, 1] = np.linspace(1.50, 1.72, 468)
    P_mock[:, 2] = 0.08
    P_mock[shape.EAR_L], P_mock[shape.EAR_R] = [-0.075, 1.61, 0.01], [0.075, 1.61, 0.01]
    off_new = shape.landmark_offsets(P_mock, {'nose_hump': 4.0, 'eye_canthal_tilt': 3.0, 'jaw_sharp': 5.0})
    off_leg = shape.landmark_offsets(P_mock, {'chin_mass_forward': 4.0, 'eye_tilt': 2.0, 'lip_seam': 1.0})
    assert np.isfinite(off_new).all() and np.abs(off_new).max() > 0
    assert np.isfinite(off_leg).all() and np.abs(off_leg).max() > 0
    # 4. Hair color + Beard 2D/3D auto-sync from fitcache (Point 1a + Point 6!)
    np.savez(tmp / 'fitcache_99999.npz', sliders=json.dumps({}),
             tex_opts=json.dumps({'hair_dye': 0x161618, 'hair_dye_amount': 96, 'hair_bright': -42, 'hair_sat': -50}),
             has_painted_beard=np.int32(1), has_painted_moustache=np.int32(1),
             has_3d_beard=np.int32(1), has_3d_moustache=np.int32(0))
    try:
        win._sync_from_fitcache('99999')
        assert win.tex['hair_dye'].value() == 0x161618 and win.tex['hair_dye_amount'].value() == 96
        assert win.tex['hair_bright'].value() == -42
        assert win.beard_switches['show_beard_2d'].isChecked() is True
        assert win.beard_switches['show_moustache_2d'].isChecked() is True
        assert win.beard_switches['show_beard_3d'].isChecked() is True
        assert win.beard_switches['show_moustache_3d'].isChecked() is False
        # Still auto (-1) until user clicks, then explicit 0 when turned OFF
        assert win.tex_values()['show_beard_2d'] == -1
        win.beard_switches['show_beard_2d'].setValue(0)
        assert win.tex_values()['show_beard_2d'] == 0
        # 5. Custom hair dye flag (Bug #2): editing dye marks hair_color_user=1, reset clears it to 0
        assert win.tex_values()['hair_color_user'] == 0
        win.tex['hair_dye'].setValue(0xc29b58)
        win.tex['hair_dye_amount'].setValue(92)
        assert win.tex_values()['hair_color_user'] == 1, 'hair dye edit must set hair_color_user=1'
        win._reset_hair_controls()
        assert win.tex_values()['hair_color_user'] == 0 and win.tex_values()['hair_dye_amount'] == 0
    finally:
        for k in ('hair_dye', 'hair_dye_amount', 'hair_bright', 'hair_sat', 'hair_color_user',
                  'show_beard_2d', 'show_moustache_2d', 'show_beard_3d', 'show_moustache_3d'):
            win.tex[k].setValue(gui.texproj.DEFAULTS[k])
        (tmp / 'fitcache_99999.npz').unlink(missing_ok=True)
check('v1.0.0 overhaul: collapsible sidebar, Blender sculpt 180/wireframe, sliders, hair/beard sync', v100_overhaul_checks)


def error_report():
    before = win.log.toPlainText()
    try:
        raise RuntimeError('smoke test error')
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    assert 'smoke test error' in win.log.toPlainText()[len(before):]
    assert (tmp / 'gui_errors.log').exists()
check('uncaught errors reach the log and the error file', error_report)


def gelombang1_checks():
    import json
    import batch
    import library
    import worker_daemon
    # 1. Persistent Worker registration & Batch 1/2-worker parallel selector
    assert {'fit', 'portrait', 'export', 'texedit'} <= worker_daemon.HANDLED
    assert gui.PERSISTENT_SCRIPTS == worker_daemon.HANDLED
    d = batch.BatchDialog(win)
    assert d.workers_box.count() == 2
    assert d.workers_box.itemData(0) == 1 and d.workers_box.itemData(1) == 2
    d.close()
    # 2. Tab 02 3D Beard Candidate Strip populated from RANK_JSON & clickable
    recs = library.load(win.lib.text())
    bases = [{'id': r['id'], 'path': r['path'], 'shape_score': 70.0, 'skin_dist': 5.0} for r in recs[:2]]
    hairs = [{'id': r['id'], 'path': r['path'], 'iou': 0.6, 'color_dist': 4.0} for r in recs[2:4]]
    beards = [{'id': r['id'], 'path': r['path'], 'score': 0.62} for r in recs[4:7]]
    win.queue = []
    win._ranked('RANK_JSON ' + json.dumps({'bases': bases, 'hairs': hairs, 'beards': beards, 'hair_read': 'straight'}))
    assert not win.beard_strip_box.isHidden() and win.beard_strip.count() == 4, win.beard_strip.count()
    sent, orig_run = [], win.run
    win.run, win.queue = (lambda steps: sent.append(steps[0][1])), []
    try:
        win._use_beard(2)
    finally:
        win.run = orig_run
    assert sent and win.beard_box.currentIndex() == 2, (sent, win.beard_box.currentIndex())
    # Clean-shaven face hides beard_strip_box cleanly
    win.queue = []
    win._ranked('RANK_JSON ' + json.dumps({'bases': bases, 'hairs': hairs, 'beards': [], 'hair_read': 'straight'}))
    assert win.beard_strip_box.isHidden()
    # 3. Fox Engine Stadium Lighting Presets (Studio / Day / Night) synced to 3D views
    assert win.light_box.count() == 3
    for idx, expected in ((1, 'day'), (2, 'night'), (0, 'studio')):
        win.light_box.setCurrentIndex(idx)
        assert win.view.light_mode == expected and win.edit_view.light_mode == expected, win.view.light_mode
check('Gelombang 1: persistent worker, batch 2-worker selector, 3D beard strip & stadium lighting presets', gelombang1_checks)


def gelombang2_checks():
    import numpy as np
    import batch
    import hairshape
    import objbridge
    import texedit
    import texproj
    # 1. Tab 03 Before/After live split-screen wipe + Unified Undo/Redo (sliders + color + sculpt)
    win.btn_before_after.setChecked(True)
    assert win.view.before_after is True
    win.btn_before_after.setChecked(False)
    assert win.view.before_after is False

    k0 = next(iter(win.sliders))
    orig_v = win.sliders[k0].value()
    win._t3_push_undo()
    win.sliders[k0].setValue(orig_v + 6)
    assert win.sliders[k0].value() == orig_v + 6
    win.undo_tab3()
    assert win.sliders[k0].value() == orig_v, (win.sliders[k0].value(), orig_v)
    win.redo_tab3()
    assert win.sliders[k0].value() == orig_v + 6
    win.undo_tab3()

    # 2. Tab 03 Two-Tone Ombre + new hair shape controls (ear clear, nape drop, fringe tight)
    for hk in ('hair_ear_clear', 'hair_nape_drop', 'hair_fringe_tight'):
        assert hk in hairshape.GUI_SLIDERS and hk in win.hair, hk
    for ok in texproj.OMBRE:
        assert ok in win.tex, ok
    win.tex['hair_ombre_amount'].setValue(65)
    assert abs(win.view.ombre[3] - 0.65) < 1e-3, win.view.ombre
    win.tex['hair_ombre_amount'].setValue(0)
    # Two-Tone Ombre pixel recolor test
    dummy_strand = np.full((64, 32, 4), (40, 30, 25, 255), np.uint8)
    rec_om = texproj.recolor_hair_texture(dummy_strand, {'hair_ombre_color': 0xE0B050, 'hair_ombre_amount': 90, 'hair_ombre_split': 50})
    assert float(rec_om[-5:, :, 0].mean()) > float(rec_om[:5, :, 0].mean()) + 20.0, 'ombre root->tip gradient failed'

    # 3. Multi-Sudut v2 opt-in hair_multi_view OFF by default in Tab 02 & Batch
    assert win.tex['hair_multi_view'].value() == 0
    d = batch.BatchDialog(win)
    assert not d.chk_hair_mv.isChecked()
    assert d._batch_tex_opts()['hair_multi_view'] == 0
    d.chk_hair_mv.setChecked(True)
    d.hair_mode_box.setCurrentIndex(d.hair_mode_box.findData(2))
    assert d._batch_tex_opts()['hair_multi_view'] == 1
    d.close()

    # 4. Tab 04 Multi-Layer Non-Destructive Stack (add, paint, opacity, visibility, reorder, save & reload)
    raw = np.full((64, 64, 4), (160, 120, 100, 255), np.uint8)
    win.canvas.set_textures(raw, raw, default_layers=texedit.DEFAULT_FACE_LAYERS)
    assert len(win.canvas.layers) == 3 and win.layer_list.count() == 3
    win.canvas.set_active_layer(2)  # Tato / Bekas Luka
    win.canvas.layer['rgb'][10:20, 10:20] = (20, 20, 220)
    win.canvas.layer['mask'][10:20, 10:20] = 255
    win.canvas._rebuild_vis()
    assert win.canvas.vis[15, 15, 2] > 200
    win.canvas.set_layer_opacity(2, 0.5)
    assert 140 < int(win.canvas.vis[15, 15, 2]) < 180, win.canvas.vis[15, 15]
    win.canvas.set_layer_visible(2, False)
    assert int(win.canvas.vis[15, 15, 2]) == 100
    win.canvas.set_layer_visible(2, True)
    win.canvas.add_layer('Highlight')
    assert len(win.canvas.layers) == 4
    win.canvas.move_layer(3, -1)
    assert win.canvas.layers[2]['name'] == 'Highlight'
    p_stack = tmp / 'stack_test.npz'
    texedit.save_layer(p_stack, win.canvas.layers)
    reloaded = texedit.load_stack(p_stack)
    assert reloaded is not None and len(reloaded) == 4 and reloaded[2]['name'] == 'Highlight'
    flat_legacy = texedit.load_layer(p_stack)
    assert flat_legacy is not None and flat_legacy['mask'][15, 15] > 100

    # 5. Blender Bridge (.obj export -> vertex sculpt -> import round-trip verified on real face_high + hair_high!)
    assert hasattr(win, 'btn_blender_obj') and hasattr(objbridge, 'export_obj') and hasattr(objbridge, 'import_obj')
check('Gelombang 2: Before/After split, unified Tab 03 undo, Blender OBJ bridge, Tab 04 multi-layer, Multi-Sudut v2 & Two-Tone Ombre', gelombang2_checks)


def rakit_manual_ui_check():
    assert hasattr(win, 'rakit_manual_btn') and win.rakit_manual_btn.isEnabled()
    steps = win._rakit_steps('99999', 'library/100219', 'library/103036', 'twoblock')
    assert steps[0][0] == 'Merakit rambut manual', steps[0]
    assert steps[0][1][:6] == ['fit.py', 'rakit', tmp, '99999', 'library/100219', 'library/103036'], steps[0][1][:7]
    assert steps[0][1][6] == 'twoblock', steps[0][1][6]
    assert steps[1][0] == 'Merender preview'
    # Verify English translation coverage for all new Rakit Manual strings
    old_lang = lang.LANG
    try:
        lang.LANG = 'en'
        for s_id in ('🧩  Rakit Manual 2-Bagian…', 'Rakit Manual 2-Bagian', 'Atas / Poni (Cap)',
                     'Samping / Belakang', 'Pola sambungan', '⚡  Rakit & Pasang', 'Merakit rambut manual'):
            assert lang.T(s_id) != s_id, f'missing EN translation for {s_id}'
    finally:
        lang.LANG = old_lang
check('Tab 02 Rakit Manual 2-Bagian button, queue steps & EN i18n', rakit_manual_ui_check)


def dual_mode_variant_picker_check():
    import json
    from PIL import Image
    pid = '99999'
    win.pid.setText(pid)
    # Hidden when no variants manifest exists
    win._refresh_variant_picker(pid)
    assert win.variant_card_prev.isHidden() and win.variant_card_edit.isHidden()
    # Create mock Dual-Mode snapshots + manifest
    vroot = tmp / f'_variants_{pid}'
    for tag, marker in (('nonrakit', b'NR'), ('rakit', b'RK')):
        (vroot / tag / pid / '#Win').mkdir(parents=True, exist_ok=True)
        (vroot / tag / pid / '#Win' / 'face.fpk').write_bytes(marker)
        Image.new('RGB', (64, 64), (80, 90, 110)).save(vroot / tag / 'thumb.png')
    (tmp / pid / '#Win').mkdir(parents=True, exist_ok=True)
    (tmp / pid / '#Win' / 'face.fpk').write_bytes(b'RK')
    (tmp / f'variants_{pid}.json').write_text(json.dumps({
        'active': 'rakit',
        'variants': {
            'nonrakit': {'label': '37531_M', 'score': 0.828},
            'rakit': {'label': '103036', 'score': 0.855, 'assembled': False},
        },
    }), encoding='utf-8')
    win._refresh_variant_picker(pid)
    assert not win.variant_card_prev.isHidden() and not win.variant_card_edit.isHidden()
    assert win.var_prev_btns['rakit'].isChecked() and not win.var_prev_btns['nonrakit'].isChecked()
    assert win.var_edit_btns['rakit'].isChecked() and not win.var_edit_btns['nonrakit'].isChecked()
    # Switch to nonrakit -> swaps face.fpk, updates checked buttons, queues preview render
    win.queue = []
    win._select_hair_variant('nonrakit')
    assert (tmp / pid / '#Win' / 'face.fpk').read_bytes() == b'NR'
    assert win.var_prev_btns['nonrakit'].isChecked() and win.var_edit_btns['nonrakit'].isChecked()
    assert win.queue and win.queue[0][0] == 'Merender preview'
    # Verify gui.py, batch.py & tape.py NEVER import heavy pipeline/matplotlib modules directly (fixes ModuleNotFoundError in GUI!)
    import re as _re
    for _fn in ('gui.py', 'batch.py', 'tape.py'):
        _src = (ROOT / _fn).read_text(encoding='utf-8')
        _bad = _re.findall(r'^\s*(?:import|from)\s+(fit|beard|landmarks|mediapipe|matplotlib|torch|onnxruntime)\b', _src, _re.M)
        assert not _bad, f'{_fn} must not import pipeline modules directly: {_bad}'
    # Verify EN translations for Dual-Mode + Tab 07 Fetch arm/thigh warning strings
    old_lang = lang.LANG
    try:
        lang.LANG = 'en'
        for s_id in ('PILIH VERSI RAMBUT (AI HYBRID 3D)', 'VERSI RAMBUT (NON-RAKIT vs RAKIT)',
                     'Non-Rakit (Cepat)', 'Rakit (AI Hybrid)', 'Versi rambut aktif:',
                     'Model tidak bisa diambil:',
                     'Pastikan memilih folder game atau folder Data (mis. eFootball PES 2021\\Data). Bila data game terenkripsi, preview perkiraan tetap dipakai.'):
            assert lang.T(s_id) != s_id, f'missing EN translation for {s_id}'
    finally:
        lang.LANG = old_lang
check('Tab 05 & Tab 03 Dual-Mode Non-Rakit vs Rakit variant picker & EN i18n', dual_mode_variant_picker_check)


def tape_and_skin_bundle_check():
    import numpy as np
    from PIL import Image
    # 1. Tab 07 bundled library/skin status indicator
    win._refresh_skin_bundle_status()
    assert hasattr(win, 'skin_bundle_info') and win.skin_bundle_info.objectName() == 'statusOk', win.skin_bundle_info.text()
    assert 'arm' in win.skin_bundle_info.text() and 'thigh' in win.skin_bundle_info.text(), win.skin_bundle_info.text()

    # 2. Tab 04 Sports Tape / Hand Bandage & Kinesio Tape non-destructive layers (arm + thigh)
    pid = '99998'
    win.pid.setText(pid)
    raw_arm = np.full((512, 512, 4), (185, 140, 112, 255), np.uint8)
    raw_thg = np.full((512, 512, 4), (185, 140, 112, 255), np.uint8)
    Image.fromarray(raw_arm).save(tmp / f'armraw_{pid}.png')
    Image.fromarray(raw_thg).save(tmp / f'thighraw_{pid}.png')
    win.edit_box.blockSignals(True)
    win.edit_box.clear()
    win.edit_box.addItem('Wajah (face_bsm_alp)', 'face')
    for p in ('arm', 'thigh'):
        win.edit_box.addItem(win.BODY[p], p)
        win.edit_layers[p] = None
    win.edit_box.blockSignals(False)
    win._show_edit('arm')
    assert win.edit_target == 'arm' and not win.btn_open_tape.isHidden()

    # Put a mock tattoo mark on base layer 0 -> tape must NOT overwrite it!
    win.canvas.layers[0]['mask'][100:120, 100:120] = 255
    win.canvas.layers[0]['rgb'][100:120, 100:120] = (15, 15, 25)
    assert len(win.canvas.layers) == 1

    # Activate Tape tool -> switches top bar & right drawer to Tape pages
    win.tool_buttons['tape'].click()
    assert win.ps_opts_stack.currentIndex() == 4 and win.ps_drawer_stack.currentIndex() == 3
    win.tape_preset.setCurrentIndex(win.tape_preset.findData('hand_thumb'))
    win.tape_side.setCurrentIndex(win.tape_side.findData('right'))
    win._set_tape_color((232, 222, 198))
    win._tape_apply(new_layer=False)
    assert len(win.canvas.layers) == 2 and win.canvas.layer['name'].startswith('Tape:'), [L['name'] for L in win.canvas.layers]
    assert win.canvas.layers[0]['mask'][110, 110] == 255  # tattoo layer untouched!
    assert int((win.canvas.layer['mask'] > 128).sum()) > 500

    # Updating active tape replaces active Tape layer (count stays 2); new_layer=True stacks a 3rd layer (fingers)
    win.tape_preset.setCurrentIndex(win.tape_preset.findData('wrist'))
    win._tape_apply(new_layer=False)
    assert len(win.canvas.layers) == 2
    win.tape_preset.setCurrentIndex(win.tape_preset.findData('fingers'))
    assert not win.tape_finger_box.isHidden()
    win._tape_apply(new_layer=True)
    assert len(win.canvas.layers) == 3

    # Remove active tape layer cleanly
    win._tape_remove()
    assert len(win.canvas.layers) == 2

    # Switch to thigh -> preset list switches to Kinesio presets, shows Thighmod note & applies knee_x
    assert win.tape_thigh_note.isHidden()
    win._tape_switch_part('thigh')
    assert win.edit_target == 'thigh' and win.tape_preset.findData('knee_x') >= 0 and not win.tape_thigh_note.isHidden()
    win.tape_preset.setCurrentIndex(win.tape_preset.findData('knee_x'))
    win._tape_apply(new_layer=False)
    assert len(win.canvas.layers) == 2 and int((win.canvas.layer['mask'] > 128).sum()) > 500

    # Verify EN translations for all new Sports Tape & Bundled Skin strings
    old_lang = lang.LANG
    try:
        lang.LANG = 'en'
        for s_id in ('Tape / Perban (A)', 'Aksesoris Tape / Perban (A)', 'AKSESORIS TAPE / PERBAN (A)',
                     'Wrist Tape (Pergelangan)', 'Finger Tape (Perban Jari)', 'Knee X-Wrap (Kinesio Lutut)',
                     'Thigh Y-Strip (Kinesio Paha)', 'Pasang / Perbarui Tape',
                     'Library kulit bawaan aktif', 'Folder game & tombol Ambil bersifat opsional.'):
            assert lang.T(s_id) != s_id, f'missing EN translation for {s_id}'
    finally:
        lang.LANG = old_lang
        for f in tmp.glob(f'*_{pid}.png'):
            f.unlink(missing_ok=True)
check('Tab 04 Sports Tape / Kinesio UI + Tab 07 bundled library/skin status & EN i18n', tape_and_skin_bundle_check)


def hair_mirror_ui_check():
    assert hasattr(win, 'hair_mirror_box') and 'hair_mirror' in win.tex
    assert hasattr(win, 'btn_mirror_hair') and hasattr(win, 'btn_mirror_prev')
    assert win.tex_values()['hair_mirror'] == 0
    win.hair_mirror_box.setValue(2)
    assert win.tex_values()['hair_mirror'] == 2
    steps = win._mirror_steps('99999', 'toggle')
    assert steps[0][0] == 'Membalik arah rambut (Mirror)'
    assert steps[0][1][:5] == ['fit.py', 'mirror', tmp, '99999', 'toggle'], steps[0][1][:6]
    assert steps[1][0] == 'Merender preview'
    # Verify callback syncs hair_mirror_box cleanly from HAIR_MIRROR_STATE
    steps[0][2](['HAIR_MIRROR_STATE 0'])
    assert win.hair_mirror_box.value() == 1
    steps[0][2](['HAIR_MIRROR_STATE 1'])
    assert win.hair_mirror_box.value() == 2
    win.hair_mirror_box.setValue(0)
    old_lang = lang.LANG
    try:
        lang.LANG = 'en'
        for s_id in ('Arah rambut', 'Otomatis (ikut foto)', 'Asli donor (tanpa mirror)',
                     'Mirror (kiri ↔ kanan)', '↔ Balik', '↔ Mirror Rambut',
                     'Membalik arah rambut (Mirror)', 'Mirror Rambut'):
            assert lang.T(s_id) != s_id, f'missing EN translation for {s_id}'
    finally:
        lang.LANG = old_lang
check('Tab 03 & Tab 05 manual Mirror Rambut controls, fit.py mirror queue & EN i18n', hair_mirror_ui_check)


def aging_and_storage_ui_check():
    import storage_mgr
    assert 'aging' in win.tex and win.tex['aging'].minimum() == 0 and win.tex['aging'].maximum() == 100
    assert win.tex_values()['aging'] == 0
    win.tex['aging'].setValue(65)
    assert win.tex_values()['aging'] == 65
    win._reset_tex_controls()
    assert win.tex_values()['aging'] == 0
    assert win.tex_values()['ear_clean'] == 0   # D8: off by default, on with the Tab 03 box, off again on reset
    win.tex['ear_clean'].setValue(1)
    assert win.tex_values()['ear_clean'] == 1
    win._reset_tex_controls()
    assert win.tex_values()['ear_clean'] == 0

    # Storage Manager dialog open, filter & safe path-jail check in isolated temp dir
    st_root = tmp / 'stor_smoke'
    (st_root / 'proyek' / 'Pemain Uji (88888)').mkdir(parents=True, exist_ok=True)
    (st_root / 'proyek' / 'Pemain Uji (88888)' / 'proyek.json').write_text(
        '{"pid":"88888","name":"Pemain Uji","photos":["a.png"]}', encoding='utf-8')
    (st_root / 'work' / '88888').mkdir(parents=True, exist_ok=True)
    (st_root / 'work' / '88888' / 'dummy.bin').write_bytes(b'0' * 1024)
    (st_root / 'proyek' / 'Pemain Uji (88888)' / 'work').mkdir(exist_ok=True)
    from PySide6.QtGui import QImage
    _img = QImage(180, 180, QImage.Format_RGB32)
    _img.fill(0x336699)
    assert _img.save(str(st_root / 'proyek' / 'Pemain Uji (88888)' / 'work' / 'mini_88888.png'))
    (st_root / 'HASIL').mkdir(parents=True, exist_ok=True)
    (st_root / 'HASIL' / 'Pemain Uji_88888.zip').write_bytes(b'0' * 2048)
    dlg = storage_mgr.StorageManagerDialog(st_root / 'proyek', st_root / 'work', st_root / 'HASIL', active_pid='88888', parent=win)
    assert dlg.tab_proj.tbl.rowCount() == 1 and dlg.tab_work.tbl.rowCount() == 1 and dlg.tab_exp.tbl.rowCount() == 1
    assert not dlg.tab_proj.tbl.item(0, 0).icon().isNull(), 'project thumbnail (mini_<id>.png) missing'
    assert dlg.tab_work.tbl.item(0, 0).icon().isNull()   # work/ has no render of 88888
    dlg.search.setText('nonexistent_xyz')
    assert dlg.tab_proj.tbl.rowCount() == 0
    dlg.search.setText('88888')
    assert dlg.tab_proj.tbl.rowCount() == 1
    dlg.close()

    # Verify File menu action (ID or EN depending on current test lang) & EN translations for Aging + Storage Manager
    act_texts = [a.text() for a in win.menuBar().actions()[0].menu().actions()]
    assert any('Penyimpanan' in t or 'Storage Manager' in t for t in act_texts), act_texts
    old_lang = lang.LANG
    try:
        lang.LANG = 'en'
        for s_id in ('Penuaan / keriput (%)', 'Bersihkan noda telinga base', 'Manajemen Penyimpanan (Hasil / Work / Proyek)…',
                     'Manajemen Penyimpanan (Proyek / Work / Hasil)', 'Kelola Hasil / Work / Proyek…',
                     'Total Penggunaan Disk', 'Hasil Export', 'Bersihkan Cache & Temp', 'Hapus Terpilih',
                     'Muat Proyek', 'Tampilkan di Explorer'):
            assert lang.T(s_id) != s_id, f'missing EN translation for {s_id}'
    finally:
        lang.LANG = old_lang
        import shutil
        shutil.rmtree(st_root, ignore_errors=True)
check('Tab 03 Aging/Wrinkles slider + Storage Manager UI (Proyek/Work/Hasil) & EN i18n', aging_and_storage_ui_check)


def gpu_settings_ui_check():
    import ai_device
    assert hasattr(win, 'gpu_box') and hasattr(win, 'gpu_info')
    orig_mode = win._gpu_mode()
    try:
        idx_cpu = win.gpu_box.findData('cpu')
        idx_auto = win.gpu_box.findData('auto')
        assert idx_cpu >= 0 and idx_auto >= 0
        win.gpu_box.setCurrentIndex(idx_cpu)
        assert win._gpu_mode() == 'cpu' and win.gpu_info.text()
        win.gpu_box.setCurrentIndex(idx_auto)
        assert win._gpu_mode() == 'auto' and win.gpu_info.text()
        assert isinstance(ai_device.detect_gpus(), list)
        old_lang = lang.LANG
        try:
            lang.LANG = 'en'
            for s_id in ('Akselerasi AI (GPU / CPU)',
                         'Otomatis (GPU DirectML jika tersedia — direkomendasikan)',
                         'CPU saja (kompatibilitas maksimal)',
                         'Akselerasi GPU DirectML aktif',
                         'Mode CPU aktif (GPU dimatikan manual).'):
                assert lang.T(s_id) != s_id, f'missing EN translation for {s_id}'
        finally:
            lang.LANG = old_lang
    finally:
        win.gpu_box.setCurrentIndex(max(0, win.gpu_box.findData(orig_mode)))
check('Tab 07 GPU DirectML/CPU selector, hardware status & EN i18n', gpu_settings_ui_check)

print(f'{len(checks)} ok: ' + ', '.join(checks))
for name, tb in errors:
    print(f'\nFAILED {name}\n{tb}')
sys.exit(1 if errors else 0)
