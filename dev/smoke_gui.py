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
        assert win.tex_values()['hair_gen'] == 1
        assert not win.hair_box.isEnabled() and not win.pick_btns['hair'].isEnabled()
        assert not win.hair_strip.isEnabled()
        assert win.hair_ai.opts.isVisible() or not win.hair_ai.opts.isHidden()
        win.hair_ai.mode.setCurrentIndex(1)
        assert win.tex_values()['hair_gen'] == 2
        win.hair_ai.mode.setCurrentIndex(0)
        win.hair_ai.dir_box.setValue(5)
        assert win.tex_values()['hair_gen_dir'] == 5
    finally:
        win.hair_ai.setValue(0)
        win.hair_ai.dir_box.setValue(0)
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
    import batch
    d = batch.BatchDialog(win)
    photo = str(next((ROOT / 'dev' / 'testset').glob('*.jpg')))
    d._row(photo, 'Satu', '99999')
    d._row(photo, 'Dua', '99999')
    asked = []
    QMessageBox.warning = staticmethod(lambda *a, **k: asked.append(a[2]))
    d.start()                                       # the same ID twice: refused, nothing started
    assert d.row is None and asked, asked
    d.table.removeRow(1)
    assert d.photos() == [photo]
    d.close()
    # the photo list shows the quality warnings of the main photo (fit.py prep -> PREP_JSON 'warn')
    win.photo_list.clear()
    win.photo_list.addItem(win._photo_item(photo))
    win._prepped('PREP_JSON ' + json.dumps([{'path': photo, 'source': photo, 'kind': 'front', 'side': -1,
                                             'off_front': 0.0, 'warn': ['blur', 'light']}]))
    item = win.photo_list.item(0)
    assert '⚠' in item.text() and 'buram' in item.toolTip(), (item.text(), item.toolTip())
check('batch window (rows, duplicate IDs refused) and photo quality warnings', batch_and_photo_check)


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
    assert vals['base_color'] == 15 and vals['delight'] == 25, vals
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
    assert VERSION == '1.0.1', VERSION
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

print(f'{len(checks)} ok: ' + ', '.join(checks))
for name, tb in errors:
    print(f'\nFAILED {name}\n{tb}')
sys.exit(1 if errors else 0)
