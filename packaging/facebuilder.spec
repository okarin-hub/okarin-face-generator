# PyInstaller spec: one folder, two exes sharing it.
#   OkarinFaceGenerator.exe        GUI (no console)
#   OkarinFaceGeneratorWorker.exe  pipeline steps (console subsystem so the GUI can read its output)
# Build with packaging\build_release.py (uses .venv-build).
import os
from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))
mp_datas, mp_bins, mp_hidden = collect_all('mediapipe')
# ONNX Runtime (CPU): the AI curl reading of hairmatch.photo_curly (models/dinov2_small_q.onnx); without it that
# reading is off and the ranking works as before
ort_datas, ort_bins, ort_hidden = collect_all('onnxruntime')
# modules started by name through `OkarinFaceGeneratorWorker.exe --run <script>.py` (runpy), so the
# import scan can't see them (includes all lazy-imported modules so zero ModuleNotFoundError in frozen exe)
PIPELINE = ['worker_daemon', 'ai_device', 'faceparse', 'objbridge', 'fit', 'portrait', 'export', 'library', 'hairmatch', 'texedit', 'make_test', 'base', 'raster',
            'landmarks', 'shape', 'ears', 'hairshape', 'texproj', 'beard', 'hair', 'hairfit', 'donorstyle', 'owneye',
            'hairgen', 'hairsculpt', 'rakit', 'peshair', 'peshair_infer', 'depthface', 'flame', 'sidepoints', 'silhouette',
            'beard3d', 'body', 'tape', 'aging', 'mouth', 'cpk', 'facediff', 'fmdl', 'fpk', 'ftex', 'render', 'lang', 'version']
ICON = os.path.join(ROOT, 'packaging', 'app_icon.ico')
LOGO_DATAS = [
    (os.path.join(ROOT, 'packaging', 'app_logo.png'), 'packaging'),
    (os.path.join(ROOT, 'packaging', 'app_icon.ico'), 'packaging'),
]
SKIN_DIR = os.path.join(ROOT, 'library', 'skin')
SKIN_DATAS = [(SKIN_DIR, 'skin')] if os.path.isdir(SKIN_DIR) else []

a = Analysis(
    [os.path.join(ROOT, 'facebuilder.py')],
    pathex=[ROOT],
    binaries=mp_bins + ort_bins,
    datas=mp_datas + ort_datas + [(os.path.join(ROOT, 'models'), 'models')] + LOGO_DATAS + SKIN_DATAS,
    hiddenimports=mp_hidden + ort_hidden + PIPELINE + ['gui', 'icons', 'batch', 'roster', 'picker', 'tex_editor',
                                                        'storage_mgr', 'viewport', 'PySide6.QtSvg'],
    excludes=['tkinter', 'IPython', 'pytest'],  # matplotlib stays: beard.py uses matplotlib.path
    noarchive=False,
)
pyz = PYZ(a.pure)
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name='OkarinFaceGenerator', console=False, upx=False, icon=ICON)
worker = EXE(pyz, a.scripts, [], exclude_binaries=True, name='OkarinFaceGeneratorWorker', console=True, upx=False, icon=ICON)
coll = COLLECT(gui, worker, a.binaries, a.datas, upx=False, name='OkarinFaceGenerator')
