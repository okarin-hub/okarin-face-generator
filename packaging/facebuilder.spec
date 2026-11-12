# PyInstaller spec: one folder, two exes sharing it.
#   FaceBuilder.exe        GUI (no console)
#   FaceBuilderWorker.exe  pipeline steps (console subsystem so the GUI can read its output)
# Build with packaging\build_release.py (uses .venv-build).
import os
from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))
mp_datas, mp_bins, mp_hidden = collect_all('mediapipe')
# modules started by name through `FaceBuilderWorker.exe --run <script>.py` (runpy), so the
# import scan can't see them
PIPELINE = ['fit', 'portrait', 'export', 'library', 'hairmatch', 'texedit', 'make_test', 'base', 'raster',
            'landmarks', 'shape', 'hairshape', 'texproj', 'beard', 'hair', 'facediff', 'fmdl', 'fpk', 'ftex']

a = Analysis(
    [os.path.join(ROOT, 'facebuilder.py')],
    pathex=[ROOT],
    binaries=mp_bins,
    datas=mp_datas + [(os.path.join(ROOT, 'models'), 'models')],
    hiddenimports=mp_hidden + PIPELINE + ['gui'],
    excludes=['tkinter', 'IPython', 'pytest'],  # matplotlib stays: beard.py uses matplotlib.path
    noarchive=False,
)
pyz = PYZ(a.pure)
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name='FaceBuilder', console=False, upx=False)
worker = EXE(pyz, a.scripts, [], exclude_binaries=True, name='FaceBuilderWorker', console=True, upx=False)
coll = COLLECT(gui, worker, a.binaries, a.datas, upx=False, name='FaceBuilder')
