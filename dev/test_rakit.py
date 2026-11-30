"""rakit.missing_textures on a copy of a library donor face: clean as is, catches a deleted hair texture and a face
read under another player's ID (the two ways an assembled hair showed grey or white in game). rakit.choose_triangles on
made-up triangles: the seam cut and fill.
usage: .venv/Scripts/python.exe dev/test_rakit.py"""
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hairsculpt
import rakit

pid, src = next(iter(hairsculpt._lib_pid_map('library').items()))
with tempfile.TemporaryDirectory() as tmp:
    face = Path(tmp) / pid
    for sub in ('#Win', 'sourceimages'):
        shutil.copytree(Path(src) / sub, face / sub)
    assert rakit.missing_textures(face, pid) == [], rakit.missing_textures(face, pid)
    assert rakit.missing_textures(face, '1' + pid), 'another ID must be reported'
    gone = next((face / 'sourceimages' / '#windx11').glob('hair_parts_bsm_alp.ftex'))
    gone.unlink()
    bad = rakit.missing_textures(face, pid)
    assert bad and all('hair_parts_bsm_alp' in b for b in bad), bad
print(f'rakit texture check ok (donor {pid})')

# seams: each donor keeps its triangles in its own regions (+ the overlap band); a cell whose region's owner had hair
# there but nothing kept covers gets the owner's dropped triangle back
reg = lambda c, favour=(): np.where(c[:, 0] < (1.2 if 0 in favour else 1.0), 0, 1)   # noqa: E731
cel = lambda c: np.floor(c[:, 0] * 2 + 0.5).astype(np.int64)                           # noqa: E731
pts = lambda *x: np.array([[v, 0.0, 0.0] for v in x])                                  # noqa: E731
tris = [{0: (np.ones(3, bool), pts(0.2, 0.5, 1.22))}, {0: (np.ones(3, bool), pts(0.8, 0.85, 1.6))}]
keep, filled, bare = rakit.choose_triangles(tris, [0, 1, 1], reg, cel, n_cells=8)
assert keep[0][0].tolist() == [True, True, True] and keep[1][0].tolist() == [False, False, True], keep
assert filled == 1 and bare == 0, (filled, bare)
print('rakit seam choice ok')
