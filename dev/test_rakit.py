"""rakit.missing_textures on a copy of a library donor face: clean as is, catches a deleted hair texture and a face
read under another player's ID (the two ways an assembled hair showed grey or white in game).
usage: .venv/Scripts/python.exe dev/test_rakit.py"""
import shutil
import sys
import tempfile
from pathlib import Path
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
