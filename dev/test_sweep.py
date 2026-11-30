"""hairsculpt.sweep (which way the hair is combed): a mirrored photo reads the negative, and two photos combed clearly
one way read past SWEEP_MIN with the sign of their label. The photos are not in git (real people): skipped if absent.
usage: .venv/Scripts/python.exe dev/test_sweep.py"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hairsculpt

T = Path(__file__).resolve().parent / 'testset'
F = Path('I:/File Editing/PES Editing/Face Making/Project Face Mod Studion/Arema')
# combed to the photo's right (simon graves: side part on the left) / to its left (MV), as read by sweep's sign
cases = [(T / 'simon graves_upscayl_4x_realesrgan-x4plus.png', -1), (F / 'mv.png', -1)]
done = 0
for photo, sign in cases:
    if not photo.exists():
        print(f'skipped (no photo): {photo.name}')
        continue
    rgb = np.asarray(Image.open(photo).convert('RGB'))
    s, m = hairsculpt.sweep(rgb), hairsculpt.sweep(rgb[:, ::-1].copy())
    assert s * sign >= hairsculpt.SWEEP_MIN, (photo.name, s)
    assert abs(s + m) < 0.06, (photo.name, s, m)   # the mirror image reads the other way, same strength
    done += 1
print(f'sweep ok ({done} photos)')
