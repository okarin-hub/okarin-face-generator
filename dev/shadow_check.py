"""Shading left on the texture by one-sided light: per test photo, an automatic generate (scratch folder, ID 99999)
and the lightness gap between mirrored skin texels (template UV layout: the face is mirror-symmetric about u = 0.5),
measured on the final face texture, on the photo skin (beard, hair, brows left out: they are no shading).
Lower = flatter, like Konami's. --off: without the mirror relight (texproj.mirror_gain / relight), to compare.
Writes a side-by-side sheet of the textures to dev/testset/hasil/bayangan_<stamp>.jpg.

usage: .venv/Scripts/python.exe dev/shadow_check.py [--off] [name part ...]
"""
import datetime
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TESTSET = ROOT / 'dev' / 'testset'


def gap(tex, skin):
    """Mean |mid-scale L - its mirror's| over texels that are skin on both sides (Lab L, 0..100)."""
    L = cv2.cvtColor(np.clip(tex, 0, 255).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    sig = max(L.shape[0] / 100, 2)
    w = (skin > 0.5).astype(np.float32)
    low = cv2.GaussianBlur(L * w, (0, 0), sig) / np.maximum(cv2.GaussianBlur(w, (0, 0), sig), 1e-4)
    both = (w > 0) & (w[:, ::-1] > 0)
    return round(float(np.abs(low - low[:, ::-1])[both].mean()), 2) if both.sum() > 500 else float('nan')


def one(off):
    """Child (argv: --one <out> [--off] <fit.py args>): fit.py with a spy on the relight step."""
    import runpy
    sys.path.insert(0, str(ROOT))
    import texproj
    out = Path(sys.argv[2])
    gain_of, relight, seen = texproj.mirror_gain, texproj.relight, {}

    def spy_gain(tex, skin, amount, fill=False):
        seen['skin'] = skin
        return gain_of(tex, skin, amount, fill)

    def spy_relight(tex, gain):
        res = tex if off else relight(tex, gain)
        (out / 'gap.txt').write_text(str(gap(res[..., :3], seen['skin'])))
        return res
    texproj.mirror_gain, texproj.relight = spy_gain, spy_relight
    sys.argv = ['fit.py'] + [a for a in sys.argv[3:] if a != '--off']
    runpy.run_path(str(ROOT / 'fit.py'), run_name='__main__')


def main():
    off = '--off' in sys.argv
    if '--one' in sys.argv:
        return one(off)
    only = [a for a in sys.argv[1:] if a != '--off']
    py = ROOT / '.venv' / 'Scripts' / 'python.exe'
    photos = [p for p in sorted(TESTSET.iterdir()) if p.suffix.lower() in ('.jpg', '.png', '.webp')
              and (not only or any(o.lower() in p.name.lower() for o in only))]
    rows, gaps = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for p in photos:
            out = Path(tmp) / p.stem[:24]
            out.mkdir()
            r = subprocess.run([str(py), __file__, '--one', str(out)] + ['--off'] * off +
                               ['auto', str(p), str(out), '99999', str(ROOT / 'library'), 'auto'],
                               cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
            raw = out / 'texraw_99999.png'
            if r.returncode or not raw.exists() or not (out / 'gap.txt').exists():
                print(f'{p.name[:34]:34s} FAILED')
                continue
            tex = np.asarray(Image.open(raw).convert('RGB'))
            g = float((out / 'gap.txt').read_text())
            gaps.append(g)
            print(f'{p.name[:34]:34s} skin left/right gap {g:5.2f}', flush=True)
            t = cv2.resize(tex, (512, 512))[100:420, 40:472].copy()
            cv2.putText(t, f'{p.stem[:18]}  gap {g}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            rows.append(t)
    if rows:
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + ('_off' if off else '')
        (TESTSET / 'hasil').mkdir(exist_ok=True)
        grid = [np.hstack(rows[i:i + 4] + [np.zeros_like(rows[0])] * (4 - len(rows[i:i + 4]))) for i in range(0, len(rows), 4)]
        Image.fromarray(np.vstack(grid)).save(TESTSET / 'hasil' / f'bayangan_{stamp}.jpg', quality=88)
        print(f'{"relight off: " if off else ""}mean gap {np.nanmean(gaps):.2f} over {len(gaps)} photos; '
              f'sheet dev/testset/hasil/bayangan_{stamp}.jpg')


if __name__ == '__main__':
    main()
