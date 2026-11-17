"""In-game test of the eyeball texture (eye_sclera_bsm.ftex): which part of it the game really shows, and where
it puts its own iris colour. Writes a copy of a face folder's eye texture with numbered colour rings from the
centre out, and a legend; the face's own texture is kept as a backup and put back with --restore.

    .venv/Scripts/python.exe dev/eye_test.py <face folder> <backup file>          write the ring texture
    .venv/Scripts/python.exe dev/eye_test.py <face folder> <backup file> --restore
"""
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ftex  # noqa: E402

# (radius as a fraction of the texture width, colour name, RGB): the stock texture's pupil ends near 0.07,
# its iris near 0.25, then the white
RINGS = [(0.04, 'putih', (255, 255, 255)), (0.07, 'hijau', (0, 200, 0)), (0.10, 'biru', (0, 80, 255)),
         (0.13, 'kuning', (255, 230, 0)), (0.16, 'merah', (230, 0, 0)), (0.19, 'ungu', (200, 0, 200)),
         (0.22, 'cyan', (0, 220, 230)), (0.26, 'oranye', (255, 140, 0))]


def rings(img):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2) / w
    out = img.copy()
    inner = 0.0
    for outer, _, rgb in RINGS:
        out[(r >= inner) & (r < outer), :3] = rgb
        inner = outer
    return out


def legend(path):
    im = Image.new('RGB', (360, 30 * len(RINGS) + 10), (30, 30, 34))
    d = ImageDraw.Draw(im)
    inner = 0.0
    for i, (outer, name, rgb) in enumerate(RINGS):
        d.rectangle([10, 10 + 30 * i, 40, 32 + 30 * i], fill=rgb)
        d.text((50, 14 + 30 * i), f'{i + 1}. {name}: radius {inner:.2f}-{outer:.2f} lebar tekstur', fill=(240, 240, 240))
        inner = outer
    im.save(path)


def main():
    face, backup = Path(sys.argv[1]), Path(sys.argv[2])
    f = face / 'sourceimages' / '#windx11' / 'eye_sclera_bsm.ftex'
    if '--restore' in sys.argv:
        shutil.copyfile(backup, f)
        print('restored', f)
        return
    assert f.exists(), f'no eye texture in {face}'
    if not backup.exists():  # the first run keeps the real one
        shutil.copyfile(f, backup)
    data = backup.read_bytes()
    img = np.asarray(ftex.to_image(data).convert('RGBA'))
    f.write_bytes(ftex.write_like(data, Image.fromarray(rings(img)), convert=True))
    legend(backup.with_suffix('.legend.png'))
    print('ring test written to', f, '\nbackup', backup, '\nlegend', backup.with_suffix('.legend.png'))


if __name__ == '__main__':
    main()
