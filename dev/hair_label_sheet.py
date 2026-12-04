"""Stage C target 2: the hair-type label sheet for the user (rubric: dev/hair_label_rubric.md). It lists the photos the
user allowed, each distinct file once, with a suggested person ID from the file or folder name, and draws numbered
contact sheets beside the CSV. The label column stays empty: only the user fills it. Run again after adding photos: rows
already in the CSV keep their number and the user's label, person and note; new photos are added at the end.
Folders are only read.

usage: .venv\\Scripts\\python.exe dev\\hair_label_sheet.py <out folder> [extra photo folder]...
       (default sources: dev\\testset, proyek\\*\\foto, Project Face Mod Studion without its "4 Sisi" sheets)"""
import csv
import hashlib
import re
import sys
import unicodedata
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
ROOT = Path(__file__).resolve().parents[1]
STUDION = Path('I:/File Editing/PES Editing/Face Making/Project Face Mod Studion')
EXT = {'.png', '.jpg', '.jpeg', '.webp'}
COLS = ['no', 'label', 'orang', 'upscale', 'catatan', 'file', 'sumber', 'md5']
CELL, PER = 300, 20   # thumbnail size (px), thumbnails per sheet (5 x 4)


def person(name):
    """A suggested person ID: the name in plain letters, without accents, numbers, brackets or upscale tags."""
    n = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode().lower()
    n = re.sub(r'upscayl.*|realesrgan.*|_\d+$|\(.*?\)|^\d+[_ ]+', ' ', n)
    return re.sub(r'[^a-z]+', '_', n).strip('_')


def sources(extra):
    yield 'testset', sorted((ROOT / 'dev/testset').glob('*'))
    yield 'proyek', sorted((ROOT / 'proyek').glob('*/foto/*'))
    yield 'studion', sorted(p for p in STUDION.rglob('*') if '4 Sisi' not in p.parts)
    for e in extra:
        yield Path(e).name, sorted(Path(e).rglob('*'))


def build(out, extra=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = out / 'label_rambut.csv'
    old = []
    if table.exists():
        with open(table, encoding='utf-8-sig', newline='') as f:
            old = list(csv.DictReader(f, delimiter=';'))
    seen = {r['md5'] for r in old}
    rows = list(old)
    for src, files in sources(extra):
        for p in files:
            if p.suffix.lower() not in EXT or not p.is_file():
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if md5 in seen:   # the same file in another folder: one row
                continue
            seen.add(md5)
            who = person(p.parent.parent.name if src == 'proyek' else p.stem) or f'foto_{md5[:6]}'
            rows.append({'no': str(len(rows) + 1), 'label': '', 'orang': who,
                         'upscale': 'ya' if re.search('upscayl|realesrgan', p.name, re.I) else '',
                         'catatan': '', 'file': str(p), 'sumber': src, 'md5': md5})
    with open(table, 'w', encoding='utf-8-sig', newline='') as f:   # BOM and ';' so Excel opens it in columns
        w = csv.DictWriter(f, fieldnames=COLS, delimiter=';')
        w.writeheader()
        w.writerows(rows)
    for old_sheet in out.glob('lembar_label_*.jpg'):
        old_sheet.unlink()
    for k in range(0, len(rows), PER):
        sheet = Image.new('RGB', (CELL * 5, (CELL + 22) * 4), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(rows[k:k + PER]):
            x, y = j % 5 * CELL, j // 5 * (CELL + 22)
            try:
                im = ImageOps.contain(Image.open(r['file']).convert('RGB'), (CELL, CELL))
                sheet.paste(im, (x + (CELL - im.width) // 2, y + 22))
            except OSError:
                d.text((x + 10, y + 60), 'tidak bisa dibuka', fill=(255, 90, 90))
            d.text((x + 4, y + 4), f'{r["no"]}  {Path(r["file"]).name[:34]}', fill=(255, 220, 90))
        sheet.save(out / f'lembar_label_{k // PER + 1:02d}.jpg', quality=88)
    people = {r['orang'] for r in rows}
    print(f'{len(rows)} foto berbeda ({len(rows) - len(old)} baru), {len(people)} saran orang, '
          f'{sum(r["upscale"] == "ya" for r in rows)} upscale, {sum(bool(r["label"]) for r in rows)} sudah berlabel -> {table}')
    return rows


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    build(sys.argv[1], sys.argv[2:])
