"""Hair donor ranking sheet: the photo's canonical hair mask, then the top picks (thumbnail + mask
over the photo mask: white = both, red = photo only, blue = base only).

    python dev/hair_eval.py <photo> <out.png> [library] [top]
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import base64
import hairmatch
import landmarks

photo, out = sys.argv[1], sys.argv[2]
lib = sys.argv[3] if len(sys.argv) > 3 else 'library'
top = int(sys.argv[4]) if len(sys.argv) > 4 else 8
rgb = np.asarray(Image.open(photo).convert('RGB'))
rows, pmask = hairmatch.rank(lib, rgb, landmarks.detect(rgb), top=top)
masks = {}
for line in (Path(lib) / 'hair_index.jsonl').open():
    if '"mask"' in line:
        import json
        r = json.loads(line)
        masks[r['id']] = r['mask']
Z = 2
tiles = []
pm = pmask > 0.5
t = np.zeros((hairmatch.H, hairmatch.W, 3), np.uint8); t[pm] = 255
tiles.append(np.vstack([cv2.resize(t, (hairmatch.W * Z, hairmatch.H * Z), interpolation=cv2.INTER_NEAREST),
                        np.zeros((hairmatch.H * Z, hairmatch.W * Z, 3), np.uint8)]))
for r in rows:
    bm = np.unpackbits(np.frombuffer(base64.b64decode(masks[r['id']]), np.uint8))[:hairmatch.W * hairmatch.H]
    bm = bm.reshape(hairmatch.H, hairmatch.W).astype(bool)
    o = np.zeros((hairmatch.H, hairmatch.W, 3), np.uint8)
    o[pm & bm] = 255; o[pm & ~bm] = (255, 60, 60); o[~pm & bm] = (60, 120, 255)
    o = cv2.resize(o, (hairmatch.W * Z, hairmatch.H * Z), interpolation=cv2.INTER_NEAREST)
    th = Path(lib) / 'thumbs' / f"{r['id']}.jpg"
    if not th.exists():
        import portrait  # as picker.make_thumb (picker needs Qt)
        img, _ = portrait.render(portrait.load_scene(r['path']), size=768)
        pim = portrait.to_image(img, 384)
        bg = Image.new('RGB', pim.size, (70, 72, 79))
        bg.paste(pim, mask=pim.getchannel('A'))
        th = Path(out).with_name(f"thumb_{r['id']}.jpg")
        bg.save(th)
    im = np.asarray(Image.open(th).convert('RGB').resize((hairmatch.W * Z, hairmatch.H * Z)))
    tile = np.vstack([o, im]).copy()
    cv2.putText(tile, f"{r['id']} {r['iou']:.2f} {r['color_dist']:.0f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
    tiles.append(tile)
Image.fromarray(np.hstack(tiles)).save(out)
for i, r in enumerate(rows, 1):
    print(i, r)
