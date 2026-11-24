"""python dev/hair_manual_eval.py - Rank of the right donor when the hair type (and length) is set by hand, for the straight-haired test photos.
Also how many of the top 8 are curly / braided donors (strand straightness < 0.7) - the clash we fix."""
import csv, sys
import numpy as np
R = str(__import__('pathlib').Path(__file__).resolve().parent.parent)
sys.path.insert(0, R)
from PIL import Image
import hairmatch, landmarks
hairmatch.recolor_to = lambda a, b: {}
lib = R + r'\library'
cache = hairmatch._type_cache(lib)
LONG = {'635336-1792504734.webp', 'adrien-rabiot-beard.jpg'}
STRAIGHT = {'14922561_francesco_camarda_20260825235201.png', 'images (1).jpg', 'adi.jpg', '116934015.png',
            '78a0aab0-8c25-11f1-bdac-871e920411eb.jpg', '227081-1724826843.webp', '6cb9ed81-b8bd-4857-a3d8-2c87813ee326.png',
            '16497807.png', 'simon graves_upscayl_4x_realesrgan-x4plus.png'} | LONG
pos_all, bad_all = [], 0
for r in csv.DictReader(open(R + '/dev/testset/daftar.csv', encoding='utf-8')):
    if r['foto'] not in STRAIGHT:
        continue
    ok = [x for x in r['donor_rambut_ok'].split(';') if x]
    rgb = np.asarray(Image.open(R + '/dev/testset/' + r['foto']).convert('RGB'))
    hairmatch.HAIR_TYPE = 'straight'
    hairmatch.HAIR_LEN = 'long' if r['foto'] in LONG else None
    ranked, _ = hairmatch.rank(lib, rgb, landmarks.detect(rgb), top=3000)
    pos = next((k + 1 for k, x in enumerate(ranked) if x['id'] in ok), None)
    bad = [x['id'] for x in ranked[:8] if (hairmatch.strand_straightness(x['path'], cache) or 1) < 0.7]
    pos_all.append(pos); bad_all += len(bad)
    print(r['foto'][:28], 'pos', pos, 'top8', [x['id'] for x in ranked[:8]], 'not straight', bad, flush=True)
print('hit@1', sum(1 for p in pos_all if p == 1), 'hit@10', sum(1 for p in pos_all if p and p <= 10),
      'MRR', round(np.mean([1 / p if p else 0 for p in pos_all]), 3), 'curly/braided in top 8:', bad_all)
