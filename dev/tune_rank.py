"""Tune the hair ranking's weights on the test set (dev/testset/daftar.csv) offline.

For every photo the per-donor features are computed once (zone IoUs, colour distance, strand straightness, painted
only), then each weight setting is scored by the mean reciprocal rank of the first human-chosen donor, plus a
leave-one-out check (the setting picked without photo k, scored on photo k) so a setting tuned to 16 photos is not
taken for a general improvement. Prints the best settings; changes nothing.

usage: .venv\\Scripts\\python.exe dev\\tune_rank.py
"""
import base64
import csv
import itertools
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hairmatch as hm  # noqa: E402
import landmarks  # noqa: E402
import library  # noqa: E402

LIB = str(ROOT / 'library')


def features():
    ok_paths = {library.norm(r['path']) for r in library.load(LIB)}
    tpl = hm.template_paths(LIB)
    latest = {library.norm(r['path']): r for r in library._read(Path(LIB) / 'hair_index.jsonl')}
    donors = [(k, r) for k, r in latest.items() if 'mask' in r and k in ok_paths and (tpl is None or k in tpl)]
    ids = [r['id'] for _, r in donors]
    masks = np.stack([np.unpackbits(np.frombuffer(base64.b64decode(r['mask']), np.uint8))[:hm.W * hm.H]
                      .reshape(hm.H, hm.W).astype(bool) for _, r in donors])
    cols = [np.array(r['color_lab'], float) if r['color_lab'] else None for _, r in donors]
    cache = hm._type_cache(LIB)
    paths = {r['id']: r['path'] for r in library.load(LIB)}
    photos = []
    for row in csv.DictReader(open(ROOT / 'dev' / 'testset' / 'daftar.csv', encoding='utf-8-sig')):
        row = {k.strip(): (v or '').strip() for k, v in row.items()}
        want = [x for x in row['donor_rambut_ok'].split(';') if x in ids]
        if not want:
            continue
        rgb = np.asarray(Image.open(ROOT / 'dev' / 'testset' / row['foto']).convert('RGB'))
        lm = landmarks.detect(rgb)
        mask, valid, color = hm.photo_features(rgb, lm)
        v = valid > 0.5
        upper = v.copy()
        upper[hm.BROW_Y:] = False
        fore = np.zeros_like(v)
        y0, y1, x0, x1 = hm.FOREHEAD
        fore[y0:y1, x0:x1] = v[y0:y1, x0:x1]
        lower = v & ~upper
        z = {}
        for thr in (0.5, 0.25):
            pm = np.where(upper, mask > 0.5, mask > thr)
            for name, zone in (('upper', upper), ('lower', lower), ('fore', fore)):
                inter = (masks & pm & zone).sum((1, 2))
                uni = ((masks | pm) & zone).sum((1, 2))
                iou = inter / np.maximum(uni, 1)
                empty = (uni < 20) & ((pm & zone).sum() < 6)
                z[(name, thr)] = np.where(empty, 1.0, iou)
        cd = np.zeros(len(ids))
        if color is not None:
            for i, c in enumerate(cols):
                if c is not None:
                    d = c - (color - [hm.PHOTO_HAIR_L_BIAS, 0, 0])
                    d[0] = max(c[0], hm.DARK_L) - max(color[0] - hm.PHOTO_HAIR_L_BIAS, hm.DARK_L)
                    cd[i] = np.linalg.norm(d) / 100
        photos.append({'foto': row['foto'], 'want': want, 'z': z, 'cd': cd,
                       'straight_photo': hm.photo_straightness(rgb, lm)})
    return ids, photos, cache, paths


def scores(p, w):
    lo = p['z'][('lower', w['thr'])]
    s = (w['wu'] * p['z'][('upper', 0.5)] + w['wl'] * lo + w['wf'] * p['z'][('fore', 0.5)]) / (w['wu'] + w['wl'] + w['wf'])
    return s - w['cw'] * p['cd']


def rank_of(ids, p, w, straight, top=60):
    s = scores(p, w)
    order = np.argsort(-s)[:max(top, 1)]
    adj = []
    for i in order:
        st = straight(ids[i])
        ph = p['straight_photo']
        clash = st is not None and ph is not None and ((ph > w['sp'] and st < 0.5) or (ph < 0.55 and st > 0.7))
        painted = st is None
        adj.append((s[i] - w['tp'] * clash - w['pp'] * painted, i))
    adj.sort(reverse=True)
    ranked = [ids[i] for _, i in adj]
    return next((k + 1 for k, x in enumerate(ranked) if x in p['want']), None)


def main():
    ids, photos, cache, paths = features()
    straight = lambda i: hm.strand_straightness(paths[i], cache)  # noqa: E731
    grid = {'wu': [1, 2], 'wl': [0.5, 1], 'wf': [0.5, 1], 'cw': [0.1, 0.25, 0.5], 'thr': [0.25, 0.5],
            'sp': [0.65, 0.75], 'tp': [0.0, 0.15], 'pp': [0.0, 0.1]}
    keys = list(grid)
    settings = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]
    table = []
    for w in settings:
        ranks = [rank_of(ids, p, w, straight) for p in photos]
        table.append((w, ranks))
    hm._type_cache(LIB, cache)
    mrr = lambda ranks: float(np.mean([1 / r if r else 0 for r in ranks]))  # noqa: E731
    hit3 = lambda ranks: sum(1 for r in ranks if r and r <= 3)  # noqa: E731
    current = {'wu': 1, 'wl': 1, 'wf': 1, 'cw': 0.5, 'thr': 0.25, 'sp': 0.65, 'tp': 0.15, 'pp': 0.0}
    cur = next(r for w, r in table if w == current)
    print(f'photos scored: {len(photos)}')
    print(f'CURRENT {current}  MRR {mrr(cur):.3f}  hit@3 {hit3(cur)}  ranks {cur}')
    table.sort(key=lambda t: -mrr(t[1]))
    for w, r in table[:8]:
        print(f'  {w}  MRR {mrr(r):.3f}  hit@3 {hit3(r)}  ranks {r}')
    # leave one out: pick the best setting on 15 photos, score it on the 16th
    loo = []
    for k in range(len(photos)):
        best = max(table, key=lambda t: np.mean([1 / r if r else 0 for j, r in enumerate(t[1]) if j != k]))
        loo.append(best[1][k])
    print(f'leave-one-out MRR {mrr(loo):.3f}  (vs current {mrr(cur):.3f})  ranks {loo}')


if __name__ == '__main__':
    main()
