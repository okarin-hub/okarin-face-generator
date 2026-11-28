"""3D moustache / beard donors picked from the photo, as the hair donors are (hairmatch.py).

Index (once, `.venv/Scripts/python.exe beard3d.py index <library>`): for every template base with 3D moustache / beard
cards in its hair_high (hair.beard_faces), where those cards lie seen from the front, in hairmatch's canonical frame
(eyes at fixed points; 96 x 128 at 2x): a beard mask and a moustache mask -> <library>/beard3d_index.jsonl.

Rank: the photo's beard (beard.photo_beard's hair map, same frame) against each donor's cards: IoU over the lower
face, beard and moustache apart; donors with a part the photo lacks drop back.
"""
import base64
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np

INDEX = 'beard3d_index.jsonl'
K = 2                       # canonical frame scale (hairmatch W x H)
MIN_CARDS = 30              # triangles: fewer is a stray card, not a beard
MIN_SCORE = 0.2             # below: no donor is like the photo's (a thick moustache alone: Pablo Oliviera 0.08) -
                            # the painted beard alone does better


def _frame():
    import hairmatch
    return hairmatch.W * K, hairmatch.H * K


def donor_masks(rec):
    """(beard mask, moustache mask) uint8 0/1 in the canonical frame (K x), or None without 3D beard cards."""
    import fpk
    import hair
    import hairmatch
    import raster
    import base
    from fit import back_project
    from fmdl import Fmdl
    face_dir = Path(rec['path'])
    lm = np.frombuffer(base64.b64decode(rec['lm']), np.float16).reshape(468, 3).astype(float)
    b = base.load(face_dir)
    v = b['verts']
    r = raster.render(v, b['uvs'], b['tris'], b['tex'], size=256, fast=True)
    P = back_project(r, lm * (256 / hairmatch.RENDER), v, b['tris'])
    if np.isnan(P[[hair.EAR_L, hair.EAR_R, hair.MOUTH_L, hair.MOUTH_R, hair.LIP_SEAM_MID]]).any():
        return None
    hm = Fmdl(fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    scale = hairmatch.RENDER * (1 - 2 * 0.08) / (hi - lo).max()     # raster.render framing (the landmarks')
    center = (lo + hi) / 2
    A = hairmatch.to_canonical(lm) * K
    w, h = _frame()
    out = [np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)]
    n = 0
    for m in hm.meshes:
        if not m['material'].startswith('fox_hair'):
            continue
        p = np.array(hm.positions(m))
        f = np.array(hm.faces(m))
        kind = hair.beard_faces(p, f, v, P)
        if not kind.any():
            continue
        px = np.stack([(p[:, 0] - center[0]) * scale + hairmatch.RENDER / 2,
                       hairmatch.RENDER / 2 - (p[:, 1] - center[1]) * scale], 1) @ A[:, :2].T + A[:, 2]
        for t, k in zip(f, kind):
            if k:
                cv2.fillConvexPoly(out[k - 1], np.round(px[t] * 16).astype(np.int32), 1, shift=4)
                n += 1
    return (out[0], out[1]) if n >= MIN_CARDS else None


def _pack(m):
    return base64.b64encode(np.packbits(m > 0)).decode()


def _unpack(s):
    w, h = _frame()
    return np.unpackbits(np.frombuffer(base64.b64decode(s), np.uint8))[:w * h].reshape(h, w).astype(bool)


def donor_look(face_dir):
    """(hair map in the canonical frame (bool), beard stats) of a donor as a photo of it would read: its front
    render (cards and painted beard) through beard.photo_beard - the photo and the donors measured alike.
    Rendered at 512px -> 256px (~4x faster than 1024px, well above the 192x256 canonical beard frame)."""
    import beard
    import hairmatch
    import landmarks
    import portrait
    img, _ = portrait.render(portrait.load_scene(face_dir), size=512)
    im = portrait.to_image(img, 256)
    rgb = np.array(im.convert('RGB'))
    rgb[(np.asarray(im)[..., 3] < 128)] = 235          # light backdrop, as a photo
    lm = landmarks.detect(rgb)
    hair_map, stats, *_ = beard.photo_beard(rgb, lm)
    A = hairmatch.to_canonical(lm) * K
    w, h = _frame()
    return cv2.warpAffine(hair_map.astype(np.float32), A, (w, h)) > 0.35, stats


def _index_one(rec):
    try:
        got = donor_masks(rec)
        if got is None:
            return {'id': rec['id'], 'path': rec['path'], 'none': True}
        look, st = donor_look(rec['path'])
        return {'id': rec['id'], 'path': rec['path'], 'beard': _pack(got[0]), 'moustache': _pack(got[1]),
                'look': _pack(look), 'stats': {k: round(float(st[k]), 3) for k in ('moustache', 'chin', 'jaw')}}
    except Exception as e:  # noqa: BLE001 (a broken base is left out)
        return {'id': rec['id'], 'path': rec['path'], 'skip': f'{type(e).__name__}: {e}'[:120]}


def index(lib, workers=None):
    """donor_masks of every template base not indexed yet -> <lib>/beard3d_index.jsonl.
    Skips bases already classified as beard=='none' in donor_style.json (~74% of the library, 4x faster!)."""
    import donorstyle
    import hairmatch
    import library
    out = Path(lib) / INDEX
    done = {library.norm(r['path']) for r in library._read(out)}
    ok = hairmatch.template_paths(lib)
    styles = donorstyle.load(lib)
    all_todo = [r for r in library.load(lib) if library.norm(r['path']) not in done and (ok is None or library.norm(r['path']) in ok)]
    todo, skipped_none = [], []
    for r in all_todo:
        st = styles.get(library.norm(r['path']))
        if st and st.get('beard') == 'none' and not st.get('error'):
            skipped_none.append(r)
        else:
            todo.append(r)
    if skipped_none:
        with out.open('a') as f:
            for r in skipped_none:
                f.write(json.dumps({'id': r['id'], 'path': r['path'], 'none': True}) + '\n')
        print(f'beard3d: {len(skipped_none)} clean-shaven bases skipped via donor_style.json', flush=True)
    print(f'{len(todo)} bases to go', flush=True)
    if not todo:
        return
    with Pool(workers or library.default_workers()) as pool, out.open('a') as f:
        for i, rec in enumerate(pool.imap_unordered(_index_one, todo, chunksize=8), 1):
            f.write(json.dumps(rec) + '\n')
            if i % 200 == 0:
                f.flush()
                print(f'{i}/{len(todo)}', flush=True)


def photo_masks(rgb, lm):
    """(beard, moustache, report): the photo's beard / moustache in the canonical frame (bool), from
    beard.photo_beard; report as beard.paint reads it (has_beard / has_moustache / goatee)."""
    import beard
    import hairmatch
    hair_map, stats, _tone, mou_zone, _lower = beard.photo_beard(rgb, lm)
    A = hairmatch.to_canonical(lm) * K
    w, h = _frame()
    hm = cv2.warpAffine(hair_map.astype(np.float32), A, (w, h)) > 0.35
    mz = cv2.warpAffine(mou_zone.astype(np.float32), A, (w, h)) > 0.5
    has_b = max(stats['chin'], stats['jaw']) > beard.BEARD_MIN
    has_m = stats['moustache'] > beard.MOUSTACHE_MIN
    return hm & ~mz, hm & mz, {'has_beard': has_b, 'has_moustache': has_m,
                               'goatee': has_b and beard.is_goatee(stats)}


def rank(lib, rgb, lm, top=10, exclude=()):
    """3D beard donors for the photo, best first: [{'id', 'path', 'score'}]; [] when the photo shows neither a
    beard nor a moustache, or before the index is built."""
    import beard
    import donorstyle
    import hairmatch
    import library
    f = Path(lib) / INDEX
    if not f.exists():
        return []
    pb, pm, rep = photo_masks(rgb, lm)
    if not (rep['has_beard'] or rep['has_moustache']):
        return []
    hair_map, st, *_ = beard.photo_beard(rgb, lm)
    # Faint adolescent chin-tip peach fuzz (clean moustache + clean jaw + light chin < 0.34, e.g. Borsani)
    # should never auto-graft thick 3D Konami beard cards!
    if rep.get('goatee') and not rep.get('has_moustache') and float(st.get('chin', 0.0)) < 0.34:
        return []
    A = hairmatch.to_canonical(lm) * K
    w, h = _frame()
    look = cv2.warpAffine(hair_map.astype(np.float32), A, (w, h)) > 0.35
    want = np.array([st['moustache'], st['chin'], st['jaw']])

    # Split canonical lower-face frame into moustache, chin, and jaw zones so chin/moustache shape
    # isn't drowned out by the wider jaw area (canonical eye mid = (96, 107.5) at K=2).
    yy, xx = np.mgrid[0:h, 0:w]
    z_mou = (yy >= int(h * 0.566)) & (yy < int(h * 0.688)) & (np.abs(xx - w // 2) < int(w * 0.198))
    z_chin = (yy >= int(h * 0.688)) & (yy < int(h * 0.957)) & (np.abs(xx - w // 2) < int(w * 0.198))
    z_jaw = (yy >= int(h * 0.566)) & (yy < int(h * 0.957)) & (np.abs(xx - w // 2) >= int(w * 0.198))
    zones = ((z_mou, 0.30), (z_chin, 0.35), (z_jaw, 0.35))
    styles = donorstyle.load(lib)
    heavy_long = st['chin'] >= 0.48 and st['jaw'] >= 0.34

    rows = []
    for r in library._read(f):
        if 'look' not in r or r['id'] in exclude:
            continue
        dl = _unpack(r['look'])
        # Global IoU + zone-weighted IoU (with smooth empty-zone decay)
        g_iou = (look & dl).sum() / max((look | dl).sum(), 1)
        z_iou = 0.0
        for z, zw in zones:
            a_sum = (look & z).sum()
            uni = ((look | dl) & z).sum()
            if a_sum < 15:
                zi = float(np.exp(-uni / 80.0))
            else:
                zi = (look & dl & z).sum() / max(uni, 1)
            z_iou += zw * zi
        have = np.array([r['stats']['moustache'], r['stats']['chin'], r['stats']['jaw']])
        score = (0.5 * g_iou + 0.5 * z_iou) - np.abs(np.clip(want, 0, 0.8) - np.clip(have, 0, 0.8)).mean() * 1.8

        # Structural beard category consistency from donor_style.json (prevents full beards on goatees,
        # goatees on full beards, and heavy long 3D beards on light stubble)
        cat = styles.get(library.norm(r['path']), {}).get('beard')
        if not rep['has_beard']:
            if _unpack(r['beard']).sum() > 30:
                score -= 0.5
            if cat in ('short', 'full', 'long', 'goatee'):
                score -= 0.3
        elif rep['goatee']:
            if cat in ('full', 'long'):
                score -= 0.35
            elif cat == 'short':
                score -= 0.15
        else:
            if cat in ('goatee', 'moustache'):
                score -= 0.30
            if not heavy_long and cat == 'long':
                score -= 0.25
        rows.append((score, r['id'], r['path']))
    rows.sort(reverse=True)
    return [{'id': i, 'path': p, 'score': round(float(s), 3)} for s, i, p in rows[:top] if s >= MIN_SCORE]


def recolor(beard_tex, rgb, lm):
    """beard3d_* colour slider values that bring the grafted cards' strand colour (beard_tex: {name: ftex bytes}) to
    the photo's beard colour (its dense beard texels, beard.photo_beard) -> {} when either is unknown."""
    import beard
    import ftex
    import hairmatch
    src = None
    strand_L = None
    for name, data in beard_tex.items():
        if 'bsm' not in name:
            continue
        try:
            t = np.asarray(ftex.to_image(data).convert('RGBA'))
        except ValueError:
            continue
        sel = t[:, :, 3] > 128
        if sel.sum() > 1000:
            src = hairmatch.lab_median(t[:, :, :3][sel][::7])
            # Measure actual wispy beard-card strands (semi-transparent alpha 40..235) at the 75th brightness
            # percentile so greyish/brownish 3D beard cards on a shared atlas (e.g. 167633 UV1 [0.75..1.0], L=46
            # vs unused dark left half L=28) still get cleanly darkened on a jet-black beard!
            wisp = (t[:, :, 3] > 40) & (t[:, :, 3] < 235)
            if wisp.sum() > 500:
                w_L = cv2.cvtColor(t[:, :, :3][wisp][::7][None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0][:, 0]
                strand_L = float(np.percentile(w_L, 75))
            else:
                strand_L = float(src[0])
            break
    hair_map, *_ = beard.photo_beard(rgb, lm)
    dense = hair_map > 0.6
    if src is None or dense.sum() < 50:
        return {}
    # the strands themselves: darkest 15% of dense beard (prevents studio flash highlights & peeking cheek skin
    # from turning a black 3D beard pale pinkish-grey #C9A197 at 98% dye, e.g. Julian Guevara!).
    px = rgb[dense]
    L = cv2.cvtColor(px[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0][:, 0]
    want = hairmatch.lab_median(px[L <= np.percentile(L, 15)])
    # Both photo beard and 3D donor beard are dark/black neutral hair: never brighten/dye a dark donor pale grey!
    # If the donor's wispy 3D strands sit noticeably lighter/greyer than a jet-black beard, darken them cleanly.
    w_chr = float(np.hypot(want[1] - 128.0, want[2] - 128.0))
    s_chr = float(np.hypot(src[1] - 128.0, src[2] - 128.0))
    if want[0] < 72.0 and w_chr < 14.0 and src[0] < 55.0 and s_chr < 14.0:
        if strand_L is not None and strand_L > 36.0 and want[0] < 60.0:
            return {'beard3d_bright': int(np.clip(-round((strand_L - 22.0) * 1.5), -42, -16))}
        return {}
    rec = hairmatch.recolor_to(src, want)
    return {k.replace('hair_', 'beard3d_'): v for k, v in rec.items() if k.startswith('hair_')}


if __name__ == '__main__':
    if sys.argv[1] == 'index':
        index(sys.argv[2], *(int(a) for a in sys.argv[3:4]))
