"""Stage D6a: does the release environment (.venv-build) read photos as dev (.venv) does? Same design photos as stage C
(dev/hair_reader_eval.design_rows: never the final folder), read in each environment as the app reads them:
  - the three DINOv2-INT8 vectors: the donor search (peshair.extract_photo_inputs), the curl probe (hair alone, as
    hairmatch.photo_curly feeds it) and the base tie-break (library._inner_face_crop_224);
  - the curl reading (hairmatch.photo_curly) and the AI Hybrid 3D pick (hairsculpt.pick_best_topology: pid, mirror,
    style flags);
  - the base a generate takes and the next two (library.rank as fit.main runs it for a batch: template_only);
  - on the first 5 photos, the FP32 models' raw outputs (faceparse, depth, PES-HairNet).

Pass, locked in ROADMAP_V1_2_PROGRESS.md before any measurement (D6a step 3), against .venv run on the CPU
(OKARIN_GPU=cpu: the exe has no DirectML, so the same execution provider; dev on DirectML is reported, not gated):
  - every DINOv2 cosine >= 0.9999;
  - on every photo the same curl class, pick (pid, mirror, flags), base and top 3 bases, and the same errors;
  - every FP32 output within 1e-4 of the reference, measured as max |a - b| / max |a| (the outputs' own scale).

usage: <python of an environment> dev/ort_parity.py measure <label csv> <out npz>
       .venv/Scripts/python.exe dev/ort_parity.py compare <reference npz> <npz to check>"""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'dev'))
FLAGS = ('is_buzz', 'is_bald', 'is_dreads', 'is_curly', 'is_pulled', 'is_long', 'is_short_quiff', 'is_spiky_fade',
         'is_french_crop')
N_RAW = 5            # photos whose FP32 outputs are kept
COS_MIN, RAW_MAX = 0.9999, 1e-4


def _unit(o):
    e = np.concatenate([o[0, 0], o[0, 1:].mean(0)]).astype(np.float32)
    return e / np.linalg.norm(e)


def measure(table, out):
    import onnxruntime
    import faceparse
    import depthface
    import hairmatch
    import hairsculpt
    import landmarks
    import library
    import peshair
    from hair_reader_eval import current_class, design_rows
    rows = design_rows(table)
    dino = peshair._get_dino_session()
    rec, vecs, raw = [], [], {}
    for i, r in enumerate(rows):
        e = {'md5': r['md5'], 'no': r['no']}
        v = np.full((3, 768), np.nan, np.float32)
        try:
            rgb = landmarks.load_photo(r['file'])
            lm = landmarks.detect(rgb)
            v[0] = peshair.extract_photo_inputs(rgb, lm, include_flip=False, skip_depth=True)['dino']
            if (hairmatch.segment_hair(rgb) > 0.6).sum() >= 300:
                x = (hairmatch.hair_only(rgb, lm).astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                v[1] = _unit(dino.run(None, {'pixel_values': x.transpose(2, 0, 1)[None].astype(np.float32)})[0])
            v[2] = library._dino_face_batch([library._inner_face_crop_224(rgb, lm)])[0]
            pc = hairmatch.photo_curly(rgb, lm)
            p = hairsculpt.pick_best_topology(rgb, lm, str(ROOT / 'library'))
            e.update(pc=None if pc is None else float(pc), pid=p['pid'], mirror=bool(p['mirror']),
                     flags=[bool(p[k]) for k in FLAGS], cls=current_class(p), score=float(p['score']))
            e['bases'] = [c['id'] for c in library.rank(str(ROOT / 'library'), rgb, top=5, template_only=True)[:3]]
            if i < N_RAW:
                raw[f'{i}_faceparse'] = faceparse.parse(rgb, lm)['prob'].astype(np.float32)
                raw[f'{i}_depth'] = depthface.depth_map(rgb, lm)[0].astype(np.float32)
                raw[f'{i}_hairnet_g'] = p['G_pred'].astype(np.float32)
                raw[f'{i}_hairnet_st'] = p['st_pred'].astype(np.float32)
        except Exception as ex:  # noqa: BLE001 (a photo the app cannot read: the same error is expected everywhere)
            e['error'] = f'{type(ex).__name__}: {ex}'[:160]
        rec.append(e)
        vecs.append(v)
        print(f"{i + 1}/{len(rows)} {r['no']} {e.get('pid', e.get('error'))} {e.get('bases', '')}", flush=True)
    import ai_device
    info = {'onnxruntime': onnxruntime.__version__, 'providers': onnxruntime.get_available_providers(),
            'gpu_mode': ai_device.wants_gpu(None) and ai_device.dml_available(), 'python': sys.executable}
    np.savez(out, rec=json.dumps(rec), info=json.dumps(info), vec=np.array(vecs), **raw)
    print(f'{len(rec)} photos, {sum("error" in x for x in rec)} errors, ort {info["onnxruntime"]} -> {out}')


def compare(a, b):
    A, B = np.load(a), np.load(b)
    ra, rb = json.loads(str(A['rec'])), json.loads(str(B['rec']))
    print('reference', json.loads(str(A['info'])))
    print('checked  ', json.loads(str(B['info'])))
    assert [x['md5'] for x in ra] == [x['md5'] for x in rb], 'not the same photos in the same order'
    va, vb = A['vec'], B['vec']
    ok = np.isfinite(va[..., 0]) & np.isfinite(vb[..., 0])
    cos = np.where(ok, (va * vb).sum(-1), np.nan)
    fails = [f'{nm} run used DirectML' for nm, X in (('reference', A), ('checked', B))
             if json.loads(str(X['info']))['gpu_mode']]   # the criteria compare CPU runs only
    one_nan = int((np.isfinite(va[..., 0]) != np.isfinite(vb[..., 0])).sum())
    for j, nm in enumerate(('donor search', 'curl probe', 'base tie-break')):
        c = cos[:, j][np.isfinite(cos[:, j])]
        print(f'DINOv2 {nm}: {len(c)} photos, cosine min {c.min():.6f}, median {np.median(c):.6f}')
        if c.min() < COS_MIN:
            fails.append(f'{nm} cosine {c.min():.6f} < {COS_MIN}')
    if one_nan:
        fails.append(f'{one_nan} vectors read in one environment only')
    diff = {'curl class': 0, 'pick': 0, 'base': 0, 'top 3 bases': 0, 'error': 0}
    for x, y in zip(ra, rb):
        if x.get('error') != y.get('error'):
            diff['error'] += 1
            print(f"  no {x['no']}: error {x.get('error')} / {y.get('error')}")
            continue
        if 'error' in x:
            continue
        what = []
        if x['cls'] != y['cls']:
            diff['curl class'] += 1
            what.append(f"class {x['cls']}->{y['cls']}")
        if (x['pid'], x['mirror'], x['flags']) != (y['pid'], y['mirror'], y['flags']):
            diff['pick'] += 1
            what.append(f"pick {x['pid']}{'m' * x['mirror']}->{y['pid']}{'m' * y['mirror']}"
                        + ('' if x['flags'] == y['flags'] else ' flags'))
        if x['bases'][:1] != y['bases'][:1]:
            diff['base'] += 1
            what.append(f"base {x['bases'][:1]}->{y['bases'][:1]}")
        if x['bases'] != y['bases']:
            diff['top 3 bases'] += 1
            what.append(f"top 3 {x['bases']}->{y['bases']}")
        if what:
            print(f"  no {x['no']}: {'; '.join(what)} (pc {x['pc']} / {y['pc']})")
    print('photos that differ:', diff)
    fails += [f'{k} differs on {n} photos' for k, n in diff.items() if n]
    raw_keys = sorted(k for k in A.files if k[0].isdigit())
    if set(raw_keys) != {k for k in B.files if k[0].isdigit()} or len(raw_keys) != 4 * N_RAW:
        fails.append(f'FP32 outputs: {len(raw_keys)} kept here, not the same 4 x {N_RAW} in both runs')
    for k in sorted(set(raw_keys) & set(B.files)):
        d = float(np.abs(A[k] - B[k]).max() / (np.abs(A[k]).max() + 1e-12))
        print(f'  FP32 {k}: {d:.2e}')
        if not d <= RAW_MAX:   # NaN fails too
            fails.append(f'FP32 {k} differs by {d:.2e} > {RAW_MAX}')
    print('PARITY:', 'PASS' if not fails else 'FAIL: ' + '; '.join(fails))
    return not fails


assert _unit(np.ones((1, 3, 384), np.float32)).shape == (768,)
if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] in ('measure', 'compare'):
        r = {'measure': measure, 'compare': compare}[sys.argv[1]](*sys.argv[2:])
        sys.exit(0 if r in (None, True) else 1)
    print(__doc__)
