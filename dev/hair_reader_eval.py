"""Stage C target 2: the current hair-type reader against the user's labels (dev/hair_label_rubric.md, made with
dev/hair_label_sheet.py). The reader is hairsculpt.pick_best_topology on the photo, as the app runs it; its class, as
locked in ROADMAP_V1_2_PROGRESS.md (C0): G when is_dreads, I when is_curly or p_curly >= 0.5, otherwise L.
Only the design set is read here: rows of the final folder (FINAL) are never opened.
Step 2.0's gate: stop if the current reader makes fewer than 3 errors on the design set.

usage: .venv\\Scripts\\python.exe dev\\hair_reader_eval.py baseline <label csv> <cache json>
       <python of an environment> dev\\hair_reader_eval.py features <label csv> <out npz>
       .venv\\Scripts\\python.exe dev\\hair_reader_eval.py parity <npz of .venv> <npz of .venv-build>"""
import csv
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FINAL = 'Stok Baru'      # the user's new photos: the final test set (target 2), opened once, at the final test
CLASSES = ('L', 'I', 'G')


def current_class(pick):
    """The C0 rule for the reader as it is."""
    if pick['is_dreads']:
        return 'G'
    return 'I' if pick['is_curly'] or float(pick['p_curly'] or 0) >= 0.5 else 'L'


def design_rows(table):
    rows = list(csv.DictReader(open(table, encoding='utf-8-sig', newline=''), delimiter=';'))
    return [r for r in rows if r['sumber'] != FINAL and r['label'] in CLASSES]


def score(pairs):
    """pairs: (true, read). -> (errors, macro-recall, {true: {read: n}})."""
    conf = {c: {d: 0 for d in CLASSES} for c in CLASSES}
    for t, p in pairs:
        conf[t][p] += 1
    rec = [conf[c][c] / sum(conf[c].values()) for c in CLASSES if sum(conf[c].values())]
    return sum(t != p for t, p in pairs), sum(rec) / len(rec), conf


assert current_class({'is_dreads': True, 'is_curly': True, 'p_curly': 1}) == 'G'
assert current_class({'is_dreads': False, 'is_curly': False, 'p_curly': 0.5}) == 'I'
assert current_class({'is_dreads': False, 'is_curly': False, 'p_curly': 0.49}) == 'L'
assert score([('L', 'L'), ('I', 'L'), ('I', 'I'), ('G', 'G')])[:2] == (1, (1 + 0.5 + 1) / 3)


def baseline(table, cache):
    sys.path.insert(0, str(ROOT))
    import hairsculpt
    import landmarks
    cache = Path(cache)
    seen = json.loads(cache.read_text(encoding='utf-8')) if cache.exists() else {}
    rows = design_rows(table)
    for r in rows:
        if r['md5'] in seen:
            continue
        rgb = landmarks.load_photo(r['file'])
        try:
            lm = landmarks.detect(rgb)
            p = hairsculpt.pick_best_topology(rgb, lm, str(ROOT / 'library'))
        except Exception as e:  # noqa: BLE001 (a photo the app cannot read counts as an error of the reader)
            seen[r['md5']] = {'error': f'{type(e).__name__}: {e}'[:160]}
            continue
        seen[r['md5']] = {k: (float(p[k]) if p.get(k) is not None else None) for k in ('p_curly', 'curl_ratio', 'pc')}
        seen[r['md5']].update({k: bool(p[k]) for k in ('is_dreads', 'is_curly', 'is_buzz', 'is_long', 'is_pulled')})
        seen[r['md5']].update(pid=p['pid'], ranked=p['ranked'][:10], read=current_class(p))
        cache.write_text(json.dumps(seen), encoding='utf-8')
    pairs = [(r['label'], seen[r['md5']].get('read', 'X')) for r in rows]
    failed = [r['no'] for r in rows if 'error' in seen[r['md5']]]
    errs, mr, conf = score([(t, p if p in CLASSES else ('I' if t == 'L' else 'L')) for t, p in pairs])
    print(f'design set: {len(rows)} labelled photos ({", ".join(f"{c} {sum(r[0] == c for r in pairs)}" for c in CLASSES)}); '
          f'unreadable: {failed or "none"} (counted as errors)')
    print('rows: true class, columns: what the current reader says')
    for c in CLASSES:
        print(f'  {c}: ' + '  '.join(f'{d} {conf[c][d]:2d}' for d in CLASSES))
    print(f'errors {errs} of {len(pairs)}, macro-recall {mr:.3f}')
    wrong = [(r['no'], r['label'], seen[r['md5']].get('read'), round(seen[r['md5']].get('p_curly') or 0, 2))
             for r in rows if seen[r['md5']].get('read') != r['label']]
    print('wrong (no, label, read, p_curly):', wrong)
    print('GATE 2.0:', 'GO (the reader makes >= 3 errors)' if errs >= 3 else 'STOP (fewer than 3 errors: no new reader needed)')


FP32 = ROOT / 'dev/ai_models/dinov2_small.onnx'   # the same DINOv2-small before quantisation (not bundled)


def features(table, out, model='int8'):
    """The vector the app's curl probe already reads (hairmatch.photo_curly): DINOv2-small on the hair alone, its
    class token and mean patch token, normalised; model 'int8' is the app's own, 'fp32' the unquantised one. One per
    design photo -> out (.npz: md5, vectors, the old probe's pc). Too little hair (the app's 300 px rule) or no face: NaN."""
    import numpy as np
    sys.path.insert(0, str(ROOT))
    import ai_device
    import hairmatch
    import landmarks
    sess = ai_device.create_session(hairmatch.AI_MODEL if model == 'int8' else FP32, allow_gpu=False, name=f'dinov2_{model}')
    keys, vecs, pcs = [], [], []
    for r in design_rows(table):
        rgb = landmarks.load_photo(r['file'])
        e = np.full(768, np.nan, np.float32)
        try:
            lm = landmarks.detect(rgb)
            if (hairmatch.segment_hair(rgb) > 0.6).sum() >= 300:
                x = (hairmatch.hair_only(rgb, lm).astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                o = sess.run(None, {'pixel_values': x.transpose(2, 0, 1)[None].astype(np.float32)})[0]
                e = np.concatenate([o[0, 0], o[0, 1:].mean(0)]).astype(np.float32)
                e /= np.linalg.norm(e)
            pc = hairmatch.photo_curly(rgb, lm)
        except Exception:  # noqa: BLE001 (no face: NaN, as the app would read nothing)
            pc = None
        keys.append(r['md5'])
        vecs.append(e)
        pcs.append(np.nan if pc is None else pc)
    np.savez(out, md5=np.array(keys), x=np.array(vecs), pc=np.array(pcs, np.float32))
    print(f'{len(keys)} design photos, {int(np.isfinite(np.array(vecs)[:, 0]).sum())} with a vector -> {out}')


def parity(a, b):
    """The same design photos' vectors from two environments (the release exe is .venv-build): cosine and the old
    probe's reading. Locked in C0: cosine >= 0.999 on at least 10 photos."""
    import numpy as np
    A, B = np.load(a), np.load(b)
    assert list(A['md5']) == list(B['md5']), 'not the same photos in the same order'
    ok = np.isfinite(A['x'][:, 0]) & np.isfinite(B['x'][:, 0])
    cos = (A['x'][ok] * B['x'][ok]).sum(1)
    both_nan = int((~np.isfinite(A['x'][:, 0]) & ~np.isfinite(B['x'][:, 0])).sum())
    one_nan = int((np.isfinite(A['x'][:, 0]) != np.isfinite(B['x'][:, 0])).sum())
    dpc = np.nanmax(np.abs(A['pc'] - B['pc']))
    print(f'{ok.sum()} photos compared: cosine min {cos.min():.6f}, median {np.median(cos):.6f}; no vector in both {both_nan}, '
          f'in one only {one_nan}; old probe pc differs by up to {dpc:.6f}')
    print('PARITY:', 'PASS' if ok.sum() >= 10 and cos.min() >= 0.999 and one_nan == 0 else 'FAIL')


K_PCA, LAM = 16, 1.0   # fixed before the first look at any probe result (C0 step 2.2): not tuned on the design set


def fit_logistic(X, y, lam=LAM, steps=300):
    """Binary L2 logistic regression by Newton steps, balanced class weights. -> (w, b)."""
    import numpy as np
    sw = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max((1 - y).sum(), 1)))
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = sw * (p - y)
        h = sw * p * (1 - p) + 1e-9
        A = np.c_[X, np.ones(len(X))]
        H = A.T @ (A * h[:, None]) + lam * np.diag(np.r_[np.ones(X.shape[1]), 0.0])
        step = np.linalg.solve(H, A.T @ g + lam * np.r_[w, 0.0])
        w, b = w - step[:-1], b - step[-1]
        if np.abs(step).max() < 1e-8:
            break
    return w, b


def probe(vec_npz, table_and_cache):
    """Step 2.2 (design set only): a curly-vs-straight probe on the vectors, PCA fitted inside each fold, checked by
    leave-one-person-out. Dreads stay with the current reader (is_dreads): too few labelled. The combined class is
    compared with the current reader on the same photos. table_and_cache: '<label csv>|<baseline cache json>'."""
    import numpy as np
    table, cache = table_and_cache.split('|')
    seen = json.loads(Path(cache).read_text(encoding='utf-8'))
    rows = {r['md5']: r for r in design_rows(table)}
    V = np.load(vec_npz)
    keep = [i for i, m in enumerate(V['md5']) if m in rows and np.isfinite(V['x'][i, 0])]
    md5 = [V['md5'][i] for i in keep]
    X, lab = V['x'][keep].astype(np.float64), np.array([rows[m]['label'] for m in md5])
    who = np.array([rows[m]['orang'] for m in md5])
    dreads = np.array([seen[m].get('is_dreads', False) for m in md5])
    use = lab != 'G'   # the probe learns straight (0) vs curly (1) only
    read = np.empty(len(md5), object)
    for p in np.unique(who):
        test = who == p
        tr = use & ~test
        mu = X[tr].mean(0)
        _, _, vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
        P = vt[:K_PCA].T
        Z = (X[tr] - mu) @ P
        sd = Z.std(0) + 1e-9
        w, b = fit_logistic(Z / sd, (lab[tr] == 'I').astype(float))
        z = ((X[test] - mu) @ P) / sd
        read[test] = np.where(1 / (1 + np.exp(-(z @ w + b))) >= 0.5, 'I', 'L')
    read = np.where(dreads, 'G', read)
    old = np.array([seen[m].get('read', 'X') for m in md5])
    e_new, mr_new, conf = score(list(zip(lab, read)))
    e_old, mr_old, _ = score(list(zip(lab, [o if o in CLASSES else 'L' for o in old])))
    print(f'{len(md5)} design photos ({vec_npz}): current reader {e_old} errors (macro-recall {mr_old:.3f}); '
          f'probe + current dreads {e_new} errors (macro-recall {mr_new:.3f})')
    for c in CLASSES:
        print(f'  {c}: ' + '  '.join(f'{d} {conf[c][d]:2d}' for d in CLASSES))
    nos = [rows[m]['no'] for m in md5]
    print('wrong (no, label, read):', [(n, t, r) for n, t, r in zip(nos, lab, read) if t != r])
    print('STEP 2.2 (design, needs at least 40% fewer errors):', 'GO' if e_new <= 0.6 * e_old else 'NO')


if __name__ == '__main__':
    if len(sys.argv) in (4, 5) and sys.argv[1] in ('baseline', 'features', 'parity', 'probe'):
        {'baseline': baseline, 'features': features, 'parity': parity, 'probe': probe}[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(__doc__)
