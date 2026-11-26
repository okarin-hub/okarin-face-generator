"""Milestone 2 Dataset Extractor: Extract paired (Domain-Invariant Photo Inputs, 3D Konami GroomField3D)
from our local Konami PES 2021 library (`library/`) for training PES-HairNet on RTX 3060 Ti.

Architecture:
- Multiprocessing CPU workers extract for each Konami face:
    1. `G` (32x32x25 float16) + `style` (4 float32) via `peshair.extract_groom()`
    2. Canonical front render `portrait.as_photo(size=256)` -> MediaPipe landmarks + hair/face seg +
       Structure Tensor `(cos2, sin2, coh)` + exact DINOv2 `(768,)` + exact horizontal-flip DINOv2 `(768,)`
- Main process runs batched Depth Anything V2 Small (`models/depth/model.onnx`) on RTX 3060 Ti DirectML
  (`DmlExecutionProvider`, ~0.05s/img!) to populate channel 5 (`rel_depth`) seamlessly!
- Chunked & 100% resumable in `work/hairnet_chunks/` -> merged into `work/hairnet_dataset.npz`.
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CHUNKS_DIR = ROOT / 'work' / 'hairnet_chunks'
OUT_NPZ = ROOT / 'work' / 'hairnet_dataset.npz'


def _select_models(max_short=2600, max_bald=220):
    """Build a diverse, stratified list of Konami PES 2021 models from `library/donor_style.json`:
    - 100% of ALL long (763), ALL medium (250), ALL curly (2,487), ALL buzz (144)
    - Stratified sample of short straight (up to max_short) + bald (up to max_bald)
    - Always includes our 8 core reference archetypes."""
    import library
    recs = library.load(str(ROOT / 'library'))
    path_by_norm = {str(Path(r['path'])).lower(): r['path'] for r in recs}
    ds_p = ROOT / 'library' / 'donor_style.json'
    ds = json.loads(ds_p.read_text(encoding='utf-8')) if ds_p.exists() else {}

    must_pids = {'142619', '134859', '39926', '59840', '60139', '34102', '101191', '172306'}
    buckets = {'must': [], 'long': [], 'medium': [], 'curly': [], 'buzz': [], 'short': [], 'bald': []}
    seen = set()

    for k, meta in ds.items():
        p = path_by_norm.get(k.lower())
        if not p or p in seen:
            continue
        fp = Path(p)
        if not (fp / '#Win' / 'face.fpk').exists():
            continue
        seen.add(p)
        pid = fp.name
        h = meta.get('hair', 'short')
        is_c = bool(meta.get('curly', False))
        item = (p, pid, h, is_c)
        if pid in must_pids:
            buckets['must'].append(item)
        elif h == 'long':
            buckets['long'].append(item)
        elif h == 'medium':
            buckets['medium'].append(item)
        elif is_c and h != 'bald':
            buckets['curly'].append(item)
        elif h == 'buzz':
            buckets['buzz'].append(item)
        elif h == 'bald':
            buckets['bald'].append(item)
        else:
            buckets['short'].append(item)

    rng = np.random.default_rng(2026)
    for key, cap in (('short', max_short), ('bald', max_bald)):
        arr = buckets[key]
        if len(arr) > cap:
            idx = rng.choice(len(arr), size=cap, replace=False)
            buckets[key] = [arr[i] for i in sorted(idx)]

    selected = []
    for key in ('must', 'long', 'medium', 'curly', 'buzz', 'short', 'bald'):
        selected.extend(buckets[key])
    # Deterministic shuffle so every chunk has identical class mix
    perm = rng.permutation(len(selected))
    selected = [selected[i] for i in perm]
    counts = {k: len(v) for k, v in buckets.items()}
    return selected, counts


def _worker_init():
    # Keep per-worker BLAS/OpenCV/ONNXRuntime single-threaded so workers saturate CPU without thrashing
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['PESHAIR_ORT_THREADS'] = '1'
    import cv2
    cv2.setNumThreads(1)


def _worker_one(item):
    """Extract GroomField3D + canonical maps (ch0..4) + DINOv2 (orig+flip) + DepthV2 input tensor."""
    path_s, pid, h_cat, is_c = item
    try:
        import landmarks, portrait, peshair
        G, style = peshair.extract_groom(path_s, is_curly_hint=is_c)
        # Override buzz for explicitly bald/buzz donors with near-zero geometry
        if h_cat in ('bald', 'buzz') and float(G[:, :, 2].max()) < 0.004:
            style[2] = 1.0
        rgb = portrait.as_photo(path_s, size=256)
        lm = landmarks.detect(rgb)
        if lm is None or len(lm) < 468:
            return None
        inp = peshair.extract_photo_inputs(rgb, lm, use_dml=False, include_flip=True, skip_depth=True)
        return (
            pid, h_cat,
            G.astype(np.float16),
            style.astype(np.float32),
            inp['dino'].astype(np.float16),
            inp['dino_flip'].astype(np.float16),
            inp['maps'].astype(np.float16),
            inp['depth_in'][0].astype(np.float16),
            inp['depth_in'][1].astype(np.int32),
            lm.astype(np.float32),
        )
    except Exception:
        return None


def _run_depth_batch(sess, batch_recs):
    """Run Depth Anything V2 Small on RTX 3060 Ti DirectML (or CPU) for a mini-batch of records."""
    import peshair
    n = len(batch_recs)
    # Process in sub-batches of 4 for fast DirectML throughput without VRAM spikes
    out_maps = []
    for i in range(0, n, 4):
        sub = batch_recs[i:i + 4]
        xb = np.stack([r[7].astype(np.float32) for r in sub], axis=0)
        ds = sess.run(None, {'pixel_values': xb})[0]
        for j, rec in enumerate(sub):
            maps = rec[6].astype(np.float32).copy()
            maps[:, :, 5] = peshair.compute_rel_depth_map(
                ds[j], rec[8], rec[9], maps[:, :, 0], maps[:, :, 1], size=peshair.MAP_SIZE
            )
            out_maps.append(maps.astype(np.float16))
    return out_maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--chunk', type=int, default=250)
    ap.add_argument('--max-short', type=int, default=2600)
    ap.add_argument('--max-bald', type=int, default=220)
    ap.add_argument('--limit', type=int, default=0, help='Optional limit for smoke test')
    ap.add_argument('--cpu-depth', action='store_true')
    args = ap.parse_args()

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    selected, counts = _select_models(max_short=args.max_short, max_bald=args.max_bald)
    if args.limit > 0:
        selected = selected[:args.limit]
    print(f'Selected {len(selected)} Konami models: {counts}', flush=True)

    import peshair
    depth_sess = peshair._get_depth_session(use_dml=not args.cpu_depth)
    print(f'Depth session providers: {depth_sess.get_providers()}', flush=True)

    n_chunks = (len(selected) + args.chunk - 1) // args.chunk
    t_start = time.time()
    total_ok = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for ci in range(n_chunks):
            ck_path = CHUNKS_DIR / f'chunk_{ci:04d}.npz'
            if ck_path.exists():
                d = np.load(ck_path)
                total_ok += len(d['pid'])
                print(f'[Chunk {ci + 1:02d}/{n_chunks:02d}] CACHED ({len(d["pid"])} samples, total={total_ok})', flush=True)
                continue

            sub_items = selected[ci * args.chunk:(ci + 1) * args.chunk]
            t0 = time.time()
            futs = [ex.submit(_worker_one, it) for it in sub_items]
            pids_c, cats_c, Gs_c, sts_c, d0_c, d1_c, maps_c = [], [], [], [], [], [], []
            pending = []
            for fut in as_completed(futs):
                r = fut.result()
                if r is None:
                    continue
                pending.append(r)
                if len(pending) >= 8:
                    mf = _run_depth_batch(depth_sess, pending)
                    for rec, m_full in zip(pending, mf):
                        pids_c.append(rec[0]); cats_c.append(rec[1])
                        Gs_c.append(rec[2]); sts_c.append(rec[3])
                        d0_c.append(rec[4]); d1_c.append(rec[5])
                        maps_c.append(m_full)
                    pending.clear()
            if pending:
                mf = _run_depth_batch(depth_sess, pending)
                for rec, m_full in zip(pending, mf):
                    pids_c.append(rec[0]); cats_c.append(rec[1])
                    Gs_c.append(rec[2]); sts_c.append(rec[3])
                    d0_c.append(rec[4]); d1_c.append(rec[5])
                    maps_c.append(m_full)
                pending.clear()

            if not pids_c:
                continue
            np.savez_compressed(
                ck_path,
                pid=np.array(pids_c),
                cat=np.array(cats_c),
                G=np.stack(Gs_c, axis=0),
                style=np.stack(sts_c, axis=0),
                dino=np.stack(d0_c, axis=0),
                dino_flip=np.stack(d1_c, axis=0),
                maps=np.stack(maps_c, axis=0),
            )
            total_ok += len(pids_c)
            dt = time.time() - t0
            el = time.time() - t_start
            rate = len(pids_c) / max(dt, 0.1)
            eta = (n_chunks - ci - 1) * dt / 60.0
            print(f'[Chunk {ci + 1:02d}/{n_chunks:02d}] {len(pids_c)}/{len(sub_items)} ok in {dt:.1f}s '
                  f'({rate:.1f}/s) | total={total_ok} | elapsed={el / 60:.1f}m | ETA={eta:.1f}m', flush=True)

    # Merge all chunks into single compact dataset NPZ
    cks = sorted(CHUNKS_DIR.glob('chunk_*.npz'))
    if not cks:
        print('No chunks produced!')
        return
    keys = ('pid', 'cat', 'G', 'style', 'dino', 'dino_flip', 'maps')
    merged = {k: np.concatenate([np.load(c)[k] for c in cks], axis=0) for k in keys}
    np.savez(OUT_NPZ, **merged)
    sz_mb = OUT_NPZ.stat().st_size / (1024 * 1024)
    print(f'MERGED DATASET: {OUT_NPZ} ({len(merged["pid"])} models, {sz_mb:.1f} MB) in {(time.time() - t_start)/60:.1f}m', flush=True)


if __name__ == '__main__':
    main()
