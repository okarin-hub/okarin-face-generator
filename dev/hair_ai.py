"""Prototype: hair donor ranking with pretrained image models (CLIP ViT-B/32 vision, DINOv2-small; ONNX on the GPU
through DirectML, CPU otherwise) next to the silhouette ranking of hairmatch.rank, judged on the test set.

Each image (photo, or a donor's front render) is aligned on its face landmarks into one frame (hairmatch's canonical
frame, 3x), and only the hair is kept (MediaPipe hair class; face, body and background a flat grey), so the models
compare hair, not faces or skin. Donor embeddings are cached in dev/ai_cache/.

usage: .venv/Scripts/python.exe dev/hair_ai.py [embed | eval]   (embed: all template donors, once; eval: the test set)
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = ROOT / 'dev' / 'ai_models'
CACHE = ROOT / 'dev' / 'ai_cache'
TESTSET = ROOT / 'dev' / 'testset'
K = 3                                   # canonical frame (96x128) scaled up
SIZE = 224


def hair_only(rgb):
    """-> (SIZE, SIZE, 3) uint8: the hair on grey, aligned on the face; None without a face."""
    import hairmatch
    import landmarks
    try:
        lm = landmarks.detect(rgb)
    except (ValueError, AssertionError):
        return None
    A = hairmatch.to_canonical(lm) * K
    w, h = hairmatch.W * K, hairmatch.H * K
    img = cv2.warpAffine(rgb, A, (w, h), flags=cv2.INTER_AREA, borderValue=(128, 128, 128))
    hair = cv2.warpAffine(hairmatch.segment(rgb, 1).astype(np.float32), A, (w, h), flags=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(hair, (0, 0), 1.5)[..., None]
    out = img * m + 128 * (1 - m)
    sq = np.full((h, h, 3), 128, np.float32)
    sq[:, (h - w) // 2:(h - w) // 2 + w] = out
    return cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.uint8)


def _donor_job(rec):
    from PIL import Image
    f = CACHE / 'thumbs' / f"{rec['id']}.jpg"
    lib_thumb = ROOT / 'library' / 'thumbs' / f"{rec['id']}.jpg"
    try:
        if not f.exists():
            if lib_thumb.exists():
                f.write_bytes(lib_thumb.read_bytes())
            else:  # as picker.make_thumb (which needs PySide6)
                import portrait
                img, _ = portrait.render(portrait.load_scene(rec['path']), size=768)
                im = portrait.to_image(img, 384)
                bg = Image.new('RGB', im.size, (70, 72, 79))
                bg.paste(im, mask=im.getchannel('A'))
                bg.save(f, quality=88)
        return rec['id'], hair_only(np.asarray(Image.open(f).convert('RGB')))
    except Exception as e:  # noqa: BLE001  (a broken donor must not stop the run)
        print('skip', rec['id'], type(e).__name__, str(e)[:80], flush=True)
        return rec['id'], None


class Models:
    def __init__(self):
        import onnxruntime as ort
        prov = ['DmlExecutionProvider', 'CPUExecutionProvider']
        self.clip = ort.InferenceSession(str(MODELS / 'clip_vision_fp16.onnx'), providers=prov)
        self.dino = ort.InferenceSession(str(MODELS / 'dinov2_small.onnx'), providers=prov)
        print('runs on', self.clip.get_providers()[0], flush=True)

    @staticmethod
    def _prep(imgs, mean, std):
        x = np.stack(imgs).astype(np.float32) / 255
        return ((x - mean) / std).transpose(0, 3, 1, 2).astype(np.float32)

    def embed(self, imgs):
        c = self.clip.run(None, {'pixel_values': self._prep(imgs, [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])})[0]
        d = self.dino.run(None, {'pixel_values': self._prep(imgs, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])})[0]
        d = np.concatenate([d[:, 0], d[:, 1:].mean(1)], 1)              # class token + mean of the patches
        norm = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
        return norm(c.astype(np.float32)), norm(d.astype(np.float32))


def embed_library():
    import library
    import hairmatch
    tpl = hairmatch.template_paths(str(ROOT / 'library'))
    recs = [r for r in library.load(str(ROOT / 'library')) if tpl is None or library.norm(r['path']) in tpl]
    (CACHE / 'thumbs').mkdir(parents=True, exist_ok=True)
    out = CACHE / 'donors.npz'
    done = dict(np.load(out)) if out.exists() else {}
    have = set(done.get('ids', np.array([])).tolist())
    todo = [r for r in recs if r['id'] not in have]
    print(f'{len(todo)} donors to embed ({len(have)} cached)', flush=True)
    m = Models()
    ids, clip, dino = list(done.get('ids', [])), list(done.get('clip', [])), list(done.get('dino', []))
    batch_ids, batch = [], []

    def flush():
        if batch:
            c, d = m.embed(batch)
            ids.extend(batch_ids); clip.extend(c); dino.extend(d)
            batch_ids.clear(); batch.clear()
    with Pool(10) as pool:
        for i, (rid, img) in enumerate(pool.imap_unordered(_donor_job, todo, chunksize=4), 1):
            if img is not None:
                batch_ids.append(rid); batch.append(img)
                if len(batch) == 64:
                    flush()
            if i % 500 == 0:
                flush()
                np.savez(out, ids=np.array(ids), clip=np.array(clip), dino=np.array(dino))
                print(f'{i}/{len(todo)}', flush=True)
    flush()
    np.savez(out, ids=np.array(ids), clip=np.array(clip), dino=np.array(dino))
    print('donors embedded:', len(ids))


def evaluate():
    import hairmatch
    import landmarks
    from PIL import Image
    d = np.load(CACHE / 'donors.npz')
    ids, clip, dino = d['ids'].tolist(), d['clip'], d['dino']
    where = {k: i for i, k in enumerate(ids)}
    m = Models()
    rows = list(csv.DictReader(open(TESTSET / 'daftar.csv', encoding='utf-8-sig')))
    ways = {}
    for r in rows:
        ok = [x for x in r['donor_rambut_ok'].split(';') if x]
        rgb = np.asarray(Image.open(TESTSET / r['foto']).convert('RGB'))
        img = hair_only(rgb)
        Image.fromarray(img).save(CACHE / f"photo_{Path(r['foto']).stem[:20]}.png")
        pc, pd = m.embed([img])
        ranked, _ = hairmatch.rank(str(ROOT / 'library'), rgb, landmarks.detect(rgb), top=20000)
        base = [x['id'] for x in ranked if x['id'] in where]
        idx = np.array([where[i] for i in base])
        sil = np.array([x['iou'] - 0.5 * x['color_dist'] / 100 for x in ranked if x['id'] in where])
        sc, sd = clip[idx] @ pc[0], dino[idx] @ pd[0]
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)  # noqa: E731
        scores = {'siluet (sekarang)': -np.arange(len(base)), 'CLIP': sc, 'DINOv2': sd,
                  'siluet + CLIP': z(sil) + z(sc), 'siluet + DINOv2': z(sil) + z(sd),
                  'siluet + CLIP + DINOv2': z(sil) + 0.5 * z(sc) + 0.5 * z(sd)}
        for name, s in scores.items():
            order = [base[i] for i in np.argsort(-s)]
            pos = next((i + 1 for i, x in enumerate(order) if x in ok), None)
            ways.setdefault(name, []).append((r['foto'][:22], pos, order[:3]))
    for name, res in ways.items():
        pos = [p for _, p, _ in res]
        mrr = np.mean([1 / p if p and p <= 40 else 0 for p in pos])
        hit = lambda k: sum(1 for p in pos if p and p <= k)  # noqa: E731
        print(f"{name:24s} hit@1 {hit(1):2d}  hit@3 {hit(3):2d}  hit@10 {hit(10):2d}  MRR(top40) {mrr:.3f}  "
              f"median rank {int(np.median([p or 99999 for p in pos]))}")
    print()
    for i, (n, _, _) in enumerate(ways['siluet (sekarang)']):
        print(f"{n:22s} " + '  '.join(f"{k.split(' ')[0][:6]}:{ways[k][i][1]}" for k in ways))


if __name__ == '__main__':
    {'embed': embed_library, 'eval': evaluate}[sys.argv[1] if len(sys.argv) > 1 else 'eval']()
