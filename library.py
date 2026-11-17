"""Index a folder of PES face folders as candidate bases, and rank them against a photo.

index:  python library.py index <faces root> <library dir> [workers] [limit]
        Per base: render it, run MediaPipe, store the landmarks (MediaPipe space, for shape
        comparison against photos) and the cheek skin tone. Resumable: finished folders are
        skipped. <faces root> is a face\\real folder or a cpk root (Asset\\model\\... is appended).
rank:   python library.py rank <library dir> <photo> [top]

Several source folders can live in one library; <library>/sources.json (edited in the GUI) says
which are used and in which order: an ID found in several enabled sources comes from the first.
Records are keyed by folder path, so equal IDs from different sources don't collide.
"""
import base64
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np

CHEEKS = (50, 280, 101, 330)
# 0.0.3 indexed faces with non-DXT5 textures as hair donors only; they can be bases now (their face
# textures are rewritten as DXT5), so those records are checked again by index()
OLD_FORMAT_SKIPS = ('face_bsm_alp.ftex not DXT5', 'face_nrm.ftex not DXT5')


def check(face_dir):
    """Cheap eligibility test; returns a reason string when the base can't be used."""
    import fpk
    from fmdl import Fmdl
    si = face_dir / 'sourceimages' / '#windx11'
    for name in ('face_bsm_alp.ftex', 'face_nrm.ftex'):  # any format: fit.py rewrites both as DXT5
        if not (si / name).exists():
            return f'{name} missing'
    files = fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes())
    for name, body in files.items():
        if name.endswith('.fmdl'):
            fm = Fmdl(body)
            if fm.s1[3][0] + fm.s1[3][1] < len(body):
                return f'{name} string block not last'
    if 'face_high.fmdl' not in files:
        return 'no face_high.fmdl'
    return None


def index_one(face_dir):
    import base
    import raster
    import landmarks
    from fit import back_project
    face_dir = Path(face_dir)
    rec = {'id': face_dir.name, 'path': str(face_dir)}
    try:
        reason = check(face_dir)
        if reason:
            return rec | {'skip': reason}
        b = base.load(face_dir)
        # exact rasterizer: the landmarks drive base ranking; the fast one shifted them ~0.4 px, enough
        # to swap bases whose scores nearly tie (0.0.2 picked other bases than 0.0.1)
        r = raster.render(b['verts'], b['uvs'], b['tris'], b['tex'], size=768)
        lm = landmarks.detect(r['img'])
        P = back_project(r, lm, b['verts'], b['tris'])
        if np.isnan(P).any(axis=1).sum() > 20:
            return rec | {'skip': 'landmarks missed the mesh'}
        cheek = np.array([r['img'][int(y), int(x)] for x, y, _ in lm[list(CHEEKS)]], np.uint8)
        lab = cv2.cvtColor(cheek[None], cv2.COLOR_RGB2LAB)[0].astype(float).mean(0)
        return rec | {'lm': base64.b64encode(lm.astype(np.float16).tobytes()).decode(),
                      'skin_lab': lab.round(1).tolist()}
    except Exception as e:  # one broken base must not stop a 13k-face run
        return rec | {'skip': f'{type(e).__name__}: {e}'[:120]}


FACE_REL = Path('Asset/model/character/face/real')


def face_root(folder):
    """A face\\real folder (holding <id>/#Win/face.fpk), given it or a cpk root above it."""
    folder = Path(folder)
    return folder / FACE_REL if (folder / FACE_REL).is_dir() else folder


def norm(path):
    return os.path.normcase(os.path.abspath(str(path)))


def default_workers():
    # measured on 6 cores / 12 threads: 4 -> 8 processes is 1.3x faster, more than 8 adds nothing
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def index(root, lib, workers=None, limit=None):
    lib = Path(lib)
    lib.mkdir(parents=True, exist_ok=True)
    out = lib / 'index.jsonl'
    done = {norm(r['path']) for r in _read(out) if r.get('skip') not in OLD_FORMAT_SKIPS and 'no_base' not in r}
    root = face_root(root)
    dirs = sorted(d for d in root.iterdir()
                  if d.is_dir() and d.name.isdigit() and (d / '#Win' / 'face.fpk').exists())
    todo = [d for d in dirs if norm(d) not in done][:limit]
    print(f'{len(dirs)} bases, {len(done)} already indexed, {len(todo)} to go', flush=True)
    with Pool(workers or default_workers()) as pool, out.open('a') as f:
        for i, rec in enumerate(pool.imap_unordered(index_one, todo, chunksize=4), 1):
            f.write(json.dumps(rec) + '\n')
            if i % 50 == 0:
                f.flush()
                print(f'{i}/{len(todo)}', flush=True)


def shape_key(lm):
    """MediaPipe landmarks -> 3D, centered, scale-normalized, depth damped."""
    p = lm * np.array([1.0, -1.0, -0.5])
    p = p - p.mean(0)
    return p / np.sqrt((p ** 2).sum(1).mean())


def align_rms(a, b):
    """RMS distance after best rotation (both already centered + unit scale)."""
    u, _, vt = np.linalg.svd(b.T @ a)
    R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return np.sqrt(((a @ R.T - b) ** 2).sum(1).mean())


def _read(path):
    recs = []
    if Path(path).exists():
        for line in Path(path).open():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:  # last line of a run still in progress
                pass
    return recs


def sources(lib):
    """[{'path', 'enabled'}] in priority order; without sources.json: every indexed folder."""
    f = Path(lib) / 'sources.json'
    if f.exists():
        return json.loads(f.read_text(encoding='utf-8'))
    seen = []
    for r in _read(Path(lib) / 'index.jsonl'):
        d = str(Path(r['path']).parent)
        if d not in seen:
            seen.append(d)
    return [{'path': d, 'enabled': True} for d in seen]


def save_sources(lib, srcs):
    Path(lib).mkdir(parents=True, exist_ok=True)
    (Path(lib) / 'sources.json').write_text(json.dumps(srcs, indent=2), encoding='utf-8')


def load(lib, everything=False):
    """Usable bases of the enabled sources (first source wins on equal IDs); everything=True:
    all indexed records of every source (for the index builders)."""
    latest = {}
    for r in _read(Path(lib) / 'index.jsonl'):  # a folder indexed again: its last record counts
        latest[norm(r['path'])] = r
    recs = [r for r in latest.values() if 'lm' in r and 'no_base' not in r]
    if everything:
        return recs
    # a source folder that's gone (patch removed, drive unplugged) must not hand out bases
    order = {norm(face_root(s['path'])): i for i, s in enumerate(sources(lib))
             if s.get('enabled', True) and face_root(s['path']).is_dir()}
    best = {}
    for r in recs:
        i = order.get(norm(Path(r['path']).parent))
        if i is not None and (r['id'] not in best or i < best[r['id']][0]):
            best[r['id']] = (i, r)
    return [r for _, r in best.values()]


# lightness counts fully: the skin's colour and shading now come from the base (texproj base_color / match_tone to
# the base), so a darker base gave a pale photo a tan face (camarda). 16 test photos: |dL| base-photo 11.2 -> 3.4,
# shape score 72.4 -> 69.2 (was 0.3, from when the photo's own brightness was kept)
L_WEIGHT = 1.0
# photo skin L (photo_skin_lab, median of the bare skin) -> the base render's skin L (OpenCV Lab, 0-255). A fixed
# offset of 65 (two stock photos) fitted bright photos only. Linear through the ends of 16 test photos vs the
# library: darkest skin 62 (238282, 701961) -> base 70 (library 5th pct), palest 198 (116934015) -> 141 (95th).
# shortcut: photo exposure still shifts it (+-15); normalise by the photo's own white (sclera) if picks drift.
PHOTO_L_SLOPE, PHOTO_L_AT0 = 0.522, 37.6


def photo_skin_lab(rgb, lm):
    """Median Lab of the photo's bare face skin (texproj.skin_mask: no beard, brows, eyes, lips, hair). Four cheek
    points hit the shine on oily dark skin: 238282 read L 128 for a skin of 62 and got a light base."""
    import texproj
    m = texproj.skin_mask(rgb, lm) > 0.5
    if m.sum() < 500:   # too little bare skin: the cheek points
        cheek = np.array([rgb[int(y), int(x)] for x, y, _ in lm[list(CHEEKS)]], np.uint8)
        return cv2.cvtColor(cheek[None], cv2.COLOR_RGB2LAB)[0].astype(float).mean(0)
    return np.median(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[m].astype(float), 0)


def skin_distance(base_lab, photo_lab):
    want = np.array(photo_lab, float)
    want[0] = PHOTO_L_SLOPE * want[0] + PHOTO_L_AT0
    d = np.asarray(base_lab, float) - want
    return float(np.sqrt((L_WEIGHT * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2) / 100)


# a base whose face mesh juts out at the top corner of the forehead (made to hold a tall quiff of its own): under a
# flatter donor's hair that point shows as a "horn". Measured as the furthest a vertex 4.5 cm or more above the eyes
# sticks out of its mesh neighbours (head-centred radius). Library sample of 600: median 3.5 mm, 95th pct 6.3 mm;
# 161913 (camarda's horn) 7.0 mm at exactly that spot.
HORN_MM = 6.3
HORN_FILE = 'forehead_horn.json'
HORN_PENALTY = 0.15  # x the median shape error: a flagged base drops behind near-equal ones, a far better one stays


def forehead_horn(face_dir):
    """mm the face mesh's top corner sticks out (see HORN_MM); 0.0 when it cannot be measured."""
    import fpk
    from fmdl import Fmdl
    try:
        fm = Fmdl(fpk.files((Path(face_dir) / '#Win' / 'face.fpk').read_bytes())['face_high.fmdl'])
        m = max((m for m in fm.meshes if m['material'].startswith('fox_skin_mat')), key=lambda m: m['vcount'])
        p, f = np.array(fm.positions(m)), np.array(fm.faces(m))
        eye_y = np.vstack([np.array(fm.positions(x)) for x in fm.meshes
                           if x['material'].startswith('fox_eyeOcclusion')])[:, 1].mean()
    except (KeyError, ValueError, OSError, StopIteration):
        return 0.0
    nb = [set() for _ in range(len(p))]
    for a, b, c in f:
        nb[a] |= {b, c}
        nb[b] |= {a, c}
        nb[c] |= {a, b}
    r = np.linalg.norm(p - [0.0, eye_y, np.median(p[:, 2]) - 0.05], axis=1)
    top = [i for i in np.nonzero(p[:, 1] > eye_y + 0.045)[0] if nb[i]]
    return round(float(max([r[i] - r[list(nb[i])].mean() for i in top], default=0.0)) * 1000, 2)


def _horns(lib, paths):
    """{norm path: mm} for paths, measured once and kept in <lib>/forehead_horn.json."""
    f = Path(lib) / HORN_FILE
    try:
        cache = json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        cache = {}
    new = {norm(p): forehead_horn(p) for p in paths if norm(p) not in cache}
    if new:
        cache.update(new)
        tmp = f.with_suffix('.tmp')
        tmp.write_text(json.dumps(cache))
        tmp.replace(f)
    return {norm(p): cache[norm(p)] for p in paths}


def rank(lib, photo_rgb, top=10, skin_weight=0.25, exclude=(), template_only=False):
    """template_only: only bases with Konami's UV layout, the ones a hair donor can be moved onto
    (custom-mesh bases, many BC7 patch faces among them, keep their own hair)."""
    import landmarks
    lm = landmarks.detect(photo_rgb)
    key = shape_key(lm)
    lab = photo_skin_lab(photo_rgb, lm)
    rows = []
    ok = None
    if template_only:
        import hairmatch
        ok = hairmatch.template_paths(lib)
    for r in load(lib):
        if r['id'] in exclude or (ok is not None and norm(r['path']) not in ok):
            continue
        lm_b =np.frombuffer(base64.b64decode(r['lm']), np.float16).reshape(468, 3).astype(float)
        shape = align_rms(shape_key(lm_b), key)
        skin = skin_distance(r['skin_lab'], lab)
        rows.append((shape + skin_weight * skin, shape, skin, r))
    rows.sort(key=lambda t: t[0])
    worst = rows[len(rows) // 2][1] if rows else 1  # median shape error -> score 50
    # forehead horns, measured for the front runners only (cached): a flagged base drops back a little
    head = rows[:max(3 * top, 30)]
    horns = _horns(lib, [r['path'] for _, _, _, r in head])
    head = sorted(((t + HORN_PENALTY * worst * (horns[norm(r['path'])] > HORN_MM), s, k, r) for t, s, k, r in head),
                  key=lambda t: t[0])
    rows = head + rows[len(head):]
    return [{'id': r['id'], 'path': r['path'],
             'shape_score': round(float(100 * np.exp(-0.69 * shape / worst)), 1),
             'skin_dist': round(float(skin * 100), 1), 'total': round(float(total), 4),
             'horn': horns.get(norm(r['path']), 0.0) > HORN_MM}
            for total, shape, skin, r in rows[:top]]


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'index':
        index(sys.argv[2], sys.argv[3], *(int(a) for a in sys.argv[4:6]))
    elif cmd == 'rank':
        from PIL import Image
        rgb = np.asarray(Image.open(sys.argv[3]).convert('RGB'))
        for i, row in enumerate(rank(sys.argv[2], rgb, int(sys.argv[4]) if len(sys.argv) > 4 else 10), 1):
            print(i, row)
