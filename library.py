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
    # cap at 12 workers for modern multi-core CPUs while keeping memory overhead bounded
    return max(1, min(12, (os.cpu_count() or 2) - 1))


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


_LOAD_MEM_CACHE = {}  # (lib_norm, everything, idx_sig, src_sig) -> list[dict]
_RANK_MEM_CACHE = {}  # (lib_norm, idx_sig, src_sig) -> (ids, paths, norm_paths, lms_f64, rats_f64, skins_f64)


def _file_sig(p: Path):
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def load(lib, everything=False):
    """Usable bases of the enabled sources (first source wins on equal IDs); everything=True:
    all indexed records of every source (for the index builders). Cached in memory per file mtime/size."""
    lib_p = Path(lib)
    key = (norm(lib_p), bool(everything), _file_sig(lib_p / 'index.jsonl'), _file_sig(lib_p / 'sources.json'))
    cached = _LOAD_MEM_CACHE.get(key)
    if cached is not None:
        return cached
    latest = {}
    for r in _read(lib_p / 'index.jsonl'):  # a folder indexed again: its last record counts
        latest[norm(r['path'])] = r
    recs = [r for r in latest.values() if 'lm' in r and 'no_base' not in r]
    if everything:
        _LOAD_MEM_CACHE[key] = recs
        return recs
    # a source folder that's gone (patch removed, drive unplugged) must not hand out bases
    order = {norm(face_root(s['path'])): i for i, s in enumerate(sources(lib))
             if s.get('enabled', True) and face_root(s['path']).is_dir()}
    best = {}
    for r in recs:
        i = order.get(norm(Path(r['path']).parent))
        if i is not None and (r['id'] not in best or i < best[r['id']][0]):
            best[r['id']] = (i, r)
    out = [r for _, r in best.values()]
    _LOAD_MEM_CACHE[key] = out
    return out


def _face_ratios_batch(lms):
    """Vectorized (N, 8) version of face_ratios() — ~600x faster than looping face_ratios over 12k bases."""
    xy = lms[:, :, :2]
    eye_d = np.linalg.norm(xy[:, 33] - xy[:, 263], axis=1) + 1e-6
    face_w = np.linalg.norm(xy[:, 234] - xy[:, 454], axis=1) + 1e-6
    eye_mid = 0.5 * (xy[:, 33] + xy[:, 263])
    brow_mid = 0.5 * (xy[:, 105] + xy[:, 334])
    nose_tip, nose_bot, chin = xy[:, 1], xy[:, 2], xy[:, 152]
    jaw_w = np.linalg.norm(xy[:, 172] - xy[:, 397], axis=1)
    nose_w = np.linalg.norm(xy[:, 64] - xy[:, 294], axis=1)
    eye_h = np.linalg.norm(xy[:, 159] - xy[:, 145], axis=1) + np.linalg.norm(xy[:, 386] - xy[:, 374], axis=1)
    eye_w = np.linalg.norm(xy[:, 33] - xy[:, 133], axis=1) + np.linalg.norm(xy[:, 263] - xy[:, 362], axis=1) + 1e-6
    ipd = np.linalg.norm(0.5 * (xy[:, 33] + xy[:, 133]) - 0.5 * (xy[:, 263] + xy[:, 362]), axis=1)
    return np.stack([
        ipd / face_w,
        np.linalg.norm(nose_bot - eye_mid, axis=1) / face_w,
        np.linalg.norm(chin - eye_mid, axis=1) / face_w,
        jaw_w / face_w,
        nose_w / eye_d,
        eye_h / eye_w,
        np.linalg.norm(eye_mid - brow_mid, axis=1) / eye_d,
        np.linalg.norm(nose_tip - eye_mid, axis=1) / eye_d,
    ], axis=1)


def _rank_arrays(lib):
    """Binary-cached (on disk + in memory) rank arrays for all enabled bases: <lib>/rank_cache.npz.
    Turns 12k JSONL+base64+ratios loading (~2.5s) into ~0.04s with 100% identical values."""
    lib_p = Path(lib)
    idx_sig = _file_sig(lib_p / 'index.jsonl')
    src_sig = _file_sig(lib_p / 'sources.json')
    key = (norm(lib_p), idx_sig, src_sig)
    mem = _RANK_MEM_CACHE.get(key)
    if mem is not None:
        return mem
    sig_arr = np.array([idx_sig[0], idx_sig[1], src_sig[0], src_sig[1]], np.int64)
    cf = lib_p / 'rank_cache.npz'
    if cf.exists():
        try:
            with np.load(cf, allow_pickle=False) as z:
                if 'sig' in z.files and np.array_equal(z['sig'], sig_arr):
                    res = (z['ids'].tolist(), z['paths'].tolist(), z['npaths'].tolist(),
                           z['lms'].astype(np.float64), z['rats'].astype(np.float64), z['skins'].astype(np.float64))
                    _RANK_MEM_CACHE[key] = res
                    return res
        except (OSError, ValueError, KeyError):
            pass
    recs = load(lib)
    if not recs:
        empty = ([], [], [], np.zeros((0, 468, 3), np.float64), np.zeros((0, 8), np.float64), np.zeros((0, 3), np.float64))
        _RANK_MEM_CACHE[key] = empty
        return empty
    ids = [r['id'] for r in recs]
    paths = [r['path'] for r in recs]
    npaths = [norm(p) for p in paths]
    lms16 = np.stack([np.frombuffer(base64.b64decode(r['lm']), np.float16).reshape(468, 3) for r in recs])
    lms64 = lms16.astype(np.float64)
    rats = _face_ratios_batch(lms64)
    skins = np.array([r['skin_lab'] for r in recs], np.float64)
    try:
        import os
        tmp = cf.with_name(f'rank_cache.{os.getpid()}.tmp.npz')
        np.savez(tmp, sig=sig_arr, ids=np.array(ids, dtype=str), paths=np.array(paths, dtype=str),
                 npaths=np.array(npaths, dtype=str), lms=lms16, rats=rats.astype(np.float32),
                 skins=skins.astype(np.float32))
        os.replace(tmp, cf)
    except OSError:
        pass
    res = (ids, paths, npaths, lms64, rats, skins)
    _RANK_MEM_CACHE[key] = res
    return res


# lightness weight: moderated to 0.75 now that texproj.harmonize_base adapts the base's bare skin
# (ears, neck, temples) to the photo's genuine Lab tone, letting base selection prioritize bony facial
# similarity while still keeping bases within the same broad skin-tone family.
L_WEIGHT = 0.75
# photo skin L (photo_skin_lab, median of the bare skin) -> the base render's skin L (OpenCV Lab, 0-255). A fixed
# offset of 65 (two stock photos) fitted bright photos only. Linear through the ends of 16 test photos vs the
# library: darkest skin 62 (238282, 701961) -> base 70 (library 5th pct), palest 198 (116934015) -> 141 (95th).
# shortcut: photo exposure still shifts it (+-15); normalise by the photo's own white (sclera) if picks drift.
PHOTO_L_SLOPE, PHOTO_L_AT0 = 0.522, 37.6
# Landmark subsets for bony-structure weighted Procrustes (robust to smiles/open mouths and thick beards)
_NOSE_LM = (1, 2, 4, 5, 6, 19, 45, 48, 49, 64, 94, 98, 115, 131, 168, 195, 197, 220, 275, 278, 279, 294, 327, 344, 360, 440)
_LOWER_LM = (152, 148, 176, 149, 150, 136, 172, 377, 400, 378, 379, 365, 397, 17, 18, 200, 199, 175)


def _landmark_weights(lm):
    """(468,) float weights prioritizing bony facial identity (eyes, brows, nose) while keeping
    cheek/jaw contour weights intact when the mouth is closed (since FLAME's refine pass only adjusts
    eyes/lips, outer cheek/jaw proportion must come from the base); down-weights lips/jaw on smiles."""
    import shape
    eye_d = float(np.linalg.norm(lm[33, :2] - lm[263, :2])) + 1e-6
    lip_gap = float(np.linalg.norm(lm[13, :2] - lm[14, :2])) / eye_d
    smiling = lip_gap > 0.06
    w = np.ones(468, np.float64)
    w[list(set(list(shape.EYE_R) + list(shape.EYE_L) + list(shape.BROWS)))] = 1.5
    w[list(_NOSE_LM)] = 1.5
    if smiling:
        w[list(set(list(shape.LIPS) + list(_LOWER_LM)))] = 0.25
    else:
        w[list(shape.LIPS)] = 0.7
    return w, smiling


def face_ratios(lm):
    """8 pose-tolerant structural facial proportions (eye spacing, midface/lowerface length, jaw taper,
    nose width/bridge, eye aspect, brow height) for overall head-proportion matching."""
    eye_d = np.linalg.norm(lm[33, :2] - lm[263, :2]) + 1e-6
    face_w = np.linalg.norm(lm[234, :2] - lm[454, :2]) + 1e-6
    eye_mid = (lm[33, :2] + lm[263, :2]) / 2
    brow_mid = (lm[105, :2] + lm[334, :2]) / 2
    nose_tip, nose_bot, chin = lm[1, :2], lm[2, :2], lm[152, :2]
    jaw_w = np.linalg.norm(lm[172, :2] - lm[397, :2])
    nose_w = np.linalg.norm(lm[64, :2] - lm[294, :2])
    eye_h = np.linalg.norm(lm[159, :2] - lm[145, :2]) + np.linalg.norm(lm[386, :2] - lm[374, :2])
    eye_w = np.linalg.norm(lm[33, :2] - lm[133, :2]) + np.linalg.norm(lm[263, :2] - lm[362, :2]) + 1e-6
    ipd = np.linalg.norm(lm[[33, 133], :2].mean(0) - lm[[263, 362], :2].mean(0))
    return np.array([
        ipd / face_w,
        np.linalg.norm(nose_bot - eye_mid) / face_w,
        np.linalg.norm(chin - eye_mid) / face_w,
        jaw_w / face_w,
        nose_w / eye_d,
        eye_h / eye_w,
        np.linalg.norm(eye_mid - brow_mid) / eye_d,
        np.linalg.norm(nose_tip - eye_mid) / eye_d,
    ], dtype=np.float64)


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
# sticks out of its mesh neighbours (head-centred radius). Lowered to 5.5 mm to also avoid 136765 (6.09 mm horn).
HORN_MM = 5.5
HORN_FILE = 'forehead_horn.json'
HORN_PENALTY = 0.15  # x the median shape error: a flagged base drops behind near-equal ones, a far better one stays
EYE_METRICS_FILE = 'eye_metrics.json'
_R_EYE_LOOP = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_L_EYE_LOOP = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)


def _lm_eye_ap(lm):
    """Mean eye aperture (eye_h / eye_w) across right and left eyes from 468 MediaPipe landmarks."""
    rw = np.linalg.norm(lm[133, :2] - lm[33, :2]) + 1e-6
    rh = np.linalg.norm(lm[159, :2] - lm[145, :2])
    lw = np.linalg.norm(lm[263, :2] - lm[362, :2]) + 1e-6
    lh = np.linalg.norm(lm[386, :2] - lm[374, :2])
    return float(0.5 * (rh / rw + lh / lw))


def eye_metrics(face_dir):
    """Rendered [eye_ap, sclera_frac, sclera_ipd2_pct] with real eyeballs (unlike empty-socket index.jsonl
    renders) so glaring bug-eyed bases with massive exposed white sclera around a small iris (e.g. 112794:
    sclera_frac=0.280, sclera/ipd^2=3.69%) are cleanly separated from calm natural eyes (e.g. 128106:
    0.058 / 0.58%, 132270: 0.217 / 3.19%). Returns [0.0, 0.0, 0.0] on failure."""
    import landmarks
    import portrait
    try:
        rgb = portrait.as_photo(str(face_dir), size=224)
        lm = landmarks.detect(rgb)
        ap = _lm_eye_ap(lm)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        ipd = float(np.linalg.norm(lm[[33, 133], :2].mean(0) - lm[[263, 362], :2].mean(0))) + 1e-6
        m = np.zeros(rgb.shape[:2], np.uint8)
        for loop in (_R_EYE_LOOP, _L_EYE_LOOP):
            cv2.fillPoly(m, [np.round(lm[list(loop), :2]).astype(np.int32)], 1)
        eye_px = int(m.sum())
        if eye_px < 10:
            return [round(ap, 4), 0.0, 0.0]
        scl = (m > 0) & (hsv[..., 2] > 140) & (hsv[..., 1] < 70)
        scl_frac = float(scl.sum()) / eye_px
        scl_ipd2 = float(scl.sum()) / (ipd * ipd) * 100.0
        return [round(ap, 4), round(scl_frac, 4), round(scl_ipd2, 3)]
    except Exception:  # noqa: BLE001
        return [0.0, 0.0, 0.0]


def _eye_metrics(lib, paths):
    """{norm path: [ap, scl_frac, scl_ipd2]} for front-runner paths, cached in <lib>/eye_metrics.json."""
    f = Path(lib) / EYE_METRICS_FILE
    try:
        cache = json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        cache = {}
    new = {norm(p): eye_metrics(p) for p in paths if norm(p) not in cache}
    if new:
        cache.update(new)
        tmp = f.with_suffix('.tmp')
        tmp.write_text(json.dumps(cache))
        tmp.replace(f)
    return {norm(p): cache[norm(p)] for p in paths}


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
    import beard
    import donorstyle
    import landmarks
    lm = landmarks.detect(photo_rgb)
    lab = photo_skin_lab(photo_rgb, lm)
    ok = None
    if template_only:
        import hairmatch
        ok = hairmatch.template_paths(lib)
    all_ids, all_paths, all_npaths, all_lms, all_rats, all_skins = _rank_arrays(lib)
    keep_idx = [i for i, (bid, np_) in enumerate(zip(all_ids, all_npaths))
                if bid not in exclude and (ok is None or np_ in ok)]
    if not keep_idx:
        return []
    recs = [{'id': all_ids[i], 'path': all_paths[i]} for i in keep_idx]
    ki = np.array(keep_idx, np.int64)
    # Vectorized bony-structure weighted Procrustes (robust to open mouths / smiles)
    w, smiling = _landmark_weights(lm)
    wn = w / w.sum()
    pb = lm * np.array([1.0, -1.0, -0.5])
    pb = pb - (pb * wn[:, None]).sum(0)
    pb /= np.sqrt(((pb ** 2).sum(1) * wn).sum()) + 1e-12

    base_lms = all_lms[ki]
    pa = base_lms * np.array([1.0, -1.0, -0.5])
    pa = pa - (pa * wn[None, :, None]).sum(1, keepdims=True)
    pa /= np.sqrt(((pa ** 2).sum(2) * wn[None, :]).sum(1))[:, None, None] + 1e-12

    H = np.einsum('ki,nkj->nij', pb * wn[:, None], pa)
    u, _, vt = np.linalg.svd(H)
    S = np.ones((len(recs), 3), np.float64)
    S[:, 2] = np.sign(np.linalg.det(u @ vt))
    R = np.einsum('nij,nj,njk->nik', u, S, vt)
    pa_rot = np.einsum('nki,nji->nkj', pa, R)
    shapes = np.sqrt((((pa_rot - pb[None]) ** 2).sum(2) * wn[None, :]).sum(1))

    # Structural facial ratios (down-weight chin length when smiling)
    p_rat = face_ratios(lm)
    r_w = np.array([1.0, 1.0, 0.25 if smiling else 1.0, 0.8, 1.0, 0.8, 0.8, 1.0])
    base_rats = all_rats[ki]
    rat_errs = np.sqrt((((base_rats - p_rat) ** 2) * r_w).sum(1) / r_w.sum())

    # Non-linear skin distance: gentle inside harmonize_base's comfort zone (<=10 dE), firmer outside
    want_lab = np.array(lab, np.float64)
    want_lab[0] = PHOTO_L_SLOPE * want_lab[0] + PHOTO_L_AT0
    base_skins = all_skins[ki]
    d_lab = base_skins - want_lab
    skins = np.sqrt((L_WEIGHT * d_lab[:, 0]) ** 2 + d_lab[:, 1] ** 2 + d_lab[:, 2] ** 2) / 100.0
    sw_scale = skin_weight / 0.25 if skin_weight > 0 else 0.0
    skin_pen = sw_scale * (0.12 * skins + 0.15 * np.maximum(0.0, skins - 0.10))

    # Penalise long-bearded Konami base meshes for all photos (their chin/jaw geometry is sculpted bulky underneath
    # the long 3D beard and distorts the chin even on bearded targets, while 3D beards are grafted separately via
    # beard3d). Also prefer clean-shaven bases over 'full' bearded bases when the photo itself is clean-shaven.
    beard_pen = np.zeros(len(recs), np.float64)
    try:
        styles = donorstyle.load(lib)
        bcats = [styles.get(norm(r['path']), {}).get('beard', 'none') for r in recs]
        is_long = np.array([c == 'long' for c in bcats])
        beard_pen += 0.005 * is_long
        _, st, *_ = beard.photo_beard(photo_rgb, lm)
        if st['chin'] < 0.22 and st['jaw'] < 0.22:
            is_full = np.array([c == 'full' for c in bcats])
            beard_pen += 0.004 * is_full
    except Exception:  # noqa: BLE001 (optional refinement)
        pass

    totals = shapes + 0.12 * rat_errs + skin_pen + beard_pen
    order = np.argsort(totals)
    worst = float(np.median(shapes)) if len(shapes) else 1.0  # median shape error -> score 50
    # forehead horns & rendered eye-aperture / bug-eyed sclera check, measured for front runners only (cached):
    # penalizes staring bases with massive exposed white sclera around the iris (e.g. 112794: sclera_frac=0.280,
    # sclera/ipd^2=3.69% -> drops cleanly behind calm 128106: 0.058 / 0.58%) while preserving natural large-eyed
    # bases (e.g. 238282's 132270: 0.217) and strong bony matches (e.g. Julian's 101455).
    head_idx = order[:max(3 * top, 30)]
    horns = _horns(lib, [recs[i]['path'] for i in head_idx])
    eye_idx = head_idx[:max(2 * top, 15)]
    eye_m = _eye_metrics(lib, [recs[i]['path'] for i in eye_idx])
    photo_ap = _lm_eye_ap(lm)

    def _eye_pen(path):
        m = eye_m.get(norm(path))
        if not m or m[0] <= 0.05:
            return 0.0
        b_ap, _scl_frac, scl_ipd2 = m
        # Penalize ONLY staring bases that are BOTH much wider than the photo (+0.035) AND show glaring
        # white sclera (sclera/ipd^2 > 3.05%), capped at 0.0038 so far-better bony matches never get overruled!
        stare_gate = min(1.0, max(0.0, (scl_ipd2 - 3.05) / 0.25))
        stare_pen = min(0.095 * max(0.0, b_ap - photo_ap - 0.035) * stare_gate, 0.0038)
        squint_pen = 0.015 * max(0.0, photo_ap - b_ap - 0.045)
        return stare_pen + squint_pen

    head = sorted(
        ((float(totals[i])
          + HORN_PENALTY * worst * (horns[norm(recs[i]['path'])] > HORN_MM)
          + _eye_pen(recs[i]['path']),
          float(shapes[i]), float(skins[i]), recs[i]) for i in head_idx),
        key=lambda t: t[0],
    )
    tail = [(float(totals[i]), float(shapes[i]), float(skins[i]), recs[i]) for i in order[len(head_idx):top]]
    rows = head + tail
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
