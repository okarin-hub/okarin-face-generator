"""Rakit rambut (hair assembly): one hair from the cards of several faces built for the same player ID, each head
region (cap = top + fringe, sides, back) from the Konami donor whose render matches the photo best there, for styles
the library lacks (a blunt-fringe mullet).

Safe foundation (stage 2):
- each extra donor's card textures get names no donor uses (`rakit2_`, `rakit3_` ...), so they never land on the
  base's own files. The prototype renamed only `hair_parts*`; a donor with its own `hair2_parts` / `hair3_parts` then
  pointed at files the face did not have, and its cards showed grey in game (Betinho 30908). The app's renderer skips
  missing textures, so it never showed.
- every texture the result's models point at is checked (`missing_textures`), and merge raises if one would not load.
- the extra donors' strand colour is moved onto the base's (alpha-weighted LAB mean / spread).
Seams (stage 3): each donor keeps its hair triangles in the regions it owns, borders moved out by an overlap band, so
cards are cut at the seams; scalp cells the region's owner had hair on but nothing kept covers get the dropped
triangles there back.

Card modification (stage 4, shape_to_photo): blunt bangs cut, hair height, tail length to the photo, each step kept
only when the rendered silhouette holds.

In the app: fit.finish_hair_best (AI Hybrid 3D, "Kualitas tinggi").

usage: python rakit.py <out root> <player id> <photo> <candidate face root (glob)> ...   (pick per region, merge, shape)
       python rakit.py - <player id> <photo> <one face root>                            (shape that face in place)
       face roots as fit.py writes them: <root>/<id>/#Win/face.fpk and <root>/prehair_<id>.pkl"""
import pickle
import re
import shutil
import struct
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import fpk
import ftex
import hair
from fmdl import Fmdl, append_meshes, plain_hair_material

PREFIX = 'rakit{}_'   # no texture of the 12,956 Garuda donor faces starts with 'rakit': never clashes with a donor
FACE_FOLDER = re.compile(r'/face/real/?(\d+)/', re.IGNORECASE)
FRAGMENT = 0.25   # a card cut to less than this share of its triangles is dropped whole


def texture_files(fm):
    """(file, folder) of every texture an FMDL points at."""
    return [(fm.strings[a], fm.strings[b]) for a, b in (struct.unpack('<HH', r) for r in fm.s0.get(6, []))]


def hair_key(face_dir):
    """What a donor's hair is, without the player ID its texture folders carry: the hair model's meshes (points, UVs,
    triangles, material, texture names) and the bytes of its hair textures. Library twins share it (1741, 134848 and
    139987: one mullet, built three times with the same score). A face that cannot be read is its own key."""
    import hashlib
    face_dir = Path(face_dir)
    h = hashlib.md5()
    try:
        fm = Fmdl(fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
        for m in fm.meshes:
            for a in (fm.positions(m), fm.uvs(m), fm.faces(m)):
                h.update(np.asarray(a, np.float64).tobytes())
            h.update(repr((m['material'], sorted(m['textures'].items()))).encode())
        for t in sorted((face_dir / 'sourceimages' / '#windx11').glob('hair*.ftex')):
            h.update(t.name.encode() + t.read_bytes())
    except Exception:  # noqa: BLE001 (unreadable: never a twin)
        return str(face_dir)
    return h.hexdigest()


def missing_textures(face_dir, pid):
    """Textures the face's models point at that would not load in game: in a player's sourceimages folder but not
    this player's (built for another ID), or in this player's folder but absent from <face_dir>/sourceimages.
    Shared folders (character/common) are not the face's own and are not checked."""
    face_dir = Path(face_dir)
    texdir = face_dir / 'sourceimages' / '#windx11'
    bad = []
    for name, data in fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes()).items():
        if not name.endswith('.fmdl'):
            continue
        for fname, folder in texture_files(Fmdl(data)):
            m = FACE_FOLDER.search(folder)
            if m and (m.group(1) != str(pid) or not (texdir / (Path(fname).stem + '.ftex')).exists()):
                bad.append(f'{name}: {folder}{fname}')
    return sorted(set(bad))


def head_regions(P, mode='mullet'):
    """From the head's landmarks P (metres): region(points, favour) -> 0 cap (top + fringe), 1 sides, 2 back and low.
    - `mode='mullet'` (default): cap above `ear_y + 5.5 cm` + fringe; sides; back > 110 deg or tails < `ear_y - 5 cm`
      beside/behind neck (proven in game on Hansamu 30916 & Hanif 30920).
    - `mode='twoblock'`: cap reaches lower (`ear_y + 2.5 cm`) so the full top + comma/curtain/textured fringe stays
      intact over the temples while lower sides & nape come cleanly from a taper/fade donor!
    `favour`: regions the asking donor owns (borders shift outward by overlap band so seams overlap without gaps)."""
    ear_y, ear_z = float(np.nanmean(P[[234, 454], 1])), float(np.nanmean(P[[234, 454], 2]))
    brow = float(np.nanmean(P[[105, 334], 1]))
    cx = float(0.5 * (P[105, 0] + P[334, 0]))
    half = 0.5 * abs(float(P[70, 0] - P[300, 0])) * (1.42 if mode == 'twoblock' else 1.3)
    centre = np.array([float(np.nanmean(P[[234, 454], 0])), ear_y, ear_z - 0.02])
    base_cap = 0.028 if mode == 'twoblock' else 0.055
    cap_ov = 0.018 if mode == 'twoblock' else 0.025

    def angles(p):
        d = p - centre
        return np.degrees(np.arctan2(d[:, 0], d[:, 2])), np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])))

    def region(p, favour=()):
        cap_line = ear_y + base_cap - (cap_ov if 0 in favour else 0.0)
        az_lim, low_line = (100, ear_y - 0.03) if 2 in favour else (110, ear_y - 0.05)
        fringe = (p[:, 2] > ear_z + (0.015 if mode == 'twoblock' else 0.03)) & (p[:, 1] > brow - 0.02) & (np.abs(p[:, 0] - cx) < half)
        az = angles(p)[0]
        if mode == 'twoblock':
            # Two-block: 0 = full top + fringe/curtain cap; 1 = lower sides + clean nape fade
            return np.where((p[:, 1] > cap_line) | fringe, 0, 1)
        return np.where((p[:, 1] > cap_line) | fringe, 0,
                        np.where((np.abs(az) > az_lim) | ((p[:, 1] < low_line) & (np.abs(az) > 75)), 2, 1))

    def cell(p):
        az, el = angles(p)
        return (np.clip((az + 180) // 5, 0, 71) * 36 + np.clip((el + 90) // 5, 0, 35)).astype(np.int64)
    return region, cell


def hair_triangles(fm):
    """{mesh index: (live triangle mask, triangle centres, card id per triangle)} for every fox_hair mesh of fm."""
    out = {}
    for m in fm.meshes:
        if m['material'].startswith('fox_hair'):
            p, f = np.array(fm.positions(m), float), np.array(fm.faces(m), np.int64)
            out[m['index']] = (~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2])), p[f].mean(1), hair.card_ids(f, len(p)))
    return out


def choose_triangles(tris, owners, region, cell, n_cells=72 * 36):
    """tris[d]: donor d's hair_triangles; owners[r]: the donor of region r. Each donor keeps its triangles in the
    regions it owns (borders moved out by the overlap band), so cards are cut at the seams: Konami cards are rooted
    high and hang, and whole cards brought a second and third layer over the crown (hansamu: a spike on top). Then
    scalp cells whose region's owner had hair there but which nothing kept covers get the dropped triangles there
    back, the owner's first. A card cut to under FRAGMENT of itself is dropped whole: the tip of a lock whose top went
    to another donor floated on the cheek in game (hansamu 30916).
    -> ({mesh: keep mask} per donor, cells filled, cells still bare)."""
    owned = [{r for r, o in enumerate(owners) if o == d} for d in range(len(tris))]
    keep, usable = [], []   # usable: triangles of cards not cut to a fragment, the only ones the fill may bring back
    for d, t in enumerate(tris):
        keep.append({})
        usable.append({})
        for mi, (live, c, cid) in t.items():
            k = live & np.isin(region(c, owned[d]), sorted(owned[d]))
            n = cid.max() + 1
            share = np.bincount(cid, weights=k, minlength=n) / np.maximum(np.bincount(cid, weights=live, minlength=n), 1)
            usable[d][mi] = live & (share[cid] >= FRAGMENT)
            keep[d][mi] = k & usable[d][mi]
    cells = [{mi: cell(c) for mi, (_, c, _) in t.items()} for t in tris]
    votes = np.zeros((n_cells, 3), int)
    had = np.zeros((len(tris), n_cells), bool)
    for d, t in enumerate(tris):
        for mi, (live, c, _) in t.items():
            np.add.at(votes, (cells[d][mi][live], region(c[live])), 1)
            had[d, cells[d][mi][usable[d][mi]]] = True
    cell_owner = np.asarray(owners)[votes.argmax(1)]

    def bare():
        cov = np.zeros(n_cells, bool)
        for d, k in enumerate(keep):
            for mi, m in k.items():
                cov[cells[d][mi][m]] = True
        return ~cov & had[cell_owner, np.arange(n_cells)]
    holes = bare()
    n0 = int(holes.sum())
    for first in (True, False):
        for d, t in enumerate(tris):
            for mi in t:
                add = usable[d][mi] & holes[cells[d][mi]]
                keep[d][mi] |= add & (cell_owner[cells[d][mi]] == d) if first else add
            holes = bare()
    return keep, n0 - int(holes.sum()), int(holes.sum())


def tuck_cut_ends(fm, keep, skull, reach=0.02, depth=0.9):
    """Cards cut at a seam (part kept, part dropped): the kept part's vertices near the cut lowered toward the nearest
    skull point, by depth at the cut, fading over reach m along the card, so the cut end dives under the hair beside
    it instead of standing off the head as a hard edge (Hanif on a pulled-back cap: the side donor's long locks, cut
    at the cap line, showed their tops as black wedges at the temples). -> vertices moved."""
    import hairgen
    moved = 0
    for mi, mask in keep.items():
        m = fm.meshes[mi]
        f = np.array(fm.faces(m), np.int64)
        cut = ~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2])) & ~mask
        if not cut.any() or not mask.any():
            continue
        p = np.array(fm.positions(m), float)
        cid = hair.card_ids(f, len(p))
        for c in np.intersect1d(cid[mask], cid[cut]):
            kept_v = np.unique(f[mask & (cid == c)])
            edge = np.intersect1d(kept_v, np.unique(f[cut & (cid == c)]))
            if not len(edge):
                continue
            d = np.linalg.norm(p[kept_v, None] - p[None, edge], axis=2).min(1)
            w = np.clip(1.0 - d / reach, 0.0, 1.0) * depth
            q = skull[hairgen._nearest(p[kept_v], skull)]
            p[kept_v] += (q - p[kept_v]) * w[:, None]
            moved += int((w > 0).sum())
        fm.set_positions(m, [tuple(v) for v in p])
    return moved


def _beard_triangles(fm):
    """{mesh index: all True} for the 3D beard / moustache meshes of a hair model: those on a beard texture (the
    grafted beard_* atlases). Not hair.beard_faces: by nearness to the skin below the ears it also takes a fade
    donor's short side hair (Julian: 147442's whole side went)."""
    return {m['index']: np.ones(len(fm.faces(m)), bool) for m in fm.meshes
            if m['material'].startswith('fox_hair') and 'beard' in m['textures'].get('Base_Tex_SRGB', '').lower()}


def keep_triangles(fm, keep):
    """Collapse the hair triangles of fm not in keep ({mesh: mask}); -> ids of the hair meshes with triangles left.
    Face counts stay (dropped triangles become degenerate)."""
    ids = []
    for mi, mask in keep.items():
        m = fm.meshes[mi]
        f = np.array(fm.faces(m), np.int64)
        f[~mask] = f[~mask][:, :1]
        fm.set_faces(m, f)
        if mask.any():
            ids.append(mi)
    return ids


def _lab_stats(im):
    """Alpha-weighted LAB mean and spread of a strand texture's opaque texels."""
    a = np.asarray(im.convert('RGBA'))
    on = a[..., 3] > 128
    lab = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)[on]
    return (lab.mean(0), lab.std(0) + 1e-3) if len(lab) > 500 else None


def match_colour(im, ref):
    """im's strand colour moved onto ref's (LAB mean, lightness spread), alpha untouched. -> RGBA image."""
    s, r = _lab_stats(im), _lab_stats(ref)
    a = np.asarray(im.convert('RGBA')).copy()
    if s is None or r is None:
        return Image.fromarray(a)
    lab = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = (lab - s[0]) * np.array([r[1][0] / s[1][0], 1.0, 1.0]) + r[0]
    a[..., :3] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return Image.fromarray(a)


def merge(faces, dst, P, owners=(0, 1, 1), mode='mullet'):
    """faces[0]'s face (its skin, head shells, scalp paint) with the hair cards of every face (folders <root>/<player
    id>, all built for that ID): owners[r] is the face of region r (cap, sides, back and low), the seams from
    choose_triangles, the regions from the head's landmarks P (`mode='mullet'` or `'twoblock'`). Transfer-material
    cards are drawn with the plain strand material, so none takes its colour from a face texture painted for another
    donor. dst: the face folder written. Raises if any texture of the result would not load. -> summary dict."""
    faces, dst = [Path(f) for f in faces], Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(faces[0], dst)
    region, cell = head_regions(P, mode=mode)
    fa = dst / '#Win' / 'face.fpk'
    raw = fa.read_bytes()
    fms = [Fmdl(fpk.files(raw)['hair_high.fmdl'])]
    fms += [Fmdl(fpk.files((f / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl']) for f in faces[1:]]
    keep, filled, bare = choose_triangles([hair_triangles(fm) for fm in fms], list(owners), region, cell)
    skull = np.vstack([np.array(o.positions(m)) for o in (Fmdl(fpk.files(raw)['face_high.fmdl']), fms[0])
                       for m in o.meshes if m['material'].startswith('fox_skin_mat')])
    # a 3D beard is the face's, not the hair's: the base's whole and as built, every other donor's dropped (Julian:
    # the base's beard sat in the sides region, so the sides donor's copy came in, re-materialled and recoloured)
    beards = [_beard_triangles(fm) for fm in fms]
    for d, (k, b) in enumerate(zip(keep, beards)):
        for mi, bm in b.items():
            f = np.array(fms[d].faces(fms[d].meshes[mi]), np.int64)
            k[mi] = (k[mi] | (bm & ~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2])))) if d == 0 else (k[mi] & ~bm)
    tucked = sum(tuck_cut_ends(fm, k, skull) for fm, k in zip(fms, keep))
    ids = [keep_triangles(fm, k) for fm, k in zip(fms, keep)]
    plain = []
    for fm, i, b in zip(fms, ids, beards):
        tr = [m['index'] for m in fm.meshes if m['index'] in i and 'transfer' in m['material'] and not b.get(m['index'], np.zeros(1, bool)).all()]
        plain.append(Fmdl(plain_hair_material(bytes(fm.data), tr)) if tr else fm)
    data = bytes(plain[0].data)
    si = [f / 'sourceimages' / '#windx11' for f in faces]
    si_d = dst / 'sourceimages' / '#windx11'
    ref = next((ftex.to_image((si[0] / (Path(m['textures']['Base_Tex_SRGB']).stem + '.ftex')).read_bytes())
                for m in plain[0].meshes if m['index'] in ids[0] and m['textures'].get('Base_Tex_SRGB')), None)
    renamed = {}
    for d in range(1, len(faces)):
        if not ids[d]:
            continue
        fm = plain[d]
        used = {n for m in fm.meshes if m['index'] in ids[d] for n in m['textures'].values()}
        # every texture of the kept cards in the player's own folder gets a new name; face_* stay the base's (same ID)
        rename = {n: PREFIX.format(d + 1) + n for n, folder in texture_files(fm)
                  if n in used and FACE_FOLDER.search(folder) and not n.startswith('face_')}
        data = append_meshes(data, bytes(fm.data), ids[d], rename)
        base_tex = {m['textures'].get('Base_Tex_SRGB') for m in fm.meshes if m['index'] in ids[d]}
        for old, new in rename.items():
            src = si[d] / (Path(old).stem + '.ftex')
            if not src.exists():
                continue   # reported by missing_textures below
            out = si_d / (Path(new).stem + '.ftex')
            if old in base_tex and ref is not None:
                raw_t = src.read_bytes()
                out.write_bytes(ftex.write_like(raw_t, match_colour(ftex.to_image(raw_t), ref), convert=True))
            else:
                shutil.copy(src, out)
        renamed.update({new: (d, old) for old, new in rename.items()})
    from make_test import retarget
    out_fm = Fmdl(data)
    retarget(out_fm, dst.name)
    fa.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(out_fm.data)}))
    # only what the assembly broke: a gap the first face already has (base 174692's eye_srm) is there without it too
    bad = sorted(set(missing_textures(dst, dst.name)) - set(missing_textures(faces[0], dst.name)))
    if bad:
        raise RuntimeError('rakit: textures that would not load in game:\n  ' + '\n  '.join(bad))
    return {'faces': [str(f) for f in faces], 'triangles': [int(sum(m.sum() for m in k.values())) for k in keep],
            'filled_cells': filled, 'bare_cells': bare, 'tucked_vertices': tucked, 'renamed': renamed}   # renamed: {new name: (face index, old)}


def _canon_hair(rgb, lm=None):
    """Hair mask of a front image (photo or render) in the canonical frame; lm: its landmarks if already read."""
    import hairmatch
    import landmarks
    lm = landmarks.detect(rgb) if lm is None else lm
    return _canon(hairmatch.segment_hair(rgb), hairmatch.to_canonical(lm)) > 0.5


def _build_one(job):
    """One high-quality hair candidate built in a pool process (build_candidates): the saved state with the
    candidate's pick laid in, then fit.finish_hair(..., fast_cand=True) into its own folder. -> the candidate's id."""
    state, pid, over, hair_dir, lib, tex_opts, tex_edit, out, player_id, sliders = job
    import fit
    with open(state, 'rb') as f:   # our own file: build_candidates wrote it a moment ago
        st = pickle.load(f)
    st.update(over)
    fit.finish_hair(st, hair_dir, lib, tex_opts, tex_edit, out, player_id, sliders=sliders,
                    crown=False, fast_cand=True)
    return pid


def _pool_init(threads):
    import os
    os.environ['OMP_NUM_THREADS'] = str(threads)
    try:
        import cv2
        cv2.setNumThreads(threads)
    except Exception:  # noqa: BLE001
        pass
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    except Exception:  # noqa: BLE001
        pass


def build_candidates(st, pids, lib_map, lib, tex_opts, tex_edit, tmp, player_id, sliders=None, b=None, field=None):
    """Build the high-quality hair candidates `pids` concurrently into `tmp/<pid>/<player_id>` using a zero-spawn
    ThreadPoolExecutor (all heavy work — NumPy/SciPy/OpenCV/raster/TFLite — releases the GIL; sharing `b`, `field`,
    `synth_nrm`, and TFLite models in RAM eliminates Windows Python process-spawn & model-reload overhead completely!).
    Falls back to sequential on any thread error. Yields `(pid, face_folder)` as each build completes."""
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import fit
    import hairsculpt
    tmp = Path(tmp)
    over = {}
    for pid in pids:
        p = hairsculpt.pick_for(st.get('optb_pick'), pid, lib_map)
        over[pid] = {'optb_pick': p, 'optb_force': str(pid)} if p is not None else {}
    # Preload shared read-only base & deformation field ONCE so every worker thread skips base.load & RBF rebuild!
    if b is None and st.get('base_dir'):
        import base as _base
        b = _base.load(st['base_dir'])
    if field is None and isinstance(st.get('fit'), dict) and isinstance(st['fit'].get('cache'), dict) and 'P' in st['fit']['cache']:
        import shape as _shape
        field, _ = _shape.build_field(st['fit']['cache'], st.get('sliders'))
    done = set()
    cpus = int(os.environ.get('OKARIN_WORKER_THREADS', '0').strip() or 0) or os.cpu_count() or 2   # batch: 2 workers share
    workers = min(4, len(pids), max(1, cpus // 2))

    def _run_thread(pid):
        st_c = {**st, **over[pid]}
        st_c['fit'] = {**st['fit'], 'cache': dict(st['fit']['cache'])}
        fit.finish_hair(st_c, str(lib_map[pid]), lib, tex_opts, tex_edit, tmp / pid, player_id,
                        b=b, field=field, sliders=sliders, crown=False, fast_cand=True)
        return pid

    if workers > 1:
        prev_cv_t = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run_thread, pid): pid for pid in pids}
                for fu in as_completed(futs):
                    pid = futs[fu]
                    try:
                        fu.result()
                    except Exception as e:  # noqa: BLE001 (built again below, sequentially)
                        print(f'high quality hair: {pid} in thread failed ({e}), building it here', flush=True)
                        continue
                    done.add(pid)
                    yield pid, tmp / pid / player_id
        except Exception as e:  # noqa: BLE001
            print(f'high quality hair: threaded builds unavailable ({e}), one by one', flush=True)
        finally:
            cv2.setNumThreads(prev_cv_t)
    for pid in [p for p in pids if p not in done]:
        st_c = {**st, **over[pid]}
        st_c['fit'] = {**st['fit'], 'cache': dict(st['fit']['cache'])}
        fit.finish_hair(st_c, str(lib_map[pid]), lib, tex_opts, tex_edit, tmp / pid, player_id, b=b, field=field,
                        sliders=sliders, crown=False, fast_cand=True)
        yield pid, tmp / pid / player_id


def render_from(face, ph, parts=None):
    """The face (folder) rendered through a side or back photo's camera: ph {'rgb', 'M'}, M the 2x4 affine model ->
    pixel map fit.solve searched for that photo. -> RGB uint8 at the photo's size, pixel-aligned with it, light
    backdrop (as portrait.as_photo)."""
    import portrait
    parts = portrait.load_scene(str(face)) if parts is None else parts
    M = np.asarray(ph['M'], float)
    h, w = ph['rgb'].shape[:2]
    s = float(np.linalg.norm(M[0, :3]))
    ez = np.cross(M[0, :3], -M[1, :3])
    ez /= np.linalg.norm(ez)   # toward the camera: (u, -v, ez) is right-handed, so the renderer's culling holds

    def cam(v):
        V = np.c_[v, np.ones(len(v))]
        return np.c_[V @ M[0], -(V @ M[1]), s * (v @ ez)]
    size = max(h, w)
    img, _ = portrait.render([dict(p, v=cam(p['v'])) for p in parts], np.eye(3), size=size,
                             frame=(np.array([size / 2, 0.0]), 1.0))
    img = img[:h, :w]
    a = img[..., 3:]
    rgb = np.where(a > 1e-4, img[..., :3] / np.maximum(a, 1e-4), 0.0) * a + (235 / 255) * (1 - a)
    return np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)


def _dense_hair_from(ph, P, z0, z1):
    """Height (m, from the ear points) where dense hair starts on the side of the head in a side photo, sampled
    through its camera on a band of depths ear_z + z0 .. z1; None when no dense hair is found."""
    import hairmatch
    M = np.asarray(ph['M'], float)
    ear_y, ear_z = float(np.nanmean(P[[234, 454], 1])), float(np.nanmin(P[[234, 454], 2]))
    ez = np.cross(M[0, :3], -M[1, :3])
    x = float(0.5 * (P[234, 0] + P[454, 0])) + max(float(0.5 * abs(P[234, 0] - P[454, 0])), 0.068) * np.sign(ez[0])
    hair = hairmatch.segment_hair(ph['rgb']) > 0.5
    h, w = hair.shape
    ys = ear_y + np.arange(-0.04, 0.10, 0.004)
    zs = np.linspace(ear_z + z0, ear_z + z1, 10)
    prof = []
    for y in ys:
        q = np.c_[np.full(len(zs), x), np.full(len(zs), y), zs, np.ones(len(zs))] @ M.T
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        prof.append(float(hair[q[ok, 1].astype(int), q[ok, 0].astype(int)].mean()) if ok.any() else 0.0)
    prof = np.array(prof)
    start = next((i for i in range(len(prof)) if (prof[i:i + 3] >= 0.6).all() and i + 3 <= len(prof)), None)
    return None if start is None else float(ys[start] - ear_y)


def fade_from_sides(side_photos, P):
    """Barber fade level from side photos (cameras from fit.solve), as the hair_fade override (texproj): where dense
    hair starts above the ear (the band over the pinna, which hides the lower part) and behind it. Behind the ear
    the hair reaching 25 mm below the ear points or lower: no fade, keep the front photo's reading (0); over the ear
    from 50 mm up: high (4); else mid (3) when nothing grows below the ear points behind it, low (2) otherwise.
    Read on Betinho (behind -40 mm: 0), Matheus (over 38, behind -6: low), Julian (over 54-66, behind 0-16: high).
    -> (override, readings in mm)"""
    over = [v for v in (_dense_hair_from(ph, P, -0.055, -0.010) for ph in side_photos) if v is not None]
    behind = [v for v in (_dense_hair_from(ph, P, -0.10, -0.07) for ph in side_photos) if v is not None]
    if not over or not behind:
        return 0, None
    a, b = float(np.median(over)), float(np.median(behind))
    lvl = 0 if b <= -0.025 else 4 if a >= 0.050 else 3 if b >= 0.0 else 2
    return lvl, {'over_ear_mm': round(a * 1000), 'behind_ear_mm': round(b * 1000)}


def view_scores(face, photos, parts=None):
    """Hair-mask IoU of each side / back photo vs the face rendered through that photo's camera (render_from):
    what the front silhouette cannot see (sides over the ears, temples, tails, the back). -> list of floats."""
    import hairmatch
    out = []
    for ph in photos:
        hp = hairmatch.segment_hair(ph['rgb']) > 0.5
        hr = hairmatch.segment_hair(render_from(face, ph, parts)) > 0.5
        out.append(float((hp & hr).sum() / max((hp | hr).sum(), 1)))
    return out


def zone_scores(photo_hair, render_hair):
    """Hair-mask IoU of photo vs render in the canonical frame, per zone seen from the front: cap (above the brows),
    sides (temples and beside the ears), neck (beside the neck, where mullet tails show); None where neither has
    hair. 'all' = the whole mask."""
    import hairmatch
    G, cx, brow = hairmatch.EYE_GAP * 4, hairmatch.EYE_MID[0] * 4, hairmatch.BROW_Y * 4
    yy, xx = np.mgrid[0:photo_hair.shape[0], 0:photo_hair.shape[1]]
    dx = np.abs(xx - cx)
    zones = {'cap': (yy < brow - 0.05 * G) & (dx < 1.6 * G),
             'sides': (yy >= brow - 0.6 * G) & (yy < brow + 1.6 * G) & (dx > 1.0 * G),
             'neck': (yy >= brow + 1.6 * G) & (dx > 0.6 * G)}
    out = {k: float((photo_hair & render_hair & z).sum() / ((photo_hair | render_hair) & z).sum())
           if ((photo_hair | render_hair) & z).sum() > 50 else None for k, z in zones.items()}
    out['all'] = float((photo_hair & render_hair).sum() / max((photo_hair | render_hair).sum(), 1))
    return out


def judge_features(rgb, lm=None):
    """Multi-signal visual features of a front portrait or PES render in the canonical 4x frame:
    - `hm`, `fm`: binary hair & face-skin masks (512 x 384)
    - `z_fh`: upper bare-forehead zone strictly above the eyebrows
    - `dino_s`: L2-normalized DINOv2-Small embedding of a color/lighting-invariant upper-head crop
      (CLAHE-standardized grayscale hair + uniform neutral forehead skin, cut below the brows so face
      identity, beard, clothes, and hair dye color never bias hair structure & parting comparison)."""
    import hairmatch
    import landmarks
    import peshair
    if lm is None:
        lm = landmarks.detect(rgb)
    h_prob, f_prob = peshair._segment_hair_and_face(rgb)
    A4 = hairmatch.to_canonical(lm) * K4
    w4, h4 = hairmatch.W * K4, hairmatch.H * K4
    hm_f = cv2.warpAffine(h_prob.astype(np.float32), A4, (w4, h4), flags=cv2.INTER_LINEAR)
    fm_f = cv2.warpAffine(f_prob.astype(np.float32), A4, (w4, h4), flags=cv2.INTER_LINEAR)
    hm = hm_f > 0.5
    fm = fm_f > 0.5
    G, cx, brow = hairmatch.EYE_GAP * K4, hairmatch.EYE_MID[0] * K4, hairmatch.BROW_Y * K4
    yy, xx = np.mgrid[0:h4, 0:w4]
    z_fh = (yy < brow - 0.04 * G) & (yy > brow - 1.05 * G) & (np.abs(xx - cx) < 1.15 * G)

    # Color & lighting-invariant upper-head structure crop for DINOv2 (224x224)
    rgb4 = cv2.warpAffine(rgb, A4, (w4, h4), flags=cv2.INTER_AREA, borderValue=(128, 128, 128))
    gray = cv2.cvtColor(rgb4, cv2.COLOR_RGB2GRAY)
    g_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray).astype(np.float32)
    if int(hm.sum()) > 100:
        hv = g_eq[hm]
        h_norm = np.clip((g_eq - float(hv.mean())) * (32.0 / max(float(hv.std()), 8.0)) + 70.0, 10.0, 145.0)
    else:
        h_norm = np.full((h4, w4), 70.0, np.float32)
    hm_s = cv2.GaussianBlur(hm_f, (0, 0), 1.5)
    fm_s = cv2.GaussianBlur(fm_f, (0, 0), 1.5)
    below_cut = np.clip((yy - (brow + 0.08 * G)) / (0.12 * G), 0.0, 1.0).astype(np.float32)
    fm_up = fm_s * (1.0 - below_cut)
    canvas = np.full((h4, w4), 128.0, np.float32)
    canvas = canvas * (1.0 - fm_up) + 195.0 * fm_up
    canvas = canvas * (1.0 - hm_s) + h_norm * hm_s

    y_end = min(h4, int(round(brow + 0.55 * G)))
    side = max(w4, y_end)
    sq = np.full((side, side), 128.0, np.float32)
    sq[:y_end, (side - w4) // 2:(side - w4) // 2 + w4] = canvas[:y_end, :]
    crop224 = cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA)
    img3 = np.repeat(crop224[..., None], 3, axis=2)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    x0 = ((img3 / 255.0 - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    dino_s = None
    try:
        with peshair._dino_lock:
            sess = peshair._get_dino_session()
            out_d = sess.run(None, {'pixel_values': x0})[0]
        e = np.concatenate([out_d[0, 0], out_d[0, 1:].mean(0)])
        dino_s = (e / (np.linalg.norm(e) + 1e-8)).astype(np.float32)
    except Exception:  # noqa: BLE001 (fallback to mask-only scoring if DINO unavailable)
        pass
    hair_lab = None
    if int(hm.sum()) > 100:
        lab4 = cv2.cvtColor(rgb4.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        hair_lab = np.median(lab4[hm], axis=0).astype(np.float32)
    return {'hm': hm, 'fm': fm, 'z_fh': z_fh, 'dino_s': dino_s, 'lm': lm, 'hair_lab': hair_lab}


def judge_compare(pf, rf):
    """Compare photo & render `judge_features` dicts -> `(seg_iou, fh_iou, dino_sim, combined)`."""
    seg_iou = float((pf['hm'] & rf['hm']).sum() / max((pf['hm'] | rf['hm']).sum(), 1))
    zf = pf['z_fh']
    u_fh = int(((pf['fm'] | rf['fm']) & zf).sum())
    fh_iou = float(((pf['fm'] & rf['fm']) & zf).sum() / u_fh) if u_fh >= 150 else 1.0
    if pf.get('dino_s') is not None and rf.get('dino_s') is not None:
        dino_sim = float(np.clip(pf['dino_s'] @ rf['dino_s'], 0.0, 1.0))
        comb = 0.56 * seg_iou + 0.26 * fh_iou + 0.18 * dino_sim
    else:
        dino_sim = seg_iou
        comb = 0.70 * seg_iou + 0.30 * fh_iou
    return seg_iou, fh_iou, dino_sim, float(comb)


def back_stats(parts, skin_lab, frame, size=240):
    """Single-angle Back 180 check returning `(busyness, back_gap)`:
    - `busyness`: mid-scale contrast over hair pixels (catches cornrows/braids on plain hair).
    - `back_gap`: 3D hair-card coverage deficit in the center upper occiput vs flanking left/right strips
      (`max(0, card_flank - card_center)` when `card_flank >= 0.42`). Catches vertical bald-hole splits down the
      back of card-covered donors (like Witan 121859: `card_flank=0.56, card_center=0.32 -> gap=0.24`) with ZERO
      false positives on clean fades, lighting, or skin tones!"""
    import portrait
    try:
        rot180 = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        img, fr = portrait.render(parts, rot180, size=size, frame=frame)
        a = img[..., 3]
        if int((a > 0.9).sum()) < 300:
            return 0.0, 0.0
        # 1) Geometric 3D hair-card center-vs-flank coverage gap (lighting & fade invariant!)
        back_gap = 0.0
        has_cards = any(not p['material'].startswith('fox_skin') for p in parts)
        if has_cards:
            t_skin = np.zeros((4, 4, 4), np.float32)
            t_skin[..., 0] = 1.0
            t_skin[..., 2] = 1.0
            t_skin[..., 3] = 1.0
            parts_tag = []
            for p in parts:
                if p['material'].startswith('fox_skin'):
                    parts_tag.append(dict(p, tex=t_skin))
                else:
                    t_h = np.zeros_like(p['tex'])
                    t_h[..., 1] = 1.0
                    t_h[..., 3] = p['tex'][..., 3]
                    parts_tag.append(dict(p, tex=t_h))
            img_tag, _ = portrait.render(parts_tag, rot180, size=size, frame=fr)
            rgb_t = np.clip(img_tag[..., :3] / np.maximum(img_tag[..., 3:4], 1e-6), 0.0, 1.0)
            card_px = (rgb_t[..., 1] > rgb_t[..., 0] * 0.6) & (a > 0.9)
            ys_h, xs_h = np.nonzero(a > 0.9)
            y0, y1, x0, x1 = int(ys_h.min()), int(ys_h.max()), int(xs_h.min()), int(xs_h.max())
            hh, ww = max(y1 - y0, 1), max(x1 - x0, 1)
            c_box = np.zeros_like(card_px)
            c_box[y0 + int(0.18 * hh):y0 + int(0.55 * hh), x0 + int(0.36 * ww):x0 + int(0.64 * ww)] = True
            s_box = np.zeros_like(card_px)
            s_box[y0 + int(0.18 * hh):y0 + int(0.55 * hh), x0 + int(0.16 * ww):x0 + int(0.32 * ww)] = True
            s_box[y0 + int(0.18 * hh):y0 + int(0.55 * hh), x0 + int(0.68 * ww):x0 + int(0.84 * ww)] = True
            cm, sm = c_box & (a > 0.9), s_box & (a > 0.9)
            if int(cm.sum()) >= 60 and int(sm.sum()) >= 60:
                c_cov = float(card_px[cm].mean())
                s_cov = float(card_px[sm].mean())
                if s_cov >= 0.42:
                    back_gap = max(0.0, s_cov - c_cov)

        # 2) Pattern busyness over back hair pixels (catches drawn cornrows/braids on plain hair)
        rgb01 = np.clip(img[..., :3] / np.maximum(a[..., None], 1e-6), 0.0, 1.0).astype(np.float32)
        lab = cv2.cvtColor(rgb01, cv2.COLOR_RGB2LAB)
        d_skin = np.linalg.norm(lab - skin_lab[None, None], axis=2)
        hairish = ((d_skin > 22.0) & (a > 0.92)).astype(np.uint8)
        inner = cv2.erode(cv2.morphologyEx(hairish, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
                          np.ones((7, 7), np.uint8)) > 0
        inner[int(size * 0.62):] = False
        if int(inner.sum()) < 120:
            return 0.0, back_gap
        L = lab[..., 0]
        band = np.abs(cv2.GaussianBlur(L, (0, 0), 1.1) - cv2.GaussianBlur(L, (0, 0), 3.4))
        busy = float(band[inner].mean() / (L[inner].mean() + 8.0))
        return busy, back_gap
    except Exception:  # noqa: BLE001
        return 0.0, 0.0


def is_face_shell_buzz(face, parts=None):
    """True when a built candidate's `fox_hair` strand texture is a Konami 2D face-shell buzz atlas
    (e.g. 106628, 45300, 16095: face+scalp skin canvas with stippled buzz alpha dots instead of real 3D strand cards).
    Reads the un-recolored `hairraw_<id>_<stem>.png` next to `face` when present so heavy bleach / desat
    (e.g. MV platinum white `hair_sat=-80, hair_grey=55`) cannot hide warm face-skin pixels, and compares
    transparent background (`alpha < 32`) vs opaque hair (`alpha > 128`) + alpha anisotropy so warm blonde/auburn
    real 3D strand atlases (131040, 126937) and curly/mullet donors (46237, 68354) NEVER false-positive."""
    face_p = Path(face)
    if parts is None:
        import portrait
        parts = portrait.load_scene(str(face_p))
    pid = face_p.name
    for pt in parts:
        mat = pt.get('material', '')
        tn = str(pt.get('tex_name', '')).lower()
        if not mat.startswith('fox_hair') or any(k in tn for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
            continue
        tex = pt.get('tex')
        if tex is None or tex.ndim != 3 or tex.shape[2] != 4:
            continue
        # Prefer the un-recolored raw strand texture saved by fit.post_hair (immune to bleach/desat/dye!)
        raw_rgba = tex
        raw_p = face_p.parent / f'hairraw_{pid}_{Path(pt.get("tex_name", "")).stem}.png'
        if raw_p.exists():
            try:
                raw_rgba = np.asarray(Image.open(raw_p).convert('RGBA'))
            except Exception:  # noqa: BLE001
                pass
        t_sm = cv2.resize(raw_rgba[..., :3], (128, 64), interpolation=cv2.INTER_AREA)
        a_sm = cv2.resize(raw_rgba[..., 3], (128, 64), interpolation=cv2.INTER_AREA)
        tl = cv2.cvtColor(t_sm.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        skin_m = (tl[..., 0] > 42.0) & (tl[..., 0] < 85.0) & (tl[..., 1] > 7.5) & (tl[..., 2] > 7.5)
        trans = a_sm < 32
        opaq = a_sm > 128
        if int(trans.sum()) < 50 or int(opaq.sum()) < 50:
            continue
        sk_tr = float(skin_m[trans].mean())
        sk_op = float(skin_m[opaq].mean())
        da_to = float(np.median(tl[trans, 1]) - np.median(tl[opaq, 1]))
        a2 = cv2.resize(raw_rgba[..., 3].astype(np.float32) / 255.0, (256, 64), interpolation=cv2.INTER_AREA)
        gx = float(np.abs(cv2.Sobel(a2, cv2.CV_32F, 1, 0, ksize=3)).mean())
        gy = float(np.abs(cv2.Sobel(a2, cv2.CV_32F, 0, 1, ksize=3)).mean())
        aniso = gx / max(gy, 1e-6)
        if sk_tr > 0.28 and sk_op < 0.15 and da_to > 3.5 and aniso < 1.65:
            return True
    return False


def judge_score(pf, face, views=(), plain=True, busy_max=0.062, curl_p=None, check_back_hole=True, dreads=False,
                need_curl=True):
    """Unified Multi-Signal Candidate Judge for `fit.finish_hair_best`:
    combines outer hair silhouette (`SegIoU`, plus side/back views when provided), bare-forehead opening
    geometry (`fh_iou`), color-invariant hair+forehead DINOv2 structure (`dino_sim`), fast Back-180
    pattern & 3D hair-card bald-hole guard (catches Witan 121859 back gap!), volumetric 3D-mesh preference
    on dreadlocks (prefers true 10k-tri 3D dreads over flat 3k-tri cards!), and loose-curl tie-breaker.
    -> `(score, info_str, rf)`."""
    import hairsculpt
    import portrait
    parts = portrait.load_scene(str(face))
    ren = np.ascontiguousarray(portrait.as_photo(str(face), size=384, parts=parts))
    rf = judge_features(ren)
    seg_front, fh_iou, dino_sim, _ = judge_compare(pf, rf)
    sil = seg_front
    info = f'sil {seg_front:.3f} fh {fh_iou:.3f} style {dino_sim:.3f}'
    if views:
        v = float(np.mean(view_scores(face, views, parts=parts)))
        sil = 0.55 * seg_front + 0.45 * v
        info += f' sides/back {v:.3f}'
    if pf.get('dino_s') is not None and rf.get('dino_s') is not None:
        s = 0.56 * sil + 0.26 * fh_iou + 0.18 * dino_sim
    else:
        s = 0.70 * sil + 0.30 * fh_iou

    lm_r = rf.get('lm')
    if lm_r is not None:
        cx_r, cy_r = int(round(float(lm_r[50, 0]))), int(round(float(lm_r[50, 1])))
        patch = ren[max(0, cy_r - 12):cy_r + 12, max(0, cx_r - 12):cx_r + 12]
        skin_rgb01 = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32) / 255.0 if patch.size else np.array([0.65, 0.50, 0.42], np.float32)
    else:
        skin_rgb01 = np.array([0.65, 0.50, 0.42], np.float32)
    skin_lab = cv2.cvtColor(skin_rgb01.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
    busy, back_gap = back_stats(parts, skin_lab, frame=None, size=240)
    rf['bgap'] = float(back_gap)
    info += f' pat {busy:.3f} bgap {back_gap:.2f}'
    if plain and busy > busy_max:
        pen = float(np.clip((busy - busy_max) / 0.025, 0.0, 1.0) * 0.09)
        s -= pen
        info += f' (-pat {pen:.3f})'
    if check_back_hole and back_gap > 0.14:
        hpen = float(np.clip((back_gap - 0.14) / 0.14, 0.0, 1.0) * 0.15)
        s -= hpen
        info += f' (-hole {hpen:.3f})'
    # Face-shell buzz atlas guard (color-invariant via hairraw_* + shell-ratio/alpha anisotropy):
    # Konami 2D face-shell buzz donors (106628/45300) lack real 3D combed locks and paint a flat chalky cap
    # down the sides/back when the photo is a real 3D haircut (`check_back_hole` is False on buzz cuts).
    is_fs = check_back_hole and is_face_shell_buzz(face, parts)
    rf['face_shell'] = bool(is_fs)
    if is_fs:
        fpen = 0.085 if (pf.get('hair_lab') is not None and float(pf['hair_lab'][0]) > 56.0) else 0.045
        s -= fpen
        info += f' (-shell {fpen:.3f})'
    # Light / bleached / platinum hair fidelity guard (ONLY fires when photo hair is genuinely bright L* > 56,
    # leaving 100% of dark/black/brown-haired players untouched): penalize dark/muddy candidates!
    ph_hl, rn_hl = pf.get('hair_lab'), rf.get('hair_lab')
    if ph_hl is not None and rn_hl is not None and float(ph_hl[0]) > 56.0:
        dL_col = max(0.0, float(ph_hl[0] - rn_hl[0]) - 12.0)
        ph_c = float(np.hypot(ph_hl[1], ph_hl[2]))
        rn_c = float(np.hypot(rn_hl[1], rn_hl[2]))
        cpen = float(np.clip(dL_col / 28.0, 0.0, 1.0) * 0.095)
        if ph_c < 9.5 and rn_c > 13.0:
            cpen += float(np.clip((rn_c - 13.0) / 14.0, 0.0, 1.0) * 0.045)
        if cpen > 0.005:
            s -= cpen
            info += f' (-col {cpen:.3f})'
    if dreads:
        # Prefer true volumetric 3D Konami dreadlock meshes (~10k+ tris like 169307) over sparse flat 2D cards (~3k tris)
        n_htris = sum(len(p['t']) for p in parts if p['material'].startswith('fox_hair'))
        d3_bonus = float(np.clip((n_htris - 4500) / 5500.0, 0.0, 1.0) * 0.065)
        if d3_bonus > 0.005:
            s += d3_bonus
            info += f' (+3d {d3_bonus:.3f} t={n_htris})'
    c_val = None
    if curl_p is not None:
        c_val = hairsculpt.curl_ratio(ren, rf.get('lm'))
        if c_val is not None:
            c_pen = 0.35 * max(0.0, c_val - curl_p)
            s -= c_pen
            info += f' curl {c_val:.3f}'
    rf['curl'] = c_val if (c_val is not None or not need_curl) else hairsculpt.curl_ratio(ren, rf.get('lm'))
    return float(s), info, rf


def assemble(faces, rgb, dst, st, margin=0.025, photo_feats=None, cand_feats=None, mode='mullet'):
    """Built candidate faces (folders <root>/<player id>, same ID) -> the hair assembled per region in the face folder
    dst, or None when the best single candidate is not beaten by more than margin in any zone (or incompatible style).
    - `mode='mullet'`: 3-region assembly (cap + sides + back/tails) for mullets / long cuts.
    - `mode='twoblock'`: 2-region assembly (full top+fringe/comma cap + clean lower sides/fade nape) for modern
      two-block / high-fade / textured-top cuts.
    Cap zone blends top+fringe IoU + bare-forehead opening IoU + texture-structure DINO so spiky/fringe caps win
    cleanly; back/sides exclude candidates flagged with a back bald hole (`bgap > 0.14`). -> (summary, pick)."""
    import portrait
    pf = photo_feats if photo_feats is not None else judge_features(rgb)
    ph = pf['hm']
    rfs = []
    for f in faces:
        rf = (cand_feats or {}).get(str(f))
        if rf is None:
            rf = judge_features(np.ascontiguousarray(portrait.as_photo(str(f), size=384)))
        rfs.append(rf)
    sc = []
    for rf in rfs:
        z = zone_scores(ph, rf['hm'])
        _, fh_i, dino_i, comb = judge_compare(pf, rf)
        if z['cap'] is not None:
            # Cap score combines top+fringe mask, forehead notch AND upper-head texture/structure DINO!
            z['cap'] = float(0.45 * z['cap'] + 0.25 * fh_i + 0.30 * dino_i)
        z['all'] = comb
        z['bad_back'] = float(rf.get('bgap') or 0.0) > 0.14
        z['face_shell'] = bool(rf.get('face_shell'))
        sc.append(z)
    single = max(range(len(faces)), key=lambda i: sc[i]['all'] - (0.15 if sc[i]['bad_back'] else 0.0) - (0.08 if sc[i]['face_shell'] else 0.0))

    def winner(zone, fallback, need_clean_back=False, no_shell=False):
        if all(s[zone] is None for s in sc):
            return fallback
        elig = [i for i in range(len(faces)) if ((not need_clean_back) or (not sc[i]['bad_back'])) and ((not no_shell) or (not sc[i]['face_shell']))]
        if not elig:
            return fallback
        w = max(elig, key=lambda i: sc[i][zone] or 0)
        return w if (sc[w][zone] or 0) > (sc[single][zone] or 0) + margin else fallback

    cap = winner('cap', single, no_shell=True)
    sides = winner('sides', single, need_clean_back=(mode == 'twoblock'))
    back = sides if mode == 'twoblock' else winner('neck', sides, need_clean_back=True)

    # Style compatibility guard (mullet mode only): never weld curly onto straight sides/tails with clashing texture!
    if mode == 'mullet' and cap != sides:
        c_cap = rfs[cap].get('curl')
        c_side = rfs[sides].get('curl')
        if c_cap is not None and c_side is not None and abs(c_cap - c_side) > 0.28:
            sides = cap
            back = winner('neck', sides)

    pick = {'scores': sc, 'single': single, 'cap': cap, 'sides': sides, 'back': back, 'mode': mode}
    if cap == sides == back:
        return None, pick
    order = list(dict.fromkeys([cap, sides, back]))   # the cap's donor first: its face carries the hairline paint
    info = merge([faces[i] for i in order], dst, st['P'],
                 owners=(order.index(cap), order.index(sides), order.index(back)), mode=mode)
    info['ears_tucked'] = tuck_ears(dst, rgb, st)
    return info, pick


def tuck_ears(face, rgb, st):
    """Locks hanging over the ears lifted and tucked behind them (fit.clear_exposed_ears) when the photo shows the
    ears: bare skin over half of both ear boxes. The app's own gate also wants under 16% hair there, which a mullet's
    hair behind the ears never meets (hansamu: 23-34% hair, 61-63% skin), so its ears stayed covered in game. st: fit.py's saved state (P, fit, sliders)."""
    import fit
    import shape
    field, _ = shape.build_field(st['fit']['cache'], st['sliders'])
    Pf = st['P'] + field(np.nan_to_num(st['P']))
    fp = Path(face) / '#Win' / 'face.fpk'
    before = fp.read_bytes()
    fit.clear_exposed_ears(Path(face), rgb, st['fit'], Pf, max_hair=1.0, min_skin=0.5)
    return fp.read_bytes() != before


# ---- card modification to the photo (stage 4): each step rendered, kept only when the silhouette holds ----

K4 = 4   # the canonical frame at 4x (384 x 512)


def _canon(img, A, interp=cv2.INTER_LINEAR):
    import hairmatch
    return cv2.warpAffine(img.astype(np.float32), A * K4, (hairmatch.W * K4, hairmatch.H * K4), flags=interp)


def _measures(mask):
    """(top above the brow line at the centre, half-width at the temples, lowest point beside the neck) of a
    canonical-frame mask, in eye gaps; None where the mask has nothing."""
    import hairmatch
    G, cx, brow = hairmatch.EYE_GAP * K4, hairmatch.EYE_MID[0] * K4, hairmatch.BROW_Y * K4
    r = np.nonzero(mask[:, int(cx - 0.3 * G):int(cx + 0.3 * G)].any(1))[0]
    top = (brow - r.min()) / G if len(r) else None
    c = np.nonzero(mask[int(brow - 0.35 * G)])[0]
    half = np.abs(c - cx).max() / G if len(c) else None
    r = np.nonzero((mask & (np.abs(np.arange(mask.shape[1])[None] - cx) > 0.9 * G)).any(1))[0]
    return top, half, ((r.max() - brow) / G if len(r) else None)


def bangs_line(rgb, lm):
    """Where straight blunt bangs end over the forehead, in eye distances above the brows; None for no bangs, a bare
    hairline (0.52-0.69 up), an uneven edge or a curly fringe (which reads as even in the mask too). The gate of the
    prototype that passed in game (hansamu yama 0.215)."""
    import hairmatch
    import hairsculpt
    hair = hairmatch.segment_hair(rgb) > 0.5
    brow_y = float(np.mean(lm[[105, 334], 1]))
    eye = float(np.linalg.norm(lm[33, :2] - lm[263, :2]))
    x0, x1 = sorted((int(lm[107, 0]), int(lm[336, 0])))
    ends = [np.nonzero(hair[:int(brow_y), x])[0].max() for x in range(x0, x1 + 1) if hair[:int(brow_y), x].any()]
    if len(ends) < 0.6 * (x1 - x0):
        return None
    d = (brow_y - float(np.median(ends))) / eye
    coh = hairsculpt._photo_strand_coherence(rgb, lm)
    return d if d < 0.40 and float(np.std(ends)) / eye < 0.02 and coh is not None and coh > 0.62 else None


def _hair_meshes(hm):
    return [m for m in hm.meshes if m['material'].startswith('fox_hair')]


def _cut_bangs(hm, P, d):
    """Front hair below the bangs line lifted onto it (a blunt cut), softened towards the temples."""
    brow, eye = float(np.nanmean(P[[105, 334], 1])), float(np.linalg.norm(P[33] - P[263]))
    y_cut = brow + d * eye
    cx = float(0.5 * (P[105, 0] + P[334, 0]))
    half = 0.5 * abs(float(P[70, 0] - P[300, 0])) * 1.25
    z_front = float(np.nanmean(P[[234, 454], 2])) + 0.03   # well in front of the ears
    moved = 0
    for m in _hair_meshes(hm):
        p = np.array(hm.positions(m), float)
        front = (p[:, 2] > z_front) & (np.abs(p[:, 0] - cx) < half) & (p[:, 1] < y_cut) & (p[:, 1] > brow - 0.03)
        w = np.clip((half - np.abs(p[:, 0] - cx)) / (0.25 * half), 0.0, 1.0)
        p[front, 1] += (y_cut - p[front, 1]) * w[front]
        moved += int(front.sum())
        hm.set_positions(m, [tuple(v) for v in p])
    return moved


def _scale_volume(hm, skull, P, s_top, s_side):
    """Each hair vertex's height over the nearest skull point scaled, s_top on the crown blending to s_side at the
    temples; roots stay, nothing below the ear points moves."""
    import hairgen
    brow, eye = float(np.nanmean(P[[105, 334], 1])), float(np.linalg.norm(P[33] - P[263]))
    ear_y = float(np.nanmean(P[[234, 454], 1]))
    for m in _hair_meshes(hm):
        p = np.array(hm.positions(m), float)
        q = skull[hairgen._nearest(p, skull)]
        up = np.clip((p[:, 1] - (brow + 0.25 * eye)) / (0.5 * eye), 0.0, 1.0)
        s = np.where(p[:, 1] > ear_y, up * s_top + (1 - up) * s_side, 1.0)
        rel = p - q
        d0 = np.linalg.norm(rel, axis=1)
        # Never squash floating 3D cards closer than 2.2 mm to the skull dome (prevents chord clipping!)
        d1 = np.where(s < 1.0, np.maximum(d0 * s, np.minimum(d0, 0.0022)), d0 * s)
        scale_eff = np.where(d0 > 1e-6, d1 / np.maximum(d0, 1e-6), 1.0)
        hm.set_positions(m, [tuple(v) for v in q + rel * scale_eff[:, None]])


def _scale_tails(hm, P, k):
    """Hair below the ear points and behind their plane hung k times as far below them (k > 1 longer)."""
    ear_y, ear_z = float(np.nanmean(P[[234, 454], 1])), float(np.nanmean(P[[234, 454], 2]))
    for m in _hair_meshes(hm):
        p = np.array(hm.positions(m), float)
        tail = (p[:, 1] < ear_y) & (p[:, 2] < ear_z + 0.02)
        p[tail, 1] = ear_y - (ear_y - p[tail, 1]) * k
        hm.set_positions(m, [tuple(v) for v in p])


def _looks_from_behind(ph):
    """True for a photo whose camera (2x4 affine M) sits behind the head (the face looks along +z)."""
    M = np.asarray(ph['M'], float)
    ez = np.cross(M[0, :3], -M[1, :3])
    return ez[2] / np.linalg.norm(ez) < -0.7


def _tails_from_back(face, ph, hm, P):
    """Tail / nape length factor for _scale_tails from a back photo: the lowest hair in the middle of the back of the
    head, photo vs the face rendered through the photo's camera, turned into metres by the camera's scale. -> (k,
    description) or (None, None) when they already agree within 5 mm or nothing hangs below the ear points."""
    import hairmatch
    hp = hairmatch.segment_hair(ph['rgb']) > 0.5
    hr = hairmatch.segment_hair(render_from(face, ph)) > 0.5
    cols = np.nonzero((hp | hr).any(0))[0]
    if len(cols) < 20:
        return None, None
    mid = slice(int(np.percentile(cols, 30)), int(np.percentile(cols, 70)) + 1)
    rp, rr = np.nonzero(hp[:, mid].any(1))[0], np.nonzero(hr[:, mid].any(1))[0]
    if not len(rp) or not len(rr):
        return None, None
    dy = (rp.max() - rr.max()) / float(np.linalg.norm(np.asarray(ph['M'], float)[0, :3]))   # m, + = the photo's lower
    if abs(dy) < 0.005:
        return None, None
    ear_y, ear_z = float(np.nanmean(P[[234, 454], 1])), float(np.nanmean(P[[234, 454], 2]))
    ys = [np.array(hm.positions(m))[:, 1] for m in _hair_meshes(hm)]
    zs = [np.array(hm.positions(m))[:, 2] for m in _hair_meshes(hm)]
    low = min((float(y[(z < ear_z + 0.02)].min()) for y, z in zip(ys, zs) if (z < ear_z + 0.02).any()), default=ear_y)
    hang = ear_y - low
    if hang < 0.01:
        return None, None
    k = float(np.clip((hang + dy) / hang, 0.75, 1.4))
    return k, f'tails x{k:.2f} (back photo: hair ends {dy * 1000:+.0f} mm from the render)'


def shape_to_photo(face, rgb, P, log=print, views=(), photo_feats=None):
    """Card modification to the photo on a built or assembled face folder (<root>/<player id>), P the head's
    landmarks: blunt bangs cut at the
    photo's bangs line, hair height on the crown and at the temples, tails lengthened or shortened to where the
    photo's hang beside the neck. Photo and render are measured in one space, hairmatch's eye-aligned canonical
    frame. Each step is rendered against the photo (zone_scores 'all'): volume and tails are kept only when the
    silhouette gains (a change the front cannot show, such as a longer nape on short hair, is not taken on trust);
    the bangs cut, a style call by its own strict gate, may cost up to 0.02 (in game the cut made hansamu's
    likeness, its silhouette fell 0.017). views: side / back photos with their cameras; the silhouette checked is
    then half the front's, half their mean (view_scores), so the back of the head is judged on what it shows.
    -> {step: None (nothing to do) or (kept, silhouette before, after, what)}"""
    import hairmatch
    import landmarks
    import portrait
    face = Path(face)
    fp = face / '#Win' / 'face.fpk'
    if photo_feats is not None and photo_feats.get('lm') is not None and photo_feats.get('hm') is not None:
        lm = photo_feats['lm']
        hp = photo_feats['hm']
    else:
        lm = landmarks.detect(rgb)
        hp = _canon_hair(rgb, lm)
    tp, wp, lp = _measures(hp)

    def render():
        ren = np.ascontiguousarray(portrait.as_photo(str(face), size=384))
        A = hairmatch.to_canonical(landmarks.detect(ren))
        return _canon(hairmatch.segment_hair(ren), A) > 0.5, A

    def volume(hm, hr, A):
        bald = np.ascontiguousarray(portrait.as_photo(str(face), size=384, cards=False))   # same framing, no hair cards
        th, wh, _ = _measures(_canon((np.abs(bald.astype(int) - 235).sum(2) > 12).astype(np.float32), A, cv2.INTER_NEAREST) > 0.5)
        tr, wr, _ = _measures(hr)
        if None in (tp, wp, tr, wr, th, wh):
            return None
        # the top reads low in close-up photos (perspective), hence the clamp
        s_top = float(np.clip((tp - th) / max(tr - th, 1e-3), 0.6, 1.2))
        s_side = float(np.clip((wp - wh) / max(wr - wh, 1e-3), 0.6, 1.2))
        if abs(s_top - 1) < 0.03 and abs(s_side - 1) < 0.03:
            return None
        fs = fpk.files(fp.read_bytes())
        skull = np.vstack([np.array(o.positions(m)) for o in (Fmdl(fs['face_high.fmdl']), hm) for m in o.meshes
                           if m['material'].startswith('fox_skin_mat')])
        _scale_volume(hm, skull, P, s_top, s_side)
        return f'height x{s_top:.2f}, temples x{s_side:.2f}'

    def tails(hm, hr, A):
        back = next((ph for ph in views if _looks_from_behind(ph)), None)
        if back is not None:   # a back photo shows where the hair ends at the nape; render and photo share pixels
            k, what = _tails_from_back(face, back, hm, P)
            if k is None:
                return None
            _scale_tails(hm, P, k)
            return what
        lr = _measures(hr)[2]
        # only hair the photo shows beside the neck, below the ear lobes (short hair's sideburns read 0.5-0.8)
        if lp is None or lr is None or lp < 1.2 or abs(lp - lr) < 0.05:
            return None
        k = float(np.clip(lp / max(lr, 1e-3), 0.75, 1.4))
        _scale_tails(hm, P, k)
        return f'tails x{k:.2f} (photo {lp:.2f}, render {lr:.2f} eye gaps below the brows)'

    def bangs(hm, hr, A):
        d = bangs_line(rgb, lm)
        return None if d is None else f'bangs cut {d:.2f} eye distances above the brows ({_cut_bangs(hm, P, d)} vertices)'

    def score(hr):   # the face as its file is now: front mask hr, plus the side / back views
        s = zone_scores(hp, hr)['all']
        return 0.5 * s + 0.5 * float(np.mean(view_scores(face, views))) if views else s

    out = {}
    cached_ren = None   # reuse (hr, A) across steps whenever face.fpk was not modified!
    cached_score = None
    for name, apply, need in (('bangs', bangs, -0.02), ('volume', volume, 0.002), ('tails', tails, 0.002)):
        raw = fp.read_bytes()
        try:
            if cached_ren is None:
                cached_ren = render()
                cached_score = None
            hr, A = cached_ren
            hm = Fmdl(fpk.files(raw)['hair_high.fmdl'])
            what = apply(hm, hr, A)
            if what is None:
                out[name] = None
                continue
            before = cached_score if cached_score is not None else score(hr)
            cached_score = before
            fp.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hm.data)}))
            new_ren = render()
            after = score(new_ren[0])
        except Exception as e:  # noqa: BLE001 (a failed render or landmark read leaves the face as it was)
            fp.write_bytes(raw)
            out[name] = None
            log(f'rakit {name}: skipped ({e})')
            continue
        kept = after >= before + need
        if kept:
            cached_ren = new_ren
            cached_score = after
        else:
            fp.write_bytes(raw)
        out[name] = (kept, round(before, 3), round(after, 3), what)
        log(f'rakit {name}: {what}; silhouette {before:.3f} -> {after:.3f}, {"kept" if kept else "undone"}')
    return out


if __name__ == '__main__':
    from glob import glob
    out, pid, photo = sys.argv[1:4]
    roots = [Path(c) for g in sys.argv[4:] for c in sorted(glob(g))]
    with open(roots[0] / f'prehair_{pid}.pkl', 'rb') as f:   # our own file: fit.py wrote it next to the face
        st = pickle.load(f)
    rgb = np.asarray(Image.open(photo).convert('RGB'))
    if len(roots) == 1:   # one face: shape it in place
        print(shape_to_photo(roots[0] / pid, rgb, st['P'],
                             views=list(st.get('side_photos') or []) + list(st.get('back_photos') or [])))
    else:
        info, pick = assemble([r / pid for r in roots], rgb, Path(out) / pid, st)
        print({k: v for k, v in pick.items() if k != 'scores'}, info)
        if info:
            print(shape_to_photo(Path(out) / pid, rgb, st['P'],
                                 views=list(st.get('side_photos') or []) + list(st.get('back_photos') or [])))
