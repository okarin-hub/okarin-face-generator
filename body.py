"""Per-player arm and thigh textures (tattoos) in the face folder.

The game reads sourceimages/#windx11/arm_bsm.ftex from a player's face folder (about 820 of the
library's faces carry one: arm tattoo packs), thigh_bsm.ftex with the community "Thighmod". Both are
full skin albedo (two arm / leg panels, hands and fingers), so a tattoo needs a skin underneath that
matches the player:

- a base's own arm / thigh texture belongs to that base's player (his tattoos): never copied over;
- the GUI paints on a clean one from the library (no tattoo detail), the one closest to the face's
  skin tone and shifted to it (armraw_<id>.png / thighraw_<id>.png);
- the texture is always written into the face folder (arms and legs in game in the face's skin tone, no tattoos),
  with what was painted on it in tab 04 (layer texedit_<id>_arm.npz / _thigh.npz) on top.

The arm / hand / thigh models come from the game's own Data folder when its archives are readable
(fetch_models, tab 07; e.g. Football Life, not the encrypted ones): tab 04 then previews on them and
paints only where their UVs lie (uv_mask). Otherwise the texels in use are found from the textures
themselves: every arm (thigh) texture of one size shares one UV layout - skin panels on a flat
background - so averaging where many library textures are not background gives the layout
(library/body_masks/<part>_<w>x<h>.png), and each panel is wrapped round a tapered tube for an
approximate preview.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

PARTS = {'arm': 'arm_bsm.ftex', 'thigh': 'thigh_bsm.ftex'}
STRIP = ('arm_bsm.ftex', 'arm.ftex', 'thigh_bsm.ftex')
CACHE = 'body_skin.json'
CACHE_VERSION = 2   # 2: + layout masks
MASKS = 'body_masks'
_BUNDLED_MODELS = {}
_BUNDLED_TPLS = {}


def _bundled_skin_dirs(lib=None):
    """Candidate directories holding bundled skin templates (`*arm*.ftex`, `*thigh*.ftex`) and 3D models
    (`common_package.fpk` or `arm.fmdl` / `thigh_*.fmdl`): works in dev (`library/skin`), user custom
    `<lib>/skin`, and compiled PyInstaller builds (`_internal/skin` via `sys._MEIPASS`)."""
    cands = []
    if lib:
        cands.append(Path(lib) / 'skin')
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        cands.append(Path(meipass) / 'skin')
    cands.append(Path(__file__).resolve().parent / 'library' / 'skin')
    out, seen = [], set()
    for d in cands:
        if d.is_dir():
            k = str(d.resolve()).lower()
            if k not in seen:
                seen.add(k)
                out.append(d)
    return out


def _bundled_skin_templates(lib=None):
    """Clean arm/thigh `.ftex` skin templates shipped in `library/skin` (or frozen `_internal/skin`)."""
    import ftex
    dirs = _bundled_skin_dirs(lib)
    if not dirs:
        return {'arm': [], 'thigh': []}
    files = []
    for d in dirs:
        for f in sorted(d.glob('*.ftex')):
            st = f.stat()
            files.append((str(f), st.st_mtime_ns, st.st_size))
        if files:
            break  # use highest-priority skin folder that actually contains .ftex templates
    key = tuple(files)
    if key in _BUNDLED_TPLS:
        return _BUNDLED_TPLS[key]
    out = {p: [] for p in PARTS}
    for f_str, _, _ in files:
        p = Path(f_str)
        nm = p.stem.lower()
        part = 'arm' if 'arm' in nm else ('thigh' if 'thigh' in nm else None)
        if not part:
            continue
        try:
            rgb = np.asarray(ftex.to_image(p.read_bytes()).convert('RGB'))
            m = layout(lib or p.parent.parent, part, rgb) > 127
            tone = np.median(_lab(rgb)[m], axis=0).tolist() if m.any() else describe(rgb, part)[1]
            out[part].append({'path': str(p), 'lab': [round(float(v), 1) for v in tone], 'bundled': True})
        except (OSError, ValueError):
            continue
    _BUNDLED_TPLS[key] = out
    return out


def _bundled_model_bytes(lib, name):
    """Read a bundled 3D body `.fmdl` (`arm.fmdl`, `hand_l.fmdl`, `thigh_*.fmdl`) directly from `skin/` or
    `skin/common_package.fpk` (cached in RAM) when `<lib>/body_models/<name>` was not fetched from Sider."""
    import fpk
    for d in _bundled_skin_dirs(lib):
        direct = d / name
        if direct.is_file():
            return direct.read_bytes()
        pack = d / 'common_package.fpk'
        if pack.is_file():
            pk_key = str(pack.resolve()).lower()
            if pk_key not in _BUNDLED_MODELS:
                want = {n for names in MODELS.values() for n in names}
                found = {}
                try:
                    for path, data in fpk.files(pack.read_bytes()).items():
                        nm = path.rsplit('/', 1)[-1]
                        if '/model/character/common/' in path and nm in want and data[:4] == b'FMDL':
                            found[nm] = data
                except (OSError, ValueError, KeyError):
                    pass
                _BUNDLED_MODELS[pk_key] = found
            hit = _BUNDLED_MODELS[pk_key].get(name)
            if hit is not None:
                return hit
    return None


def _lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]), cv2.COLOR_RGB2LAB).astype(np.float32)


def _panel(rgb, part):
    """The arm / leg panels (arm textures carry hands and fingers below them)."""
    h = rgb.shape[0]
    return rgb[:int(h * 0.6)] if part == 'arm' else rgb


def describe(rgb, part):
    """(tattoo detail: share of texels much darker than their surroundings, median skin Lab)."""
    small = cv2.resize(np.ascontiguousarray(_panel(rgb, part)[:, :, :3]), (256, 256), interpolation=cv2.INTER_AREA)
    L = _lab(small)
    dark = float((L[:, :, 0] < cv2.GaussianBlur(L[:, :, 0], (0, 0), 6) - 18).mean())
    return dark, np.median(L.reshape(-1, 3), axis=0).tolist()


def foreground(rgb):
    """0/1 per texel (quarter size): not the flat background colour of the texture's border."""
    h, w = rgb.shape[:2]
    lab = _lab(cv2.resize(np.ascontiguousarray(rgb[:, :, :3]), (w // 4, h // 4), interpolation=cv2.INTER_AREA))
    frame = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
    dist = np.linalg.norm(lab - np.median(frame, axis=0), axis=2)
    detail = np.sqrt(cv2.GaussianBlur((lab[:, :, 0] - cv2.GaussianBlur(lab[:, :, 0], (0, 0), 2)) ** 2, (0, 0), 3))
    return ((dist > 5) | (detail > 1.2)).astype(np.float32)


def clean_mask(share):
    """Averaged foreground -> layout mask (0/255): where most textures have skin, holes filled, specks gone."""
    m = (share > 0.35).astype(np.uint8)
    k = max(3, m.shape[1] // 100) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 0.002 * m.size:
            keep[lab == i] = 1
    inv = (1 - keep).astype(np.uint8)  # holes: background parts not touching the border
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        x, y, ww, hh = st[i, :4]
        if x > 0 and y > 0 and x + ww < m.shape[1] and y + hh < m.shape[0]:
            keep[lab == i] = 1
    return keep * 255


def templates(lib, log=print):
    """Clean arm / thigh textures of the library with their skin tone, and the layout mask of every
    texture size, cached in <lib>/body_skin.json and <lib>/body_masks (the first time scans every face
    folder: about a minute and a half)."""
    import ftex
    import struct
    f = Path(lib) / CACHE
    if f.exists():
        cached = json.loads(f.read_text(encoding='utf-8'))
        if cached.get('v') == CACHE_VERSION:
            return cached
    log('body textures: looking for clean arm / thigh textures and their layouts in the library (once)')
    out = {p: [] for p in PARTS}
    share = {}
    for line in (Path(lib) / 'index.jsonl').open(encoding='utf-8'):
        try:
            d = Path(json.loads(line)['path']) / 'sourceimages' / '#windx11'
        except (json.JSONDecodeError, KeyError):
            continue
        for part, name in PARTS.items():
            t = d / name
            if not t.exists():
                continue
            try:
                data = t.read_bytes()
                rgb = np.asarray(ftex.to_image(data).convert('RGB'))
            except Exception:
                continue
            dark, lab = describe(rgb, part)
            if dark < 0.002:
                out[part].append({'path': str(t), 'lab': [round(v, 1) for v in lab]})
            key = (part,) + struct.unpack_from('<HH', data, 10)
            if share.get(key, (None, 0))[1] < 60:
                s, n = share.get(key, (0, 0))
                share[key] = (s + foreground(rgb), n + 1)
    (Path(lib) / MASKS).mkdir(exist_ok=True)
    for (part, w, h), (s, n) in share.items():
        if n >= 3:  # one or two textures are not enough to tell the layout
            Image.fromarray(clean_mask(s / n).astype(np.uint8)).save(Path(lib) / MASKS / f'{part}_{w}x{h}.png')
    out['v'] = CACHE_VERSION
    f.write_text(json.dumps(out), encoding='utf-8')
    log(f"body textures: {len(out['arm'])} clean arms, {len(out['thigh'])} clean thighs, {len(share)} layouts")
    return out


def layout(lib, part, rgb):
    """0..1 layout mask at the texture's size: the library's for that size, else this texture's own."""
    h, w = rgb.shape[:2]
    f = Path(lib) / MASKS / f'{part}_{w}x{h}.png'
    m = np.asarray(Image.open(f).convert('L')) if f.exists() else clean_mask(foreground(rgb))
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)


def face_skin(tex_rgba):
    """Clean skin tone (OpenCV Lab 0..255) of face_bsm_alp for matching arm_bsm / thigh_bsm.
    Samples bare mid-cheeks above the upper lip (v 0.38..0.55, u 0.28..0.72) excluding painted hair/brows/beard
    (old SKIN_BOX v 0.45..0.70 included moustaches & beards, making Nicola's arms/legs 24-26 Lab L darker!),
    blended 70/30 with clean lower-neck skin so head, neck, arms and legs match seamlessly in game."""
    import texproj
    h, w = tex_rgba.shape[:2]
    hw = texproj.hair_weight(tex_rgba)
    lab = _lab(tex_rgba)
    # Clean mid-cheek skin (above moustache/lips, below eyes/brows)
    ch_lab = lab[int(0.38 * h):int(0.55 * h), int(0.28 * w):int(0.72 * w)]
    ch_hw = hw[int(0.38 * h):int(0.55 * h), int(0.28 * w):int(0.72 * w)]
    clean_ch = ch_hw < 0.12
    if clean_ch.sum() > 200:
        px = ch_lab[clean_ch]
        # Exclude dark nostril/crease outliers (bottom 20% L)
        keep = px[:, 0] >= np.percentile(px[:, 0], 20)
        cheek_tone = np.median(px[keep], axis=0)
    else:
        u0, u1, v0, v1 = texproj.SKIN_BOX
        cheek_tone = np.median(lab[int(v0 * h):int(v1 * h), int(u0 * w):int(u1 * w)].reshape(-1, 3), axis=0)
    # Clean lower-neck skin (seamless head-to-body collar match)
    nk_lab = lab[int(0.80 * h):int(0.94 * h), int(0.25 * w):int(0.75 * w)]
    nk_hw = hw[int(0.80 * h):int(0.94 * h), int(0.25 * w):int(0.75 * w)]
    clean_nk = (nk_hw < 0.12) & (nk_lab[:, :, 0] > cheek_tone[0] - 25)
    if clean_nk.sum() > 200:
        neck_tone = np.median(nk_lab[clean_nk], axis=0)
        return (0.70 * cheek_tone + 0.30 * neck_tone).astype(np.float32)
    return cheek_tone.astype(np.float32)


def ink(rgb, mask):
    """Share of the skin (mask > 0) taken by thin dark marks - tattoo lines, a small drawing - at 512 px: texels 12
    darker than their surroundings at a small scale. describe()'s broad test let a smiley on a thigh through."""
    small = cv2.resize(np.ascontiguousarray(rgb[:, :, :3]), (512, 512), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0       # not the panels' own edges
    L = _lab(small)[:, :, 0]
    dark = L < cv2.GaussianBlur(L, (0, 0), 4) - 12
    return float(dark[m].mean()) if m.any() else 1.0


def skin_texture(tpl_rgb, tpl_lab, skin_lab, part):
    """The template shifted to the player's skin (Lab offset; its detail stays)."""
    lab = _lab(tpl_rgb) + (np.asarray(skin_lab, np.float32) - np.asarray(tpl_lab, np.float32))
    rgb = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])


_clean_cache = {}  # path -> ink score (avoids rescanning the same templates across builds)
_INK_CACHE_FILE = 'body_ink_cache.json'


def _load_ink_cache(lib):
    if _clean_cache:
        return
    f = Path(lib) / _INK_CACHE_FILE
    if f.exists():
        try:
            _clean_cache.update(json.loads(f.read_text(encoding='utf-8')))
        except (OSError, ValueError):
            pass


def _save_ink_cache(lib):
    import os
    try:
        f = Path(lib) / _INK_CACHE_FILE
        tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(_clean_cache), encoding='utf-8')
        os.replace(tmp, f)
    except OSError:
        pass


def prepare(out, tex_rgba, out_root, player_id, lib, prev_skin=None, prev_src=None):
    """After a build: the base's arm / thigh textures out of the face folder; a clean skin for each part
    saved as <part>raw_<id>.png for tab 04, and written into the face folder (with tab 04's tattoos when
    painted). Fast-reuses existing arm/thigh files when `prev_skin` matches within 1.8 Lab (e.g. quick
    hair swap / APPLY) for ~4.8s zero-loss speedup! -> ({part: template path}, skin_lab_list)."""
    import ftex
    import texedit
    texdir = Path(out) / 'sourceimages' / '#windx11'
    skin = face_skin(tex_rgba)
    skin_list = [round(float(v), 2) for v in skin]
    # Fast reuse on quick hair swap / APPLY when skin tone is unchanged and <part>raw_<id>.png + prev_src exist!
    if prev_skin is not None and prev_src and float(np.linalg.norm(skin - np.asarray(prev_skin, np.float32))) < 1.8:
        reused = {}
        for part, name in PARTS.items():
            f_raw = Path(out_root) / f'{part}raw_{player_id}.png'
            tpl_p = prev_src.get(part)
            if f_raw.exists() and tpl_p and Path(tpl_p).exists():
                try:
                    raw = np.asarray(Image.open(f_raw).convert('RGBA'))
                    data = Path(tpl_p).read_bytes()
                    layer = texedit.load_layer(texedit.hair_layer_path(out_root, player_id, part), raw)
                    tattoo = layer is not None and layer['mask'].any()
                    (texdir / name).write_bytes(_encode(part, data, texedit.composite(raw, layer) if tattoo else raw))
                    reused[part] = tpl_p
                except (OSError, ValueError):
                    break
        if len(reused) == len([p for p in PARTS if prev_src.get(p)]):
            print(f'body textures reused fast (skin unchanged {np.round(skin).astype(int).tolist()})')
            return reused, skin_list
    for n in STRIP:
        (texdir / n).unlink(missing_ok=True)
    bundled = _bundled_skin_templates(lib)
    need_lib = any(not bundled.get(part) for part in PARTS)
    tpl = {p: [] for p in PARTS}
    if need_lib:
        try:
            tpl = templates(lib)
        except OSError as e:
            print(f'body textures library scan skipped: {e}')
    _load_ink_cache(lib)
    ink_dirty = False
    src = {}
    for part, name in PARTS.items():
        if bundled.get(part):
            # Prefer verified clean bundled skin templates from library/skin (or frozen _internal/skin):
            # pick closest skin tone (light/medium/dark) and shift Lab cleanly to match the face's exact skin!
            weight = np.array([0.8, 1.0, 1.0])
            best = min(bundled[part], key=lambda t: float((((np.array(t['lab']) - skin) * weight) ** 2).sum()))
            try:
                data = Path(best['path']).read_bytes()
                rgb = np.asarray(ftex.to_image(data).convert('RGB'))
            except (OSError, ValueError):
                best = None
            if best is not None:
                m = layout(lib, part, rgb) > 127
                tone = np.median(_lab(rgb)[m], axis=0) if m.any() else best['lab']
                raw = skin_texture(rgb, tone, skin, part)
                Image.fromarray(raw).save(Path(out_root) / f'{part}raw_{player_id}.png', compress_level=1)
                Image.fromarray(layout(lib, part, rgb)).save(Path(out_root) / f'{part}mask_{player_id}.png', compress_level=1)
                src[part] = best['path']
                layer = texedit.load_layer(texedit.hair_layer_path(out_root, player_id, part), raw)
                tattoo = layer is not None and layer['mask'].any()
                (texdir / name).write_bytes(_encode(part, data, texedit.composite(raw, layer) if tattoo else raw))
                print(f'{part} texture written ({name}, bundled {Path(best["path"]).name}, '
                      f'skin {np.round(skin).astype(int).tolist()}{", with tattoos" if tattoo else ", plain"})')
                continue
        if not tpl.get(part):
            continue
        weight = np.array([0.6, 1.0, 1.0])  # tone (a, b) matters more than brightness for picking
        near = sorted(tpl[part], key=lambda t: float((((np.array(t['lab']) - skin) * weight) ** 2).sum()))[:40]
        # If every candidate in `near` was already ink-scored, pick the first clean (<0.0004) or lowest-ink one!
        if all(t['path'] in _clean_cache for t in near):
            clean_hit = next((t for t in near if _clean_cache[t['path']] < 0.0004), None)
            near = [clean_hit if clean_hit is not None else min(near, key=lambda t: _clean_cache[t['path']])]
        picks = []
        for t in near:
            p_str = t['path']
            if p_str in _clean_cache and _clean_cache[p_str] >= 0.0004 and len(near) > 1:
                continue  # skip known-inked template while scanning for a <0.0004 clean one
            try:
                d = Path(p_str).read_bytes()
                r = np.asarray(ftex.to_image(d).convert('RGB'))
            except (OSError, ValueError):
                continue
            m = layout(lib, part, r) > 127
            if p_str in _clean_cache:
                sc = _clean_cache[p_str]
            else:
                sc = ink(r, m)
                _clean_cache[p_str] = sc
                ink_dirty = True
            picks.append((sc, len(picks), t, d, r, m))
            if sc < 0.0004:
                break
        if not picks and near:
            # Fallback: every cached candidate had ink >= 0.0004; pick the cleanest one cleanly!
            best_t = min(near, key=lambda t: _clean_cache.get(t['path'], 1.0))
            try:
                d = Path(best_t['path']).read_bytes()
                r = np.asarray(ftex.to_image(d).convert('RGB'))
                m = layout(lib, part, r) > 127
                picks.append((_clean_cache.get(best_t['path'], 1.0), 0, best_t, d, r, m))
            except (OSError, ValueError):
                pass
        if not picks:
            print(f'{part} texture skipped: no readable template')
            continue
        _, _, best, data, rgb, m = picks[-1] if picks[-1][0] < 0.0004 else min(picks, key=lambda x: x[:2])
        # the template's own skin tone on its skin panels (the median of the whole texture took its background)
        tone = np.median(_lab(rgb)[m], axis=0) if m.any() else best['lab']
        raw = skin_texture(rgb, tone, skin, part)
        Image.fromarray(raw).save(Path(out_root) / f'{part}raw_{player_id}.png', compress_level=1)
        Image.fromarray(layout(lib, part, rgb)).save(Path(out_root) / f'{part}mask_{player_id}.png', compress_level=1)
        src[part] = best['path']
        layer = texedit.load_layer(texedit.hair_layer_path(out_root, player_id, part), raw)
        tattoo = layer is not None and layer['mask'].any()
        (texdir / name).write_bytes(_encode(part, data, texedit.composite(raw, layer) if tattoo else raw))
        print(f'{part} texture written ({name}, skin {np.round(skin).astype(int).tolist()}'
              f'{", with tattoos" if tattoo else ", plain"})')
    if ink_dirty:
        _save_ink_cache(lib)
    return src, skin_list


def _encode(part, template, rgba):
    """The part's texture as DXT5 FTEX on the template's header. A thigh gets the header of a per-player
    thigh_bsm that shows in game (Enzo pack: v2.04, full mip chain, 1 at 20): the library's 1-mip thigh
    headers were written fine but the legs in game stayed bare."""
    import struct
    import ftex
    if part == 'thigh':
        w = struct.unpack_from('<H', template, 10)[0]
        template = (template[:4] + struct.pack('<f', 2.04) + template[8:16] + bytes([w.bit_length()])
                    + template[17:20] + b'' + template[21:])
    return ftex.write_like(template, Image.fromarray(rgba), convert=True)


# the game's own arm / hand / thigh models (character common package), read from the user's game data
MODEL_DIR = 'body_models'
MODELS = {'arm': ('arm.fmdl', 'hand_l.fmdl', 'hand_r.fmdl'),
          'thigh': ('thigh_short.fmdl', 'thigh_middle.fmdl', 'thigh_long.fmdl')}
SKIN_MATS = {'arm': 'arm_mat', 'thigh': 'thigh_mat'}


def fetch_models(data_dir, lib):
    """Copy the arm / hand / thigh models into <lib>/body_models (read only from the game). First from a
    patch's own common_package.fpk anywhere under data_dir (a livecpk / Sider folder: the models the game
    really draws, e.g. legs on separate texture halves), then from the game's Data CPKs for what is still
    missing. -> (number of models there now, the common_package.fpk they came from or None = Data CPKs);
    ValueError when none could be read (encrypted archives)."""
    import cpk
    import fpk
    out = Path(lib) / MODEL_DIR
    out.mkdir(parents=True, exist_ok=True)
    want = {n for names in MODELS.values() for n in names}
    found, errors = set(), []
    # the game draws the models of the first sider cpk.root holding them (e.g. livecpk New Model_Global, which
    # FL and Garuda share: one leg per texture half), not the Data CPKs' (legs mirrored with short / long socks)
    packs = _sider_packs(data_dir) or sorted(Path(data_dir).rglob('common_package.fpk'), key=lambda p: len(p.parts))
    for pk in packs[:1]:  # the shallowest: the patch's main one (its variants are backups)
        try:
            entries = fpk.files(pk.read_bytes())
        except (ValueError, OSError, KeyError) as e:
            errors.append(f'{pk.name}: {e}')
            continue
        for path, data in entries.items():
            name = path.rsplit('/', 1)[-1]
            if '/model/character/common/' in path and name in want and data[:4] == b'FMDL':
                (out / name).write_bytes(data)
                found.add(name)
    from_pack = packs[0] if packs and found else None
    d_in = Path(data_dir)
    cpk_dirs = [d_in]
    if (d_in / 'Data').is_dir():
        cpk_dirs.append(d_in / 'Data')
    # If the user selected a subfolder inside the game (e.g. eFootball PES 2021/livecpk/Faces), also check parent Data/
    for anc in list(d_in.parents)[:3]:
        if (anc / 'Data').is_dir() and (anc / 'Data') not in cpk_dirs:
            cpk_dirs.append(anc / 'Data')
    cpk_files = []
    for cd in cpk_dirs:
        hits = sorted(cd.glob('*.cpk'))
        if hits:
            cpk_files = hits
            break
    for c in cpk_files:
        if want <= found:
            break
        try:
            entries = cpk.files(c)
        except (ValueError, OSError, KeyError) as e:
            errors.append(f'{c.name}: {e}')
            continue
        for e in entries:
            name = e[0].rsplit('/', 1)[-1]
            if '/model/character/common/' in e[0] and name in want - found:
                data = cpk.read(c, e)
                if data[:4] == b'FMDL':
                    (out / name).write_bytes(data)
                    found.add(name)
    have = [n for n in want if (out / n).exists()]
    if not have:
        raise ValueError('no arm / thigh models in ' + str(data_dir) + (' (' + '; '.join(errors[:3]) + ')' if errors else ''))
    return len(have), from_pack


def _sider_packs(data_dir):
    """common_package.fpk of the sider cpk.root folders (sider.ini in the game folder or SiderAddons, next to
    or above data_dir), in sider's priority order (the first root that has a file wins)."""
    import re
    d = Path(data_dir)
    out = []
    for base in [d, *list(d.parents)[:3]]:
        for ini in (base / 'SiderAddons' / 'sider.ini', base / 'sider.ini'):
            if not ini.is_file():
                continue
            for line in ini.read_text(encoding='utf-8', errors='ignore').splitlines():
                m = re.match(r'\s*cpk\.root\s*=\s*"([^"]+)"', line)
                if m:
                    root = Path(m.group(1).replace('\\', '/'))
                    f = (root if root.is_absolute() else ini.parent / root) / 'Asset/model/character/#Win/common_package.fpk'
                    if f.is_file():
                        out.append(f)
            if out:
                return out
    return out


def legs_share_half(lib, variant):
    """True when both legs of this thigh model read the same texture half (mirrored), False when each
    leg has its own half, None without the model."""
    meshes = model_parts(lib, 'thigh', variant)
    if not meshes:
        return None
    u_l = np.concatenate([uv[v[:, 0] < 0, 0] % 1 for v, uv, _t in meshes])
    u_r = np.concatenate([uv[v[:, 0] > 0, 0] % 1 for v, uv, _t in meshes])
    return bool(len(u_l) and len(u_r) and abs(np.median(u_l) - np.median(u_r)) < 0.25)


def model_parts(lib, part, only=None):
    """[(verts, uvs, tris)] of the skin meshes of the game's models for this part (only: one model file,
    e.g. one thigh variant). Uses `<lib>/body_models/<name>` first (user's Sider patch override), then
    falls back automatically to bundled `skin/` (`common_package.fpk` or `.fmdl`) so every user gets 3D
    arm & thigh previews out of the box without manual fetching."""
    from fmdl import Fmdl
    out = []
    for n in MODELS[part]:
        if only and n != only:
            continue
        f = Path(lib) / MODEL_DIR / n if lib else None
        raw = f.read_bytes() if (f is not None and f.exists()) else _bundled_model_bytes(lib, n)
        if not raw:
            continue
        fm = Fmdl(raw)
        for m in fm.meshes:
            if m['material'].startswith(SKIN_MATS[part]) and m['uv']:  # patches rename: thigh_mat.001
                out.append((np.array(fm.positions(m)), np.array(fm.uvs(m)), np.array(fm.faces(m))))
    return out


def uv_mask(meshes, h, w):
    """0/255 where the models' triangles lie in UV (all variants: which thigh shows depends on the
    shorts), a few texels wider so mip-mapping does not pull background in."""
    m = np.zeros((h, w), np.uint8)
    for _v, uv, t in meshes:
        px = np.round(np.stack([uv[:, 0] % 1 * w, uv[:, 1] % 1 * h], 1) * 4).astype(np.int32)
        for tri in px[t]:  # one by one: fillPoly over many polygons is even-odd, overlaps would cut holes
            cv2.fillConvexPoly(m, tri, 255, lineType=cv2.LINE_8, shift=2)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(1, w // 512))


def surface(meshes, part):
    """The meshes a tattoo is laid on: all of them, except that the thigh variants share their UVs (one
    layout, three lengths) - then only the one covering the most of the texture."""
    def uv_area(m):
        _v, uv, t = m
        e1, e2 = uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]
        return float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)
    return [max(meshes, key=uv_area)] if part == 'thigh' and meshes else list(meshes)


def skin_surface(face_dir):
    """[(verts, uvs, tris)] of a built face's skin drawn with face_bsm_alp (face, neck, scalp), so tattoos
    on the face texture wrap round the neck like on the arms. Head shells (hair overlays on the same UVs)
    and hair drawn with a skin material are left out."""
    import portrait
    import hairshape
    return [(p['v'], p['uv'], p['t']) for p in portrait.load_scene(face_dir)
            if p['tex_name'] == 'face_bsm_alp.ftex' and p['material'].startswith('fox_skin_mat')
            and not hairshape.skin_hair(p['material'], p['tex_name'])]


def face_guides(pos):
    """Where the face texture's parts lie, from its texel map (texel_map of skin_surface): [(key, x 0..1,
    y 0..1)] for the face front, the ears (player's right = -x, the layout faces the viewer), the neck
    front / back and the scalp. Keys are Indonesian UI strings (lang.T)."""
    h, w = pos.shape[:2]
    ys, xs = np.nonzero(~np.isnan(pos[..., 0]))
    if not len(ys):
        return []
    p = pos[ys, xs]
    out = []

    def put(key, i):
        out.append((key, float(xs[i] / w), float(ys[i] / h)))
    nose = int(np.argmax(p[:, 2]))
    put('Wajah (depan)', nose)
    band = np.abs(p[:, 1] - p[nose, 1]) < 0.03
    if band.any():
        put('Telinga KANAN pemain', int(np.argmin(np.where(band, p[:, 0], np.inf))))
        put('Telinga KIRI pemain', int(np.argmax(np.where(band, p[:, 0], -np.inf))))
    # the neck 12-16 cm under the nose tip (the mesh's lowest points are the upper chest); its back on
    # the midline (it lies on the texture's left / right edge, the UV seam)
    neck = (p[:, 1] < p[nose, 1] - 0.12) & (p[:, 1] > p[nose, 1] - 0.16)
    if neck.any():
        put('Leher depan', int(np.argmax(np.where(neck, p[:, 2], -np.inf))))
        back = neck & (np.abs(p[:, 0]) < 0.02)
        if back.any():
            put('Leher belakang', int(np.argmin(np.where(back, p[:, 2], np.inf))))
    put('Kulit kepala', int(np.argmax(p[:, 1])))
    return out


def texel_map(meshes, h, w):
    """Per texel of an h x w texture: the 3D point of the model it is drawn on (NaN off the model) and
    the surface normal there - so a tattoo can be laid on the surface and carry on across UV seams."""
    import raster
    import portrait
    vs, uvs, ts, n = [], [], [], 0
    for v, uv, t in meshes:
        vs.append(v)
        uvs.append(uv)
        ts.append(t + n)
        n += len(v)
    v, uv, t = np.vstack(vs), np.vstack(uvs), np.vstack(ts)
    tri, bary = raster.rasterize_fast(uv[:, 0] % 1 * w, uv[:, 1] % 1 * h, np.zeros(len(v)), t, max(h, w))
    tri, bary = tri[:h, :w], bary[:h, :w]
    pos = np.full((h, w, 3), np.nan, np.float32)
    nrm = np.zeros((h, w, 3), np.float32)
    ys, xs = np.nonzero(tri >= 0)
    W = bary[ys, xs][:, :, None]
    pos[ys, xs] = (W * v[t[tri[ys, xs]]]).sum(1)
    vn = portrait.vertex_normals(v, t)
    nn = (W * vn[t[tri[ys, xs]]]).sum(1)
    nrm[ys, xs] = nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12)
    return pos, nrm


def preview_mesh(mask, part, rings=24, around=32):
    """Approximate 3D preview: each arm / leg panel of the layout (left and right half; for arms the
    upper 60%, the hands below are left out) wrapped round a tube whose girth is the panel's width
    at that height. -> [(verts N x 3, uvs N x 2, tris M x 3)], in texture-pixel units."""
    h, w = mask.shape
    rows = int(h * (0.6 if part == 'arm' else 1.0))
    out = []
    for side, (a, b) in enumerate(((0, w // 2), (w // 2, w))):
        ys = np.linspace(0, rows - 1, rings).astype(int)
        spans = []
        for y in ys:
            xs = np.nonzero(mask[y, a:b] > 127)[0]
            spans.append((xs.min() + a, xs.max() + a + 1) if len(xs) > 2 else None)
        ok = [i for i, s in enumerate(spans) if s]
        if len(ok) < 3:
            continue
        x_off = (side - 0.5) * w * 0.55
        verts, uvs = [], []
        for i in ok:
            x0, x1 = spans[i]
            girth = x1 - x0
            r = girth / (2 * np.pi)
            for k in range(around + 1):  # the seam vertex twice: u runs 0..1 round the tube
                t = k / around
                ang = 2 * np.pi * t
                verts.append((x_off + r * np.sin(ang), -ys[i], r * np.cos(ang)))
                uvs.append(((x0 + t * girth) / w, ys[i] / h))
        tris = []
        n = around + 1
        for j in range(len(ok) - 1):
            for k in range(around):
                a0, a1, b0, b1 = j * n + k, j * n + k + 1, (j + 1) * n + k, (j + 1) * n + k + 1
                tris += [(a0, b0, a1), (a1, b0, b1)]
        out.append((np.array(verts, np.float64), np.array(uvs, np.float64), np.array(tris, np.int64)))
    return out


def bake(face_dir, raw_png, layer_path, part, fitcache):
    """GUI save: <part> texture (clean skin in the face's tone + tab 04 layer, if any) into the face folder."""
    import texedit
    f = Path(face_dir) / 'sourceimages' / '#windx11' / PARTS[part]
    raw = np.asarray(Image.open(raw_png).convert('RGBA'))
    layer = texedit.load_layer(layer_path, raw)
    src = json.loads(str(np.load(fitcache)['body_src'])).get(part, '')
    src_p = Path(src) if src else None
    if src_p is None or not src_p.exists():
        fb = _bundled_skin_templates(None).get(part) or []
        if fb:
            src_p = Path(fb[0]['path'])
    tattoo = layer is not None and layer['mask'].any()
    f.write_bytes(_encode(part, src_p.read_bytes(), texedit.composite(raw, layer) if tattoo else raw))
    return f
