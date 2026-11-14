"""Per-player arm and thigh textures (tattoos) in the face folder.

The game reads sourceimages/#windx11/arm_bsm.ftex from a player's face folder (about 820 of the
library's faces carry one: arm tattoo packs), thigh_bsm.ftex with the community "Thighmod". Both are
full skin albedo (two arm / leg panels, hands and fingers), so a tattoo needs a skin underneath that
matches the player:

- a base's own arm / thigh texture belongs to that base's player (his tattoos): never copied over;
- the GUI paints on a clean one from the library (no tattoo detail), the one closest to the face's
  skin tone and shifted to it (armraw_<id>.png / thighraw_<id>.png);
- the texture is written into the face folder only when it was painted on (tab 04 layer
  texedit_<id>_arm.npz / _thigh.npz), otherwise the game keeps its own arms and legs.

The arm / leg models are in the game's encrypted data, so the texels they use are found from the
textures themselves: every arm (thigh) texture of one size shares one UV layout - skin panels on a
flat background - so averaging where many library textures are not background gives the layout
(library/body_masks/<part>_<w>x<h>.png). Tab 04 paints only there, and wraps each panel round a
tapered tube for an approximate 3D preview (the real model is not available).
"""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

PARTS = {'arm': 'arm_bsm.ftex', 'thigh': 'thigh_bsm.ftex'}
STRIP = ('arm_bsm.ftex', 'arm.ftex', 'thigh_bsm.ftex')
CACHE = 'body_skin.json'
CACHE_VERSION = 2   # 2: + layout masks
MASKS = 'body_masks'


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
    import texproj
    h, w = tex_rgba.shape[:2]
    u0, u1, v0, v1 = texproj.SKIN_BOX
    return np.median(_lab(tex_rgba[int(v0 * h):int(v1 * h), int(u0 * w):int(u1 * w)]).reshape(-1, 3), axis=0)


def skin_texture(tpl_rgb, tpl_lab, skin_lab, part):
    """The template shifted to the player's skin (Lab offset; its detail stays)."""
    lab = _lab(tpl_rgb) + (np.asarray(skin_lab, np.float32) - np.asarray(tpl_lab, np.float32))
    rgb = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])


def prepare(out, tex_rgba, out_root, player_id, lib):
    """After a build: the base's arm / thigh textures out of the face folder; a clean skin for each part
    saved as <part>raw_<id>.png for tab 04; painted parts written back. -> {part: template path}."""
    import ftex
    import texedit
    texdir = Path(out) / 'sourceimages' / '#windx11'
    for n in STRIP:
        (texdir / n).unlink(missing_ok=True)
    try:
        tpl = templates(lib)
    except OSError as e:
        print(f'body textures skipped: {e}')
        return {}
    skin = face_skin(tex_rgba)
    src = {}
    for part, name in PARTS.items():
        if not tpl.get(part):
            continue
        weight = np.array([0.6, 1.0, 1.0])  # tone (a, b) matters more than brightness for picking
        best = min(tpl[part], key=lambda t: float((((np.array(t['lab']) - skin) * weight) ** 2).sum()))
        try:
            data = Path(best['path']).read_bytes()
            rgb = np.asarray(ftex.to_image(data).convert('RGB'))
        except (OSError, ValueError) as e:
            print(f'{part} texture skipped: {e}')
            continue
        raw = skin_texture(rgb, best['lab'], skin, part)
        Image.fromarray(raw).save(Path(out_root) / f'{part}raw_{player_id}.png')
        Image.fromarray(layout(lib, part, rgb)).save(Path(out_root) / f'{part}mask_{player_id}.png')
        src[part] = best['path']
        layer = texedit.load_layer(texedit.hair_layer_path(out_root, player_id, part), raw)
        if layer is not None and layer['mask'].any():
            (texdir / name).write_bytes(ftex.write_like(data, Image.fromarray(texedit.composite(raw, layer)), convert=True))
            print(f'{part} texture with tattoos written ({name})')
    return src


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
    """GUI save: <part> texture (clean skin + tab 04 layer) into the face folder, or out of it when
    the layer is empty."""
    import ftex
    import texedit
    f = Path(face_dir) / 'sourceimages' / '#windx11' / PARTS[part]
    raw = np.asarray(Image.open(raw_png).convert('RGBA'))
    layer = texedit.load_layer(layer_path, raw)
    if layer is None or not layer['mask'].any():
        f.unlink(missing_ok=True)
        return f
    src = json.loads(str(np.load(fitcache)['body_src']))[part]
    f.write_bytes(ftex.write_like(Path(src).read_bytes(), Image.fromarray(texedit.composite(raw, layer)), convert=True))
    return f
