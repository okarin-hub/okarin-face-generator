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
"""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

PARTS = {'arm': 'arm_bsm.ftex', 'thigh': 'thigh_bsm.ftex'}
STRIP = ('arm_bsm.ftex', 'arm.ftex', 'thigh_bsm.ftex')
CACHE = 'body_skin.json'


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


def templates(lib, log=print):
    """Clean arm / thigh textures of the library with their skin tone, cached in <lib>/body_skin.json
    (the first time scans every face folder: about a minute)."""
    import ftex
    f = Path(lib) / CACHE
    if f.exists():
        return json.loads(f.read_text(encoding='utf-8'))
    log('body textures: looking for clean arm / thigh textures in the library (once)')
    out = {p: [] for p in PARTS}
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
                rgb = np.asarray(ftex.to_image(t.read_bytes()).convert('RGB'))
            except Exception:
                continue
            dark, lab = describe(rgb, part)
            if dark < 0.002:
                out[part].append({'path': str(t), 'lab': [round(v, 1) for v in lab]})
    f.write_text(json.dumps(out), encoding='utf-8')
    log(f"body textures: {len(out['arm'])} clean arms, {len(out['thigh'])} clean thighs")
    return out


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
        src[part] = best['path']
        layer = texedit.load_layer(texedit.hair_layer_path(out_root, player_id, part), raw)
        if layer is not None and layer['mask'].any():
            (texdir / name).write_bytes(ftex.write_like(data, Image.fromarray(texedit.composite(raw, layer)), convert=True))
            print(f'{part} texture with tattoos written ({name})')
    return src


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
