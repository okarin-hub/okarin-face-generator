"""Photoshop-style edits on face_bsm_alp and the hair strand textures, kept as a layer in UV space.

The layer is an RGB image plus a coverage mask (0..255). The visible texture is
    raw * (1 - mask) + layer * mask
where raw is the freshly generated texture (texraw_<id>.png, before the skin color correction).
Because every Konami-template face shares one UV layout, the same layer still lines up after the
shape is changed and the face regenerated, so edits survive TERAPKAN.

The brush functions work on numpy arrays (GUI editor); bake() writes the result into a built
face folder.

Hair strand textures (tab 04, "Rambut: ..."): one layer per texture, texedit_<id>_<name>.npz beside
hairraw_<id>_<name>.png (the strands before the hair recolor). Every strand texel is shared by
tens of hair cards, so an edit changes every strand drawn from it. The layer remembers which texture
it was painted on (fingerprint): after a change of hair donor it is ignored, not pasted on another atlas.

usage: python texedit.py bake <built face dir> <texraw png> [layer npz|-] [tex opts json|-]
       python texedit.py bakehair <built face dir> <hairraw png> <layer npz> [tex opts json|-]
"""
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


DEFAULT_FACE_LAYERS = ('Kulit / Retouch', 'Jenggot', 'Tato / Bekas Luka')


def new_layer(h, w=None, name='Layer 1', visible=True, opacity=1.0):
    """Empty layer h x w (hair strand textures are not always square, e.g. 2048 x 512)."""
    w = w or h
    return {'rgb': np.zeros((h, w, 3), np.uint8), 'mask': np.zeros((h, w), np.uint8),
            'name': str(name), 'visible': bool(visible), 'opacity': float(np.clip(opacity, 0.0, 1.0))}


def new_stack(h, w=None, names=None):
    """Multi-layer stack (bottom-to-top list of layer dicts)."""
    w = w or h
    names = tuple(names) if names else ('Editan',)
    return [new_layer(h, w, name=n) for n in names]


def flatten_stack(stack, raw_rgba=None):
    """Composite a multi-layer stack (bottom -> top) respecting per-layer visibility & opacity into one
    standard flat layer dict `{'rgb', 'mask'[, 'alpha']}` so `composite(raw, flat)` is mathematically exact."""
    if not stack:
        return None
    if isinstance(stack, dict):
        return stack
    h, w = stack[0]['mask'].shape[:2]
    acc_m = np.zeros((h, w), np.float32)
    acc_pre = np.zeros((h, w, 3), np.float32)
    has_alpha = any(
        'alpha' in L and L.get('visible', True) and float(L.get('opacity', 1.0)) > 0.0 and L['mask'].any()
        for L in stack
    )
    acc_a_pre = np.zeros((h, w), np.float32) if has_alpha else None
    raw_a = (raw_rgba[..., 3].astype(np.float32) if (raw_rgba is not None and raw_rgba.shape[:2] == (h, w) and raw_rgba.shape[2] == 4)
             else np.zeros((h, w), np.float32)) if has_alpha else None
    any_drawn = False
    for L in stack:
        if not L.get('visible', True):
            continue
        op = float(np.clip(L.get('opacity', 1.0), 0.0, 1.0))
        if op <= 0.0 or not L['mask'].any():
            continue
        rgb_l, mask_l = L['rgb'], L['mask']
        if mask_l.shape[:2] != (h, w):
            rgb_l = cv2.resize(rgb_l, (w, h), interpolation=cv2.INTER_AREA)
            mask_l = cv2.resize(mask_l, (w, h), interpolation=cv2.INTER_AREA)
        w_l = (mask_l.astype(np.float32) / 255.0) * op
        inv = 1.0 - w_l
        acc_pre = rgb_l.astype(np.float32) * w_l[..., None] + acc_pre * inv[..., None]
        if has_alpha:
            if 'alpha' in L:
                al = L['alpha']
                if al.shape[:2] != (h, w):
                    al = cv2.resize(al, (w, h), interpolation=cv2.INTER_AREA)
                al = al.astype(np.float32)
            else:
                al = raw_a
            acc_a_pre = al * w_l + acc_a_pre * inv
        acc_m = w_l + acc_m * inv
        any_drawn = True
    out = {'rgb': np.zeros((h, w, 3), np.uint8), 'mask': np.zeros((h, w), np.uint8)}
    if any_drawn:
        safe = np.maximum(acc_m, 1e-6)
        out['rgb'] = np.where(acc_m[..., None] > 1e-6, np.clip(acc_pre / safe[..., None] + 0.5, 0, 255), 0).astype(np.uint8)
        out['mask'] = np.clip(acc_m * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if has_alpha:
            out['alpha'] = np.where(acc_m > 1e-6, np.clip(acc_a_pre / safe + 0.5, 0, 255), 0).astype(np.uint8)
    return out


def load_layer(path, raw=None):
    """Saved layer, or None; with raw (the texture it goes on): None too when it was painted on another
    texture (save_layer's fingerprint)."""
    if not path or not Path(path).exists():
        return None
    z = np.load(path)
    if raw is not None and 'key' in z and str(z['key']) != fingerprint(raw):
        return None
    layer = {'rgb': z['rgb'], 'mask': z['mask']}
    if 'alpha' in z:
        layer['alpha'] = z['alpha']
    return layer


def load_stack(path, raw=None, default_names=None):
    """Load a multi-layer stack from .npz (backward-compatible with legacy single-layer .npz files)."""
    if not path or not Path(path).exists():
        return None
    z = np.load(path)
    if raw is not None and 'key' in z and str(z['key']) != fingerprint(raw):
        return None
    if 'layers_meta' in z:
        meta = json.loads(str(z['layers_meta']))
        stack = []
        for i, m in enumerate(meta):
            rk, mk = f'layer_{i}_rgb', f'layer_{i}_mask'
            if rk not in z or mk not in z:
                continue
            item = {
                'name': str(m.get('name', f'Layer {i + 1}')),
                'visible': bool(m.get('visible', True)),
                'opacity': float(np.clip(m.get('opacity', 1.0), 0.0, 1.0)),
                'rgb': z[rk].copy(),
                'mask': z[mk].copy(),
            }
            ak = f'layer_{i}_alpha'
            if ak in z:
                item['alpha'] = z[ak].copy()
            stack.append(item)
        if stack:
            return stack
    # Legacy single-layer file: wrap cleanly into first slot of default_names
    h, w = z['mask'].shape[:2]
    names = tuple(default_names) if default_names else ('Editan',)
    first = {
        'name': names[0], 'visible': True, 'opacity': 1.0,
        'rgb': z['rgb'].copy(), 'mask': z['mask'].copy(),
    }
    if 'alpha' in z:
        first['alpha'] = z['alpha'].copy()
    return [first] + [new_layer(h, w, name=n) for n in names[1:]]


def save_layer(path, layer, raw=None):
    """Save either a single flat layer dict OR a multi-layer stack list.
    Always writes top-level flattened `rgb`/`mask` (+ `alpha`) so `fit.py` & `texedit.bake` work seamlessly."""
    if isinstance(layer, list):
        return save_stack(path, layer, raw=raw)
    extra = {} if raw is None else {'key': fingerprint(raw)}
    if 'alpha' in layer:  # a beard preset sets the hair mask too (the game's shells draw beard fuzz from it)
        extra['alpha'] = layer['alpha']
    np.savez_compressed(path, rgb=layer['rgb'], mask=layer['mask'], **extra)


def save_stack(path, stack, raw=None):
    """Save multi-layer stack alongside its flattened composite in a single compressed .npz file."""
    flat = flatten_stack(stack, raw)
    extra = {} if raw is None else {'key': fingerprint(raw)}
    if 'alpha' in flat:
        extra['alpha'] = flat['alpha']
    meta = [{'name': str(L.get('name', f'Layer {i + 1}')),
             'visible': bool(L.get('visible', True)),
             'opacity': float(np.clip(L.get('opacity', 1.0), 0.0, 1.0))}
            for i, L in enumerate(stack)]
    extra['layers_meta'] = json.dumps(meta)
    for i, L in enumerate(stack):
        extra[f'layer_{i}_rgb'] = L['rgb']
        extra[f'layer_{i}_mask'] = L['mask']
        if 'alpha' in L:
            extra[f'layer_{i}_alpha'] = L['alpha']
    np.savez_compressed(path, rgb=flat['rgb'], mask=flat['mask'], **extra)


def fingerprint(rgba):
    """Short id of a texture's content (same donor texture -> same id)."""
    small = cv2.resize(np.ascontiguousarray(rgba), (64, 64), interpolation=cv2.INTER_AREA)
    return hashlib.sha1(small.tobytes()).hexdigest()[:16]


def hair_layer_path(out_root, player_id, name):
    return Path(out_root) / f'texedit_{player_id}_{name}.npz'


def final_hair(raw_rgba, layer, tex_opts, name, split=False):
    """A strand texture as it goes in game: recolored with the hair colors (texproj), then the tab 04
    edits on top, so a painted color stays the color that was painted (painting before the recolor
    turned a pink headband blue under a hair hue shift)."""
    import texproj
    return composite(texproj.recolor_hair_texture(raw_rgba, tex_opts, texproj.strand_part(name), split), layer)


def split_atlases(fitcache):
    """Strand atlases fit.split_atlas doubled for this build (fitcache beard_split)."""
    try:
        return set(np.load(fitcache)['beard_split'].tolist())
    except (OSError, KeyError):
        return set()


def composite(raw_rgba, layer):
    """raw RGBA (any size) + layer -> RGBA; the alpha (hair mask) stays the raw one."""
    if layer is None or not layer['mask'].any():
        return raw_rgba
    h, w_ = raw_rgba.shape[:2]
    rgb, m = layer['rgb'], layer['mask']
    if rgb.shape[:2] != (h, w_):
        rgb = cv2.resize(rgb, (w_, h), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (w_, h), interpolation=cv2.INTER_AREA)
    w = m[..., None].astype(np.float32) / 255
    out = raw_rgba.copy()
    out[:, :, :3] = np.clip(raw_rgba[:, :, :3] * (1 - w) + rgb * w + 0.5, 0, 255).astype(np.uint8)
    if 'alpha' in layer and raw_rgba.shape[2] == 4:
        a = layer['alpha']
        if a.shape != (h, w_):
            a = cv2.resize(a, (w_, h), interpolation=cv2.INTER_AREA)
        out[:, :, 3] = np.clip(raw_rgba[:, :, 3] * (1 - w[..., 0]) + a * w[..., 0] + 0.5, 0, 255).astype(np.uint8)
    return out


def push_pull(val, wt):
    """Fill val (HxWxC) everywhere from the texels where wt (0..1) is set: weighted pyramid down to
    a few texels, then back up, each level keeping its own data where it has weight. A smooth
    membrane-like fill that meets the known texels exactly at their border."""
    h, w = wt.shape
    if min(h, w) <= 4:
        tot = wt.sum()
        return np.broadcast_to((val * wt[..., None]).sum((0, 1)) / max(tot, 1e-6), val.shape).copy()
    half = (max(1, w // 2), max(1, h // 2))
    ws = cv2.resize(wt, half, interpolation=cv2.INTER_AREA)
    vs = cv2.resize(val * wt[..., None], half, interpolation=cv2.INTER_AREA) / np.maximum(ws, 1e-6)[..., None]
    coarse = cv2.resize(push_pull(vs, np.clip(ws * 4, 0, 1)), (w, h), interpolation=cv2.INTER_LINEAR)
    k = np.clip(wt, 0, 1)[..., None]
    return val * k + coarse * (1 - k)


def relative_light(rgb, reg, seen=None):
    """Brightness per texel relative to the cheeks (1 = cheek skin): the texels outside the beard area reg
    (and, with seen, inside the photo's coverage)."""
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    cheek = (reg < 0.05) & (lum > 40)
    if seen is not None:
        cheek &= seen > 0.5
    ref = np.percentile(lum[cheek], 60) if cheek.sum() > 100 else np.percentile(lum, 80)
    return lum / max(ref, 1.0)


def darkness(rgb, reg, seen=None):
    """0..1 per texel: how much darker than the cheeks (0 = skin, 1 = a dense dark beard)."""
    return np.clip((0.92 - relative_light(rgb, reg, seen)) / 0.25, 0, 1)


def beard_preset(layer, raw_rgba, donor, region, box, amount, base_rgba=None, guide=None):
    """A library beard (beard.build_presets) put on the face layer in place of the face's own beard.
    donor: RGBA crop of the donor's face_bsm_alp (alpha = its beard only) and region: 0..1 beard area of the
    template layout, both for the UV box (u0, v0, u1, v1); amount: thickness (1 = as on the donor, up to 1.5).
    Inside the region the face's own hair mask (its painted / photo beard) gives way to its skin, filled in
    from around it; the donor's strands go on as their darkness relative to the donor's own skin, so the
    beard takes this face's tone. base_rgba (the base face's own, beard-free skin): the skin under the old
    beard is that, in this face's colour, so it keeps pores. guide (photo rgb, photo coverage, strand detail
    or None; full texture size): where the photo sees the face, the beard's shape and darkness are the photo's
    and only the strands (and their colour) come from the donor - from the library strand detail where the
    donor has no beard there; elsewhere the donor's beard. Changes the layer in place; returns the touched
    box (x0, y0, x1, y1)."""
    h, w = layer['mask'].shape
    x0, y0, x1, y1 = (int(round(box[0] * w)), int(round(box[1] * h)), int(round(box[2] * w)), int(round(box[3] * h)))
    size = (x1 - x0, y1 - y0)
    d = cv2.resize(donor, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    reg = cv2.resize(region, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    # the area's top is the sideburns, cut where the temple hair starts: fade it in, so neither the beard nor
    # the clearing of the old beard ends on a straight line through the hair
    fade = max(int(0.12 * size[1]), 1)
    reg = reg * np.clip(np.arange(size[1], dtype=np.float32) / fade, 0, 1)[:, None] ** 1.5
    raw = raw_rgba if raw_rgba.shape[:2] == (h, w) else cv2.resize(raw_rgba, (w, h), interpolation=cv2.INTER_AREA)
    if 'alpha' not in layer:  # untouched texels keep the generated hair mask (brows, scalp)
        layer['alpha'] = raw[:, :, 3].copy() if raw.shape[2] == 4 else np.zeros((h, w), np.uint8)
    m0 = layer['mask'][y0:y1, x0:x1].astype(np.float32)[..., None] / 255
    r = raw[y0:y1, x0:x1].astype(np.float32)
    vis = r[..., :3] * (1 - m0) + layer['rgb'][y0:y1, x0:x1] * m0                 # as it shows now
    alpha_now = r[..., 3] * (1 - m0[..., 0]) + layer['alpha'][y0:y1, x0:x1] * m0[..., 0] if r.shape[2] == 4 \
        else np.zeros(size[::-1], np.float32)
    # the donor's beard: its hair mask, or clearly darker than its cheeks (Konami's mask often covers only
    # part of the painted beard, e.g. just the jaw line)
    # the donor's strands fade out towards the edge of the area (in front of the ear: never onto it), not cut
    e = max(int(h / 80), 1)
    reg_soft = cv2.GaussianBlur(cv2.erode(reg, np.ones((2 * e + 1, 2 * e + 1), np.float32)), (0, 0), max(h / 80, 2))
    d_dark = darkness(d[..., :3], reg) * reg_soft
    a_d = np.maximum(d[..., 3] / 255 * reg_soft, cv2.GaussianBlur(d_dark, (0, 0), 1.0))
    hair_a = np.maximum(d[..., 3] / 255, np.clip((d_dark - 0.3) / 0.4, 0, 1))    # fuzz only where clearly beard
    # the face's own beard, the same way (a photo beard is not always marked)
    own = reg * np.maximum(alpha_now / 255, cv2.GaussianBlur(darkness(vis, reg), (0, 0), 1.5))
    sw = np.clip(1 - 3 * own, 0, 1) * (1 - reg * (a_d > 0.1))                    # trusted skin
    skin = push_pull(vis, sw)
    if base_rgba is not None:  # the base's pores, in this face's colour (low frequencies from around)
        b = base_rgba if base_rgba.shape[:2] == (h, w) else cv2.resize(base_rgba, (w, h), interpolation=cv2.INTER_AREA)
        b = b[y0:y1, x0:x1, :3].astype(np.float32)
        sig = max(h / 128, 2)
        low = lambda x: cv2.GaussianBlur(push_pull(x, sw), (0, 0), sig)  # noqa: E731
        skin = b * low(vis) / np.maximum(low(b), 1)
    d_skin = push_pull(d[..., :3], (a_d < 0.15).astype(np.float32))
    ratio = np.clip(d[..., :3] / np.maximum(d_skin, 1), 0.03, 1.5)
    cover = a_d
    if guide is None:
        ratio = ratio ** float(amount)
    else:  # the photo's beard (shape, darkness) where it sees the face, with the donor's strands
        def part(x):
            x = x if x.shape[:2] == (h, w) else cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
            return x[y0:y1, x0:x1].astype(np.float32)
        g_rgb, g_seen = part(guide[0][..., :3]), part(guide[1])
        sig = max(h / 170, 2)
        blur = lambda x: cv2.GaussianBlur(x, (0, 0), sig)  # noqa: E731
        # the photo's beard may reach higher up the cheek than the library's usual outline: a wider, soft area
        grow = max(int(h / 60), 1)
        wide = cv2.GaussianBlur(cv2.dilate(reg, np.ones((2 * grow + 1, 2 * grow + 1), np.float32)), (0, 0), max(h / 100, 2))
        yy, xx = np.mgrid[0:wide.shape[0], 0:wide.shape[1]]
        border = np.minimum.reduce([yy, xx, wide.shape[0] - 1 - yy, wide.shape[1] - 1 - xx])
        wide *= np.clip(border / (3 * grow), 0, 1)   # zero at the box's edges: nothing is cut along them
        # where the photo stops (towards the ears) it hands over to the donor gradually: a narrow hand-over
        # showed as a straight line down the sideburn
        seen = cv2.GaussianBlur(np.clip((g_seen - 0.4) / 0.4, 0, 1), (0, 0), max(h / 60, 3)) * wide
        allow = part(guide[3]) if len(guide) > 3 and guide[3] is not None else None
        rel = relative_light(g_rgb, reg, g_seen)
        # a goatee: a little darker than the cheeks is shading (jaw shadow, skin texture, acne marks), not beard;
        # a full beard keeps its thinner cheek part (the strict reading left pale patches by the mouth corners)
        s_photo = np.clip((0.9 - rel) / 0.5 if allow is not None else (1 - rel) / 0.55, 0, 1) * wide
        # a beard is near symmetric; one side read denser (side light, a slightly turned head): where the photo
        # sees both sides, each side takes the mean of the two (the box is centred on the face's mirror line)
        both = np.minimum(seen, seen[:, ::-1])
        s_photo = s_photo + ((s_photo + s_photo[:, ::-1]) / 2 - s_photo) * both
        lum_r = ratio @ np.array([0.299, 0.587, 0.114], np.float32)
        s_donor = np.clip((1 - blur(lum_r)) / 0.7 * float(amount), 0, 1) * reg_soft
        if allow is not None:  # a goatee: only where the photo's own reading painted (chin, moustache)
            s_donor = s_donor * 0
        # out of the photo's sight: the donor's beard, or the beard painted from the photo (beard.paint: the
        # sideburns it read, the jaw sides) where that is darker - a stubble donor must not drop the sideburns
        s_paint = np.clip((1 - relative_light(vis, reg)) / 0.55, 0, 1) * reg_soft   # not the scalp hair above
        S = seen * blur(s_photo) + (1 - seen) * np.maximum(s_donor, blur(s_paint))  # how dark the beard is
        k = max(int(h / 80), 1)  # no light holes inside the beard (a lit jaw edge in the photo), then smooth
        S = cv2.morphologyEx(S, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        S = cv2.GaussianBlur(S, (0, 0), max(h / 200, 1.5))
        if allow is not None:  # (cheek creases and acne marks read a little dark too)
            S = S * allow
        strong = np.clip(blur(a_d) / 0.3, 0, 1)                                   # the donor has beard here
        detail = lum_r / np.maximum(blur(lum_r), 0.05)                             # its strands, around 1
        if guide[2] is not None:  # the library's clearest strands too: a fine stubble donor alone looks smudged
            lib_d = np.clip(part(guide[2]), 0.3, 2.5)
            detail = np.where(strong > 0, detail, 1) ** strong * lib_d ** (1 - 0.5 * strong)
        detail = np.clip(detail, 0.2, 2.5) ** (0.6 + 0.8 * S)                     # crisper where the beard is dense
        chroma = 1 + (cv2.GaussianBlur(ratio / np.maximum(lum_r, 0.03)[..., None], (0, 0), sig) - 1) * strong[..., None]
        ratio = np.clip(chroma * ((1 - 0.85 * S) * detail)[..., None], 0.03, 1.5)  # a dense beard nearly black
        cover = np.clip(S / 0.3, 0, 1) ** 0.7                                     # a gentle edge, not a step
        hair_a = np.maximum(hair_a * (1 - seen), np.clip((S - 0.25) / 0.3, 0, 1))
    target = skin * (1 + (ratio - 1) * cover[..., None])
    clear = cv2.GaussianBlur(np.clip(own * 2, 0, 1), (0, 0), max(h / 160, 2)) * reg   # soft edge: no patch on the cheek
    mn = np.clip(np.maximum(cover, clear), 0, 1)                                  # where the layer takes over
    shown = vis * (1 - mn[..., None]) + target * mn[..., None]
    if guide is not None:  # where the photo sees: its own skin around the beard (not base skin, not paint)
        under = vis * (1 - clear[..., None]) + skin * clear[..., None]
        bg = g_rgb * seen[..., None] + under * (1 - seen[..., None])
        shown = bg * (1 - cover[..., None]) + target * cover[..., None]
        mn = np.clip(np.maximum(mn, seen), 0, 1)
        shown = vis * (1 - mn[..., None]) + shown * mn[..., None]
    M = np.maximum(m0[..., 0], mn)
    # composite = raw * (1 - M) + layer * M  ->  layer = (shown - raw * (1 - M)) / M
    lay = (shown - r[..., :3] * (1 - M[..., None])) / np.maximum(M, 1e-3)[..., None]
    layer['rgb'][y0:y1, x0:x1] = np.where(M[..., None] > 1e-3, np.clip(lay + 0.5, 0, 255), layer['rgb'][y0:y1, x0:x1])
    a_new = alpha_now * (1 - reg) + reg * 255 * hair_a * min(float(amount), 1.0)
    a_lay = (a_new - (r[..., 3] if r.shape[2] == 4 else 0) * (1 - M)) / np.maximum(M, 1e-3)
    layer['alpha'][y0:y1, x0:x1] = np.where(M > 1e-3, np.clip(a_lay + 0.5, 0, 255), layer['alpha'][y0:y1, x0:x1])
    layer['mask'][y0:y1, x0:x1] = np.clip(M * 255 + 0.5, 0, 255).astype(np.uint8)
    return x0, y0, x1, y1


# ---- brushes: all take the dab centre (x, y) in texels and return the touched box -------------

def footprint(radius, hardness):
    """Weights (2r+1)^2: 1 in the hard core, smooth falloff to the edge."""
    r = max(int(radius), 1)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    d = np.sqrt(xx ** 2 + yy ** 2) / r
    core = np.clip(hardness, 0, 0.99)
    t = np.clip((1 - d) / (1 - core), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def _box(x, y, r, shape):
    x0, y0 = max(int(x) - r, 0), max(int(y) - r, 0)
    x1, y1 = min(int(x) + r + 1, shape[1]), min(int(y) + r + 1, shape[0])
    return x0, y0, x1, y1


def _apply(layer, box, src_rgb, w, x, y, r, clip=None):
    """Blend src_rgb (box-sized) into the layer with weights w (full footprint, cropped here)."""
    x0, y0, x1, y1 = box
    fw = w[y0 - (int(y) - r):y1 - (int(y) - r), x0 - (int(x) - r):x1 - (int(x) - r)]
    if clip is not None:  # only texels the model uses (arm / thigh layouts)
        fw = fw * clip[y0:y1, x0:x1]
    lr = layer['rgb'][y0:y1, x0:x1].astype(np.float32)
    lm = layer['mask'][y0:y1, x0:x1].astype(np.float32) / 255
    # paint over what is visible: unpainted texels contribute the source fully
    new_m = lm + (1 - lm) * fw
    blend = np.where(new_m[..., None] > 1e-6,
                     (lr * lm[..., None] * (1 - fw[..., None]) + src_rgb * fw[..., None]) / np.maximum(new_m, 1e-6)[..., None],
                     lr)
    layer['rgb'][y0:y1, x0:x1] = np.clip(blend + 0.5, 0, 255).astype(np.uint8)
    layer['mask'][y0:y1, x0:x1] = np.clip(new_m * 255 + 0.5, 0, 255).astype(np.uint8)


def tattoo_image(img):
    """A tattoo picture as RGBA ink: its own transparency, or (no transparent pixels: a drawing on paper)
    the background taken out - its colour is the picture's border (white, grey, cream, any), ink is
    what differs from it (by colour, so coloured ink stays too)."""
    img = np.asarray(img.convert('RGBA')).copy()
    if (img[:, :, 3] < 250).mean() < 0.01:
        lab = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        b = max(2, min(img.shape[:2]) // 100)
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
        img[:, :, 3] = np.clip((dist - 10) * 6, 0, 255).astype(np.uint8)   # paper grain / jpeg noise stays clear
    return img


def stamp(layer, visible, img, x, y, size, angle, opacity, clip=None):
    """size: (width, height) in texels."""
    """Tattoo picture `img` (RGBA, tattoo_image) centred at (x, y), its longer side `size` texels, turned
    `angle` degrees counter-clockwise. Ink multiplies the skin under it (pores and shading show through,
    as real ink does). Returns the touched box or None."""
    ih, iw = img.shape[:2]
    h, w = layer['mask'].shape
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))   # counter-clockwise, as cv2 turns
    A = np.array([[c, s], [-s, c]]) @ np.diag([size[0] / iw, size[1] / ih])
    M = np.hstack([A, (np.array([x, y]) - A @ (iw / 2, ih / 2))[:, None]])
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    a = warped[:, :, 3].astype(np.float32) / 255 * opacity
    if clip is not None:  # cut off where the model has no surface
        a = a * clip
    ys, xs = np.nonzero(a > 0.004)
    if not len(ys):
        return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    fw = a[y0:y1, x0:x1]
    src = visible[y0:y1, x0:x1].astype(np.float32) * warped[y0:y1, x0:x1, :3].astype(np.float32) / 255
    lr = layer['rgb'][y0:y1, x0:x1].astype(np.float32)
    lm = layer['mask'][y0:y1, x0:x1].astype(np.float32) / 255
    new_m = lm + (1 - lm) * fw
    blend = np.where(new_m[..., None] > 1e-6,
                     (lr * lm[..., None] * (1 - fw[..., None]) + src * fw[..., None]) / np.maximum(new_m, 1e-6)[..., None], lr)
    layer['rgb'][y0:y1, x0:x1] = np.clip(blend + 0.5, 0, 255).astype(np.uint8)
    layer['mask'][y0:y1, x0:x1] = np.clip(new_m * 255 + 0.5, 0, 255).astype(np.uint8)
    return int(x0), int(y0), int(x1), int(y1)


_SURF = {}


def _surface_points(pos):
    """(rows, cols, points float32, sample float64 <= 300k for the section fits, grid) of the texels on the
    model, computed once per texel map (body.texel_map) and kept for the next clicks."""
    key = id(pos)
    hit = _SURF.get(key)
    if hit is None or hit[0] is not pos:
        vy, vx = np.nonzero(~np.isnan(pos[..., 0]))
        pv = pos[vy, vx].astype(np.float32)
        sample = pv[::len(pv) // 300000 + 1].astype(np.float64) if len(pv) > 300000 else pv.astype(np.float64)
        cell = np.floor(pv / GRID).astype(np.int64)  # 2 cm cells, sorted: nearby points by a few lookups
        lo = cell.min(0)
        dims = cell.max(0) - lo + 1
        code = ((cell[:, 0] - lo[0]) * dims[1] + (cell[:, 1] - lo[1])) * dims[2] + (cell[:, 2] - lo[2])
        order = np.argsort(code, kind='stable')
        if len(_SURF) > 4:
            _SURF.clear()
        hit = _SURF[key] = (pos, vy, vx, pv, sample, (order, code[order], lo, dims))
    return hit[1:]


GRID = 0.02


def _near(pv, grid, p0, lim):
    """Indices of points within lim of p0, looking only at the grid cells round it."""
    order, codes, lo, dims = grid
    c0 = np.floor((p0 - lim) / GRID).astype(np.int64) - lo
    c1 = np.floor((p0 + lim) / GRID).astype(np.int64) - lo
    c0, c1 = np.maximum(c0, 0), np.minimum(c1, dims - 1)
    if (c1 < c0).any():
        return np.zeros(0, np.int64)
    ix, iy, iz = np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(c0, c1)], indexing='ij')
    q = ((ix * dims[1] + iy) * dims[2] + iz).ravel()
    a, b = np.searchsorted(codes, q, 'left'), np.searchsorted(codes, q, 'right')
    keep = b > a
    if not keep.any():
        return np.zeros(0, np.int64)
    idx = order[np.concatenate([np.arange(x, y) for x, y in zip(a[keep], b[keep])])]
    return idx[((pv[idx] - p0.astype(np.float32)) ** 2).sum(1) < lim * lim]


def decal(layer, visible, img, x, y, size, angle, opacity, tmap, clip=None, back=False):
    """Tattoo laid on the 3D surface (tmap = body.texel_map: texel -> point, normal) instead of the flat
    texture: centred on the surface point under (x, y), `size` texels across there, upright along the
    texture's own up; every texel whose point falls under the picture takes it - also on the far side of
    a UV seam, so a tattoo wraps round an arm or a leg. Points facing away (the other side of a limb)
    are left out. back: also on the far side, both fitted to half the girth there (a full ring from a
    front-only design). Returns the box of the touched texels or None."""
    pos, nrm = tmap
    h, w = pos.shape[:2]
    xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
    p0, n0 = pos[yi, xi].astype(np.float64), nrm[yi, xi].astype(np.float64)
    if np.isnan(p0).any():
        return None

    def along(dx, dy):  # surface direction of +x / +y in the texture at the click (seams: shorter steps)
        for d in (4, 2, 1):
            a = pos[np.clip(yi - dy * d, 0, h - 1), np.clip(xi - dx * d, 0, w - 1)]
            b = pos[np.clip(yi + dy * d, 0, h - 1), np.clip(xi + dx * d, 0, w - 1)]
            if not (np.isnan(a).any() or np.isnan(b).any()):
                return (b - a).astype(np.float64) / (2 * d)
        return None
    gx, gy = along(1, 0), along(0, 1)
    if gx is None or gy is None:
        return None
    texel = (np.linalg.norm(gx) + np.linalg.norm(gy)) / 2          # surface length of one texel
    right = gx - n0 * (gx @ n0)
    right /= np.linalg.norm(right) + 1e-12
    down = np.cross(n0, right)
    if down @ gy < 0:                                              # keep the texture's handedness
        down = -down
    # wrapped round the limb, not projected on a plane (that cut off whatever reached round the side).
    # The cylinder: its radius first from how fast the normal turns sideways (a fallback), then the limb's
    # own - circles fitted to cross-sections of the model at the click and 2.5 cm either side give the
    # centre, the radius and the axis (through the section centres), so an angled forearm or a sloping
    # throat is wrapped along itself, not along the texture's local down (that bent the wrap at an elbow)
    dn = None
    for d in (4, 2, 1):
        a, b = nrm[yi, np.clip(xi - d, 0, w - 1)], nrm[yi, np.clip(xi + d, 0, w - 1)]
        if (a != 0).any() and (b != 0).any():
            dn = np.linalg.norm(b - a) / (2 * d)
            break
    radius = float(np.clip(texel / max(dn or 0, 1e-9), 0.02, 0.5))   # metres; flat parts -> wide cylinder
    centre = p0 - n0 * radius
    e0, e1 = n0, right                                              # angle 0 at the click, + to the right
    vy, vx, PV, P, grid = _surface_points(pos)  # cached per texel map: the model's texels as points

    def section(point, axis, seed, r):
        """Circle through the model's cross-section at `point` (plane normal = axis), fitted round `seed`
        (not the other leg / arm) -> (centre, radius) or None."""
        slab = P[np.abs((P - point) @ axis) < 0.005]
        b1 = (point - seed) - axis * ((point - seed) @ axis)
        if np.linalg.norm(b1) < 1e-6:
            return None
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(axis, b1)
        u, v = (slab - seed) @ b1, (slab - seed) @ b2
        c, ok = np.zeros(2), False
        for reach_ in (1.6, 1.4, 1.4, 1.4):
            sel = np.hypot(u - c[0], v - c[1]) < reach_ * r
            if sel.sum() < 30:
                break
            D, E, F = np.linalg.lstsq(np.stack([u[sel], v[sel], np.ones(sel.sum())], 1), -(u[sel] ** 2 + v[sel] ** 2),
                                      rcond=None)[0]
            r_new = float(np.sqrt(max(D * D / 4 + E * E / 4 - F, 0)))
            if not 0.015 < r_new < 0.3:
                break
            c, r, ok = np.array([-D / 2, -E / 2]), r_new, True
        return (seed + b1 * c[0] + b2 * c[1], r) if ok else None
    i = int(np.argmax(np.abs(down)))
    axis = np.eye(3)[i] * np.sign(down[i])                          # start: the world axis nearest down
    # the fit starts from a limb-sized circle: the normal-turn guess comes out far too wide on a thigh at full
    # resolution (0.14 m: the circle took in both legs, centred between them, and inked the inner thigh too)
    r0 = float(np.clip(radius, 0.04, 0.08))
    here = section(p0, axis, p0 - n0 * r0, r0)
    if here:
        for _ in range(3):  # the axis through the section centres either side (one side at a wrist / chin)
            c0, r0 = here
            ends = [section(p0 + axis * s, axis, c0 + axis * s, r0) for s in (-0.025, 0.025)]
            pts = [e[0] for e in ends if e] + ([c0] if None in ends else [])
            if len(pts) < 2:
                break
            new = pts[-1] - pts[0]
            if np.linalg.norm(new) < 1e-6:
                break
            new /= np.linalg.norm(new)
            axis = new if new @ axis > 0 else -new
            here = section(p0, axis, c0, r0) or here
        centre, radius = here
        down = axis if axis @ down > 0 else -axis
        e0 = (p0 - centre) - down * ((p0 - centre) @ down)
        e0 /= np.linalg.norm(e0) + 1e-12
        e1 = np.cross(down, e0)
        if e1 @ right < 0:
            e1 = -e1
    ih, iw = img.shape[:2]
    if back:  # front + the same on the far side: each exactly half way round, so they meet at the sides
        half = np.pi * radius / texel
        size = (half, half * size[1] / size[0])
    kx, ky = size[0] * texel / iw, size[1] * texel / ih            # surface length of one picture pixel
    reach = max(size) * texel
    # only the model's points near the click (the far side too for a ring): the rest of the texture never
    # takes ink, and working on all of it (4M texels) made every click / hover preview slow
    lim = np.hypot(reach, 2.2 * radius) if back else reach + 0.5 * radius
    cand = _near(PV, grid, p0, lim)
    q = PV[cand].astype(np.float64) - centre
    along = q @ down
    radial = q - along[:, None] * down
    dist = np.linalg.norm(radial, axis=1)
    theta = np.arctan2(radial @ e1, radial @ e0)                    # angle round the axis, 0 at the click
    t = np.radians(angle)                                          # counter-clockwise, like stamp()
    boxes = []
    for turn in ((0.0, np.pi) if back else (0.0,)):
        th = (theta - turn + np.pi) % (2 * np.pi) - np.pi           # wrapped to -pi..pi
        around = th * (radius if back else dist)                    # arc length round the axis
        near = np.nonzero((np.abs(along) < reach) & (dist < 1.8 * radius) & (np.abs(around) < reach))[0]
        if not len(near):
            continue
        ys, xs = vy[cand[near]], vx[cand[near]]
        s, d_ = around[near], along[near]
        u = (np.cos(t) * s - np.sin(t) * d_) / kx + iw / 2
        v = (np.sin(t) * s + np.cos(t) * d_) / ky + ih / 2
        ok = (u >= 0) & (u < iw - 1) & (v >= 0) & (v < ih - 1)
        ys, xs, u, v = ys[ok], xs[ok], u[ok], v[ok]
        if not len(ys):
            continue
        n, cols = len(u), 4096  # remap maps must stay under 32767 per side: lay the samples out in rows
        pad = -n % cols
        mu = np.pad(u.astype(np.float32), (0, pad)).reshape(-1, cols)
        mv = np.pad(v.astype(np.float32), (0, pad)).reshape(-1, cols)
        ink = cv2.remap(img, mu, mv, cv2.INTER_LINEAR).reshape(-1, img.shape[2])[:n].astype(np.float32)
        fw = ink[:, 3] / 255 * opacity
        if clip is not None:
            fw = fw * clip[ys, xs]
        src = visible[ys, xs].astype(np.float32) * ink[:, :3] / 255
        lr = layer['rgb'][ys, xs].astype(np.float32)
        lm = layer['mask'][ys, xs].astype(np.float32) / 255
        new_m = lm + (1 - lm) * fw
        blend = np.where(new_m[:, None] > 1e-6,
                         (lr * lm[:, None] * (1 - fw[:, None]) + src * fw[:, None]) / np.maximum(new_m, 1e-6)[:, None], lr)
        layer['rgb'][ys, xs] = np.clip(blend + 0.5, 0, 255).astype(np.uint8)
        layer['mask'][ys, xs] = np.clip(new_m * 255 + 0.5, 0, 255).astype(np.uint8)
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    if not boxes:
        return None
    b = np.array(boxes)
    return int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())


def dab(layer, visible, tool, x, y, radius, hardness, opacity, color=None, offset=None, base=None, clip=None):
    """One brush dab. visible = current composited RGB (HxWx3 uint8). Returns the touched box."""
    size = layer['mask'].shape
    r = max(int(radius), 1)
    w = footprint(r, hardness) * opacity
    box = _box(x, y, r, size)
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return None
    if tool == 'restore':  # erase edits -> back to the generated texture
        fw = w[y0 - (int(y) - r):y1 - (int(y) - r), x0 - (int(x) - r):x1 - (int(x) - r)]
        m = layer['mask'][y0:y1, x0:x1].astype(np.float32) * (1 - fw)
        layer['mask'][y0:y1, x0:x1] = np.clip(m + 0.5, 0, 255).astype(np.uint8)
        return box
    if tool == 'clone':
        dx, dy = offset
        sx0, sy0 = x0 + dx, y0 + dy
        if sx0 < 0 or sy0 < 0 or sx0 + (x1 - x0) > size[1] or sy0 + (y1 - y0) > size[0]:
            return None
        src = visible[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
    elif tool == 'smooth':
        pad = r
        bx0, by0, bx1, by1 = _box(x, y, r + pad, size)
        region = cv2.GaussianBlur(visible[by0:by1, bx0:bx1].astype(np.float32), (0, 0), max(r / 3, 1))
        src = region[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
    elif tool == 'color':
        src = np.broadcast_to(np.array(color, np.float32), (y1 - y0, x1 - x0, 3))
    elif tool == 'base':  # skin of the base face (no photo) at the same texels
        src = base[y0:y1, x0:x1, :3].astype(np.float32)
    else:
        raise ValueError(tool)
    _apply(layer, box, src, w, x, y, r, clip)
    return box


def bake(face_dir, raw_png, layer_path=None, tex_opts=None):
    """Write raw (recolored with texproj.adjust + aging first, then Tab 04 edits on top so painted colors stay
    exact and 2D Edit Texture matches 3D & Preview 100%) into <face_dir>/sourceimages face_bsm_alp.ftex,
    and update face_nrm.ftex from nrmraw_<id>.png when present so 3D aging wrinkles match albedo."""
    import aging
    import ftex
    import texproj
    raw_p = Path(raw_png)
    raw = np.asarray(Image.open(raw_p).convert('RGBA'))
    masks = texproj.load_masks(raw_p.with_name(raw_p.stem.replace('texraw_', 'fitcache_') + '.npz'))
    tex = composite(texproj.adjust(raw, tex_opts, masks), load_layer(layer_path))
    si = Path(face_dir) / 'sourceimages' / '#windx11'
    f = si / 'face_bsm_alp.ftex'
    f.write_bytes(ftex.write_like(f.read_bytes(), Image.fromarray(tex), convert=True))
    nrm_raw_p = raw_p.with_name(raw_p.name.replace('texraw_', 'nrmraw_'))
    f_nrm = si / 'face_nrm.ftex'
    if nrm_raw_p.exists() and f_nrm.exists():
        nrm0 = np.asarray(Image.open(nrm_raw_p).convert('RGBA'))
        o = texproj.options(tex_opts)
        nrm_out = aging.apply_normal(nrm0, o.get('aging', 0), tex_rgba=raw, masks=masks) if o.get('aging', 0) > 0 else nrm0
        f_nrm.write_bytes(ftex.write_like(f_nrm.read_bytes(), Image.fromarray(nrm_out), convert=True))
    return f


def bake_hair(face_dir, raw_png, layer_path, tex_opts=None):
    """Write a hair strand texture: raw recolored (texproj, its color set) + edit layer (final_hair).
    When hair strands are recolored/edited, also switch `fox_hair_transfer` hair meshes using this atlas
    to plain `fox_hair_mat` so Fox Engine draws the new strand color instead of un-recolored `face_bsm_alp`."""
    import fpk
    import ftex
    import texproj
    from fmdl import Fmdl
    pid, name = Path(raw_png).stem.split('_', 2)[1:]  # hairraw_<id>_<name>
    raw = np.asarray(Image.open(raw_png).convert('RGBA'))
    split = name in split_atlases(Path(raw_png).with_name(f'fitcache_{pid}.npz'))  # right half: beard colors
    layer = load_layer(layer_path, raw)
    tex = final_hair(raw, layer, tex_opts, name, split)
    f = Path(face_dir) / 'sourceimages' / '#windx11' / f'{name}.ftex'
    f.write_bytes(ftex.write_like(f.read_bytes(), Image.fromarray(tex), convert=True, size=tex.shape[1::-1]))
    o = texproj.options(tex_opts)
    hair_mod = (texproj.strand_part(name) == 'hair'
                and (any(texproj.part_opts(o, 'hair').values())
                     or bool(o.get('hair_ombre_amount'))
                     or (layer is not None and layer['mask'].any())))
    fpk_path = Path(face_dir) / '#Win' / 'face.fpk'
    if hair_mod and fpk_path.exists():
        import fit
        raw_fpk = fpk_path.read_bytes()
        files = fpk.files(raw_fpk)
        if 'hair_high.fmdl' in files:
            hm = Fmdl(files['hair_high.fmdl'])
            moved_h, hm = fit.hair_cards_plain(hm, only_stems={name})
            if moved_h:
                fpk_path.write_bytes(fpk.replace(raw_fpk, {'hair_high.fmdl': bytes(hm.data)}))
    return f


def run_cli(argv):
    args = list(argv)
    if args[0] == 'bakebody':  # <face dir> <raw png> <layer> <arm|thigh> <fitcache>
        import body
        print('baked', body.bake(*args[1:6]), flush=True)
    elif args[0] == 'bakehair':
        a = args[1:] + ['-']
        opts = json.loads(Path(a[3]).read_text(encoding='utf-8')) if a[3] != '-' else None
        print('baked', bake_hair(a[0], a[1], a[2], opts), flush=True)
    elif args[0] == 'bake':
        a = args[1:] + ['-', '-']
        opts = json.loads(Path(a[3]).read_text(encoding='utf-8')) if a[3] != '-' else None
        print('baked', bake(a[0], a[1], None if a[2] == '-' else a[2], opts), flush=True)


if __name__ == '__main__':
    run_cli(sys.argv[1:])
