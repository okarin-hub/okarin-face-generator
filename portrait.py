"""Render a built face folder as a portrait: menu miniface (180x180 DXT5 DDS, transparent
background, like PES 2021 common/render/symbol/player/<id>.dds) and 3-view preview images.

Skin is drawn opaque with a z-buffer; hair cards, hair-transfer and head shells are alpha
blended back to front using their own Base_Tex alpha (head shells read face_bsm_alp's alpha
hair mask, which is how painted scalp hair shows up).
"""
import io
from pathlib import Path
import numpy as np
from PIL import Image
import fpk
import ftex
import raster
from fmdl import Fmdl

SKIP = ('eyeline', 'fox_eyelash', 'fox_eyeOcclusion', 'collar_ao')
LIGHT = np.array([0.35, 0.45, 1.0]) / np.linalg.norm([0.35, 0.45, 1.0])
MINI = 180


def load_scene(face_dir):
    face_dir = Path(face_dir)
    files = fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes())
    texdir = face_dir / 'sourceimages' / '#windx11'
    cache, parts, occlusion = {}, [], []
    for name in ('face_high.fmdl', 'hair_high.fmdl'):
        fm = Fmdl(files[name])
        for m in fm.meshes:
            tex_name = m['textures'].get('Base_Tex_SRGB', '')
            if name == 'face_high.fmdl' and m['material'].startswith('fox_eyeOcclusion'):
                occlusion.append(np.array(fm.positions(m)))
            if m['material'].startswith(SKIP) or not tex_name or not m['uv']:
                continue
            f = texdir / (Path(tex_name).stem + '.ftex')
            if not f.exists():
                continue
            if f.name not in cache:
                cache[f.name] = np.asarray(ftex.to_image(f.read_bytes()).convert('RGBA'))
            parts.append({'v': np.array(fm.positions(m)), 'uv': np.array(fm.uvs(m)),
                          't': np.array(fm.faces(m)), 'tex': cache[f.name], 'tex_name': f.name,
                          'material': m['material'], 'fmdl': name, 'index': m['index'],
                          'opaque': m['material'].startswith('fox_skin_mat')})
    if any(p['tex_name'].startswith('own_') for p in parts):   # eyeballs of its own (owneye.py): no stand-ins
        return parts
    return parts + eyeballs(occlusion)


EYEBALL_TEX = 'eyeball_preview'  # not a file: drawn here, never written to the face
EYE_R = 0.012  # m


def _eye_texture():
    """Rows by angle from the gaze (v = angle / pi): pupil, iris with a darker rim, sclera."""
    a = (np.arange(256) + 0.5) / 256 * np.pi
    col = np.select([a[:, None] < 0.16, a[:, None] < 0.38, a[:, None] < 0.45],
                    [np.array([10, 8, 8]), np.array([58, 40, 29]), np.array([30, 21, 16])],
                    np.array([196, 186, 176])).astype(np.float32)        # dark brown iris, an off-white sclera
    col[a >= 0.45] *= np.clip(1 - (a[a >= 0.45] - 0.45) * 0.45, 0.55, 1)[:, None]   # shading towards the corners
    tex = np.repeat(np.clip(col, 0, 255).astype(np.uint8)[:, None], 8, 1)
    return np.dstack([tex, np.full(tex.shape[:2], 255, np.uint8)])


def eye_meshes(occlusion):
    """eyeballs() as [(verts, tris, rgb per vertex)] for raster.render(eyes=...)."""
    out = []
    for p in eyeballs(occlusion):
        rows = np.clip((p['uv'][:, 1] * p['tex'].shape[0]).astype(int), 0, p['tex'].shape[0] - 1)
        out.append((p['v'], p['t'], p['tex'][rows, 0, :3].astype(np.float64)))
    return out


def eyeballs(occlusion):
    """Preview stand-ins for the game-drawn eyeballs (they are not in the face files): without them the eye
    openings showed the dark inside of the head - sleepy, dead eyes in the preview and the menu miniface. A
    sphere per eye centred on the eyeOcclusion mesh that lies on it (sphere fit: centres 13-15 mm in), its front
    just behind that layer, looking straight ahead. occlusion: vertex arrays of the fox_eyeOcclusion meshes."""
    if not occlusion:
        return []
    pts = np.vstack(occlusion)
    out, tex = [], _eye_texture()
    th, ph = np.meshgrid(np.linspace(0, np.pi, 17), np.linspace(0, 2 * np.pi, 25), indexing='ij')
    unit = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)  # +z = gaze
    uv = np.stack([ph / (2 * np.pi), th / np.pi], -1).reshape(-1, 2)
    n = 25
    t = np.array([[i * n + j, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(16) for j in range(24)] +
                 [[i * n + j, i * n + j + 1, (i + 1) * n + j + 1] for i in range(16) for j in range(24)])   # facing out
    for k, side in enumerate((pts[pts[:, 0] < 0], pts[pts[:, 0] > 0])):
        if len(side) < 8:
            continue
        A = np.c_[2 * side, np.ones(len(side))]
        x = np.linalg.lstsq(A, (side ** 2).sum(1), rcond=None)[0]
        c = x[:3] if 0.009 ** 2 < x[3] + x[:3] @ x[:3] < 0.02 ** 2 else side.mean(0)   # odd mesh: its middle
        # the face mesh closes the eye opening with a socket wall a few mm in: the eyeball's front sits just
        # behind the occlusion layer (its front-most point), not at the fitted sphere's depth
        c = np.array([c[0], c[1], side[:, 2].max() - 0.001 - EYE_R])
        out.append({'v': c + unit * EYE_R, 'uv': uv, 't': t, 'tex': tex, 'tex_name': EYEBALL_TEX,
                    'material': 'eyeball_preview', 'fmdl': 'eyeball', 'index': k, 'opaque': True})
    return out


def vertex_normals(v, t):
    n = np.zeros_like(v)
    fn = raster.tri_normals(v, t)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def _scan(px, py, a, b, c, size):
    """Pixels inside one 2D triangle -> (ys, xs, w0, w1, w2) or None."""
    x0, x1 = int(max(min(px[[a, b, c]]), 0)), int(min(max(px[[a, b, c]]) + 1, size - 1))
    y0, y1 = int(max(min(py[[a, b, c]]), 0)), int(min(max(py[[a, b, c]]) + 1, size - 1))
    if x1 < x0 or y1 < y0:
        return None
    d = (py[b] - py[c]) * (px[a] - px[c]) + (px[c] - px[b]) * (py[a] - py[c])
    if abs(d) < 1e-12:
        return None
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    w0 = ((py[b] - py[c]) * (gx - px[c]) + (px[c] - px[b]) * (gy - py[c])) / d
    w1 = ((py[c] - py[a]) * (gx - px[c]) + (px[a] - px[c]) * (gy - py[c])) / d
    w2 = 1 - w0 - w1
    ys, xs = np.nonzero((w0 >= 0) & (w1 >= 0) & (w2 >= 0))
    if not len(ys):
        return None
    return ys + y0, xs + x0, w0[ys, xs], w1[ys, xs], w2[ys, xs]


def render(parts, rot=np.eye(3), size=720, frame=None):
    """-> premultiplied RGBA float image (size x size). frame = (center_xy, scale) or auto."""
    pivot = np.vstack([p['v'] for p in parts if p['opaque']]).mean(0) * [1, 0, 1]  # turn about the head's vertical axis
    parts = [dict(p, v=(p['v'] - pivot) @ rot.T + pivot) for p in parts]
    if frame is None:
        # framed like PES minifaces: nose tip at y 103, ear-to-ear width 105 px (of 180)
        skin = np.vstack([p['v'] for p in parts if p['opaque']])
        head = skin[skin[:, 1] > skin[:, 1].max() - 0.30]   # ignore chest/collar at the bottom
        nose = head[head[:, 2].argmax()]                     # nose tip: front-most point
        band = head[(head[:, 1] > nose[1] + 0.005) & (head[:, 1] < nose[1] + 0.04)]
        ears = band[:, 0].max() - band[:, 0].min()
        scale = size * 105 / MINI / ears
        frame = (np.array([nose[0], nose[1] + 103 / MINI * size / scale]), scale)
    (cx, cy), scale = frame
    rgb = np.zeros((size, size, 3))
    alpha = np.zeros((size, size))
    zbuf = np.full((size, size), -np.inf)

    def project(v):
        return (v[:, 0] - cx) * scale + size / 2, (cy - v[:, 1]) * scale

    for p in [p for p in parts if p['opaque']]:
        px, py = project(p['v'])
        n = raster.tri_normals(p['v'], p['t'])
        tid, bary = raster.rasterize(px, py, p['v'][:, 2], p['t'], size, keep=n[:, 2] > 0)
        ys, xs = np.nonzero(tid >= 0)
        tt = tid[ys, xs]
        W = bary[ys, xs]
        z = (W * p['v'][p['t'][tt], 2]).sum(1)
        front = z > zbuf[ys, xs]
        ys, xs, tt, W, z = ys[front], xs[front], tt[front], W[front], z[front]
        vn = vertex_normals(p['v'], p['t'])
        nrm = (W[:, :, None] * vn[p['t'][tt]]).sum(1)
        shade = 0.6 + 0.6 * np.clip(nrm @ LIGHT, 0, None)
        uv = (W[:, :, None] * p['uv'][p['t'][tt]]).sum(1)
        rgb[ys, xs] = raster.sample(p['tex'], uv) / 255 * shade[:, None]
        alpha[ys, xs] = 1
        zbuf[ys, xs] = z

    # alpha-blended layers, painter's order (far to near)
    tris = [(p, i) for p in parts if not p['opaque'] for i in range(len(p['t']))]
    tris.sort(key=lambda pi: pi[0]['v'][pi[0]['t'][pi[1]], 2].mean())
    proj = {id(p): project(p['v']) for p in parts if not p['opaque']}
    vnorm = {id(p): vertex_normals(p['v'], p['t']) for p in parts if not p['opaque']}
    for p, i in tris:
        a, b, c = p['t'][i]
        px, py = proj[id(p)]
        hit = _scan(px, py, a, b, c, size)
        if hit is None:
            continue
        ys, xs, w0, w1, w2 = hit
        W = np.stack([w0, w1, w2], 1)
        z = W @ p['v'][[a, b, c], 2]
        vis = z > zbuf[ys, xs] - 0.001
        if not vis.any():
            continue
        ys, xs, W = ys[vis], xs[vis], W[vis]
        uv = W @ p['uv'][[a, b, c]]
        th, tw = p['tex'].shape[:2]
        texel = p['tex'][np.clip((uv[:, 1] % 1 * th).astype(int), 0, th - 1),
                         np.clip((uv[:, 0] % 1 * tw).astype(int), 0, tw - 1)] / 255
        nrm = W @ vnorm[id(p)][[a, b, c]]
        shade = 0.6 + 0.6 * np.abs(nrm @ LIGHT)  # cards are two-sided
        a_ = texel[:, 3:]
        rgb[ys, xs] = rgb[ys, xs] * (1 - a_) + texel[:, :3] * shade[:, None] * a_
        alpha[ys, xs] = alpha[ys, xs] * (1 - a_[:, 0]) + a_[:, 0]
    return np.dstack([rgb, alpha]), frame


def to_image(img, out_size):
    """Premultiplied float RGBA -> straight-alpha PIL image, box-downsampled (no dark fringes)."""
    k = img.shape[0] // out_size
    small = img.reshape(out_size, k, out_size, k, 4).mean((1, 3))
    a = small[:, :, 3:]
    rgb = np.where(a > 1e-4, small[:, :, :3] / np.maximum(a, 1e-4), 0)
    return Image.fromarray(np.clip(np.dstack([rgb, a]) * 255, 0, 255).astype(np.uint8), 'RGBA')


def as_photo(face_dir, size=512):
    """The base's front render as a photo of it would look (uint8 RGB, light backdrop), framed wider than a miniface
    so tall hair is not cut off: for reading donors with the same photo readers as the player's photo."""
    parts = load_scene(face_dir)
    _, ((cx, cy), s) = render(parts, size=64)
    nose_y = cy - 103 / MINI * 64 / s
    scale = s * size / 64 * 0.75
    img, _ = render(parts, size=size * 2, frame=(np.array([cx, nose_y + 0.62 * size / scale]), scale * 2))
    im = np.asarray(to_image(img, size))
    rgb = im[..., :3].copy()
    rgb[im[..., 3] < 128] = 235
    return rgb


def as_photo(face_dir, size=512):
    """The base's front render as a photo of it would look (uint8 RGB, light backdrop), framed wider than a miniface
    so tall hair is not cut off: for reading donors with the same photo readers as the player's photo."""
    parts = load_scene(face_dir)
    _, ((cx, cy), s) = render(parts, size=64)
    nose_y = cy - 103 / MINI * 64 / s
    scale = s * size / 64 * 0.75
    img, _ = render(parts, size=size * 2, frame=(np.array([cx, nose_y + 0.62 * size / scale]), scale * 2))
    im = np.asarray(to_image(img, size))
    rgb = im[..., :3].copy()
    rgb[im[..., 3] < 128] = 235
    return rgb


def miniface(face_dir):
    img, _ = render(load_scene(face_dir), size=MINI * 4)
    return to_image(img, MINI)


# photo cut-out framed like miniface(): measured by running the landmarker on renders of 8 library
# bases (cheek landmarks 234-454 span 85 px of 180, nose tip landmark 1 sits at x 90, y 106)
PHOTO_CHEEKS, PHOTO_NOSE = 85.0, (90.0, 106.0)
BACKGROUND_CLASS = 0  # selfie_multiclass: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other


def photo_miniface(photo, out_size=MINI):
    """Miniface from the photo itself: person segmented from the background (MediaPipe
    selfie_multiclass), rotated level by the eyes and framed like the rendered miniface."""
    import cv2
    import hairmatch
    import landmarks
    rgb = np.asarray(Image.open(photo).convert('RGB'))
    lm = landmarks.detect(rgb)
    alpha = 1 - hairmatch.segment(rgb, BACKGROUND_CLASS)
    alpha = np.clip((alpha - 0.15) / 0.7, 0, 1).astype(np.float32)  # firm edge, a little soft
    k = 4  # work at 4x, then box-downsample premultiplied (no halo from the old background)
    eyes = lm[263, :2] - lm[33, :2]
    ang = np.arctan2(eyes[1], eyes[0])
    s = PHOTO_CHEEKS * k / np.linalg.norm(lm[454, :2] - lm[234, :2])
    c, si = np.cos(-ang) * s, np.sin(-ang) * s
    R = np.array([[c, -si], [si, c]])
    t = np.array(PHOTO_NOSE) * k - R @ lm[1, :2]
    M = np.hstack([R, t[:, None]])
    big = out_size * k
    pre = np.dstack([rgb.astype(np.float32) / 255 * alpha[..., None], alpha])
    warped = cv2.warpAffine(pre, M, (big, big), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    return to_image(warped, out_size)


def miniface_dds(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, 'DDS', pixel_format='DXT5')
    return buf.getvalue()


def preview(face_dir, bg=(70, 72, 78)):
    """Front, 3/4 and side views side by side (RGB)."""
    parts = load_scene(face_dir)
    views, frame = [], None
    for deg in (0, 35, 90):
        r = np.radians(deg)
        rot = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
        img, frame = render(parts, rot, size=1024, frame=frame)  # front view's framing for all
        im = to_image(img, 512)
        canvas = Image.new('RGB', im.size, bg)
        canvas.paste(im, mask=im.getchannel('A'))
        views.append(canvas)
    sheet = Image.new('RGB', (512 * 3, 512), bg)
    for i, v in enumerate(views):
        sheet.paste(v, (512 * i, 0))
    return sheet


if __name__ == '__main__':
    # python portrait.py <built face dir> <preview.png> <miniface.png> [--photo <photo> <photo mini.png>]
    import sys
    a = sys.argv[1:]
    preview(a[0]).save(a[1])
    miniface(a[0]).save(a[2])
    print('rendered', a[1], a[2])
    if '--photo' in a:
        i = a.index('--photo')
        try:
            photo_miniface(a[i + 1]).save(a[i + 2])
            print('photo miniface', a[i + 2])
        except ValueError as e:  # no face in the photo: the render stays available
            print('photo miniface failed:', e)
