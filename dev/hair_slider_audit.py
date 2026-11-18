"""Hair & 3D beard slider audit on a built face: for every hairshape slider at its range end, how many of the strand /
beard vertices it is meant for move, and how far, plus a sheet of renders (front + side, slider applied).

usage: .venv/Scripts/python.exe dev/hair_slider_audit.py <built face folder> <its fitcache .npz> [--sheet out.jpg]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hairshape  # noqa: E402
import portrait  # noqa: E402


def scene(face):
    """Scene parts (portrait.load_scene) with the beard data of the fitcache, as the viewport has them."""
    parts = portrait.load_scene(face)
    skin = np.vstack([p['v'] for p in parts if p['material'].startswith('fox_skin_mat')
                      and not hairshape.skin_hair(p['material'], p['tex_name'])])
    return parts, hairshape.head_params(skin)


def beard_of(cache, parts):
    if 'beard_off' not in cache:
        return
    off = cache['beard_off']
    for p in parts:
        if p.get('fmdl') == 'hair_high.fmdl' and p['index'] + 1 < len(off):
            a, b = off[p['index']], off[p['index'] + 1]
            if b - a == len(p['v']) and cache['beard_kind'][a:b].any():
                p['beard'] = (cache['beard_kind'][a:b], cache['beard_out'][a:b], cache['beard_w'][a:b])


def moved(parts, head, sliders, key):
    """Per eligible vertex (hair cards for hair sliders, beard / moustache vertices for beard sliders): mm moved."""
    out = []
    for p in parts:
        if p['opaque'] or not hairshape.is_hair(p['material'], p['tex_name']):
            continue
        d = hairshape.displacement(p['v'], p['material'], sliders, head, p['tex_name'], p.get('beard'))
        kind = p['beard'][0] if p.get('beard') is not None else np.zeros(len(p['v']), np.uint8)
        if key in hairshape.BEARD:
            want = kind == (2 if key.startswith('moustache') else 1) if key != 'beard_forward' else kind > 0
        else:
            want = (kind == 0) & hairshape.is_card(p['material'], p['tex_name'])
        out.append(np.linalg.norm(d[want], axis=1) * 1000)
    return np.concatenate(out) if out else np.zeros(0)


def main():
    face, cache = sys.argv[1], dict(np.load(sys.argv[2], allow_pickle=True))
    parts, head = scene(face)
    beard_of(cache, parts)
    keys = [k for k in hairshape.ALL if k != 'hair_messy']
    for key in keys:
        hi = hairshape.ALL[key][2]
        m = moved(parts, head, {key: hi}, key)
        if not len(m):
            print(f'{key:18s} no vertices of its kind in this build')
            continue
        print(f'{key:18s} {hi:+5.0f}  eligible {len(m):6d}  moving >1 mm {int((m > 1).sum()):6d} '
              f'({(m > 1).mean() * 100:5.1f}%)  >50% {(m > 0.5 * abs(hi)).mean() * 100:5.1f}%  max {m.max():5.1f} mm', flush=True)
    if '--sheet' in sys.argv:
        import cv2
        tiles = []
        for key in keys:
            hi = hairshape.ALL[key][2]
            ps = []
            for p in parts:
                q = dict(p)
                if not p['opaque'] and hairshape.is_hair(p['material'], p['tex_name']):
                    q['v'] = p['v'] + hairshape.displacement(p['v'], p['material'], {key: hi}, head, p['tex_name'],
                                                            p.get('beard'))
                ps.append(q)
            _, fr = portrait.render(parts, np.eye(3), size=480)
            for deg in (0, 75):
                a = np.radians(deg)
                R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
                img, _ = portrait.render(ps, R, size=480, frame=fr)
                t = np.asarray(portrait.to_image(img, 240).convert('RGB')).copy()
                cv2.putText(t, f'{key} {hi:+g}', (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                tiles.append(t)
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        out = sys.argv[sys.argv.index('--sheet') + 1]
        cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])[..., ::-1])
        print('sheet', out)


if __name__ == '__main__':
    main()
