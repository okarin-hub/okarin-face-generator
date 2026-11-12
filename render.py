"""Wireframe preview of FMDL meshes as PNG (front + side view), stdlib only.
usage: python render.py a.fmdl [b.fmdl ...] out.png"""
import struct
import sys
import zlib
from fmdl import Fmdl

COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75)]
SIZE = 700  # px per unit of the largest extent


def render(paths, out):
    meshes = []
    for path in paths:
        fm = Fmdl(open(path, 'rb').read())
        meshes += [(fm.positions(m), fm.faces(m)) for m in fm.meshes]
    allv = [v for vs, _ in meshes for v in vs]
    lo = [min(v[k] for v in allv) for k in range(3)]
    hi = [max(v[k] for v in allv) for k in range(3)]
    s = SIZE / max(h - l for h, l in zip(hi, lo))
    pad = 10
    wf, ws, h = int((hi[0] - lo[0]) * s), int((hi[2] - lo[2]) * s), int((hi[1] - lo[1]) * s)
    W, H = wf + ws + 4 * pad, h + 2 * pad
    img = bytearray(b'\xff' * (W * H * 3))

    def line(x0, y0, x1, y1, c):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in range(n + 1):
            x, y = int(x0 + (x1 - x0) * t / n), int(y0 + (y1 - y0) * t / n)
            if 0 <= x < W and 0 <= y < H:
                img[(y * W + x) * 3:(y * W + x) * 3 + 3] = bytes(c)

    for n, (vs, fs) in enumerate(meshes):
        c = COLORS[n % len(COLORS)]
        for axis, dx in ((0, pad), (2, wf + 3 * pad)):  # front x/y, side z/y
            p = [((v[axis] - lo[axis]) * s + dx, (hi[1] - v[1]) * s + pad) for v in vs]
            for a, b, cc in fs:
                for i, j in ((a, b), (b, cc), (cc, a)):
                    line(*p[i], *p[j], c)

    raw = b''.join(b'\x00' + bytes(img[y * W * 3:(y + 1) * W * 3]) for y in range(H))
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    with open(out, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
    print('saved', out, f'bbox min {[round(x, 4) for x in lo]} max {[round(x, 4) for x in hi]}')


if __name__ == '__main__':
    render(sys.argv[1:-1], sys.argv[-1])
