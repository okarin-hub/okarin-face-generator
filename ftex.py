"""Read PES FTEX textures (top mip only) into a Pillow image.

Layout mirrors the writer in FL26_Kit_Builder.py (ftex_pack): 64-byte header, 16-byte mip
entries, each mip split into chunks with (compSize u16, size u16, offset u32) headers;
a chunk is zlib-compressed unless compSize == size.
"""
import io
import os
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=min(6, max(2, os.cpu_count() or 2)))
    return _POOL

FOURCC = {0: None, 2: b'DXT1', 3: b'DXT3', 4: b'DXT5'}  # 0 = uncompressed BGRA8
DX10 = {9: 83, 11: 98}  # FTEX format -> DXGI: 9 = BC5 (normal maps), 11 = BC7 (decoding verified on hair)


def read_mip0(data: bytes):
    magic, _, fmt, w, h, _, mips = struct.unpack_from('<4sfHHHHB', data, 0)
    if magic != b'FTEX':
        raise ValueError('not an FTEX file')
    off, size, _, _, _, nchunks = struct.unpack_from('<IIIBBH', data, 64)
    out = bytearray()
    for c in range(nchunks):
        csize, usize, coff = struct.unpack_from('<HHI', data, off + c * 8)
        coff &= 0x7FFFFFFF  # top bit marks "not compressed" in some files
        chunk = data[off + coff:off + coff + csize]
        out += chunk if csize == usize else zlib.decompress(chunk)
    assert len(out) == size, (len(out), size)
    return fmt, w, h, bytes(out)


def to_image(data: bytes) -> Image.Image:
    fmt, w, h, pix = read_mip0(data)
    if fmt == 0:
        return Image.frombytes('RGBA', (w, h), pix, 'raw', 'BGRA')
    if fmt in DX10:  # BC5 / BC7 need the DX10 extended header
        fourcc, ext = b'DX10', struct.pack('<IIIII', DX10[fmt], 3, 0, 1, 0)
    elif fmt in FOURCC:
        fourcc, ext = FOURCC[fmt], b''
    else:
        raise ValueError(f'FTEX pixel format {fmt} not supported yet')
    # minimal DDS header around the top mip so Pillow's block decoders can read it
    hdr = struct.pack('<4sIIIIIII44xII4sIIIII5I', b'DDS ', 124, 0x81007, h, w, len(pix), 0, 1,
                      32, 4, fourcc, 0, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0)
    return Image.open(io.BytesIO(hdr + ext + pix))


def write_like(template: bytes, im: Image.Image, convert=False, size=None) -> bytes:
    """Encode `im` as DXT5 with the template's size and mip count; header copied from template
    with the trailing 16-byte hash zeroed (same as FL26_Kit_Builder's in-game-proven writer).
    size (w, h): another size than the template's (width / height at 10 / 12, a full mip chain at 16)."""
    fmt, w, h, _ = read_mip0(template)
    if size and tuple(size) != (w, h):
        w, h = size
        template = (template[:10] + struct.pack('<HH', w, h) + template[14:16]
                    + bytes([max(w, h).bit_length()]) + template[17:])
    if fmt != 4:
        if not convert:
            raise ValueError(f'template is FTEX format {fmt}; pass convert=True to write DXT5')
        # no BC7/BC5 encoder here: write DXT5 instead (same size and mip count). Header fields as in
        # Konami's own DXT5 face textures (bsm and nrm alike): format 4, flags 0x0011 at 18,
        # texture type 3 at 28; BC7 / BC5 files carry 0x0111 and 0x01000003 / 9 there.
        template = (template[:8] + struct.pack('<H', 4) + template[10:18] + struct.pack('<H', 0x11)
                    + template[20:28] + struct.pack('<I', 3) + template[32:])
    mips = template[16]
    # Resize RGB and alpha separately: Pillow premultiplies RGBA when resampling, which blackens
    # every texel whose alpha is low; face_bsm_alp uses alpha as a mask (mostly ~0), so mips
    # came out black with red/yellow blotches in game.
    im = im.convert('RGBA')
    rgb, alpha = im.convert('RGB'), im.getchannel('A')

    def _encode_mip(i):
        mw, mh = max(1, w >> i), max(1, h >> i)
        if mw == im.width and mh == im.height:
            mip = im
        else:
            mip = Image.merge('RGBA', (*rgb.resize((mw, mh), Image.LANCZOS).split(),
                                       alpha.resize((mw, mh), Image.LANCZOS)))
        buf = io.BytesIO()
        mip.save(buf, 'DDS', pixel_format='DXT5')
        frame = buf.getvalue()[128:]  # strip DDS header
        chunks = [frame[k:k + 16384] for k in range(0, len(frame), 16384)]
        heads, comp = bytearray(), bytearray()
        for ch in chunks:
            z = zlib.compress(ch, 6)
            heads += struct.pack('<HHI', len(z), len(ch), len(chunks) * 8 + len(comp))
            comp += z
        return len(frame), bytes(heads + comp), len(chunks)

    if mips >= 4 and w >= 256:
        results = list(_pool().map(_encode_mip, range(mips)))
    else:
        results = [_encode_mip(i) for i in range(mips)]
    # smallest mip first, mip 0 last: the layout of every in-game-working face FTEX; mip-0-first
    # files load as scrambled texture in PES 2021.
    offsets, body = {}, bytearray()
    for i in reversed(range(mips)):
        offsets[i] = 64 + mips * 16 + len(body)
        body += results[i][1]
    table = b''.join(struct.pack('<IIIBBH', offsets[i], results[i][0], len(results[i][1]), i, 0, results[i][2])
                     for i in range(mips))
    return template[:48] + bytes(16) + table + bytes(body)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        raw = open(p, 'rb').read()
        fmt, w, h, _ = read_mip0(raw)
        im = to_image(raw)
        im.load()
        print(f'{p}: fmt {fmt} {w}x{h} -> {im.mode} {im.size}')
