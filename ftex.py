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
from contextlib import contextmanager
import threading
from PIL import Image

_POOL = None
_FAST = threading.local()


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=min(6, max(2, os.cpu_count() or 2)))
    return _POOL


def is_fast_mode() -> bool:
    return bool(getattr(_FAST, 'on', False))


@contextmanager
def fast_mode(enabled: bool = True):
    """Inside `fast_mode()`, `write_like` stores lossless uncompressed BGRA8 mip-0 FTEX (`fmt=0`, ~4 ms vs
    ~1.6 s DXT5) so multi-step texture pipelines & scratch candidates never pay repeated DXT5 compression.
    Call `finalize_dir(si_dir)` before shipping/saving final game assets to encode all `fmt=0` files ONCE."""
    prev = getattr(_FAST, 'on', False)
    _FAST.on = bool(enabled)
    try:
        yield
    finally:
        _FAST.on = prev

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
        raw_flag = bool(coff & 0x80000000)
        coff &= 0x7FFFFFFF  # top bit marks "not compressed" in some files
        # u16 overflows 65536 -> 0 in 64KB-chunk FTEX files (e.g. FtexTool / Konami 16-chunk 1MB textures!)
        usize = usize or 65536
        csize = csize or 65536
        chunk = data[off + coff:off + coff + csize]
        out += chunk if (raw_flag or csize == usize) else zlib.decompress(chunk)
    if len(out) != size:
        raise ValueError(f'corrupt FTEX mip0 ({len(out)} != {size})')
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


def write_fast(template: bytes, im: Image.Image, size=None) -> bytes:
    """Lossless single-mip uncompressed BGRA8 FTEX (`fmt=0`, ZERO DXT5 / ZERO zlib) readable natively by
    `to_image()` / `portrait.load_scene()`. Convert to in-game DXT5 via `finalize_ftex` / `finalize_dir`."""
    _, w, h, _ = read_mip0(template)
    if size and tuple(size) != (w, h):
        w, h = size
    im = im.convert('RGBA')
    if im.width != w or im.height != h:
        rgb, alpha = im.convert('RGB'), im.getchannel('A')
        im = Image.merge('RGBA', (*rgb.resize((w, h), Image.LANCZOS).split(),
                                   alpha.resize((w, h), Image.LANCZOS)))
    pix = im.tobytes('raw', 'BGRA')
    chunk_sz = 32768
    n = len(pix)
    nchunks = (n + chunk_sz - 1) // chunk_sz
    hdr_bytes = nchunks * 8
    heads = bytearray(hdr_bytes)
    pos = 0
    for i in range(nchunks):
        c = chunk_sz if (pos + chunk_sz <= n) else (n - pos)
        struct.pack_into('<HHI', heads, i * 8, c, c, hdr_bytes + pos)
        pos += c
    # Header: copy template[:48] with fmt=0 (BGRA8), w, h, mips=1, zero 16-byte trailing hash
    hdr = (template[:8] + struct.pack('<HHH', 0, w, h) + template[14:16]
           + bytes([1]) + template[17:48] + bytes(16))
    mip_tbl = struct.pack('<IIIBBH', 80, n, hdr_bytes + n, 0, 0, nchunks)
    return hdr + mip_tbl + bytes(heads) + pix


def finalize_ftex(data: bytes) -> bytes:
    """If `data` is a fast-mode `fmt=0` FTEX, encode it into a full-mip-chain game-ready PES 2021 DXT5 FTEX;
    otherwise return `data` untouched."""
    fmt, w, h, _ = read_mip0(data)
    if fmt != 0:
        return data
    im = to_image(data)
    # Restore full mip chain count so write_like writes every mip level (mip N..0) just like native PES 2021
    tpl = data[:16] + bytes([max(w, h).bit_length()]) + data[17:]
    with fast_mode(False):
        return write_like(tpl, im, convert=True)


def finalize_dir(si_dir) -> int:
    """Encode every fast-mode `fmt=0` `.ftex` file in `si_dir` to game-ready DXT5 in parallel. -> count encoded."""
    from pathlib import Path
    d = Path(si_dir)
    if not d.exists():
        return 0
    todo = []
    for p in sorted(d.glob('*.ftex')):
        raw = p.read_bytes()
        try:
            fmt = struct.unpack_from('<H', raw, 8)[0]
        except struct.error:
            continue
        if fmt == 0:
            todo.append((p, raw))
    if not todo:
        return 0
    if len(todo) == 1:
        p, raw = todo[0]
        p.write_bytes(finalize_ftex(raw))
        return 1

    def _enc(item):
        p, raw = item
        p.write_bytes(finalize_ftex(raw))

    with ThreadPoolExecutor(max_workers=min(3, len(todo))) as ex:
        list(ex.map(_enc, todo))
    return len(todo)


def write_like(template: bytes, im: Image.Image, convert=False, size=None) -> bytes:
    """Encode `im` as DXT5 with the template's size and mip count; header copied from template
    with the trailing 16-byte hash zeroed (same as FL26_Kit_Builder's in-game-proven writer).
    size (w, h): another size than the template's (width / height at 10 / 12, a full mip chain at 16)."""
    if getattr(_FAST, 'on', False):
        return write_fast(template, im, size=size)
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
