"""Read-only access to CRI CPK archives (PES / Football Life game data): the file list and one file's
bytes. Only for archives whose tables are plain or carry the standard CRI table XOR; Konami-encrypted
archives (the table is not '@UTF' after the XOR) raise ValueError. Compressed (CRILAYLA) entries are
not supported (FileSize != ExtractSize -> ValueError); the character models are stored as they are.
"""
import struct


def _unxor(b):
    if b[:4] == b'@UTF':
        return b
    out, m = bytearray(), 0x655F
    for c in b:
        out.append(c ^ (m & 0xFF))
        m = (m * 0x4115) & 0xFFFFFFFF
    return bytes(out)


def _value(b, p, typ, s_at):
    fmt = {0: '>B', 1: '>b', 2: '>H', 3: '>h', 4: '>I', 5: '>i', 6: '>Q', 7: '>q', 8: '>f'}
    if typ in fmt:
        n = struct.calcsize(fmt[typ])
        return struct.unpack(fmt[typ], b[p:p + n])[0], p + n
    if typ == 0xA:
        return s_at(struct.unpack('>I', b[p:p + 4])[0]), p + 4
    if typ == 0xB:
        return struct.unpack('>II', b[p:p + 8]), p + 8
    raise ValueError(f'UTF column type {typ}')


def _table(b):
    """@UTF table -> list of row dicts."""
    if b[:4] != b'@UTF':
        raise ValueError('encrypted or unknown CPK table')
    _size, _ver, rows_off, str_off, data_off, _name, ncol, row_len, nrows = struct.unpack('>IHHIIIHHI', b[4:32])
    strings = b[8 + str_off:8 + data_off]

    def s_at(o):
        return strings[o:strings.index(b'\0', o)].decode('utf-8', 'replace')
    cols, p = [], 32
    for _ in range(ncol):
        flags = b[p]
        name = s_at(struct.unpack('>I', b[p + 1:p + 5])[0])
        p += 5
        const = None
        if flags & 0xF0 == 0x30:  # constant stored in the schema
            const, p = _value(b, p, flags & 0x0F, s_at)
        cols.append((name, flags & 0xF0, flags & 0x0F, const))
    rows = []
    for r in range(nrows):
        q, row = 8 + rows_off + r * row_len, {}
        for name, storage, typ, const in cols:
            if storage == 0x50:
                row[name], q = _value(b, q, typ, s_at)
            else:
                row[name] = const
        rows.append(row)
    return rows


def files(path):
    """[(path inside, stored size, extracted size, absolute offset)]."""
    with open(path, 'rb') as f:
        head = f.read(16)
        if head[:4] != b'CPK ':
            raise ValueError('not a CPK file')
        hdr = _table(_unxor(f.read(struct.unpack('<Q', head[8:16])[0])))[0]
        toc = hdr['TocOffset']
        f.seek(toc)
        th = f.read(16)
        if th[:4] != b'TOC ':
            raise ValueError('encrypted or unknown CPK table of contents')
        rows = _table(_unxor(f.read(struct.unpack('<Q', th[8:16])[0])))
    base = min(toc, hdr.get('ContentOffset') or toc)
    return [(f"{r.get('DirName') or ''}/{r['FileName']}".lstrip('/'), r['FileSize'], r['ExtractSize'], r['FileOffset'] + base)
            for r in rows]


def read(path, entry):
    """Bytes of one entry of files(path) (not compressed)."""
    _name, size, extract, off = entry
    if size != extract:
        raise ValueError('compressed CPK entry')
    with open(path, 'rb') as f:
        f.seek(off)
        return f.read(size)
