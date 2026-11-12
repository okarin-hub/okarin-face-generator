"""Fox Engine FPK archive (PES 2021 face.fpk): read entries, write them back.

Layout: 48-byte header ("foxfpk\\0win", file size u32 @0x0A, entry count u32 @0x24), then
48-byte entries (data offset u64, size u64, name offset u64, name length u64, md5(name)),
then nul-terminated names padded to 16, then each file's data at a 16-byte boundary; the
archive itself is zero-padded to a multiple of 16.
"""
import struct
import sys


def read(data: bytes):
    """-> (header bytes, [(name, file bytes, md5)], names block bytes)"""
    if data[:6] != b'foxfpk':
        raise ValueError('not an FPK file')
    count = struct.unpack_from('<I', data, 0x24)[0]
    entries = []
    for i in range(count):
        off, size, noff, nlen, md5 = struct.unpack_from('<QQQQ16s', data, 0x30 + 48 * i)
        entries.append((data[noff:noff + nlen].decode('utf-8'), data[off:off + size], md5))
    names_start = 0x30 + 48 * count
    first_data = min(struct.unpack_from('<Q', data, 0x30 + 48 * i)[0] for i in range(count))
    return data[:0x30], entries, data[names_start:first_data]


def files(data: bytes):
    return {name: body for name, body, _ in read(data)[1]}


def write(header: bytes, entries, names_block: bytes) -> bytes:
    """entries [(name, bytes, md5)] in original order; names block reused (names unchanged)."""
    count = len(entries)
    names_start = 0x30 + 48 * count
    pos = names_start + len(names_block)
    table, body = bytearray(), bytearray()
    noff = names_start
    for name, data, md5 in entries:
        pos += -pos % 16
        body += bytes(pos - (names_start + len(names_block) + len(body))) + data
        nlen = len(name.encode('utf-8'))
        table += struct.pack('<QQQQ16s', pos, len(data), noff, nlen, md5)
        noff += nlen + 1
        pos += len(data)
    out = bytearray(header) + table + names_block + body
    out += bytes(-len(out) % 16)  # archive ends on a 16-byte boundary too
    struct.pack_into('<I', out, 0x0A, len(out))
    return bytes(out)


def replace(data: bytes, new_files: dict) -> bytes:
    header, entries, names = read(data)
    return write(header, [(n, new_files.get(n, b), m) for n, b, m in entries], names)


if __name__ == '__main__':
    # round-trip check: rewrite every given FPK unchanged, must be byte-identical
    for p in sys.argv[1:]:
        raw = open(p, 'rb').read()
        assert replace(raw, {}) == raw, f'round-trip changed {p}'
    print(f'round-trip OK on {len(sys.argv) - 1} file(s)')
