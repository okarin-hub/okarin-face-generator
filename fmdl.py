"""Minimal PES 2021 FMDL reader + in-place vertex position patcher.

Layout from the public spec as implemented in the4chancup/pes-fmdl-blender (FmdlFile.py).
Only reads what the face pipeline needs: meshes, positions, faces, bounding boxes.
Writes by patching position floats in place, so every other byte stays untouched.
"""
import struct
import sys

S0_SIZES = {0: 48, 1: 8, 2: 32, 3: 48, 4: 16, 5: 68, 6: 4, 7: 4, 8: 4, 9: 8,
            10: 8, 11: 4, 12: 8, 13: 32, 14: 16, 16: 16, 17: 8, 18: 8, 20: 128}


class Fmdl:
    def __init__(self, data: bytes):
        self.data = bytearray(data)
        magic, ver, desc_off, _, _, n0, n1, s0_off, s0_len, s1_off, s1_len = \
            struct.unpack_from('<4sIQQQIIIIII', data, 0)
        if magic != b'FMDL':
            raise ValueError('not an FMDL file')
        self.version = ver
        self.s0 = {}  # block id -> list of raw records
        self.s0_abs = {}  # block id -> absolute offset of first record
        p = desc_off
        for _ in range(n0):
            bid, count, off = struct.unpack_from('<HHI', data, p)
            p += 8
            if bid not in S0_SIZES:
                continue
            size, start = S0_SIZES[bid], s0_off + off
            self.s0_abs[bid] = start
            self.s0[bid] = [bytes(data[start + i * size:start + (i + 1) * size]) for i in range(count)]
        self.s1 = {}  # block id -> (absolute offset, length)
        self.s1_desc = {}  # block id -> position of its descriptor
        for _ in range(n1):
            bid, off, length = struct.unpack_from('<III', data, p)
            self.s1_desc[bid] = p
            p += 12
            self.s1[bid] = (s1_off + off, length)

        str_base = self.s1[3][0]
        self.strings = []
        for rec in self.s0.get(12, []):
            _, ln, off = struct.unpack('<HHI', rec)
            self.strings.append(data[str_base + off:str_base + off + ln].decode('utf-8', 'replace'))

        blob = self.s1[2][0]
        buf_offs = [struct.unpack('<III4x', r)[2] for r in self.s0[14]]
        lods = [struct.unpack('<II', r) for r in self.s0.get(17, [])]  # absent in some files
        mats = self.s0.get(4, [])

        self.meshes = []
        for i, rec in enumerate(self.s0[3]):
            _, _, mat_id, _, fmt_id, vcount, first_fv, fv_count, first_lod = \
                struct.unpack('<BB2xHHHH4xIIQ16x', rec)
            n_mf, n_vf, _, _, first_mf, first_vf = struct.unpack('<BBBBHH', self.s0[9][fmt_id])
            mfs = [struct.unpack('<BBBBI', self.s0[10][first_mf + k]) for k in range(n_mf)]
            vfs = [struct.unpack('<BBH', self.s0[11][first_vf + k]) for k in range(n_vf)]
            # position element: datumType 0, must be 3 x f32
            pos = uv = None
            vf_i = 0
            for buf_id, n_el, stride, _, mf_off in mfs:
                for dtype, dfmt, el_off in vfs[vf_i:vf_i + n_el]:
                    at = (blob + buf_offs[buf_id] + mf_off + el_off, stride)
                    if dtype == 0:
                        assert dfmt == 1, 'position not float3'
                        pos = at
                    elif dtype == 8:  # uv0: half2 (7) or float2 (2)
                        uv = at + ({7: '<2e', 2: '<2f'}[dfmt],)
                vf_i += n_el
            lod_first, lod_count = lods[first_lod] if lods else (0, fv_count)
            face_off = blob + buf_offs[2] + (first_fv + lod_first) * 2
            name, textures = '', {}
            if mat_id < len(mats):
                name = self.strings[struct.unpack_from('<H', mats[mat_id])[0]]
                _, _, _, ntex, _, ftex_id, _, _ = struct.unpack('<HHHBBHHI', mats[mat_id])
                for k in range(ntex):  # slot name -> texture file, e.g. Base_Tex_SRGB -> face_bsm_alp.dds
                    role, ref = struct.unpack('<HH', self.s0[7][ftex_id + k])
                    textures[self.strings[role]] = self.strings[struct.unpack('<HH', self.s0[6][ref])[0]]
            self.meshes.append({'index': i, 'material': name, 'textures': textures, 'vcount': vcount, 'mat_id': mat_id,
                                'pos': pos, 'uv': uv, 'face_off': face_off, 'face_count': lod_count})

    def positions(self, m):
        base, stride = m['pos']
        return [struct.unpack_from('<3f', self.data, base + v * stride) for v in range(m['vcount'])]

    def set_positions(self, m, verts):
        assert len(verts) == m['vcount'], 'vertex count must not change'
        base, stride = m['pos']
        for v, xyz in enumerate(verts):
            struct.pack_into('<3f', self.data, base + v * stride, *xyz)

    def uvs(self, m):
        base, stride, fmt = m['uv']
        return [struct.unpack_from(fmt, self.data, base + v * stride) for v in range(m['vcount'])]

    def set_uvs(self, m, uvs):
        """UV0 in place (same element format: half or float)."""
        assert len(uvs) == m['vcount'], 'vertex count must not change'
        base, stride, fmt = m['uv']
        for v, uv in enumerate(uvs):
            struct.pack_into(fmt, self.data, base + v * stride, *uv)

    def set_material(self, m, mat_id):
        """Draw mesh m with another material instance of this file (block 4 index), in place."""
        struct.pack_into('<H', self.data, self.s0_abs[3] + m['index'] * S0_SIZES[3] + 4, mat_id)
        m['mat_id'] = mat_id

    def faces(self, m):
        idx = struct.unpack_from(f"<{m['face_count']}H", self.data, m['face_off'])
        return [idx[k:k + 3] for k in range(0, len(idx), 3)]

    def set_faces(self, m, faces):
        idx = [int(i) for f in faces for i in f]
        assert len(idx) == m['face_count'], 'face count must not change'
        struct.pack_into(f'<{len(idx)}H', self.data, m['face_off'], *idx)

    def rename_strings(self, fn):
        """Replace strings via fn(str) -> str. Same-length strings are rewritten in place; longer or
        shorter ones are appended to the string block (the file's last block) and repointed, so no
        other offset in the file moves."""
        blk, blk_len = self.s1[3]
        assert blk + blk_len >= len(self.data), 'string block is not at the end of the file'
        blk_len = len(self.data) - blk
        for i, old in enumerate(self.strings):
            new = fn(old)
            if new == old:
                continue
            rec = self.s0_abs[12] + 8 * i
            _, ln, off = struct.unpack_from('<HHI', self.data, rec)
            raw = new.encode('utf-8')
            if len(raw) == ln:
                self.data[blk + off:blk + off + ln] = raw
            else:
                struct.pack_into('<HHI', self.data, rec, 3, len(raw), blk_len)
                self.data += raw + b'\0'
                blk_len += len(raw) + 1
            self.strings[i] = new
        grow = blk_len - self.s1[3][1]
        if grow:
            struct.pack_into('<I', self.data, self.s1_desc[3] + 8, blk_len)
            struct.pack_into('<I', self.data, 52, struct.unpack_from('<I', self.data, 52)[0] + grow)
            self.s1[3] = (blk, blk_len)

    def bboxes(self):
        return [struct.unpack('<8f', r) for r in self.s0.get(13, [])]

    def to_obj(self, path):
        with open(path, 'w') as f:
            base = 1
            for m in self.meshes:
                f.write(f"o mesh{m['index']}_{m['material']}\n")
                vs = self.positions(m)
                for x, y, z in vs:
                    f.write(f'v {x:.6f} {y:.6f} {z:.6f}\n')
                for a, b, c in self.faces(m):
                    f.write(f'f {a + base} {b + base} {c + base}\n')
                base += len(vs)


if __name__ == '__main__':
    src = sys.argv[1]
    raw = open(src, 'rb').read()
    fm = Fmdl(raw)
    print(f'version 0x{fm.version:08x}, strings {len(fm.strings)}, bboxes {len(fm.bboxes())}')
    for m in fm.meshes:
        vs = fm.positions(m)
        fs = fm.faces(m)
        assert all(i < m['vcount'] for t in fs for i in t), 'face index out of range'
        print(f"mesh {m['index']:2d} {m['material']:<28} verts {m['vcount']:5d} tris {len(fs):5d}")
    # round-trip: decode every position and write it back -> must be byte-identical
    for m in fm.meshes:
        fm.set_positions(m, fm.positions(m))
    assert bytes(fm.data) == raw, 'round-trip changed bytes'
    print('round-trip OK (byte-identical)')
    if len(sys.argv) > 2:
        fm.to_obj(sys.argv[2])
        print('OBJ written:', sys.argv[2])
