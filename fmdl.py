"""Minimal PES 2021 FMDL reader + in-place vertex position patcher.

Layout from the public spec as implemented in the4chancup/pes-fmdl-blender (FmdlFile.py).
Only reads what the face pipeline needs: meshes, positions, faces, bounding boxes.
Writes by patching position floats in place, so every other byte stays untouched.
"""
import struct
import sys
import numpy as np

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
            pos = uv = nrm = tan = None
            vf_i = 0
            for buf_id, n_el, stride, _, mf_off in mfs:
                for dtype, dfmt, el_off in vfs[vf_i:vf_i + n_el]:
                    at = (blob + buf_offs[buf_id] + mf_off + el_off, stride)
                    if dtype == 0:
                        assert dfmt == 1, 'position not float3'
                        pos = at
                    elif dtype == 2 and dfmt in (1, 6):  # normal: half4 (6) or float3 (1)
                        nrm = at + ({6: '<4e', 1: '<3f'}[dfmt],)
                    elif dtype == 14 and dfmt == 6:  # tangent: half4 (w = handedness)
                        tan = at + ('<4e',)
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
                                'pos': pos, 'nrm': nrm, 'tan': tan, 'uv': uv, 'face_off': face_off, 'face_count': lod_count})

    def positions(self, m):
        base, stride = m['pos']
        return [struct.unpack_from('<3f', self.data, base + v * stride) for v in range(m['vcount'])]

    def set_positions(self, m, verts):
        assert len(verts) == m['vcount'], 'vertex count must not change'
        base, stride = m['pos']
        for v, xyz in enumerate(verts):
            struct.pack_into('<3f', self.data, base + v * stride, *xyz)

    def normals(self, m, key='nrm'):   # key 'tan': the tangents
        if not m.get(key):
            return None
        base, stride, fmt = m[key]
        return [struct.unpack_from(fmt, self.data, base + v * stride)[:3] for v in range(m['vcount'])]

    def set_normals(self, m, nrms, key='nrm'):
        if not m.get(key):
            return
        assert len(nrms) == m['vcount'], 'vertex count must not change'
        base, stride, fmt = m[key]
        is4 = fmt.endswith('4e')
        for v, n in enumerate(nrms):
            off = base + v * stride
            if is4:
                w = struct.unpack_from(fmt, self.data, off)[3]
                struct.pack_into(fmt, self.data, off, float(n[0]), float(n[1]), float(n[2]), w)
            else:
                struct.pack_into(fmt, self.data, off, float(n[0]), float(n[1]), float(n[2]))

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



# ---- whole-file rewrite: meshes of one FMDL appended to another -----------------------------------------
def _container(data):
    """(version, {block: [record bytes]}, {block: bytes}) of an FMDL."""
    magic, ver, desc_off, _, _, n0, n1, s0_off, _, s1_off, _ = struct.unpack_from('<4sIQQQIIIIII', data, 0)
    if magic != b'FMDL':
        raise ValueError('not an FMDL file')
    s0, s1, p = {}, {}, desc_off
    for _ in range(n0):
        bid, count, off = struct.unpack_from('<HHI', data, p)
        p += 8
        size = S0_SIZES[bid]
        s0[bid] = [bytes(data[s0_off + off + i * size:s0_off + off + (i + 1) * size]) for i in range(count)]
    descs = []
    for _ in range(n1):
        descs.append(struct.unpack_from('<III', data, p))
        p += 12
    for bid, off, length in descs:
        end = len(data) if bid == 3 else min(len(data), s1_off + off + length)  # lengths are sometimes a bit off
        s1[bid] = bytes(data[s1_off + off:end])
    return ver, s0, s1


def _write(ver, s0, s1):
    """FMDL bytes from blocks (header, descriptors, 16-byte padded section 0, section 1)."""
    d0, b0, off, bm0 = [], [], 0, 0
    for bid in sorted(s0):
        blk = b''.join(s0[bid])
        blk += bytes(-len(blk) % 16)
        d0.append(struct.pack('<HHI', bid, len(s0[bid]), off))
        b0.append(blk)
        bm0 |= 1 << bid
        off += len(blk)
    len0 = off
    d1, b1, off, bm1 = [], [], 0, 0
    for bid in sorted(s1):
        d1.append(struct.pack('<III', bid, off, len(s1[bid])))
        b1.append(s1[bid])
        bm1 |= 1 << bid
        off += len(s1[bid])
    desc = b''.join(d0 + d1)
    desc += bytes(-len(desc) % 16)
    o0 = 64 + len(desc)
    head = struct.pack('<4sIQQQIIIIIIQ', b'FMDL', ver, 64, bm0, bm1, len(d0), len(d1), o0, len0, o0 + len0, off, 0)
    return head + desc + b''.join(b0) + b''.join(b1)


def append_meshes(a_bytes, b_bytes, mesh_ids, rename=None):
    """FMDL a with meshes mesh_ids of FMDL b added (vertices, faces with every LOD entry, vertex format,
    material instance with its textures and parameters, bone group; bones b has and a lacks are added by
    name with their parents). rename: {texture file name in b: name in the result}, so b's textures can sit
    next to a's of the same name. The new meshes join a's last mesh group, whose bounding box grows to them.
    Written by hand from the format (pes-fmdl-blender's FmdlFile.py as the reference)."""
    rename = rename or {}
    ver, A, A1 = _container(a_bytes)
    _, B, B1 = _container(b_bytes)
    A = {k: list(v) for k, v in A.items()}
    A1 = {k: bytearray(v) for k, v in A1.items()}

    def strings(blocks, s1):
        out = []
        for r in blocks.get(12, []):
            _, ln, off = struct.unpack('<HHI', r)
            out.append(s1[3][off:off + ln].decode('utf-8', 'replace'))
        return out
    a_str, b_str = strings(A, A1), strings(B, B1)
    a_idx = {t: i for i, t in enumerate(a_str)}

    def string(t):
        if t not in a_idx:
            raw = t.encode('utf-8')
            A.setdefault(12, []).append(struct.pack('<HHI', 3, len(raw), len(A1[3])))
            A1[3] += raw + b'\0'
            a_idx[t] = len(A[12]) - 1
        return a_idx[t]

    def buffers(blocks, s1):
        return [bytearray(s1[2][off:off + ln]) for _, ln, off, _ in (struct.unpack('<IIII', r) for r in blocks[14])]
    a_buf, b_buf = buffers(A, A1), buffers(B, B1)
    b_vec = B1.get(0, b'')

    # bones by name
    a_bone = {a_str[struct.unpack_from('<H', r)[0]]: i for i, r in enumerate(A.get(0, []))}
    b_bones = B.get(0, [])
    b_bone_blk1 = B1.get(1, b'')

    def bone(bi):
        r = b_bones[bi]
        name = b_str[struct.unpack_from('<H', r)[0]]
        if name in a_bone:
            return a_bone[name]
        _, parent, bbox = struct.unpack_from('<HhH', r)
        par = bone(parent) if parent >= 0 else -1
        A.setdefault(13, []).append(B[13][bbox])
        A.setdefault(0, []).append(struct.pack('<HhH', string(name), par, len(A[13]) - 1) + r[6:])
        if 1 in A1 and len(b_bone_blk1) >= 64 * len(b_bones):
            A1[1] += b_bone_blk1[64 * bi:64 * bi + 64]
        a_bone[name] = len(A[0]) - 1
        return a_bone[name]

    n_lod = struct.unpack_from('<I', A[16][0])[0] if A.get(16) else 1
    n_lod_b = struct.unpack_from('<I', B[16][0])[0] if B.get(16) else 1
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    new_ids = []
    for mi in mesh_ids:
        alpha, shadow, mat, bgrp, fmt, vcount, first_fv, fv_count, first_lod = \
            struct.unpack('<BB2xHHHH4xIIQ16x', B[3][mi])
        # vertex format + data
        n_mf, n_vf, uv0, uvn, first_mf, first_vf = struct.unpack('<BBBBHH', B[9][fmt])
        mf_start, vf_start = len(A.get(10, [])), len(A.get(11, []))
        for k in range(n_mf):
            buf, n_el, stride, typ, off = struct.unpack('<BBBBI', B[10][first_mf + k])
            chunk = b_buf[buf][off:off + vcount * stride]
            a_buf[buf] += bytes(-len(a_buf[buf]) % 16)
            A.setdefault(10, []).append(struct.pack('<BBBBI', buf, n_el, stride, typ, len(a_buf[buf])))
            a_buf[buf] += chunk
            if buf == 0:  # positions: 3 floats first
                p = np.frombuffer(chunk, np.float32).reshape(vcount, stride // 4)[:, :3]
                lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
        A.setdefault(11, []).extend(B[11][first_vf:first_vf + n_vf])
        A.setdefault(9, []).append(struct.pack('<BBBBHH', n_mf, n_vf, uv0, uvn, mf_start, vf_start))
        # faces, all LOD entries (relative to the mesh's first face vertex)
        a_buf[2] += bytes(-len(a_buf[2]) % 2)
        new_first_fv = len(a_buf[2]) // 2
        a_buf[2] += b_buf[2][first_fv * 2:(first_fv + fv_count) * 2]
        lods = B[17][first_lod:first_lod + n_lod_b]
        lods = (lods + [lods[-1]] * n_lod)[:n_lod]
        new_lod = len(A.get(17, []))
        A.setdefault(17, []).extend(lods)
        # material instance: material (shader), textures, parameters
        name, _, mat_id, n_tex, n_par, first_tex, first_par, _ = struct.unpack('<HHHBBHHI', B[4][mat])
        shader, tech = struct.unpack('<HH', B[8][mat_id])
        key = struct.pack('<HH', string(b_str[shader]), string(b_str[tech]))
        if key not in A.setdefault(8, []):
            A[8].append(key)
        new_tex = len(A.get(7, []))
        for k in range(n_tex):
            role, ref = struct.unpack('<HH', B[7][first_tex + k])
            fn, folder = struct.unpack('<HH', B[6][ref])
            fname = rename.get(b_str[fn], b_str[fn])
            A.setdefault(6, []).append(struct.pack('<HH', string(fname), string(b_str[folder])))
            A.setdefault(7, []).append(struct.pack('<HH', string(b_str[role]), len(A[6]) - 1))
        new_par = len(A[7])
        for k in range(n_par):
            role, ref = struct.unpack('<HH', B[7][first_par + k])
            A1.setdefault(0, bytearray())
            A1[0] += b_vec[ref * 16:ref * 16 + 16]
            A[7].append(struct.pack('<HH', string(b_str[role]), len(A1[0]) // 16 - 1))
        A.setdefault(4, []).append(struct.pack('<HHHBBHHI', string(b_str[name]), 0, A[8].index(key),
                                               n_tex, n_par, new_tex, new_par, 0))
        # bone group (vertex bone indices are local to it: unchanged)
        g = B[5][bgrp]
        _, cnt = struct.unpack_from('<HH', g)
        ids = [bone(struct.unpack_from('<H', g, 4 + 2 * k)[0]) for k in range(min(cnt, 32))]
        grp = bytearray(g)
        for k, i in enumerate(ids):
            struct.pack_into('<H', grp, 4 + 2 * k, i)
        A.setdefault(5, []).append(bytes(grp))
        A[3].append(struct.pack('<BB2xHHHH4xIIQ16x', alpha, shadow, len(A[4]) - 1, len(A[5]) - 1, len(A[9]) - 1,
                                vcount, new_first_fv, fv_count, new_lod))
        new_ids.append(len(A[3]) - 1)
    # mesh group: the new meshes join the group of a's last mesh, its box grows to them
    if new_ids:
        last = len(A[3]) - len(new_ids) - 1
        for i, r in enumerate(A[2]):
            grp_id, count, first, bbox = struct.unpack_from('<HHHH', r, 4)
            if first <= last < first + count:
                if first + count == new_ids[0]:
                    rec = bytearray(r)
                    struct.pack_into('<H', rec, 6, count + len(new_ids))
                    A[2][i] = bytes(rec)
                else:
                    rec = bytearray(r)
                    struct.pack_into('<HH', rec, 6, len(new_ids), new_ids[0])
                    A[2].append(bytes(rec))
                if np.isfinite(lo).all():
                    mx, mn = np.array(struct.unpack_from('<4f', A[13][bbox])), np.array(struct.unpack_from('<4f', A[13][bbox], 16))
                    mx[:3], mn[:3] = np.maximum(mx[:3], hi), np.minimum(mn[:3], lo)
                    A[13][bbox] = struct.pack('<8f', *mx, *mn)
                break
    # buffers back into section 1 block 2
    blob, recs = bytearray(), []
    for i, b in enumerate(a_buf):
        b = b + bytes(-len(b) % 16)
        recs.append(struct.pack('<IIII', 1 if i == len(a_buf) - 1 else 0, len(b), len(blob), 0))
        blob += b
    A[14] = recs
    A1[2] = blob
    return _write(ver, A, {k: bytes(v) for k, v in A1.items()})



def plain_hair_material(data, mesh_ids):
    """Meshes on a hair-transfer material (shader *_nrmuv: colour from the face texture under the card,
    Base_Tex_2 by UV1) drawn with a new plain strand material instead: same textures but Base_Tex_2, same
    parameters, the plain hair shader. For a beard base's cards when no plain material of their atlas
    exists to borrow (fit.beard_cards_plain). -> FMDL bytes."""
    ver, A, A1 = _container(data)
    A = {k: list(v) for k, v in A.items()}
    A1 = {k: bytearray(v) for k, v in A1.items()}
    names = []
    for r in A[12]:
        _, ln, off = struct.unpack('<HHI', r)
        names.append(A1[3][off:off + ln].decode('utf-8', 'replace'))
    idx = {t: i for i, t in enumerate(names)}

    def string(t):
        if t not in idx:
            raw = t.encode('utf-8')
            A[12].append(struct.pack('<HHI', 3, len(raw), len(A1[3])))
            A1[3] += raw + b'\0'
            idx[t] = len(A[12]) - 1
        return idx[t]
    plain = lambda t: t.replace('_nrmuv', '').replace('_NrmUV', '')  # noqa: E731
    for mi in mesh_ids:
        rec = bytearray(A[3][mi])
        mat = struct.unpack_from('<H', rec, 4)[0]
        name, _, mat_id, n_tex, n_par, first_tex, first_par, _ = struct.unpack('<HHHBBHHI', A[4][mat])
        sh, te = struct.unpack('<HH', A[8][mat_id])
        key = struct.pack('<HH', string(plain(names[sh])), string(plain(names[te])))
        if key not in A[8]:
            A[8].append(key)
        new_tex = len(A[7])
        for k in range(n_tex):
            role, ref = struct.unpack('<HH', A[7][first_tex + k])
            if not names[role].startswith('Base_Tex_2'):
                A[7].append(A[7][first_tex + k])
        A[4].append(struct.pack('<HHHBBHHI', string('fox_hair_mat'), 0, A[8].index(key), len(A[7]) - new_tex,
                                n_par, new_tex, first_par, 0))
        struct.pack_into('<H', rec, 4, len(A[4]) - 1)
        A[3][mi] = bytes(rec)
    return _write(ver, A, {k: bytes(v) for k, v in A1.items()})


def replace_mesh_geometry(data, mesh_idx, positions, normals, tangents, uvs, faces, colors=None):
    """Replace mesh `mesh_idx`'s vertex & index buffers with newly synthesized geometry while preserving its
    material, textures, shader, bone group (`sk_head` skinning), and mesh group. Allocates a dedicated vertex
    format record so no sibling mesh is affected, updates all LOD entries, and expands the group bounding box.
    positions/normals/tangents: (N, 3) float32; uvs: (N, 2) float32; faces: (M, 3) uint16 (FMDL CW winding);
    colors: optional (N, 4) uint8. -> FMDL bytes."""
    pos = np.ascontiguousarray(positions, np.float32)
    nrm = np.ascontiguousarray(normals, np.float32)
    tan = np.ascontiguousarray(tangents, np.float32)
    uv = np.ascontiguousarray(uvs, np.float32)
    tri = np.ascontiguousarray(faces, np.uint16).reshape(-1, 3)
    vcount = len(pos)
    if vcount == 0 or len(tri) == 0:
        raise ValueError('empty geometry')
    if vcount > 65535:
        raise ValueError(f'vcount {vcount} exceeds FMDL uint16 index limit (65535)')
    if int(tri.max()) >= vcount:
        raise ValueError('face index out of range')
    if colors is None:
        col = np.broadcast_to(np.array([28, 0, 96, 255], np.uint8), (vcount, 4)).copy()
    else:
        col = np.ascontiguousarray(colors, np.uint8)

    ver, A, A1 = _container(data)
    A = {k: list(v) for k, v in A.items()}
    A1 = {k: bytearray(v) for k, v in A1.items()}

    names = []
    for r in A.get(12, []):
        _, ln, off = struct.unpack('<HHI', r)
        names.append(A1[3][off:off + ln].decode('utf-8', 'replace'))

    a_buf = [bytearray(A1[2][off:off + ln]) for _, ln, off, _ in (struct.unpack('<IIII', r) for r in A[14])]
    alpha, shadow, mat, bgrp, fmt, _old_vc, _old_fv, _old_fvc, first_lod = \
        struct.unpack('<BB2xHHHH4xIIQ16x', A[3][mesh_idx])

    # Find local index of sk_head inside this mesh's bone group (fallback 0)
    sk_head_local = 0
    if bgrp < len(A.get(5, [])):
        g = A[5][bgrp]
        _, cnt = struct.unpack_from('<HH', g)
        for k in range(min(cnt, 32)):
            bi = struct.unpack_from('<H', g, 4 + 2 * k)[0]
            if bi < len(A.get(0, [])):
                bname = names[struct.unpack_from('<H', A[0][bi])[0]]
                if bname == 'sk_head':
                    sk_head_local = k
                    break

    # Decode this mesh's vertex format elements and build fresh buf 0 / buf 1 chunks
    n_mf, n_vf, uv0_f, uvn_f, first_mf, first_vf = struct.unpack('<BBBBHH', A[9][fmt])
    mfs = [struct.unpack('<BBBBI', A[10][first_mf + k]) for k in range(n_mf)]
    vfs = [struct.unpack('<BBH', A[11][first_vf + k]) for k in range(n_vf)]

    # Determine per-buffer stride and pack each buffer used by this mesh
    buf_strides = {}
    for buf_id, _nel, stride, _typ, _off in mfs:
        buf_strides[buf_id] = stride
    buf_data = {bid: bytearray(vcount * st) for bid, st in buf_strides.items()}

    nrm4 = np.hstack([nrm, np.ones((vcount, 1), np.float32)])
    tan4 = np.hstack([tan, np.ones((vcount, 1), np.float32)])
    bw = np.zeros((vcount, 4), np.uint8)
    bw[:, 0] = 255
    bi_arr = np.zeros((vcount, 4), np.uint8)
    bi_arr[:, 0] = sk_head_local
    uv1_default = np.full((vcount, 2), 0.5, np.float32)

    vf_i = 0
    for buf_id, n_el, stride, _typ, _off in mfs:
        view = np.frombuffer(buf_data[buf_id], dtype=np.uint8).reshape(vcount, stride)
        for dtype, dfmt, el_off in vfs[vf_i:vf_i + n_el]:
            if dtype == 0 and dfmt == 1:          # position float3
                view[:, el_off:el_off + 12] = pos.view(np.uint8).reshape(vcount, 12)
            elif dtype == 2 and dfmt == 6:        # normal half4
                view[:, el_off:el_off + 8] = nrm4.astype('<f2').view(np.uint8).reshape(vcount, 8)
            elif dtype == 14 and dfmt == 6:       # tangent half4
                view[:, el_off:el_off + 8] = tan4.astype('<f2').view(np.uint8).reshape(vcount, 8)
            elif dtype == 3 and dfmt == 8:        # vertex color ubyte4
                view[:, el_off:el_off + 4] = col
            elif dtype == 1 and dfmt == 8:        # bone weights ubyte4
                view[:, el_off:el_off + 4] = bw
            elif dtype == 7 and dfmt == 9:        # bone indices ubyte4
                view[:, el_off:el_off + 4] = bi_arr
            elif dtype == 8:                      # uv0 half2 (7) or float2 (2)
                if dfmt == 7:
                    view[:, el_off:el_off + 4] = uv.astype('<f2').view(np.uint8).reshape(vcount, 4)
                elif dfmt == 2:
                    view[:, el_off:el_off + 8] = uv.view(np.uint8).reshape(vcount, 8)
            elif dtype == 9:                      # uv1 half2 (7) or float2 (2)
                if dfmt == 7:
                    view[:, el_off:el_off + 4] = uv1_default.astype('<f2').view(np.uint8).reshape(vcount, 4)
                elif dfmt == 2:
                    view[:, el_off:el_off + 8] = uv1_default.view(np.uint8).reshape(vcount, 8)
        vf_i += n_el

    # Append new vertex chunks (16-byte aligned) and allocate a dedicated format entry
    new_buf_offs = {}
    for bid, chunk in buf_data.items():
        a_buf[bid] += bytes(-len(a_buf[bid]) % 16)
        new_buf_offs[bid] = len(a_buf[bid])
        a_buf[bid] += chunk

    mf_start = len(A[10])
    vf_start = len(A[11])
    for buf_id, n_el, stride, typ, _old_off in mfs:
        A[10].append(struct.pack('<BBBBI', buf_id, n_el, stride, typ, new_buf_offs[buf_id]))
    A[11].extend(A[11][first_vf:first_vf + n_vf])
    new_fmt = len(A[9])
    A[9].append(struct.pack('<BBBBHH', n_mf, n_vf, uv0_f, uvn_f, mf_start, vf_start))

    # Append face indices (uint16) and update all LOD entries for this mesh
    a_buf[2] += bytes(-len(a_buf[2]) % 2)
    new_first_fv = len(a_buf[2]) // 2
    fv_count = int(tri.size)
    a_buf[2] += tri.astype('<u2').tobytes()

    n_lod = struct.unpack_from('<I', A[16][0])[0] if A.get(16) else 1
    if A.get(17) and first_lod < len(A[17]):
        for k in range(min(n_lod, len(A[17]) - first_lod)):
            A[17][first_lod + k] = struct.pack('<II', 0, fv_count)

    A[3][mesh_idx] = struct.pack('<BB2xHHHH4xIIQ16x', alpha, shadow, mat, bgrp, new_fmt,
                                 vcount, new_first_fv, fv_count, first_lod)

    # Expand containing mesh group's bounding box so frustum culling never clips the new hair
    lo, hi = pos.min(0).astype(np.float64), pos.max(0).astype(np.float64)
    for r in A.get(2, []):
        _gid, count, first, bbox = struct.unpack_from('<HHHH', r, 4)
        if first <= mesh_idx < first + count and bbox < len(A.get(13, [])):
            mx = np.array(struct.unpack_from('<4f', A[13][bbox]), np.float64)
            mn = np.array(struct.unpack_from('<4f', A[13][bbox], 16), np.float64)
            mx[:3], mn[:3] = np.maximum(mx[:3], hi), np.minimum(mn[:3], lo)
            A[13][bbox] = struct.pack('<8f', *mx, *mn)
            break

    blob, recs = bytearray(), []
    for i, b in enumerate(a_buf):
        b = b + bytes(-len(b) % 16)
        recs.append(struct.pack('<IIII', 1 if i == len(a_buf) - 1 else 0, len(b), len(blob), 0))
        blob += b
    A[14] = recs
    A1[2] = blob
    return _write(ver, A, {k: bytes(v) for k, v in A1.items()})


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
