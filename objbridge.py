"""Blender Bridge (.obj Export / Import) for Okarin Face Generator.

Exports a built PES 2021 face folder (`face_high.fmdl` + `hair_high.fmdl` + textures) as a
standard Wavefront `.obj` + `.mtl` ready to open directly in Blender with full textures and
clean mesh group names (`face_high__m0`, `hair_high__m0`, ...).

Imports a Blender-sculpted `.obj` back into `face.fpk`, strictly validating vertex count & order
per mesh group ("Keep Vertex Order" in Blender), updating vertex positions AND recomputing smooth
vertex normals (`fmdl.set_normals`), so sculpted geometry shades cleanly in PES 2021 Fox Engine.

CLI usage:
    python objbridge.py export <face_dir> <out.obj>
    python objbridge.py import <in.obj> <face_dir> [out_root] [player_id]
"""
from pathlib import Path
import sys
import numpy as np

import fpk
import ftex
from fmdl import Fmdl


def _compute_normals_cw(pts, faces):
    """Smooth per-vertex normals for FMDL clockwise triangle winding."""
    v = np.asarray(pts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    vn = np.zeros_like(v)
    if len(f):
        fn = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 1]] - v[f[:, 0]])
        for k in range(3):
            np.add.at(vn, f[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(ln > 1e-12, vn / np.maximum(ln, 1e-12), np.array([[0.0, 0.0, 1.0]]))
    return vn


def export_obj(face_dir, obj_path, mesh_overrides=None):
    """Export `face_high.fmdl` & `hair_high.fmdl` from `face_dir` to Wavefront `.obj` + `.mtl` + PNGs.

    mesh_overrides: optional dict {'face_high.fmdl:<idx>': (N, 3) ndarray} from live Viewport
                    so unbaked Tab 03 slider/sculpt adjustments export WYSIWYG.
    """
    face_dir = Path(face_dir)
    obj_path = Path(obj_path)
    if obj_path.suffix.lower() != '.obj':
        obj_path = obj_path.with_suffix('.obj')
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix('.mtl')
    tex_dir = obj_path.parent / f'{obj_path.stem}_textures'
    tex_dir.mkdir(parents=True, exist_ok=True)

    fpk_path = face_dir / '#Win' / 'face.fpk'
    if not fpk_path.exists():
        raise FileNotFoundError(f'face.fpk tidak ditemukan di {face_dir}')
    files = fpk.files(fpk_path.read_bytes())
    si = face_dir / 'sourceimages' / '#windx11'
    overrides = mesh_overrides or {}

    mtl_lines = ['# Okarin Face Generator — Blender Bridge MTL']
    written_mats = set()
    written_tex = {}

    def _export_tex(ftex_name):
        if not ftex_name:
            return None
        stem = Path(ftex_name).stem
        if stem in written_tex:
            return written_tex[stem]
        src = si / f'{stem}.ftex'
        if not src.exists():
            return None
        try:
            img = ftex.to_image(src.read_bytes()).convert('RGBA')
            png_name = f'{stem}.png'
            img.save(tex_dir / png_name)
            rel = f'{tex_dir.name}/{png_name}'
            written_tex[stem] = rel
            return rel
        except Exception:  # noqa: BLE001
            return None

    obj_lines = [
        '# OKARIN_OBJ_BRIDGE v1',
        '# Blender tip: enable "Keep Vertex Order" when importing & exporting OBJ.',
        f'mtllib {mtl_path.name}',
    ]
    v_off = 1
    vt_off = 1
    vn_off = 1
    n_meshes = 0
    total_verts = 0

    for fmdl_name in ('face_high.fmdl', 'hair_high.fmdl'):
        if fmdl_name not in files:
            continue
        fm = Fmdl(files[fmdl_name])
        stem = Path(fmdl_name).stem
        for m in fm.meshes:
            pts = np.asarray(fm.positions(m), dtype=np.float64)
            key_ov = f'{fmdl_name}:{m["index"]}'
            if key_ov in overrides and len(overrides[key_ov]) == len(pts):
                pts = np.asarray(overrides[key_ov], dtype=np.float64)
            faces = np.asarray(fm.faces(m), dtype=np.int64)
            uvs = np.asarray(fm.uvs(m), dtype=np.float64) if m.get('uv') else np.zeros((len(pts), 2), np.float64)
            nrms = fm.normals(m)
            if nrms is None or len(nrms) != len(pts):
                nrms = _compute_normals_cw(pts, faces)
            else:
                nrms = np.asarray(nrms, dtype=np.float64)

            grp = f'{stem}__m{m["index"]}'
            mat_key = f'{grp}_{m["material"].replace(" ", "_")}'
            tex_srgb = m['textures'].get('Base_Tex_SRGB', '')
            rel_tex = _export_tex(tex_srgb)
            if mat_key not in written_mats:
                written_mats.add(mat_key)
                mtl_lines.append(f'\nnewmtl {mat_key}')
                mtl_lines.append('Ka 0.05 0.05 0.05')
                mtl_lines.append('Kd 0.85 0.85 0.85')
                mtl_lines.append('Ks 0.12 0.12 0.12')
                mtl_lines.append('Ns 32.0')
                mtl_lines.append('d 1.0')
                if rel_tex:
                    mtl_lines.append(f'map_Kd {rel_tex}')
                    if not m['material'].startswith('fox_skin'):
                        mtl_lines.append(f'map_d {rel_tex}')

            obj_lines.append(f'\n# group {grp} vcount={len(pts)} material={m["material"]}')
            obj_lines.append(f'o {grp}')
            obj_lines.append(f'g {grp}')
            obj_lines.append(f'usemtl {mat_key}')
            for x, y, z in pts:
                obj_lines.append(f'v {x:.6f} {y:.6f} {z:.6f}')
            for u, v_ in uvs:
                obj_lines.append(f'vt {u:.6f} {1.0 - v_:.6f}')
            for nx, ny, nz in nrms:
                obj_lines.append(f'vn {nx:.5f} {ny:.5f} {nz:.5f}')
            # Flip CW -> CCW face winding for Blender outward shading (vertex order stays 100% identical!)
            for a, b, c in faces:
                if a == b or b == c or a == c:
                    continue
                ia, ib, ic = int(a) + v_off, int(c) + v_off, int(b) + v_off
                ta, tb, tc = int(a) + vt_off, int(c) + vt_off, int(b) + vt_off
                na, nb, nc = int(a) + vn_off, int(c) + vn_off, int(b) + vn_off
                obj_lines.append(f'f {ia}/{ta}/{na} {ib}/{tb}/{nb} {ic}/{tc}/{nc}')
            v_off += len(pts)
            vt_off += len(uvs)
            vn_off += len(nrms)
            n_meshes += 1
            total_verts += len(pts)

    mtl_path.write_text('\n'.join(mtl_lines) + '\n', encoding='utf-8')
    obj_path.write_text('\n'.join(obj_lines) + '\n', encoding='utf-8')
    return {
        'obj': str(obj_path),
        'mtl': str(mtl_path),
        'meshes': n_meshes,
        'verts': total_verts,
        'textures': len(written_tex),
    }


def _parse_obj_groups(obj_path):
    """Parse vertex lists per object/group (`o <name>` / `g <name>`) from an OBJ file."""
    groups = {}
    order = []
    cur = None
    with open(obj_path, 'r', encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('o ') or (line.startswith('g ') and cur is None):
                name = line[2:].strip().split()[0]
                # Blender sometimes appends '.001' or '_mesh' — keep canonical prefix if present
                if name not in groups:
                    groups[name] = []
                    order.append(name)
                cur = name
            elif line.startswith('g '):
                name = line[2:].strip().split()[0]
                if '__m' in name:
                    if name not in groups:
                        groups[name] = []
                        order.append(name)
                    cur = name
            elif line.startswith('v '):
                parts = line.split()
                if len(parts) >= 4:
                    if cur is None:
                        cur = '__default__'
                        groups[cur] = []
                        order.append(cur)
                    groups[cur].append((float(parts[1]), float(parts[2]), float(parts[3])))
    return order, {k: np.asarray(v, dtype=np.float64) for k, v in groups.items() if v}


def _resolve_group(groups, fmdl_stem, m_idx):
    """Match an OBJ group name back to (`fmdl_stem`, `m_idx`), handling Blender `.001` suffixes."""
    exact = f'{fmdl_stem}__m{m_idx}'
    if exact in groups:
        return groups[exact]
    for k, arr in groups.items():
        base_k = k.split('.')[0]
        if base_k == exact or base_k.endswith(f'_{exact}'):
            return arr
    return None


def import_obj(obj_path, face_dir, out_root=None, player_id=None):
    """Import Blender-sculpted `.obj` vertices back into `face_dir/#Win/face.fpk`.

    Validates exact vertex count per mesh group before writing anything. Recomputes smooth
    vertex normals (`fmdl.set_normals`) on every modified mesh.
    """
    obj_path = Path(obj_path)
    face_dir = Path(face_dir)
    if not obj_path.exists():
        raise FileNotFoundError(f'File OBJ tidak ditemukan: {obj_path}')
    fpk_path = face_dir / '#Win' / 'face.fpk'
    if not fpk_path.exists():
        raise FileNotFoundError(f'face.fpk tidak ditemukan di {face_dir}')

    order, groups = _parse_obj_groups(obj_path)
    if not groups:
        import lang
        raise ValueError(lang.T('File OBJ kosong (tidak ada vertex `v`).'))

    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    fms = {n: Fmdl(files[n]) for n in ('face_high.fmdl', 'hair_high.fmdl') if n in files}

    # Allow single-object merged OBJ if total vertex count equals sum of all meshes in exact export order
    all_meshes = [(fn, fm, m) for fn, fm in fms.items() for m in fm.meshes]
    merged_slice = None
    if len(groups) == 1 and '__m' not in order[0]:
        only_v = groups[order[0]]
        tot_v = sum(m['vcount'] for _, _, m in all_meshes)
        if len(only_v) == tot_v:
            merged_slice = {}
            off = 0
            for fn, _fm, m in all_meshes:
                merged_slice[f'{Path(fn).stem}__m{m["index"]}'] = only_v[off:off + m['vcount']]
                off += m['vcount']
            groups = merged_slice

    matched = []
    mismatches = []
    for fn, fm, m in all_meshes:
        stem = Path(fn).stem
        arr = _resolve_group(groups, stem, m['index'])
        if arr is None:
            continue
        if len(arr) != m['vcount']:
            mismatches.append(f'{stem}__m{m["index"]} (OBJ: {len(arr)}, FMDL: {m["vcount"]})')
        else:
            matched.append((fn, fm, m, arr))

    if mismatches:
        import lang
        raise ValueError(
            lang.T('Jumlah vertex tidak cocok pada: ') + ', '.join(mismatches[:4])
            + lang.T('.\nDi Blender, pastikan opsi "Keep Vertex Order" aktif saat Import & Export OBJ dan jangan menambah/menghapus vertex.')
        )
    if not matched:
        import lang
        raise ValueError(
            lang.T('Tidak ada grup mesh PES (`face_high__m0`, `hair_high__m0`, ...) yang cocok di file OBJ ini.\n'
                   'Gunakan file .obj hasil Export dari Okarin (jangan ubah nama objek di Blender).')
        )

    n_updated = 0
    moved_verts = 0
    max_delta_mm = 0.0
    changed_fmdls = set()

    for fn, fm, m, new_v in matched:
        orig_v = np.asarray(fm.positions(m), dtype=np.float64)
        diff = np.linalg.norm(new_v - orig_v, axis=1)
        m_max = float(diff.max() * 1000.0) if len(diff) else 0.0
        if m_max < 1e-3:
            continue
        fm.set_positions(m, [tuple(p) for p in new_v])
        old_n = fm.normals(m)
        if old_n is not None:
            faces = np.asarray(fm.faces(m), dtype=np.int64)
            vn = _compute_normals_cw(new_v, faces)
            # Blend new smooth normals cleanly where vertices moved (preserves untouched border normals!)
            wn = np.clip((diff * 1000.0) / 0.35, 0.0, 1.0)[:, None]
            bl = np.asarray(old_n, dtype=np.float64) * (1.0 - wn) + vn * wn
            bl /= np.linalg.norm(bl, axis=1, keepdims=True) + 1e-12
            fm.set_normals(m, bl)
        n_updated += 1
        moved_verts += int((diff > 1e-5).sum())
        max_delta_mm = max(max_delta_mm, m_max)
        changed_fmdls.add(fn)

    if changed_fmdls:
        fpk_path.write_bytes(fpk.replace(raw, {fn: bytes(fms[fn].data) for fn in changed_fmdls}))
        # Reset unbaked local sculpt files so GUI Viewport loads the Blender-baked geometry 1:1
        if out_root and player_id:
            for pat in (f'sculpt_{player_id}.npz', f'sculptbuilt_{player_id}.npz'):
                sf = Path(out_root) / pat
                if sf.exists():
                    sf.unlink()

    return {
        'meshes_matched': len(matched),
        'meshes_updated': n_updated,
        'verts_moved': moved_verts,
        'max_delta_mm': round(max_delta_mm, 2),
    }


def _cli():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1].lower()
    if cmd == 'export' and len(sys.argv) >= 4:
        res = export_obj(sys.argv[2], sys.argv[3])
        print('OBJ exported:', res)
    elif cmd == 'import' and len(sys.argv) >= 4:
        out_r = sys.argv[4] if len(sys.argv) > 4 else None
        pid = sys.argv[5] if len(sys.argv) > 5 else None
        res = import_obj(sys.argv[2], sys.argv[3], out_r, pid)
        print('OBJ imported:', res)
    else:
        raise SystemExit('usage: objbridge.py export <face_dir> <out.obj> | import <in.obj> <face_dir>')


if __name__ == '__main__':
    _cli()
