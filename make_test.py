"""Build a Sider-ready face folder from a base face: apply an edit to its FMDLs, retarget it to
a player ID, and repack face.fpk.
usage (nose test): python make_test.py <src face folder (has #Win/)> <out root> <player id>
       -> writes <out root>/<player id>/
"""
import math
import os
import re
import shutil
import sys
from pathlib import Path
from fmdl import Fmdl
import fpk

ID_PATH = re.compile(r'/face/real/?(\d+)/', re.IGNORECASE)
REAL_TEX_DIR = re.compile(r'^(?:/Assets?/pes\d+|/?Asset)?/model/character/face/real/?[^/]+/[^.]*$', re.IGNORECASE)
COMMON_TEX_DIR = re.compile(r'^(?:/Assets?/pes\d+|/?Asset)?/model/character/common/sourceimages/?$', re.IGNORECASE)


def rmtree(p):
    """shutil.rmtree that also deletes read-only files (faces from some patches are read-only)."""
    def writable(func, path, exc):
        os.chmod(path, 0o666)
        func(path)
    shutil.rmtree(p, onexc=writable)


def copytree(src, dst):
    """Copy contents only: copy2 would carry a read-only flag over and the output could not be
    rewritten (PermissionError on face.fpk)."""
    shutil.copytree(src, dst, copy_function=shutil.copyfile)


def retarget(fm: Fmdl, player_id: str):
    """Normalize EVERY player texture folder path (/Assets/pes15|pes16/.../face/real/<id>/<sub?>/) to the
    single canonical PES 2021 folder `/Assets/pes16/model/character/face/real/<player_id>/sourceimages/`
    (and common texture folders to `/Assets/pes16/model/character/common/sourceimages/`) so mixing PES15/PES16
    or modded patch donors never leaves 2 conflicting texture folders inside face.fpk!"""
    canon_real = f'/Assets/pes16/model/character/face/real/{player_id}/sourceimages/'
    canon_common = '/Assets/pes16/model/character/common/sourceimages/'

    def _norm(s):
        sn = s.replace('\\', '/') if '\\' in s else s
        if REAL_TEX_DIR.match(sn):
            return canon_real
        if COMMON_TEX_DIR.match(sn):
            return canon_common
        return ID_PATH.sub(f'/face/real/{player_id}/', sn) if ID_PATH.search(sn) else s

    fm.rename_strings(_norm)


def build(src, out_root, player_id, edit, textures=None, fpk_files=None):
    """edit(name, Fmdl) moves vertices in place for every .fmdl in face.fpk; fpk_files {name:
    bytes} replace other face.fpk entries (e.g. face_diff.bin); textures {ftex filename: bytes}
    replace files in sourceimages/#windx11. Returns the output folder."""
    src, out = Path(src), Path(out_root) / player_id
    if out.exists():
        rmtree(out)
    copytree(src, out)
    fpk_path = out / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    new = dict(fpk_files or {})
    assert set(new) <= set(fpk.files(raw)), f'not in face.fpk: {set(new) - set(fpk.files(raw))}'
    for name, body in fpk.files(raw).items():
        if not name.endswith('.fmdl'):
            continue
        fm = Fmdl(new.get(name, body))
        retarget(fm, player_id)
        if name not in (fpk_files or {}):  # supplied models (e.g. donor hair) arrive already shaped
            edit(name, fm)
        # shortcut: normals/tangents and bounding boxes are not recomputed; fine for moderate
        # reshaping, needs recomputing for large edits.
        new[name] = bytes(fm.data)
        assert {m.group(1) for s in Fmdl(new[name]).strings for m in ID_PATH.finditer(s)} <= {player_id}
    fpk_path.write_bytes(fpk.replace(raw, new))
    # GzsTool extracts beside the archive are not read by the game and would now be stale
    shutil.rmtree(out / '#Win' / 'face_fpk', ignore_errors=True)
    (out / '#Win' / 'face.fpk.xml').unlink(missing_ok=True)
    for name, data in (textures or {}).items():  # may add new files (donor hair textures)
        (out / 'sourceimages' / '#windx11' / name).write_bytes(data)
    return out


def nose_test(src, out_root, player_id, radius=0.035, push=0.015, widen=0.6):
    state = {}

    def edit(name, fm):
        if name != 'face_high.fmdl':
            return
        tip = max((v for m in fm.meshes for v in fm.positions(m)), key=lambda v: v[2])
        state['tip'] = tip
        for m in fm.meshes:
            new = []
            for x, y, z in fm.positions(m):
                w = math.exp(-(math.dist((x, y, z), tip) / radius) ** 2)  # seams stay closed
                new.append((x + (x - tip[0]) * widen * w, y, z + push * w))
            fm.set_positions(m, new)

    out = build(src, out_root, player_id, edit)
    again = Fmdl(fpk.files((out / '#Win' / 'face.fpk').read_bytes())['face_high.fmdl'])
    new_tip = max((v for m in again.meshes for v in again.positions(m)), key=lambda v: v[2])
    assert abs(new_tip[2] - (state['tip'][2] + push)) < 1e-4
    print(f"nose tip z {state['tip'][2]:.4f} -> {new_tip[2]:.4f}; written {out}")


if __name__ == '__main__':
    nose_test(*sys.argv[1:4])
