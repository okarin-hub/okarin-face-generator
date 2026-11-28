"""Package a built face for Sider: cpk-root layout + miniface + preview + ZIP, optional install.

<out root>/<player name>/
    Asset/model/character/face/real/<id>/...        face folder (face.fpk, sourceimages)
    common/render/symbol/player/<id>.dds             menu miniface (180x180 DXT5)
    preview.png                                      front / 3-4 / side
    <player name>_<id>.zip                           Asset + common, drop into any cpk.root

usage: python export.py <built face dir> <player name> <id> [out root] [--install <cpk root>] [--mini <png>]
       (--mini: use this 180x180 RGBA image as the miniface instead of the render)
       python export.py --restore <id> <cpk root>
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path
from PIL import Image
import portrait
from make_test import copytree, rmtree

FACE_REL = Path('Asset/model/character/face/real')
MINI_REL = Path('common/render/symbol/player')


def safe_name(name):
    return re.sub(r'[<>:"/\\|?*]', '_', name).strip() or 'player'


def longpath(p):
    """Absolute path with the \\\\?\\ prefix on Windows: the cpk layout is deep and Windows long
    path support is often off (MAX_PATH 260)."""
    p = Path(p).resolve()
    return Path('\\\\?\\' + str(p)) if sys.platform == 'win32' and not str(p).startswith('\\\\?\\') else p


def export(face_dir, name, player_id, out_root='HASIL', mini=None):
    face_dir = longpath(face_dir)
    dest = longpath(out_root) / safe_name(name)
    if dest.exists():
        rmtree(dest)
    copytree(face_dir, dest / FACE_REL / player_id)
    # Verify arm_bsm.ftex and thigh_bsm.ftex (matched to the face's skin tone) are bundled in the export
    texdir = dest / FACE_REL / player_id / 'sourceimages' / '#windx11'
    bundled = [t for t in ('arm_bsm.ftex', 'thigh_bsm.ftex') if (texdir / t).exists()]
    if bundled:
        print('body skin textures bundled in face export:', ', '.join(bundled))
    (dest / MINI_REL).mkdir(parents=True)
    im = portrait.miniface(face_dir) if mini is None else Image.open(mini).convert('RGBA').resize((portrait.MINI, portrait.MINI))
    (dest / MINI_REL / f'{player_id}.dds').write_bytes(portrait.miniface_dds(im))
    portrait.preview(face_dir).save(dest / 'preview.png')
    zpath = dest / f'{safe_name(name)}_{player_id}.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.rglob('*')):
            if f.is_file() and f.suffix != '.zip' and f.name != 'preview.png':
                z.write(f, f.relative_to(dest).as_posix())
    return dest


def install(dest, player_id, cpk_root):
    """Copy the exported face + miniface into a Sider cpk.root. The first time a player is
    replaced, its existing face folder / miniface is kept as <id>.bak / <id>.dds.bak."""
    cpk_root, dest = longpath(cpk_root), longpath(dest)
    face_dst = cpk_root / FACE_REL / player_id
    if face_dst.exists():
        bak = face_dst.with_name(player_id + '.bak')
        if bak.exists():
            rmtree(face_dst)          # original already safe in .bak
        else:
            face_dst.rename(bak)
    copytree(Path(dest) / FACE_REL / player_id, face_dst)
    mini_dst = cpk_root / MINI_REL / f'{player_id}.dds'
    mini_dst.parent.mkdir(parents=True, exist_ok=True)
    if mini_dst.exists() and not mini_dst.with_suffix('.dds.bak').exists():
        mini_dst.rename(mini_dst.with_suffix('.dds.bak'))
    shutil.copyfile(Path(dest) / MINI_REL / f'{player_id}.dds', mini_dst)
    return face_dst, mini_dst


def restore(player_id, cpk_root):
    """Undo install: bring back <id>.bak / <id>.dds.bak, or remove our files if there was none."""
    cpk_root = longpath(cpk_root)
    face_dst = cpk_root / FACE_REL / player_id
    bak = face_dst.with_name(player_id + '.bak')
    done = []
    if bak.exists():
        if face_dst.exists():
            rmtree(face_dst)
        bak.rename(face_dst)
        done.append('face dikembalikan dari backup')
    mini = cpk_root / MINI_REL / f'{player_id}.dds'
    mini_bak = mini.with_suffix('.dds.bak')
    if mini_bak.exists():
        mini.unlink(missing_ok=True)
        mini_bak.rename(mini)
        done.append('miniface dikembalikan dari backup')
    elif mini.exists():
        mini.unlink()
        done.append('miniface buatan dihapus (tidak ada backup)')
    return done or ['tidak ada backup untuk ID ini']


def run_cli(argv):
    args = list(argv)
    if args[0] == '--restore':  # export.py --restore <id> <cpk root>
        print('\n'.join(restore(args[1], args[2])), flush=True)
        return
    cpk = mini = None
    if '--mini' in args:
        i = args.index('--mini')
        mini = args[i + 1]
        args = args[:i] + args[i + 2:]
    if '--install' in args:
        i = args.index('--install')
        cpk = args[i + 1]
        args = args[:i] + args[i + 2:]
    face_dir, name, pid = args[:3]
    dest = export(face_dir, name, pid, *args[3:4], mini=mini)
    print('exported', dest)
    for f in sorted(dest.rglob('*')):
        if f.is_file():
            print('  ', f.relative_to(dest), f.stat().st_size)
    if cpk:
        print('installed', *install(dest, pid, cpk))
    sys.stdout.flush()


if __name__ == '__main__':
    run_cli(sys.argv[1:])
