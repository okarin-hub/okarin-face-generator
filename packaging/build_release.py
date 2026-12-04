"""Build a release: released/OkarinFaceGenerator-v<version>/ (exe folder + README + CHANGELOG) and a zip.

    .venv-build\\Scripts\\python.exe packaging\\build_release.py [folder]

folder: where _build/ and released/ go (default: the project folder; drive I: has little room left).
The dev tree is left as it is: PyInstaller works in _build/, the result is copied to released/.
Only code and models/ ship; work/, library/, HASIL/ and settings are created next to the exe
on the user's machine.
"""
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from version import VERSION  # noqa: E402


# a tuple: any one of these distributions (onnxruntime ships as onnxruntime or onnxruntime-directml)
BUNDLED = ('PySide6', 'shiboken6', 'mediapipe', 'numpy', 'opencv-contrib-python', 'pillow', 'matplotlib',
           'flatbuffers', 'absl-py', 'pyinstaller', ('onnxruntime', 'onnxruntime-directml'), 'protobuf')
NOTICE_ONLY = {'flatbuffers'}   # its wheel has no license file: THIRD_PARTY_NOTICES.txt names its license


def copy_licenses(dest):
    """License files of the bundled packages (from this build environment's package metadata),
    plus Python's own: LGPL / Apache / BSD texts must travel with the binaries."""
    import importlib.metadata as md
    for names in BUNDLED:
        names = names if isinstance(names, tuple) else (names,)
        dist = None
        for name in names:
            try:
                dist = md.distribution(name)
                break
            except md.PackageNotFoundError:
                pass
        if dist is None:   # a bundled package under another name would ship without its license
            sys.exit(f'build stopped: none of {names} is installed, so its license cannot be copied')
        files = [f for f in (dist.files or []) if any(k in f.name.upper() for k in ('LICENSE', 'COPYING', 'NOTICE'))]
        if not files and name not in NOTICE_ONLY:
            sys.exit(f'build stopped: {name} {dist.version} has no license file in its package metadata')
        for f in files:
            src = Path(dist.locate_file(f))
            if src.is_file():
                (dest / name).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest / name / f.name)
    # the Qt / PySide6 wheels ship no LGPL text; the official LGPL-3.0 text is kept in packaging/
    (dest / 'PySide6').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / 'packaging' / 'LGPL-3.0.txt', dest / 'PySide6' / 'LGPL-3.0.txt')
    py_license = Path(sys.base_prefix) / 'LICENSE.txt'
    if py_license.exists():
        (dest / 'python').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(py_license, dest / 'python' / 'LICENSE.txt')


def main(dest=ROOT):
    dest = Path(dest).resolve()   # PyInstaller runs in ROOT: a relative folder would split the build in two
    BUILD = dest / '_build'
    OUT = dest / 'released' / f'OkarinFaceGenerator-v{VERSION}'
    # PyInstaller's Qt hook bundles any OpenSSL it finds on PATH: from Git Bash that was Git's own (mingw64\bin)
    path = os.pathsep.join(p for p in os.environ.get('PATH', '').split(os.pathsep)
                           if not any((Path(p) / n).exists() for n in ('libssl-3-x64.dll', 'libcrypto-3-x64.dll')))
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean',
                    '--workpath', str(BUILD / 'work'), '--distpath', str(BUILD / 'dist'),
                    str(ROOT / 'packaging' / 'facebuilder.spec')], check=True, cwd=ROOT, env={**os.environ, 'PATH': path})
    stray = sorted(p.name for p in (BUILD / 'dist' / 'OkarinFaceGenerator').rglob('lib*-3-x64.dll'))
    if stray:
        sys.exit(f'build stopped: OpenSSL from outside Python bundled: {stray}')
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(BUILD / 'dist' / 'OkarinFaceGenerator', OUT)
    # gui.WORKER calls the worker by name: a mismatch with the spec makes every step fail in the exe
    for exe in ('OkarinFaceGenerator.exe', 'OkarinFaceGeneratorWorker.exe'):
        assert (OUT / exe).is_file(), f'{exe} missing from the build (spec name vs gui.WORKER)'
    shutil.copyfile(ROOT / 'packaging' / 'README_RELEASE.md', OUT / 'README.md')
    shutil.copyfile(ROOT / 'CHANGELOG.md', OUT / 'CHANGELOG.md')
    shutil.copyfile(ROOT / 'packaging' / 'THIRD_PARTY_NOTICES.txt', OUT / 'THIRD_PARTY_NOTICES.txt')
    copy_licenses(OUT / 'licenses')
    z = OUT.parent / (OUT.name + '.zip')  # not with_suffix: '.1-beta' would count as the suffix
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as f:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():
                f.write(p, Path(OUT.name) / p.relative_to(OUT))
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    print(f'release {OUT}  ({size / 2**20:.0f} MB)\nzip     {z}  ({z.stat().st_size / 2**20:.0f} MB)')


if __name__ == '__main__':
    main(*sys.argv[1:2])
