"""Build a release: released/FaceBuilder-v<version>/ (exe folder + README + CHANGELOG) and a zip.

    .venv-build\\Scripts\\python.exe packaging\\build_release.py

The dev tree is left as it is: PyInstaller works in _build/, the result is copied to released/.
Only code and models/ ship; work/, library/, HASIL/ and settings are created next to the exe
on the user's machine.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from version import VERSION  # noqa: E402

BUILD = ROOT / '_build'
OUT = ROOT / 'released' / f'FaceBuilder-v{VERSION}'


def main():
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean',
                    '--workpath', str(BUILD / 'work'), '--distpath', str(BUILD / 'dist'),
                    str(ROOT / 'packaging' / 'facebuilder.spec')], check=True, cwd=ROOT)
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(BUILD / 'dist' / 'FaceBuilder', OUT)
    shutil.copyfile(ROOT / 'packaging' / 'README_RELEASE.md', OUT / 'README.md')
    shutil.copyfile(ROOT / 'CHANGELOG.md', OUT / 'CHANGELOG.md')
    z = OUT.parent / (OUT.name + '.zip')  # not with_suffix: '.1-beta' would count as the suffix
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as f:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():
                f.write(p, Path(OUT.name) / p.relative_to(OUT))
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    print(f'release {OUT}  ({size / 2**20:.0f} MB)\nzip     {z}  ({z.stat().st_size / 2**20:.0f} MB)')


if __name__ == '__main__':
    main()
