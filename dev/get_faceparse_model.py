"""Download the 512x512 BiSeNet ResNet18 Face-Parsing ONNX weights (~50.7 MB) into models/faceparse/resnet18.onnx.

Usage:
    .venv\\Scripts\\python.exe dev\\get_faceparse_model.py
"""
from pathlib import Path
import sys
import urllib.request

URL = 'https://huggingface.co/yakhyo/uniface-weights/resolve/main/parsing_resnet18.onnx'
DST = Path(__file__).resolve().parent.parent / 'models' / 'faceparse' / 'resnet18.onnx'


def main():
    if DST.is_file() and DST.stat().st_size > 40_000_000:
        print(f'Already present: {DST} ({DST.stat().st_size / 2**20:.1f} MB)')
        return
    DST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DST.with_suffix('.onnx.tmp')
    print(f'Downloading {URL} -> {DST} ...', flush=True)
    urllib.request.urlretrieve(URL, tmp)
    tmp.replace(DST)
    print(f'Done: {DST} ({DST.stat().st_size / 2**20:.1f} MB)')


if __name__ == '__main__':
    sys.exit(main() or 0)
