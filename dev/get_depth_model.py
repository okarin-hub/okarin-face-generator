"""Download the depth model's weights (Depth Anything V2 Small, Apache-2.0, ONNX; 99 MB) into models/depth, kept out
of git. usage: .venv/Scripts/python.exe dev/get_depth_model.py"""
import urllib.request
from pathlib import Path

URL = 'https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/resolve/main/onnx/'
DST = Path(__file__).resolve().parents[1] / 'models' / 'depth'
for name in ('model.onnx', 'model.onnx_data'):
    f = DST / name
    if not f.exists():
        print('downloading', name)
        urllib.request.urlretrieve(URL + name, f)
print('ok', DST)
