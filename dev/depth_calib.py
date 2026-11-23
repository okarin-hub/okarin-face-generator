"""Fit depthface's calibration (models/depth/calib.npz) from dev/depth_audit.py's readings (work/depth_audit.npz):
ridge regression from the 2D landmark shape + the depth model's reading to the true landmark depth of library bases.

usage: .venv/Scripts/python.exe dev/depth_calib.py [ridge lambda, default 10]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import depthface  # noqa: E402

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
d = np.load(ROOT / 'work' / 'depth_audit.npz')
Z, REL, OK, XY = d['Z'], d['REL'], d['OK'], d['XY']
valid = OK.all(0)
X = np.array([depthface.features(rel, np.hstack([xy * [1, -1], np.zeros((468, 1))]), valid) for rel, xy in zip(REL, XY)])
Y = Z[:, valid] - Z[:, valid].mean(1, keepdims=True)
mx, my = X.mean(0), Y.mean(0)
Xc = X - mx
W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (Y - my))
np.savez_compressed(depthface.CALIB, valid=valid, mx=mx, my=my, W=W.astype(np.float32), lam=lam, n=len(Z))
print(f'calibration from {len(Z)} bases, {int(valid.sum())} landmarks -> {depthface.CALIB}')
