"""How well the depth model reads a face's depth from one front view, checked against the truth: library bases
rendered from the front (as fit.solve does), their landmarks found and put back on the mesh (true depth), the depth
model run on the render. Per base: the true landmark depth relative to the bases' mean shape (what one front photo
cannot show today: the fit keeps the base's) against the model's reading fitted to the mean shape.

usage: .venv/Scripts/python.exe dev/depth_audit.py [number of bases, default 60]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import base  # noqa: E402
import depthface  # noqa: E402
import fit  # noqa: E402
import landmarks  # noqa: E402
import library  # noqa: E402
import raster  # noqa: E402

# landmarks whose depth matters for the profile: nose ridge & tip, brows, lips, chin, cheekbones
KEY = [6, 197, 195, 5, 4, 1, 2, 70, 105, 107, 336, 334, 300, 0, 17, 152, 199, 50, 280, 234, 454]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    recs = library.load('library')
    rng = np.random.default_rng(0)
    rows = []
    for r in [recs[i] for i in rng.permutation(len(recs))]:
        if len(rows) >= n:
            break
        try:
            b = base.load(r['path'])
            ren = raster.render(b['verts'], b['uvs'], b['tris'], b['tex'], eyes=fit.eyes_for(b))
            lm = landmarks.detect(ren['img'])
            P = fit.back_project(ren, lm, b['verts'], b['tris'])
            ok = ~np.isnan(P[:, 0])
            if ok.sum() < 440:
                continue
            rel = depthface.landmark_depth(ren['img'], lm)
        except (ValueError, OSError, KeyError, AssertionError):
            continue
        z = P[:, 2] - np.nanmean(P[ok, 2])
        y = P[:, 1] - np.nanmean(P[ok, 1])
        rows.append((r['id'], z, y, rel, ok, P[:, :2] - np.nanmean(P[ok, :2], 0)))
        print(f"{len(rows):3d} base {r['id']}", flush=True)
    np.savez(ROOT / 'work' / 'depth_audit.npz', ids=[r[0] for r in rows], Z=np.array([r[1] for r in rows]),
             REL=np.array([r[3] for r in rows]), OK=np.array([r[4] for r in rows]), XY=np.array([r[5] for r in rows]))
    Z = np.array([r[1] for r in rows])
    mean_z = np.nanmean(Z, 0)
    err_base, err_ai, corr = [], [], []
    for _id, z, _y, rel, ok, _xy in rows:
        m = ok & ~np.isnan(mean_z)
        dev = z - mean_z                                       # this face's depth beyond the mean shape
        pred = depthface.to_metres(rel, mean_z, m) - mean_z    # the model's reading, scaled on the mean shape
        k = np.array([i for i in KEY if m[i]])
        err_base.append(np.abs(dev[k]).mean() * 1000)          # today: the fit keeps a base's depth; mean-shape error
        err_ai.append(np.abs(dev[k] - pred[k]).mean() * 1000)
        corr.append(np.corrcoef(dev[k], pred[k])[0, 1])
    print(f'\n{len(rows)} bases, key profile landmarks ({len(KEY)}):')
    print(f'  depth beyond the mean shape (what a front photo misses): {np.mean(err_base):.2f} mm mean')
    print(f'  left after the depth model: {np.mean(err_ai):.2f} mm mean   (gain {100 * (1 - np.mean(err_ai) / np.mean(err_base)):.0f}%)')
    print(f'  correlation model vs truth: median {np.median(corr):.2f}')


if __name__ == '__main__':
    main()
