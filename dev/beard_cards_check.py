"""Self-check of hair.beard_faces on two synthetic cards: python dev/beard_cards_check.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hair

P = np.zeros((468, 3))
P[[hair.EAR_L, hair.EAR_R]] = [[-0.07, 1.68, 0.08], [0.07, 1.68, 0.08]]  # tragus height 1.68, ears z 0.08
skin = np.array([[0.0, 1.60, 0.15], [0.05, 1.62, 0.12]])                  # chin and jaw

def strip(y0, y1, z, x=0.0, n=4):
    """Quad strip from y0 to y1: 2n triangles."""
    ys = np.linspace(y0, y1, n + 1)
    v = np.array([[x + dx, y, z] for y in ys for dx in (0, 0.005)])
    f = [(2 * i + a, 2 * i + b, 2 * i + c) for i in range(n) for a, b, c in ((0, 1, 2), (1, 3, 2))]
    return v, f

bv, bf = strip(1.595, 1.63, 0.155)            # beard card on the chin; its top is off the skin
hv, hf = strip(1.80, 1.605, 0.12, x=0.05)     # long hair card, only its tip at the jaw
pts = np.vstack([bv, hv])
faces = np.array(bf + [tuple(i + len(bv) for i in t) for t in hf])
drop = hair.beard_faces(pts, faces, skin, P) > 0
assert drop[:len(bf)].all(), 'beard card must go whole'
assert not drop[len(bf):].any(), 'long hair touching the jaw must stay'
print('ok')
