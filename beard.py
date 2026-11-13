"""Remove the base face's beard, moustache and sideburns from its textures.

face_bsm_alp: RGB = skin color, alpha = hair mask (scalp hair, brows, beard). Inside a beard
zone built from landmarks (lips excluded), hair specks are closed away, dense beard is pulled
toward clean cheek skin, and the alpha hair mask is cleared. face_nrm gets its stubble bumps
flattened in the same zone.
"""
import cv2
import numpy as np
from matplotlib.path import Path as Poly
import raster

LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
NOSE_BOTTOM, CHIN, EAR_L, EAR_R = 2, 152, 234, 454
EYE_OUTER = (33, 263)
CHEEK_SAMPLE = (50, 280, 101, 330)  # mid-cheek landmarks: beard-free skin reference


def texel_positions(verts, uvs, tris, size):
    tri_id, bary = raster.uv_bake(uvs, tris, size)
    ys, xs = np.nonzero(tri_id >= 0)
    W = bary[ys, xs][:, :, None]
    return ys, xs, (W * verts[tris[tri_id[ys, xs]]]).sum(1)


def zone(verts, uvs, tris, P, size, feather=6.0):
    """Beard zone weight (size x size, 0..1) in UV space; P = base landmarks on the mesh."""
    ys, xs, pos = texel_positions(verts, uvs, tris, size)
    x, y, z = pos.T
    cx = (P[EAR_L, 0] + P[EAR_R, 0]) / 2
    eye_y = P[list(EYE_OUTER), 1].mean()
    eye_half = abs(P[EYE_OUTER[0], 0] - P[EYE_OUTER[1], 0]) / 2
    ear_x = abs(P[EAR_L, 0] - P[EAR_R, 0]) / 2
    front = z > min(P[EAR_L, 2], P[EAR_R, 2]) - 0.015
    inside_ears = np.abs(x - cx) < ear_x + 0.002
    above_neck = y > P[CHIN, 1] - 0.05
    lower_face = y < P[NOSE_BOTTOM, 1] + 0.002                      # moustache, beard, chin, under-chin
    sideburns = (np.abs(x - cx) > 0.7 * eye_half) & (y < eye_y - 0.012)
    lips = Poly(P[LIPS_OUTER, :2]).contains_points(pos[:, :2]) & (z > P[LIPS_OUTER, 2].min() - 0.01)
    m = np.zeros((size, size), np.float32)
    m[ys, xs] = (front & inside_ears & above_neck & (lower_face | sideburns) & ~lips).astype(np.float32)
    lip_keep = np.zeros_like(m)
    lip_keep[ys, xs] = lips
    m = cv2.GaussianBlur(m, (0, 0), feather)
    # lips stay untouched even after feathering
    return m * (1 - cv2.dilate(lip_keep, np.ones((5, 5), np.uint8)))


def cheek_tone(verts, uvs, tris, P, tex_rgb, size):
    ys, xs, pos = texel_positions(verts, uvs, tris, size)
    near = np.zeros(len(pos), bool)
    for i in CHEEK_SAMPLE:
        near |= np.linalg.norm(pos - P[i], axis=1) < 0.008
    return np.median(tex_rgb[ys[near], xs[near]].astype(np.float32), axis=0)


def push_pull(val, wt):
    """Fill val (HxWxC) everywhere from the texels where wt (0..1) is set: weighted pyramid down to
    a few texels, then back up, each level keeping its own data where it has weight. A smooth
    membrane-like fill that meets the known texels exactly at their border."""
    h, w = wt.shape
    if min(h, w) <= 4:
        tot = wt.sum()
        return np.broadcast_to((val * wt[..., None]).sum((0, 1)) / max(tot, 1e-6), val.shape).copy()
    half = (max(1, w // 2), max(1, h // 2))
    ws = cv2.resize(wt, half, interpolation=cv2.INTER_AREA)
    vs = cv2.resize(val * wt[..., None], half, interpolation=cv2.INTER_AREA) / np.maximum(ws, 1e-6)[..., None]
    coarse = cv2.resize(push_pull(vs, np.clip(ws * 4, 0, 1)), (w, h), interpolation=cv2.INTER_LINEAR)
    k = np.clip(wt, 0, 1)[..., None]
    return val * k + coarse * (1 - k)


def remove(tex_rgba, nrm_rgba, w, skin, strength=1.0):
    """Returns cleaned (bsm RGBA, nrm RGBA). w = zone weight, skin = reference RGB (cheek tone).
    Inside the zone, beard (darker than the cheek skin, or painted hair in the alpha mask) is
    replaced by skin filled in from the clean skin around it (push_pull), plus a little of the
    original fine detail so it doesn't look like plastic. Tinting the beard toward the cheek colour
    left a lumpy pink patch with a bright rim around it."""
    w = np.clip(w * strength, 0, 1)
    rgb = tex_rgba[:, :, :3].astype(np.float32)
    # hair-ness from colour only (the alpha mask is unreliable: all white on some bases): darker or
    # greyer than the cheek skin, not redder (lips)
    lab = cv2.cvtColor(np.clip(cv2.GaussianBlur(rgb, (0, 0), 2), 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = cv2.cvtColor(np.clip(skin, 0, 255).astype(np.uint8)[None, None], cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    ref_c = np.hypot(ref[1] - 128, ref[2] - 128)
    score = (ref[0] - lab[..., 0]) * 100 / 255 + 1.2 * np.maximum(ref_c - chroma, 0) - 0.6 * np.maximum(chroma - ref_c, 0)
    darkish = np.clip((score - 4) / 12, 0, 1)                           # anything hair-like, anywhere
    beard = cv2.GaussianBlur(cv2.dilate(darkish, np.ones((7, 7), np.uint8)), (0, 0), 4) * (w > 0.02)
    # skin samples: clean skin only (no hair, brows, lips or mouth anywhere), preferring the zone's rim
    known = (1 - cv2.dilate(darkish, np.ones((5, 5), np.uint8))) * (1 - beard)
    fill = cv2.GaussianBlur(push_pull(cv2.GaussianBlur(rgb, (0, 0), 2), known), (0, 0), 2)
    detail = rgb - cv2.GaussianBlur(rgb, (0, 0), 1.5)
    clean = rgb * (1 - beard[..., None]) + (fill + 0.25 * detail) * beard[..., None]

    out = tex_rgba.copy()
    out[:, :, :3] = np.clip(rgb * (1 - w[..., None]) + clean * w[..., None], 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(tex_rgba[:, :, 3] * (1 - w), 0, 255).astype(np.uint8)
    w = w[..., None]

    n = nrm_rgba.astype(np.float32)
    flat = cv2.GaussianBlur(n, (0, 0), 4 * n.shape[0] / rgb.shape[0])
    wn = cv2.resize(w[..., 0], n.shape[1::-1], interpolation=cv2.INTER_AREA)[..., None]  # nrm may be smaller
    nrm = np.clip(n * (1 - wn) + flat * wn, 0, 255).astype(np.uint8)
    return out, nrm
