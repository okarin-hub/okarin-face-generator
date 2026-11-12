"""face_diff.bin (PES 2021 face rig offsets): move the game-drawn eyeballs.

Layout (version 5, 960 bytes): "FACE", u32 version, header floats, u32 counts (33, 6) at 72,
39 u32 offsets at 80, then 33 vec4 bone offsets at 240 and 6 32-byte transform records.
Entry 6 = right eye (world x < 0), entry 7 = left eye. Found by correlating 1,372 patch faces
against their eyeOcclusion mesh centroids; the entries store local axes that map to world as
local (x, y, z) -> world (y, -z, -x). x and y directions confirmed in game (5 mm test shifts);
the depth axis follows from the rotation but was not checked in game.
"""
import struct
import numpy as np

EYE_R, EYE_L = 6, 7
# MediaPipe eyelid contours of each eye (which one is "right" is decided by world x sign)
EYE_CONTOURS = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
                [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])


def eye_deltas(P, field):
    """Eyeball shifts that follow the reshaped eyelids: mean field displacement over each eyelid
    contour. P = base landmarks on the mesh. -> (right, left) world deltas (m)."""
    d = {}
    for idx in EYE_CONTOURS:
        pts = P[idx]
        pts = pts[~np.isnan(pts[:, 0])]
        assert len(pts) >= 8, 'eyelid landmarks missed the mesh'
        d['R' if pts[:, 0].mean() < 0 else 'L'] = field(pts).mean(0)
    assert set(d) == {'R', 'L'}, 'could not tell the eyes apart'
    return d['R'], d['L']
LOCAL_TO_WORLD = np.array([[0, 0, -1],   # world x = -local z
                           [1, 0, 0],    # world y =  local x
                           [0, -1, 0]])  # world z = -local y


def _entry_offset(data, i):
    assert data[:4] == b'FACE' and struct.unpack_from('<I', data, 4)[0] == 5, 'unknown face_diff.bin'
    return struct.unpack_from('<I', data, 80 + 4 * i)[0]


def eye_offsets(data):
    """-> (right, left) eyeball offsets in world axes (m)."""
    return tuple(LOCAL_TO_WORLD @ np.array(struct.unpack_from('<3f', data, _entry_offset(data, i)))
                 for i in (EYE_R, EYE_L))


def move_eyes(data: bytes, d_right, d_left) -> bytes:
    """Shift each eyeball by a world-space delta (m)."""
    out = bytearray(data)
    for i, d in ((EYE_R, d_right), (EYE_L, d_left)):
        off = _entry_offset(out, i)
        cur = np.array(struct.unpack_from('<3f', out, off))
        struct.pack_into('<3f', out, off, *(cur + LOCAL_TO_WORLD.T @ np.asarray(d, float)))
    return bytes(out)


if __name__ == '__main__':
    import sys
    import fpk
    data = fpk.files(open(sys.argv[1], 'rb').read())['face_diff.bin']
    r, l = eye_offsets(data)
    moved = move_eyes(data, [-0.005, 0, 0], [0, 0.005, 0])
    r2, l2 = eye_offsets(moved)
    assert np.allclose(r2 - r, [-0.005, 0, 0], atol=1e-6) and np.allclose(l2 - l, [0, 0.005, 0], atol=1e-6)
    assert moved[:240] == data[:240] and len(moved) == len(data)
    print('eye offsets (mm) R', (r * 1000).round(2), 'L', (l * 1000).round(2), '- self-check OK')
