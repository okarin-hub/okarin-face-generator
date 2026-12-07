"""Unit tests for Indonesian/multi-ethnicity skin texture calibration and base quality/eye guards:
- texproj.pes_skin_target: preserves warm golden/olive SEA hue, rosy EU hue, and deep AF albedo without red shift;
- texproj.match_tone(clamp_std=True): protects photo facial contrast against flat bases and blocks blotch amplification;
- texproj.dampen_specular_glare: tames bright desaturated flash sheen while keeping dark skin pores crisp;
- texproj.flatten_base_interior: neutralizes inner cheek/forehead blotches while leaving outer ears/neck untouched;
- library.base_tex_badness & eye_metrics: catches over-saturated blotchy mods & half-shut/buried-eyeball bases.
usage: .venv/Scripts/python.exe dev/test_skin_tex.py"""
import struct
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import library
import texproj

# 1. Default base_color tightened to 5% (edge continuity without inner blotch bleed)
assert texproj.DEFAULTS['base_color'] == 5, texproj.DEFAULTS['base_color']

# 2. Hue-preserving LCh Konami albedo calibration across Indonesian, European, and African skin tones
id_tgt = texproj.pes_skin_target([62.0, 15.5, 26.0])   # warm golden-tan Southeast Asian photo
assert 42.0 <= id_tgt[0] <= 52.0, id_tgt
assert id_tgt[2] > id_tgt[1] + 2.0 and id_tgt[1] < 18.0, f'Indonesian skin shifted too red: {id_tgt}'

eu_tgt = texproj.pes_skin_target([76.0, 16.5, 14.5])   # bright rosy European photo
assert 50.0 <= eu_tgt[0] <= 58.0, eu_tgt
assert np.degrees(np.arctan2(eu_tgt[2], eu_tgt[1])) < 48.0, f'European rosy hue lost: {eu_tgt}'

af_tgt = texproj.pes_skin_target([28.0, 12.0, 13.0])   # deep African photo
assert 23.5 <= af_tgt[0] <= 31.0, af_tgt
af_c = float(np.hypot(af_tgt[1], af_tgt[2]))
assert 12.0 <= af_c <= 19.5, f'African chroma out of Konami gamut: {af_tgt}'
print(f'pes_skin_target ok (ID={np.round(id_tgt, 1)} EU={np.round(eu_tgt, 1)} AF={np.round(af_tgt, 1)})')

# 3. match_tone(clamp_std=True): never crushes contrast on flat bases or blows up redness on blotchy bases
rng = np.random.default_rng(7)
H, W = 128, 128
w = np.ones((H, W), np.float32)
src_lab = np.zeros((H, W, 3), np.float32)
src_lab[..., 0] = np.clip(55.0 + rng.normal(0, 6.0, (H, W)), 35, 80)
src_lab[..., 1] = np.clip(14.0 + rng.normal(0, 2.0, (H, W)), 5, 25)
src_lab[..., 2] = np.clip(22.0 + rng.normal(0, 2.5, (H, W)), 10, 35)
src_rgb = np.clip(cv2.cvtColor(src_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255)

flat_lab = np.zeros((H, W, 3), np.float32)
flat_lab[..., 0] = 46.0 + rng.normal(0, 2.0, (H, W))
flat_lab[..., 1] = 14.0 + rng.normal(0, 0.8, (H, W))
flat_lab[..., 2] = 20.0 + rng.normal(0, 0.8, (H, W))
flat_rgb = np.clip(cv2.cvtColor(flat_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255)

mt_clamp = texproj.match_tone(src_rgb, flat_rgb, w, 0.75, clamp_std=True)
mt_free = texproj.match_tone(src_rgb, flat_rgb, w, 0.75, clamp_std=False)
L_in = cv2.cvtColor(src_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 0].std()
L_cl = cv2.cvtColor(mt_clamp.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 0].std()
L_fr = cv2.cvtColor(mt_free.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 0].std()
assert L_cl >= 0.78 * L_in and L_cl > L_fr + 0.8, (L_in, L_cl, L_fr)

blotch_lab = flat_lab.copy()
blotch_lab[..., 1] = np.clip(14.0 + rng.normal(0, 4.5, (H, W)), 2, 30)
blotch_rgb = np.clip(cv2.cvtColor(blotch_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255)
mt_bl = texproj.match_tone(src_rgb, blotch_rgb, w, 0.75, clamp_std=True)
a_in = cv2.cvtColor(src_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 1].std()
a_out = cv2.cvtColor(mt_bl.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[..., 1].std()
assert a_out <= a_in * 1.02, (a_in, a_out)
print(f'match_tone clamp_std ok (L_std {L_in:.2f} -> {L_cl:.2f} vs unclamped {L_fr:.2f}; a_std {a_in:.2f} -> {a_out:.2f})')

# 4. dampen_specular_glare: reduces bright desaturated flash patch while keeping dark pores crisp
sz = 256
skin_lab = np.zeros((sz, sz, 3), np.float32)
skin_lab[..., 0] = 56.0
skin_lab[..., 1] = 15.0
skin_lab[..., 2] = 24.0
# Add dark skin pores across mid-region
pores = np.zeros((sz, sz), bool)
pores[140:200:6, 60:200:6] = True
skin_lab[pores, 0] -= 6.0
# Add white desaturated forehead flash glare at top + sweaty white dot spikes
glare = np.zeros((sz, sz), bool)
glare[30:90, 80:176] = True
skin_lab[glare, 0] += 13.0
skin_lab[glare, 1] -= 5.0
skin_lab[glare, 2] -= 8.0
glare_rgb = np.clip(cv2.cvtColor(skin_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255)
cov = np.ones((sz, sz), np.float32)
bare = np.ones((sz, sz), np.float32)
bare[:65, :] = 0.0   # simulate hairline erosion on upper forehead!
damped = texproj.dampen_specular_glare(glare_rgb, cov, bare)
d_lab = cv2.cvtColor(damped.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
before_glare_L = float(skin_lab[glare, 0].mean())
after_glare_L = float(d_lab[glare, 0].mean())
assert after_glare_L <= before_glare_L - 4.0, (before_glare_L, after_glare_L)
# Dark pores stay crisp!
pore_drop_before = float(56.0 - skin_lab[pores, 0].mean())
pore_drop_after = float(d_lab[142:198:6, 62:198:6, 0].mean() - d_lab[pores, 0].mean())
assert pore_drop_after >= 0.90 * pore_drop_before, (pore_drop_before, pore_drop_after)
print(f'dampen_specular_glare ok (glare L {before_glare_L:.1f} -> {after_glare_L:.1f}, pore depth {pore_drop_after:.2f}/{pore_drop_before:.2f})')

# 5. flatten_base_interior: reduces inner cheek blotch while leaving outer skin (cover=0) bit-for-bit intact
base_lab = np.zeros((sz, sz, 3), np.float32)
base_lab[..., 0] = 46.0
base_lab[..., 1] = 14.0
base_lab[..., 2] = 18.0
base_lab[96:160, 96:160, 2] += 12.0   # bright orange cheek blotch inside face zone
base_rgb = np.clip(cv2.cvtColor(base_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255)
base_rgba = np.dstack([base_rgb.astype(np.uint8), np.full((sz, sz), 255, np.uint8)])
cov_in = np.zeros((sz, sz), np.float32)
cov_in[64:192, 64:192] = 1.0
flat_out = texproj.flatten_base_interior(base_rgb, base_rgba, cov_in)
f_lab = cv2.cvtColor(flat_out.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
assert float(f_lab[110:146, 110:146, 2].mean()) < float(base_lab[110:146, 110:146, 2].mean()) - 4.0
assert float(np.abs(flat_out[:20, :20] - base_rgb[:20, :20]).max()) < 0.5
print('flatten_base_interior ok')

# 6. base_tex_badness catches synthetic blotchy mod vs clean Konami texture
def _make_ftex(lab_arr, out_dir):
    rgb = np.clip(cv2.cvtColor(lab_arr.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    bgra = np.dstack([rgb[..., 2], rgb[..., 1], rgb[..., 0], np.full(rgb.shape[:2], 255, np.uint8)]).tobytes()
    h, w = rgb.shape[:2]
    # Minimal uncompressed BGRA8 (fmt=0) FTEX with 1 mip split into 16 KB chunks
    chunks = [bgra[i:i + 16384] for i in range(0, len(bgra), 16384)]
    hdr = bytearray(64)
    struct.pack_into('<4sfHHHHB', hdr, 0, b'FTEX', 2.03, 0, w, h, 1, 1)
    mip_off = 80
    mip = struct.pack('<IIIBBH', mip_off, len(bgra), len(bgra), 0, 0, len(chunks))
    tbl, body = bytearray(), bytearray()
    coff = len(chunks) * 8
    for ch in chunks:
        tbl += struct.pack('<HHI', len(ch), len(ch), coff)
        body += ch
        coff += len(ch)
    si = out_dir / 'sourceimages' / '#windx11'
    si.mkdir(parents=True, exist_ok=True)
    (si / 'face_bsm_alp.ftex').write_bytes(bytes(hdr) + mip + bytes(tbl) + bytes(body))

with tempfile.TemporaryDirectory() as tmp:
    clean_dir = Path(tmp) / 'clean'
    clean_lab = np.zeros((256, 256, 3), np.float32)
    clean_lab[..., 0] = 46.0; clean_lab[..., 1] = 14.5; clean_lab[..., 2] = 17.5
    _make_ftex(clean_lab, clean_dir)
    bad_dir = Path(tmp) / 'bad'
    bad_lab = clean_lab.copy()
    bad_lab[120:170, 70:185, 2] = 35.0   # neon-orange cheeks
    bad_lab[68:100, 95:160, 0] = 62.0    # pale white forehead jump
    _make_ftex(bad_lab, bad_dir)
    b_clean = library.base_tex_badness(clean_dir)
    b_bad = library.base_tex_badness(bad_dir)
    assert b_clean == 0.0 and b_bad > 0.8, (b_clean, b_bad)
print(f'base_tex_badness ok (clean={b_clean}, blotchy={b_bad})')

# 7. photo_iris_color distinguishes dark brown/black SEA/AF irises from light green/hazel EU irises,
#    and portrait._eye_texture(iris_rgb=...) keeps sclera geometry (a >= 0.45) 100% invariant
import facediff
import portrait

def _synth_eye_photo(iris_rgb):
    img = np.full((200, 240, 3), 185, np.uint8)
    lm = np.zeros((468, 3), np.float32)
    for k, (cx, cy) in enumerate(((75, 100), (165, 100))):
        contour = facediff.EYE_CONTOURS[k]
        ang = np.linspace(0, 2 * np.pi, len(contour), endpoint=False)
        pts = np.stack([cx + 26 * np.cos(ang), cy + 12 * np.sin(ang)], axis=1)
        lm[contour, :2] = pts
        cv2.fillPoly(img, [np.round(pts).astype(np.int32)], (225, 220, 215))   # white sclera
        cv2.circle(img, (cx, cy), 10, tuple(int(c) for c in iris_rgb), -1)    # iris
        cv2.circle(img, (cx, cy), 4, (6, 5, 5), -1)                           # pupil
    return img, lm

col_dark = texproj.photo_iris_color(*_synth_eye_photo((36, 22, 16)))
col_green = texproj.photo_iris_color(*_synth_eye_photo((92, 118, 84)))
assert col_dark is not None and col_green is not None
dr, dg, db = (col_dark >> 16) & 255, (col_dark >> 8) & 255, col_dark & 255
gr, gg, gb = (col_green >> 16) & 255, (col_green >> 8) & 255, col_green & 255
assert dr < 55 and dg < 45 and db < 40, (dr, dg, db)
assert gg > gr and gg > gb and gg > 85, (gr, gg, gb)
t_def = portrait._eye_texture()
t_custom = portrait._eye_texture(iris_rgb=(32, 20, 15))
assert np.array_equal(t_def[40:], t_custom[40:]), 'sclera rows must stay identical for eye_metrics invariance'
assert float(t_custom[22, 0, :3].mean()) < float(t_def[22, 0, :3].mean()) - 15.0
print(f'photo_iris_color & portrait eyeball tint ok (dark=#{col_dark:06x}, green=#{col_green:06x})')

# 8. Eyelid arc smoothing & split-hemifield orbital cushioning (fit._smooth_cushion_eyes)
import fit, shape  # noqa: E402
P_syn = np.zeros((468, 3), float)
ok_syn = np.ones(468, bool)
# Lay out right eye corners & lower/upper arc cleanly at ~3 mm spacing + one lower orbital neighbor 3 mm below 145
for k, idx in enumerate([33, 246, 161, 160, 159, 158, 157, 173, 133]):
    P_syn[idx] = [-0.045 + k * 0.0035, 0.010 + (0.004 if 1 <= k <= 7 else 0.0), 0.08]
for k, idx in enumerate([33, 7, 163, 144, 145, 153, 154, 155, 133]):
    P_syn[idx] = [-0.045 + k * 0.0035, 0.010 - (0.004 if 1 <= k <= 7 else 0.0), 0.08]
# Left eye far away so independent
for k, idx in enumerate([263, 466, 388, 387, 386, 385, 384, 398, 362]):
    P_syn[idx] = [0.045 - k * 0.0035, 0.010 + (0.004 if 1 <= k <= 7 else 0.0), 0.08]
for k, idx in enumerate([263, 249, 390, 373, 374, 380, 381, 382, 362]):
    P_syn[idx] = [0.045 - k * 0.0035, 0.010 - (0.004 if 1 <= k <= 7 else 0.0), 0.08]
P_syn[23] = P_syn[145] + np.array([0.0, -0.003, 0.0])     # lower orbital ring 3 mm below 145
P_syn[27] = P_syn[159] + np.array([0.0, +0.003, 0.0])     # upper orbital ring 3 mm above 159
P_syn[105] = P_syn[159] + np.array([0.0, +0.010, 0.0])    # brow (protected!)
# Put a sharp sawtooth +2.5 mm spike on 145 and -2.5 mm closure on upper lid 159
D_in = np.zeros((468, 3), float)
D_in[145, 1] = +0.0025
D_in[159, 1] = -0.0025
D_in[105, 1] = +0.0015
D_out = fit._smooth_cushion_eyes(P_syn, ok_syn, D_in, cushion=True)
assert D_out[145, 1] < 0.00125, f'lower lid spike must be damped/smoothed: {D_out[145, 1]}'
assert D_out[23, 1] > 0.0002, f'lower orbital neighbor 23 must follow lower lid smoothly: {D_out[23, 1]}'
assert D_out[27, 1] < -0.0004, f'upper orbital neighbor 27 must follow upper lid smoothly: {D_out[27, 1]}'
assert abs(D_out[105, 1] - 0.0015) < 1e-9, f'protected brow 105 must stay untouched: {D_out[105, 1]}'
print(f'_smooth_cushion_eyes ok (145={D_out[145,1]*1000:+.2f}mm, nbr23={D_out[23,1]*1000:+.2f}mm, nbr27={D_out[27,1]*1000:+.2f}mm)')

# 9. Zero bright white hairline halo in lift_around & flatten_base_interior next to jet-black scalp hair
H_hl = 256
base_hl = np.full((H_hl, H_hl, 3), (172.0, 128.0, 102.0), np.float32)
base_hl[:72, :] = (22.0, 18.0, 16.0)                     # jet-black scalp hair at top
base_hl_rgba = np.dstack([base_hl.astype(np.uint8), np.full((H_hl, H_hl), 255, np.uint8)])
base_hl_rgba[72:, :, 3] = 0                              # real-alpha style: skin has alpha=0
cov_hl = np.zeros((H_hl, H_hl), np.float32)
cov_hl[68:200, 64:192] = 1.0
cov_hl = cv2.GaussianBlur(cov_hl, (0, 0), 6.0)
flat_hl = texproj.flatten_base_interior(base_hl, base_hl_rgba, cov_hl)
# Bare skin 4-16 px below the black hairline MUST NOT brighten into a white halo!
halo_flat = float(flat_hl[76:88, 96:160].mean() - base_hl[76:88, 96:160].mean())
assert abs(halo_flat) < 2.0, f'flatten_base_interior hairline halo too large: {halo_flat:+.2f}'
ph_hl = np.full_like(base_hl, (176.0, 130.0, 104.0))
lift_hl = texproj.lift_around(ph_hl, base_hl, base_hl_rgba, cov_hl, cov_hl > 0.1)
halo_lift = float(lift_hl[76:88, 20:56].max())
assert halo_lift < 8.0, f'lift_around created bright hairline halo: +{halo_lift:.2f}'
print(f'hairline halo guard ok (flatten={halo_flat:+.2f}, lift_max=+{halo_lift:.2f})')

# 10. Long eyebrow outer-tip preservation: hair.hair_zone must stay outside outer eyebrow tips at brow height
import hair  # noqa: E402
P_br = np.full((468, 3), np.nan, float)
P_br[33] = [-0.042, 0.010, 0.080]    # outer eye R
P_br[263] = [+0.042, 0.010, 0.080]   # outer eye L
P_br[105] = [-0.032, 0.024, 0.082]   # mid brow R
P_br[334] = [+0.032, 0.024, 0.082]   # mid brow L
P_br[70] = [-0.058, 0.022, 0.072]    # long outer brow tip R (16 mm past outer eye!)
P_br[300] = [+0.058, 0.022, 0.072]   # long outer brow tip L
P_br[234] = [-0.072, 0.005, 0.030]   # ear L
P_br[454] = [+0.072, 0.005, 0.030]   # ear R
P_br[152] = [0.000, -0.075, 0.078]   # chin
# Small synthetic quad spanning the right brow tip (x=-0.058, y=0.022, z=0.072)
v_q = np.array([[-0.062, 0.018, 0.072], [-0.052, 0.018, 0.072], [-0.052, 0.026, 0.072], [-0.062, 0.026, 0.072]], float)
uv_q = np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]], float)
t_q = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
hz_q, _ = hair.hair_zone(v_q, uv_q, t_q, P_br, 128, feather=1.0, bearded=False)
assert float(hz_q[64, 64]) < 0.05, f'hair_zone must not overlap long outer eyebrow tip: {hz_q[64, 64]:.2f}'
print(f'eyebrow outer-tip hair_zone guard ok (tip={hz_q[64, 64]:.3f})')

# 11. Face-shell hair recolor skin-bleed guard & platinum-white hair recolor
import hairmatch  # noqa: E402
shell_rgba = np.zeros((128, 256, 4), np.uint8)
shell_rgba[:, :, :3] = (210, 155, 130)      # bright forehead skin in transparent region (like 45300)
shell_rgba[:48, :, :3] = (55, 42, 34)       # dark brown buzz hair on top strip
shell_rgba[:48, :, 3] = 255
rec_sh = texproj.recolor_hair_texture(shell_rgba, {'hair_bright': 100, 'hair_sat': 65})
# Transparent border 2 px outside the hairline MUST NOT blow out into glowing gold/white (RGB > 200)!
border_rgb = rec_sh[50:54, :, :3].mean()
assert border_rgb < 140.0, f'face-shell hair recolor exploded transparent skin border: {border_rgb:.1f}'
rec_plat = hairmatch.recolor_to(np.array([45.0, 132.0, 135.0]), np.array([203.0, 129.0, 133.0]))
assert rec_plat.get('hair_sat', 0) <= 0, f'platinum hair recolor must never boost warm saturation: {rec_plat}'
print(f'face-shell hair bleed & platinum recolor ok (border={border_rgb:.1f}, plat={rec_plat})')

# 12. D8 ear_clean: a small dark spot on the ear is filled, a fold's thin crease and everything outside the ear
# area stay byte-identical, off changes nothing, an ear painted over with hair is left alone
rng = np.random.default_rng(8)
ear_tex = np.zeros((1024, 1024, 4), np.uint8)   # alpha 0 on the skin: a real alpha hair mask with no hair
ear_tex[:, :, :3] = np.clip(np.array([200, 150, 125]) + rng.integers(-1, 2, (1024, 1024, 1)), 0, 255)
ears_uv = np.zeros((256, 256), np.uint8)
cv2.ellipse(ears_uv, (40, 128), (10, 20), 0, 0, 360, 255, -1)       # an ear at (160, 512) at 1024
yy_e, xx_e = np.mgrid[0:1024, 0:1024]
spot_px = (xx_e - 160) ** 2 + (yy_e - 470) ** 2 <= 25                 # 10 px across
crease_px = (np.abs(xx_e - 150) <= 1) & (yy_e >= 520) & (yy_e < 570)   # 3 x 50 px
ear_tex[spot_px, :3] = (ear_tex[spot_px, :3] * 0.6).astype(np.uint8)
ear_tex[crease_px, :3] = (ear_tex[crease_px, :3] * 0.7).astype(np.uint8)
assert texproj.adjust(ear_tex, {}, {'ears': ears_uv}) is ear_tex
cleaned = texproj.adjust(ear_tex, {'ear_clean': 1}, {'ears': ears_uv})
L_of = lambda a: cv2.cvtColor(a[:, :, :3].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[:, :, 0]  # noqa: E731
ring_px = ((xx_e - 160) ** 2 + (yy_e - 470) ** 2 > 36) & ((xx_e - 160) ** 2 + (yy_e - 470) ** 2 <= 81)
c0 = L_of(ear_tex)[ring_px].mean() - L_of(ear_tex)[spot_px].mean()
c1 = L_of(cleaned)[ring_px].mean() - L_of(cleaned)[spot_px].mean()
assert c1 <= 0.3 * c0, f'ear spot not filled: contrast {c0:.1f} -> {c1:.1f}'
assert (cleaned[crease_px] == ear_tex[crease_px]).all(), 'a fold crease was filled'
far = cv2.dilate(cv2.resize(ears_uv, (1024, 1024)), np.ones((41, 41), np.uint8)) == 0
assert (cleaned[far] == ear_tex[far]).all(), 'ear_clean changed texels outside the ear area'
haired = ear_tex.copy()
over_ear = cv2.dilate(cv2.resize(ears_uv, (1024, 1024)), np.ones((41, 41), np.uint8)) > 0
haired[over_ear, :3] = (60, 45, 35)       # a donor's long hair painted over the ear and round it, alpha 0
haired[spot_px, :3] = (30, 22, 18)
assert (texproj.clean_ears(haired, ears_uv) == haired).all(), 'ear_clean touched hair painted over the ear'
assert texproj.ear_mask(rng.random((50, 2)), np.array([[0, 1, 2]])) is None
assert 'ears' not in texproj.load_masks({'eyes': ears_uv, 'base_dir': np.array('Z:/no/such/base')})
print(f'ear_clean ok (spot contrast {c0:.1f} -> {c1:.1f}, crease and outside unchanged, painted hair skipped)')
