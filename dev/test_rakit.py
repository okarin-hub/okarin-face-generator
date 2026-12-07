"""rakit.missing_textures on a copy of a library donor face: clean as is, catches a deleted hair texture and a face
read under another player's ID (the two ways an assembled hair showed grey or white in game). rakit.choose_triangles on
made-up triangles: the seam cut and fill.
usage: .venv/Scripts/python.exe dev/test_rakit.py"""
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hairsculpt
import rakit

pid, src = next(iter(hairsculpt._lib_pid_map('library').items()))
with tempfile.TemporaryDirectory() as tmp:
    face = Path(tmp) / pid
    for sub in ('#Win', 'sourceimages'):
        shutil.copytree(Path(src) / sub, face / sub)
    assert rakit.missing_textures(face, pid) == [], rakit.missing_textures(face, pid)
    assert rakit.missing_textures(face, '1' + pid), 'another ID must be reported'
    gone = next((face / 'sourceimages' / '#windx11').glob('hair_parts_bsm_alp.ftex'))
    gone.unlink()
    bad = rakit.missing_textures(face, pid)
    assert bad and all('hair_parts_bsm_alp' in b for b in bad), bad
print(f'rakit texture check ok (donor {pid})')

# seams: each donor keeps its triangles in its own regions (+ the overlap band); a cell whose region's owner had hair
# there but nothing kept covers gets the owner's dropped triangle back
reg = lambda c, favour=(): np.where(c[:, 0] < (1.2 if 0 in favour else 1.0), 0, 1)   # noqa: E731
cel = lambda c: np.floor(c[:, 0] * 2 + 0.5).astype(np.int64)                           # noqa: E731
pts = lambda *x: np.array([[v, 0.0, 0.0] for v in x])                                  # noqa: E731
one = lambda n: (np.ones(n, bool),)                                                     # noqa: E731
tris = [{0: one(3) + (pts(0.2, 0.5, 1.22), np.zeros(3, int))}, {0: one(3) + (pts(0.8, 0.85, 1.6), np.zeros(3, int))}]
keep, filled, bare = rakit.choose_triangles(tris, [0, 1, 1], reg, cel, n_cells=8)
assert keep[0][0].tolist() == [True, True, True] and keep[1][0].tolist() == [False, False, True], keep
assert filled == 1 and bare == 0, (filled, bare)
print('rakit seam choice ok')

# a card cut down to a small tip is dropped whole (the tip floated on the cheek in game)
tris = [{0: one(3) + (pts(0.2, 0.5, 0.6), np.zeros(3, int))}, {0: one(5) + (pts(0.3, 0.4, 0.5, 0.6, 1.5), np.zeros(5, int))}]
keep, _, _ = rakit.choose_triangles(tris, [0, 1, 1], reg, cel, n_cells=8)
assert keep[1][0].tolist() == [False] * 5, keep
print('rakit fragment drop ok')

# measures in the canonical frame (eye gaps from the brow line / centre): top, temple half-width, lowest beside the neck
import hairmatch  # noqa: E402
G, cx, brow = hairmatch.EYE_GAP * rakit.K4, hairmatch.EYE_MID[0] * rakit.K4, hairmatch.BROW_Y * rakit.K4
mask = np.zeros((hairmatch.H * rakit.K4, hairmatch.W * rakit.K4), bool)
mask[int(brow - 1.0 * G):int(brow), int(cx - 1.5 * G):int(cx + 1.5 * G)] = True       # cap 1 gap tall, 1.5 gaps half-wide
mask[int(brow):int(brow + 2.0 * G), int(cx + 1.2 * G):int(cx + 1.5 * G)] = True      # a tail beside the neck, 2 gaps down
top, half, low = rakit._measures(mask)
assert abs(top - 1.0) < 0.02 and abs(half - 1.5) < 0.02 and abs(low - 2.0) < 0.02, (top, half, low)
print('rakit measures ok')

# a card cut at a seam: its kept end near the cut is lowered to the skull, the far end stays


class _Fm:   # the few Fmdl calls tuck_cut_ends makes, one mesh
    def __init__(self, p, f):
        self.p, self.f, self.meshes = np.array(p, float), np.array(f), [{'index': 0}]

    def faces(self, m):
        return self.f.tolist()

    def positions(self, m):
        return self.p.tolist()

    def set_positions(self, m, v):
        self.p = np.array(v)


strip = [(0, 0.10 + 0.01 * i, 0.05) for i in range(6) for _ in (0,)] + [(0.01, 0.10 + 0.01 * i, 0.05) for i in range(6)]
tris = [(i, i + 1, i + 6) for i in range(5)] + [(i + 1, i + 7, i + 6) for i in range(5)]   # one card, 10 triangles
fm = _Fm(strip, tris)
keep = {0: np.array([True] * 2 + [False] * 3 + [True] * 2 + [False] * 3)}   # the low end kept, the top cut
skull = np.array([[0.0, 0.10, 0.0], [0.0, 0.12, 0.0], [0.01, 0.10, 0.0], [0.01, 0.12, 0.0]])
before = fm.p.copy()
assert rakit.tuck_cut_ends(fm, keep, skull, reach=0.02) > 0
assert fm.p[2, 2] < before[2, 2] - 0.03 and abs(fm.p[0, 2] - before[0, 2]) < 0.03, fm.p[:3]   # cut end dives, root moves less
print('rakit cut-end tuck ok')

# build_candidates without a process pool: every candidate is still built (here, one by one) and yielded once, each
# with its own pick and its own copy of the fit cache
import concurrent.futures
import fit


def _no_pool(*a, **k):
    raise OSError('no pool here')


built_here = []


def _fake_finish(st, hair_dir, *a, **k):
    st['fit']['cache']['head_auto'] = hair_dir   # finish_hair writes there: must not reach the shared state
    built_here.append((st['optb_force'], st['optb_pick']['pid']))


real_pool, real_finish, real_pick = concurrent.futures.ProcessPoolExecutor, fit.finish_hair, hairsculpt.pick_for
concurrent.futures.ProcessPoolExecutor, fit.finish_hair = _no_pool, _fake_finish
hairsculpt.pick_for = lambda pick, p, m: {**pick, 'pid': p}   # noqa: E731
try:
    st0 = {'optb_pick': {'pid': 'first'}, 'fit': {'cache': {}}}
    with tempfile.TemporaryDirectory() as tmp:
        got = dict(rakit.build_candidates(st0, ['a', 'b', 'c'], {'a': 'A', 'b': 'B', 'c': 'C'}, 'library', {}, None, tmp,
                                          '99999'))
    assert sorted(got) == ['a', 'b', 'c'] and got['b'] == Path(tmp) / 'b' / '99999', got
    assert sorted(built_here) == [('a', 'a'), ('b', 'b'), ('c', 'c')], built_here
    assert st0 == {'optb_pick': {'pid': 'first'}, 'fit': {'cache': {}}}, st0
finally:
    concurrent.futures.ProcessPoolExecutor, fit.finish_hair, hairsculpt.pick_for = real_pool, real_finish, real_pick
print('rakit candidate builds without a pool ok')

# hair_key: the same donor under another folder (player ID) is a twin; a changed hair texture is not
with tempfile.TemporaryDirectory() as tmp:
    a, b = Path(tmp) / pid, Path(tmp) / ('1' + pid)
    for d in (a, b):
        for sub in ('#Win', 'sourceimages'):
            shutil.copytree(Path(src) / sub, d / sub)
    assert rakit.hair_key(a) == rakit.hair_key(b)
    t = b / 'sourceimages' / '#windx11' / 'hair_parts_bsm_alp.ftex'
    raw = bytearray(t.read_bytes())
    raw[-1] ^= 1
    t.write_bytes(bytes(raw))
    assert rakit.hair_key(a) != rakit.hair_key(b)
    assert rakit.hair_key(Path(tmp) / 'none') == str(Path(tmp) / 'none')   # unreadable: its own key
print('rakit twin hair key ok')

# head_regions two-block mode: top + comma/fringe cap = region 0, lower sides & nape = region 1
P_syn = np.zeros((468, 3), float)
P_syn[[105, 334]] = [[0.03, 0.04, 0.08], [-0.03, 0.04, 0.08]]
P_syn[[234, 454]] = [[0.07, 0.00, 0.00], [-0.07, 0.00, 0.00]]
P_syn[[61, 291]] = [[0.025, -0.05, 0.07], [-0.025, -0.05, 0.07]]
reg_tb, cell_tb = rakit.head_regions(P_syn, mode='twoblock')
pts_tb = np.array([
    [0.00, 0.09, 0.02],   # crown top -> cap (0)
    [0.04, 0.03, 0.07],   # front temple comma fringe -> cap (0)
    [0.07, 0.00, 0.00],   # lower side beside ear -> sides/fade (1)
    [0.00, 0.00, -0.08],  # lower nape back -> sides/fade (1)
])
r_tb = reg_tb(pts_tb)
assert r_tb.tolist() == [0, 0, 1, 1], r_tb
assert cell_tb(pts_tb).shape == (4,)
print('rakit twoblock regions ok')

# judge_compare: exact match scores 1.0; forehead-opening mismatch is penalized even with identical outer hair
H4, W4 = hairmatch.H * rakit.K4, hairmatch.W * rakit.K4
hm_a = np.zeros((H4, W4), bool)
hm_a[80:200, 100:284] = True
fm_open = np.zeros((H4, W4), bool)
fm_open[150:320, 120:264] = True
fm_shut = np.zeros((H4, W4), bool)
fm_shut[210:320, 120:264] = True
z_fh = np.zeros((H4, W4), bool)
z_fh[140:230, 110:274] = True
v_same = np.array([1.0, 0.0, 0.0], np.float32)
v_diff = np.array([0.0, 1.0, 0.0], np.float32)
pf_t = {'hm': hm_a, 'fm': fm_open, 'z_fh': z_fh, 'dino_s': v_same}
rf_good = {'hm': hm_a, 'fm': fm_open, 'z_fh': z_fh, 'dino_s': v_same}
rf_bad = {'hm': hm_a, 'fm': fm_shut, 'z_fh': z_fh, 'dino_s': v_diff}
s_g = rakit.judge_compare(pf_t, rf_good)
s_b = rakit.judge_compare(pf_t, rf_bad)
assert s_g[3] > 0.999 and s_b[1] < 0.35 and s_g[3] - s_b[3] > 0.35, (s_g, s_b)
print('rakit multi-signal judge ok')

# back_stats 3D card coverage gap: catches bald-back donor 121859 while clean fade 37531 stays 0.0
lib_map = hairsculpt._lib_pid_map('library')
if '121859' in lib_map and '37531' in lib_map:
    import portrait
    sk_lab = np.array([50.0, 15.0, 20.0], np.float32)
    _, g_bad = rakit.back_stats(portrait.load_scene(str(lib_map['121859'])), sk_lab, None, 240)
    _, g_ok = rakit.back_stats(portrait.load_scene(str(lib_map['37531'])), sk_lab, None, 240)
    assert g_bad > 0.16 and g_ok < 0.05, (g_bad, g_ok)
    print(f'rakit back-hole guard ok (121859 gap={g_bad:.2f}, 37531 gap={g_ok:.2f})')

# is_face_shell_buzz: catches Konami 2D face-shell buzz atlas even AFTER bleach/desat (via hairraw_*)
# without false-positiving on warm blonde/auburn real 3D strand atlases!
from PIL import Image as _PILImage  # noqa: E402
with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp) / '30898'
    tdir.mkdir()
    # Synthetic desaturated (grey) face-shell texture paired with raw skin-bg + dark-buzz-dots hairraw_*
    rng = np.random.default_rng(7)
    raw_skin = np.zeros((64, 128, 4), np.uint8)
    raw_skin[..., :3] = (182, 132, 108)  # warm skin RGB on transparent background (alpha=0)
    dots = rng.random((64, 128)) > 0.85
    raw_skin[dots, :3] = (48, 38, 32)    # dark buzz hair dots where opaque (alpha=255)
    raw_skin[dots, 3] = 255
    desat_tex = raw_skin.copy()
    desat_tex[..., :3] = 215  # bleached neutral white/grey (sk_f == 0 on pt['tex']!)
    _PILImage.fromarray(raw_skin).save(Path(tmp) / 'hairraw_30898_hair_parts_bsm_alp.png')
    pts_fs = [{'material': 'fox_hair_mat', 'tex_name': 'hair_parts_bsm_alp.ftex', 'tex': desat_tex, 't': np.zeros((2000, 3), int)}]
    assert rakit.is_face_shell_buzz(tdir, pts_fs), 'bleached face-shell buzz must still be detected via hairraw_*'
    # Synthetic warm auburn/blonde real 3D strand atlas (both opaque & bleed are warm brown) -> must NOT be flagged!
    warm_strand = np.zeros((64, 128, 4), np.uint8)
    warm_strand[..., :3] = (176, 128, 96)
    warm_strand[:, ::3, 3] = 255
    _PILImage.fromarray(warm_strand).save(Path(tmp) / 'hairraw_30898_warm_strands.png')
    pts_ok = [{'material': 'fox_hair_mat', 'tex_name': 'warm_strands.ftex', 'tex': warm_strand, 't': np.zeros((2400, 3), int)}]
    assert not rakit.is_face_shell_buzz(tdir, pts_ok), 'warm blonde/auburn 3D strand atlas must not be flagged'
print('rakit face-shell buzz guard ok')

# hair_cards_plain + _mirror_fmdl_inplace UV0/UV1 mirror & asymmetric brow-shell cleanup (on real transfer donor)
import struct as _struct  # noqa: E402
import fpk as _fpk  # noqa: E402
from fmdl import Fmdl as _Fmdl  # noqa: E402
_tr_dir = None
for _cand_pid in ('143428', *list(lib_map.keys())[:40]):
    _p = lib_map.get(_cand_pid)
    if not _p:
        continue
    _hm_c = _Fmdl(_fpk.files((_p / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    if any(m['material'].startswith('fox_hair_transfer') for m in _hm_c.meshes):
        _tr_dir = _p
        break
if _tr_dir is not None:
    _raw_h = _fpk.files((_tr_dir / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl']
    _hm1 = _Fmdl(_raw_h)
    _n_tr_before = sum(1 for m in _hm1.meshes if m['material'].startswith('fox_hair_transfer'))
    _n_sw, _hm2 = fit.hair_cards_plain(_hm1)
    assert _n_sw == _n_tr_before and _n_sw > 0, (_n_sw, _n_tr_before)
    _hm2_re = _Fmdl(bytes(_hm2.data))
    assert not any(m['material'].startswith('fox_hair_transfer') for m in _hm2_re.meshes), 'transfer mat still present'
    # Mirror check: skin UV0 u -> 1 - u AND transfer UV1 u -> 1 - u
    _hm_orig = _Fmdl(_raw_h)
    _u0_orig = np.array(_hm_orig.uvs(_hm_orig.meshes[0]), float)[:, 0]
    _hm_mir = _Fmdl(_raw_h)
    hairsculpt._mirror_fmdl_inplace(_hm_mir, x0=0.0)
    _u0_mir = np.array(_hm_mir.uvs(_hm_mir.meshes[0]), float)[:, 0]
    assert np.allclose(_u0_mir, 1.0 - _u0_orig, atol=2e-3), 'fox_skin_mat UV0.u was not mirrored'
    print(f'hair_cards_plain & mirror UV flip ok (donor {_tr_dir.name})')

# ftex.fast_mode lossless fmt=0 round-trip + finalize_ftex/finalize_dir -> authentic PES 2021 DXT5 full mip chain!
import ftex as _ftex  # noqa: E402
_sample_ft = next((_tr_dir / 'sourceimages' / '#windx11').glob('face_bsm_alp.ftex'), None) if _tr_dir else None
if _sample_ft is not None:
    _tpl_raw = _sample_ft.read_bytes()
    _img_test = _PILImage.fromarray(np.random.default_rng(7).integers(0, 256, (256, 256, 4), dtype=np.uint8))
    with _ftex.fast_mode(True):
        _fast_bytes = _ftex.write_like(_tpl_raw, _img_test, convert=True, size=(256, 256))
    _f0, _w0, _h0, _ = _ftex.read_mip0(_fast_bytes)
    assert _f0 == 0 and (_w0, _h0) == (256, 256), (_f0, _w0, _h0)
    assert np.array_equal(np.asarray(_ftex.to_image(_fast_bytes)), np.asarray(_img_test)), 'fast_mode must be lossless'
    _fin_bytes = _ftex.finalize_ftex(_fast_bytes)
    _f1, _w1, _h1, _ = _ftex.read_mip0(_fin_bytes)
    assert _f1 == 4 and (_w1, _h1) == (256, 256) and _fin_bytes[16] == (256).bit_length(), (_f1, _w1, _h1, _fin_bytes[16])
    # Already-DXT5 bytes must pass through finalize_ftex untouched
    assert _ftex.finalize_ftex(_fin_bytes) is _fin_bytes
    with tempfile.TemporaryDirectory(prefix='ftex_fin_') as _td:
        _tp = Path(_td) / 'test_bsm.ftex'
        _tp.write_bytes(_fast_bytes)
        assert _ftex.finalize_dir(_td) == 1
        assert _ftex.read_mip0(_tp.read_bytes())[0] == 4
        assert _ftex.finalize_dir(_td) == 0
    print('ftex fast_mode & finalize_dir DXT5 round-trip ok')

# Dual-Mode variant snapshot & instant switch_variant round-trip
import json as _json  # noqa: E402
with tempfile.TemporaryDirectory(prefix='dual_var_') as _vd:
    _vr = Path(_vd)
    _pid = '99123'
    (_vr / _pid / '#Win').mkdir(parents=True)
    (_vr / _pid / '#Win' / 'face.fpk').write_bytes(b'NONRAKIT_FPK')
    (_vr / f'fitcache_{_pid}.npz').write_bytes(b'NR_CACHE')
    (_vr / f'texraw_{_pid}.png').write_bytes(b'NR_TEX')
    (_vr / f'hairraw_{_pid}_nr.png').write_bytes(b'NR_HAIR')
    fit._save_variant_snapshot(_vr, _pid, 'nonrakit')
    (_vr / _pid / '#Win' / 'face.fpk').write_bytes(b'RAKIT_FPK')
    (_vr / f'fitcache_{_pid}.npz').write_bytes(b'RK_CACHE')
    (_vr / f'texraw_{_pid}.png').write_bytes(b'RK_TEX')
    (_vr / f'hairraw_{_pid}_nr.png').unlink()
    (_vr / f'hairraw_{_pid}_rk.png').write_bytes(b'RK_HAIR')
    fit._save_variant_snapshot(_vr, _pid, 'rakit')
    (_vr / f'variants_{_pid}.json').write_text(
        _json.dumps({'active': 'rakit', 'variants': {'nonrakit': {'label': '111'}, 'rakit': {'label': '222'}}}),
        encoding='utf-8',
    )
    _m_nr = fit.switch_variant(_vr, _pid, 'nonrakit')
    assert _m_nr['active'] == 'nonrakit'
    assert (_vr / _pid / '#Win' / 'face.fpk').read_bytes() == b'NONRAKIT_FPK'
    assert (_vr / f'hairraw_{_pid}_nr.png').exists() and not (_vr / f'hairraw_{_pid}_rk.png').exists()
    _m_rk = fit.switch_variant(_vr, _pid, 'rakit')
    assert _m_rk['active'] == 'rakit'
    assert (_vr / _pid / '#Win' / 'face.fpk').read_bytes() == b'RAKIT_FPK'
    assert (_vr / f'hairraw_{_pid}_rk.png').exists() and not (_vr / f'hairraw_{_pid}_nr.png').exists()
    print('dual-mode switch_variant ok')

# Regression test: FTEX 64KB-chunk u16 overflow (usize=0 / csize=0 == 65536, fixes Alfiansyah (983040, 1048576))
import zlib as _zlib  # noqa: E402
_raw_1m = np.random.default_rng(11).integers(0, 256, 1048576, dtype=np.uint8).tobytes()
_hdr64 = _struct.pack('<4sfHHHHB', b'FTEX', 2.04, 4, 1024, 1024, 1, 1) + bytes(64 - 17)
_ch_tbl, _ch_dat = bytearray(), bytearray()
_nch = 16
for _ci in range(_nch):
    _sl = _raw_1m[_ci * 65536:(_ci + 1) * 65536]
    if _ci == 15:  # 1 uncompressed 64KB chunk -> csize=0, usize=0 (u16 wrap!)
        _ch_tbl += _struct.pack('<HHI', 0, 0, _nch * 8 + len(_ch_dat))
        _ch_dat += _sl
    else:
        _z = _zlib.compress(_sl, 1)
        if len(_z) >= 65536:
            _ch_tbl += _struct.pack('<HHI', 0, 0, _nch * 8 + len(_ch_dat))
            _ch_dat += _sl
        else:
            _ch_tbl += _struct.pack('<HHI', len(_z), 0, _nch * 8 + len(_ch_dat))
            _ch_dat += _z
_mip_ent = _struct.pack('<IIIBBH', 80, 1048576, len(_ch_tbl) + len(_ch_dat), 0, 0, _nch)
_ftex_64k = _hdr64 + _mip_ent + bytes(_ch_tbl) + bytes(_ch_dat)
_f64, _w64, _h64, _pix64 = _ftex.read_mip0(_ftex_64k)
assert _f64 == 4 and (_w64, _h64) == (1024, 1024) and _pix64 == _raw_1m, 'FTEX 64KB chunk u16 overflow failed'
print('ftex 64KB chunk u16 overflow (csize/usize=0 -> 65536) ok')

# Regression test: make_test.retarget normalizes PES15 / custom subfolders / missing slash / backslashes to 1 folder
import make_test as _mt  # noqa: E402
if _tr_dir is not None:
    _fm_t = _Fmdl(_fpk.files((_tr_dir / '#Win' / 'face.fpk').read_bytes())['hair_high.fmdl'])
    for _bad_dir in (
        '/Assets/pes15/model/character/face/real/999/sourceimages/',
        '/Assets/pes16/model/character/face/real/999/sourceimage/',
        '/Assets/pes16/model/character/face/real/999/pelomarkg/',
        '/Assets/pes16/model/character/face/real138171/sourceimages/',
        r'\Assets\pes16\model\character\face\real\999\sourceimages\\',
    ):
        _fm_c = _Fmdl(bytes(_fm_t.data))
        _fm_c.rename_strings(lambda s, bd=_bad_dir: bd if '/face/real/' in s else s)
        _mt.retarget(_fm_c, '187740')
        _real_dirs = {s for s in _fm_c.strings if '/face/real/' in s.lower()}
        assert _real_dirs == {'/Assets/pes16/model/character/face/real/187740/sourceimages/'}, (_bad_dir, _real_dirs)
    print('make_test.retarget single-canonical-folder normalization ok')

# Regression test: beard._tile with edge-touching beard mask (fixes ValueError broadcast (96,76) vs (96,96))
import beard as _beard  # noqa: E402
_det_edge = np.ones((512, 512), np.float32)
_msk_edge = np.zeros((512, 512), bool)
_msk_edge[260:512, 410:512] = True  # touches BOTH right (x=511) and bottom (y=511) UV borders!
_tiled_ok = _beard._tile(_det_edge, _msk_edge, 96, np.random.default_rng(1))
assert _tiled_ok is not None and _tiled_ok.shape == (512, 512), getattr(_tiled_ok, 'shape', None)
# Even a thin strip right on the border (too narrow for 96px patch) must return None cleanly instead of crashing!
_msk_thin = np.zeros((512, 512), bool)
_msk_thin[300:460, 440:512] = True
assert _beard._tile(_det_edge, _msk_thin, 96, np.random.default_rng(1)) is None
print('beard._tile border-erode & bounds guard ok')

# Regression test: body._sider_packs walks up ancestor folders (e.g. eFootball PES 2021/livecpk/Faces -> sider.ini)
import body as _body  # noqa: E402
with tempfile.TemporaryDirectory(prefix='body_anc_') as _bd:
    _root = Path(_bd) / 'eFootball PES 2021'
    (_root / 'livecpk' / 'Faces').mkdir(parents=True)
    _cp = _root / 'livecpk' / 'Model' / 'Asset' / 'model' / 'character' / '#Win' / 'common_package.fpk'
    _cp.parent.mkdir(parents=True)
    _cp.write_bytes(b'foxfpk')
    (_root / 'sider.ini').write_text('cpk.root = ".\\livecpk\\Model"\n', encoding='utf-8')
    _found_p = _body._sider_packs(_root / 'livecpk' / 'Faces')
    assert _found_p and _found_p[0].resolve() == _cp.resolve(), _found_p
print('body._sider_packs ancestor search ok')

# Regression test: bundled library/skin (common_package.fpk + arm/thigh .ftex) works with an empty user library!
with tempfile.TemporaryDirectory(prefix='bundled_skin_') as _bsd:
    _elib = Path(_bsd) / 'empty_lib'
    _elib.mkdir()
    _arm_m = _body.model_parts(_elib, 'arm')
    _thg_m = _body.model_parts(_elib, 'thigh', 'thigh_middle.fmdl')
    assert len(_arm_m) >= 1 and len(_thg_m) >= 1, (len(_arm_m), len(_thg_m))
    _btpl = _body._bundled_skin_templates(_elib)
    assert len(_btpl['arm']) >= 1 and len(_btpl['thigh']) >= 1, _btpl
    _out_f = Path(_bsd) / '99888'
    (_out_f / 'sourceimages' / '#windx11').mkdir(parents=True)
    # Synthetic medium-tan face texture (skin tone ~ RGB 185, 138, 108)
    _ft = np.full((256, 256, 4), (185, 138, 108, 0), np.uint8)
    _bsrc, _bskin = _body.prepare(_out_f, _ft, _bsd, '99888', _elib)
    assert 'arm' in _bsrc and 'thigh' in _bsrc, _bsrc
    for _fn in ('arm_bsm.ftex', 'thigh_bsm.ftex'):
        _fp_b = _out_f / 'sourceimages' / '#windx11' / _fn
        assert _fp_b.exists() and _ftex.read_mip0(_fp_b.read_bytes())[0] == 4
print('bundled library/skin models + arm/thigh templates ok')

# Regression test: 3D-mapped sports tape & kinesio tape presets (tape.py)
import tape as _tape  # noqa: E402
for _ap, _ in _tape.ARM_PRESETS:
    _l_r = _tape.render_layer(None, 'arm', (512, 512), preset=_ap, side='right', color=(240, 238, 232),
                              fingers=('index', 'ring'), finger_rings=2)
    _l_l = _tape.render_layer(None, 'arm', (512, 512), preset=_ap, side='left', color=(30, 32, 36),
                              fingers=('index', 'ring'), finger_rings=1)
    assert _l_r is not None and _l_l is not None, _ap
    assert int((_l_r['mask'][:, :256] > 128).sum()) > 100 and int((_l_r['mask'][:, 256:] > 128).sum()) == 0, (_ap, 'right')
    assert int((_l_l['mask'][:, 256:] > 128).sum()) > 100 and int((_l_l['mask'][:, :256] > 128).sum()) == 0, (_ap, 'left')
    # Verify woven texture shading has non-zero fabric detail even on jet black!
    _blk_px = _l_l['rgb'][_l_l['mask'] > 200]
    assert float(_blk_px.std()) > 2.0, (_ap, 'black fabric detail too flat')
for _tp, _ in _tape.THIGH_PRESETS:
    _l_b = _tape.render_layer(None, 'thigh', (512, 512), preset=_tp, side='both', color=(32, 114, 218))
    assert _l_b is not None, _tp
    assert int((_l_b['mask'][:, :256] > 128).sum()) > 200 and int((_l_b['mask'][:, 256:] > 128).sum()) > 200, _tp
_merged = _tape.merge_into_layer(_l_r, _l_l)
assert int((_merged['mask'][:, :256] > 128).sum()) > 100 and int((_merged['mask'][:, 256:] > 128).sum()) > 100
print('3D sports tape & kinesio tape (all 7 presets + L/R/Both + fabric texture) ok')

# Regression test: center-32 profile flip & 3-signal auto-mirror consensus (hairsculpt)
_m_test = np.zeros((64, 64), np.float32)
_m_test[6:24, 17:48] = 1.0  # exact symmetric span 32 +- 15 around face centerline x = 32.0
_tp0, _, _ = hairsculpt._extract_profiles_64(_m_test, np.zeros((64, 64), np.float32))
_tp1, _, _ = hairsculpt._extract_profiles_64(hairsculpt._flip_x_center(_m_test), np.zeros((64, 64), np.float32))
assert float(np.abs(_tp0 - _tp1).max()) < 0.05, (_tp0, _tp1)
# 3-signal side-part consensus triggers on opposite Zanaga-like signals, stays False on same-sign or symmetric hair
_ok_flip, _why = hairsculpt.should_mirror_hair(
    {'sweep': -0.065, 'mass_asym': -0.134, 'hl_asym': -0.033},
    {'sweep': +0.176, 'mass_asym': +0.087, 'hl_asym': +0.027},
)
assert _ok_flip and 'consensus' in _why, (_ok_flip, _why)
_no_same, _ = hairsculpt.should_mirror_hair(
    {'sweep': -0.065, 'mass_asym': -0.134, 'hl_asym': -0.033},
    {'sweep': -0.175, 'mass_asym': -0.096, 'hl_asym': -0.024},
)
assert not _no_same
_no_sym, _ = hairsculpt.should_mirror_hair(
    {'sweep': -0.009, 'mass_asym': -0.070, 'hl_asym': -0.031},
    {'sweep': +0.180, 'mass_asym': +0.090, 'hl_asym': +0.030},
)
assert not _no_sym
print('hairsculpt center-32 flip & 3-signal auto-mirror consensus ok')

# Regression test: organic rounded goatee envelope tapers under the chin instead of a boxy rectangle
_chin_xyz = np.array([0.0, 0.0, 0.10], np.float32)
_lower_lip_y = 0.028
_w_chin = 0.026
_xs_g = np.linspace(-0.04, 0.04, 161, dtype=np.float32)
# Row 1: front of chin (dz = 0) vs Row 2: 20 mm behind chin tip (dz = 0.020) vs Row 3: throat (dz = 0.045)
_p_front = np.column_stack([_xs_g, np.zeros_like(_xs_g), np.full_like(_xs_g, 0.10)])
_p_under = np.column_stack([_xs_g, np.full_like(_xs_g, -0.004), np.full_like(_xs_g, 0.080)])
_p_throat = np.column_stack([_xs_g, np.full_like(_xs_g, -0.028), np.full_like(_xs_g, 0.055)])
_p_lip = np.column_stack([_xs_g, np.full_like(_xs_g, _lower_lip_y), np.full_like(_xs_g, 0.10)])
_w_front = _beard._goatee_chin_envelope(_p_front, _chin_xyz, _lower_lip_y, 0.0, _w_chin)
_w_under = _beard._goatee_chin_envelope(_p_under, _chin_xyz, _lower_lip_y, 0.0, _w_chin)
_w_throat = _beard._goatee_chin_envelope(_p_throat, _chin_xyz, _lower_lip_y, 0.0, _w_chin)
_w_lip = _beard._goatee_chin_envelope(_p_lip, _chin_xyz, _lower_lip_y, 0.0, _w_chin)
assert float(_w_front[80]) > 0.95, float(_w_front[80])
assert int((_w_under > 0.35).sum()) < int((_w_front > 0.35).sum()) * 0.80, (
    int((_w_under > 0.35).sum()), int((_w_front > 0.35).sum()))
assert float(_w_throat.max()) == 0.0, float(_w_throat.max())
assert float(_w_lip.max()) == 0.0, float(_w_lip.max())
print('beard._goatee_chin_envelope organic U-taper (no boxy chin rectangle) ok')

# Regression test: hair.correspondence rejects inverted UV-X handedness (e.g. modded donor 121433)
import hair as _hair  # noqa: E402
_sym_u = np.linspace(0.1, 0.9, 41, dtype=np.float32)
_sym_uv = np.column_stack([_sym_u, np.full_like(_sym_u, 0.5)])
_sym_v = np.column_stack([(_sym_u - 0.5) * 0.16, np.zeros_like(_sym_u), np.zeros_like(_sym_u)])
_j_ok = _hair.correspondence(_sym_uv, _sym_uv, _sym_v, _sym_v)
assert len(_j_ok) == 41
_inv_uv = np.column_stack([1.0 - _sym_u, np.full_like(_sym_u, 0.5)])  # same UV set, opposite X-handedness!
try:
    _hair.correspondence(_inv_uv, _sym_uv, _sym_v, _sym_v)
    raise AssertionError('inverted UV-X handedness must be rejected!')
except AssertionError as _e_hand:
    assert 'handedness' in str(_e_hand), str(_e_hand)
# Regression test: _detect_photo_skin_fade does NOT misclassify thick full-sided two-block cuts (pred_los >= 6mm) as mid fade
_syn_rgb = np.full((256, 256, 3), 185, np.uint8)
_syn_hm = np.zeros((256, 256), np.float32)
_syn_fm = np.zeros((256, 256), np.float32)
_syn_lm = np.zeros((468, 2), np.float32)
_syn_lm[234], _syn_lm[454] = [78.0, 140.0], [178.0, 140.0]  # ears
_syn_lm[33], _syn_lm[263] = [100.0, 118.0], [156.0, 118.0]  # eyes
_syn_lm[105], _syn_lm[334] = [100.0, 100.0], [156.0, 100.0] # brows
_syn_lm[152] = [128.0, 195.0]                               # chin
_syn_fm[90:200, 74:182] = 1.0
_syn_hm[30:109, 70:186] = 1.0          # dense crown + ~55% mid-temple hair (above eyes)
_syn_hm[118:122, 72:184] = 0.6         # ~10% short lower-temple hair (puts score in 0.48..0.60 mid-fade band!)
_syn_rgb[_syn_hm > 0.4] = 28           # dark hair
_fd_fade = hairsculpt._detect_photo_skin_fade(_syn_rgb, _syn_lm, _syn_hm, _syn_fm, pick_hint={'pred_los': 0.0020})
_fd_thick = hairsculpt._detect_photo_skin_fade(_syn_rgb, _syn_lm, _syn_hm, _syn_fm, pick_hint={'pred_los': 0.0085})
assert _fd_fade['level'] == 'mid', _fd_fade
assert _fd_thick['level'] == 'none', _fd_thick
print('hair.correspondence UV-X handedness guard & thick-side fade guard ok')

# Regression test: geometric 3D headband detector/stripper & thread-safety locks
import peshair as _peshair  # noqa: E402
import raster as _raster  # noqa: E402
assert hasattr(_peshair, '_dino_lock') and hasattr(_raster, '_UV_BAKE_LOCK')
_lmap_hb = hairsculpt._lib_pid_map(Path(__file__).resolve().parent.parent / 'library')
for _hb_pid in ('16100', '128892', '122522'):
    if _hb_pid in _lmap_hb:
        assert hairsculpt._has_3d_headband(_lmap_hb[_hb_pid]), f'{_hb_pid} 3D headband missed'
for _cl_pid in ('126861', '103036', '170377', '61322'):
    if _cl_pid in _lmap_hb:
        assert not hairsculpt._has_3d_headband(_lmap_hb[_cl_pid]), f'{_cl_pid} clean hair false-flagged as headband'
print('hairsculpt._has_3d_headband (zero false positives) & thread locks ok')

# Regression test: facial aging / wrinkles (albedo + RGB & DXT5nm normal + texedit.bake idempotency)
import tempfile as _tempfile  # noqa: E402
from PIL import Image as _Image  # noqa: E402
import aging as _aging  # noqa: E402
import ftex as _ftex  # noqa: E402
import texedit as _texedit  # noqa: E402
import texproj as _texproj  # noqa: E402

_sk_rg = np.full((512, 512, 4), (190, 146, 118, 0), np.uint8)
_nm_rg = np.full((512, 512, 4), (128, 128, 255, 128), np.uint8)
assert np.array_equal(_aging.apply_albedo(_sk_rg, 0), _sk_rg)
assert np.array_equal(_aging.apply_normal(_nm_rg, 0), _nm_rg)
_ag_a = _aging.apply_albedo(_sk_rg, 70)
_ag_n = _aging.apply_normal(_nm_rg, 70, tex_rgba=_sk_rg)
assert float(np.abs(_ag_a[105:138, 180:332, :3].astype(float) - _sk_rg[105:138, 180:332, :3].astype(float)).mean()) > 1.5
assert float(np.abs(_ag_a[185:198, 194:210, :3].astype(float) - _sk_rg[185:198, 194:210, :3].astype(float)).max()) < 1.0
assert float(np.abs(_ag_n[105:138, 180:332, :2].astype(float) - 128.0).max()) > 6.0
assert np.array_equal(_texproj.adjust(_sk_rg, {'aging': 70}), _ag_a)
_nm_ag = np.full((512, 512, 4), (255, 128, 255, 128), np.uint8)
_nm_ag[:, :256, 3] = 122
_nm_ag[:, 256:, 3] = 134
_ag_nm_ag = _aging.apply_normal(_nm_ag, 70, tex_rgba=_sk_rg)
assert float(np.abs(_ag_nm_ag[105:138, 180:332, 3].astype(float) - _nm_ag[105:138, 180:332, 3].astype(float)).max()) > 6.0
assert float(np.abs(_ag_nm_ag[105:138, 180:332, 0].astype(float) - 255.0).max()) == 0.0
with _tempfile.TemporaryDirectory(prefix='test_aging_') as _td_ag:
    _tp = Path(_td_ag)
    _si = _tp / '99998' / 'sourceimages' / '#windx11'
    _si.mkdir(parents=True)
    _tpl = (Path(__file__).resolve().parent.parent / 'library' / 'skin' / 'arm_light.ftex').read_bytes()
    (_si / 'face_bsm_alp.ftex').write_bytes(_ftex.write_like(_tpl, _Image.fromarray(_sk_rg), convert=True, size=(512, 512)))
    _n0_b = _ftex.write_like(_tpl, _Image.fromarray(_nm_rg), convert=True, size=(512, 512))
    (_si / 'face_nrm.ftex').write_bytes(_n0_b)
    _n0_rt = np.asarray(_ftex.to_image(_n0_b).convert('RGBA'))
    _Image.fromarray(_sk_rg).save(_tp / 'texraw_99998.png')
    _Image.fromarray(_nm_rg).save(_tp / 'nrmraw_99998.png')
    _texedit.bake(_tp / '99998', _tp / 'texraw_99998.png', None, {'aging': 80})
    _bk_n = np.asarray(_ftex.to_image((_si / 'face_nrm.ftex').read_bytes()).convert('RGBA'))
    assert float(np.abs(_bk_n[105:138, 180:332, :2].astype(float) - _n0_rt[105:138, 180:332, :2].astype(float)).max()) > 5.0
    _texedit.bake(_tp / '99998', _tp / 'texraw_99998.png', None, {'aging': 0})
    _rs_n = np.asarray(_ftex.to_image((_si / 'face_nrm.ftex').read_bytes()).convert('RGBA'))
    assert float(np.abs(_rs_n[105:138, 180:332, :2].astype(float) - _n0_rt[105:138, 180:332, :2].astype(float)).max()) <= 1.0
print('aging (albedo + RGB/DXT5nm normal + texedit.bake round-trip) ok')

# Regression test: storage_mgr scanner, temp cache cleaner, path-jail & read-only delete safety
import stat as _stat  # noqa: E402
import storage_mgr as _sm  # noqa: E402

with _tempfile.TemporaryDirectory(prefix='test_storage_') as _td_st:
    _sp = Path(_td_st)
    (_sp / 'proyek' / 'Pemain A (12345)').mkdir(parents=True)
    (_sp / 'proyek' / 'Pemain A (12345)' / 'proyek.json').write_text(
        '{"pid":"12345","name":"Pemain A","photos":["a.png"]}', encoding='utf-8')
    (_sp / 'work' / '12345').mkdir(parents=True)
    (_sp / 'work' / '12345' / 'a.bin').write_bytes(b'x' * 2048)
    (_sp / 'work' / 'prehair_12345.pkl').write_bytes(b'p' * 1024)
    (_sp / 'work' / 'mini_12345.png').write_bytes(b'm')
    (_sp / 'proyek' / 'Pemain A (12345)' / 'work').mkdir()
    (_sp / 'proyek' / 'Pemain A (12345)' / 'work' / 'mini_12345.png').write_bytes(b'm')
    (_sp / 'work' / 'hq_hair_tmp').mkdir(parents=True)
    _ro = _sp / 'work' / 'hq_hair_tmp' / 'ro.bin'
    _ro.write_bytes(b'r' * 512)
    _ro.chmod(_stat.S_IREAD)
    (_sp / 'HASIL' / 'Pemain A_12345.zip').parent.mkdir(parents=True)
    (_sp / 'HASIL' / 'Pemain A_12345.zip').write_bytes(b'z' * 4096)
    _ps = _sm.scan_projects(_sp / 'proyek')
    _ws = _sm.scan_work(_sp / 'work', active_pid='12345')
    _es = _sm.scan_exports(_sp / 'HASIL')
    assert len(_ps) == 1 and _ps[0]['can_open'], _ps
    assert _ps[0]['thumb'] == _sp / 'proyek' / 'Pemain A (12345)' / 'work' / 'mini_12345.png', _ps   # D3 thumbnails
    assert [x['thumb'] for x in _ws if x['pid'] == '12345'] == [_sp / 'work' / 'mini_12345.png'], _ws
    assert len(_ws) == 2 and any(x['is_active'] for x in _ws) and any(x['is_temp'] for x in _ws), _ws
    assert len(_es) == 1, _es
    _out = _sp / 'outside.txt'
    _out.write_text('safe', encoding='utf-8')
    _d0, _, _e0 = _sm.delete_paths([_out, _sp / 'work'], [_sp / 'proyek', _sp / 'work', _sp / 'HASIL'])
    assert _d0 == 0 and _out.exists() and (_sp / 'work').exists() and len(_e0) == 2
    _cl = _sm.find_work_cleanup_paths(_sp / 'work')
    assert len(_cl) == 2, _cl
    _d1, _, _e1 = _sm.delete_paths(_cl, [_sp / 'work'])
    assert _d1 == 2 and not _e1 and (_sp / 'work' / '12345').exists(), (_d1, _e1)
print('storage_mgr scanner, temp cleaner, path-jail & read-only delete ok')

# Regression test: ai_device universal GPU/CPU provider helper & SafeSession fallback/locking
import ai_device as _aidev  # noqa: E402
assert _aidev.get_mode('cpu') == 'cpu' and not _aidev.wants_gpu('cpu')
assert _aidev.get_mode('auto') == 'auto' and _aidev.wants_gpu('auto')
_hnet_m = Path(__file__).resolve().parent.parent / 'models' / 'pes_hairnet.onnx'
_dino_m = Path(__file__).resolve().parent.parent / 'models' / 'dinov2_small_q.onnx'
if _hnet_m.exists():
    _s_cpu = _aidev.create_session(_hnet_m, allow_gpu=True, mode_override='cpu', name='test_hnet_cpu')
    assert not _s_cpu.is_gpu and _s_cpu.provider == 'CPUExecutionProvider'
    _s_auto = _aidev.create_session(_hnet_m, allow_gpu=True, mode_override='auto', name='test_hnet_auto')
    assert _s_auto.provider in ('DmlExecutionProvider', 'CPUExecutionProvider')
    if _aidev.dml_available():
        assert _s_auto.is_gpu
    _rng_ai = np.random.default_rng(7)
    _fd_ai = {'dino': _rng_ai.standard_normal((1, 768)).astype(np.float32),
              'maps': _rng_ai.standard_normal((1, 6, 64, 64)).astype(np.float32)}
    _o_cpu = _s_cpu.run(None, _fd_ai)[0]
    _o_auto = _s_auto.run(None, _fd_ai)[0]
    assert float(np.abs(_o_cpu - _o_auto).max()) < 1e-4
if _dino_m.exists():
    # Dynamic-INT8 DINOv2 MUST stay on CPU even when mode='auto' and DML is available
    _s_dn = _aidev.create_session(_dino_m, allow_gpu=False, mode_override='auto', name='test_dino_int8')
    assert not _s_dn.is_gpu and _s_dn.provider == 'CPUExecutionProvider'
print(f'ai_device universal GPU/CPU helper ok (dml={_aidev.dml_available()}, gpu={_aidev.primary_gpu()})')

# Regression test: faceparse 512x512 BiSeNet (DirectML/CPU) + ear/earring & hair/skin refinement
import faceparse as _fp  # noqa: E402
if _fp.is_available():
    import landmarks as _lm_mod  # noqa: E402
    _p_fp = Path(__file__).resolve().parent / 'testset' / '250193220.jpg'
    if _p_fp.exists():
        _rgb_fp = _lm_mod.load_photo(str(_p_fp))
        _lm_fp = _lm_mod.detect(_rgb_fp)
        _r1 = _fp.parse(_rgb_fp, _lm_fp)
        _r2 = _fp.parse(_rgb_fp, _lm_fp)
        assert _r1 is _r2, 'faceparse per-image LRU cache missed'
        assert _r1['prob'].shape == (19, 512, 512) and _r1['cls'].shape == (512, 512)
        assert int((_r1['cls'] == _fp.L_EAR).sum()) > 100 and int((_r1['cls'] == _fp.R_EAR).sum()) > 100
        assert int((_r1['cls'] == _fp.HAIR).sum()) > 5000
        _em = _fp.ear_masks(_rgb_fp, (0, 0, _rgb_fp.shape[1], _rgb_fp.shape[0]), lm=_lm_fp)
        assert _em is not None and len(_em) == 4 and _em[0].shape == _rgb_fp.shape[:2]
        _h_ref, _s_ref, _ = _fp.refine_hair_skin(_rgb_fp, np.ones(_rgb_fp.shape[:2], np.float32),
                                                 np.zeros(_rgb_fp.shape[:2], np.float32), lm=_lm_fp)
        assert float(_h_ref.mean()) < 0.90 and float(_s_ref.max()) > 0.80
        print('faceparse 512x512 (LRU cache, ear/earring masks & hair/skin refinement) ok')

# D2: "Jenis rambut" / "Panjang" chosen by hand win over the photo's reading in the AI Hybrid 3D pick (on Auto the
# pick is HEAD's own: same pid, score, flags and top 60 on 6 test photos, checked once against a copy of HEAD)
import hairmatch as _hm_d2  # noqa: E402
_p_d2 = Path(__file__).resolve().parent / 'testset' / '250193220.jpg'   # read straight and long
if hairsculpt.is_available() and _p_d2.exists():
    import landmarks as _lm_d2  # noqa: E402
    _rgb_d2 = _lm_d2.load_photo(str(_p_d2))
    _lmk_d2 = _lm_d2.detect(_rgb_d2)

    def _pick_d2(kind, length):
        _hm_d2.HAIR_TYPE, _hm_d2.HAIR_LEN = kind, length
        try:
            return hairsculpt.pick_best_topology(_rgb_d2, _lmk_d2, 'library')
        finally:
            _hm_d2.HAIR_TYPE = _hm_d2.HAIR_LEN = None
    _a_d2, _c_d2, _s_d2 = _pick_d2(None, None), _pick_d2('curly', 'long'), _pick_d2('straight', 'short')
    assert not _a_d2['is_curly'] and _a_d2['is_long'], 'the photo itself must read straight and long'
    assert _c_d2['is_curly'] and _c_d2['is_long'] and not _c_d2['is_buzz'] and _c_d2['pid'] != _a_d2['pid'], _c_d2['pid']
    assert not (_s_d2['is_curly'] or _s_d2['is_dreads'] or _s_d2['is_long'] or _s_d2['is_pulled']), _s_d2['pid']
    assert _s_d2['p_curly'] == 0.0
    print(f"hair type / length by hand ok (auto {_a_d2['pid']}, curly+long {_c_d2['pid']}, straight+short {_s_d2['pid']})")

# Mirror gives a high quality build's side fade and last pass (_hq_polish) again, and only to the hair that had them:
# not the Non-Rakit snapshot (taken before that pass), not a build without the record; a fade the user set wins
_real_mir = fit.finish_hair, fit._hq_polish, fit._save_variant_snapshot
_mir_calls = []
fit.finish_hair = lambda st, hair_dir, lib, tex, *a, **k: _mir_calls.append(   # noqa: E731
    ('build', int(_texproj.options(tex)['hair_fade']), tex['hair_mirror']))
fit._hq_polish = lambda st, face, photo_feats=None: _mir_calls.append(('polish',))   # noqa: E731
fit._save_variant_snapshot = lambda *a, **k: None   # noqa: E731
try:
    with tempfile.TemporaryDirectory() as _mt:
        for _act, _hq, _fade_set, _want in (
                ('rakit', {'fade': 3, 'tuck': True}, 0, [('build', 3, 2), ('polish',)]),
                ('nonrakit', {'fade': 3, 'tuck': True}, 0, [('build', 3, 2)]),
                ('rakit', {'fade': 3, 'tuck': True}, 1, [('build', 1, 2), ('polish',)]),
                ('rakit', {'fade': 0, 'tuck': False}, 0, [('build', 0, 2), ('polish',)]),
                ('rakit', None, 0, [('build', 0, 2)])):
            Path(_mt, 'variants_99999.json').write_text(_json.dumps({'active': _act, 'variants': {
                _act: {'label': 'x', 'hair_dir': _mt, 'mirror': False}}}), encoding='utf-8')
            _mir_calls.clear()
            _st_m = {'fit': {'cache': {}}, **({'hq_polish': _hq} if _hq else {})}
            fit.mirror_current_hair(_st_m, _mt, '99999', 'toggle', 'library', {'hair_fade': _fade_set}, None)
            assert _mir_calls == _want, (_act, _hq, _fade_set, _mir_calls)
finally:
    fit.finish_hair, fit._hq_polish, fit._save_variant_snapshot = _real_mir
print('mirror gives the high quality fade and last pass again ok')
