"""Build compact offline neural Konami hair topology bank (`models/pes_hair_bank.npz`, ~10 MB)
from `work/hairnet_dataset.npz` (6,093 verified Konami PES 2021 hair models) + accessory/headband scan.

Used by Option B (`hairsculpt.py`, Mode 2 AI Hybrid 3D Sculptor) for <10 ms CPU retrieval of the
closest Konami artist topology (including exact horizontal mirroring -> 12,186 effective topologies!)
before 3D Volumetric Polar-RBF Cage Sculpting & perceptual color/two-tone synthesis.
"""
import sys
import time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fpk
import library
from fmdl import Fmdl

ACC_MAT_HINTS = ('cloth', 'metal', 'plastic', 'ribbon', 'band', 'tape', 'acc', 'cap', 'hat', 'glass', 'mask')
ACC_TEX_HINTS = ('band', 'ribbon', 'tape', 'cloth', 'acc', 'cap', 'hat', 'glass', 'headband', 'hband', 'hairband')


def scan_fmdl_meta(face_dir):
    """Return `(has_accessory, is_shell_heavy)` for a Konami hair FMDL:
      - `has_accessory`: True if hair_high contains headband, ribbon, tape, or non-hair accessory mesh.
      - `is_shell_heavy`: True if model relies mainly on UV-dependent `fox_head_shell` (< 2200 fox_hair tris
        and shell tris >= fox_hair tris), which loses volume on custom-UV non-template bases."""
    has_acc = False
    n_hair = 0
    n_shell = 0
    try:
        raw = (Path(face_dir) / '#Win' / 'face.fpk').read_bytes()
        hm = Fmdl(fpk.files(raw)['hair_high.fmdl'])
        for m in hm.meshes:
            mat = m['material'].lower()
            tex_all = ' '.join(str(v).lower() for v in m['textures'].values())
            nf = len(hm.faces(m))
            if mat.startswith('fox_skin') or mat.startswith('fox_eye'):
                continue
            if mat.startswith('fox_head_shell'):
                n_shell += nf
                continue
            if mat.startswith('fox_hair'):
                if not any(k in tex_all for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
                    n_hair += nf
                if any(k in tex_all for k in ACC_TEX_HINTS):
                    has_acc = True
            else:
                if any(k in mat for k in ACC_MAT_HINTS) or any(k in tex_all for k in ACC_TEX_HINTS):
                    has_acc = True
                elif not any(k in tex_all for k in ('hair', 'beard', 'barba', 'face_bsm')):
                    has_acc = True
    except Exception:
        return False, False
    return has_acc, (n_hair < 2200) and (n_shell >= n_hair)


def extract_profiles_64(m64_arr, f64_arr):
    """Extract high-precision 64x64 top-crown contour `top_prof16`, forehead hairline contour `bot_prof16`,
    and crown thickness span `crown_span` (hair height above bare forehead top)."""
    B = len(m64_arr)
    xs_top = np.linspace(12, 52, 17).astype(int)
    xs_bot = np.linspace(18, 46, 17).astype(int)
    top_p = np.zeros((B, 16), np.float32)
    bot_p = np.zeros((B, 16), np.float32)
    cspan = np.zeros(B, np.float32)
    for b in range(B):
        m = m64_arr[b] > 0.38
        f = f64_arr[b] > 0.40
        f_mid = f[8:32, 22:42]
        fht = float(8 + np.nonzero(f_mid.any(axis=1))[0][0]) if f_mid.any() else 14.0
        t_mid = m[:30, 20:44]
        ty = float(np.nonzero(t_mid.any(axis=1))[0][0]) if t_mid.any() else fht
        cspan[b] = max(0.0, (fht - ty) / 32.0)
        for c in range(16):
            sub_t = m[:34, xs_top[c]:xs_top[c + 1]]
            if sub_t.any():
                top_p[b, c] = (34.0 - float(np.nonzero(sub_t.any(axis=1))[0][0])) / 34.0
            sub_b = m[6:32, xs_bot[c]:xs_bot[c + 1]]
            if sub_b.any():
                bot_p[b, c] = (6.0 + float(np.nonzero(sub_b.any(axis=1))[0][-1])) / 32.0
    return top_p, bot_p, cspan


def main():
    t0 = time.time()
    ds = np.load('work/hairnet_dataset.npz')
    pids = np.array([str(x) for x in ds['pid']])
    dino = ds['dino'].astype(np.float32)       # (N, 768)
    maps = ds['maps'].astype(np.float32)       # (N, 64, 64, 6)
    G = ds['G'].astype(np.float32)             # (N, 32, 32, 25)
    style = ds['style'].astype(np.float32)     # (N, 4): [curly, dreads, buzz, bun]
    N = len(pids)
    print(f'Loaded {N} Konami models from work/hairnet_dataset.npz in {time.time() - t0:.2f}s', flush=True)

    # 1. Compact binary 32x32 masks (hair_mask & face_skin) packed to 128 bytes each!
    m32 = np.stack([(cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA) > 0.35) for m in maps[..., 0]])
    f32 = np.stack([(cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA) > 0.35) for m in maps[..., 1]])
    mask32_bits = np.packbits(m32.reshape(N, -1), axis=1)
    face32_bits = np.packbits(f32.reshape(N, -1), axis=1)

    # 2. Compact 16x16 strand orientation field (cos2, sin2) quantized to int8 [-127, 127]
    o_c2 = np.stack([cv2.resize(m, (16, 16), interpolation=cv2.INTER_AREA) for m in maps[..., 2]])
    o_s2 = np.stack([cv2.resize(m, (16, 16), interpolation=cv2.INTER_AREA) for m in maps[..., 3]])
    orient16 = np.clip(np.round(np.stack([o_c2, o_s2], axis=-1) * 127.0), -127, 127).astype(np.int8)

    # 3. Compact 3D GroomField geometry descriptor (192-d L2-normalized fp16) + scalar stats
    occ = G[..., 0]
    ho = G[..., 2]
    tip_len = np.linalg.norm(G[..., 18:21], axis=-1)
    g_feat = np.concatenate([
        np.stack([cv2.resize(x, (8, 8), interpolation=cv2.INTER_AREA) for x in occ]).reshape(N, -1),
        np.stack([cv2.resize(x, (8, 8), interpolation=cv2.INTER_AREA) for x in ho * 18.0]).reshape(N, -1),
        np.stack([cv2.resize(x, (8, 8), interpolation=cv2.INTER_AREA) for x in G[..., 19] * 1.5]).reshape(N, -1),
    ], axis=1).astype(np.float32)
    g_feat /= np.linalg.norm(g_feat, axis=1, keepdims=True) + 1e-8

    # Per-model geometric stats: [top_h, lo_side_h, hang_len, occ_area, front_fh_cov, side_lo_cov]
    top_h = np.percentile(ho[:, 10:22, 10:22].reshape(N, -1), 90, axis=1)
    lo_side_h = np.percentile(
        np.concatenate([ho[:, 12:22, 2:8].reshape(N, -1), ho[:, 12:22, 24:30].reshape(N, -1)], axis=1),
        75, axis=1
    )
    hang_len = np.percentile(tip_len.reshape(N, -1), 95, axis=1)
    occ_area = (occ > 0.30).mean(axis=(1, 2))
    front_fh_cov = (maps[:, 12:28, 20:44, 0] > 0.35).mean(axis=(1, 2))
    side_lo_cov = 0.5 * ((maps[:, 32:56, :20, 0] > 0.35).mean(axis=(1, 2)) +
                         (maps[:, 32:56, 44:, 0] > 0.35).mean(axis=(1, 2)))
    stats = np.stack([top_h, lo_side_h, hang_len, occ_area, front_fh_cov, side_lo_cov], axis=1).astype(np.float16)

    # 3b. High-precision 64x64 top-crown profile (spiky vs flat vs diagonal comb-over), forehead hairline contour, & crown span!
    top_prof16, bot_prof16, crown_span = extract_profiles_64(maps[..., 0], maps[..., 1])

    # 4. Scan library/ for headbands / accessories AND shell-heavy meshes (precomputed -> 0 runtime FMDL I/O!)
    lib_map = {}
    for rec in library.load('library'):
        p = Path(rec['path'])
        if p.name not in lib_map and (p / '#Win' / 'face.fpk').exists():
            lib_map[p.name] = p
    has_acc = np.zeros(N, dtype=bool)
    is_shell_heavy = np.zeros(N, dtype=bool)
    t_acc = time.time()
    for i, pid in enumerate(pids):
        p = lib_map.get(pid)
        if p is not None:
            has_acc[i], is_shell_heavy[i] = scan_fmdl_meta(p)
    print(f'Scanned {N} FMDLs in {time.time() - t_acc:.1f}s -> acc={int(has_acc.sum())}, shell_heavy={int(is_shell_heavy.sum())}', flush=True)
    for chk in ('34102', '181568', '143422', '15329', '59418', '159704', '164474'):
        idx = np.nonzero(pids == chk)[0]
        if len(idx):
            k = int(idx[0])
            print(f'  check {chk}: acc={bool(has_acc[k])} shell_heavy={bool(is_shell_heavy[k])} top_h={stats[k,0]*1000:.1f}mm cspan={crown_span[k]:.2f}', flush=True)

    out_p = Path('models/pes_hair_bank.npz')
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        pid=pids,
        dino=dino.astype(np.float16),
        mask32=mask32_bits,
        face32=face32_bits,
        orient16=orient16,
        g_feat=g_feat.astype(np.float16),
        style=style.astype(np.float16),
        stats=stats,
        has_acc=has_acc,
        top_prof16=top_prof16.astype(np.float16),
        bot_prof16=bot_prof16.astype(np.float16),
        crown_span=crown_span.astype(np.float16),
        is_shell_heavy=is_shell_heavy,
    )
    sz_mb = out_p.stat().st_size / (1024 * 1024)
    print(f'SAVED {out_p} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s total!', flush=True)


if __name__ == '__main__':
    main()
