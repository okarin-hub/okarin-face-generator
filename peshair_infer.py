"""PES-HairNet Stage-1 Neural Inference + Stage-2 Photo-Exact Refinement (Path B / Milestone 3).

Pipeline (100% From-Scratch Synthesis, ZERO Konami Donor Replacement, Offline Windows CPU/DirectML):
  1. Stage 1 (Neural 360 deg Prior, < 40 ms CPU):
       Extract domain-invariant `(dino_768, maps_64x64x6)` via `peshair.extract_photo_inputs(rgb, lm)`
       -> run `models/pes_hairnet.onnx` -> canonical 3D `GroomField3D (32x32x25)` + `style_prob (4)`.
  2. Stage 2 (Photo-Exact Test-Time Refinement):
       - Projective hairline & bare-forehead / ear lock directly from `photo_hair` & MediaPipe face skin
       - Polar silhouette envelope alignment (`h_outer`, `h_inner`, and 3D curve tips -> photo silhouette)
       - Soft 2D Structure-Tensor streamline steering on visible front/top straight hair
       - Style fusion (buzz, curly/afro, volumetric 3D dreads/braids, pulled-back occipital bun, 2-tone ombre)
  3. Stage 3 (Konami PES-Native Macro-Sheet FMDL Synthesis):
       - Neutralized Konami 3-tier studio atlas + synchronized Fox Engine RG0 normal map (`hair_parts_nrm.ftex`)
       - True Konami MikkTSpace `+dP/dU` tangents, sphere-blended radial outward normals (`n.rad ~ 0.90`),
         Fox Engine RGBA vertex colors, and topology-ear-masked scalp undercoat.
"""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import fpk
import ftex
from fmdl import Fmdl, replace_mesh_geometry
import hairgen
import peshair

MODEL_ONNX = Path(__file__).with_name('models') / 'pes_hairnet.onnx'
_net_sess = None


def is_available():
    return MODEL_ONNX.exists()


def _get_net_session():
    global _net_sess
    if _net_sess is None:
        import onnxruntime as ort
        # CPU is ultra-fast (~25-40 ms) and 100% deterministic across all Windows PCs
        _net_sess = ort.InferenceSession(str(MODEL_ONNX), providers=['CPUExecutionProvider'])
    return _net_sess


def predict_groom(rgb, lm, use_dml_depth=False):
    """Run Stage-1 PES-HairNet ONNX inference -> `(G [32,32,25], style [4], inputs_dict)`."""
    inp = peshair.extract_photo_inputs(rgb, lm, use_dml=use_dml_depth, include_flip=False, skip_depth=False)
    dino = inp['dino'][None].astype(np.float32)                      # (1, 768)
    maps_chw = inp['maps'].transpose(2, 0, 1)[None].astype(np.float32)  # (1, 6, 64, 64)
    sess = _get_net_session()
    g_chw, st = sess.run(None, {'dino': dino, 'maps': maps_chw})
    G = g_chw[0].transpose(1, 2, 0).astype(np.float32)               # (32, 32, 25)
    style = st[0].astype(np.float32)                                  # (4,)
    return G, style, inp


def _refine_groom_to_photo(G, style, sv, sn, head_c, head_r, M, toward, photo_hair, rgb, meta,
                           hair_w_est=None, T_est=None, mode=0):
    """Stage-2 Photo-Exact Refinement: align neural 360 deg GroomField3D cleanly to the user's real photo
    while preserving PES-HairNet's coherent Konami 3D back/nape/crown anatomy."""
    G = G.copy()
    style = style.copy()
    P_grid, N_grid, valid = peshair.build_scalp_grid(sv, sn, head_c, grid=peshair.GRID)
    h_p, w_p = photo_hair.shape

    # Project all 32x32 canonical scalp grid points into photo coordinates
    Pg_flat = P_grid.reshape(-1, 3)
    Ng_flat = N_grid.reshape(-1, 3)
    pix = np.hstack([Pg_flat, np.ones((len(Pg_flat), 1))]) @ M.T
    px = np.clip(pix[:, 0].round().astype(int), 0, w_p - 1)
    py = np.clip(pix[:, 1].round().astype(int), 0, h_p - 1)
    in_b = (pix[:, 0] >= 0) & (pix[:, 0] < w_p) & (pix[:, 1] >= 0) & (pix[:, 1] < h_p)
    facing = (Ng_flat @ toward)
    front_vis = (in_b & (facing > 0.14)).reshape(peshair.GRID, peshair.GRID) & valid

    # Transfer estimated photo scalp thickness `T_est` & `hair_w_est` onto the 32x32 UV grid for seamless fusion
    T_grid = np.zeros((peshair.GRID, peshair.GRID), np.float32)
    hw_grid = np.zeros((peshair.GRID, peshair.GRID), np.float32)
    if hair_w_est is not None and T_est is not None:
        q_g = hairgen._nearest(Pg_flat, sv)
        hw_grid = hair_w_est[q_g].reshape(peshair.GRID, peshair.GRID).astype(np.float32) * valid
        T_grid = T_est[q_g].reshape(peshair.GRID, peshair.GRID).astype(np.float32) * valid

    # 1. Calibrated Style Fusion FIRST (fixes rare-class pos_weight inflation on dreads/buzz/bun!)
    # True buzz/ultra-short fade cut (Nicola, Camarda): either photo detects buzz, OR neural predicts
    # near-zero 3D cards (occ>0.3 < 28 & ho_max < 2.2mm & buzz_prob > 0.88)!
    raw_occ_cnt = int((G[:, :, 0] > 0.30).sum())
    raw_ho_max = float(G[:, :, 2].max())
    is_buzz = bool(meta.get('is_buzz')) or (
        raw_occ_cnt < 28 and raw_ho_max < 0.0022 and float(style[2]) > 0.88
    )
    style[2] = 1.0 if is_buzz else 0.0
    if is_buzz:
        meta['is_buzz'] = True  # Ensures _paint_scalp_undercoat paints rich 0.92 charcoal buzz instead of pale 0.35 undercoat!

    # Dreads/Braids: require strong texture confirmation (pc >= 0.72 via meta['is_dreads'], or extreme neural >= 0.96 & pc >= 0.62)
    pc_val = float(meta.get('pc', 0.0))
    is_dreads = bool(meta.get('is_dreads')) or (float(style[1]) >= 0.96 and pc_val >= 0.62)
    style[1] = 1.0 if is_dreads else 0.0

    # Pulled-back bun: ONLY when photo shows bare visible ears + sleek pulled sides (`is_pulled_back`)!
    has_bun = bool(meta.get('is_pulled_back')) and (not is_buzz) and (not is_dreads)
    style[3] = 1.0 if has_bun else 0.0

    # Curly/Afro: trust photo curly detector OR neural curly; keep pulled-back wavy hair (635336 pc=0.53) sleek straight!
    if has_bun and pc_val < 0.62:
        is_curly = False
    else:
        is_curly = bool(meta.get('curly')) or is_dreads or (float(style[0]) > 0.62 and pc_val >= 0.40)
    style[0] = 1.0 if is_curly else 0.0

    if is_buzz:
        return G, style

    # 2. Forehead / Temple Hairline Lock + Non-Zero Height/Curve Infill (ONLY on newly opened cells so Cisse stays exact!)
    p_hair_grid = photo_hair[py, px].reshape(peshair.GRID, peshair.GRID).astype(np.float32)
    ph_dil = cv2.dilate(photo_hair.astype(np.float32), np.ones((5, 5), np.uint8))
    p_hair_dil = ph_dil[py, px].reshape(peshair.GRID, peshair.GRID)

    occ_old = G[:, :, 0].copy()
    occ = occ_old.copy()
    vis_w = np.clip((facing.reshape(peshair.GRID, peshair.GRID) - 0.12) / 0.42, 0.0, 1.0) * front_vis
    bare_front = vis_w * np.clip((0.26 - p_hair_dil) / 0.20, 0.0, 1.0)
    occ = occ * (1.0 - 0.92 * bare_front)
    hair_front = vis_w * np.clip((p_hair_grid - 0.38) / 0.35, 0.0, 1.0)
    occ = np.maximum(occ, occ * (1.0 - 0.65 * hair_front) + 0.94 * hair_front)

    # Rescue short non-buzz crops where neural collapsed to near-empty
    if raw_occ_cnt < 45 and (hw_grid > 0.45).sum() >= 25:
        occ = np.maximum(occ, hw_grid * 0.92)
    occ = cv2.GaussianBlur(occ, (3, 3), 0.45) * valid.astype(np.float32)
    G[:, :, 0] = np.clip(occ, 0.0, 1.0)

    # ONLY infill h_outer on genuinely newly-opened cells (occ_old < 0.32 -> e.g. 4cb434e7 forehead bangs!),
    # never artificially inflating cells where PES-HairNet already predicted a crisp tight fade (e.g. Cisse!)
    need_h = valid & (G[:, :, 0] > 0.35) & (occ_old < 0.32) & (G[:, :, 2] < np.maximum(T_grid * 0.55, 0.0045))
    if need_h.any():
        h_fill = np.clip(np.maximum(T_grid * 0.80, 0.006), 0.005, 0.024)
        G[:, :, 2] = np.where(need_h, np.maximum(G[:, :, 2], h_fill), G[:, :, 2])
        G[:, :, 1] = np.where(need_h, np.maximum(G[:, :, 1], G[:, :, 2] * 0.48), G[:, :, 1])
        G[:, :, 21] = np.where(need_h & (G[:, :, 21] < 0.18), 0.32, G[:, :, 21])

    # Check if newly occupied cells have near-zero neural curves -> diffuse from nearest valid hair cells or natural gravity/sweep!
    curve_len = np.linalg.norm(G[:, :, 18:21], axis=-1) * head_r
    good_c = valid & (occ_old > 0.35) & (curve_len > 0.015)
    need_c = valid & (G[:, :, 0] > 0.35) & (curve_len < 0.014)
    if need_c.any():
        if good_c.sum() >= 15:
            diffused_c = peshair._diffuse_field_on_disk(
                G[:, :, 3:21] * good_c[:, :, None].astype(np.float32),
                good_c.astype(np.float32), valid, iters=16
            )
            # For newly opened forehead curtain bangs (front cells v > 0.58), blend gentle downward-forward drape
            # if diffused curves sweep strictly backward (e.g. 4cb434e7!)
            ys_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
            is_forehead_bang = need_c & (ys_u[:, None] > 0.56) & (not has_bun)
            if is_forehead_bang.any() and meta.get('has_fringe'):
                L_bang = float(np.clip(meta.get('fringe_drop', 0.025) + 0.018, 0.024, 0.068)) / head_r
                # Side-parted curtain or forward fringe direction
                xs_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
                side_x = np.sign(xs_u[None, :] - 0.5) * (0.48 if meta.get('is_curtain') else 0.15)
                bang_dir = np.stack([
                    np.broadcast_to(side_x, (peshair.GRID, peshair.GRID)),
                    np.full((peshair.GRID, peshair.GRID), -0.82),
                    np.full((peshair.GRID, peshair.GRID), 0.25),
                ], axis=-1).astype(np.float32)
                bang_dir /= np.linalg.norm(bang_dir, axis=-1, keepdims=True) + 1e-8
                for k_c in range(peshair.N_CTRL):
                    s = (k_c + 1) / float(peshair.N_CTRL)
                    sl0 = slice(k_c * 3, (k_c + 1) * 3)
                    c_bang = bang_dir * (L_bang * s) + N_grid * (0.09 * np.sin(s * np.pi * 0.85))
                    diffused_c[:, :, sl0] = np.where(is_forehead_bang[:, :, None], c_bang, diffused_c[:, :, sl0])
            G[:, :, 3:21] = np.where(need_c[:, :, None], diffused_c, G[:, :, 3:21])
        else:
            # Pure short-crop synthesis from skull normals & crown radial flow (e.g. Camarda!)
            crown_p = np.array([head_c[0], float(sv[:, 1].max()), head_c[2]])
            rel = P_grid - crown_p[None, None]
            flow = rel - N_grid * (rel * N_grid).sum(axis=-1, keepdims=True)
            fn = np.linalg.norm(flow, axis=-1, keepdims=True)
            flow = np.where(fn > 1e-5, flow / np.maximum(fn, 1e-5), np.array([0.0, 0.0, 1.0]))
            L_sh = np.clip(np.maximum(G[:, :, 2] * 2.2, 0.016), 0.014, 0.032) / head_r
            for k_c in range(peshair.N_CTRL):
                s = (k_c + 1) / float(peshair.N_CTRL)
                sl = slice(3 + k_c * 3, 6 + k_c * 3)
                G[:, :, sl] = flow * (L_sh[:, :, None] * s) + N_grid * ((G[:, :, 2:3] / head_r) * (0.5 + 0.5 * np.sin(s * np.pi * 0.8)))

    # 3. Polar Silhouette Volume Alignment (matches exact top height, afro halo, fade sides, & hanging length!)
    r_photo = meta.get('r_photo')
    cx_p = float(meta.get('cx_p', w_p * 0.5))
    cy_p = float(meta.get('cy_p', h_p * 0.45))
    s_px = float(meta.get('s_px', 1000.0))
    if r_photo is not None and len(r_photo) == 180 and s_px > 50.0:
        h_out = G[:, :, 2]
        p_env = P_grid + N_grid * h_out[:, :, None]
        tips = P_grid + G[:, :, 18:21] * head_r
        r_pred = np.zeros(180, np.float32)
        occ_m = (G[:, :, 0] > 0.30) & valid
        if occ_m.any():
            pts_chk = np.vstack([p_env[occ_m], tips[occ_m]])
            pix_c = np.hstack([pts_chk, np.ones((len(pts_chk), 1))]) @ M.T
            dx = pix_c[:, 0] - cx_p
            dy = pix_c[:, 1] - cy_p
            ang = np.arctan2(dy, dx)
            rr = np.hypot(dx, dy)
            bi = np.clip(((ang + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
            for k_i in range(len(bi)):
                if rr[k_i] > r_pred[bi[k_i]]:
                    r_pred[bi[k_i]] = rr[k_i]
            nz = r_pred > 5.0
            if nz.sum() >= 10:
                idx_all = np.arange(180)
                idx_nz = np.nonzero(nz)[0]
                r_pred = np.interp(idx_all, np.concatenate([idx_nz - 180, idx_nz, idx_nz + 180]),
                                   np.concatenate([r_pred[idx_nz], r_pred[idx_nz], r_pred[idx_nz]]))

            pix_sk = np.hstack([P_grid[valid], np.ones((int(valid.sum()), 1))]) @ M.T
            dx_s, dy_s = pix_sk[:, 0] - cx_p, pix_sk[:, 1] - cy_p
            r_sk = np.zeros(180, np.float32)
            bi_s = np.clip(((np.arctan2(dy_s, dx_s) + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
            for k_i in range(len(bi_s)):
                if np.hypot(dx_s[k_i], dy_s[k_i]) > r_sk[bi_s[k_i]]:
                    r_sk[bi_s[k_i]] = np.hypot(dx_s[k_i], dy_s[k_i])
            nz_s = r_sk > 5.0
            if nz_s.sum() >= 10:
                iz = np.nonzero(nz_s)[0]
                r_sk = np.interp(np.arange(180), np.concatenate([iz - 180, iz, iz + 180]),
                                 np.concatenate([r_sk[iz], r_sk[iz], r_sk[iz]]))

            h_photo_m = np.maximum((r_photo - r_sk) / s_px, 0.0)
            h_pred_m = np.maximum((r_pred - r_sk) / s_px, 0.004)
            ratio_bin = np.clip((h_photo_m + 0.003) / (h_pred_m + 0.003), 0.55, 2.25)
            pad_r = np.concatenate([ratio_bin[-8:], ratio_bin, ratio_bin[:8]])
            ratio_bin = cv2.GaussianBlur(pad_r[None].astype(np.float32), (1, 13), 2.5)[0, 8:-8]

            pix_g = pix.reshape(peshair.GRID, peshair.GRID, 2)
            ang_g = np.arctan2(pix_g[:, :, 1] - cy_p, pix_g[:, :, 0] - cx_p)
            bi_g = np.clip(((ang_g + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
            ang_deg = np.degrees(ang_g)
            in_arc = (ang_deg <= 25.0) | (ang_deg >= 155.0)
            rim_w = (1.0 - np.abs(facing.reshape(peshair.GRID, peshair.GRID)) * 0.35) * in_arc * valid
            r_cell = 1.0 + (ratio_bin[bi_g] - 1.0) * (0.78 * rim_w)
            G[:, :, 2] = np.clip(G[:, :, 2] * r_cell, 0.0, 0.11)
            # Prevent polar tilt shrinkage from crushing short straight crown volume below photo thickness (e.g. Syahrul!)
            if (not is_curly) and (not is_dreads) and (not has_bun) and raw_ho_max < 0.012:
                ys_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
                xs_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
                crown_zone = valid & (np.hypot(xs_u[None, :] - 0.5, ys_u[:, None] - 0.5) < 0.34) & (G[:, :, 0] > 0.35)
                h_floor = np.clip(T_grid * 0.88, 0.006, 0.022)
                G[:, :, 2] = np.where(crown_zone, np.maximum(G[:, :, 2], h_floor), G[:, :, 2])
                # Also lift top curves so macro-sheets actually reach the photo's crown volume!
                h_boost = np.where(crown_zone, np.maximum(G[:, :, 2] - h_out, 0.0), 0.0)
                if h_boost.max() > 0.002:
                    for k_c in range(peshair.N_CTRL):
                        s_k = (k_c + 1) / float(peshair.N_CTRL)
                        sl = slice(3 + k_c * 3, 6 + k_c * 3)
                        G[:, :, sl] = np.clip(G[:, :, sl] + N_grid * ((h_boost[:, :, None] / head_r) * (0.65 * np.sin(min(s_k * 1.1, 1.0) * np.pi * 0.65))), -3.2, 3.2)
            G[:, :, 1] = np.clip(np.minimum(G[:, :, 1] * (0.5 + 0.5 * r_cell), G[:, :, 2] * 0.80), 0.0, 0.075)

            for k_c in range(peshair.N_CTRL):
                sl = slice(3 + k_c * 3, 6 + k_c * 3)
                d_vec = G[:, :, sl]
                rad_comp = (d_vec * N_grid).sum(axis=-1, keepdims=True)
                tang_comp = d_vec - rad_comp * N_grid
                s_k = (k_c + 1) / float(peshair.N_CTRL)
                r_scale_k = 1.0 + (r_cell[:, :, None] - 1.0) * (0.55 * s_k)
                rad_new = np.where(rad_comp > 0, rad_comp * r_scale_k, rad_comp)
                t_scale_k = 1.0 + np.clip(r_cell[:, :, None] - 1.0, -0.25, 0.55) * (0.48 * s_k)
                G[:, :, sl] = np.clip(tang_comp * t_scale_k + rad_new * N_grid, -3.2, 3.2)

    # 4. Long Hanging Length Lock for Shoulder/Chin-Length Dreads & Straight Long Hair (p270039 & 4cb434e7!)
    # Do NOT overwrite curly afro 3D curves (Pablo 0.787!) with vertical straight drape!
    L_long_m = float(meta.get('L_long', 0.0))
    if (not has_bun) and ((not is_curly) or is_dreads) and (
        (is_dreads and (meta.get('has_long_sides') or L_long_m >= 0.095)) or
        (meta.get('has_long_sides') and L_long_m >= 0.13)
    ):
        cur_tip_len = np.linalg.norm(G[:, :, 18:21], axis=-1) * head_r
        occ_cur = valid & (G[:, :, 0] > 0.35)
        p85_len = float(np.percentile(cur_tip_len[occ_cur], 85)) if occ_cur.any() else 0.04
        if p85_len < L_long_m * 0.72:
            target_L = min(L_long_m * 0.92, 0.21)
            ys_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
            xs_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
            front_center = (ys_u[:, None] > 0.58) & (np.abs(xs_u[None, :] - 0.5) < 0.22)
            out_xz = P_grid - head_c[None, None]
            out_xz[:, :, 1] = 0.0
            out_xz /= np.linalg.norm(out_xz, axis=-1, keepdims=True) + 1e-8
            side_sign = np.broadcast_to(np.where(xs_u[None, :] >= 0.5, 1.0, -1.0), (peshair.GRID, peshair.GRID))
            part_dir = np.stack([side_sign * 0.88, np.full((peshair.GRID, peshair.GRID), -0.58),
                                 np.full((peshair.GRID, peshair.GRID), 0.14)], axis=-1).astype(np.float32)
            part_dir /= np.linalg.norm(part_dir, axis=-1, keepdims=True) + 1e-8
            h_clearance = np.clip(G[:, :, 2:3], 0.014, 0.036)
            for k_c in range(peshair.N_CTRL):
                s = (k_c + 1) / float(peshair.N_CTRL)
                sl = slice(3 + k_c * 3, 6 + k_c * 3)
                arch = np.sin(min(s * 1.15, 1.0) * np.pi * 0.65) * (h_clearance + 0.016)
                drop_y = -(target_L * (s ** 1.18))
                drape = out_xz * arch
                drape[:, :, 1] += drop_y
                drape = np.where(front_center[:, :, None],
                                 part_dir * (target_L * 0.62 * s) + out_xz * (arch * 0.75),
                                 drape)
                drape_norm = (drape / head_r).astype(np.float32)
                w_ext = float(np.clip(1.0 - p85_len / max(target_L, 0.05), 0.35, 0.88))
                G[:, :, sl] = np.clip(G[:, :, sl] * (1.0 - w_ext) + drape_norm * w_ext, -3.2, 3.2)

    # 4b. Loose Long Hair Front-Temple Drape Guard (fixes receding forehead/temples on 4cb434e7 when neural predicted swept-back!)
    if (not has_bun) and (not is_curly) and (not is_dreads) and meta.get('has_long_sides') and L_long_m >= 0.13:
        ys_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
        xs_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
        front_band = valid & (ys_u[:, None] > 0.54) & (ys_u[:, None] < 0.76) & (G[:, :, 0] > 0.25)
        if front_band.any() and float(np.median(G[front_band, 20])) < -0.02:
            # Front curves were swept backward (-Z) -> steer gently into side-parted curtain drape framing forehead & temples!
            side_sign = np.broadcast_to(np.where(xs_u[None, :] >= 0.5, 1.0, -1.0), (peshair.GRID, peshair.GRID))
            curt_dir = np.stack([side_sign * 0.72, np.full((peshair.GRID, peshair.GRID), -0.68),
                                 np.full((peshair.GRID, peshair.GRID), 0.20)], axis=-1).astype(np.float32)
            curt_dir /= np.linalg.norm(curt_dir, axis=-1, keepdims=True) + 1e-8
            L_curt = min(L_long_m * 0.58, 0.115) / head_r
            G[:, :, 0] = np.where(front_band, np.maximum(G[:, :, 0], 0.82), G[:, :, 0])
            G[:, :, 2] = np.where(front_band, np.maximum(G[:, :, 2], 0.012), G[:, :, 2])
            G[:, :, 1] = np.where(front_band, np.maximum(G[:, :, 1], 0.006), G[:, :, 1])
            for k_c in range(peshair.N_CTRL):
                s = (k_c + 1) / float(peshair.N_CTRL)
                sl = slice(3 + k_c * 3, 6 + k_c * 3)
                c_dr = curt_dir * (L_curt * s) + N_grid * (0.08 * np.sin(s * np.pi * 0.8))
                G[:, :, sl] = np.where(front_band[:, :, None], 0.25 * G[:, :, sl] + 0.75 * c_dr, G[:, :, sl])

    # 5. Soft 2D Photo Streamline Steering on Visible Front/Top (captures exact parting & bangs direction!)
    if rgb is not None and mode == 0 and (not is_curly) and (not is_dreads):
        fx, fy, coh = hairgen._photo_flow_2d(rgb, photo_hair)
        cam_r = M[0, :3] / (np.linalg.norm(M[0, :3]) + 1e-12)
        cam_u = -M[1, :3] / (np.linalg.norm(M[1, :3]) + 1e-12)
        fx_g = fx[py, px].reshape(peshair.GRID, peshair.GRID)
        fy_g = fy[py, px].reshape(peshair.GRID, peshair.GRID)
        coh_g = coh[py, px].reshape(peshair.GRID, peshair.GRID)
        f3 = fx_g[:, :, None] * cam_r[None, None] - fy_g[:, :, None] * cam_u[None, None]
        f3 = f3 - N_grid * (f3 * N_grid).sum(axis=-1, keepdims=True)
        fn = np.linalg.norm(f3, axis=-1, keepdims=True)
        f3 = np.where(fn > 1e-5, f3 / np.maximum(fn, 1e-5), 0.0)
        steer_w = np.clip((coh_g - 0.25) / 0.45, 0.0, 1.0) * vis_w * (G[:, :, 0] > 0.35) * 0.24
        if (steer_w > 0.02).any():
            for k_c in range(peshair.N_CTRL):
                sl = slice(3 + k_c * 3, 6 + k_c * 3)
                d_vec = G[:, :, sl]
                rad_c = (d_vec * N_grid).sum(axis=-1, keepdims=True)
                tang_c = d_vec - rad_c * N_grid
                t_len = np.linalg.norm(tang_c, axis=-1, keepdims=True)
                t_dir = np.where(t_len > 1e-4, tang_c / np.maximum(t_len, 1e-4), f3)
                sgn = np.where((f3 * t_dir).sum(axis=-1, keepdims=True) >= 0.0, 1.0, -1.0)
                new_dir = t_dir * (1.0 - steer_w[:, :, None]) + (f3 * sgn) * steer_w[:, :, None]
                new_dir /= np.linalg.norm(new_dir, axis=-1, keepdims=True) + 1e-8
                G[:, :, sl] = np.clip(new_dir * t_len + rad_c * N_grid, -3.2, 3.2)

    # 6. Crisp Upward Hairline Polish on Fade/Spiky Non-Fringe Hair (eliminates wavy forehead overhang on Julian!)
    if (meta.get('is_fade') or meta.get('is_spiky')) and (not meta.get('has_fringe')) and (not is_curly) and (not is_dreads):
        ys_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
        front_edge = valid & (ys_u[:, None] > 0.55) & (G[:, :, 0] > 0.30)
        for k_c in range(peshair.N_CTRL):
            sl = slice(3 + k_c * 3, 6 + k_c * 3)
            d_vec = G[:, :, sl].copy()
            # Prevent front hairline tips from dipping downward/forward onto the bare forehead!
            d_vec[:, :, 1] = np.where(front_edge, np.maximum(d_vec[:, :, 1], 0.03 * (k_c + 1)), d_vec[:, :, 1])
            d_vec[:, :, 2] = np.where(front_edge, np.minimum(d_vec[:, :, 2], 0.06 * (k_c + 1)), d_vec[:, :, 2])
            G[:, :, sl] = d_vec

    # 7. Manual GUI comb direction override (mode 1..5) if user explicitly chose a comb style!
    if mode in (1, 2, 3, 4, 5):
        bias_map = {
            1: np.array([0.0, 0.0, -1.0]),   # swept back
            2: np.array([0.0, 0.0, 1.0]),    # bangs forward
            3: np.array([1.0, 0.0, 0.0]),    # comb left
            4: np.array([-1.0, 0.0, 0.0]),   # comb right
            5: np.array([0.0, 1.0, 0.0]),    # spiky up
        }
        b_dir = bias_map[mode][None, None]
        for k_c in range(peshair.N_CTRL):
            sl = slice(3 + k_c * 3, 6 + k_c * 3)
            d_vec = G[:, :, sl]
            t_len = np.linalg.norm(d_vec, axis=-1, keepdims=True)
            b_t = b_dir if mode == 5 else (b_dir - N_grid * (b_dir * N_grid).sum(axis=-1, keepdims=True))
            b_t = b_t / (np.linalg.norm(b_t, axis=-1, keepdims=True) + 1e-8)
            blended = d_vec * 0.55 + b_t * (t_len * 0.45)
            G[:, :, sl] = np.clip(blended, -3.2, 3.2)

    # 8. Pulled-Back Sleek Sweep Enforcement (`635336`!) — sleek front/top/sides + full low nape/occiput & bun!
    if has_bun:
        back_v = np.array([0.0, -0.15, -1.0], np.float32)
        back_v /= np.linalg.norm(back_v)
        ys_u = (np.arange(peshair.GRID) + 0.5) / peshair.GRID
        upper_front = valid & (ys_u[:, None] > 0.30)
        for k_c in range(peshair.N_CTRL):
            sl = slice(3 + k_c * 3, 6 + k_c * 3)
            d_vec = G[:, :, sl]
            t_len = np.clip(np.linalg.norm(d_vec, axis=-1, keepdims=True), 0.14 * (k_c + 1), 0.25 * (k_c + 1))
            b_proj = back_v[None, None] - N_grid * (back_v[None, None] * N_grid).sum(axis=-1, keepdims=True)
            b_proj /= np.linalg.norm(b_proj, axis=-1, keepdims=True) + 1e-8
            swept = b_proj * t_len + N_grid * (0.03 * (k_c + 1))
            G[:, :, sl] = np.where(valid[:, :, None], 0.12 * d_vec + 0.88 * swept, d_vec)
        # Keep front/crown/temples sleek (<= 14mm) while allowing lower nape/occiput behind neck up to 26mm!
        G[:, :, 2] = np.where(upper_front, np.minimum(G[:, :, 2], 0.014), np.minimum(G[:, :, 2], 0.026)) * valid
        G[:, :, 1] = np.minimum(G[:, :, 1], G[:, :, 2] * 0.70) * valid

    return G, style


def synthesize_neural_hair(out, photo_hair, fit, P, keep=None, seed=0, mode=0, rgb=None,
                           mat_dir=None, style_flags=None, lib='library'):
    """Drop-in Path B Neural PES-HairNet entry point for Mode 2 (`hair_gen == 2`).
    Returns triangle count (or 1 for pure buzz scalp undercoat); 0 only if critical assets missing."""
    import texproj
    if not is_available() or rgb is None:
        return 0
    style_flags = style_flags if isinstance(style_flags, dict) else {}
    fpk_path = Path(out) / '#Win' / 'face.fpk'
    raw = fpk_path.read_bytes()
    files = fpk.files(raw)
    face, hair_m = Fmdl(files['face_high.fmdl']), Fmdl(files['hair_high.fmdl'])
    v0, t0, _n0, cap0 = hairgen.scalp(face, hair_m)
    head_c, head_r, top_y = peshair.head_frame(v0)

    M, toward = texproj.fit_camera(fit['points'], fit['lm_photo'][fit['ok']])
    s_px = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if s_px < 10.0:
        return 0

    target_m = None
    for m in hair_m.meshes:
        if m['material'].startswith('fox_hair_mat') and m['uv'] and 'hair_parts' in m['textures'].get('Base_Tex_SRGB', '').lower():
            target_m = m
            break
    if target_m is None:
        for m in hair_m.meshes:
            if m['material'].startswith('fox_hair') and m['uv']:
                target_m = m
                break
    if target_m is None:
        return 0

    # 1. Subdivide scalp & collect photo silhouette/color/style metadata (reuses proven v6 photo analysis!)
    ear_y = float(np.nanmean(P[[234, 454], 1]))
    sv, st, sn, sc = hairgen._subdivide_scalp(v0, t0, cap0, min_y=min(ear_y - 0.055, top_y - 0.28))
    hair_w_est, T_est, meta = hairgen._estimate_scalp_field(
        sv, st, sn, sc, P, fit['lm_photo'], M, toward, photo_hair, rgb, style_flags=style_flags
    )

    # 2. Stage-1 Neural PES-HairNet 360 deg 3D GroomField prediction (< 15 ms CPU!)
    meta['pc'] = float(style_flags.get('pc', 0.0))
    G_pred, style_pred, _ = predict_groom(rgb, fit['lm_photo'], use_dml_depth=False)

    # 3. Stage-2 Photo-Exact Test-Time Refinement
    G, style = _refine_groom_to_photo(
        G_pred, style_pred, sv, sn, head_c, head_r, M, toward, photo_hair, rgb, meta,
        hair_w_est=hair_w_est, T_est=T_est, mode=mode
    )

    is_curly = float(style[0]) > 0.5
    is_dreads = float(style[1]) > 0.5
    is_buzz = float(style[2]) > 0.5
    has_bun = float(style[3]) > 0.5

    # Pick verified Konami 3-tier studio atlas (59840/134859 straight vs 34102 real curly ringlets!)
    atl_info = peshair.pick_konami_atlas(lib, want_curly=is_curly) if Path(lib).exists() else None
    atlas_dir = atl_info['path'] if atl_info else mat_dir
    tex_stem = Path(target_m['textures'].get('Base_Tex_SRGB', 'hair_parts_bsm_alp.dds')).stem
    _, tiers, two_tone_baked = peshair.prepare_konami_atlas(
        out, tex_stem, atlas_dir, is_dreads=is_dreads, two_tone=meta.get('two_tone'), neutral_luma=62.0
    )
    if tiers is None:
        return 0
    if two_tone_baked:
        style_flags['two_tone_baked'] = True

    print(f"PES-HairNet v7 (Path B): style=[curly={style[0]:.2f} dreads={style[1]:.2f} buzz={style[2]:.2f} bun={style[3]:.2f}] "
          f"h_max={G[:,:,2].max()*1000:.0f}mm occ_cells={(G[:,:,0]>0.35).sum()} two_tone={two_tone_baked} "
          f"atlas={Path(atlas_dir).name if atlas_dir else 'base'}")

    # 4. Stage-3 Konami PES-Native Macro-Sheet FMDL Synthesis!
    geom = peshair.synthesize_groom_fmdl(
        G, style, sv, st, sn, head_c, head_r, tiers, seed=seed, two_tone=two_tone_baked
    )

    # Optional sculpted occipital low bun when pulled-back bun is active (`635336`!)
    if geom is not None and has_bun and (not is_buzz) and (not is_dreads):
        pos, nrm, tan, uv, tris, cols = geom
        rng = np.random.default_rng(seed + 77)
        bun_res = hairgen._make_pulled_back_bun(sv, sn, meta, tiers['clumps'], rng)
        if bun_res is not None:
            bv, bn, bt, buv, bf, bc, _bsw = bun_res
            # Convert bun tangents to Konami +dU orientation (perpendicular to strand V)
            bt_u = np.cross(bn, bt)
            bt_u /= np.linalg.norm(bt_u, axis=1, keepdims=True) + 1e-12
            v_off = len(pos)
            pos = np.vstack([pos, bv]).astype(np.float32)
            nrm = np.vstack([nrm, bn]).astype(np.float32)
            tan = np.vstack([tan, bt_u]).astype(np.float32)
            uv = np.vstack([uv, buv]).astype(np.float32)
            tris = np.vstack([tris, bf + np.uint16(v_off)]).astype(np.uint16)
            cols = np.vstack([cols, bc]).astype(np.uint8)
            geom = (pos, nrm, tan, uv, tris, cols)

    # Collapse all non-target hair/shell meshes (preserving 3D beards untouched!)
    keep = keep or {}
    for m in hair_m.meshes:
        if m['index'] == target_m['index'] and geom is not None:
            continue
        if m['material'].startswith(('fox_hair', 'fox_head_shell')):
            tex_m = m['textures'].get('Base_Tex_SRGB', '').lower()
            if any(k in tex_m for k in ('beard', 'barba', 'bigote', 'moust', 'musta')):
                continue
            km = keep.get(m['index'])
            f_m = np.array(hair_m.faces(m), dtype=np.int64)
            if km is not None and km.any():
                drop = ~km[f_m].any(axis=1)
                f_m[drop] = f_m[drop, :1]
            else:
                f_m[:] = f_m[:, :1]
            hair_m.set_faces(m, f_m)

    # Always paint clean topology-ear-masked scalp undercoat (never erase buzz/fade scalp paint when neural occ is 0!)
    u_sv, v_sv, ok_sv = peshair.xyz_to_scalp_uv(sv, head_c)
    occ_sv = np.where(ok_sv, peshair.sample_grid_bilinear(G[:, :, 0], u_sv, v_sv), 0.0)
    ho_sv = np.where(ok_sv, peshair.sample_grid_bilinear(G[:, :, 2], u_sv, v_sv), 0.0)
    if is_buzz:
        hw_blend = hair_w_est.copy()
        T_blend = T_est.copy()
    else:
        hw_blend = np.clip(np.maximum(hair_w_est, 0.70 * occ_sv), 0.0, 1.0)
        T_blend = np.maximum(ho_sv, T_est * 0.65)
    hairgen._paint_scalp_undercoat(out, face, sv, hw_blend, T_blend, photo_hair, rgb, M, toward, P, meta)

    if geom is None:
        fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
        return 1  # Pure buzz cut succeeded cleanly

    pos, nrm, tan, uv, tris, cols = geom
    # Gentle Stage-2 post-mesh bidirectional silhouette alignment (preserves Konami macro-sheet smoothness!)
    if not is_dreads:
        sw_soft = np.full(len(pos), 0.55, np.float32)
        pos = hairgen._soft_silhouette_fit(pos, meta, sv, sn, M, toward, sw_soft)
        # Re-blend Konami sphere outward normals after silhouette fit
        rad = pos.astype(np.float64) - head_c[None]
        rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-12
        nrm = (0.74 * rad + 0.26 * nrm.astype(np.float64))
        nrm = (nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        # Re-orthogonalize MikkTSpace +dU tangents to updated normals
        tan = tan - nrm * (tan * nrm).sum(1, keepdims=True)
        tan = (tan / (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

    new_hair = replace_mesh_geometry(bytes(hair_m.data), target_m['index'], pos, nrm, tan, uv, tris, colors=cols)
    fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': new_hair}))
    return len(tris)
