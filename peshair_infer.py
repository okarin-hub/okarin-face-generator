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
                           P_lm3d=None, hair_w_est=None, T_est=None, face_skin_raw=None, mode=0):
    """Stage-2 Photo-Exact Refinement + 360-Degree Back/Side Continuity Engine:
    1. Calibrates style flags cleanly without collapsing short crops (Camarda) to bald.
    2. Locks ONLY genuine bare forehead/temple/ear skin (confirmed by MediaPipe face_skin) so
       high-forehead / pulled-back crowns (635336) are NEVER erased into bald domes!
    3. Closes interior bald holes morphologically & ensures full 360-degree crown-to-occiput-to-nape
       coverage so hair NEVER sits only on the front/top of a bald back head (Syahrul, Julian, 635336!)."""
    G = G.copy()
    style = style.copy()
    P_grid, N_grid, valid = peshair.build_scalp_grid(sv, sn, head_c, grid=peshair.GRID)
    top_y = float(sv[:, 1].max())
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

    # Transfer estimated photo scalp thickness `T_est` & `hair_w_est` onto the 32x32 UV grid
    T_grid = np.zeros((peshair.GRID, peshair.GRID), np.float32)
    hw_grid = np.zeros((peshair.GRID, peshair.GRID), np.float32)
    if hair_w_est is not None and T_est is not None:
        q_g = hairgen._nearest(Pg_flat, sv)
        hw_grid = hair_w_est[q_g].reshape(peshair.GRID, peshair.GRID).astype(np.float32) * valid
        T_grid = T_est[q_g].reshape(peshair.GRID, peshair.GRID).astype(np.float32) * valid

    # Canonical UV coordinates for scalp anatomical zones
    ys_u = (np.arange(peshair.GRID, dtype=np.float32) + 0.5) / peshair.GRID
    xs_u = (np.arange(peshair.GRID, dtype=np.float32) + 0.5) / peshair.GRID
    uu_g, vv_g = np.meshgrid(xs_u, ys_u)  # vv_g > 0.5 = front (+Z), vv_g < 0.5 = back (-Z)
    rho_g = np.hypot(uu_g - 0.5, vv_g - 0.5)

    # Guard against outer-rim border spikes (e.g. y=1, rho>0.40 unoccupied neck cells from peak-height loss)
    occ_raw_m = valid & (G[:, :, 0] > 0.28) & (rho_g <= 0.41)
    if occ_raw_m.any():
        ho_cap = float(np.percentile(G[:, :, 2][occ_raw_m], 96)) * 1.15
        G[:, :, 2] = np.where((G[:, :, 0] < 0.18) & (rho_g > 0.38), 0.0, np.minimum(G[:, :, 2], max(ho_cap, 0.012)))
        G[:, :, 1] = np.minimum(G[:, :, 1], G[:, :, 2] * 0.85)

    # 1. Calibrated Style Fusion (zero false bald collapse on Camarda, clean 3D buzz haircap on Nicola!)
    raw_occ_cnt = int((G[:, :, 0] > 0.30).sum())
    raw_ho_max = float(G[:, :, 2].max())
    t_top_m = float(meta.get('t_top', 0.015))
    # Pure buzz: either photo buzz OR PES-HairNet v2 strongly predicts buzz (>=0.88) with near-zero 3D cards (<20)!
    # Camarda now predicts raw_occ_cnt=200, b=0.57 -> stays real 3D short fade; Nicola predicts raw_occ_cnt=0, b=0.95 -> 3D buzz haircap!
    is_buzz = bool(meta.get('is_buzz')) or (
        raw_occ_cnt < 20 and raw_ho_max < 0.0025 and float(style[2]) > 0.88
    )
    style[2] = 1.0 if is_buzz else 0.0
    if is_buzz:
        meta['is_buzz'] = True
        G[:, :, 0] = np.clip(hw_grid, 0.0, 1.0) * valid
        G[:, :, 2] = np.clip(T_grid * 0.55, 0.0014, 0.0028) * (G[:, :, 0] > 0.25)
        G[:, :, 1] = G[:, :, 2] * 0.75
        return G, style

    # Dreads/Braids: require strong texture confirmation
    pc_val = float(meta.get('pc', 0.0))
    is_dreads = bool(meta.get('is_dreads')) or (float(style[1]) >= 0.88 and pc_val >= 0.62)
    style[1] = 1.0 if is_dreads else 0.0

    # Pulled-back bun: ONLY when photo shows bare visible ears + sleek pulled sides (`is_pulled_back`)
    has_bun = bool(meta.get('is_pulled_back')) and (not is_dreads)
    style[3] = 1.0 if has_bun else 0.0

    # Curly/Afro: keep pulled-back wavy hair (635336 pc=0.53) sleek straight!
    if has_bun and pc_val < 0.62:
        is_curly = False
    else:
        is_curly = bool(meta.get('curly')) or is_dreads or (float(style[0]) > 0.58 and pc_val >= 0.42)
    style[0] = 1.0 if is_curly else 0.0

    # 2. Forehead / Face Hairline Lock (ONLY erase verified bare face/forehead skin — NEVER top crown!)
    p_hair_grid = photo_hair[py, px].reshape(peshair.GRID, peshair.GRID).astype(np.float32)
    ph_dil = cv2.dilate(photo_hair.astype(np.float32), np.ones((5, 5), np.uint8))
    p_hair_dil = ph_dil[py, px].reshape(peshair.GRID, peshair.GRID)
    if face_skin_raw is not None:
        p_face_grid = face_skin_raw[py, px].reshape(peshair.GRID, peshair.GRID).astype(np.float32)
    else:
        p_face_grid = np.where((P_grid[:, :, 1] < top_y - 0.055) & (P_grid[:, :, 2] > head_c[2] + 0.015), 1.0, 0.0).astype(np.float32)

    occ_old = G[:, :, 0].copy()
    occ = occ_old.copy()
    vis_w = np.clip((facing.reshape(peshair.GRID, peshair.GRID) - 0.14) / 0.42, 0.0, 1.0) * front_vis

    # CRITICAL FIX: Only suppress front occupancy where the photo ACTUALLY shows bare face/forehead skin
    # (p_face_grid > 0.35 & y below upper crown top_y - 0.038) — prevents erasing pulled-back crown (635336)!
    on_face_or_forehead = (p_face_grid > 0.35) & (P_grid[:, :, 1] < top_y - 0.038) & (vv_g > 0.50)
    bare_front = vis_w * on_face_or_forehead.astype(np.float32) * np.clip((0.24 - p_hair_dil) / 0.18, 0.0, 1.0)
    occ = occ * (1.0 - 0.90 * bare_front)
    # Where front photo clearly shows hair, boost occ cleanly so bangs/temples match photo!
    hair_front = vis_w * np.clip((p_hair_grid - 0.36) / 0.34, 0.0, 1.0)
    occ = np.maximum(occ, occ * (1.0 - 0.65 * hair_front) + 0.94 * hair_front)

    # Rescue short non-buzz crops where neural under-predicted occupancy (e.g. Camarda, 635336 front-crown!)
    if raw_occ_cnt < 90 and (hw_grid > 0.45).sum() >= 25:
        occ = np.maximum(occ, hw_grid * 0.94)

    # 3. 360-DEGREE BACK/SIDE CONTINUITY + ZERO INTERIOR BALD-HOLE CLOSING + 3D EAR PROTECTION!
    # Build exact 3D ear exclusion zone (from P_lm3d[234, 454]) so short/fade 3D hair NEVER grows onto the ears!
    on_ear_grid = np.zeros((peshair.GRID, peshair.GRID), bool)
    L_long_chk = float(meta.get('L_long', 0.0))
    if P_lm3d is not None and (not (meta.get('has_long_sides') and L_long_chk >= 0.13)) and (not is_dreads):
        ear_pts = [P_lm3d[234], P_lm3d[454]]
        for ep in ear_pts:
            if not np.isnan(ep).any():
                # Ear zone sits centered slightly behind the face-edge landmark (`z - 22mm`, `y - 6mm`)
                ec = np.array([ep[0] * 1.04, ep[1] - 0.006, ep[2] - 0.022], np.float64)
                dy_e = np.abs(P_grid[:, :, 1] - ec[1])
                dz_e = np.abs(P_grid[:, :, 2] - ec[2])
                dx_e = np.abs(P_grid[:, :, 0] - ec[0])
                on_ear_grid |= (dy_e < 0.036) & (dz_e < 0.032) & (dx_e < 0.030)

    # A. Close any interior bald patches inside the scalp dome via 5x5 morphological closing (excluding bare forehead & ears)
    occ_cl = cv2.morphologyEx(occ.astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    not_bare_fh = (~(on_face_or_forehead & (p_hair_dil < 0.22))) & (~on_ear_grid)
    occ = np.where(valid & not_bare_fh, np.maximum(occ, occ_cl * 0.96), occ)

    # B. Crown-to-Occiput Core (top crown + upper sides + upper-to-mid back of head, rho <= 0.33):
    # Only classify as true skin-fade when photo explicitly has fade OR tall curly high-top fade (Cisse/238282)!
    # Prevents neat classic low-taper straight cuts (Syahrul, t_top ~ 10mm) from being turned into high skin fades!
    is_fade_photo = bool(meta.get('is_fade')) or (
        is_curly and (float(meta.get('t_lo_side', 0.02)) < 0.0075) and (t_top_m >= 0.015) and (not meta.get('has_long_sides'))
    )
    meta['is_fade_eff'] = bool(is_fade_photo and (not is_dreads) and (not has_bun))
    meta['on_ear_grid'] = on_ear_grid
    crown_back_core = valid & not_bare_fh & (rho_g <= 0.33) & (vv_g <= 0.64)
    occ = np.where(crown_back_core, np.maximum(occ, 0.86), occ)

    # C. Full Back & Side Wrap (0.33 < rho <= 0.43, vv_g <= 0.52 = behind ears & back down to nape):
    back_side_ring = valid & not_bare_fh & (vv_g <= 0.52) & (rho_g > 0.32) & (rho_g <= 0.43)
    if not is_fade_photo:
        # Full / tapered haircut (Syahrul, 4cb434e7, Pablo, 16497807, 635336):
        nape_taper = np.clip((0.44 - rho_g) / 0.10, 0.0, 1.0)
        occ = np.where(back_side_ring, np.maximum(occ, 0.84 * nape_taper), occ)
    else:
        # True skin-fade haircut (Julian, Cisse, 238282, Camarda):
        # Smooth graduated inner-shell taper on upper-mid back/sides (zero abrupt cliff & zero speckled cards below!)
        fade_taper = np.clip((0.40 - rho_g) / 0.085, 0.0, 1.0)
        occ = np.where(back_side_ring, np.maximum(occ, 0.72 * fade_taper), occ)

    # Fuse `hw_grid` smoothly on back/crown (respecting ear exclusion!)
    occ = np.where(valid & not_bare_fh & (vv_g <= 0.58), np.maximum(occ, hw_grid * (0.68 if is_fade_photo else 0.84)), occ)
    occ = cv2.GaussianBlur(occ, (3, 3), 0.45) * valid.astype(np.float32)
    occ = np.where(bare_front > 0.45, occ * (1.0 - 0.85 * bare_front), occ)
    occ = np.where(on_ear_grid, 0.0, occ)
    G[:, :, 0] = np.clip(occ, 0.0, 1.0)
    G[:, :, 2] = np.where(on_ear_grid, 0.0, G[:, :, 2])
    G[:, :, 1] = np.where(on_ear_grid, 0.0, G[:, :, 1])

    # D. Guarantee non-zero 3D height `h_outer` & `h_inner` everywhere hair is now occupied (front, crown, AND 360-deg back!)
    occ_now = valid & (G[:, :, 0] > 0.32)
    top_h_ref = float(np.percentile(G[:, :, 2][occ_now], 85)) if occ_now.any() else 0.012
    top_h_ref = float(np.clip(max(top_h_ref, t_top_m * 0.75), 0.008, 0.045))
    # Back & side minimum tapered thickness (fuller on non-fade cuts like Syahrul, tapered smoothly on fades!)
    nape_h_fac = np.clip((0.45 - rho_g) / 0.14, 0.25, 1.0)
    min_h_map = np.where(
        crown_back_core,
        min(top_h_ref * 0.62, 0.018),
        np.where(back_side_ring, (0.011 if not is_fade_photo else 0.0065) * nape_h_fac, 0.0055)
    ).astype(np.float32)
    need_h = occ_now & ((occ_old < 0.34) | (G[:, :, 2] < min_h_map * 0.75))
    if need_h.any():
        h_fill = np.clip(np.maximum(T_grid * 0.78, min_h_map), 0.0045, 0.026)
        G[:, :, 2] = np.where(need_h, np.maximum(G[:, :, 2], h_fill), G[:, :, 2])
        G[:, :, 1] = np.where(need_h, np.maximum(G[:, :, 1], G[:, :, 2] * 0.50), G[:, :, 1])
        G[:, :, 21] = np.where(need_h & (G[:, :, 21] < 0.18), 0.34, G[:, :, 21])

    # E. Fill valid 3D spline curves into any newly-opened front, crown, or 360-deg back cells!
    curve_len = np.linalg.norm(G[:, :, 18:21], axis=-1) * head_r
    good_c = valid & (occ_old > 0.35) & (curve_len > 0.016)
    need_c = occ_now & (curve_len < 0.016)
    if need_c.any():
        # Build clean natural back-of-head downward-tapered curves as fallback/anchor for back/sides
        crown_p = np.array([head_c[0], top_y, head_c[2]])
        rel = P_grid - crown_p[None, None]
        # On back/sides (vv_g < 0.52), flow smoothly downward along scalp toward nape (-Y, -Z)
        back_flow = np.broadcast_to(np.array([0.0, -0.88, -0.35], np.float32), (peshair.GRID, peshair.GRID, 3)).copy()
        rad_flow = rel - N_grid * (rel * N_grid).sum(axis=-1, keepdims=True)
        rad_flow = np.where(vv_g[:, :, None] < 0.48, 0.35 * rad_flow + 0.65 * back_flow, rad_flow)
        rad_flow = rad_flow - N_grid * (rad_flow * N_grid).sum(axis=-1, keepdims=True)
        fn = np.linalg.norm(rad_flow, axis=-1, keepdims=True)
        rad_flow = np.where(fn > 1e-5, rad_flow / np.maximum(fn, 1e-5), np.array([0.0, -1.0, 0.0]))
        L_nat = np.clip(np.maximum(G[:, :, 2] * 2.6, 0.022), 0.018, 0.055) / head_r
        nat_curves = np.zeros((peshair.GRID, peshair.GRID, peshair.N_CTRL * 3), np.float32)
        for k_c in range(peshair.N_CTRL):
            s = (k_c + 1) / float(peshair.N_CTRL)
            sl0 = slice(k_c * 3, (k_c + 1) * 3)
            nat_curves[:, :, sl0] = rad_flow * (L_nat[:, :, None] * s) + N_grid * ((G[:, :, 2:3] / head_r) * (0.45 + 0.55 * np.sin(s * np.pi * 0.85)))

        if good_c.sum() >= 15:
            diffused_c = peshair._diffuse_field_on_disk(
                G[:, :, 3:21] * good_c[:, :, None].astype(np.float32),
                good_c.astype(np.float32), valid, iters=16
            )
            # Blend diffused neural curves with natural downward back-head flow on newly filled cells
            # (prevents front-pointing curves from diffusing onto the back of the head!)
            diff_len = np.linalg.norm(diffused_c[:, :, 15:18], axis=-1, keepdims=True) * head_r
            use_nat = (vv_g[:, :, None] < 0.48) | (diff_len < 0.016)
            fill_c = np.where(use_nat, 0.40 * diffused_c + 0.60 * nat_curves, diffused_c)
            is_forehead_bang = need_c & (vv_g > 0.56) & (not has_bun)
            if is_forehead_bang.any() and meta.get('has_fringe'):
                L_bang = float(np.clip(meta.get('fringe_drop', 0.025) + 0.018, 0.024, 0.068)) / head_r
                side_x = np.sign(uu_g - 0.5) * (0.54 if meta.get('is_curtain') else 0.15)
                bang_z = 0.08 if meta.get('is_curtain') else 0.20
                bang_dir = np.stack([side_x, np.full_like(side_x, -0.84), np.full_like(side_x, bang_z)], axis=-1).astype(np.float32)
                bang_dir /= np.linalg.norm(bang_dir, axis=-1, keepdims=True) + 1e-8
                for k_c in range(peshair.N_CTRL):
                    s = (k_c + 1) / float(peshair.N_CTRL)
                    sl0 = slice(k_c * 3, (k_c + 1) * 3)
                    c_bang = bang_dir * (L_bang * s) + N_grid * (0.09 * np.sin(s * np.pi * 0.85))
                    fill_c[:, :, sl0] = np.where(is_forehead_bang[:, :, None], c_bang, fill_c[:, :, sl0])
            G[:, :, 3:21] = np.where(need_c[:, :, None], fill_c, G[:, :, 3:21])
        else:
            G[:, :, 3:21] = np.where(need_c[:, :, None], nat_curves, G[:, :, 3:21])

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
        # Keep front/crown/temples sleek (<= 11mm, sides <= 9mm) while allowing lower nape/occiput behind neck up to 24mm!
        side_temples = valid & (np.abs(uu_g - 0.5) > 0.20) & (vv_g > 0.34)
        h_cap_bun = np.where(side_temples, 0.0085, np.where(upper_front, 0.0115, 0.024))
        G[:, :, 2] = np.minimum(G[:, :, 2], h_cap_bun) * valid
        G[:, :, 1] = np.minimum(G[:, :, 1], G[:, :, 2] * 0.70) * valid

    return G, style


def _fuse_extra_views_into_groom(G, style, sv, sn, head_c, head_r, extra_photos, on_ear_grid=None):
    """Pillar 3 — Multi-View Side & 3/4 Photo Hair Profile Fusion (zero cost when only front photo given!).
    Uses already-calibrated cameras `M` & `toward` from `fit['photos'][1:]` to lock real side/back
    occupancy (`occ`) and back-of-head profile thickness (`h_outer`) directly from the user's extra photos."""
    if not extra_photos or float(style[2]) > 0.5:
        return G, 0
    valid_views = [ph for ph in extra_photos if isinstance(ph, dict) and ('M' in ph) and ('rgb' in ph)]
    if not valid_views:
        return G, 0

    G = G.copy()
    P_grid, N_grid, valid = peshair.build_scalp_grid(sv, sn, head_c, grid=peshair.GRID)
    Pg_flat = P_grid.reshape(-1, 3)
    Ng_flat = N_grid.reshape(-1, 3)
    ys_u = (np.arange(peshair.GRID, dtype=np.float32) + 0.5) / peshair.GRID
    xs_u = (np.arange(peshair.GRID, dtype=np.float32) + 0.5) / peshair.GRID
    uu_g, vv_g = np.meshgrid(xs_u, ys_u)
    ear_m = on_ear_grid if on_ear_grid is not None else np.zeros((peshair.GRID, peshair.GRID), bool)

    seg_cache = {}
    n_fused = 0
    for ph in valid_views:
        rgb_e = ph['rgb']
        M_e = np.asarray(ph['M'], dtype=np.float64)
        tw_e = np.asarray(ph.get('toward', [1.0, 0.0, 0.0]), dtype=np.float64)
        tw_e /= np.linalg.norm(tw_e) + 1e-12
        s_px_e = float(np.sqrt(max(abs(np.linalg.det(M_e[:, :2])), 1e-6)))
        # Side camera has M[:, 0] small & M[:, 2] large -> use row norms for scale
        s_px_e = max(s_px_e, float(0.5 * (np.linalg.norm(M_e[0, :3]) + np.linalg.norm(M_e[1, :3]))))
        if s_px_e < 40.0:
            continue

        key_id = id(rgb_e)
        if key_id not in seg_cache:
            eh_m, ef_m = peshair._segment_hair_and_face(rgb_e)
            if int((eh_m > 0.45).sum()) < 150:
                # 90-deg side profiles: MediaPipe hair class can drop out -> derive crisp hair from silhouette.segment!
                import silhouette
                person_e, skin_e = silhouette.segment(rgb_e)
                eh_m = (person_e & (~skin_e)).astype(np.float32)
                ef_m = skin_e.astype(np.float32)
                # Restrict fallback non-skin mask strictly above neck/collar using projected head_c
                hc_y_e = float((np.append(head_c, 1.0) @ M_e.T)[1])
                y_cut = int(round(hc_y_e + 0.13 * s_px_e))
                if 0 < y_cut < eh_m.shape[0]:
                    eh_m[y_cut:, :] = 0.0
            eh_dil = cv2.dilate(eh_m.astype(np.float32), np.ones((5, 5), np.uint8))
            seg_cache[key_id] = (eh_m, ef_m, eh_dil)
        eh_m, ef_m, eh_dil = seg_cache[key_id]
        h_e, w_e = eh_m.shape
        if int((eh_m > 0.45).sum()) < 80:
            continue

        # 1. Project 32x32 canonical scalp grid into side/3/4 photo
        pix_e = np.hstack([Pg_flat, np.ones((len(Pg_flat), 1))]) @ M_e.T
        px_e = np.clip(pix_e[:, 0].round().astype(int), 0, w_e - 1)
        py_e = np.clip(pix_e[:, 1].round().astype(int), 0, h_e - 1)
        in_e = (pix_e[:, 0] >= 0) & (pix_e[:, 0] < w_e) & (pix_e[:, 1] >= 0) & (pix_e[:, 1] < h_e)
        fac_e = (Ng_flat @ tw_e).reshape(peshair.GRID, peshair.GRID)
        vis_e = valid & (~ear_m) & in_e.reshape(peshair.GRID, peshair.GRID) & (fac_e > 0.18)

        # Lock real side/back occupancy from this side/3/4 photo (leaves front forehead controlled by front view)
        side_back = vv_g <= 0.64
        eh_g = eh_m[py_e, px_e].reshape(peshair.GRID, peshair.GRID)
        ef_g = ef_m[py_e, px_e].reshape(peshair.GRID, peshair.GRID)
        ehd_g = eh_dil[py_e, px_e].reshape(peshair.GRID, peshair.GRID)
        vw_e = np.clip((fac_e - 0.18) / 0.42, 0.0, 1.0) * (vis_e & side_back).astype(np.float32)

        # Boost where extra photo genuinely shows hair on side/back
        boost_e = vw_e * np.clip((eh_g - 0.40) / 0.35, 0.0, 1.0)
        G[:, :, 0] = np.maximum(G[:, :, 0], G[:, :, 0] * (1.0 - 0.60 * boost_e) + 0.90 * boost_e)
        # Trim where extra photo genuinely shows bare skin on lower side/nape fade
        bare_e = vw_e * (ef_g > 0.28).astype(np.float32) * np.clip((0.18 - ehd_g) / 0.14, 0.0, 1.0)
        G[:, :, 0] = G[:, :, 0] * (1.0 - 0.72 * bare_e)

        # 2. Polar silhouette thickness alignment for the BACK & TOP profile visible in this side/3/4 view!
        hc_px = (np.append(head_c, 1.0) @ M_e.T)
        cx_e, cy_e = float(hc_px[0]), float(hc_px[1])
        ys_h, xs_h = np.nonzero(eh_m > 0.45)
        r_side = np.zeros(180, np.float32)
        ang_h = np.arctan2(ys_h - cy_e, xs_h - cx_e)
        rr_h = np.hypot(xs_h - cx_e, ys_h - cy_e)
        bi_h = np.clip(((ang_h + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
        np.maximum.at(r_side, bi_h, rr_h)

        # Projected skull radius in this side view
        pix_sk = np.hstack([P_grid[valid], np.ones((int(valid.sum()), 1))]) @ M_e.T
        r_sk = np.zeros(180, np.float32)
        bi_s = np.clip(((np.arctan2(pix_sk[:, 1] - cy_e, pix_sk[:, 0] - cx_e) + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
        np.maximum.at(r_sk, bi_s, np.hypot(pix_sk[:, 0] - cx_e, pix_sk[:, 1] - cy_e))

        occ_m = valid & (G[:, :, 0] > 0.30)
        if occ_m.any() and (r_side > 5.0).sum() >= 15 and (r_sk > 5.0).sum() >= 15:
            p_env = P_grid + N_grid * G[:, :, 2:3]
            tips = P_grid + G[:, :, 18:21] * head_r
            pts_c = np.vstack([p_env[occ_m], tips[occ_m]])
            pix_c = np.hstack([pts_c, np.ones((len(pts_c), 1))]) @ M_e.T
            r_pred = np.zeros(180, np.float32)
            bi_c = np.clip(((np.arctan2(pix_c[:, 1] - cy_e, pix_c[:, 0] - cx_e) + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
            np.maximum.at(r_pred, bi_c, np.hypot(pix_c[:, 0] - cx_e, pix_c[:, 1] - cy_e))

            for arr_r in (r_side, r_sk, r_pred):
                nz = arr_r > 5.0
                if nz.sum() >= 10:
                    iz = np.nonzero(nz)[0]
                    arr_r[:] = np.interp(np.arange(180), np.concatenate([iz - 180, iz, iz + 180]),
                                         np.concatenate([arr_r[iz], arr_r[iz], arr_r[iz]]))

            h_side_m = np.maximum((r_side - r_sk) / s_px_e, 0.0)
            h_pred_m = np.maximum((r_pred - r_sk) / s_px_e, 0.004)
            ratio_e = np.clip((h_side_m + 0.003) / (h_pred_m + 0.003), 0.62, 1.85)
            pad_e = np.concatenate([ratio_e[-6:], ratio_e, ratio_e[:6]])
            ratio_e = cv2.GaussianBlur(pad_e[None].astype(np.float32), (1, 11), 2.0)[0, 6:-6]

            pix_g = pix_e.reshape(peshair.GRID, peshair.GRID, 2)
            bi_g = np.clip(((np.arctan2(pix_g[:, :, 1] - cy_e, pix_g[:, :, 0] - cx_e) + np.pi) / (2.0 * np.pi) * 180.0).astype(int), 0, 179)
            # Apply ONLY along the side/back silhouette contour (`|fac_e| < 0.50` & `vv_g <= 0.60`)!
            rim_e = np.clip((0.52 - np.abs(fac_e)) / 0.35, 0.0, 1.0) * (valid & (vv_g <= 0.60)).astype(np.float32)
            r_cell_e = 1.0 + (ratio_e[bi_g] - 1.0) * (0.60 * rim_e)
            G[:, :, 2] = np.clip(G[:, :, 2] * r_cell_e, 0.0, 0.11)
            G[:, :, 1] = np.clip(np.minimum(G[:, :, 1] * (0.5 + 0.5 * r_cell_e), G[:, :, 2] * 0.80), 0.0, 0.075)
            for k_c in range(peshair.N_CTRL):
                sl = slice(3 + k_c * 3, 6 + k_c * 3)
                d_vec = G[:, :, sl]
                rad_c = (d_vec * N_grid).sum(axis=-1, keepdims=True)
                tang_c = d_vec - rad_c * N_grid
                s_k = (k_c + 1) / float(peshair.N_CTRL)
                r_sc = 1.0 + (r_cell_e[:, :, None] - 1.0) * (0.45 * s_k)
                G[:, :, sl] = np.clip(tang_c + np.where(rad_c > 0, rad_c * r_sc, rad_c) * N_grid, -3.2, 3.2)

        n_fused += 1

    G[:, :, 0] = np.where(ear_m, 0.0, np.clip(G[:, :, 0], 0.0, 1.0))
    return G, n_fused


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
    meta['ear_y'] = ear_y
    G_pred, style_pred, inp = predict_groom(rgb, fit['lm_photo'], use_dml_depth=False)
    _, face_skin_raw = peshair._segment_hair_and_face(rgb)

    # 3. Stage-2 Photo-Exact Test-Time Refinement + 360-Degree Back/Side Continuity + 3D Ear Guard
    G, style = _refine_groom_to_photo(
        G_pred, style_pred, sv, sn, head_c, head_r, M, toward, photo_hair, rgb, meta,
        P_lm3d=P, hair_w_est=hair_w_est, T_est=T_est, face_skin_raw=face_skin_raw, mode=mode
    )

    # Pillar 3: Optional Side / 3/4 Photo Hair Profile Fusion (when extra views were attached in Tab 01!)
    extra_photos = fit.get('photos', [])[1:] if isinstance(fit, dict) else []
    G, n_extra_fused = _fuse_extra_views_into_groom(
        G, style, sv, sn, head_c, head_r, extra_photos, on_ear_grid=meta.get('on_ear_grid')
    )

    is_curly = float(style[0]) > 0.5
    is_dreads = float(style[1]) > 0.5
    is_buzz = float(style[2]) > 0.5
    has_bun = float(style[3]) > 0.5
    is_fade_eff = bool(meta.get('is_fade_eff', meta.get('is_fade', False)))
    is_long_layered = (not is_curly) and (not is_dreads) and (not has_bun) and bool(meta.get('has_long_sides')) and (float(meta.get('L_long', 0.0)) >= 0.135)

    # Pick verified Konami 3-tier studio atlas + pack dedicated high-res 512x512 Konami feathered `haircap` (Pillar 1!)
    atl_info = peshair.pick_konami_atlas(lib, want_curly=is_curly) if Path(lib).exists() else None
    atlas_dir = atl_info['path'] if atl_info else mat_dir
    tex_stem = Path(target_m['textures'].get('Base_Tex_SRGB', 'hair_parts_bsm_alp.dds')).stem
    _, tiers, two_tone_baked = peshair.prepare_konami_atlas(
        out, tex_stem, atlas_dir, is_dreads=is_dreads, two_tone=meta.get('two_tone'), neutral_luma=62.0,
        G_cap=(None if is_buzz else G), is_fade=is_fade_eff, is_curly=is_curly
    )
    if tiers is None:
        return 0
    if two_tone_baked:
        style_flags['two_tone_baked'] = True

    sculpt_tag = 'pulled-bun' if (has_bun and not is_dreads) else ('long-3tier' if is_long_layered else 'groom')
    print(f"PES-HairNet v8 (OptA/{sculpt_tag}): style=[curly={style[0]:.2f} dreads={style[1]:.2f} buzz={style[2]:.2f} bun={style[3]:.2f}] "
          f"fade={is_fade_eff} h_max={G[:,:,2].max()*1000:.0f}mm occ_cells={(G[:,:,0]>0.35).sum()} "
          f"extra_views={n_extra_fused} two_tone={two_tone_baked} atlas={Path(atlas_dir).name if atlas_dir else 'base'}")

    # 4. Stage-3 Konami PES-Native Macro-Sheet + 512x512 Haircap + Dedicated Sculptor FMDL Synthesis!
    geom = peshair.synthesize_groom_fmdl(
        G, style, sv, st, sn, head_c, head_r, tiers, seed=seed, two_tone=two_tone_baked, meta=meta
    )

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

    # Paint clean topology-ear-masked scalp undercoat tucked softly inside the 512x512 feathered haircap!
    u_sv, v_sv, ok_sv = peshair.xyz_to_scalp_uv(sv, head_c)
    rho_sv = np.hypot(u_sv - 0.5, v_sv - 0.5)
    az_sv = np.degrees(np.abs(np.arctan2(u_sv - 0.5, v_sv - 0.5)))
    occ_sv = np.where(ok_sv, peshair.sample_grid_bilinear(G[:, :, 0], u_sv, v_sv), 0.0)
    ho_sv = np.where(ok_sv, peshair.sample_grid_bilinear(G[:, :, 2], u_sv, v_sv), 0.0)
    if is_buzz:
        hw_blend = hair_w_est.copy()
        T_blend = T_est.copy()
    else:
        # Tuck scalp paint slightly inside the 512x512 feathered haircap boundary so the crisp feathered
        # haircap alpha controls the visible back neckline & skin-fade transition without painted smudge below!
        ear_a = np.exp(-0.5 * ((az_sv - 102.0) / 23.0) ** 2)
        if is_fade_eff:
            # Soft barber fade undercoat matching the graduated 512x512 skin-fade (rho 0.306 -> 0.426)
            r_lim_s = 0.415 - 0.050 * ear_a
            tuck = np.clip((r_lim_s - rho_sv) / 0.110, 0.0, 1.0) ** 1.6
        elif is_dreads:
            # Full dark braided/cornrow occiput undercoat matching extended dread haircap -> ZERO bald pink band!
            r_lim_s = 0.422 - 0.062 * ear_a
            tuck = np.clip((r_lim_s - rho_sv) / 0.065, 0.0, 1.0)
        else:
            r_lim_s = 0.425 - 0.062 * ear_a
            tuck = np.clip((r_lim_s - rho_sv) / 0.070, 0.0, 1.0)
        is_bs = np.clip((az_sv - 60.0) / 25.0, 0.0, 1.0)
        tuck_w = (1.0 - is_bs) + is_bs * tuck
        hw_blend = np.clip(np.maximum(hair_w_est * 0.85, 0.72 * occ_sv) * tuck_w, 0.0, 1.0)
        T_blend = np.maximum(ho_sv, T_est * 0.60) * tuck_w
    hairgen._paint_scalp_undercoat(out, face, sv, hw_blend, T_blend, photo_hair, rgb, M, toward, P, meta)

    if geom is None:
        fpk_path.write_bytes(fpk.replace(raw, {'hair_high.fmdl': bytes(hair_m.data)}))
        return 1  # Pure buzz cut succeeded cleanly

    pos, nrm, tan, uv, tris, cols = geom
    # Gentle Stage-2 post-mesh bidirectional silhouette alignment (protect sculpted bun, curly coils, long waves & dreads!)
    if (not is_dreads) and (not is_buzz):
        if has_bun:
            # Never stretch/flatten the sculpted occipital bun or unified ponytail; gently align front/top only!
            sw_soft = np.where(pos[:, 2] > head_c[2] - 0.015, 0.22, 0.0).astype(np.float32)
        elif is_long_layered:
            # Gentle alignment on crown/upper body while preserving smooth continuous back cascade & tips!
            sw_soft = np.where(pos[:, 1] > head_c[1] - 0.04, 0.32, 0.14).astype(np.float32)
        elif is_curly:
            # Preserve bouncy 3D afro ringlet volume & coils (never squash afro silhouette flat!)
            sw_soft = np.full(len(pos), 0.35 if is_fade_eff else 0.28, np.float32)
        else:
            sw_soft = np.full(len(pos), 0.50, np.float32)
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
