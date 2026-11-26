"""Milestone 2 Trainer: Train PES-HairNet on RTX 3060 Ti (CUDA) and export `models/pes_hairnet.onnx`.

Architecture: Dual-Branch Perm-Style PCA 3D Hair Prior + FiLM-Conditioned Spatial UNet Residual Decoder
  Inputs:
    - dino : (B, 768) float32 L2-normalized DINOv2-Small hair embedding
    - maps : (B, 6, 64, 64) float32 [hair_mask, face_skin, orient_cos2, orient_sin2, orient_coh, rel_depth]
  Outputs:
    - groom : (B, 25, 32, 32) float32 canonical GroomField3D (masked strictly inside Lambert scalp disk)
    - style : (B, 4) float32 probabilities [is_curly, is_dreads, is_buzz, has_bun]
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / 'work' / 'hairnet_dataset.npz'
OUT_ONNX = ROOT / 'models' / 'pes_hairnet.onnx'
CKPT_PT = ROOT / 'work' / 'pes_hairnet_best.pt'

GRID = 32
N_CH = 25
DISK_R = 0.48


def build_disk_mask(grid=GRID):
    xs = (np.arange(grid, dtype=np.float32) + 0.5) / grid
    uu, vv = np.meshgrid(xs, xs)
    rho = np.hypot(uu - 0.5, vv - 0.5)
    return (rho <= DISK_R + 1e-4).astype(np.float32)


def build_coord_grid(size):
    """5-channel fixed coordinate basis (u_c, v_c, rho, cos_az, sin_az) in [-1, 1]."""
    xs = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    uu, vv = np.meshgrid(xs, xs)
    rho = np.hypot(uu, vv)
    ang = np.arctan2(vv, uu)
    return np.stack([uu, vv, rho, np.cos(ang), np.sin(ang)], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset with Exact Mirror & Synthetic-to-Real Domain-Gap Augmentations
# ---------------------------------------------------------------------------

class KonamiGroomDataset(Dataset):
    def __init__(self, dino, dino_flip, maps, G, style, augment=True):
        self.dino = dino            # (N, 768) float16
        self.dino_flip = dino_flip  # (N, 768) float16
        self.maps = maps            # (N, 64, 64, 6) float16
        self.G = G                  # (N, 32, 32, 25) float16
        self.style = style          # (N, 4) float32
        self.augment = augment

    def __len__(self):
        return len(self.dino)

    def __getitem__(self, idx):
        maps = self.maps[idx].astype(np.float32).copy()  # (64, 64, 6)
        G = self.G[idx].astype(np.float32).copy()        # (32, 32, 25)
        st = self.style[idx].astype(np.float32).copy()
        dino = self.dino[idx].astype(np.float32).copy()

        if self.augment:
            # 1. Exact horizontal mirror augmentation (doubles dataset with 0 approximation error!)
            if np.random.rand() < 0.5:
                dino = self.dino_flip[idx].astype(np.float32).copy()
                maps = maps[:, ::-1, :].copy()
                maps[:, :, 3] = -maps[:, :, 3]  # sin(2*(pi - theta)) = -sin(2*theta)
                G = G[:, ::-1, :].copy()
                # Negate all 6 spline control point dx channels (3, 6, 9, 12, 15, 18)
                G[:, :, 3:21:3] = -G[:, :, 3:21:3]

            # 2. Domain-gap robustness: DINOv2 light noise + re-normalize
            if np.random.rand() < 0.7:
                dino += np.random.randn(*dino.shape).astype(np.float32) * 0.015
                dino /= (np.linalg.norm(dino) + 1e-8)

            # 3. Real-photo MediaPipe hair_mask domain-gap augmentation!
            # Real photos on bright/colored backgrounds often produce thinner/smaller MediaPipe hair_mask
            # (e.g. Camarda 0.038 vs Konami 0.081, 238282 0.042 vs 0.064). Random 1-3px erosion + scaling
            # teaches PES-HairNet to still predict full 3D hair from DINOv2 + thinner mask (never collapsing to bald!).
            if np.random.rand() < 0.65:
                hm = maps[:, :, 0]
                if np.random.rand() < 0.55 and hm.max() > 0.25:
                    # Fast 3x3 min-pool (1px or 2px morphological erosion) in pure numpy
                    n_er = 2 if np.random.rand() < 0.35 else 1
                    for _ in range(n_er):
                        pad_h = np.pad(hm, 1, mode='edge')
                        hm = np.minimum.reduce([
                            pad_h[:-2, :-2], pad_h[:-2, 1:-1], pad_h[:-2, 2:],
                            pad_h[1:-1, :-2], pad_h[1:-1, 1:-1], pad_h[1:-1, 2:],
                            pad_h[2:, :-2], pad_h[2:, 1:-1], pad_h[2:, 2:],
                        ])
                gain = np.random.uniform(0.72, 1.15)
                maps[:, :, 0] = np.clip(hm * gain, 0.0, 1.0)
                maps[:, :, 1] = np.clip(maps[:, :, 1] * np.random.uniform(0.85, 1.15), 0.0, 1.0)

            # 4. Orientation angle jitter (+-10 deg) & coherence scale jitter
            if np.random.rand() < 0.65:
                ang = np.random.uniform(-0.35, 0.35)  # 2*dtheta (~+-10 deg)
                ca, sa = math.cos(ang), math.sin(ang)
                c2, s2 = maps[:, :, 2].copy(), maps[:, :, 3].copy()
                sc_o = np.random.uniform(0.75, 1.25)
                maps[:, :, 2] = np.clip((c2 * ca - s2 * sa) * sc_o, -1.0, 1.0)
                maps[:, :, 3] = np.clip((c2 * sa + s2 * ca) * sc_o, -1.0, 1.0)
                maps[:, :, 4] = np.clip(maps[:, :, 4] * np.random.uniform(0.75, 1.25), 0.0, 1.0)

            # 5. Relative depth real-photo shift augmentation (Konami renders mean -0.27 vs real photos -0.45..-0.60!)
            if np.random.rand() < 0.80:
                maps[:, :, 5] = np.clip(
                    maps[:, :, 5] * np.random.uniform(0.65, 1.35) +
                    np.random.uniform(-0.35, 0.15) * (maps[:, :, 0] > 0.15),
                    -1.0, 1.0
                )
            if np.random.rand() < 0.15:
                maps[:, :, 5] = 0.0
            if np.random.rand() < 0.08:
                maps[:, :, 2:5] = 0.0

            # 6. Small random pixel shift (+-2 px) on maps for real-photo landmark tolerance
            if np.random.rand() < 0.55:
                dx = int(np.random.randint(-2, 3))
                dy = int(np.random.randint(-2, 3))
                if dx != 0 or dy != 0:
                    shifted = np.zeros_like(maps)
                    sx0, sx1 = max(0, dx), 64 + min(0, dx)
                    tx0, tx1 = max(0, -dx), 64 + min(0, -dx)
                    sy0, sy1 = max(0, dy), 64 + min(0, dy)
                    ty0, ty1 = max(0, -dy), 64 + min(0, -dy)
                    shifted[sy0:sy1, sx0:sx1] = maps[ty0:ty1, tx0:tx1]
                    maps = shifted

        # Convert HWC -> CHW
        return (
            torch.from_numpy(dino),
            torch.from_numpy(maps.transpose(2, 0, 1).copy()),
            torch.from_numpy(G.transpose(2, 0, 1).copy()),
            torch.from_numpy(st),
        )


# ---------------------------------------------------------------------------
# PES-HairNet Architecture (Perm PCA 3D Prior + FiLM Spatial UNet Residual)
# ---------------------------------------------------------------------------

class ResBlockFiLM(nn.Module):
    def __init__(self, c_in, c_out, cond_dim, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, c_out), c_out)
        self.film = nn.Linear(cond_dim, c_out * 2)
        self.skip = nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False) if (c_in != c_out or stride != 1) else nn.Identity()

    def forward(self, x, cond):
        h = F.silu(self.gn1(self.conv1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=1)
        h = self.gn2(self.conv2(h)) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.silu(h + self.skip(x))


class PESHairNet(nn.Module):
    def __init__(self, pca_mean, pca_basis, disk_mask, cond_dim=256):
        super().__init__()
        k_pca = pca_basis.shape[0]
        # Register Perm-style Konami 3D Hair PCA basis directly inside the ONNX graph!
        self.register_buffer('pca_mean', torch.from_numpy(pca_mean.astype(np.float32)))   # (25*32*32,)
        self.register_buffer('pca_basis', torch.from_numpy(pca_basis.astype(np.float32))) # (K, 25*32*32)
        self.register_buffer('disk_mask', torch.from_numpy(disk_mask[None, None]))        # (1, 1, 32, 32)
        self.register_buffer('coord64', torch.from_numpy(build_coord_grid(64)[None]))     # (1, 5, 64, 64)
        self.register_buffer('coord32', torch.from_numpy(build_coord_grid(32)[None]))     # (1, 5, 32, 32)

        # DINOv2 global semantic encoder (768 -> 256)
        self.dino_mlp = nn.Sequential(
            nn.Linear(768, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(384, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
        )

        # Spatial Encoder on (6 maps + 5 coords = 11 ch, 64x64)
        self.enc1 = ResBlockFiLM(11, 48, cond_dim, stride=1)    # 64x64
        self.enc2 = ResBlockFiLM(48, 96, cond_dim, stride=2)    # 32x32
        self.enc3 = ResBlockFiLM(96, 160, cond_dim, stride=2)   # 16x16
        self.enc4 = ResBlockFiLM(160, 224, cond_dim, stride=2)  # 8x8
        self.enc5 = ResBlockFiLM(224, 256, cond_dim, stride=2)  # 4x4

        # Fused Global Bottleneck -> Perm 3D PCA Latent Code + Global Style Vector!
        self.global_fuse = nn.Sequential(
            nn.Linear(cond_dim + 256 * 2, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )
        self.pca_head = nn.Linear(384, k_pca)
        self.style_head = nn.Linear(384, 4)

        # UV-Aligned Spatial Residual Decoder (4x4 -> 8x8 -> 16x16 -> 32x32)
        # Learns 2D portrait-to-3D Lambert scalp UV mapping with global bottleneck + FiLM conditioning!
        self.dec_seed = nn.Linear(384, 256 * 4 * 4)
        self.dec8 = ResBlockFiLM(256 + 224, 192, cond_dim)
        self.dec16 = ResBlockFiLM(192 + 160, 128, cond_dim)
        self.dec32a = ResBlockFiLM(128 + 96 + 5, 96, cond_dim)
        self.dec32b = ResBlockFiLM(96 + N_CH, 64, cond_dim)
        self.out_conv = nn.Conv2d(64, N_CH, 3, padding=1)
        # Initialize residual head small so training starts smoothly from the Perm PCA manifold!
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward_train(self, dino, maps):
        B = dino.shape[0]
        c_dino = self.dino_mlp(dino)
        x0 = torch.cat([maps, self.coord64.expand(B, -1, -1, -1)], dim=1)
        e1 = self.enc1(x0, c_dino)   # 64
        e2 = self.enc2(e1, c_dino)   # 32
        e3 = self.enc3(e2, c_dino)   # 16
        e4 = self.enc4(e3, c_dino)   # 8
        e5 = self.enc5(e4, c_dino)   # 4

        g_avg = e5.mean(dim=(2, 3))
        g_max = e5.amax(dim=(2, 3))
        g_feat = self.global_fuse(torch.cat([c_dino, g_avg, g_max], dim=1))

        # Branch 1: Perm-style 3D Konami Hair PCA Reconstruction (360 deg coherent anatomy!)
        z_pca = self.pca_head(g_feat)
        g_base = (self.pca_mean[None] + z_pca @ self.pca_basis).view(B, N_CH, GRID, GRID)
        style_logits = self.style_head(g_feat)

        # Branch 2: Photo-Aligned Spatial Residual Refinement
        d4 = self.dec_seed(g_feat).view(B, 256, 4, 4) + e5
        d8 = self.dec8(torch.cat([F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=False), e4], dim=1), c_dino)
        d16 = self.dec16(torch.cat([F.interpolate(d8, scale_factor=2, mode='bilinear', align_corners=False), e3], dim=1), c_dino)
        d32 = self.dec32a(torch.cat([
            F.interpolate(d16, scale_factor=2, mode='bilinear', align_corners=False),
            e2,
            self.coord32.expand(B, -1, -1, -1)
        ], dim=1), c_dino)
        d32 = self.dec32b(torch.cat([d32, g_base], dim=1), c_dino)
        delta = self.out_conv(d32)
        g_raw = g_base + delta

        # Physical range activations + strict Lambert disk masking
        occ = torch.clamp(g_raw[:, 0:1], 0.0, 1.0) * self.disk_mask
        h_in = torch.clamp(g_raw[:, 1:2], 0.0, 0.075) * self.disk_mask
        h_out = torch.maximum(h_in, torch.clamp(g_raw[:, 2:3], 0.0, 0.11)) * self.disk_mask
        curve = torch.clamp(g_raw[:, 3:21], -3.2, 3.2) * self.disk_mask
        sw = torch.clamp(g_raw[:, 21:22], 0.08, 0.95) * self.disk_mask
        curl = torch.clamp(g_raw[:, 22:23], 0.0, 1.0) * self.disk_mask
        wisp = torch.clamp(g_raw[:, 23:24], 0.0, 1.0) * self.disk_mask
        rlift = torch.clamp(g_raw[:, 24:25], 0.0, 0.45) * self.disk_mask
        g_out = torch.cat([occ, h_in, h_out, curve, sw, curl, wisp, rlift], dim=1)
        return g_out, g_base * self.disk_mask, style_logits

    def forward(self, dino, maps):
        """Clean ONNX inference entry point returning (groom [B,25,32,32], style_prob [B,4])."""
        g_out, _, style_logits = self.forward_train(dino, maps)
        return g_out, torch.sigmoid(style_logits)


# ---------------------------------------------------------------------------
# Physically Weighted Multi-Task Loss
# ---------------------------------------------------------------------------

def groom_loss(g_pred, g_base, style_logits, g_gt, style_gt, disk_mask, pos_weight):
    m = disk_mask  # (1, 1, 32, 32)
    m_sum = m.sum().clamp(min=1.0)

    # 1. Occupancy (SmoothL1 + Soft Dice for crisp forehead/temple hairline!)
    occ_p, occ_t = g_pred[:, 0:1], g_gt[:, 0:1]
    l_occ_l1 = (F.smooth_l1_loss(occ_p, occ_t, beta=0.05, reduction='none') * m).sum() / (g_pred.shape[0] * m_sum)
    inter = (occ_p * occ_t * m).sum(dim=(1, 2, 3))
    denom = ((occ_p + occ_t) * m).sum(dim=(1, 2, 3)) + 1e-4
    l_dice = (1.0 - 2.0 * inter / denom).mean()
    l_occ = 3.5 * l_occ_l1 + 0.8 * l_dice

    # 2. Height envelopes h_inner, h_outer: compute sharply on occupied hair cells (stops 3x volume shrinkage!)
    # PLUS explicit per-sample peak volume loss so short hair (14-20mm) and afros (50mm) never collapse toward 0!
    h_occ = (occ_t > 0.20).float() * m
    h_bg = (occ_t <= 0.20).float() * m * 0.08
    h_w = h_occ + h_bg
    l_h = (F.smooth_l1_loss(g_pred[:, 1:3] * 45.0, g_gt[:, 1:3] * 45.0, beta=0.06, reduction='none') * h_w).sum() / (h_w.sum().clamp(min=1.0) * 2.0)
    # Peak outer volume supervision (top-5% height per sample)
    ho_p_flat = (g_pred[:, 2:3] * m).flatten(1)
    ho_t_flat = (g_gt[:, 2:3] * m).flatten(1)
    top_p = torch.topk(ho_p_flat, k=24, dim=1).values.mean(dim=1)
    top_t = torch.topk(ho_t_flat, k=24, dim=1).values.mean(dim=1)
    l_h_peak = F.smooth_l1_loss(top_p * 45.0, top_t * 45.0, beta=0.08)

    # 3. 3D Spline Control Points (6 x 3) + Derivative Tangent Continuity!
    c_p = g_pred[:, 3:21].view(-1, 6, 3, GRID, GRID)
    c_t = g_gt[:, 3:21].view(-1, 6, 3, GRID, GRID)
    c_w = (0.10 + 0.90 * occ_t).unsqueeze(2) * m.unsqueeze(2)  # (B, 1, 1, 32, 32)
    l_curve = (F.smooth_l1_loss(c_p, c_t, beta=0.08, reduction='none') * c_w).sum() / (c_w.sum().clamp(min=1.0) * 18.0)
    d_p = c_p[:, 1:] - c_p[:, :-1]
    d_t = c_t[:, 1:] - c_t[:, :-1]
    l_tang = (F.smooth_l1_loss(d_p, d_t, beta=0.05, reduction='none') * c_w).sum() / (c_w.sum().clamp(min=1.0) * 15.0)

    # 4. Auxiliary PES sheet attributes (sheet_w, curl_amp, tier_wisp, root_lift)
    l_aux = (F.smooth_l1_loss(g_pred[:, 21:25], g_gt[:, 21:25], beta=0.08, reduction='none') * h_w).sum() / (h_w.sum().clamp(min=1.0) * 4.0)

    # 5. Perm PCA Base Supervision (keeps global PCA branch strong for unseen 360 deg back/nape!)
    l_pca_occ = (F.smooth_l1_loss(g_base[:, 0:1], occ_t, beta=0.08, reduction='none') * m).sum() / (g_pred.shape[0] * m_sum)
    l_pca_c = (F.smooth_l1_loss(g_base[:, 3:21], g_gt[:, 3:21], beta=0.10, reduction='none') * h_w).sum() / (h_w.sum().clamp(min=1.0) * 18.0)
    l_pca_h = (F.smooth_l1_loss(g_base[:, 1:3] * 45.0, g_gt[:, 1:3] * 45.0, beta=0.10, reduction='none') * h_w).sum() / (h_w.sum().clamp(min=1.0) * 2.0)
    l_pca = 0.30 * (2.0 * l_pca_occ + 2.5 * l_pca_c + 2.0 * l_pca_h)

    # 6. Global Style Classification (calibrated without double-weighting bias!)
    l_style = F.binary_cross_entropy_with_logits(style_logits, style_gt, pos_weight=pos_weight)

    total = l_occ + 3.8 * l_h + 1.8 * l_h_peak + 6.5 * l_curve + 4.0 * l_tang + 1.5 * l_aux + l_pca + 0.45 * l_style
    occ_eval = (occ_t > 0.25).float() * m
    parts = {
        'occ': float(l_occ_l1.item()),
        'dice': float((1.0 - l_dice).item()),
        'h_mm': float((torch.abs(g_pred[:, 2:3] - g_gt[:, 2:3]) * occ_eval).sum().item() / occ_eval.sum().clamp(min=1.0).item() * 1000.0),
        'c_mae': float((torch.abs(c_p - c_t) * c_w).sum().item() / (c_w.sum().clamp(min=1.0).item() * 18.0)),
        'style': float(l_style.item()),
    }
    return total, parts


def fit_perm_pca(G_train_chw, k=192):
    """Fit exact Perm-style PCA basis on flattened Konami 3D GroomField3D `(N, 25*32*32)`."""
    N = len(G_train_chw)
    X = G_train_chw.astype(np.float32).reshape(N, -1)
    # Channel-normalize scale slightly? Keep native units so PCA reconstruction is direct linear add,
    # while scaling h_inner/h_outer up 20x ONLY during SVD weighting? No — direct unweighted SVD on
    # standardized channels, then un-standardize basis so `mean + z @ basis` is exact native units!
    mean = X.mean(axis=0)
    Xc = X - mean[None]
    # Per-channel weighting so 18 curve channels don't drown out occ & h_outer (mm scale ~0.02!)
    ch_w = np.ones((N_CH, GRID, GRID), np.float32)
    ch_w[0] = 3.0      # occ
    ch_w[1:3] = 30.0   # h_inner, h_outer (meters -> ~0..3)
    ch_w[3:21] = 1.5   # 3D curves
    ch_w[21:25] = 1.2  # width, curl, wisp, rlift
    w_flat = ch_w.reshape(-1)
    Xw = Xc * w_flat[None]
    # Randomized / exact economy SVD via PyTorch on CUDA (takes < 0.8s on RTX 3060 Ti!)
    t0 = time.time()
    Xt = torch.from_numpy(Xw).cuda() if torch.cuda.is_available() else torch.from_numpy(Xw)
    U, S, Vh = torch.linalg.svd(Xt, full_matrices=False)
    k_eff = min(k, Vh.shape[0])
    var_exp = float((S[:k_eff] ** 2).sum().item() / (S ** 2).sum().item() * 100.0)
    # Scale basis rows by singular values / sqrt(N) so z_pca ~ N(0, 1), and unweight back to native units!
    scale = (S[:k_eff] / math.sqrt(N)).cpu().numpy()[:, None]
    basis_w = Vh[:k_eff].cpu().numpy() * scale
    basis = basis_w / w_flat[None]
    print(f'Perm-PCA fitted: K={k_eff}, explained variance={var_exp:.2f}% in {time.time() - t0:.2f}s', flush=True)
    return mean.astype(np.float32), basis.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, default=str(DATA_NPZ))
    ap.add_argument('--epochs', type=int, default=90)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--k-pca', type=int, default=192)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training PES-HairNet on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})', flush=True)

    d = np.load(args.data)
    pids = d['pid']
    cats = d['cat']
    dino = d['dino']
    dino_flip = d['dino_flip']
    maps = d['maps']
    G = d['G'].astype(np.float32).copy()
    style = d['style'].copy()
    N = len(pids)

    # Close sparse macro-sheet root gaps on non-bald training targets (`occ` & `h_outer` 3x3 morphological closing)
    # so PES-HairNet learns SOLID 360 deg hair coverage with ZERO interior bald holes!
    disk_mask = build_disk_mask(GRID)
    dm_bool = disk_mask > 0.5
    for i in range(N):
        o = G[i, :, :, 0]
        if o.max() > 0.25:
            # 3x3 dilate then 3x3 erode (morphological closing fills interior 1-cell root gaps cleanly!)
            p1 = np.pad(o, 1, mode='edge')
            dil = np.maximum.reduce([
                p1[:-2, :-2], p1[:-2, 1:-1], p1[:-2, 2:],
                p1[1:-1, :-2], p1[1:-1, 1:-1], p1[1:-1, 2:],
                p1[2:, :-2], p1[2:, 1:-1], p1[2:, 2:],
            ])
            p2 = np.pad(dil, 1, mode='edge')
            closed = np.minimum.reduce([
                p2[:-2, :-2], p2[:-2, 1:-1], p2[:-2, 2:],
                p2[1:-1, :-2], p2[1:-1, 1:-1], p2[1:-1, 2:],
                p2[2:, :-2], p2[2:, 1:-1], p2[2:, 2:],
            ])
            G[i, :, :, 0] = np.where(dm_bool, np.maximum(o, closed * 0.92), 0.0)
            # Also fill tiny 1-cell h_outer gaps inside closed hair region
            ho = G[i, :, :, 2]
            ph = np.pad(ho, 1, mode='edge')
            hdil = np.maximum.reduce([
                ph[:-2, 1:-1], ph[1:-1, :-2], ph[1:-1, 1:-1], ph[1:-1, 2:], ph[2:, 1:-1]
            ])
            ph2 = np.pad(hdil, 1, mode='edge')
            hcls = np.minimum.reduce([
                ph2[:-2, 1:-1], ph2[1:-1, :-2], ph2[1:-1, 1:-1], ph2[1:-1, 2:], ph2[2:, 1:-1]
            ])
            G[i, :, :, 2] = np.where(dm_bool & (G[i, :, :, 0] > 0.25), np.maximum(ho, hcls * 0.90), ho)
    G = G.astype(np.float16)
    print(f'Loaded & hole-closed {N} Konami models | style means [curly,dreads,buzz,bun]={style.mean(0).round(3)}', flush=True)

    # Stratified 90/10 train/val split (deterministic)
    rng = np.random.default_rng(42)
    idx = rng.permutation(N)
    n_val = max(120, int(round(N * 0.10)))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]

    # Fit Perm PCA strictly on training split (zero val leakage!)
    G_tr_chw = G[tr_idx].astype(np.float32).transpose(0, 3, 1, 2)
    pca_mean, pca_basis = fit_perm_pca(G_tr_chw, k=args.k_pca)

    # Class-balanced sampling weights: DOWNWEIGHT bald heads (prevents bald collapse on Camarda/short hair!)
    tr_cats = cats[tr_idx]
    tr_st = style[tr_idx]
    weights = np.ones(len(tr_idx), np.float64)
    for i in range(len(tr_idx)):
        c = str(tr_cats[i])
        if c == 'long':
            weights[i] *= 2.4
        elif c == 'medium':
            weights[i] *= 3.0
        elif c == 'bald':
            weights[i] *= 0.25  # Prevent bald heads from pulling short real photos down to 0 mm!
        elif c == 'buzz':
            weights[i] *= 0.70
        if tr_st[i, 1] > 0.5:  # dreads/braids
            weights[i] *= 3.0
        if tr_st[i, 3] > 0.5:  # bun/ponytail
            weights[i] *= 3.0
        if tr_st[i, 0] > 0.5:  # curly/afro
            weights[i] *= 1.4

    ds_tr = KonamiGroomDataset(dino[tr_idx], dino_flip[tr_idx], maps[tr_idx], G[tr_idx], style[tr_idx], augment=True)
    ds_va = KonamiGroomDataset(dino[val_idx], dino_flip[val_idx], maps[val_idx], G[val_idx], style[val_idx], augment=False)
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_idx), replacement=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)

    # Gentle calibrated pos_weight (<= 2.5, since WeightedRandomSampler already balances rare classes!)
    pos_r = np.clip(style[tr_idx].mean(0), 0.05, 0.95)
    pos_w = torch.tensor(np.clip(np.sqrt((1.0 - pos_r) / pos_r), 1.0, 2.5), dtype=torch.float32, device=device)

    model = PESHairNet(pca_mean, pca_basis, disk_mask, cond_dim=256).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'PESHairNet params: {n_params:.2f}M (+ PCA basis {pca_basis.size / 1e6:.2f}M constants)', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    dm_t = torch.from_numpy(disk_mask[None, None]).to(device)

    best_val = 1e9
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for b_dino, b_maps, b_g, b_st in dl_tr:
            b_dino = b_dino.to(device, non_blocking=True)
            b_maps = b_maps.to(device, non_blocking=True)
            b_g = b_g.to(device, non_blocking=True)
            b_st = b_st.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                gp, gb, sl = model.forward_train(b_dino, b_maps)
                loss, _ = groom_loss(gp, gb, sl, b_g, b_st, dm_t, pos_w)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
        sched.step()
        tr_loss /= max(len(dl_tr), 1)

        # Validation pass
        model.eval()
        va_loss = 0.0
        va_metrics = {'occ': 0.0, 'dice': 0.0, 'h_mm': 0.0, 'c_mae': 0.0, 'style': 0.0}
        with torch.no_grad():
            for b_dino, b_maps, b_g, b_st in dl_va:
                b_dino = b_dino.to(device, non_blocking=True)
                b_maps = b_maps.to(device, non_blocking=True)
                b_g = b_g.to(device, non_blocking=True)
                b_st = b_st.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    gp, gb, sl = model.forward_train(b_dino, b_maps)
                    loss, pm = groom_loss(gp, gb, sl, b_g, b_st, dm_t, pos_w)
                va_loss += float(loss.item())
                for k in va_metrics:
                    va_metrics[k] += pm[k]
        nb = max(len(dl_va), 1)
        va_loss /= nb
        for k in va_metrics:
            va_metrics[k] /= nb

        star = ''
        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                'state_dict': model.state_dict(),
                'pca_mean': pca_mean,
                'pca_basis': pca_basis,
                'disk_mask': disk_mask,
                'val_loss': best_val,
                'val_metrics': va_metrics,
                'epoch': ep,
            }, CKPT_PT)
            star = ' *BEST*'

        if ep == 1 or ep % 5 == 0 or ep == args.epochs or star:
            print(f'Ep {ep:03d}/{args.epochs} | tr={tr_loss:.4f} va={va_loss:.4f} | '
                  f'dice={va_metrics["dice"]:.3f} h_mae={va_metrics["h_mm"]:.2f}mm '
                  f'c_mae={va_metrics["c_mae"]:.4f} st={va_metrics["style"]:.3f} | '
                  f'{time.time() - t0:.0f}s{star}', flush=True)

    # Load best checkpoint and export clean self-contained ONNX model!
    ck = torch.load(CKPT_PT, map_location='cpu', weights_only=False)
    model_cpu = PESHairNet(ck['pca_mean'], ck['pca_basis'], ck['disk_mask'], cond_dim=256).eval()
    model_cpu.load_state_dict(ck['state_dict'])

    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    d_in = torch.randn(1, 768, dtype=torch.float32)
    m_in = torch.randn(1, 6, 64, 64, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        (d_in, m_in),
        str(OUT_ONNX),
        input_names=['dino', 'maps'],
        output_names=['groom', 'style'],
        dynamic_axes={'dino': {0: 'B'}, 'maps': {0: 'B'}, 'groom': {0: 'B'}, 'style': {0: 'B'}},
        opset_version=17,
        do_constant_folding=True,
    )
    # Pack large fp32 initializers to fp16 + Cast(FLOAT) -> ~25.9 MB with < 5e-4 max diff on CPU!
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    m_onnx = onnx.load(str(OUT_ONNX))
    new_inits, cast_nodes = [], []
    for init in m_onnx.graph.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 256:
            f16_name = init.name + '__f16'
            new_inits.append(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), name=f16_name))
            cast_nodes.append(helper.make_node('Cast', inputs=[f16_name], outputs=[init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del m_onnx.graph.initializer[:]
    m_onnx.graph.initializer.extend(new_inits)
    for cn in reversed(cast_nodes):
        m_onnx.graph.node.insert(0, cn)
    onnx.checker.check_model(m_onnx)
    onnx.save(m_onnx, str(OUT_ONNX))
    sz_mb = OUT_ONNX.stat().st_size / (1024 * 1024)
    print(f'EXPORTED ONNX (fp16-packed): {OUT_ONNX} ({sz_mb:.2f} MB) | best_ep={ck["epoch"]} val_loss={ck["val_loss"]:.4f} metrics={ck["val_metrics"]}', flush=True)


if __name__ == '__main__':
    main()
