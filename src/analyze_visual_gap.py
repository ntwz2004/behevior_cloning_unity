"""
A3: Visual Domain Gap Analysis (Feature PCA + 2D t-SNE + RBF-Kernel MMD + Grad-CAM).
Pure NumPy + PyTorch + OpenCV + Matplotlib (no scipy or sklearn required).

Supports:
  - BC / DAgger (.pth NvidiaCNN): extracts FC2 (50-dim) features & Grad-CAM from last Conv2d
  - RL PPO (.zip SB3 CnnPolicy):  extracts features_extractor vector & Grad-CAM from last Conv2d

Example:
  python src/analyze_visual_gap.py --type bc --model models/bc/bc_nodr_s42/bc_nodr_s42_best.pth ^
      --sim-dir datasets/forward_normal --real-dir datasets/real_forward_normal --max-images 250
"""

import argparse
import csv
from datetime import datetime
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

PROJECT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
OBS_WIDTH = 120
OBS_HEIGHT = 100
LABEL_TO_IDX = {"forward": 0, "left": 1, "right": 2}
IDX_TO_LABEL = {0: "F", 1: "L", 2: "R"}


def prepare_bgr(img_bgr):
    h, w = img_bgr.shape[:2]
    if (h, w) != (OBS_HEIGHT, OBS_WIDTH):
        target_ratio = OBS_WIDTH / OBS_HEIGHT
        if w / h > target_ratio:
            new_w = int(round(h * target_ratio))
            left = (w - new_w) // 2
            img_bgr = img_bgr[:, left:left + new_w]
        elif w / h < target_ratio:
            new_h = int(round(w / target_ratio))
            top = (h - new_h) // 2
            img_bgr = img_bgr[top:top + new_h, :]
        img_bgr = cv2.resize(img_bgr, (OBS_WIDTH, OBS_HEIGHT), interpolation=cv2.INTER_AREA)
    return img_bgr


def parse_label(filename):
    prefix = filename.lower().split("_", 1)[0]
    return LABEL_TO_IDX.get(prefix, -1)


def sample_images(folder, max_images=250, seed=42):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Directory not found: {folder}")
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not files:
        raise ValueError(f"No images found in {folder}")
    rng = np.random.default_rng(seed)
    if len(files) > max_images:
        idx = sorted(rng.choice(len(files), size=max_images, replace=False).tolist())
        files = [files[i] for i in idx]

    imgs, labels, names = [], [], []
    for fname in files:
        img = cv2.imread(os.path.join(folder, fname))
        if img is None:
            continue
        imgs.append(prepare_bgr(img))
        labels.append(parse_label(fname))
        names.append(fname)
    return imgs, np.array(labels, dtype=np.int64), names


# ----------------------------------------------------------------------
# Feature Extraction & Grad-CAM
# ----------------------------------------------------------------------
class FeatureAndGradCAM:
    def __init__(self, model_type, model_path):
        self.model_type = model_type
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._conv_act = None
        self._conv_grad = None

        if model_type in ("bc", "dagger"):
            from model import NvidiaCNN

            self.net = NvidiaCNN().to(self.device)
            self.net.load_state_dict(torch.load(model_path, map_location=self.device))
            self.net.eval()
            self.target_conv = self.net.conv_layers[8]  # Last Conv2d(64, 64, k=3)
            self.layer_name = "NvidiaCNN FC2 (50-dim)"
        else:
            from stable_baselines3 import PPO

            try:
                self.ppo = PPO.load(model_path, device=self.device)
            except Exception:
                self.ppo = PPO.load(
                    model_path,
                    device="cpu",
                    custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0},
                )
                self.device = torch.device("cpu")
            self.net = self.ppo.policy
            self.net.eval()
            convs = [m for m in self.net.features_extractor.modules() if isinstance(m, nn.Conv2d)]
            self.target_conv = convs[-1]
            self.layer_name = "PPO CnnPolicy features_extractor"

        self.target_conv.register_forward_hook(self._save_act)
        self.target_conv.register_full_backward_hook(self._save_grad)

    def _save_act(self, _module, _inp, out):
        self._conv_act = out

    def _save_grad(self, _module, _grad_in, grad_out):
        self._conv_grad = grad_out[0]

    def _to_tensor(self, img_bgr):
        if self.model_type in ("bc", "dagger"):
            arr = img_bgr.transpose((2, 0, 1)).astype(np.float32) / 255.0
        else:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            arr = rgb.transpose((2, 0, 1)).astype(np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).to(self.device)

    def extract_features_and_preds(self, imgs_bgr):
        feats, preds = [], []
        with torch.no_grad():
            for img in imgs_bgr:
                x = self._to_tensor(img)
                if self.model_type in ("bc", "dagger"):
                    h = self.net.conv_layers(x)
                    # Penultimate layer: Flatten -> Linear(2560,100) -> ReLU -> Dropout -> Linear(100,50) -> ReLU
                    penult = self.net.linear_layers[:-1](h)
                    logits = self.net.linear_layers[-1](penult)
                    feats.append(penult.squeeze(0).cpu().numpy())
                    preds.append(int(torch.argmax(logits, dim=1).item()))
                else:
                    feat = self.net.extract_features(x)
                    dist = self.net.get_distribution(x)
                    logits = dist.distribution.logits if hasattr(dist.distribution, "logits") else dist.distribution.mean
                    feats.append(feat.squeeze(0).cpu().numpy())
                    if logits.shape[-1] == 3:
                        preds.append(int(torch.argmax(logits, dim=1).item()))
                    else:
                        s = float(logits.reshape(-1)[0].item())
                        preds.append(1 if s < -0.33 else (2 if s > 0.33 else 0))
        return np.stack(feats, axis=0), np.array(preds, dtype=np.int64)

    def gradcam_overlay(self, img_bgr):
        self.net.zero_grad()
        x = self._to_tensor(img_bgr).requires_grad_(True)

        if self.model_type in ("bc", "dagger"):
            logits = self.net(x)
            pred_cls = int(torch.argmax(logits, dim=1).item())
            score = logits[0, pred_cls]
        else:
            dist = self.net.get_distribution(x)
            if hasattr(dist.distribution, "logits"):
                logits = dist.distribution.logits
                pred_cls = int(torch.argmax(logits, dim=1).item())
                score = logits[0, pred_cls]
            else:
                mean_act = dist.distribution.mean.reshape(-1)[0]
                s = float(mean_act.item())
                pred_cls = 1 if s < -0.33 else (2 if s > 0.33 else 0)
                score = mean_act.abs()

        score.backward()

        act = self._conv_act.detach()[0]    # (C, H, W)
        grad = self._conv_grad.detach()[0]  # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        cam_resized = cv2.resize(cam, (OBS_WIDTH, OBS_HEIGHT), interpolation=cv2.INTER_LINEAR)
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_bgr, 0.55, heatmap, 0.45, 0)
        return overlay, pred_cls


# ----------------------------------------------------------------------
# Pure-NumPy MMD, PCA & Exact 2D t-SNE
# ----------------------------------------------------------------------
def compute_rbf_mmd(X, Y):
    """Multi-bandwidth unbiased RBF-kernel MMD^2 and MMD."""
    # Standardize jointly for scale-invariant MMD
    Z = np.vstack([X, Y])
    mu = Z.mean(axis=0, keepdims=True)
    sd = Z.std(axis=0, keepdims=True) + 1e-6
    Xs = (X - mu) / sd
    Ys = (Y - mu) / sd

    def sq_dists(A, B):
        return np.maximum(0.0, np.sum(A ** 2, axis=1, keepdims=True) + np.sum(B ** 2, axis=1) - 2.0 * A @ B.T)

    d_xx = sq_dists(Xs, Xs)
    d_yy = sq_dists(Ys, Ys)
    d_xy = sq_dists(Xs, Ys)

    # Median heuristic bandwidths
    all_d = d_xy.ravel()
    med = float(np.median(all_d[all_d > 0])) if np.any(all_d > 0) else 1.0
    sigmas = [med * m for m in (0.25, 0.5, 1.0, 2.0, 4.0)]

    n, m = len(Xs), len(Ys)
    mmd2_total = 0.0
    for s2 in sigmas:
        k_xx = np.exp(-d_xx / (2.0 * s2))
        k_yy = np.exp(-d_yy / (2.0 * s2))
        k_xy = np.exp(-d_xy / (2.0 * s2))
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        mmd2 = (k_xx.sum() / max(1, n * (n - 1))) + (k_yy.sum() / max(1, m * (m - 1))) - 2.0 * k_xy.mean()
        mmd2_total += mmd2
    mmd2_avg = max(0.0, mmd2_total / len(sigmas))
    return float(mmd2_avg), float(np.sqrt(mmd2_avg))


def compute_pca_2d(Z):
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(Zc, full_matrices=False)
    proj = Zc @ vt[:2].T
    var_exp = (s[:2] ** 2) / (np.sum(s ** 2) + 1e-12)
    return proj, var_exp


def compute_tsne_2d(Z, perplexity=30.0, n_iter=250, lr=150.0, seed=42):
    """Lightweight pure-NumPy 2D t-SNE (fast for N <= 600)."""
    rng = np.random.default_rng(seed)
    n = Z.shape[0]
    # Pre-reduce via PCA to <= 30 dims for speed and numerical stability
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Zc, full_matrices=False)
    X = Zc @ vt[: min(30, Z.shape[1])].T

    sum_x = np.sum(X ** 2, axis=1)
    D = np.maximum(0.0, sum_x[:, None] + sum_x[None, :] - 2.0 * X @ X.T)

    # Binary search for Gaussian precisions matching target perplexity
    P = np.zeros((n, n), dtype=np.float64)
    target_h = np.log(min(perplexity, max(5.0, (n - 1) / 3.0)))
    for i in range(n):
        lo, hi, beta = -np.inf, np.inf, 1.0
        di = np.delete(D[i], i)
        for _ in range(40):
            p = np.exp(-di * beta)
            s_p = np.sum(p) + 1e-12
            h = np.log(s_p) + beta * np.sum(di * p) / s_p
            diff = h - target_h
            if abs(diff) < 1e-4:
                break
            if diff > 0:
                lo = beta
                beta = beta * 2.0 if np.isinf(hi) else 0.5 * (beta + hi)
            else:
                hi = beta
                beta = beta * 0.5 if np.isinf(lo) else 0.5 * (beta + lo)
        p = np.exp(-di * beta)
        p /= np.sum(p) + 1e-12
        P[i, np.arange(n) != i] = p

    P = (P + P.T) / (2.0 * n)
    P = np.maximum(P, 1e-12)

    Y = rng.normal(0.0, 1e-4, size=(n, 2))
    dY = np.zeros_like(Y)
    iY = np.zeros_like(Y)

    for it in range(n_iter):
        sum_y = np.sum(Y ** 2, axis=1)
        num = 1.0 / (1.0 + np.maximum(0.0, sum_y[:, None] + sum_y[None, :] - 2.0 * Y @ Y.T))
        np.fill_diagonal(num, 0.0)
        Q = np.maximum(num / (np.sum(num) + 1e-12), 1e-12)

        exag = 4.0 if it < 60 else 1.0
        PQ = (exag * P - Q) * num
        for i in range(n):
            dY[i] = 4.0 * np.sum(PQ[:, i:i + 1] * (Y[i] - Y), axis=0)

        mom = 0.5 if it < 60 else 0.8
        iY = mom * iY - lr * dY
        Y = Y + iY
        Y -= Y.mean(axis=0, keepdims=True)
    return Y


def parse_args():
    parser = argparse.ArgumentParser(description="A3: Feature t-SNE/PCA, MMD, and Grad-CAM visual gap analysis.")
    parser.add_argument("--type", required=True, choices=("bc", "dagger", "rl"))
    parser.add_argument("--model", required=True, help="Path ของไฟล์โมเดล (.pth หรือ .zip)")
    parser.add_argument("--sim-dir", required=True, help="โฟลเดอร์ภาพจาก Unity")
    parser.add_argument("--real-dir", required=True, help="โฟลเดอร์ภาพจากรถจริง")
    parser.add_argument("--max-images", type=int, default=200, help="จำนวนภาพสูงสุดต่อโดเมน (default: 200)")
    parser.add_argument("--num-gradcam", type=int, default=12, help="จำนวนภาพจริงสำหรับสร้าง Grad-CAM grid (default: 12)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="", help="ชื่อโฟลเดอร์ผลลัพธ์")
    return parser.parse_args()


def main():
    args = parse_args()
    resolve = lambda p: p if os.path.isabs(p) or os.path.exists(p) else os.path.join(PROJECT_DIR, p)
    model_path = resolve(args.model)
    sim_dir = resolve(args.sim_dir)
    real_dir = resolve(args.real_dir)

    sim_imgs, sim_lbls, _ = sample_images(sim_dir, max_images=args.max_images, seed=args.seed)
    real_imgs, real_lbls, real_names = sample_images(real_dir, max_images=args.max_images, seed=args.seed)

    analyzer = FeatureAndGradCAM(args.type, model_path)
    print(f"[A3] Extracting features ({analyzer.layer_name}): Unity={len(sim_imgs)}, Real={len(real_imgs)}")
    sim_feats, _ = analyzer.extract_features_and_preds(sim_imgs)
    real_feats, real_preds = analyzer.extract_features_and_preds(real_imgs)

    mmd2, mmd = compute_rbf_mmd(sim_feats, real_feats)
    print(f"[A3] Multi-RBF MMD^2 = {mmd2:.5f} | MMD = {mmd:.5f}")

    all_feats = np.vstack([sim_feats, real_feats])
    n_sim = len(sim_feats)
    pca_2d, var_exp = compute_pca_2d(all_feats)
    print("[A3] Computing 2D t-SNE...")
    tsne_2d = compute_tsne_2d(all_feats, seed=args.seed)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.run_name or os.path.splitext(os.path.basename(model_path))[0]
    out_dir = os.path.join(PROJECT_DIR, "logs", "eval_a3", f"{tag}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Save PCA + t-SNE side-by-side figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    for ax, emb, title in [
        (axes[0], pca_2d, f"PCA (Var: {var_exp[0]*100:.1f}% + {var_exp[1]*100:.1f}%)"),
        (axes[1], tsne_2d, f"t-SNE (MMD = {mmd:.4f})"),
    ]:
        ax.scatter(emb[:n_sim, 0], emb[:n_sim, 1], c="#2563eb", alpha=0.55, s=18, label=f"Unity (N={n_sim})")
        ax.scatter(emb[n_sim:, 0], emb[n_sim:, 1], c="#dc2626", alpha=0.60, s=18, marker="^", label=f"Real (N={len(real_feats)})")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=True)
    fig.suptitle(f"A3 Visual Feature Gap: {tag} ({analyzer.layer_name})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plot_path = os.path.join(out_dir, "feature_gap_pca_tsne.png")
    fig.savefig(plot_path)
    plt.close(fig)

    # 2. Generate Grad-CAM grid (prioritize misclassified real frames to inspect failure visual cues!)
    wrong_idx = [i for i in range(len(real_imgs)) if real_lbls[i] >= 0 and real_preds[i] != real_lbls[i]]
    right_idx = [i for i in range(len(real_imgs)) if i not in set(wrong_idx)]
    chosen = (wrong_idx + right_idx)[: args.num_gradcam]

    cols = 4
    rows_grid = int(np.ceil(len(chosen) / cols))
    fig_g, axes_g = plt.subplots(rows_grid, cols, figsize=(cols * 3.1, rows_grid * 2.7), dpi=150)
    axes_flat = np.atleast_1d(axes_g).ravel()
    for ax_i, ax in enumerate(axes_flat):
        ax.axis("off")
        if ax_i >= len(chosen):
            continue
        idx = chosen[ax_i]
        overlay_bgr, pred_c = analyzer.gradcam_overlay(real_imgs[idx])
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        true_str = IDX_TO_LABEL.get(int(real_lbls[idx]), "?")
        pred_str = IDX_TO_LABEL.get(int(pred_c), "?")
        status_color = "#dc2626" if (real_lbls[idx] >= 0 and pred_c != real_lbls[idx]) else "#16a34a"
        ax.imshow(overlay_rgb)
        ax.set_title(f"True:{true_str} | Pred:{pred_str}\n{real_names[idx][:22]}", fontsize=8.5, color=status_color)

    fig_g.suptitle(f"A3 Grad-CAM on Real Images ({tag}) — Red title = Misclassified", fontsize=11, fontweight="bold")
    fig_g.tight_layout()
    gradcam_path = os.path.join(out_dir, "gradcam_real_grid.png")
    fig_g.savefig(gradcam_path)
    plt.close(fig_g)

    # 3. Save summary CSV
    csv_path = os.path.join(out_dir, "a3_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Type", "Layer", "N_Unity", "N_Real", "MMD2", "MMD", "PCA_Var1", "PCA_Var2", "Plot", "GradCAM"])
        w.writerow([
            os.path.basename(model_path), args.type, analyzer.layer_name,
            n_sim, len(real_feats), f"{mmd2:.6f}", f"{mmd:.6f}",
            f"{var_exp[0]:.4f}", f"{var_exp[1]:.4f}", plot_path, gradcam_path,
        ])

    print(f"[A3] Saved PCA/t-SNE plot: {plot_path}")
    print(f"[A3] Saved Grad-CAM grid:  {gradcam_path}")
    print(f"[A3] Saved summary CSV:    {csv_path}")


if __name__ == "__main__":
    main()
