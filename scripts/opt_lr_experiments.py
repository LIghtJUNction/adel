"""Law 24 (`Adel-OptLR`) Empirical Verification Suite.

Runs 4 reproducible benchmarks verifying the theorems in `lean/Adel/OptimalPerParamLR.lean`:
  1. Ill-conditioned stochastic quadratic (kappa = 1e4, heterogeneous curvature & noise)
  2. Strongly coupled non-diagonal quadratic (naive 1/H_ii diverges vs Gershgorin & Hutchinson row-norm)
  3. Non-convex multi-scale MLP regression (layer-wise computed optimal LR spectrum)
  4. Real Chinese Gaokao LM (2L D=64, stage2_train_toks.npy) comparing SGD, AdamW, and zero-tuning Adel-OptLR
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adel.opt_lr import (
    AdelOptLR,
    AdelOptLRNumPy,
    compute_exact_optimal_lr,
    gershgorin_curvature,
    hutchinson_rownorm_curvature,
    rayleigh_coupled_step,
)


def exp1_multiscale_stochastic_quadratic():
    print("=" * 80)
    print("[EXP 1] Multi-Scale Stochastic Quadratic (d=256, kappa=10,000, heterogeneous noise)")
    print("=" * 80)
    rng = np.random.default_rng(42)
    d = 256
    # Log-spaced curvatures from 1.0 to 10,000.0 (kappa = 10^4)
    lam = np.geomspace(1.0, 1e4, d)
    # Heterogeneous noise std across coordinates (0.05 to 2.0)
    sigma = np.geomspace(0.05, 2.0, d)
    theta_star = rng.standard_normal(d)
    theta0 = theta_star + rng.standard_normal(d) * 2.0

    def loss_fn(th):
        diff = th - theta_star
        return 0.5 * float(np.sum(lam * diff * diff))

    steps = 600
    init_loss = loss_fn(theta0)
    results = {}

    # 1. Global SGD (grid search best constant LR)
    best_sgd_loss = float("inf")
    best_sgd_lr = 0.0
    for lr in [1e-5, 5e-5, 1e-4, 1.5e-4, 1.9e-4]:
        th = theta0.copy()
        r = np.random.default_rng(123)
        for _ in range(steps):
            g = lam * (th - theta_star) + r.standard_normal(d) * sigma
            th = th - lr * g
        l = loss_fn(th)
        if l < best_sgd_loss:
            best_sgd_loss = l
            best_sgd_lr = lr
    results["sgd_best_global"] = {"lr": best_sgd_lr, "final_loss": best_sgd_loss}

    # 2. Adam (standard lr=1e-2 and lr=1e-1)
    for lr in [1e-2, 1e-1]:
        th = theta0.copy()
        m = np.zeros(d)
        v = np.zeros(d)
        r = np.random.default_rng(123)
        for t in range(1, steps + 1):
            g = lam * (th - theta_star) + r.standard_normal(d) * sigma
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            m_hat = m / (1.0 - 0.9 ** t)
            v_hat = v / (1.0 - 0.999 ** t)
            th = th - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        results[f"adam_lr_{lr:g}"] = {"lr": lr, "final_loss": loss_fn(th)}

    # 3. Adel-OptLR (Exact Diagonal Curvature + Online EMA SNR, 0 LR tuning)
    th = theta0.copy()
    opt = AdelOptLRNumPy((d,), beta=0.9, beta_h=0.95)
    r = np.random.default_rng(123)
    eta_early = None
    eta_late = None
    for t in range(1, steps + 1):
        g = lam * (th - theta_star) + r.standard_normal(d) * sigma
        th, eta = opt.step(th, g, curvature=lam)
        if t == 10:
            eta_early = eta.copy()
        if t == steps:
            eta_late = eta.copy()
    results["adel_optlr_exact_M"] = {
        "final_loss": loss_fn(th),
        "eta_early_low_curv": float(eta_early[0]),
        "eta_early_high_curv": float(eta_early[-1]),
        "eta_late_low_curv": float(eta_late[0]),
        "eta_late_high_curv": float(eta_late[-1]),
    }

    # 4. Adel-OptLR (Hutchinson Row-Norm HVP + Online EMA SNR, 0 LR tuning)
    th = theta0.copy()
    opt_h = AdelOptLRNumPy((d,), beta=0.9, beta_h=0.95)
    r = np.random.default_rng(123)
    for t in range(1, steps + 1):
        g = lam * (th - theta_star) + r.standard_normal(d) * sigma
        z = r.choice([-1.0, 1.0], size=d)
        hv = lam * z  # exact H @ z
        th, _ = opt_h.step(th, g, hv=hv)
    results["adel_optlr_hvp"] = {"final_loss": loss_fn(th)}

    print(f"  Initial excess loss: {init_loss:.4e}")
    print(f"  Best Global SGD (lr={best_sgd_lr:g}):       {best_sgd_loss:.6e}")
    print(f"  Adam (lr=1e-2):                       {results['adam_lr_0.01']['final_loss']:.6e}")
    print(f"  Adam (lr=1e-1):                       {results['adam_lr_0.1']['final_loss']:.6e}")
    print(f"  Adel-OptLR (Exact M, 0 tuned LR):     {results['adel_optlr_exact_M']['final_loss']:.6e}")
    print(f"  Adel-OptLR (HVP RowNorm, 0 tuned LR): {results['adel_optlr_hvp']['final_loss']:.6e}")
    ratio = best_sgd_loss / max(results["adel_optlr_hvp"]["final_loss"], 1e-30)
    print(f"  --> Speedup vs Best Global SGD: {ratio:.1f}x lower final excess loss!")
    print(
        f"  --> Automatic SNR annealing: low-curv eta {eta_early[0]:.3e} -> {eta_late[0]:.3e}, "
        f"high-curv eta {eta_early[-1]:.3e} -> {eta_late[-1]:.3e}"
    )
    return results


def exp2_coupled_nondiagonal_quadratic():
    print("\n" + "=" * 80)
    print("[EXP 2] Coupled Non-Diagonal Hessian (Verifying Gershgorin & Row-Norm Coupling)")
    print("=" * 80)
    rng = np.random.default_rng(7)
    d = 32
    # Construct strongly coupled SPD Hessian: H = A^T A + 0.1 I with dense off-diagonals
    A = rng.standard_normal((d, d))
    # Add strong rank-1 common mode so off-diagonals are large relative to diagonal
    u = np.ones((1, d)) * 2.5
    H = (A.T @ A) / d + u.T @ u + 0.1 * np.eye(d)
    theta_star = rng.standard_normal(d)
    theta0 = theta_star + rng.standard_normal(d)

    def loss_fn(th):
        diff = th - theta_star
        return 0.5 * float(diff @ H @ diff)

    init_loss = loss_fn(theta0)
    H_diag = np.diag(H)
    M_gersh = gershgorin_curvature(H)
    M_rownorm = hutchinson_rownorm_curvature(H)

    # Check Theorem 24.5b sandwich numerically
    assert np.all(np.abs(H_diag) <= M_rownorm + 1e-12)
    assert np.all(M_rownorm <= M_gersh + 1e-12)

    results = {"init_loss": init_loss}
    for name, M in [
        ("naive_diag_1_over_Hii", H_diag),
        ("gershgorin_rowsum", M_gersh),
        ("hutchinson_rownorm_exact", M_rownorm),
    ]:
        th = theta0.copy()
        diverged = False
        for _ in range(100):
            g = H @ (th - theta_star)
            th = th - (1.0 / M) * g
            if not np.all(np.isfinite(th)) or loss_fn(th) > 1e30:
                diverged = True
                break
        final_l = float("inf") if diverged else loss_fn(th)
        results[name] = {"final_loss": final_l, "diverged": diverged}
        status = "DIVERGED (>1e30)" if diverged else f"{final_l:.6e}"
        print(f"  {name:26s}: {status}")

    # Rayleigh-Coupled exact directional calibration (Theorem 24.8) on Row-Norm M
    th = theta0.copy()
    for _ in range(100):
        g = H @ (th - theta_star)
        delta, _ = rayleigh_coupled_step(g, M_rownorm, H)
        th = th - delta
    results["rayleigh_coupled_rownorm"] = {"final_loss": loss_fn(th)}
    print(f"  {'rayleigh_coupled_rownorm':26s}: {loss_fn(th):.6e}")

    # Online AdelOptLRNumPy with 1-probe HVP + Rayleigh coupling
    th = theta0.copy()
    opt = AdelOptLRNumPy((d,), beta=0.5, beta_h=0.9)
    r = np.random.default_rng(99)
    for _ in range(100):
        g = H @ (th - theta_star)
        z = r.choice([-1.0, 1.0], size=d)
        hv = H @ z
        th, _ = opt.step(th, g, hv=hv, hvp_fn=lambda v: H @ v)
    results["adel_optlr_rayleigh_hvp"] = {"final_loss": loss_fn(th)}
    print(f"  {'adel_optlr_rayleigh_hvp':26s}: {loss_fn(th):.6e}")
    return results


def exp3_multiscale_mlp():
    print("\n" + "=" * 80)
    print("[EXP 3] Non-Convex Multi-Scale MLP (100x feature scale heterogeneity, 0 LR tuning)")
    print("=" * 80)
    torch.manual_seed(42)
    N = 1024
    D_in = 32
    # Features span 100x scale (0.1 to 10.0) -> 10,000x curvature heterogeneity across weights!
    scales = torch.logspace(-1.0, 1.0, D_in)
    X_raw = torch.randn(N, D_in)
    X = X_raw * scales
    # Non-linear teacher target
    W_t = torch.randn(D_in, 16) / math.sqrt(D_in)
    W_t2 = torch.randn(16, 1) / 4.0
    Y = torch.tanh(X_raw @ W_t) @ W_t2 + 0.05 * torch.randn(N, 1)

    X_tr, Y_tr = X[:800], Y[:800]
    X_va, Y_va = X[800:], Y[800:]

    def make_mlp():
        torch.manual_seed(0)
        return nn.Sequential(
            nn.Linear(D_in, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    steps = 250
    bs = 64
    results = {}

    # Baselines: SGD & AdamW
    for name, opt_fn in [
        ("SGD (lr=1e-3)", lambda p: torch.optim.SGD(p, lr=1e-3, momentum=0.9)),
        ("SGD (lr=1e-2)", lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9)),
        ("AdamW (lr=1e-3)", lambda p: torch.optim.AdamW(p, lr=1e-3)),
        ("AdamW (lr=1e-2)", lambda p: torch.optim.AdamW(p, lr=1e-2)),
    ]:
        m = make_mlp()
        opt = opt_fn(m.parameters())
        g_rng = torch.Generator().manual_seed(123)
        for _ in range(steps):
            idx = torch.randint(0, len(X_tr), (bs,), generator=g_rng)
            opt.zero_grad()
            loss = F.mse_loss(m(X_tr[idx]), Y_tr[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            va_loss = float(F.mse_loss(m(X_va), Y_va).item())
        results[name] = {"val_mse": va_loss}
        print(f"  {name:24s}: val_MSE = {va_loss:.6f}")

    # Adel-OptLR (HVP every 10 steps, ZERO manual LR!)
    m = make_mlp()
    opt = AdelOptLR(m.parameters(), beta=0.9, beta_h=0.95, hvp_interval=10, h_min=1e-3)
    g_rng = torch.Generator().manual_seed(123)
    for _ in range(steps):
        idx = torch.randint(0, len(X_tr), (bs,), generator=g_rng)
        opt.zero_grad()
        loss = F.mse_loss(m(X_tr[idx]), Y_tr[idx])
        opt.step_with_loss(loss)
    with torch.no_grad():
        va_loss = float(F.mse_loss(m(X_va), Y_va).item())
    layer_table = opt.get_layer_lr_table(m.named_parameters())
    results["Adel-OptLR (HVP, 0-tune)"] = {"val_mse": va_loss, "layer_lrs": layer_table}
    print(f"  {'Adel-OptLR (HVP, 0-tune)':24s}: val_MSE = {va_loss:.6f}")
    print("  Discovered Per-Layer Optimal Learning Rates:")
    for row in layer_table:
        print(
            f"    {row['name']:14s} (n={row['numel']:4d}): "
            f"eta_mean={row['eta_mean']:.4e}, eta_med={row['eta_median']:.4e}, "
            f"SNR={row['snr_mean']:.3f}, M={row['M_mean']:.3e}"
        )
    return results


class TinyAdelLM(nn.Module):
    """Compact 2L D=64 language model with RMSNorm + CausalConv + SwiGLU + Attention."""

    def __init__(self, vocab=8192, d=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.norm1 = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, 5, groups=d, padding=4)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, 2 * d, bias=False)
        self.ff2 = nn.Linear(2 * d, d, bias=False)
        self.norm_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.emb(idx)
        h = self.norm1(x)
        hc = self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2)
        q, k, v = self.qkv(hc).chunk(3, dim=-1)
        scale = 1.0 / math.sqrt(q.shape[-1])
        att = (q @ k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        y = F.softmax(att, dim=-1) @ v
        x = x + self.out(y)
        x = x + self.ff2(F.silu(self.ff1(self.norm2(x))))
        return self.head(self.norm_f(x))


def exp4_real_gaokao_lm():
    print("\n" + "=" * 80)
    print("[EXP 4] Real Chinese Gaokao LM (TinyAdelLM D=64, stage2_train_toks.npy)")
    print("=" * 80)
    tr_path = "/home/lightjunction/adel-train/bin_v3/stage2_train_toks.npy"
    va_path = "/home/lightjunction/adel-train/bin_v3/stage2_val_toks.npy"
    if not (os.path.exists(tr_path) and os.path.exists(va_path)):
        print("  Dataset not found; skipping Exp 4.")
        return {}

    tr_toks = torch.from_numpy(np.load(tr_path).astype(np.int64))
    va_toks = torch.from_numpy(np.load(va_path).astype(np.int64))
    T = 64
    bs = 16
    steps = 120

    def get_batch(toks, gen):
        starts = torch.randint(0, len(toks) - T - 1, (bs,), generator=gen)
        x = torch.stack([toks[s : s + T] for s in starts])
        y = torch.stack([toks[s + 1 : s + T + 1] for s in starts])
        return x, y

    def eval_val(model):
        model.eval()
        g_va = torch.Generator().manual_seed(999)
        losses = []
        with torch.no_grad():
            for _ in range(10):
                x, y = get_batch(va_toks, g_va)
                logits = model(x)
                losses.append(float(F.cross_entropy(logits.view(-1, 8192), y.view(-1)).item()))
        model.train()
        mean_l = sum(losses) / len(losses)
        return mean_l, math.exp(mean_l)

    results = {}
    for name, make_opt in [
        ("SGD (lr=1e-1, mom=0.9)", lambda p: torch.optim.SGD(p, lr=1e-1, momentum=0.9)),
        ("AdamW (lr=3e-3, tuned)", lambda p: torch.optim.AdamW(p, lr=3e-3)),
        ("AdamW (lr=1e-3, default)", lambda p: torch.optim.AdamW(p, lr=1e-3)),
        ("Adel-OptLR (HVP, 0-tune)", lambda p: AdelOptLR(p, beta=0.9, beta_h=0.95, hvp_interval=15, h_min=1e-3, eta_max=10.0)),
    ]:
        torch.manual_seed(0)
        model = TinyAdelLM()
        opt = make_opt(model.parameters())
        gen = torch.Generator().manual_seed(42)
        t0 = time.time()
        for _ in range(steps):
            x, y = get_batch(tr_toks, gen)
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, 8192), y.view(-1))
            if isinstance(opt, AdelOptLR):
                opt.step_with_loss(loss)
            else:
                loss.backward()
                opt.step()
        dt = time.time() - t0
        va_loss, va_ppl = eval_val(model)
        entry = {"val_loss": va_loss, "val_ppl": va_ppl, "time_s": dt}
        if isinstance(opt, AdelOptLR):
            entry["layer_lrs"] = opt.get_layer_lr_table(model.named_parameters())
        results[name] = entry
        print(f"  {name:26s}: val_loss={va_loss:.4f}, val_PPL={va_ppl:7.2f} ({dt:.1f}s)")

    if "layer_lrs" in results.get("Adel-OptLR (HVP, 0-tune)", {}):
        print("  Discovered Per-Parameter-Group Optimal LRs on Real Gaokao LM:")
        for row in results["Adel-OptLR (HVP, 0-tune)"]["layer_lrs"]:
            print(
                f"    {row['name']:14s} (n={row['numel']:6d}): "
                f"eta_mean={row['eta_mean']:.4e}, eta_med={row['eta_median']:.4e}, "
                f"SNR={row['snr_mean']:.3f}, M={row['M_mean']:.3e}"
            )
    return results


if __name__ == "__main__":
    all_res = {
        "exp1": exp1_multiscale_stochastic_quadratic(),
        "exp2": exp2_coupled_nondiagonal_quadratic(),
        "exp3": exp3_multiscale_mlp(),
        "exp4": exp4_real_gaokao_lm(),
    }
    print("\nALL LAW 24 EXPERIMENTS COMPLETED.")
