"""Law 25 (`Adel-OneShotLR`) Empirical Verification Suite.

Tests Zero-EMA One-Shot Batch-Statistics Optimal LR (`eta_i = (1 / (gamma M_i)) * max(0, 1 - s_i^2 / (K gbar_i^2))`):
  A1. Exact 1-Step Quadratic Convergence (d=256, kappa=10,000, B=256 samples in 1 shot!)
  A2. Pure Tug-of-War Noise Freeze (g_true=0, sigma=1.0: Naive Newton vs EMA vs One-Shot James-Stein)
  B.  Multi-Scale Non-Convex MLP: 25 One-Shot mega-batch jumps vs 250 mini-batch steps
  C.  Real Chinese Gaokao LM (TinyAdelLM D=64): equal token budget (15 mega-batches vs 120 mini-batches)
"""

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adel.oneshot_lr import AdelOneShotLR, compute_oneshot_batch_lr
from adel.opt_lr import AdelOptLRNumPy
from scripts.opt_lr_experiments import TinyAdelLM


def exp_a1_oneshot_1step_quadratic():
    print("=" * 80)
    print("[EXP A1] 1-STEP Quadratic Convergence (d=256, kappa=10,000, 1 single batch B=256)")
    print("=" * 80)
    rng = np.random.default_rng(42)
    d = 256
    lam = np.geomspace(1.0, 1e4, d)
    sigma = np.geomspace(0.05, 2.0, d)
    theta_star = rng.standard_normal(d)
    theta0 = theta_star + rng.standard_normal(d) * 2.0

    def loss_fn(th):
        diff = th - theta_star
        return 0.5 * float(np.sum(lam * diff * diff))

    init_loss = loss_fn(theta0)

    # ONE single batch of B=256 samples -> ONE single step!
    B = 256
    g_true = lam * (theta0 - theta_star)
    G_batch = g_true[None, :] + rng.standard_normal((B, d)) * sigma[None, :]
    eta_1shot, gbar, snr_js, t_stat = compute_oneshot_batch_lr(G_batch, lam)
    theta_1step = theta0 - eta_1shot * gbar
    loss_1step = loss_fn(theta_1step)

    # Compare with 1 step of best global SGD (lr=1.9e-4) on the exact same batch mean gbar
    loss_sgd_1step = loss_fn(theta0 - 1.9e-4 * gbar)

    print(f"  Initial excess loss:                        {init_loss:.6e}")
    print(f"  Global SGD (lr=1.9e-4, 1 step, same batch): {loss_sgd_1step:.6e}")
    print(f"  Adel-OneShotLR (1 SINGLE STEP, B=256):      {loss_1step:.6e}")
    print(f"  --> 1-step loss reduction factor:           {init_loss / max(loss_1step, 1e-30):,.1f}x in ONE STEP!")
    print(f"  --> Mean SNR_JS: {snr_js.mean():.4f}, median |t_i|: {np.median(t_stat):.1f}")


def exp_a2_pure_tug_of_war_freeze():
    print("\n" + "=" * 80)
    print("[EXP A2] Pure Tug-of-War Freeze (g_true=0, sigma=1.0, d=256, B=64)")
    print("=" * 80)
    rng = np.random.default_rng(7)
    d = 256
    B = 64
    lam = np.ones(d) * 2.0

    # Pure tug-of-war: theta is ALREADY at theta_star (g_true = 0), only zero-mean sample noise!
    th_naive = np.zeros(d)
    th_ema = np.zeros(d)
    th_1shot = np.zeros(d)
    opt_ema = AdelOptLRNumPy((d,), beta=0.9)
    frozen_fracs = []

    for _ in range(30):
        # Same batch of B=64 noisy zero-mean samples
        G_batch = rng.standard_normal((B, d)) * 1.0
        gbar = G_batch.mean(axis=0)
        # 1. Naive full Newton (eta = 1/M)
        th_naive = th_naive - (1.0 / lam) * (lam * th_naive + gbar)
        # 2. EMA Adel-OptLR (beta=0.9 -> finite-window floor ~0.0526)
        th_ema, _ = opt_ema.step(th_ema, lam * th_ema + gbar, curvature=lam)
        # 3. One-Shot James-Stein (exact zero gate when |t_i| <= 1)
        G_cur = (lam * th_1shot)[None, :] + G_batch
        eta_js, gbar_js, snr_js, _ = compute_oneshot_batch_lr(G_cur, lam)
        th_1shot = th_1shot - eta_js * gbar_js
        frozen_fracs.append(float(np.mean(snr_js == 0.0)))

    def l2(th):
        return 0.5 * float(np.sum(lam * th * th))

    print(f"  True optimum loss = 0.000000 (already at target, pure tug-of-war noise)")
    print(f"  Naive Newton (1/M):          drift loss = {l2(th_naive):.6f}")
    print(f"  EMA Adel-OptLR (beta=0.9):   drift loss = {l2(th_ema):.6f}")
    print(f"  Adel-OneShotLR (James-Stein):drift loss = {l2(th_1shot):.6f}  "
          f"(avg {np.mean(frozen_fracs)*100:.1f}% params frozen at EXACT eta=0!)")
    print(f"  --> Drift reduction vs Naive Newton: {l2(th_naive) / max(l2(th_1shot), 1e-12):.1f}x")


def exp_b_mlp_oneshot():
    print("\n" + "=" * 80)
    print("[EXP B] Multi-Scale Non-Convex MLP: 25 One-Shot Mega-Batch Jumps vs 250 Mini-Batch Steps")
    print("=" * 80)
    torch.manual_seed(42)
    N, D_in = 1024, 32
    scales = torch.logspace(-1.0, 1.0, D_in)
    X_raw = torch.randn(N, D_in)
    X = X_raw * scales
    W_t = torch.randn(D_in, 16) / math.sqrt(D_in)
    W_t2 = torch.randn(16, 1) / 4.0
    Y = torch.tanh(X_raw @ W_t) @ W_t2 + 0.05 * torch.randn(N, 1)
    X_tr, Y_tr, X_va, Y_va = X[:800], Y[:800], X[800:], Y[800:]

    def make_mlp():
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(D_in, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    # Adel-OneShotLR: ONLY 25 mega-batch steps (full 800-sample batch split into K=16 chunks of 50!)
    m = make_mlp()
    opt = AdelOneShotLR(m.parameters(), h_min=1e-3, layer_shrink=0.5, safety_factor=1.0)
    t0 = time.time()
    K = 16
    chunk_sz = len(X_tr) // K
    for step in range(1, 26):
        chunk_fns = [
            (lambda a=k * chunk_sz, b=(k + 1) * chunk_sz: F.mse_loss(m(X_tr[a:b]), Y_tr[a:b]))
            for k in range(K)
        ]
        info = opt.step_megabatch(
            chunk_fns,
            hvp_loss_fn=lambda: F.mse_loss(m(X_tr), Y_tr),
            n_hvp_probes=2,
        )
        if step in (1, 5, 10, 25):
            with torch.no_grad():
                va = float(F.mse_loss(m(X_va), Y_va).item())
            print(
                f"  step={step:2d}/25: train_MSE={info['loss']:.5f}, val_MSE={va:.5f}, "
                f"gamma={info['gamma']:.2f}, frozen={info['frozen_frac']*100:.1f}%"
            )
    print(f"  Completed 25 One-Shot mega-batch jumps in {time.time() - t0:.2f}s (vs 250 steps: SGD 0.2616, AdamW-1e-3 0.1447)")


def exp_c_gaokao_lm_oneshot():
    print("\n" + "=" * 80)
    print("[EXP C] Real Chinese Gaokao LM: 15 One-Shot Mega-Batch Jumps (same token budget as 120 mini-batches!)")
    print("=" * 80)
    tr_path = "/home/lightjunction/adel-train/bin_v3/stage2_train_toks.npy"
    va_path = "/home/lightjunction/adel-train/bin_v3/stage2_val_toks.npy"
    if not (os.path.exists(tr_path) and os.path.exists(va_path)):
        print("  Dataset not found; skipping Exp C.")
        return
    tr_toks = torch.from_numpy(np.load(tr_path).astype(np.int64))
    va_toks = torch.from_numpy(np.load(va_path).astype(np.int64))
    T, bs = 64, 16

    def get_batch(toks, gen):
        starts = torch.randint(0, len(toks) - T - 1, (bs,), generator=gen)
        return (
            torch.stack([toks[s : s + T] for s in starts]),
            torch.stack([toks[s + 1 : s + T + 1] for s in starts]),
        )

    def eval_val(model):
        model.eval()
        g_va = torch.Generator().manual_seed(999)
        with torch.no_grad():
            losses = [
                float(F.cross_entropy(model(x).view(-1, 8192), y.view(-1)).item())
                for x, y in (get_batch(va_toks, g_va) for _ in range(10))
            ]
        model.train()
        ml = sum(losses) / len(losses)
        return ml, math.exp(ml)

    torch.manual_seed(0)
    model = TinyAdelLM()
    # safety_factor=0.5 leaves 2x margin inside Theorem 24.2b divergence wall for non-quadratic CE
    opt = AdelOneShotLR(model.parameters(), h_min=1e-3, layer_shrink=0.5, eta_max=10.0, safety_factor=0.5)
    gen = torch.Generator().manual_seed(42)
    K = 8  # 15 mega-batches * 8 micro-batches = 120 mini-batches (EXACT same token budget!)
    t0 = time.time()
    for step in range(1, 16):
        batches = [get_batch(tr_toks, gen) for _ in range(K)]
        chunk_fns = [
            (lambda x=bx, y=by: F.cross_entropy(model(x).view(-1, 8192), y.view(-1)))
            for bx, by in batches
        ]
        # Use first 2 micro-batches concatenated for HVP curvature
        hx = torch.cat([batches[0][0], batches[1][0]], dim=0)
        hy = torch.cat([batches[0][1], batches[1][1]], dim=0)
        info = opt.step_megabatch(
            chunk_fns,
            hvp_loss_fn=lambda: F.cross_entropy(model(hx).view(-1, 8192), hy.view(-1)),
            n_hvp_probes=1,
        )
        if step in (1, 5, 10, 15):
            vl, vppl = eval_val(model)
            print(
                f"  mega-step={step:2d}/15: val_loss={vl:.4f}, val_PPL={vppl:7.2f}, "
                f"gamma={info['gamma']:.2f}, frozen={info['frozen_frac']*100:.1f}%"
            )
    print(f"  Completed 15 One-Shot mega-batch jumps in {time.time() - t0:.1f}s")
    print("  (Compare at equal 120-batch token budget: SGD 889.27, AdamW-1e-3 865.95, AdamW-3e-3 761.40)")


if __name__ == "__main__":
    exp_a1_oneshot_1step_quadratic()
    exp_a2_pure_tug_of_war_freeze()
    exp_b_mlp_oneshot()
    exp_c_gaokao_lm_oneshot()
    print("\nALL LAW 25 ONE-SHOT EXPERIMENTS COMPLETED.")
