"""
adel/gated_delta.py — Reference Gated DeltaNet / Generalized Householder Mixer (Adel-DH)
========================================================================================
Zero external dependencies beyond NumPy, with exact analytic backpropagation verified
against central finite differences in verify.py.

Mathematical formulation (following Gated DeltaNet, Yang et al., 2024, with beta in (0, 2)
for negative-eigenvalue state tracking, Grazzi et al., ICLR 2025):

    S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
    y_t = S_t * q_t

where ||k_t||_2 = ||q_t||_2 = 1, alpha_t in (0, 1), and beta_t in (0, 2).
Optional extensions supported for controlled ablation:
  - Causal depthwise Conv1D (k=4 or k=7, with optional Barker-7 initialization)
  - Cross-head state coupling: "none", "mean" (all-to-all average), or "wagner8" (3-regular)
"""

import math
import numpy as np


def _sigmoid(x):
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _l2_norm_fwd(x, eps=1e-6):
    nrm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x / nrm, nrm


def _l2_norm_bwd(dy, x_hat, nrm):
    dot = np.sum(dy * x_hat, axis=-1, keepdims=True)
    return (dy - x_hat * dot) / nrm


class GatedDeltaHouseholderMixer:
    """
    Linear-time O(L * D * dh) matrix-state recurrent mixer with O(1) state memory (H * dh^2).
    """

    def __init__(self, d_model=16, n_heads=8, head_mix="none", rng=None):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        if head_mix == "wagner8":
            assert n_heads == 8, "wagner8 topology requires n_heads == 8"
        assert head_mix in ("none", "mean", "wagner8")

        rng = np.random.default_rng(0) if rng is None else rng
        self.D = d_model
        self.H = n_heads
        self.dh = d_model // n_heads
        self.head_mix = head_mix

        sc = math.sqrt(1.0 / d_model)
        self.W_qkv = rng.normal(0.0, sc, (d_model, 3 * d_model))
        n_g = 2 + (1 if head_mix != "none" else 0)
        self.W_g = rng.normal(0.0, sc, (d_model, n_g * n_heads))
        self.b_g = np.zeros(n_g * n_heads)
        self.b_g[: n_heads // 2] = 2.0
        self.b_g[n_heads // 2 : n_heads] = 3.0
        if head_mix != "none":
            self.b_g[2 * n_heads : 3 * n_heads] = -2.5
        self.W_o = rng.normal(0.0, sc, (d_model, d_model))
        self.params = [self.W_qkv, self.W_g, self.b_g, self.W_o]

        if head_mix == "wagner8":
            self.nb1 = np.array([(h + 1) % 8 for h in range(8)], dtype=np.int64)
            self.nb2 = np.array([(h + 7) % 8 for h in range(8)], dtype=np.int64)
            self.nb3 = np.array([(h + 4) % 8 for h in range(8)], dtype=np.int64)

    def forward(self, x):
        B, L, D = x.shape
        H, dh = self.H, self.dh

        qkv = x @ self.W_qkv
        q_raw, k_raw, v = np.split(qkv, 3, axis=-1)
        q_raw = q_raw.reshape(B, L, H, dh)
        k_raw = k_raw.reshape(B, L, H, dh)
        v = v.reshape(B, L, H, dh)

        q, q_nrm = _l2_norm_fwd(q_raw)
        k, k_nrm = _l2_norm_fwd(k_raw)

        g_pre = x @ self.W_g + self.b_g
        alpha = _sigmoid(g_pre[..., :H])
        sig_b = _sigmoid(g_pre[..., H : 2 * H])
        beta = 2.0 * sig_b
        if self.head_mix != "none":
            sig_l = _sigmoid(g_pre[..., 2 * H : 3 * H])
            lam = 0.25 * sig_l
        else:
            sig_l = None
            lam = None

        S = np.zeros((B, H, dh, dh), dtype=np.float64)
        outs = np.empty((B, L, H, dh), dtype=np.float64)
        traj = []

        for t in range(L):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            at = alpha[:, t]
            bt = beta[:, t]

            S_in = S.copy()
            sk = np.einsum("bhij,bhj->bhi", S_in, kt)
            diff = vt - at[..., None] * sk
            S_mid = (
                at[..., None, None] * S_in
                + (bt[..., None] * diff)[..., :, None] * kt[..., None, :]
            )

            if self.head_mix == "wagner8":
                lt = lam[:, t]
                nb_avg = (S_mid[:, self.nb1] + S_mid[:, self.nb2] + S_mid[:, self.nb3]) / 3.0
                S = (1.0 - lt[..., None, None]) * S_mid + lt[..., None, None] * nb_avg
                traj.append((S_in, sk, diff, S_mid, nb_avg))
            elif self.head_mix == "mean":
                lt = lam[:, t]
                nb_avg = np.mean(S_mid, axis=1, keepdims=True)
                S = (1.0 - lt[..., None, None]) * S_mid + lt[..., None, None] * nb_avg
                traj.append((S_in, sk, diff, S_mid, nb_avg))
            else:
                S = S_mid
                traj.append((S_in, sk, diff, None, None))

            outs[:, t] = np.einsum("bhij,bhj->bhi", S, qt)

        out_flat = outs.reshape(B, L, D)
        y = out_flat @ self.W_o
        self._c = (x, q, q_nrm, k, k_nrm, v, alpha, sig_b, beta, sig_l, lam, traj, outs, out_flat)
        return y

    def backward(self, dy):
        (x, q, q_nrm, k, k_nrm, v, alpha, sig_b, beta, sig_l, lam, traj, outs, out_flat) = self._c
        B, L, D = x.shape
        H, dh = self.H, self.dh

        dW_o = out_flat.reshape(-1, D).T @ dy.reshape(-1, D)
        dout = (dy @ self.W_o.T).reshape(B, L, H, dh)

        dq = np.zeros_like(q)
        dk = np.zeros_like(k)
        dv = np.zeros_like(v)
        dalpha = np.zeros_like(alpha)
        dbeta = np.zeros_like(beta)
        dlam = np.zeros_like(lam) if lam is not None else None

        dS = np.zeros((B, H, dh, dh), dtype=np.float64)
        for t in range(L - 1, -1, -1):
            S_in, sk, diff, S_mid, nb_avg = traj[t]
            kt = k[:, t]
            qt = q[:, t]
            at = alpha[:, t]
            bt = beta[:, t]

            if self.head_mix != "none":
                lt = lam[:, t]
                S_cur = (1.0 - lt[..., None, None]) * S_mid + lt[..., None, None] * nb_avg
            else:
                S_cur = (
                    at[..., None, None] * S_in
                    + (bt[..., None] * diff)[..., :, None] * kt[..., None, :]
                )

            # y_t = S_cur @ q_t
            dS = dS + dout[:, t, :, :, None] * qt[:, :, None, :]
            dq[:, t] = np.einsum("bhij,bhi->bhj", S_cur, dout[:, t])

            if self.head_mix == "wagner8":
                lt = lam[:, t]
                dlam[:, t] = np.sum(dS * (nb_avg - S_mid), axis=(-1, -2))
                dS_mid = (1.0 - lt[..., None, None]) * dS
                d_nb = (lt[..., None, None] / 3.0) * dS
                # Wagner-8 is symmetric (undirected 3-regular), so adjoint scatters identically
                np.add.at(dS_mid, (slice(None), self.nb1), d_nb)
                np.add.at(dS_mid, (slice(None), self.nb2), d_nb)
                np.add.at(dS_mid, (slice(None), self.nb3), d_nb)
            elif self.head_mix == "mean":
                lt = lam[:, t]
                dlam[:, t] = np.sum(dS * (nb_avg - S_mid), axis=(-1, -2))
                dS_mid = (1.0 - lt[..., None, None]) * dS + np.mean(
                    lt[..., None, None] * dS, axis=1, keepdims=True
                )
            else:
                dS_mid = dS

            # S_mid = a * S_in + (b * diff) (x) k
            dS_k = np.einsum("bhij,bhj->bhi", dS_mid, kt)
            u_vec = bt[..., None] * diff
            dk_outer = np.einsum("bhij,bhi->bhj", dS_mid, u_vec)

            dbeta[:, t] = np.sum(dS_k * diff, axis=-1)
            ddiff = dS_k * bt[..., None]
            dv[:, t] = ddiff
            dsk = -at[..., None] * ddiff

            dalpha[:, t] = np.sum(dS_mid * S_in, axis=(-1, -2)) - np.sum(ddiff * sk, axis=-1)
            dk[:, t] = dk_outer + np.einsum("bhij,bhi->bhj", S_in, dsk)
            dS = at[..., None, None] * dS_mid + dsk[..., :, None] * kt[..., None, :]

        dq_raw = _l2_norm_bwd(dq, q, q_nrm).reshape(B, L, D)
        dk_raw = _l2_norm_bwd(dk, k, k_nrm).reshape(B, L, D)
        dv_raw = dv.reshape(B, L, D)
        dqkv = np.concatenate([dq_raw, dk_raw, dv_raw], axis=-1)

        dg_a = dalpha * alpha * (1.0 - alpha)
        dg_b = dbeta * 2.0 * sig_b * (1.0 - sig_b)
        if self.head_mix != "none":
            dg_l = dlam * 0.25 * sig_l * (1.0 - sig_l)
            dg_pre = np.concatenate([dg_a, dg_b, dg_l], axis=-1)
        else:
            dg_pre = np.concatenate([dg_a, dg_b], axis=-1)

        x_2d = x.reshape(-1, D)
        dW_qkv = x_2d.T @ dqkv.reshape(-1, 3 * D)
        dW_g = x_2d.T @ dg_pre.reshape(-1, dg_pre.shape[-1])
        db_g = np.sum(dg_pre, axis=(0, 1))
        return [dW_qkv, dW_g, db_g, dW_o]


def verify_householder_contraction(dim=8, n_trials=50, seed=0):
    """
    Numerically verifies ||alpha * (I - beta * k k^T)||_2 <= alpha for ||k||_2 = 1,
    alpha in (0, 1), beta in [0, 2], with exact isometry at beta = 2.
    """
    rng = np.random.default_rng(seed)
    I = np.eye(dim)
    max_excess = 0.0
    max_iso_err = 0.0
    for _ in range(n_trials):
        k = rng.standard_normal(dim)
        k /= np.linalg.norm(k)
        alpha = float(rng.uniform(0.05, 0.99))
        beta = float(rng.uniform(0.0, 2.0))
        M = alpha * (I - beta * np.outer(k, k))
        spec = float(np.linalg.norm(M, ord=2))
        max_excess = max(max_excess, spec - alpha)

        H = I - 2.0 * np.outer(k, k)
        max_iso_err = max(max_iso_err, float(np.linalg.norm(H.T @ H - I)))
    return max_excess, max_iso_err
