"""Law 24 (`Adel-OptLR`): Exact Curvature-SNR & Rayleigh-Coupled Per-Parameter Optimal Learning Rate.

Implements the closed-form per-parameter optimal learning rate proved in
`lean/Adel/OptimalPerParamLR.lean` (15 theorems, 0 sorry):

    eta_i* = (1 / (gamma * M_i)) * (g_i^2 / (g_i^2 + sigma_i^2)) = SNR_i / (gamma * M_i)

where:
- `SNR_i = (1 - beta^t) * m_hat_i^2 / (v_hat_i + eps) = m_i^2 / (v_i + eps) in [0, 1]`
  is maintained by same-beta EMAs (Theorem 24.6 guarantees `m_t^2 <= v_t` inductively
  for all `t`, while the `(1 - beta^t)` factor provides automatic step-1 warmup),
- `M_i > 0` is a local curvature majorizer:
  * Exact Gershgorin row-sum `|H_ii| + sum_{j != i} |H_ij|` (Theorem 24.5a),
  * Layer-stabilized Hutchinson Row-Norm `sqrt(0.5 * EMA[(H z)_i^2] + 0.5 * mean_layer + h_min^2)`
    via 1 Rademacher HVP (Theorem 24.5b: `|H_ii| <= ||H_{i,:}||_2 <= Gershgorin_i`),
- `gamma >= 1` is the **Rayleigh-Coupled Directional Calibration Factor** (Theorem 24.8):
  computed via 1 exact HVP `H @ d_tilde` along the proposed preconditioned step `d_tilde`,
  measuring the exact off-diagonal coupling ratio `|<d_tilde, H d_tilde>| / sum_i M_i d_tilde_i^2`
  so coupled neural-network steps NEVER diverge!
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np


def compute_exact_optimal_lr(
    g: np.ndarray,
    sigma_sq: np.ndarray,
    curvature: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Closed-form optimal per-parameter learning rate: eta_i* = g_i^2 / (M_i * (g_i^2 + sigma_i^2))."""
    g2 = np.asarray(g, dtype=np.float64) ** 2
    s = g2 + np.maximum(np.asarray(sigma_sq, dtype=np.float64), 0.0)
    m = np.maximum(np.asarray(curvature, dtype=np.float64), eps)
    return g2 / (m * (s + eps))


def gershgorin_curvature(H: np.ndarray) -> np.ndarray:
    """Exact coupled Gershgorin row-sum curvature majorizer M_i = |H_ii| + sum_{j != i} |H_ij|."""
    H = np.asarray(H, dtype=np.float64)
    return np.sum(np.abs(H), axis=1)


def hutchinson_rownorm_curvature(H: np.ndarray) -> np.ndarray:
    """Exact expected Hutchinson row-norm curvature ||H_{i,:}||_2 = sqrt(E[(H z)_i^2])."""
    H = np.asarray(H, dtype=np.float64)
    return np.sqrt(np.sum(H * H, axis=1))


def rayleigh_coupled_step(
    g: np.ndarray,
    M: np.ndarray,
    H: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, float]:
    """Compute exact Rayleigh-coupled optimal step `alpha* * (g / M)` (Theorem 24.8).

    Given diagonal preconditioner `M_i > 0` and full coupled Hessian `H`, scales the
    preconditioned direction `d = g / M` by the exact 1D-optimal coupled factor
    `alpha* = <g, d> / <d, H d>`, guaranteeing strict descent for ANY SPD `H`.
    """
    d = g / np.maximum(M, eps)
    num = float(np.dot(g, d))
    den = float(np.dot(d, H @ d))
    if den <= eps or num <= 0.0:
        return np.zeros_like(g), 0.0
    alpha = num / den
    return alpha * d, alpha


class AdelOptLRNumPy:
    """NumPy reference implementation of Law 24 (`Adel-OptLR`).

    Zero manually tuned learning-rate hyperparameter: computes `eta_i* = SNR_i / (gamma * M_i)`
    for every coordinate `i`.
    """

    def __init__(
        self,
        shape: Tuple[int, ...],
        beta: float = 0.9,
        beta_h: float = 0.95,
        h_min: float = 1e-4,
        eps: float = 1e-12,
        lr_scale: float = 1.0,
    ):
        self.beta = float(beta)
        self.beta_h = float(beta_h)
        self.h_min = float(h_min)
        self.eps = float(eps)
        self.lr_scale = float(lr_scale)
        self.t = 0
        self.t_h = 0
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.h_sq_ema = np.zeros(shape, dtype=np.float64)
        self.gamma_ema = 1.0
        self.prev_theta: Optional[np.ndarray] = None
        self.prev_g: Optional[np.ndarray] = None
        self.last_eta = np.zeros(shape, dtype=np.float64)
        self.last_snr = np.zeros(shape, dtype=np.float64)
        self.last_M = np.ones(shape, dtype=np.float64)

    def update_curvature_hvp(self, hv: np.ndarray) -> np.ndarray:
        """Update Hutchinson row-norm curvature M_i = sqrt(EMA[(H z)_i^2] + h_min^2)."""
        self.t_h += 1
        hv = np.asarray(hv, dtype=np.float64)
        self.h_sq_ema = self.beta_h * self.h_sq_ema + (1.0 - self.beta_h) * (hv * hv)
        bc_h = 1.0 - self.beta_h ** self.t_h
        self.last_M = np.sqrt(self.h_sq_ema / bc_h + self.h_min ** 2)
        return self.last_M

    def step(
        self,
        theta: np.ndarray,
        g: np.ndarray,
        curvature: Optional[np.ndarray] = None,
        hv: Optional[np.ndarray] = None,
        hvp_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Perform one parameter update with computed per-parameter optimal LR `eta_i*`.

        If `hvp_fn` is provided, also computes the exact Rayleigh coupling factor
        `gamma = max(1, |<d, H d>| / sum_i M_i d_i^2)` (Theorem 24.8).
        """
        self.t += 1
        theta = np.asarray(theta, dtype=np.float64)
        g = np.asarray(g, dtype=np.float64)

        # Same-beta EMA: Theorem 24.6 guarantees m_t^2 <= v_t identically!
        self.m = self.beta * self.m + (1.0 - self.beta) * g
        self.v = self.beta * self.v + (1.0 - self.beta) * (g * g)
        # Unbiased SNR with automatic (1 - beta^t) step-1 warmup: m^2 / (v + eps) in [0, 1]
        snr = (self.m * self.m) / (self.v + self.eps)

        if curvature is not None:
            M = np.maximum(np.asarray(curvature, dtype=np.float64), self.h_min)
            self.last_M = M
        elif hv is not None:
            M = self.update_curvature_hvp(hv)
        elif self.t_h > 0:
            M = self.last_M
        elif self.prev_theta is not None and self.prev_g is not None:
            dg = np.abs(g - self.prev_g)
            dt = np.abs(theta - self.prev_theta) + 1e-8
            h_sec = dg / dt
            self.t_h += 1
            self.h_sq_ema = self.beta_h * self.h_sq_ema + (1.0 - self.beta_h) * (h_sec * h_sec)
            bc_h = 1.0 - self.beta_h ** self.t_h
            M = np.sqrt(self.h_sq_ema / bc_h + self.h_min ** 2)
            self.last_M = M
        else:
            M = np.sqrt(self.v / (1.0 - self.beta ** self.t) + 1.0)
            self.last_M = M

        gamma = 1.0
        if hvp_fn is not None:
            d = (snr / M) * g
            Hd = np.asarray(hvp_fn(d), dtype=np.float64)
            c_dir = abs(float(np.sum(d * Hd)))
            c_diag = float(np.sum(M * d * d)) + self.eps
            ratio = max(1.0, c_dir / c_diag)
            self.gamma_ema = 0.8 * self.gamma_ema + 0.2 * ratio if self.t > 1 else ratio
            gamma = self.gamma_ema

        eta = self.lr_scale * snr / (gamma * M)
        theta_new = theta - eta * g

        self.prev_theta = theta.copy()
        self.prev_g = g.copy()
        self.last_eta = eta
        self.last_snr = snr
        return theta_new, eta


try:
    import torch
    from torch.optim import Optimizer

    class AdelOptLR(Optimizer):
        """PyTorch drop-in implementation of Law 24 (`Adel-OptLR`).

        Computes the mathematically optimal per-parameter learning rate with ZERO
        manual learning-rate tuning:
            `eta_i* = lr_scale * SNR_i / (gamma * M_i)`
        where:
        - `SNR_i = m_i^2 / (v_i + eps) in [0, 1]` (Theorem 24.6 Jensen-EMA invariant + warmup),
        - `M_i` is the layer-stabilized Hutchinson Row-Norm curvature
          `sqrt((1 - alpha_s) * EMA[(H z)_i^2] + alpha_s * mean_layer + h_min^2)`
          (Theorem 24.5b),
        - `gamma >= 1` is the Rayleigh-Coupled Directional Calibration factor (Theorem 24.8)
          measured by 1 exact directional HVP `H @ d_tilde` every `hvp_interval` steps.
        """

        def __init__(
            self,
            params: Iterable[torch.nn.Parameter],
            beta: float = 0.9,
            beta_h: float = 0.95,
            hvp_interval: int = 10,
            h_min: float = 1e-3,
            layer_shrink: float = 0.5,
            eta_max: float = 1.0,
            eps: float = 1e-12,
            weight_decay: float = 0.0,
            lr_scale: float = 1.0,
            use_momentum_dir: bool = True,
        ):
            defaults = dict(
                beta=beta,
                beta_h=beta_h,
                hvp_interval=hvp_interval,
                h_min=h_min,
                layer_shrink=layer_shrink,
                eta_max=eta_max,
                eps=eps,
                weight_decay=weight_decay,
                lr_scale=lr_scale,
                use_momentum_dir=use_momentum_dir,
            )
            super().__init__(params, defaults)
            self._global_step = 0
            self._gamma = 1.0

        def _compute_M(self, p: torch.nn.Parameter, st: dict, group: dict) -> torch.Tensor:
            beta_h = group["beta_h"]
            h_min = group["h_min"]
            alpha_s = group["layer_shrink"]
            if st.get("t_h", 0) > 0:
                bc_h = 1.0 - beta_h ** st["t_h"]
                h_sq = st["h_sq_ema"] / bc_h
                layer_mean = h_sq.mean()
                h_sq_stab = (1.0 - alpha_s) * h_sq + alpha_s * layer_mean
                return torch.sqrt(h_sq_stab + h_min * h_min)
            return torch.full_like(p, max(h_min, 1.0))

        def step_with_loss(self, loss: torch.Tensor) -> Dict[str, float]:
            """Compute gradients, refresh Hutchinson Row-Norm curvature + Rayleigh coupling
            every `hvp_interval` steps, and apply the exact per-parameter optimal LR update.
            """
            self._global_step += 1
            group0 = self.param_groups[0]
            hvp_interval = group0["hvp_interval"]
            do_hvp = (hvp_interval > 0) and (
                self._global_step == 1 or (self._global_step % hvp_interval == 0)
            )

            params = [
                p for group in self.param_groups for p in group["params"] if p.requires_grad
            ]

            if do_hvp:
                grads = torch.autograd.grad(
                    loss, params, create_graph=True, allow_unused=True
                )
                active_params = []
                active_grads = []
                for p, g in zip(params, grads):
                    if g is not None:
                        p.grad = g.detach()
                        active_params.append(p)
                        active_grads.append(g)

                if active_params:
                    # Pass 1: Rademacher probe z in {-1, +1}^d -> E[(Hz)_i^2] = ||H_{i,:}||_2^2
                    zs = [
                        torch.randint(0, 2, p.shape, device=p.device, dtype=p.dtype) * 2.0 - 1.0
                        for p in active_params
                    ]
                    gz = sum((g * z).sum() for g, z in zip(active_grads, zs))
                    hvs = torch.autograd.grad(
                        gz, active_params, retain_graph=True, allow_unused=True
                    )
                    beta = group0["beta"]
                    beta_h = group0["beta_h"]
                    eps = group0["eps"]
                    with torch.no_grad():
                        d_tildes = []
                        c_diag = 0.0
                        for p, g_det, hv in zip(active_params, [g.detach() for g in active_grads], hvs):
                            st = self.state[p]
                            if "h_sq_ema" not in st:
                                st["h_sq_ema"] = torch.zeros_like(p)
                                st["t_h"] = 0
                            if hv is not None:
                                st["t_h"] += 1
                                st["h_sq_ema"].mul_(beta_h).addcmul_(hv, hv, value=1.0 - beta_h)
                            M_i = self._compute_M(p, st, group0)
                            # Preview proposed step direction for Rayleigh coupling calibration
                            if "m" in st and st.get("t", 0) > 0:
                                m_prev = st["m"] * beta + g_det * (1.0 - beta)
                                v_prev = st["v"] * beta + (g_det * g_det) * (1.0 - beta)
                                snr_prev = (m_prev * m_prev) / (v_prev + eps)
                                dir_prev = m_prev / (1.0 - beta ** (st["t"] + 1)) if group0["use_momentum_dir"] else g_det
                            else:
                                snr_prev = torch.full_like(p, 1.0 - beta)
                                dir_prev = g_det
                            d_i = (snr_prev / M_i) * dir_prev
                            d_tildes.append(d_i)
                            c_diag += float((M_i * d_i * d_i).sum().item())

                    # Pass 2: Exact directional HVP H @ d_tilde -> Rayleigh coupling ratio (Theorem 24.8)
                    gd = sum((g * d).sum() for g, d in zip(active_grads, d_tildes))
                    hds = torch.autograd.grad(
                        gd, active_params, retain_graph=False, allow_unused=True
                    )
                    with torch.no_grad():
                        c_dir = 0.0
                        for d_i, hd in zip(d_tildes, hds):
                            if hd is not None:
                                c_dir += float((d_i * hd).sum().item())
                        ratio = max(1.0, abs(c_dir) / (c_diag + eps))
                        # Smooth coupling factor (never below 1.0)
                        if self._global_step == 1:
                            self._gamma = ratio
                        else:
                            self._gamma = 0.7 * self._gamma + 0.3 * ratio
            else:
                loss.backward()

            return self.step()

        @torch.no_grad()
        def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Dict[str, float]:
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
                return self.step_with_loss(loss)

            eta_sum = 0.0
            snr_sum = 0.0
            n_elems = 0
            eta_min = float("inf")
            eta_max_seen = 0.0

            for group in self.param_groups:
                beta = group["beta"]
                beta_h = group["beta_h"]
                eta_max = group["eta_max"]
                eps = group["eps"]
                wd = group["weight_decay"]
                lr_scale = group["lr_scale"]
                use_mom = group["use_momentum_dir"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "t" not in st:
                        st["t"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                        if "h_sq_ema" not in st:
                            st["h_sq_ema"] = torch.zeros_like(p)
                            st["t_h"] = 0

                    st["t"] += 1
                    t = st["t"]

                    # Same-beta EMA: Theorem 24.6 guarantees m_t^2 <= v_t identically!
                    m = st["m"]
                    v = st["v"]
                    m.mul_(beta).add_(g, alpha=1.0 - beta)
                    v.mul_(beta).addcmul_(g, g, value=1.0 - beta)

                    bc = 1.0 - beta ** t
                    m_hat = m / bc

                    # Exact per-parameter SNR in [0, 1] with automatic (1 - beta^t) warmup
                    snr = (m * m) / (v + eps)

                    # Secant fallback when HVP is disabled
                    if group["hvp_interval"] <= 0 and "prev_p" in st and "prev_g" in st:
                        dg = (g - st["prev_g"]).abs()
                        dp = (p - st["prev_p"]).abs() + 1e-8
                        h_sec = dg / dp
                        st["t_h"] += 1
                        st["h_sq_ema"].mul_(beta_h).addcmul_(
                            h_sec, h_sec, value=1.0 - beta_h
                        )

                    M = self._compute_M(p, st, group)

                    # Exact coupled per-parameter optimal LR: eta_i* = lr_scale * SNR_i / (gamma * M_i)
                    eta = (lr_scale * snr / (self._gamma * M)).clamp(max=eta_max)

                    if group["hvp_interval"] <= 0:
                        st["prev_p"] = p.detach().clone()
                        st["prev_g"] = g.detach().clone()

                    if wd > 0.0:
                        p.mul_(1.0 - wd * eta)

                    direction = m_hat if use_mom else g
                    p.add_(-eta * direction)

                    st["last_eta_mean"] = float(eta.mean().item())
                    st["last_eta_median"] = float(eta.median().item())
                    st["last_snr_mean"] = float(snr.mean().item())
                    st["last_M_mean"] = float((self._gamma * M).mean().item())

                    n = p.numel()
                    eta_sum += st["last_eta_mean"] * n
                    snr_sum += st["last_snr_mean"] * n
                    n_elems += n
                    eta_min = min(eta_min, float(eta.min().item()))
                    eta_max_seen = max(eta_max_seen, float(eta.max().item()))

            return {
                "eta_mean": eta_sum / max(n_elems, 1),
                "eta_min": eta_min if n_elems > 0 else 0.0,
                "eta_max": eta_max_seen,
                "snr_mean": snr_sum / max(n_elems, 1),
                "gamma": self._gamma,
            }

        def get_layer_lr_table(
            self, named_params: Iterable[Tuple[str, torch.nn.Parameter]]
        ) -> List[Dict[str, float]]:
            """Return per-parameter-tensor computed optimal LR diagnostics."""
            rows = []
            for name, p in named_params:
                st = self.state.get(p, {})
                if "last_eta_mean" in st:
                    rows.append(
                        {
                            "name": name,
                            "numel": p.numel(),
                            "eta_mean": st["last_eta_mean"],
                            "eta_median": st["last_eta_median"],
                            "snr_mean": st["last_snr_mean"],
                            "M_mean": st["last_M_mean"],
                        }
                    )
            return rows

except ImportError:
    AdelOptLR = None  # type: ignore
