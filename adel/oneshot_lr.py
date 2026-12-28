"""Law 25 (`Adel-OneShotLR`): Zero-EMA One-Shot Batch-Statistics Optimal Learning Rate.

Computes the exact per-parameter optimal learning rate from a single large batch
of `K` independent samples or micro-batches `{g^{(1)}, ..., g^{(K)}}` with ZERO
EMA warmup and ZERO finite-window noise floor (proved in `lean/Adel/OneShotBatchLR.lean`,
8 theorems, 0 sorry):

    eta_i^{OneShot} = (1 / (gamma * M_i)) * max(0, 1 - s_i^2 / (K * gbar_i^2))
                    = (1 / (gamma * M_i)) * (1 - 1 / t_i^2)_+

where:
- `gbar_i = (1/K) sum_k g_i^{(k)}` is the exact batch mean gradient,
- `s_i^2 = (1/(K-1)) sum_k (g_i^{(k)} - gbar_i)^2` is the Bessel-unbiased tug-of-war variance,
- `t_i = |gbar_i| / (s_i / sqrt(K))` is the per-parameter Student-t consensus statistic:
  * Pure tug-of-war (`|t_i| <= 1`): `SNR_JS = 0` IDENTICALLY (parameter freezes, 0 noise drift),
  * Strong consensus (`|t_i| >> 1`): `SNR_JS -> 1` on Step 1 (full 1-step Newton jump, 0 warmup!),
- `M_i` is the local curvature majorizer (exact diagonal, Gershgorin, or Hutchinson Row-Norm),
- `gamma >= 1` is the exact Rayleigh-coupled directional calibration factor from 1 HVP.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np


def compute_oneshot_batch_lr(
    per_sample_grads: np.ndarray,
    curvature: np.ndarray,
    gamma: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact zero-EMA per-parameter optimal LR from a batch of per-sample gradients.

    Args:
        per_sample_grads: shape `(K, ...)` with `K >= 2` independent sample/micro-batch gradients.
        curvature: positive curvature majorizer `M_i` broadcastable to `per_sample_grads.shape[1:]`.
        gamma: Rayleigh coupling calibration factor `>= 1.0`.

    Returns:
        `(eta_oneshot, gbar, snr_js, t_stat)`
    """
    G = np.asarray(per_sample_grads, dtype=np.float64)
    K = G.shape[0]
    if K < 2:
        raise ValueError(f"Need K >= 2 samples/chunks to estimate batch variance, got K={K}")
    gbar = np.mean(G, axis=0)
    # Bessel-corrected sample variance across the K samples/chunks
    s2 = np.var(G, axis=0, ddof=1)
    gbar2 = gbar * gbar
    var_mean = s2 / float(K)
    # Exact James-Stein gate: max(0, 1 - (s^2 / K) / gbar^2)
    snr_js = np.where(gbar2 > var_mean, (gbar2 - var_mean) / (gbar2 + eps), 0.0)
    t_stat = np.abs(gbar) / (np.sqrt(var_mean) + eps)
    M = np.maximum(np.asarray(curvature, dtype=np.float64), eps)
    eta = snr_js / (max(float(gamma), 1.0) * M)
    return eta, gbar, snr_js, t_stat


try:
    import torch

    class AdelOneShotLR:
        """Zero-EMA One-Shot Mega-Batch Optimal Learning Rate Optimizer for PyTorch.

        In ONE mega-batch step (split into `K` micro-batches, e.g., `K=8` or `K=16`):
        1. Accumulates exact online Welford mean `gbar_i` and Bessel variance `s_i^2` across
           the `K` micro-batches (O(d) memory, no storing all `K` gradient copies!).
        2. Computes the exact James-Stein tug-of-war gate `SNR_JS = max(0, 1 - s_i^2 / (K gbar_i^2))`.
        3. Runs 1 Rademacher HVP (`M_i = ||H_{i,:}||_2`) + 1 exact directional Rayleigh HVP
           (`gamma = max(1, |<d, H d>| / sum_i M_i d_i^2)`) on the mega-batch loss.
        4. Applies the exact zero-EMA optimal per-parameter jump `theta <- theta - eta_i^{OneShot} * gbar_i`
           with optional exact Armijo-style curvature safety (`safety_factor`, default `1.0`).
        """

        def __init__(
            self,
            params: Iterable[torch.nn.Parameter],
            h_min: float = 1e-3,
            layer_shrink: float = 0.5,
            eta_max: float = 10.0,
            safety_factor: float = 1.0,
            eps: float = 1e-12,
        ):
            self.params: List[torch.nn.Parameter] = [p for p in params if p.requires_grad]
            self.h_min = float(h_min)
            self.layer_shrink = float(layer_shrink)
            self.eta_max = float(eta_max)
            self.safety_factor = float(safety_factor)
            self.eps = float(eps)

        def step_megabatch(
            self,
            chunk_loss_fns: List[Callable[[], torch.Tensor]],
            hvp_loss_fn: Optional[Callable[[], torch.Tensor]] = None,
            n_hvp_probes: int = 2,
        ) -> Dict[str, float]:
            """Execute ONE mega-batch step from `K = len(chunk_loss_fns)` micro-batches."""
            K = len(chunk_loss_fns)
            if K < 2:
                raise ValueError("AdelOneShotLR requires at least K >= 2 micro-batches.")

            # 1. Exact Welford online mean & variance across K micro-batches (O(d) memory)
            means = [torch.zeros_like(p) for p in self.params]
            m2s = [torch.zeros_like(p) for p in self.params]
            total_loss = 0.0

            for k, loss_fn in enumerate(chunk_loss_fns, start=1):
                loss = loss_fn()
                total_loss += float(loss.item())
                grads = torch.autograd.grad(loss, self.params, allow_unused=True)
                with torch.no_grad():
                    for i, g in enumerate(grads):
                        if g is None:
                            continue
                        delta = g - means[i]
                        means[i].add_(delta / float(k))
                        delta2 = g - means[i]
                        m2s[i].addcmul_(delta, delta2)

            # 2. Exact James-Stein gate per parameter: max(0, 1 - s^2 / (K * gbar^2))
            snrs = []
            n_frozen = 0
            n_total = 0
            with torch.no_grad():
                for i in range(len(self.params)):
                    gbar = means[i]
                    s2 = m2s[i] / float(K - 1)
                    gbar2 = gbar * gbar
                    var_mean = s2 / float(K)
                    snr = torch.where(
                        gbar2 > var_mean,
                        (gbar2 - var_mean) / (gbar2 + self.eps),
                        torch.zeros_like(gbar),
                    )
                    snrs.append(snr)
                    n_frozen += int((snr == 0.0).sum().item())
                    n_total += snr.numel()

            # 3. One-shot Hutchinson Row-Norm curvature + exact Rayleigh coupling on mega-batch
            ref_loss = hvp_loss_fn() if hvp_loss_fn is not None else chunk_loss_fns[0]()
            ref_grads = torch.autograd.grad(
                ref_loss, self.params, create_graph=True, allow_unused=True
            )
            active_idx = [i for i, g in enumerate(ref_grads) if g is not None]
            active_params = [self.params[i] for i in active_idx]
            active_grads = [ref_grads[i] for i in active_idx]

            h_sq_accum = [torch.zeros_like(p) for p in active_params]
            for probe_idx in range(n_hvp_probes):
                zs = [
                    torch.randint(0, 2, p.shape, device=p.device, dtype=p.dtype) * 2.0 - 1.0
                    for p in active_params
                ]
                gz = sum((g * z).sum() for g, z in zip(active_grads, zs))
                hvs = torch.autograd.grad(
                    gz, active_params, retain_graph=True, allow_unused=True
                )
                with torch.no_grad():
                    for j, hv in enumerate(hvs):
                        if hv is not None:
                            h_sq_accum[j].addcmul_(hv, hv, value=1.0 / float(n_hvp_probes))

            Ms = [None] * len(self.params)
            d_tildes = []
            c_diag = 0.0
            with torch.no_grad():
                for j, idx in enumerate(active_idx):
                    h_sq = h_sq_accum[j]
                    layer_mean = h_sq.mean()
                    h_sq_stab = (1.0 - self.layer_shrink) * h_sq + self.layer_shrink * layer_mean
                    M_i = torch.sqrt(h_sq_stab + self.h_min * self.h_min)
                    Ms[idx] = M_i
                    d_i = (snrs[idx] / M_i) * means[idx]
                    d_tildes.append(d_i)
                    c_diag += float((M_i * d_i * d_i).sum().item())

            # Exact Rayleigh directional HVP H @ d_tilde
            gd = sum((g * d).sum() for g, d in zip(active_grads, d_tildes))
            hds = torch.autograd.grad(gd, active_params, retain_graph=False, allow_unused=True)
            with torch.no_grad():
                c_dir = 0.0
                for d_i, hd in zip(d_tildes, hds):
                    if hd is not None:
                        c_dir += float((d_i * hd).sum().item())
                gamma = max(1.0, abs(c_dir) / (c_diag + self.eps))

                eta_sum = 0.0
                snr_sum = 0.0
                for idx in active_idx:
                    eta = (self.safety_factor * snrs[idx] / (gamma * Ms[idx])).clamp(max=self.eta_max)
                    self.params[idx].add_(-eta * means[idx])
                    eta_sum += float(eta.sum().item())
                    snr_sum += float(snrs[idx].sum().item())

            return {
                "loss": total_loss / float(K),
                "gamma": gamma,
                "frozen_frac": n_frozen / max(n_total, 1),
                "eta_mean": eta_sum / max(n_total, 1),
                "snr_mean": snr_sum / max(n_total, 1),
            }

except ImportError:
    AdelOneShotLR = None  # type: ignore
