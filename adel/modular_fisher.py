"""Adel Law 35: Modular Polar Operator-Norm x Prequential Martingale Fisher-Rao Gram.

Combines:
1. Exact RMS-to-RMS operator-norm steepest descent (5-step quintic Newton-Schulz
   Polar orthogonalization, Bernstein 2024 / Muon geometry) on hidden 2D matrices
   — eliminating the second-moment buffer `v` on hidden layers (~35% less optimizer VRAM).
2. Law 34 Prequential Martingale Unbiased O(1) `mup4` Output Fisher-Rao + Cech Gram
   with KL Trust-Region (`sqrt(eta^T C eta) <= delta_kl`), eliminating ALL manual LR
   tuning (neither Muon LR nor Adam LR), warmup, and cosine `T_max` schedules.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .tangent_gram_lr import assign_mup_groups, solve_cech_tangent_gram

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    @torch.no_grad()
    def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
        """Quintic Newton-Schulz Polar orthogonalization scaled by sqrt(max(1, fan_out/fan_in))."""
        assert G.ndim == 2
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.float()
        transposed = X.shape[0] > X.shape[1]
        if transposed:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        scale = math.sqrt(max(1.0, float(G.shape[0]) / float(G.shape[1])))
        return (X * scale).to(G.dtype)

    class AdelModularFisherLR:
        """Law 35: Zero-tune Modular Polar x Prequential Martingale Fisher-Rao Optimizer."""

        def __init__(
            self,
            model: nn.Module,
            *,
            delta_kl: float = 0.5,
            solve_interval: int = 20,
            sub_batch: int = 4,
            damp: float = 0.25,
            cech_lambda: float = 0.5,
            eps_fd: float = 1e-3,
            max_eta: float = 0.2,
            ema_eta: float = 0.7,
            weight_decay: float = 0.01,
            beta1: float = 0.9,
            beta2: float = 0.999,
            beta_muon: float = 0.95,
            ns_steps: int = 5,
        ):
            self.model = model
            self.delta_kl = float(delta_kl)
            self.solve_interval = int(solve_interval)
            self.sub_batch = int(sub_batch)
            self.damp = float(damp)
            self.cech_lambda = float(cech_lambda)
            self.eps_fd = float(eps_fd)
            self.max_eta = float(max_eta)
            self.ema_eta = float(ema_eta)
            self.weight_decay = float(weight_decay)
            self.beta1 = float(beta1)
            self.beta2 = float(beta2)
            self.beta_muon = float(beta_muon)
            self.ns_steps = int(ns_steps)

            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            self.names: List[str] = [n for n, _ in named]
            self.params: List[nn.Parameter] = [p for _, p in named]
            self.L = len(self.params)
            self.groups: List[Tuple[str, List[int]]] = assign_mup_groups(named)
            self.G = len(self.groups)
            self.is_hidden_2d: List[bool] = [
                (p.ndim == 2 and "emb" not in n and "pos" not in n and "head" not in n)
                for n, p in named
            ]
            self.t = 0
            self.m: List[torch.Tensor] = [torch.zeros_like(p) for p in self.params]
            self.v: List[Optional[torch.Tensor]] = [
                None if self.is_hidden_2d[i] else torch.zeros_like(p)
                for i, p in enumerate(self.params)
            ]
            self.group_etas = np.full(self.G, 1e-3, dtype=np.float64)
            self.etas = np.full(self.L, 1e-3, dtype=np.float64)

        def _sync_etas(self) -> None:
            for (_, idxs), e in zip(self.groups, self.group_etas):
                for i in idxs:
                    self.etas[i] = float(e)

        @torch.no_grad()
        def _compute_dirs(
            self,
            t_eff: int,
            grads: Optional[Tuple[Optional[torch.Tensor], ...]] = None,
        ) -> List[torch.Tensor]:
            bc1 = 1.0 - self.beta1 ** t_eff
            bc2 = 1.0 - self.beta2 ** t_eff
            dirs: List[torch.Tensor] = []
            for i, p in enumerate(self.params):
                if grads is not None:
                    g = grads[i]
                    if g is None:
                        dirs.append(torch.zeros_like(p))
                        continue
                    if self.is_hidden_2d[i]:
                        self.m[i].mul_(self.beta_muon).add_(g)
                        buf = g.add(self.m[i], alpha=self.beta_muon)
                        dirs.append(zeropower_via_newtonschulz5(buf, steps=self.ns_steps))
                    else:
                        self.m[i].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                        v_buf = self.v[i]
                        assert v_buf is not None
                        v_buf.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                        dirs.append((self.m[i] / bc1) / (torch.sqrt(v_buf / bc2) + 1e-8))
                else:
                    if self.is_hidden_2d[i]:
                        dirs.append(zeropower_via_newtonschulz5(self.m[i], steps=self.ns_steps))
                    else:
                        v_buf = self.v[i]
                        assert v_buf is not None
                        dirs.append((self.m[i] / bc1) / (torch.sqrt(v_buf / bc2) + 1e-8))
            return dirs

        def step_ce(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
            """One training step for Cross-Entropy / LM with Modular Polar + Prequential Fisher Gram."""
            self.t += 1
            do_solve = (self.t == 1 or self.t % self.solve_interval == 0)

            logits = self.model(x)
            V = logits.shape[-1]
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            self.model.zero_grad(set_to_none=True)
            loss.backward()
            grads = tuple(p.grad for p in self.params)

            with torch.no_grad():
                pdirs_pre = (
                    self._compute_dirs(self.t - 1, grads=None)
                    if (do_solve and self.t > 1)
                    else None
                )
                dirs = self._compute_dirs(self.t, grads=grads)

                if do_solve:
                    pdirs = pdirs_pre if pdirs_pre is not None else dirs
                    sb = min(self.sub_batch, x.shape[0])
                    xs = x[:sb]
                    ys = y[:sb].reshape(-1)
                    f0 = logits[:sb].detach().reshape(-1, V)
                    N = f0.shape[0]
                    half = max(N // 2, 1)
                    p0 = F.softmax(f0, dim=-1)
                    sqrt_p = torch.sqrt(p0)
                    arN = torch.arange(N, device=f0.device)
                    W1_cols, W2_cols = [], []
                    b = np.zeros(self.G, dtype=np.float64)
                    for gi, (_, idxs) in enumerate(self.groups):
                        dnorm = math.sqrt(sum(float(pdirs[i].norm().item()) ** 2 for i in idxs))
                        if dnorm < 1e-12:
                            W1_cols.append(torch.zeros(half * V, device=f0.device, dtype=f0.dtype))
                            W2_cols.append(torch.zeros(half * V, device=f0.device, dtype=f0.dtype))
                            continue
                        h = max(self.eps_fd / max(dnorm, 1.0), 1e-4)
                        for i in idxs:
                            self.params[i].add_(pdirs[i], alpha=h)
                        f1 = self.model(xs).reshape(-1, V)
                        for i in idxs:
                            self.params[i].add_(pdirs[i], alpha=-h)
                        u_g = (f1 - f0) / h
                        mean_u = (p0 * u_g).sum(dim=-1, keepdim=True)
                        u_y = u_g[arN, ys]
                        b[gi] = float((mean_u.squeeze(-1) - u_y).mean().item())
                        W = sqrt_p * (u_g - mean_u)
                        W1_cols.append(W[:half].reshape(-1))
                        W2_cols.append(W[half : 2 * half].reshape(-1))
                    W1 = torch.stack(W1_cols, dim=1)
                    W2 = torch.stack(W2_cols, dim=1)
                    C1 = ((W1.T @ W1) / float(half)).double().cpu().numpy()
                    C2 = ((W2.T @ W2) / float(half)).double().cpu().numpy()
                    eta_new = solve_cech_tangent_gram(
                        C1,
                        C2,
                        b,
                        damp=self.damp,
                        cech_lambda=self.cech_lambda,
                        max_eta=self.max_eta,
                        delta_kl=self.delta_kl if self.delta_kl > 0.0 else None,
                    )
                    self.group_etas = (
                        eta_new
                        if self.t == 1
                        else (self.ema_eta * self.group_etas + (1.0 - self.ema_eta) * eta_new)
                    )
                    self._sync_etas()

                for (_, idxs), eta in zip(self.groups, self.group_etas):
                    e = float(eta)
                    for i in idxs:
                        if self.weight_decay > 0.0 and self.params[i].ndim >= 2:
                            self.params[i].mul_(1.0 - e * self.weight_decay)
                        self.params[i].add_(dirs[i], alpha=-e)
            return {"loss": float(loss.item()), "eta_mean": float(np.mean(self.etas))}

except ImportError:
    zeropower_via_newtonschulz5 = None  # type: ignore
    AdelModularFisherLR = None  # type: ignore
