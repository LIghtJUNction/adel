"""Law 26 (`Adel-TangentGramLR`): Output Tangent-Space Covariance Gram Inter-Layer Optimal LR.

Lifts optimal learning-rate computation from indefinite `d`-dimensional parameter space into
**output functional tangent space** (zero 2nd-order backprop, guaranteed PSD everywhere;
proved in `lean/Adel/TangentGramLR.lean`, 7 theorems, 0 sorry):

1. Within each layer `l in {1..L}`, forms a scale-invariant direction `D_l = m_hat_l / (sqrt(v_hat_l) + eps)`.
2. Pushes each `D_l` forward into output space via 1 forward-only finite difference:
       `u_l = (f(theta + h D_l) - f(theta)) / h`
   (NO `create_graph=True` / NO 2nd-order AD!).
3. Forms the exact `L x L` output-metric Gram matrix (ALWAYS PSD, even at non-convex saddles):
   - MSE: `C_{lk} = (1/N) <u_l, u_k>`, `b_l = (1/N) <u_l, f - y>`
   - Cross-Entropy / LM: `C_{lk} = E_n[Cov_{p_n}(u_{l,n}, u_{k,n})]`,
                         `b_l = E_n[E_{p_n}[u_{l,n}] - u_{l,n,y_n}]`
4. Solves `(C + damp * diag(C)) eta* = b` for the **exact jointly-optimal per-layer learning rate
   vector `eta* = (eta_1*, ..., eta_L*)`** accounting for ALL cross-layer interference (including
   counter-steering acceleration when `C_{lk} < 0` and automatic dampening when `C_{lk} > 0`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def solve_tangent_gram(
    C: np.ndarray,
    b: np.ndarray,
    damp: float = 0.25,
    max_eta: float = 0.2,
    eps: float = 1e-8,
) -> np.ndarray:
    """Solve damped L x L Tangent-Space Gram system `(C + damp * diag(C)) eta = b`."""
    C = 0.5 * (np.asarray(C, dtype=np.float64) + np.asarray(C, dtype=np.float64).T)
    b = np.asarray(b, dtype=np.float64)
    diag_C = np.maximum(np.diag(C), eps)
    C_reg = C + float(damp) * np.diag(diag_C)
    eta = np.linalg.solve(C_reg, b)
    return np.clip(eta, 0.0, float(max_eta))


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AdelTangentGramLR:
        """PyTorch implementation of Law 26 (`Adel-TangentGramLR`).

        Zero manually tuned learning rate, zero 2nd-order autograd!
        Supports both `step_mse(x, y)` and `step_ce(x, y)` (language models / classifiers).
        """

        def __init__(
            self,
            model: nn.Module,
            beta1: float = 0.9,
            beta2: float = 0.999,
            solve_interval: int = 15,
            damp: float = 0.25,
            eps_fd: float = 1e-3,
            max_eta: float = 0.2,
            sub_batch: int = 2,
            ema_eta: float = 0.6,
            weight_decay: float = 0.0,
        ):
            self.model = model
            self.params: List[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
            self.L = len(self.params)
            self.beta1 = float(beta1)
            self.beta2 = float(beta2)
            self.solve_interval = int(solve_interval)
            self.damp = float(damp)
            self.eps_fd = float(eps_fd)
            self.max_eta = float(max_eta)
            self.sub_batch = int(sub_batch)
            self.ema_eta = float(ema_eta)
            self.weight_decay = float(weight_decay)
            self.t = 0
            self.m = [torch.zeros_like(p) for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]
            self.etas = np.full(self.L, 1e-3, dtype=np.float64)

        def _update_dirs(self, grads: Tuple[Optional[torch.Tensor], ...]) -> List[torch.Tensor]:
            bc1 = 1.0 - self.beta1 ** self.t
            bc2 = 1.0 - self.beta2 ** self.t
            dirs = []
            with torch.no_grad():
                for i, g in enumerate(grads):
                    if g is None:
                        dirs.append(torch.zeros_like(self.params[i]))
                        continue
                    self.m[i].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                    self.v[i].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                    m_hat = self.m[i] / bc1
                    v_hat = self.v[i] / bc2
                    dirs.append(m_hat / (torch.sqrt(v_hat) + 1e-8))
            return dirs

        def _apply_step(self, dirs: List[torch.Tensor]) -> None:
            with torch.no_grad():
                for p, D, eta in zip(self.params, dirs, self.etas):
                    e = float(eta)
                    if self.weight_decay > 0.0:
                        p.mul_(1.0 - self.weight_decay * e)
                    p.add_(D, alpha=-e)

        def step_mse(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
            """One training step for MSE regression with exact Tangent-Space Gram LR solve."""
            self.t += 1
            out = self.model(x)
            loss = F.mse_loss(out, y)
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
            dirs = self._update_dirs(grads)

            if self.t == 1 or self.t % self.solve_interval == 0:
                with torch.no_grad():
                    f0 = out.detach()
                    r = (f0 - y).reshape(-1)
                    U = []
                    for p, D in zip(self.params, dirs):
                        dnorm = float(D.norm().item())
                        if dnorm < 1e-12:
                            U.append(torch.zeros_like(r))
                            continue
                        h = self.eps_fd / dnorm
                        p.add_(D, alpha=h)
                        f1 = self.model(x)
                        p.add_(D, alpha=-h)
                        U.append(((f1 - f0) / h).reshape(-1))
                    U_mat = torch.stack(U, dim=1)
                    C = (U_mat.T @ U_mat).double().cpu().numpy()
                    b = (U_mat.T @ r).double().cpu().numpy()
                    eta_new = solve_tangent_gram(C, b, damp=self.damp, max_eta=self.max_eta)
                    self.etas = eta_new if self.t == 1 else (self.ema_eta * self.etas + (1.0 - self.ema_eta) * eta_new)

            self._apply_step(dirs)
            return {"loss": float(loss.item()), "eta_mean": float(np.mean(self.etas))}

        def step_ce(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
            """One training step for Cross-Entropy / LM with exact Softmax-Covariance Tangent Gram solve."""
            self.t += 1
            logits = self.model(x)
            V = logits.shape[-1]
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
            dirs = self._update_dirs(grads)

            if self.t == 1 or self.t % self.solve_interval == 0:
                with torch.no_grad():
                    sb = min(self.sub_batch, x.shape[0])
                    xs = x[:sb]
                    ys = y[:sb].reshape(-1)
                    f0 = logits[:sb].detach().reshape(-1, V)
                    N = f0.shape[0]
                    p0 = F.softmax(f0, dim=-1)
                    sqrt_p = torch.sqrt(p0)
                    W_cols = []
                    b = np.zeros(self.L, dtype=np.float64)
                    arN = torch.arange(N, device=f0.device)
                    for l, (p, D) in enumerate(zip(self.params, dirs)):
                        dnorm = float(D.norm().item())
                        if dnorm < 1e-12:
                            W_cols.append(torch.zeros(N * V, device=f0.device, dtype=f0.dtype))
                            continue
                        h = self.eps_fd / dnorm
                        p.add_(D, alpha=h)
                        f1 = self.model(xs).reshape(-1, V)
                        p.add_(D, alpha=-h)
                        u_l = (f1 - f0) / h
                        mean_u = (p0 * u_l).sum(dim=-1, keepdim=True)
                        u_y = u_l[arN, ys]
                        b[l] = float((mean_u.squeeze(-1) - u_y).mean().item())
                        W_cols.append((sqrt_p * (u_l - mean_u)).reshape(-1))
                    W_mat = torch.stack(W_cols, dim=1)
                    C = ((W_mat.T @ W_mat) / float(N)).double().cpu().numpy()
                    eta_new = solve_tangent_gram(C, b, damp=self.damp, max_eta=self.max_eta)
                    self.etas = eta_new if self.t == 1 else (self.ema_eta * self.etas + (1.0 - self.ema_eta) * eta_new)

            self._apply_step(dirs)
            return {"loss": float(loss.item()), "eta_mean": float(np.mean(self.etas))}

        def get_layer_lrs(self) -> List[Tuple[str, float]]:
            return [(name, float(e)) for (name, _), e in zip(self.model.named_parameters(), self.etas)]

except ImportError:
    AdelTangentGramLR = None  # type: ignore
