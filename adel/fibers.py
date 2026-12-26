"""
adel/fibers.py — Self-Contained Reference Implementations of Adel's Core Mathematical Fibers
=============================================================================================
Zero external dependencies beyond NumPy. Every architecture implements exact analytic
backpropagation (including complex Wirtinger AD for U(4)) audited by verify.py against
central finite differences.
"""

import math
import numpy as np


# ==============================================================================
# 1. Pure-Integer B4/D4 Weyl-Root Reflections (Law 7 — 0 mults, entries in {-1,0,1})
# ==============================================================================
def build_b4_integer_reflections():
    """17 exact integer orthogonal reflections in {-1, 0, +1}^{4x4} (H^T H = I, H^2 = I)."""
    mats = [np.eye(4, dtype=np.float64)]
    for i in range(4):
        H = np.eye(4, dtype=np.float64)
        H[i, i] = -1.0
        mats.append(H)
    for i in range(4):
        for j in range(i + 1, 4):
            for sgn in (1.0, -1.0):
                H = np.eye(4, dtype=np.float64)
                H[i, i] = 0.0; H[j, j] = 0.0
                H[i, j] = -sgn; H[j, i] = -sgn
                mats.append(H)
    return np.stack(mats, axis=0)


# ==============================================================================
# 2. Odd-Block Cartan-Dieudonne Weyl Fiber SO(2m+1)^B (Laws 5 & 6)
# ==============================================================================
class OddBlockWeylFiber:
    """
    Linear-time O(D) non-Abelian orthogonal fiber with odd block dimension d=5
    so O(4) embeds faithfully into SO(5) via M |-> diag(M, det M).
    """
    def __init__(self, n_tokens=8, B=4, d=5, K=4, n_classes=5, rng=None):
        self.n_tokens = n_tokens; self.B = B; self.d = d; self.K = K
        self.V = rng.normal(0, 0.6, (n_tokens, B, K, d))
        self.z0 = rng.normal(0, 1.0, (B, d))
        self.z0 /= np.linalg.norm(self.z0, axis=-1, keepdims=True)
        self.W_out = rng.normal(0, math.sqrt(1.0 / (B * d)), (B * d, n_classes))
        self.b_out = np.zeros(n_classes)
        self.params = [self.V, self.z0, self.W_out, self.b_out]

    def forward(self, toks):
        N, L = toks.shape
        z = np.broadcast_to(self.z0[None], (N, self.B, self.d)).copy()
        zs = np.empty((N, L, self.B * self.d))
        steps = []
        for t in range(L):
            tk = toks[:, t]
            step_k = []
            for k in range(self.K):
                v = self.V[tk, :, k, :]
                nv2 = np.sum(v * v, axis=-1, keepdims=True) + 1e-6
                dot = np.sum(z * v, axis=-1, keepdims=True)
                step_k.append((z.copy(), v, nv2, dot))
                z = z - (2.0 * dot / nv2) * v
            steps.append((tk, step_k))
            zs[:, t] = z.reshape(N, self.B * self.d)
        logits = zs @ self.W_out + self.b_out
        self._c = (toks, zs, steps)
        return logits

    def backward(self, dlogits):
        toks, zs, steps = self._c
        N, L, _ = dlogits.shape
        dW = zs.reshape(-1, self.B * self.d).T @ dlogits.reshape(-1, dlogits.shape[-1])
        db = np.sum(dlogits, axis=(0, 1))
        dzs = (dlogits @ self.W_out.T).reshape(N, L, self.B, self.d)
        dV = np.zeros_like(self.V)
        dz = np.zeros((N, self.B, self.d))
        for t in range(L - 1, -1, -1):
            dz = dz + dzs[:, t]
            tk, step_k = steps[t]
            for k in range(self.K - 1, -1, -1):
                zin, v, nv2, dot = step_k[k]
                dz_v = np.sum(dz * v, axis=-1, keepdims=True)
                c = 2.0 / nv2
                dv = -c * (dot * dz + dz_v * zin) + (2.0 * c * dot * dz_v / nv2) * v
                np.add.at(dV, (tk, slice(None), k, slice(None)), dv)
                dz = dz - c * dz_v * v
        return [dV, np.sum(dz, axis=0), dW, db]


# ==============================================================================
# 3. Unitary-Polar Adel-TTT for Quantum Group U(4) (Law 10, 73 real params)
# ==============================================================================
class UnitaryPolarTTT:
    """
    Single-forward-pass in-context compiler for unseen 2-qubit unitary gates U_a in U(4).
    Uses covariant unitary frame W_fib in U(4), Hermitian Delta-rule preconditioning,
    and complex Newton-Schulz Polar Retraction M <- 0.5 * M (3I - M^dagger M).
    """
    def __init__(self, n_actions=4, d=4, T_delta=10, n_ns=12, rng=None):
        self.A = n_actions; self.d = d; self.T_delta = T_delta; self.n_ns = n_ns
        self.Wr = rng.normal(0, 0.5, (d, d))
        self.Wi = rng.normal(0, 0.5, (d, d))
        self.log_eta = np.array([math.log(0.85)])
        self.Or = rng.normal(0, math.sqrt(0.5 / d), (d, d))
        self.Oi = rng.normal(0, math.sqrt(0.5 / d), (d, d))
        self.br = np.zeros(d); self.bi = np.zeros(d)
        self.params = [self.Wr, self.Wi, self.log_eta, self.Or, self.Oi, self.br, self.bi]

    @staticmethod
    def _dag(M): return np.conj(M.swapaxes(-1, -2))

    def cns_fwd(self, M_raw, n_it):
        fr = np.sqrt(np.sum(M_raw.real ** 2 + M_raw.imag ** 2, axis=(-1, -2), keepdims=True) + 1e-8)
        M = M_raw / fr
        I = np.eye(M_raw.shape[-1], dtype=np.complex128)
        traj = [M]
        for _ in range(n_it):
            M = 0.5 * (M @ (3.0 * I - self._dag(M) @ M))
            traj.append(M)
        return M, (fr, traj, n_it)

    def _cns_bwd(self, gQ, cache):
        fr, traj, n_it = cache
        I = np.eye(gQ.shape[-1], dtype=np.complex128)
        gM = gQ
        for k in range(n_it - 1, -1, -1):
            M = traj[k]; Md = self._dag(M)
            B = 3.0 * I - Md @ M
            gM_p1 = 0.5 * (gM @ self._dag(B))
            gB = 0.5 * (Md @ gM)
            gM = gM_p1 - (M @ (gB + self._dag(gB)))
        M0 = traj[0]
        dot = np.sum(gM.real * M0.real + gM.imag * M0.imag, axis=(-1, -2), keepdims=True)
        return (gM - M0 * dot) / fr

    def forward(self, da, di, do, s0, qa):
        N, Nd = da.shape; Lq = qa.shape[1]; d = self.d
        di_c = di[..., :d] + 1j * di[..., d:]
        do_c = do[..., :d] + 1j * do[..., d:]
        s0_c = s0[..., :d] + 1j * s0[..., d:]
        Wf, wc = self.cns_fwd(self.Wr + 1j * self.Wi, n_it=8)
        psi = di_c @ Wf.T; phi = do_c @ Wf.T
        oh = np.zeros((N, Nd, self.A)); oh[np.arange(N)[:, None], np.arange(Nd)[None, :], da] = 1.0
        C = np.einsum("nma,nmi,nmj->naij", oh, phi, np.conj(psi))
        G = np.einsum("nma,nmi,nmj->naij", oh, psi, np.conj(psi))
        eta = float(np.clip(np.exp(self.log_eta[0]), 1e-3, 1.4))
        trG = np.sum(np.diagonal(G, axis1=-2, axis2=-1).real, axis=-1, keepdims=True)[..., None] + 1e-6
        ee = eta / trG
        Ac = np.zeros_like(C); dt = [Ac]
        for _ in range(self.T_delta):
            Ac = Ac + ee * (C - Ac @ G); dt.append(Ac)
        Q, nsc = self.cns_fwd(Ac, n_it=self.n_ns)
        z = s0_c @ Wf.T; zs = np.empty((N, Lq, d), dtype=np.complex128); zp = []
        for t in range(Lq):
            Qt = Q[np.arange(N), qa[:, t]]; zp.append((z, Qt))
            z = (Qt @ z[..., None])[..., 0]; zs[:, t] = z
        O_c = self.Or + 1j * self.Oi
        out_c = zs @ O_c + (self.br + 1j * self.bi)
        self._c = (da, di_c, do_c, s0_c, qa, Wf, wc, psi, phi, C, G, trG, eta, ee, dt, Q, nsc, zp, zs, O_c)
        return np.concatenate([out_c.real, out_c.imag], axis=-1)

    def backward(self, dout):
        (da, di_c, do_c, s0_c, qa, Wf, wc, psi, phi, C, G, trG, eta, ee, dt, Q, nsc, zp, zs, O_c) = self._c
        N, Lq, _ = dout.shape; d = self.d
        g_out = dout[..., :d] + 1j * dout[..., d:]
        gO = np.conj(zs.reshape(-1, d)).T @ g_out.reshape(-1, d)
        gb = np.sum(g_out, axis=(0, 1))
        gzs = g_out @ self._dag(O_c)
        gQ = np.zeros_like(Q); gz = np.zeros((N, d), dtype=np.complex128)
        for t in range(Lq - 1, -1, -1):
            gz = gz + gzs[:, t]; zin, Qt = zp[t]
            np.add.at(gQ, (np.arange(N), qa[:, t]), gz[:, :, None] * np.conj(zin)[:, None, :])
            gz = (self._dag(Qt) @ gz[..., None])[..., 0]
        gWf = gz.T @ np.conj(s0_c)
        gA = self._cns_bwd(gQ, nsc)
        gC = np.zeros_like(C); gG = np.zeros_like(G); gee = np.zeros_like(ee)
        for k in range(self.T_delta - 1, -1, -1):
            Ak = dt[k]; res = C - Ak @ G
            gee += np.sum(gA.real * res.real + gA.imag * res.imag, axis=(-1, -2), keepdims=True)
            gR = gA * ee; gC += gR; gG -= self._dag(Ak) @ gR; gA = gA - gR @ self._dag(G)
        dle = np.zeros_like(self.log_eta)
        if 1e-3 < math.exp(self.log_eta[0]) < 1.4: dle[0] = float(np.sum(gee / trG)) * eta
        gG += (-gee * eta / (trG * trG)) * np.eye(d, dtype=np.complex128)
        gCm = gC[np.arange(N)[:, None], da]; gGm = gG[np.arange(N)[:, None], da]
        gphi = (gCm @ psi[..., None])[..., 0]
        gpsi = (self._dag(gCm) @ phi[..., None])[..., 0] + ((gGm + self._dag(gGm)) @ psi[..., None])[..., 0]
        gWf += gphi.reshape(-1, d).T @ np.conj(do_c.reshape(-1, d)) + gpsi.reshape(-1, d).T @ np.conj(di_c.reshape(-1, d))
        gW_raw = self._cns_bwd(gWf, wc)
        return [gW_raw.real, gW_raw.imag, dle, gO.real, gO.imag, gb.real, gb.imag]


# ==============================================================================
# 4. Symplectic-Adel Sp(2n) Fiber (Law 12 — Exact J_f^T J J_f = J Conservation)
# ==============================================================================
class SymplecticAdelFiber:
    """Separable unbounded softplus^2 potential shear-splitting integrator strictly in Sp(2n)."""
    def __init__(self, n_dof=2, H=24, n_sub=2, dt=0.1, rng=None):
        self.n = n_dof; self.H = H; self.n_sub = n_sub; self.h = dt / n_sub
        sc = math.sqrt(1.0 / n_dof)
        self.Wq = rng.normal(0, sc, (n_dof, H)); self.bq = np.zeros(H)
        self.aq = rng.normal(0, 0.25 / math.sqrt(H), (H,))
        self.Wp = rng.normal(0, sc, (n_dof, H)); self.bp = np.zeros(H)
        self.ap = rng.normal(0, 0.25 / math.sqrt(H), (H,))
        self.log_k = np.zeros(n_dof); self.log_m = np.zeros(n_dof)
        self.params = [self.Wq, self.bq, self.aq, self.Wp, self.bp, self.ap, self.log_k, self.log_m]

    @staticmethod
    def _sp_sig(z):
        sp = np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)
        sg = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return sp, sg

    def _grad_pot(self, x, W, b, a, log_lin):
        z = x @ W + b
        sp, sg = self._sp_sig(z)
        act = sp * sg
        return (act * a) @ W.T + np.exp(log_lin) * x, (x, z, sp, sg, act)

    def _grad_pot_bwd(self, dg, W, a, log_lin, c):
        x, z, sp, sg, act = c
        c_act = dg @ W
        dact = c_act * a
        # Exact second derivative d(sp*sg)/dz = sg^2 + sp*sg*(1-sg)
        dz = dact * (sg * sg + sp * sg * (1.0 - sg))
        dW = x.T @ dz + dg.T @ (act * a)
        db = np.sum(dz, axis=0)
        da = np.sum(c_act * act, axis=0)
        dx = dz @ W.T + np.exp(log_lin) * dg
        dlog = np.sum(dg * x, axis=0) * np.exp(log_lin)
        return dx, dW, db, da, dlog

    def step_fwd(self, q, p):
        h = self.h
        gq1, c1 = self._grad_pot(q, self.Wq, self.bq, self.aq, self.log_k)
        p_h = p - 0.5 * h * gq1
        gp, c2 = self._grad_pot(p_h, self.Wp, self.bp, self.ap, self.log_m)
        q_n = q + h * gp
        gq2, c3 = self._grad_pot(q_n, self.Wq, self.bq, self.aq, self.log_k)
        p_n = p_h - 0.5 * h * gq2
        return q_n, p_n, (c1, c2, c3)

    def forward(self, x0, L):
        q = x0[:, :self.n].copy(); p = x0[:, self.n:].copy()
        out = np.empty((x0.shape[0], L, 2 * self.n)); caches = []
        for t in range(L):
            sub_c = []
            for _ in range(self.n_sub):
                q, p, c = self.step_fwd(q, p); sub_c.append(c)
            caches.append(sub_c)
            out[:, t, :self.n] = q; out[:, t, self.n:] = p
        self._c = caches
        return out

    def backward(self, dout):
        L = dout.shape[1]; h = self.h
        grads = [np.zeros_like(pr) for pr in self.params]
        dq = np.zeros((dout.shape[0], self.n)); dp = np.zeros((dout.shape[0], self.n))
        for t in range(L - 1, -1, -1):
            dq = dq + dout[:, t, :self.n]; dp = dp + dout[:, t, self.n:]
            for c1, c2, c3 in reversed(self._c[t]):
                dx3, dWq3, dbq3, daq3, dlk3 = self._grad_pot_bwd(-0.5 * h * dp, self.Wq, self.aq, self.log_k, c3)
                dq = dq + dx3
                dx2, dWp, dbp, dap, dlm = self._grad_pot_bwd(h * dq, self.Wp, self.ap, self.log_m, c2)
                dp = dp + dx2
                dx1, dWq1, dbq1, daq1, dlk1 = self._grad_pot_bwd(-0.5 * h * dp, self.Wq, self.aq, self.log_k, c1)
                dq = dq + dx1
                grads[0] += dWq1 + dWq3; grads[1] += dbq1 + dbq3; grads[2] += daq1 + daq3
                grads[3] += dWp; grads[4] += dbp; grads[5] += dap
                grads[6] += dlk1 + dlk3; grads[7] += dlm
        return grads

    def verify_symplectic_jacobian(self, x0, eps=1e-6):
        D = 2 * self.n; Jf = np.zeros((D, D))
        for j in range(D):
            xp = x0.copy(); xp[0, j] += eps
            xm = x0.copy(); xm[0, j] -= eps
            Jf[:, j] = (self.forward(xp, 1)[0, 0] - self.forward(xm, 1)[0, 0]) / (2.0 * eps)
        I = np.eye(self.n); J = np.block([[np.zeros((self.n, self.n)), I], [-I, np.zeros((self.n, self.n))]])
        return float(np.max(np.abs(Jf.T @ J @ Jf - J))), float(abs(np.linalg.det(Jf) - 1.0))


# ==============================================================================
# 5. p-adic Full-Ball Ultrametric Attention (Law 9 — 4-Byte Core, 0% Hallucination)
# ==============================================================================
class PAdicFullBallAttention:
    """Non-Archimedean full-ball containment attention: P_full = prod_l c_l, V_p = P_full * sum_l s_l."""
    def __init__(self, V=4, n_classes=4, d_val=8, rng=None):
        self.V = V
        self.U_c = rng.normal(0, 0.5, (V, V))
        self.U_s = rng.normal(0, 0.5, (V, V))
        self.alpha = np.array([3.0]); self.beta = np.array([2.0])
        self.E_val = rng.normal(0, 0.4, (n_classes, d_val))
        self.W_out = rng.normal(0, math.sqrt(1.0 / d_val), (d_val, n_classes))
        self.b_out = np.zeros(n_classes)
        self.params = [self.U_c, self.U_s, self.alpha, self.beta, self.E_val, self.W_out, self.b_out]

    def forward(self, Qoh, Moh, Mv, tau=0.6):
        C = 1.0 / (1.0 + np.exp(-np.clip(self.U_c / tau, -25.0, 25.0)))
        S = 1.0 / (1.0 + np.exp(-np.clip(self.U_s / tau, -25.0, 25.0)))
        c = np.einsum("nla,ab,nklb->nkl", Qoh, C, Moh)
        s = np.einsum("nla,ab,nklb->nkl", Qoh, S, Moh)
        P_full = np.prod(c, axis=-1)
        sum_s = np.sum(s, axis=-1)
        eps = 1e-6
        log_c = np.sum(np.log(c + eps), axis=-1)
        scores = self.alpha[0] * (P_full * sum_s) + self.beta[0] * log_c
        e = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        attn = e / np.sum(e, axis=-1, keepdims=True)
        vals = self.E_val[Mv]
        ctx = np.einsum("nk,nkd->nd", attn, vals)
        logits = ctx @ self.W_out + self.b_out
        self._c = (Qoh, Moh, Mv, tau, C, S, c, s, P_full, sum_s, eps, log_c, attn, vals, ctx)
        return logits

    def backward(self, dlogits):
        Qoh, Moh, Mv, tau, C, S, c, s, P_full, sum_s, eps, log_c, attn, vals, ctx = self._c
        D = c.shape[-1]
        dW = ctx.T @ dlogits; db = np.sum(dlogits, axis=0)
        dctx = dlogits @ self.W_out.T
        dattn = np.einsum("nd,nkd->nk", dctx, vals)
        dvals = attn[:, :, None] * dctx[:, None, :]
        dEv = np.zeros_like(self.E_val); np.add.at(dEv, Mv, dvals)
        dsc = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True))
        da = np.array([float(np.sum(dsc * (P_full * sum_s)))])
        dbeta = np.array([float(np.sum(dsc * log_c))])
        dP = dsc * self.alpha[0] * sum_s
        dsum_s = dsc * self.alpha[0] * P_full
        pref = np.ones_like(c); suff = np.ones_like(c)
        for l in range(1, D): pref[:, :, l] = pref[:, :, l - 1] * c[:, :, l - 1]
        for l in range(D - 2, -1, -1): suff[:, :, l] = suff[:, :, l + 1] * c[:, :, l + 1]
        dc = dP[:, :, None] * (pref * suff) + (dsc * self.beta[0])[:, :, None] / (c + eps)
        ds = np.broadcast_to(dsum_s[:, :, None], s.shape)
        dC = np.einsum("nkl,nla,nklb->ab", dc, Qoh, Moh)
        dS = np.einsum("nkl,nla,nklb->ab", ds, Qoh, Moh)
        dUc = dC * C * (1.0 - C) / tau
        dUs = dS * S * (1.0 - S) / tau
        return [dUc, dUs, da, dbeta, dEv, dW, db]


# ==============================================================================
# 6. Scale-Invariant Flat-L1 Holonomy Verifier SO(5) (Law 12)
# ==============================================================================
class FlatL1HolonomyFiber:
    """Computes scale-invariant L1 geodesic holonomy total variation sum_e ||U_e psi_u - psi_v||_2."""
    def __init__(self, n_rel=8, d=5, K=4, T_steps=4, rng=None):
        self.d = d; self.K = K; self.T = T_steps
        self.V = rng.normal(0, 0.5, (n_rel, K, d))
        self.eta = np.array([0.4])
        self.w_sc = np.array([1.0]); self.b_sc = np.array([-0.5])
        self.params = [self.V, self.eta, self.w_sc, self.b_sc]

    def _build_U(self):
        I = np.eye(self.d)
        U = np.broadcast_to(I[None], (self.V.shape[0], self.d, self.d)).copy()
        h_list = []
        for k in range(self.K):
            v = self.V[:, k, :]
            nv2 = np.sum(v * v, axis=-1, keepdims=True) + 1e-6
            H = I[None] - (2.0 / nv2)[:, :, None] * (v[:, :, None] * v[:, None, :])
            h_list.append((U.copy(), v, nv2, H))
            U = H @ U
        return U, h_list

    def forward_graph(self, n_nodes, edges):
        U, h_list = self._build_U()
        psi = np.zeros((n_nodes, self.d)); psi[:, 0] = 1.0
        traj = []; eta = float(self.eta[0])
        u_idx = np.array([e[0] for e in edges]); v_idx = np.array([e[1] for e in edges])
        r_idx = np.array([e[2] for e in edges])
        Ue = U[r_idx]
        for _ in range(self.T):
            msg = np.zeros_like(psi)
            deg = np.zeros((n_nodes, 1))
            f_e = np.einsum("eij,ej->ei", Ue, psi[u_idx])
            b_e = np.einsum("eji,ej->ei", Ue, psi[v_idx])
            np.add.at(msg, v_idx, f_e); np.add.at(msg, u_idx, b_e)
            np.add.at(deg, v_idx, 1.0); np.add.at(deg, u_idx, 1.0)
            avg = msg / np.maximum(deg, 1.0)
            raw = (1.0 - eta) * psi + eta * avg
            nrm = np.sqrt(np.sum(raw * raw, axis=-1, keepdims=True) + 1e-8)
            traj.append((psi.copy(), avg, raw, nrm))
            psi = raw / nrm
        diff = np.einsum("eij,ej->ei", Ue, psi[u_idx]) - psi[v_idx]
        ed = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-6)
        tv = float(np.sum(ed))
        logit = self.w_sc[0] * tv + self.b_sc[0]
        self._c = (U, h_list, n_nodes, u_idx, v_idx, r_idx, Ue, traj, psi, diff, ed, tv)
        return logit, tv

    def backward_graph(self, dlogit):
        U, h_list, n_nodes, u_idx, v_idx, r_idx, Ue, traj, psi, diff, ed, tv = self._c
        eta = float(self.eta[0])
        dw = np.array([dlogit * tv]); db = np.array([dlogit])
        dtv = dlogit * self.w_sc[0]
        ddiff = (dtv / ed)[:, None] * diff
        dUe = ddiff[:, :, None] * psi[u_idx][:, None, :]
        dpsi = np.zeros_like(psi)
        np.add.at(dpsi, u_idx, np.einsum("eji,ej->ei", Ue, ddiff))
        np.add.at(dpsi, v_idx, -ddiff)
        deta = 0.0
        deg = np.zeros((n_nodes, 1))
        np.add.at(deg, v_idx, 1.0); np.add.at(deg, u_idx, 1.0); inv_deg = 1.0 / np.maximum(deg, 1.0)
        for p_in, avg, raw, nrm in reversed(traj):
            p_out = raw / nrm
            draw = (dpsi - p_out * np.sum(dpsi * p_out, axis=-1, keepdims=True)) / nrm
            deta += float(np.sum(draw * (avg - p_in)))
            davg = eta * draw * inv_deg
            dpsi_next = (1.0 - eta) * draw
            dUe += davg[v_idx][:, :, None] * p_in[u_idx][:, None, :]
            dUe += p_in[v_idx][:, :, None] * davg[u_idx][:, None, :]
            np.add.at(dpsi_next, u_idx, np.einsum("eji,ej->ei", Ue, davg[v_idx]))
            np.add.at(dpsi_next, v_idx, np.einsum("eij,ej->ei", Ue, davg[u_idx]))
            dpsi = dpsi_next
        dU = np.zeros_like(U); np.add.at(dU, r_idx, dUe)
        dV = np.zeros_like(self.V)
        for k in range(self.K - 1, -1, -1):
            U_prev, v, nv2, H = h_list[k]
            dH = dU @ U_prev.swapaxes(-1, -2)
            dU = H.swapaxes(-1, -2) @ dU
            c = 2.0 / nv2
            dHv = np.einsum("rij,rj->ri", dH + dH.swapaxes(-1, -2), v)
            vv_dH = np.sum(v * np.einsum("rij,rj->ri", dH, v), axis=-1, keepdims=True)
            dV[:, k, :] = -c * dHv + (2.0 * c * vv_dH / nv2) * v
        return [dV, np.array([deta]), dw, db]


# ==============================================================================
# 7. Exact-Zero Write-Gate Delta Memory (Law 3 — Leak == 0.00000 identically)
# ==============================================================================
class ExactZeroDeltaMemory:
    """Fast-weight associative memory with exact-zero write gate beta = clip(relu(w*x+b), 0, 1)."""
    def __init__(self, dk=8, dv=8):
        self.dk = dk; self.dv = dv

    def rollout(self, K_seq, V_seq, Q_seq, beta_seq):
        L = K_seq.shape[0]
        M = np.zeros((self.dv, self.dk), dtype=np.float64)
        reads = np.empty((L, self.dv), dtype=np.float64)
        for t in range(L):
            b = float(beta_seq[t])
            if b > 0.0:
                k = K_seq[t]
                M += np.outer(b * (V_seq[t] - M @ k), k)
            reads[t] = M @ Q_seq[t]
        return reads, M


# ==============================================================================
# 8. Elliptic Curve E(F_29) & Multiplicative Bilinear CP-Tensor (Law 13)
# ==============================================================================
def build_elliptic_curve(p=29, a=4, b=20):
    """Enumerates E(F_p): y^2 = x^3 + a*x + b (mod p) with point at infinity O=0."""
    pts = [None]
    for x in range(p):
        rhs = (x * x * x + a * x + b) % p
        for y in range(p):
            if (y * y) % p == rhs:
                pts.append((x, y))
    pt2i = {pt: i for i, pt in enumerate(pts)}
    G = len(pts)

    def ec_add(P, Q):
        if P is None: return Q
        if Q is None: return P
        x1, y1 = P; x2, y2 = Q
        if x1 == x2 and (y1 + y2) % p == 0: return None
        num, den = ((3 * x1 * x1 + a) % p, (2 * y1) % p) if P == Q else ((y2 - y1) % p, (x2 - x1) % p)
        lam = (num * pow(den, p - 2, p)) % p
        x3 = (lam * lam - x1 - x2) % p
        return (x3, (lam * (x1 - x3) - y1) % p)

    table = np.zeros((G, G), dtype=np.int64)
    for i, P in enumerate(pts):
        for j, Q in enumerate(pts):
            table[i, j] = pt2i[ec_add(P, Q)]
    return G, table, pts


class BilinearEllipticNet:
    """Multiplicative Bilinear CP-Tensor network (h = U[P] * V[Q], logits = h @ W)."""
    def __init__(self, G, H=64, rng=None):
        self.G = G; self.H = H
        self.U = rng.normal(0, 0.25, (G, H))
        self.V = rng.normal(0, 0.25, (G, H))
        self.W = rng.normal(0, 0.25, (H, G))
        self.params = [self.U, self.V, self.W]

    def loss_and_grads(self, a, b, y):
        N = len(a)
        u = self.U[a]; v = self.V[b]; h = u * v
        lg = h @ self.W
        z = lg - np.max(lg, axis=-1, keepdims=True)
        e = np.exp(z); p = e / np.sum(e, axis=-1, keepdims=True)
        loss = -float(np.mean(np.log(p[np.arange(N), y] + 1e-12)))
        dl = p.copy(); dl[np.arange(N), y] -= 1.0; dl /= N
        dW = h.T @ dl; dh = dl @ self.W.T
        dU = np.zeros_like(self.U); dV = np.zeros_like(self.V)
        np.add.at(dU, a, dh * v); np.add.at(dV, b, dh * u)
        return loss, [dU, dV, dW]
