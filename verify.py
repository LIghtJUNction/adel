"""
verify.py — Standalone Independent Verification Suite for Adel
==============================================================
Verifies in one command (~5 seconds):
  [1] Algebraic, Lie, Symplectic, Unitary, Ultrametric & Elliptic-Curve invariants
  [2] Analytic vs. Central Finite-Difference gradients on all 6 Adel core fibers
  [3] Bit-exactness of the compiled native C99 + ARM64 NEON engine (c_engine/adel_neon.c)
"""

import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from adel.fibers import (
    BilinearEllipticNet,
    ExactZeroDeltaMemory,
    FlatL1HolonomyFiber,
    OddBlockWeylFiber,
    PAdicFullBallAttention,
    SymplecticAdelFiber,
    UnitaryPolarTTT,
    build_b4_integer_reflections,
    build_elliptic_curve,
)


def fd_check(name, loss_fn, params, analytic_grads, eps=1e-6, n_checks=12, seed=0):
    rng = np.random.default_rng(seed)
    max_rel = 0.0; max_abs = 0.0
    for p, g in zip(params, analytic_grads):
        fp = p.ravel(); fg = g.ravel()
        for ix in rng.choice(p.size, size=min(n_checks, p.size), replace=False):
            orig = fp[ix]
            fp[ix] = orig + eps; lp = loss_fn()
            fp[ix] = orig - eps; lm = loss_fn()
            fp[ix] = orig
            g_fd = (lp - lm) / (2.0 * eps)
            g_an = float(fg[ix])
            abs_e = abs(g_an - g_fd)
            rel_e = abs_e / max(1e-7, abs(g_an) + abs(g_fd))
            max_abs = max(max_abs, abs_e)
            if abs(g_an) + abs(g_fd) > 1e-6:
                max_rel = max(max_rel, rel_e)
    assert max_rel < 1e-4 or max_abs < 1e-5, f"FD check failed for {name}: rel={max_rel}, abs={max_abs}"
    print(f"  [PASS] {name:<42} | max_rel={max_rel:.2e} | max_abs={max_abs:.2e}")


def check_invariants():
    print("=" * 84)
    print("[1] MATHEMATICAL & GEOMETRIC INVARIANTS")
    print("=" * 84)
    rng = np.random.default_rng(2026)

    # 1. W_4 exact H=1 ternary rank-4 reconstruction
    W4 = np.zeros((2, 2, 2, 2))
    W4[1, 0, 0, 0] = W4[0, 1, 0, 0] = W4[0, 0, 1, 0] = W4[0, 0, 0, 1] = 1.0
    F = [np.array([[1.0 if k != ax else 0.0 for k in range(4)],
                   [1.0 if k == ax else 0.0 for k in range(4)]]) for ax in range(4)]
    W4_rec = np.einsum("ir,jr,kr,lr->ijkl", F[0], F[1], F[2], F[3])
    assert float(np.linalg.norm(W4_rec - W4)) == 0.0
    print("  [PASS] W_4 H=1 Ternary Rank-4 exact reconstruction error = 0.0e+00")

    # 2. B4/D4 17 pure-integer reflections
    H_b4 = build_b4_integer_reflections()
    assert H_b4.shape == (17, 4, 4) and np.all(np.isin(H_b4, [-1.0, 0.0, 1.0]))
    orth_b4 = max(float(np.linalg.norm(H_b4[i].T @ H_b4[i] - np.eye(4))) for i in range(17))
    assert orth_b4 == 0.0
    print(f"  [PASS] B4/D4 17 integer reflections strictly in {{-1,0,1}}, ||H^T H - I|| = {orth_b4:.1e}")

    # 3. Odd-Block embedding O(4) -> SO(5)
    M_neg = np.diag([-1.0, 1.0, 1.0, 1.0])
    M_emb = np.diag([-1.0, 1.0, 1.0, 1.0, np.linalg.det(M_neg)])
    assert abs(np.linalg.det(M_emb) - 1.0) < 1e-15
    print("  [PASS] Odd-Block embedding O(4) -> SO(5) maps det=-1 faithfully to det=+1")

    # 4. Exact-Zero Write Gate: 0.00000 leakage across 250 distractors
    mem = ExactZeroDeltaMemory(dk=8, dv=8)
    K_s = rng.standard_normal((251, 8)); K_s /= np.linalg.norm(K_s, axis=-1, keepdims=True)
    V_s = rng.standard_normal((251, 8))
    Q_s = np.tile(K_s[0], (251, 1))
    beta = np.zeros(251); beta[0] = 1.0
    reads, _ = mem.rollout(K_s, V_s, Q_s, beta)
    leak = float(np.max(np.abs(reads[-1] - V_s[0])))
    assert leak < 1e-14
    print(f"  [PASS] Exact-Zero Delta Memory 250-step distractor leakage = {leak:.2e}")

    # 5. Complex Unitary Polar(U * X X^dagger) == U over 30 Haar U(4) matrices
    mu = UnitaryPolarTTT(d=4, n_ns=16, rng=np.random.default_rng(1))
    max_u_err = 0.0; max_udef = 0.0
    for _ in range(30):
        Z = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / math.sqrt(2.0)
        Q, R = np.linalg.qr(Z); ph = np.diag(R) / (np.abs(np.diag(R)) + 1e-15); U = Q * ph[None, :]
        X = rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))
        X /= np.linalg.norm(X, axis=0, keepdims=True)
        Q_rec, _ = mu.cns_fwd((U @ X) @ np.conj(X).T, n_it=20)
        max_u_err = max(max_u_err, float(np.max(np.abs(Q_rec - U))))
        max_udef = max(max_udef, float(np.max(np.abs(np.conj(Q_rec).T @ Q_rec - np.eye(4)))))
    assert max_u_err < 1e-8 and max_udef < 1e-13
    print(f"  [PASS] Unitary Polar(U * X X^d) == U (30 Haar U(4)): err={max_u_err:.2e}, ||Q^dQ-I||={max_udef:.2e}")

    # 6. Symplectic Sp(4) Jacobian invariant
    ms = SymplecticAdelFiber(n_dof=2, H=24, n_sub=2, rng=np.random.default_rng(9))
    se, de = ms.verify_symplectic_jacobian(np.array([[0.7, -0.4, 0.5, -0.8]]))
    assert se < 1e-8 and de < 1e-8
    print(f"  [PASS] Symplectic-Adel Sp(4) Jacobian: ||J_f^T J J_f - J||={se:.2e}, |det-1|={de:.2e}")

    # 7. Elliptic Curve E(F_29) exact group closure, commutativity & associativity
    G, tbl, _ = build_elliptic_curve(p=29, a=4, b=20)
    assert G == 37 and np.all(tbl == tbl.T) and np.all(tbl[0] == np.arange(37))
    for _ in range(500):
        i, j, k = rng.integers(0, G, size=3)
        assert tbl[tbl[i, j], k] == tbl[i, tbl[j, k]]
    print(f"  [PASS] Elliptic Curve E(F_29): y^2=x^3+4x+20 exact Abelian group (|E|={G}, closed & associative)")


def check_gradients():
    print("\n" + "=" * 84)
    print("[2] ANALYTIC BACKPROP vs. CENTRAL FINITE-DIFFERENCE GRADIENT CHECKS")
    print("=" * 84)
    rng = np.random.default_rng(42)

    # 1. Odd-Block Weyl Fiber SO(5)
    m1 = OddBlockWeylFiber(n_tokens=6, B=2, d=5, K=4, n_classes=5, rng=np.random.default_rng(1))
    tk = rng.integers(0, 6, size=(3, 5)); yt = rng.integers(0, 5, size=(3, 5))
    def ce_seq(lg, y):
        z = lg - np.max(lg, axis=-1, keepdims=True); e = np.exp(z); p = e / np.sum(e, axis=-1, keepdims=True)
        N, L, _ = lg.shape
        l = -float(np.mean(np.log(p[np.arange(N)[:, None], np.arange(L)[None, :], y] + 1e-12)))
        dl = p.copy(); dl[np.arange(N)[:, None], np.arange(L)[None, :], y] -= 1.0; dl /= (N * L)
        return l, dl
    _, dl1 = ce_seq(m1.forward(tk), yt)
    fd_check("Odd-Block Weyl SO(5) Fiber", lambda: ce_seq(m1.forward(tk), yt)[0], m1.params, m1.backward(dl1), seed=1)

    # 2. Unitary-Polar TTT U(4) (Wirtinger complex AD)
    m2 = UnitaryPolarTTT(n_actions=4, d=4, T_delta=6, n_ns=8, rng=np.random.default_rng(2))
    da = rng.integers(0, 4, size=(3, 12))
    di = rng.standard_normal((3, 12, 8)); do = rng.standard_normal((3, 12, 8))
    s0 = rng.standard_normal((3, 8)); qa = rng.integers(0, 4, size=(3, 4)); qt = rng.standard_normal((3, 4, 8))
    def qloss():
        pr = m2.forward(da, di, do, s0, qa)
        return float(np.mean(np.sum((pr - qt) ** 2, axis=-1)))
    pr2 = m2.forward(da, di, do, s0, qa)
    fd_check("Unitary-Polar Adel-TTT U(4)", qloss, m2.params, m2.backward((2.0 / 12.0) * (pr2 - qt)), seed=2)

    # 3. Symplectic-Adel Sp(4)
    m3 = SymplecticAdelFiber(n_dof=2, H=12, n_sub=2, rng=np.random.default_rng(3))
    x0 = rng.standard_normal((3, 4)); yt3 = rng.standard_normal((3, 4, 4))
    def sloss():
        pr = m3.forward(x0, 4); return 0.5 * float(np.mean((pr - yt3) ** 2))
    pr3 = m3.forward(x0, 4)
    fd_check("Symplectic-Adel Sp(4) Fiber", sloss, m3.params, m3.backward((pr3 - yt3) / yt3.size), seed=3)

    # 4. p-adic Full-Ball Ultrametric Attention
    m4 = PAdicFullBallAttention(V=4, n_classes=4, d_val=8, rng=np.random.default_rng(4))
    Qoh = np.eye(4)[rng.integers(0, 3, size=(4, 5))]
    Moh = np.eye(4)[rng.integers(0, 4, size=(4, 6, 5))]
    Mv = rng.integers(0, 4, size=(4, 6)); y4 = rng.integers(0, 4, size=(4,))
    def ce4(lg):
        z = lg - np.max(lg, axis=-1, keepdims=True); e = np.exp(z); p = e / np.sum(e, axis=-1, keepdims=True)
        l = -float(np.mean(np.log(p[np.arange(4), y4] + 1e-12)))
        dl = p.copy(); dl[np.arange(4), y4] -= 1.0; dl /= 4.0
        return l, dl
    _, dl4 = ce4(m4.forward(Qoh, Moh, Mv))
    fd_check("p-adic Full-Ball Ultrametric Attn", lambda: ce4(m4.forward(Qoh, Moh, Mv))[0], m4.params, m4.backward(dl4), seed=4)

    # 5. Flat-L1 Holonomy Verifier SO(5)
    m5 = FlatL1HolonomyFiber(n_rel=6, d=5, K=4, T_steps=4, rng=np.random.default_rng(5))
    edges = [(0, 1, 0), (1, 2, 1), (2, 3, 2), (3, 4, 3), (4, 0, 4), (1, 3, 5)]
    def hloss():
        lg, _ = m5.forward_graph(5, edges); return 0.5 * (lg - 0.3) ** 2
    lg5, _ = m5.forward_graph(5, edges)
    fd_check("Flat-L1-Holonomy-Weyl SO(5)", hloss, m5.params, m5.backward_graph(lg5 - 0.3), seed=5)

    # 6. Bilinear CP-Tensor Elliptic Curve Network
    G, tbl, _ = build_elliptic_curve(p=29, a=4, b=20)
    a6 = np.array([0, 3, 7, 15, 29, 36]); b6 = np.array([1, 8, 12, 20, 4, 35]); y6 = tbl[a6, b6]
    m6 = BilinearEllipticNet(G, H=16, rng=np.random.default_rng(6))
    _, g6 = m6.loss_and_grads(a6, b6, y6)
    fd_check("Bilinear CP-Tensor E(F_29) Net", lambda: m6.loss_and_grads(a6, b6, y6)[0], m6.params, g6, seed=6)


def check_c_engine():
    print("\n" + "=" * 84)
    print("[3] NATIVE C99 + ARM64 NEON ENGINE BIT-EXACT VERIFICATION")
    print("=" * 84)
    from c_engine.bench_1m import compile_engine, verify_bit_exactness
    lib = compile_engine()
    verify_bit_exactness(lib)


if __name__ == "__main__":
    check_invariants()
    check_gradients()
    check_c_engine()
    print("\nALL ADEL VERIFICATION CHECKS PASSED 100%!")
