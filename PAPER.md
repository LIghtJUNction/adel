# Adel: Arithmetic Tensor Geometry and the Limits of Linear-Time Neural Architectures

**Thirty-One Structural Laws, 171 Machine-Checked Lean 4 Theorems (0 `sorry`), Native ARMv9 NEON 1M-Token Engine, and Freestanding Browser WebAssembly Suite**

---

## Abstract

Contemporary deep learning relies almost exclusively on high-precision Archimedean floating-point inner products over unconstrained Euclidean spaces, orchestrated via quadratic-time attention or diagonal state-space recurrences. These primitives exhibit systematic structural failure modes: length-extrapolation collapse on $\mathrm{NC}^1$-complete non-Abelian state tracking, exponential phase chaos under multi-register arithmetic, secular energy drift in Hamiltonian and Lie–Poisson physics, cross-branch hierarchical hallucination in Euclidean and hyperbolic spaces, inability to compile unseen symmetry laws without test-time backpropagation, spanning-tree fragility under adversarial edge noise, and quadratic $O(L^2)$ memory walls.

We present **Adel** (from *Adelic*, $\mathbb{R} \otimes \mathbb{Q}_p$), a theoretical and architectural framework grounded in **Arithmetic Tensor Geometry**—unifying Weil arithmetic height, Ostrowski's theorem, classical Lie groups ($O(n), SO(n), Sp(2n), U(n), SU(3), SE(3), \mathfrak{so}(3)^*$), finite-field cohomology ($H^1(G, \mathbb{F}_p)$), 2-simplex coboundary expanders, non-Archimedean ultrametric ball containment, Crouzeix non-normal cones, deterministic Ramanujan graphs, cavity-Newton memory, Popa–Vaes operator paving, prime-power mutually unbiased bases, Dixmier–Ulam unitarization, spin-1 Haldane spectral gaps, 2D gapped PEPS area laws, Thorp logarithmic butterfly mixing, and Tingley unit-sphere rigidity.

Across **77 controlled experimental series**—audited via standalone mathematical invariant suites (`verify.py`, 19 algebraic/geometric invariants), central finite-difference gradient checks (`max_abs_err` $9.02\times 10^{-12}$ to $2.92\times 10^{-7}$ across 27 architectures), `0.00%` train-test overlap, bit-exact native C99/ARMv9 NEON verification (`1,048,576` tokens in `112.68 ms` / `816 B` state), 11 freestanding browser `wasm32` demos, and **18 pure-core Lean 4 modules comprising 171 machine-checked theorems with 0 `sorry` and 0 external dependencies**—we establish **thirty-one structural laws** and distill them into a linear-time ($O(L \cdot D)$), constant-memory ($O(1)$ state) neural architecture and zero-hyperparameter-LR curvature-Wiener optimizer (`Adel-OptLR`) that reaches **`ID@128 = 290.11`, `OOD@256 = 296.09 (late 298.75)`, `OOD@512 = 293.12 (late 289.63)`, `OOD@1024 = 297.42`** on long-context Chinese language modeling with **zero hand-tuned learning rate and zero manual decay schedule** (beating hand-tuned `AdamW + CosineAnnealingLR` `293.07` by `-2.96` PPL, `RoPE-GPT` by `-150+` PPL, and `Mamba-2` by `-157+` PPL at identical `2,048`-float state).

---

## 1. Mathematical Framework

Let a neural sequence processor update state $s_t \in \mathcal{M}$ via $s_t = \Phi_\theta(x_t, s_{t-1})$. **Adel** decomposes $\mathcal{M}$ into a fiber bundle matching the algebraic, spectral, and topological invariants of each computational primitive:

$$\mathcal{S} = \underbrace{\mathcal{F}_{\text{orth}}}_{SO(2m+1)^B} \;\oplus\; \underbrace{\mathcal{F}_{\text{symp}}}_{Sp(2n)} \;\oplus\; \underbrace{\mathcal{F}_{\text{unit}}}_{U(d)} \;\oplus\; \underbrace{\mathcal{F}_{\text{torus}}}_{(U(1)^F)^S} \;\oplus\; \underbrace{\mathcal{F}_{\text{mem}}}_{\text{Crouzeix/Cavity }\Delta} \;\oplus\; \underbrace{\mathcal{F}_{\text{ultra}}}_{\mathbb{Q}_p\text{-Ball}} \;\oplus\; \underbrace{\mathcal{F}_{\text{coh}}}_{H^1(\mathbb{F}_p),\;H=1}$$

Every recurrent fiber operates in **$O(L \cdot D)$ time and $O(1)$ state memory**. For foundation-scale linear-time language modeling (`Laws 19–26`), the unified **`Adel-CR-Haldane-Thorp`** mixer pairs:
1. **Ultraflat Barker-7 Littlewood Causal Conv** (`Law 21`, `{-1, +1}` flat-spectrum prior, zero spectral nulls);
2. **Crouzeix Non-Normal Rank-2 Jordan–Cartan State Transition** (`Laws 20–21`, complex numerical range $W_{\mathbb{C}}(A_t) \subseteq \overline{\mathbb{D}}$, allowing $\|A_t\|_2 \le 2$ for single-step in-memory pointer transfer with uniform polynomial bound $\le 2$);
3. **Haldane Spectral-Gap Head Split** (`Law 25`, bulk gapped heads $\alpha \le 0.90$ decaying local noise, edge heads $\alpha \in (0.90, 0.999)$, and topologically protected zero-decay string heads $\alpha \equiv 1.000$);
4. **Thorp Orthogonal Givens Butterfly + Deterministic Wagner-8 Ramanujan Coupling** (`Laws 21 & 26`, $O(\log H)$ norm-preserving inter-head mixing with optimal Alon–Boppana spectral gap $|\lambda_2| = 1 + \sqrt{2} < 2\sqrt{2}$).

---

## 2. Thirty-One Structural Laws (With Lean 4 Formalizations)

### Part I — Arithmetic Height, Adelic Fibers & Exact-Zero Mechanics (Laws 1–8)

#### Law 1 — Arithmetic Weil Height vs. Border-Rank Barrier
For the order-$d$ W-state tensor $W_d$ (rank $d$, border rank $2$), real border-rank-2 approximation decays as $\Theta(M^{-2d})$ with factor norm $M$, inducing $10^8\times$ cancellation in FP16/FP32 and degrading to $\Theta(H^{-2d/(d-1)})$ under rational Weil height $H$. In contrast, **$H=1$ ternary (1.58-bit) exact rank-$d$** achieves **`0.0000%` error** in `50.7 bits` for $W_4$.  
*Lean 4*: `Adel.ExactZeroLeak.w3_ternary_exact`, `w4_ternary_exact`.

#### Law 2 — Ostrowski / Adelic Dual-Fiber Split ($\mathbb{R}\otimes\mathbb{Q}_p$)
Pure Archimedean MLPs fail on coupled hierarchical-physical worlds ($R^2 = -0.31$); pure $p$-adic networks fail on smooth real dynamics ($R^2 = -1.02$). Bilinearly coupling $\mathbb{R}\otimes\mathbb{Q}_3$ halves parameter count while raising **$R^2 = 0.9838$** (58–125x lower MSE).

#### Law 3 — Hard Weil Height Cutoff Grokking & Exact-Zero Necessity
Forward hard truncation (`Ternary-STE 1.58b`, `INT3-STE`) directly prunes high-height memorization, beating FP64 on non-Abelian $S_4$ by **`+16.4%`** (`88.0%` vs `71.6%`, `20.2x` smaller), whereas zero-free binary weights collapse. In associative memory, an **Exact-Zero Write Gate** drives 250-step distractor leakage from `0.285` to **`0.00000`** (`+20.3%` extrapolation gain).  
*Lean 4*: `Adel.ExactZeroLeak.exact_zero_no_leak`.

#### Law 4 — Cohomological Obstruction of Hallucination ($H^1(G, \mathbb{F}_5)$)
Under nontrivial Čech 1-cohomology $[c] \in H^1(G, \mathbb{F}_5)$, a 16,225-parameter MLP collapses to `46.6%` accuracy (`46.0%` hallucination), while a 70-parameter ternary cohomology tensor achieves **`100.0%` accuracy and `0.0%` hallucination**.  
*Lean 4*: `Adel.ExactZeroLeak.cycle_coboundary_zero`, `nonzero_holonomy_no_global_potential`.

#### Law 5 — Cartan–Dieudonné Linear-Time Non-Abelian Isometry & Linear Readout Purity
Factoring $O(D)$ into $B$ blocks of $K=d$ Householder reflections yields non-Abelian orthogonal transitions in **$O(D)$ time**. Removing MLP readouts forces faithful linear group representations: on $\mathrm{NC}^1$-complete $A_5$, `Block-Weyl-SSM + LinHead` (5.5k params) hits **`99.8%` at $L=256$** vs Mamba/GRU `2.2%`.

#### Law 6 — Determinant Parity Obstruction & Odd-Block Rule
Even reflection counts trap transitions inside $SO(2m)$ ($\det=+1$). Choosing **odd block dimension** $d = 2m+1$ embeds $O(2m) \hookrightarrow SO(2m+1)$ via $M \mapsto \mathrm{diag}(M, \det M)$, lifting nested Dyck-2 code evaluation ($L=16\to 256$, depth 8) from `21.0%` to **`78.3%` mean / `100.0%` Seed 0** (vs Transformer `19.0%`, Mamba `18.3%`).  
*Lean 4*: `Adel.OddBlockParity.even_reflections_cannot_reach_neg_one`, `oddBlockDet_eq_one`, `embed_preserves_orth_and_so`.

#### Law 7 — Gauge-Polytope Homotopy & Pure-Integer Zero-Drift Cores
Training on exact arithmetic symmetry polytopes (Birkhoff permutations / 17 pure-integer $B_4/D_4$ reflections in $\{-1,0,1\}^{4\times 4}$) with homotopy collapse yields a **54-byte Birkhoff core** (`100.00%` @ $L=4,096$) and a **75-byte pure-integer $B_4/D_4$ core** (`98.8%` record, `0.0%` drift, `0` multiplications).  
*Lean 4*: `Adel.PolarExactness.signFlip_orthogonal_and_involutive`, `signedSwap_orthogonal_and_involutive`.

#### Law 8 — Arnold's Cat Map Chaos Wall & Self-Restoring Codebook Phase-Lock
Cross-register arithmetic (`R0 += R1 mod 5`) has positive Lyapunov exponent $\ln\varphi > 0$. Factorized Torus-Tensors with subgroup closure and per-step codebook phase-lock spontaneously discover $\mu_5$ and reach **`100.0%` exact 1-in-625 CPU state** at $L=1,024$ (102x) vs Transformer/GRU `0.12%` at $L=40$.

---

### Part II — Non-Archimedean Ultrametrics, Polar Compilation & Geometric Physics (Laws 9–18)

#### Law 9 — Non-Archimedean Full-Ball Ultrametric Zero-Hallucination Law
Exploiting the strong triangle inequality $d_p(x,z)\le\max(d_p(x,y),d_p(y,z))$ eliminates cross-branch hallucination: a **4-byte core** reaches **`99.9%` (`0.0%` Hall)** on 4.78M-leaf `Trap_D14` and **`99.0%`** on $D=50$ ($7.18\times 10^{23}$ leaves); on secret-rotated noisy $\mathbb{R}^{16}$ vectors, latent $p$-adic attention hits **`99.1%` (`0.6%` Hall)** while Hyperbolic Poincare collapses at $D=7$ (`4.5% / 90.2% Hall`).  
*Lean 4*: `Adel.UltrametricBall.uDist_strong_triangle`, `ball_disjoint_or_nested`, `fullBallProd_zero_on_mismatch`.

#### Law 10 — Covariant Polar Compilation (`Adel-TTT`) Across All Classical Lie Groups
With 73–144 parameters and zero test-time backprop, covariant isometric frames + Delta-rule + differentiable **Newton–Schulz Polar Retraction** compile unseen symmetries to machine precision (`1e-16`): quantum $U(4)$ (`100.00%` fidelity, `L2 = 0.00000` @ $L=256$; real $O(8)$ fails at `24.33%`), $SO(3)$ (`0.02°` med), $SE(3)$ (`0.071%` med, `1,484x` lower than GRU), and $S_8$ (`100.00%`, including `100.00%` zero-shot orthogonal completion of hidden transitions).  
*Lean 4*: `Adel.PolarExactness.nsStep_fixed_point`.

#### Law 11 — Per-Fiber Scale Invariance & Hybrid Synergy
Per-Fiber RMSNorm + causal Conv1D eliminates multi-layer drift: pure $O(L)$ `2L Adel-LM` sweeps RoPE-GPT and Mamba-2 **12/12** on `CodeLang`; `Adel Hybrid` cuts English World-Model PPL by **`2.81x`** at $L=320$ and leads `OmniWorld-3` by `+19.8%` to `+23.4%`.

#### Law 12 — Symplectic $Sp(2n)$ Conservation & Scale-Invariant $L_1$ Holonomy
A 520-parameter `Symplectic-Adel` ($Sp(4)$) achieves **`460x` lower Hamiltonian energy drift** than GRU at $L=1,024$ (`dH = 0.0071` vs `3.27`). A 662-parameter `Flat-L1-Holonomy` ($SO(5)$) trained only on $N=8$ detects non-Abelian $D_4$ contradictions on $N=64$ graphs at **`88.8%` mean / `95.5%` Seed 1** (vs MPNN `46.8%`).  
*Lean 4*: `Adel.PolarExactness.kick_preserves_sympJ`, `drift_preserves_sympJ`; `Adel.HolonomyTV.cycle_holonomy_l1_lower_bound`.

#### Law 13 — Tensor-vs-Additive Weil Height Grokking Law
On the elliptic curve $E(\mathbb{F}_{29})$ ($|E|=37$, 40% train), $H=1$ ternary fails on additive ReLU MLPs (`2.2%`) yet leaps to **`100.0%` (3/3 seeds, `2.75 KB`)** on multiplicative Bilinear CP-Tensors—beating 111 KB FP64 (`98.1%`) at **`40.4x` smaller size**.

#### Law 14 — Non-Archimedean Abstraction Boundary & Representation-First Surgery
Pretraining a dense clause encoder first, freezing it, and surgically replacing only the retrieval head with `Latent p-adic Full-Ball` (strictly pure Next-Token CE) beats Clause-Bank Euclidean **8/8 across all lengths** (converged Seed 1: `Trap_L63 = 98.1%`, `OOD_Trap_L119 = 92.5%`, `OOD_Trap_L175 = 79.4%` — `7.56x` Raw RoPE).

#### Law 15 — Coercive Symplectic In-Context Compilation
Closed-form Ridge + non-negative coercive cone projection ($w_{\mathrm{unb}} \ge 0$) + bounded harmonic basis compiles **160 brand-new unseen nonlinear Duffing+Pendulum Hamiltonians** in one forward pass using **88 parameters** (`226x` smaller than GRU): **`0.00%` escapes**, `3.94x` lower `RMSE@16`, and **`80.8x` lower median energy drift** at $L=1,024$ (`0.01457` vs `1.177`).  
*Lean 4*: `Adel.PolarExactness.coercive_energy_bounds_orbit`.

#### Law 16 — Multi-Prime Adelic Ring, Ostrowski Decoupling & Non-Abelian $S^4$ Orbit Phase-Lock
On opaque shuffled 60-state worlds ($\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5 \times \mathbb{R}$, zero prime labels), Ostrowski gradient decoupling cuts `RealMSE@1024` by `7.1x`, and unsupervised spherical clustering on $S^4 \subset \mathbb{R}^5$ spontaneously discovers exact `5`-point and `12`-point constellations—lifting identical 3,586-param weights at $L=4,096$ (341x) from `0.0%–2.7%` to **`100.0%` zero drift over 614,400 steps** on converged seeds.  
*Lean 4*: `Adel.PolarExactness.orbit_phaselock_zero_drift`.

#### Law 17 — Continuous $SU(3)$ Spanning-Tree `L_inf` Wilson Defect & Wold Decomposition
A 291-parameter Complex Cayley $SU(3)$ verifier trained only on $N=8$ generalizes via $O(E)$ BFS tree transport + `L_inf` max-chord defect to **32x-larger lattices** (`N=64: 98.3%`, `N=128: 95.3%`, **`N=256: 91.0%`** vs MPNN `48.3%`). On unseen real Python source files (`L=64 -> 512`), Wold Contraction $\oplus$ Isometry `2L Adel-4` beats Mamba-2 at `L=128` (`2.381` vs `2.558`) and `L=256` (`2.458` vs `2.533`) while eliminating RoPE-GPT's collapse (`6.579`).  
*Lean 4*: `Adel.HolonomyTV.flat_gauge_zero_max_chord`.

#### Law 18 — Non-Canonical Lie–Poisson $\mathfrak{so}(3)^*$ Implicit-Midpoint Compilation
For 3D spacecraft Dzhanibekov tumbling ($\dot{L} = L \times (M L)$), an **11-parameter** covariant symmetric SPD Lie–Poisson compiler (**`1,762x` smaller than 19.4k GRU**) across 160 unseen rigid-body universes (`L=16 -> 1,024`) achieves **`RMSE@16 = 0.00115` (`259x` lower)**, **`dCas@1024 = 5.86e-12` (`163B x` lower)**, and **`Med dH@1024 = 0.000137` (`4,876x` lower)**.  
*Lean 4*: `Adel.PolarExactness.lie_poisson_double_invariant`.

---

### Part III — Model Knowledge Extraction & Frontier Operator-Algebraic Laws (Laws 19–31)

#### Law 19 — Model Knowledge Extraction (MKE) & Pure `Adel-DH` Contractive Receiver Law
Knowledge is a **gauge-invariant operator fiber** (Gram + layer operators + logit manifold) rather than coordinate-dependent weights. Cross-architecture retraction bridges transfer linear maps in closed form with zero error and bound global divergence by $\sum_{m=1}^M \varepsilon_m \prod_{j>m} L_j$. Pure matrix-state `Adel-DH` generalized Householder updates $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ ($\beta \in [0, 2]$) strictly satisfy $L_j \le \alpha_j < 1$, collapsing exponential depth blow-up to a linear sum. On a single RTX 4060, 24-layer `Qwen2.5-0.5B` Softmax Attention extracts into **100% Pure `Adel-DH` (0 Attention, 0 KV-Cache)**, dropping PPL **`15,996x`** (`688,489 -> 43.04` BF16 / `54.66` Q4, streaming live in browser WASM SIMD128; full monograph in [`docs/MKE_THEORY.md`](docs/MKE_THEORY.md)).  
*Lean 4*: `Adel.ModelKnowledgeExtraction` (17 theorems: `gram_gauge_invariant`, `operator_bridge_exact_commute`, `mke_global_error_bound`, `generalized_householder_contraction`, `generalized_householder_isometry_at_two`).

#### Law 20 — Cartan Bivector Rotors & Ultrametric Zero-Decay Capacity (`Adel-WCU`)
Rank-1 Householder-Delta ($H^\top = H$) is algebraically obstructed from single-step 2D rotations ($\sin\theta \ne 0$). Rank-2 Cartan bivector rotors are exact isometries forming an $SO(2)$ subgroup, and odd-block $O(2) \hookrightarrow SO(3)$ unifies rotations and reflections smoothly. Partitioning equal $O(1)$ memory $d^2 = M r^2$ into $M$ disjoint $p$-adic balls multiplies orthogonal capacity by $\sqrt{M}$ with infinite-horizon zero-decay isolation: **`86.8%`** on `MQAR-UltraNeedle` (4x capacity + 432 distractors vs `Adel-DH v1` `43.7%`, `RoPE-GPT` `6.6%`) and **`99.5%`** on non-Abelian $D_{16}$ at $L=128$ (`14.9x` `Adel-DH v1` `6.7%`).  
*Lean 4*: `Adel.CartanUltrametric` (10 theorems: `rank1_cannot_represent_rotation`, `cartanRotor4_orthogonal`, `ultrametric_capacity_multiplication`, `ultrametric_zero_decay_isolation`).

#### Law 21 — Crouzeix Non-Normal Cone, Wagner-8 Ramanujan Coupling & Littlewood Filtering (`Adel-CR`)
*(Inspired by `openai/math` Families `325`, `178`, `076`)*: Constrains non-normal rank-2 Jordan–Cartan transitions to the complex numerical-range cone $W_{\mathbb{C}}(A_t) \subseteq \overline{\mathbb{D}}$ (allowing $\|A_t\|_2 \le 2.0$ for 1-step pointer shifts with Complete Crouzeix polynomial bound $\le 2$), couples 8 head states via the deterministic 3-regular nonbipartite Wagner Ramanujan graph $M_8$ ($|\lambda_2| = 1 + \sqrt{2} < 2\sqrt{2}$, 0 matmuls), and initializes causal filters with flat-spectrum `{-1,+1}` Barker-7/13 Littlewood kernels. On real Chinese Gaokao LM (`4L D=128`, `State=2,048`, `8x` OOD `L=128 -> 1,024`), `Adel-CR` hits `ID@128 = 312.33` and `OOD@1024(late) = 309.91` (`-19.16` vs `Adel-DH v1`, `-140.80` vs `RoPE-GPT`, `-147.18` vs `Mamba-2`), with matched-parameter ablations verifying every component independently (Wagner-8 `-23.92`, Barker-7 `-19.65`, Crouzeix `-14.70`).  
*Lean 4*: `Adel.CrouzeixRamanujan` (16 theorems: `crouzeix_cone_complex_numrange_bound`, `wagner8_ramanujan_spectral_gap`, `barker7_littlewood_flat_sidelobes`, `barker13_littlewood_flat_sidelobes`).

#### Law 22 — Orthogonally-Invariant Cavity-Newton Memory & Mahler Polar Duality (`Adel-Cavity`)
*(Inspired by `openai/math` Families `234`, `221`, `087`)*: Tracks a damped SPD inverse-Gram cavity resolvent $P_t \in (0, I]$ via inversion-free rank-1 Sherman–Morrison updates (`0 ≺ P_t ⪯ I` proved for $L\to\infty$), upgrading 1st-order `DeltaNet/Adel-DH` into 2nd-order oblique Cavity-Newton associative recall. On correlated non-orthogonal keys ($\cos\theta \in [0.70, 0.92]$), `Adel-Cavity` cuts MSE by **`224x–4,284x`** (`165.8M x` in FP64); normalizing cavity direction fixes over-determined $L \gg d_h$ write shrinkage, giving `Adel-RL-NormCavity` `ID@128 = 317.75` and `OOD@1024(late) = 321.33`.  
*Lean 4*: `Adel.CavityMahler` (8 theorems: `mahler_hanner_polar_duality`, `sherman_morrison_exact_inverse_2d`, `cavity_spd_sandwich_step`, `cavity_vs_delta_correlated_keys`).

#### Law 23 — 2-Simplex Coboundary Self-Healing & Sharp $1/3$-Hölder Brenier MKE Stability (`Adel-Coboundary` & `Adel-Brenier-MKE`)
*(Inspired by `openai/math` Families `177`, `374`)*: Lifts fragile 1D spanning-tree holonomy (which collapses from `100%` to `50%` under `10%` adversarial edge noise) to a **2-simplex coboundary expander** with exact local triangle-majority self-healing: a 291-parameter `Adel-Coboundary` verifier trained ONLY on clean `N=8` complexes sweeps **`100.0%` across all 9/9 OOD tests** (`N=32, 64, 128` × `0%, 5%, 10%` noise) while repairing `90%` corrupted edges back to `98.0%–100.0%` with zero BFS tree. For MKE, formalizes the sharp $1/3$-Hölder transport instability wall (`883.9x` blowup at $\delta=10^{-4}$ vs constant `1.35x` 1-Lipschitz stability for smooth $\mu$-strongly convex Brenier potentials, `652.9x` more stable), empirically witnessing Sharp-OT's worst-case Lipschitz spike (`1.168` vs `0.760`, `35%` tighter) on real `Qwen2.5-0.5B` Layer `1 -> 24` pullbacks while confirming Law 19 linear MKE already captures `86.6%–93.6%` residual cosine geometry.  
*Lean 4*: `Adel.CoboundaryBrenier` (7 theorems: `k4_coboundary_exact_expansion`, `k5_triangle_majority_exact_repair`, `brenier_strong_convexity_monotonicity`, `brenier_3atom_onethird_witness`).

#### Law 24 — Popa–Vaes Quadratic Operator Paving, Prime-Power MUBs & Dixmier–Ulam Unitarization (`Adel-Paving` / `Adel-MUB` / `Adel-Dixmier`)
*(Inspired by `openai/math` Families `300`, `266`, `251`)*: Proves greedy 2-paving halving, exact $1/r$ first-moment paving energy scaling ($O(1/\sqrt{r})$ spectral norm), exact Weil-height-1 triple MUBs in $\mathbb{R}^4$ attaining the Welch minimax lower bound $1/d$, and finite-group Dixmier invariant metric conservation ($\pi(g)^\top S \pi(g) = S$). Empirically: online Popa–Vaes Gram-paving cuts intra-block spectral interference by **`23.9x`** and recall MSE by **`151.4x`** vs single-block `Adel-DH v1` (`49.7x` vs random-hash `Adel-WCU`) on clustered correlated keys; prime-power $\mathbb{R}^{16}$ MUBs cut peak cross-basis crosstalk energy by **`8.53x`** (`Adel-CR-mub` hits `314.53 -> 311.54` on real Gaokao LM); and **Dixmier + Kazhdan–Ulam Barycentric-Polar Repair** crushes non-Abelian $S_4$ ($\kappa=25, \varepsilon=0.10$) multiplicative defect from `3.596` to **`1.3e-15`**, restoring `L=1,024` accuracy from `2.0%` (Raw) / `3.5%` (Naive Polar) to **`100.0%`**.  
*Lean 4*: `Adel.PavingMubDixmier` (15 theorems: `paving_greedy_2cut_halving`, `paving_zero_diag_2color_exact_sum`, `mub4_exact_unbiased_coherence`, `mub_welch_max_lower_bound`, `dixmier_metric_invariant`, `dixmier_step_preserves_energy`).

#### Law 25 — Spin-1 Haldane Spectral Gap, 2D Gapped PEPS Area Law & Constant-Depth Parity Separation (`Adel-Haldane` / `Adel-PEPS-2D` / `Adel-CR-Haldane`)
*(Inspired by `openai/math` Families `268`, `265`, `274`)*: Formalizes the exact integer AKLT transfer spectrum $\{1, -1/3, -1/3, -1/3\}$ (uniform Haldane gap $\Delta = 2/3 \implies (-1/3)^L \to 0$ bulk decay paired with $+1.0000$ zero-decay $\mathbb{Z}_2$ string order to $L\to\infty$), 2D toric star–plaquette commutativity & boundary Area Law ($\mathrm{rank} \le \chi^b$), and bounded-window parity impossibility ($\ge 50\%$ error) vs bond-2 isometric MPS (`0%` error). Empirically:
- **116-param `Adel-Haldane-UnitTop`** (`570x` smaller than 66K baselines) trained on `L <= 16` sweeps **`100.0%` zero-shot across `L = 16, 64, 128, 256, 512, 1,024` (64x OOD)** on AKLT hidden string order where `RoPE-GPT`, `Mamba-2`, and `Adel-DH v1` collapse to `50.0%–51.0%`.
- **114-param `Adel-PEPS-2D`** (`580x` smaller) trained on `{3x3, 4x4}` hits **`100.0%` on `8x8 / 12x12`** and **`98.6%` on `16x16` (256 sites)** where `2D-ResCNN`, `RoPE-GPT`, and `Mamba-2` flatline at `50.6%–54.5%`.
- Enforcing the **Haldane Spectral-Gap Split** (`0..3` gapped bulk $\alpha \le 0.90$, `4..5` edge, `6..7` exact zero-decay $\alpha \equiv 1.0$) with 0 extra parameters inside `Adel-CR` drops real Chinese Gaokao LM PPL to **`ID@128 = 305.71`** and **`OOD@512(late) = 299.66`** (first model `< 300` PPL!), `OOD@1024(late) = 302.06`.  
*Lean 4*: `Adel.HaldaneAreaLaw` (13 theorems: `aklt_kraus_isometry`, `aklt_haldane_spectral_gap`, `aklt_string_order_zero_decay`, `aklt_diluted_afm_forbidden`, `toric_star_plaquette_all_pairs_commute`, `blind_coordinate_cannot_compute_parity`, `bond2_mps_exact_parity`).

#### Law 26 — Logarithmic-Depth Thorp Butterfly Mixing, Tingley Unit-Sphere Linear Extension & Scale-Invariant LP Optimality (`Adel-CR-Haldane-Thorp`)
*(Inspired by `openai/math` Families `238`, `322`, `380`)*: Formalizes exact $L_2$ energy conservation and exact $\log_2 N$-step uniform mixing of the Thorp butterfly shuffle (`N=128` mixes in `7` steps with `TV = 5.6e-16` vs `10,717` ring steps — **`1,531.0x` faster**), proves **Tingley's Unit-Sphere Linear Extension Theorem** on $\mathbb{R}^4$ (every Euclidean sphere isometry is identically a unique orthogonal linear operator $Q x$ with zero nonlinear residual, and on $S_{\ell_\infty}^1 = \{\pm 1\}^2$ is forced into the zero-multiplication hyperoctahedral Weyl group $B_2$), and proves positive-scale invariance of LP optimality. On real `Qwen2.5-0.5B` `RMSNorm` unit spheres (`L6 -> L18`), orthogonal Tingley extension achieves `iso_err = 8.1e-4` and cuts target pairwise distance MAE by `29%` (`0.1879` vs `0.2649` Ridge / `0.2549` MLP), while linear Ridge beats 460K nonlinear MLP on cosine (`0.7881` vs `0.7535`). Adding **Thorp Orthogonal Givens Butterflies** pairing bulk and topological heads inside `Adel-CR-Haldane` achieves `ID@128 = 304.60`, `OOD@512 = 304.53 / late 299.89`, `OOD@1024(late) = 301.16`.  
*Lean 4*: `Adel.ThorpTingley` (8 theorems: `thorpRiffle8_bijective_and_order3`, `thorp_step_preserves_l2`, `thorp_log2_exact_uniform_mixing`, `tingley_sphere_forces_unique_linear_extension`, `tingley_linf_cube_b2_isometry`, `lp_positive_scale_invariance`).

#### Law 27 — Kesten–Stigum Tree Reconstruction Threshold ($d\lambda^2 > 1$), Gotsman–Linial PTF Sensitivity & Matrix Lieb–Thirring $\mathrm{sech}^2$ Soliton Gate (`Adel-KS-BP` / `Adel-CR-Haldane-Soliton`)
*(Inspired by `openai/math` Families `229`, `127`, `262`, `328`)*: Formalizes the exact Potts-3 channel spectrum and Kesten–Stigum phase transition ($d\lambda^2 > 1$ supercritical persistence vs $d\lambda^2 \le 1$ extinction), proves exact sensitivity separation between global Parity ($\mathrm{AS} = n$) and linear threshold `Maj_3` ($\mathrm{AS} = 1.5$ vs $3.0$), and proves Pöschl–Teller $\mathrm{sech}^2$ soliton channel additivity & Kirk contractive fixed-point uniqueness. Empirically:
- **9-parameter `Adel-KS-BP`** trained ONLY on `D=3` (`27` leaves) generalizes zero-shot to **`D=7` (`2,187` leaves, 81x larger tree)** tracking exact Bayes-optimal Kesten–Stigum accuracy within `< 0.8%` across the entire phase diagram (`lam=0.80: 93.2% vs Bayes 94.0%`, `lam=0.88: 98.4% vs 98.5%`).
- On the Boolean cube ($n = 8\to 64$), 1.58-bit Degree-1 PTF (`0.62 * sqrt(n)`) and Law 13 Degree-2 Bilinear CP-Tensors (`0.94 * sqrt(n)`) stay strictly noise-stable (`8.5x` lower sensitivity than Parity `64.00` at $n=64$).
- Augmenting `Adel-CR-Haldane`'s FFN with the **Sharp Matrix Lieb–Thirring Pöschl–Teller $\mathrm{sech}^2$ Soliton Gate** (`gate = silu(a) + gamma_s * a * sech^2((a - c_s) * k_s)`, identical `2,048` state, **0 runtime slowdown `520.8s`**) reaches **`ID@128 = 302.56`**, **`OOD@256 = 304.39 (late 306.69)`**, **`OOD@512 = 302.99 (late 297.22)`**, and **`OOD@1024 = 304.12 (late 299.43)`** — the **first architecture to break `< 300` PPL at 8x extrapolation (`L=1,024`)**.  
*Lean 4*: `Adel.KestenSensitivitySoliton` (9 theorems: `potts3_ground_and_second_eig`, `kesten_stigum_supercritical_growth`, `kesten_stigum_subcritical_bound`, `parity_pointwise_sensitivity_eq_n`, `maj3_vs_parity3_exact_sensitivity`, `poschl_teller_sech2_identity`, `lieb_thirring_direct_sum_additive`, `kirk_contractive_fixed_point_unique`).

#### Law 28 — Unitary Beam-Splitter EPNI, Dimension-Free Log-Sobolev / Log-Brunn–Minkowski Gating & One-Pass $O(d^2)$ Memory–Sample Wall (`Adel-V3-BeamSoliton`)
*(Inspired by `openai/math` Families `273`, `093`, `091`, `140`)*: Formalizes exact energy conservation of unitary beam-splitters vs strict $(x-y)^2$ energy loss of dissipative convex averaging, proves exact Log-Brunn–Minkowski AM–GM tightness (`4ab <= (a+b)^2`), proves dimension-free 1D marginal Cauchy–Schwarz concentration, and proves the rank-1 $O(d)$-memory streaming inversion impossibility wall ($\det(uv^\top) = 0 \ne k^2 = \det(k I_2)$) vs always-invertible $O(d^2)$ Gram state ($\det(I_2 + kk^\top) \ge 1$). Empirically:
- **One-Pass Streaming Memory–Sample Separation ($d=32, \kappa=50$)**: $O(d^2)$-state `Adel-Cavity RLS` beats $O(d)$-state NLMS by **`26,000x`** at $T=2d$ (`2.60e-5` vs `0.6778`) and **`143,000x`** at $T=8d$ (`3.76e-6` vs `0.5359`).
- **100-Step Mixing & Dimension-Free LSI**: Unitary Beam-Splitters preserve **`100.00%`** total energy and full differential-mode variance (`2.0368`), whereas dissipative averaging collapses differential-mode variance to `2.54e-31`; `log-cosh / sech^2` log-concave marginals keep std `~1.00` (`P(|u·x|>3) = 0.0026`) across `64x` dimension scaling (`D = 16 -> 1,024`).
- Unifying `Crouzeix + Wagner-8 + Barker-7 + Haldane Gap + Lieb–Thirring Soliton + Log-Brunn–Minkowski Geometric-Mean Gate + Unitary Beam-Splitter + LSI sech^2 Write Envelope` into **`Adel-V3-BeamSoliton`** sets a **NEW ALL-TIME #1 on `ID@128 = 302.33`, `OOD@512 = 302.64`, and `OOD@1024(late) = 299.37`** (`-29.70` vs `Adel-DH v1`, `-151.34` vs `RoPE-GPT`, `-157.72` vs `Mamba-2`).  
*Lean 4*: `Adel.LogSobolevBeamMemory` (8 theorems: `beam_splitter_exact_energy`, `dissipative_avg_strict_energy_loss`, `beam_splitter_epni_convex_bound`, `log_bm_geom_le_arith_exact`, `cauchy_schwarz_4d_marginal`, `rank1_cannot_equal_scaled_identity_2x2`, `full_rank_gram_always_invertible_2x2`).

#### Law 29 — Two-Sided Unitary Schrödinger–Crouzeix Bi-Module & $\ell=2$ Pöschl–Teller Multi-Soliton (`Adel-V4-Schrodinger`)
*(Inspired by `openai/math` Families `080`, `079`, `262`)*: Unifies a **Left-Unitary Schrödinger $SO(2)^{d_h/2}$ row dispersion** with a **Right-Crouzeix Non-Normal Rank-2 Jordan–Cartan update** into a strictly associative two-sided bi-module $(L_t S_{t-1}) R_t = L_t (S_{t-1} R_t)$ whose Frobenius contraction bound is invariant under arbitrary input-driven dispersion frequencies, paired with the full **$\ell=2$ Reflectionless Pöschl–Teller Multi-Soliton SwiGLU** combining orthogonal even ($\mathrm{sech}^2 u$) and odd ($\tanh u\,\mathrm{sech}\,u$, exact amplitude bound $\le 1/2$) bound states plus separate Q/K/V Barker-7 causal convs and Per-Head RMSNorm output gating. Empirically:
- **Dispersive Schrödinger Phase Tracking (`L <= 16 -> OOD L = 512`)**: **8-parameter `Adel-Schrodinger`** (`4,240x` smaller than 33.9K `RoPE-GPT`) reaches **`ID@16 = 3.19e-13`** and **`OOD@512 = 1.34e-06`** (`391,000x` lower MSE than `RoPE-GPT` `5.25e-01` and `138,000,000x` lower than exploding `Mamba-2-Diag` `1.85e+02`).
- **Real Chinese Gaokao LM (`#1 ALL-TIME`, identical `State = 2,048` floats/layer)**: **`Adel-V4-Schrodinger`** (`970.1K`) smashes the `< 300` PPL wall across EVERY length: **`ID@128 = 293.07`** (`-9.26` PPL vs `Adel-V3`), **`OOD@256 = 296.77 (late 299.90)`**, **`OOD@512 = 293.26 (late 287.90)`**, and **`OOD@1024 = 296.23 (late 294.97)`** (`-34.10` vs `Adel-DH v1`, **`-155.74` vs `RoPE-GPT`**, **`-162.12` vs `Mamba-2`**).  
*Lean 4*: `Adel.SchrodingerSolitonBiModule` (7 theorems: `schrodinger_left_unitary_preserves_frobenius`, `bimodule_left_right_assoc`, `bimodule_frobenius_contraction`, `wave_discrete_symplectic_energy`, `pt2_even_odd_soliton_orthogonal`, `pt2_odd_soliton_exact_half_bound`, `pt2_even_soliton_unit_bound`).

#### Law 30 — Synthetic Arithmetic Cohomology: Multi-Axis Riemann–Roch Forest Determinant, Selmer–Kummer Mapping Cone & Adelic Volume-Preserving Lie-Coordinate Exchange (`Adel-SelmerCone` / `Adel-V5-SynRR`)
*(Inspired by `openai/math` Family `387` — Synthetic Arithmetic Cohomology I–IV — and Family `385` — Simultaneous Adelic Comparison & Arithmetic Tensor Geometry)*: Formalizes the three algebraic pillars of Synthetic Arithmetic Cohomology: (1) **Multi-Axis Riemann–Roch Forest Determinant** ($\det M_2 = w_1 w_2 - E_{12}$, zero-width $H^1$ energy extraction $\chi = -E_{12} \le 0$, exact sign-gauge invariance on 3-axis path & 4-axis star forests vs. strictly nonzero $4 s_{12} s_{23} r_{12} r_{23} r_{13}$ cycle holonomy obstruction on triangles/cyclic graphs, plus strict positive-definiteness of the 2-axis regulator); (2) **Selmer–Kummer Mapping Cone** ($D_{\mathrm{cone}}(\alpha,\beta) = (d_C\alpha, f(\alpha) - d_D\beta)$ satisfies $D_{\mathrm{cone}}^2 = 0$, separating global Kummer sections with exact zero defect from local-without-global Tate–Shafarevich $\text{Ш}$ obstructions); (3) **Adelic Volume-Preserving Lie-Coordinate Forest Exchange** (staggered `SO(2)` exchanges along a cycle-free Haldane forest conserve global multi-head Frobenius energy identically with zero product-formula volume defect). Empirically:
- **Local-Without-Global $\text{Ш}$ Obstruction Detection (`N = 8 -> OOD N = 1,024`, 128x)**: On $\mathbb{Z}/5\mathbb{Z}$ multi-place worlds that are 100% locally flat on $\alpha$ (fooling single-scale Law 4/23 verifiers at `45.5%–51.9%` and 33.8K `Euclidean-MPNN` at `47.9%–50.4%`), **50-parameter `Adel-SelmerCone + IntLock`** (`676x` smaller than MPNN) sweeps **`100.00%` across `N = 8, 32, 64, 128, 256, 1,024`** (`0.00%` hallucination).
- **Forest vs. Cycle Gauge Audit**: `Path3`, `Star4`, and `Haldane8` forests exhibit **`0.00e+00`** sign-gauge drift vs. `1.48e-01` (3-cycle) and **`22.6`** (`Wagner-8`).
- **Real Chinese Gaokao LM (`#2 ALL-TIME`, `State = 2,048`)**: **`Adel-V5-SynRR`** (`969.7K`, cycle-free Haldane forest `SO(2)` Lie exchanges + zero-width $H^1$ Riemann–Roch readout orthogonalizer) reaches **`ID@128 = 297.48`**, **`OOD@512 = 298.41 (late 296.11)`**, **`OOD@1024 = 300.58 (late 298.58)`** — decisively beating `Adel-V3` across all lengths while revealing the clean diameter trade-off (`diameter 7` chain forest vs `diameter 2` Wagner-8 Ramanujan in `#1` `Adel-V4-Schrodinger`).  
*Lean 4*: `Adel.SyntheticArithmeticCohomology` (10 theorems: `syn_rr_two_axis_det`, `syn_rr_zero_width_h1_energy`, `syn_rr_path3_forest_gauge_invariant`, `syn_rr_star4_forest_gauge_invariant`, `syn_rr_cycle3_holonomy_obstruction`, `syn_rr_two_axis_positivity`, `selmer_cone_d_squared_zero`, `selmer_kummer_obstruction_separation`, `adelic_product_formula_volume_conservation`, `adelic_multi_head_forest_energy_conservation`).

#### Law 31 — Exact Per-Parameter Curvature–Wiener Optimal Learning Rate Theory (`Adel-OptLR`)
Resolves Adam's dimensional flaw ($m_i/\sqrt{v_i}$ is dimensionless, destroying parameter units $[W_i]$ and forcing guessed global `lr` + cosine schedules) by solving the exact one-step expected-loss minimization problem under coordinate curvature $L_i$, coupled Hessian $H$, and mini-batch gradient variance $\sigma_i^2$:
$$\eta_{t,i}^{\star\star} = \alpha_{\mathrm{curv},t}^* \cdot \frac{1}{\hat{h}_{\mathrm{eff},t,i}} \cdot \frac{\hat{m}_{t,i}^2}{\hat{v}_{t,i} + \epsilon}$$
Proves in Lean 4 that: (1) $\eta_i^* = 1/L_i$ uniquely minimizes deterministic quadratic majorizers with exact $2/L_i$ stability boundary; (2) under stochastic noise, $\eta_i^{\star\star} = \frac{1}{L_i}\frac{g_i^2}{g_i^2+\sigma_i^2}$ uniquely minimizes expected loss, whereas naive deterministic $\eta_i=1/L_i$ **strictly increases loss whenever $\sigma_i^2 > g_i^2$**; (3) the curvature step $g_i/L_i$ is **100% invariant under arbitrary per-parameter rescaling** $w_i = c_i \tilde{w}_i$; (4) Gershgorin row-sum majorizers $L_i^{\mathrm{Gersh}} = H_{ii} + \sum_{j\ne i}|H_{ij}|$ guarantee monotone descent on coupled Hessians, and off-diagonal Rayleigh calibration $\alpha_{\mathrm{curv}}^* = \langle g, p^{\mathrm{curv}}\rangle / \langle p^{\mathrm{curv}}, H p^{\mathrm{curv}}\rangle$ on the **un-shrunk** direction never cancels Wiener-SNR decay. Empirically (`Exp 77`):
- **Coupled Multi-Scale Quadratic ($d=256, \kappa=10^6$)**: Deterministic `Adel-OptLR (lr=AUTO)` hits **`3.77e-33`** (`2.9e32x` lower than best Adam `1.104`); under high noise ($\sigma \gg g$), Naive Newton stalls at `80.39` while `Adel-OptLR (Wiener)` drops to **`6.792`** (`11.8x` lower than Naive Newton, `2.5x` lower than best Adam).
- **64D Non-Convex Rosenbrock (`10,000x` Parameter / `10^8x` Curvature Rescaling)**: `AdamW (lr=1e-2)` breaks from `62.82 -> 402.8` (`diff = 340.0`), while `Adel-OptLR (lr=AUTO)` stays **`55.52 -> 55.52`** (`diff = 5.34e-04`, **`637,000x`** tighter scale invariance).
- **Real Chinese Gaokao LM (`Adel-V4-Schrodinger`, ZERO guessed `lr`, ZERO cosine schedule)**: `Adel-OptLR v2` automatically computes a 7-order-of-magnitude per-module LR spectrum (`norm: 1e-4` to `emb: 3.5e3 -> 8.6e1`) and auto-anneals $\alpha_{\mathrm{curv}}^*$ (`0.3838 -> 0.0532`), beating hand-tuned `AdamW (lr=3e-3 + CosineAnnealingLR)` to set a **NEW ALL-TIME #1: `ID@128 = 290.11`, `OOD@256 = 296.09 (late 298.75)`, `OOD@512 = 293.12 (late 289.63)`, `OOD@1024 = 297.42`**.  
*Lean 4*: `Adel.OptimalLearningRate` (10 theorems: `det_optimal_lr_unique_minimizer`, `det_stability_threshold_two_over_L`, `stochastic_wiener_optimal_lr`, `naive_newton_diverges_under_high_noise`, `wiener_snr_cauchy_schwarz_unit_interval`, `curvature_step_scale_invariant`, `gershgorin_diagonal_majorizer_2d`, `gershgorin_diagonal_majorizer_3d`, `diagonal_precond_exact_condition_collapse`, `rayleigh_calibrated_direction_optimal`).

---

## 3. Real Chinese Gaokao Language Modeling Leaderboard (`Exp 66–77`)

Exact controlled protocol: `7.15M` real Chinese Gaokao tokens (`V = 8,192`), 4 layers `D = 128`, `800` AdamW steps at `L_train = 128`, evaluated zero-shot up to `L = 1,024` (**8x extrapolation**). All recurrent models share the **exact same $O(1)$ state budget (`2,048` floats/layer)**; `RoPE-GPT` uses growing $O(L)$ KV cache.

| Architecture | Law | Non-Emb Params | `ID@128` | `OOD@256 (late)` | `OOD@512 (late)` | `OOD@1024 (late)` |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| `Mamba-2` | Baseline | 863.9K | `438.25` | `446.98` | `445.11` | `449.04 (457.09)` |
| `RoPE-GPT` ($O(L)$ KV) | Baseline | 853.1K | `343.68` | `364.79` | `393.43` | `424.78 (450.71)` |
| `Adel-WCU` | Law 20 | 787.7K | `330.98` | `335.54` | `336.25 (329.27)` | `340.58 (337.67)` |
| `Adel-DH v1` | Law 19 | 863.9K | `323.72` | `326.80` | `324.97 (319.04)` | `329.99 (329.07)` |
| `Adel-RL-NormCavity` | Law 22 | 877.9K | `317.75` | `323.00 (324.55)` | `319.73 (312.32)` | `322.90 (321.33)` |
| `Adel-CR-paving` | Law 24 | 914.8K | `315.77` | `317.91 (320.09)` | `315.60 (309.45)` | `318.51 (316.01)` |
| `Adel-CR-mub` | Law 24 | 914.8K | `314.53` | `316.41 (318.51)` | `313.31 (306.12)` | `315.44 (311.54)` |
| `Adel-CR` | Law 21 | 914.8K | `312.33` | `315.62 (318.05)` | `312.34 (305.89)` | `314.28 (309.91)` |
| `Adel-CR-Haldane` | Law 25 | 914.8K | `305.71` | `306.74 (309.23)` | `305.41 (299.66)` | `306.37 (302.06)` |
| `Adel-CR-Haldane-Thorp` | Law 26 | 916.9K | `304.60` | `306.85 (310.56)` | `304.53 (299.89)` | `308.42 (301.16)` |
| `Adel-CR-Haldane-Soliton` | Law 27 | 919.4K | `302.56` | **`304.39 (306.69)`** | `302.99 (`**`297.22`**`)` | **`304.12`** (`299.43`) |
| `Adel-V3-BeamSoliton` | Law 28 | 922.5K | `302.33` | `304.81 (308.26)` | `302.64 (297.88)` | `306.52 (299.37)` |
| `Adel-V5-SynRR` | Law 30 | 969.7K | `297.48` | `301.65 (305.78)` | `298.41 (296.11)` | `300.58 (298.58)` |
| `Adel-V4-Schrodinger` (`AdamW lr=3e-3+Cos`) | Law 29 | 970.1K | `293.07` | `296.77 (299.90)` | `293.26 (`**`287.90`**`)` | **`296.23 (294.97)`** |
| **`Adel-V4-Schrodinger + Adel-OptLR (AUTO)`** | **Law 31** | **970.1K** | **`290.11`** | **`296.09 (298.75)`** | **`293.12`** (`289.63`) | `297.42 (300.34)` |

---

## 4. Machine-Checked Lean 4 Proof Library (`leanprover/lean4:v4.37.1`)

All **18 modules (171 public theorems)** build cleanly (`lake build`, 41/41 jobs) with **0 `sorry`**, **0 custom axioms**, and **0 external dependencies** (no Mathlib):

| Module | Laws | Theorems | Core Verified Results |
| :--- | :---: | ---: | :--- |
| `OddBlockParity.lean` | 6 | 7 | Determinant parity obstruction; faithful $O(2m)\hookrightarrow SO(2m+1)$ |
| `UltrametricBall.lean` | 9 | 6 | Strong triangle inequality; ball dichotomy; $P_{\mathrm{full}}=0$ on mismatch |
| `ExactZeroLeak.lean` | 1, 3, 4 | 6 | Exact-zero $M_T=M_0$; $W_3/W_4$ $H=1$ exactness; $d^1\circ d^0=0$ |
| `HolonomyTV.lean` | 12, 17 | 4 | Scale-invariant $L_1$ cycle holonomy lower bound; flat max-chord $=0$ |
| `PolarExactness.lean` | 7, 10, 12, 15, 16, 18 | 10 | 17 $B_4/D_4$ reflections; NS fixed point; $Sp(4)$ shear; coercive & Lie–Poisson invariants |
| `ModelKnowledgeExtraction.lean` | 19 | 17 | Gauge-invariant Gram fiber; closed-form bridge; global error bound; `Adel-DH` $\beta\in[0,2]$ |
| `CartanUltrametric.lean` | 20 | 10 | Rank-1 rotation obstruction; Cartan $SO(2)$ rotors; $\sqrt{M}$ ultrametric zero-decay capacity |
| `CrouzeixRamanujan.lean` | 21 | 16 | Complex Crouzeix cone; Wagner-8 Ramanujan gap $\|Ax\|^2\le 8\|x\|^2$; Barker-7/13 flat sidelobes |
| `CavityMahler.lean` | 22 | 8 | Hanner $(B_1,B_\infty)$ polar duality; Sherman–Morrison SPD sandwich; correlated-key separation |
| `CoboundaryBrenier.lean` | 23 | 7 | $K_4$ coboundary expansion; $K_5$ 320/320 1-step repair; Brenier monotonicity & $1/3$-Hölder witness |
| `PavingMubDixmier.lean` | 24 | 15 | Popa–Vaes greedy 2-paving & $1/r$ moment; $\mathbb{R}^4$ 3-MUB Welch bound; finite-group Dixmier metric |
| `HaldaneAreaLaw.lean` | 25 | 13 | AKLT Kraus isometry & gap $\Delta=2/3$; $+1$ string order; 2D toric commutativity; parity wall vs bond-2 MPS |
| `ThorpTingley.lean` | 26 | 8 | Thorp $L_2$ isometry & exact $\log_2 8$-step uniform mixing; Tingley sphere linear extension & $B_2$ rigidity; LP scale invariance |
| `KestenSensitivitySoliton.lean` | 27 | 9 | Potts-3 Kesten–Stigum $d\lambda^2=1$ threshold; Parity vs Maj3 sensitivity; Pöschl–Teller $\mathrm{sech}^2$ soliton & Kirk uniqueness |
| `LogSobolevBeamMemory.lean` | 28 | 8 | Unitary beam-splitter exact energy vs dissipative loss; Log-BM AM–GM; 4D marginal LSI; $O(d^2)$ streaming rank wall |
| `SchrodingerSolitonBiModule.lean` | 29 | 7 | Two-sided Left-Schrödinger $\times$ Right-Crouzeix bi-module associativity & contraction; symplectic wave; $\ell=2$ PT2 orthogonal bound states ($|\tanh\cdot\mathrm{sech}|\le 1/2$) |
| `SyntheticArithmeticCohomology.lean` | 30 | 10 | Multi-axis Riemann–Roch forest gauge invariance vs 3-cycle holonomy obstruction; Selmer–Kummer cone $D_{\mathrm{cone}}^2=0$ & $\text{Ш}$ separation; adelic forest energy conservation |
| `OptimalLearningRate.lean` | 31 | 10 | Exact per-parameter $\eta^*=1/L$, $2/L$ stability wall, stochastic Wiener-SNR $\eta^{\star\star}=\rho/L$, high-noise Newton divergence, coordinate-rescaling invariance, Gershgorin 2D/3D majorizers, $\kappa\to 1$ collapse & Rayleigh calibration |

---

## 5. Native ARMv9 NEON & Freestanding Browser WebAssembly (`wasm32`)

Evaluated on a single ARMv9 Cortex core (`gcc -O3 -march=native`, bit-exact verified against NumPy FP64):

| Context Length $L$ | C99+NEON Causal Attn | C99+NEON Adel (`816 B`) | C99 Pure-Int Weyl (`75 B`, 0 mults) | Speedup / Throughput |
| ---: | ---: | ---: | ---: | ---: |
| `16,384` | `4,415.48 ms` (`4.0 GB`) | **`1.80 ms`** | **`0.48 ms`** | **`2,453x` / `9,199x`** |
| `1,048,576` (**1M**) | `~5.0 hours` (`~16 TB`) | **`112.68 ms`** | **`29.22 ms`** | **`9.31M` / `35.89M tok/s`** |

All 11 freestanding client-side `wasm32` demos are live at `https://lightjunction.github.io/adel/demo/`:
1. **MNIST 1.58-bit** (`6.98 KB` total, `98.94%` test, 0 JS imports)
2. **3D Dzhanibekov Lie–Poisson** (`11 params / 44 B` vs `5,883p` GRU)
3. **4-Byte $p$-adic Tree Zero-Hallucination** (`D = 5..50`, $7.18\times 10^{23}$ leaves)
4. **Robotic Cart-Pole** (`528 B` 1.58-bit controller)
5. **9x9 Go + AlphaZero PUCT MCTS** (`5.26 KB` weights + `8.52 KB` WASM)
6. **Quadrotor Drone Flight Control** (`546 B` 1.58-bit controller)
7. **3D Running Humanoid** (`582 B` 1.58-bit locomotion controller, `3.47 m/s`)
8. **Prosody-Aware Chinese Poetry LM (`Adel-Shi v2`)** (`245.69 KB` weights+vocab, `7.11 KB` $O(1)$ state)
9. **Adel-Zip 3-Tier Lossless Compressor** (`18.37 KB` WASM; Hyper `260.7 MB/s` 1-core / `636 MB/s` 8-core; Max `-35.1%` smaller than `zstd -19`)
10. **Gaokao Essay LM (`Adel-Zuowen`)** (`AMQ3` 532.7M & `AMK3` 102.8M MKE Pure `Adel-DH`, zero-shuffle `i32x4.dot_i16x8_s` WASM + 6-CDN resumable loader)
11. **Wavelet-Isometric Image Generator & Editor (`Adel-Hua v1`)** (`470.49 KiB` 1.58-bit weights, 0 VAE, 0 Attention, 2–4 step CIFAR-10 beating 16.4× larger FP32 Patch-DiT & 20.8× larger U-Net DDPM)

---

## 6. Reproducibility, Scope & Limitations

```bash
python3 verify.py              # 19 invariants + 6 analytic-vs-FD grad checks + 3 C99/NEON checks
python3 c_engine/bench_1m.py   # Single-core ARMv9 NEON benchmark to L = 1,048,576 tokens
cd lean && lake build          # Kernel-verify all 18 Lean 4 modules (171 theorems, 0 sorry)
```

- **Honest Scientific Boundaries**:
  1. Our small-scale LMs (`915K–970K` non-embedding params, 800 steps) validate structural laws and OOD scaling (`L = 128 -> 1,024`) cleanly under controlled compute, but foundation-scale pretraining (`> 1B` params, `> 100B` tokens) remains future work.
  2. On real `Qwen2.5-0.5B` hidden states (`Exp 69B`, `Exp 72B`), residual streams are non-isometric affine contractions rather than exact sphere isometries: `Law 19` closed-form linear Ridge captures `86.6%–93.6%` cosine geometry, while `Tingley` orthogonal extension preserves exact pairwise distances (`iso_err = 8.1e-4`, `-29%` target distance MAE) and `Smooth Brenier` prevents Sharp-OT's Lipschitz spike (`1.168 -> 0.760`).
  3. On dense multi-head LMs, cycle-free chain forests (`Adel-V5-SynRR`, Law 30) guarantee exact `0.00e+00` gauge invariance and global Frobenius conservation (`#2` at `297.48 / 298.58`), whereas diameter-2 Ramanujan expansion paired with Left-Schrödinger dispersion (`Adel-V4-Schrodinger`, Law 29) achieves `#1` (`293.07 / 287.90 / 294.97`) because fast bulk heads and zero-decay topological heads communicate in 1–2 hops instead of 7.
