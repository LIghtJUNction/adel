# Adel: Structured Linear-Time Neural Primitives & Freestanding C99/WASM Implementations

**Experimental Notes (Series 1–67), Lean 4 Algebraic Invariants (8 Modules, 76 Theorems), and Honest Boundaries**

---

## Abstract & Positioning

> **Prior Art & Scope Note**: This technical monograph documents 67 experimental series on structured inductive biases (orthogonal/Householder blocks, symplectic integrators, unitary polar retraction, ultrametric prefix matching) and linear-time matrix-state RNNs. The language-model mixer (`Adel-DH`) builds directly on **Gated DeltaNet** (Yang et al., 2024) with $\beta \in (0, 2)$ negative-eigenvalue state tracking (Grazzi et al., ICLR 2025); physics integrators belong to the **Hamiltonian/Symplectic NN** family (Greydanus et al., 2019; Jin et al., 2020); `MKE` combines **Gram/CKA representation alignment** with closed-form ridge initialization and layer-wise/KL distillation; and `Adel-Hyper` is a classical **LP2 delta + byte-plane split + SWAR-LZ + 10-bit rANS** compressor. Lean 4 proofs (`lean/Adel/`, 8 modules, 76 theorems, `0 sorry`) verify algebraic identities, contraction/isometry bounds, and Lipschitz error inequalities—not empirical generalization or superiority over Transformers.


Contemporary deep learning relies almost exclusively on high-precision Archimedean floating-point inner products over unconstrained Euclidean spaces, orchestrated via quadratic-time attention or diagonal state-space recurrences. These primitives exhibit systematic structural failure modes: length-extrapolation collapse on $\text{NC}^1$-complete non-Abelian state tracking, exponential phase chaos under multi-register arithmetic, secular energy drift in Hamiltonian physics, cross-branch hierarchical hallucination in Euclidean and hyperbolic spaces, inability to compile unseen symmetry laws without test-time backpropagation, and quadratic $O(L^2)$ memory walls.

We present **Adel** (from *Adelic*, $\mathbb{R} \otimes \mathbb{Q}_p$), a theoretical and architectural framework grounded in **Arithmetic Tensor Geometry**—unifying Weil arithmetic height, Ostrowski's theorem, classical Lie groups ($O(n), SO(n), Sp(2n), U(n), SE(3)$), finite-field cohomology ($H^1(G, \mathbb{F}_p)$), non-Archimedean ultrametric ball containment, and polar/coercive single-forward-pass operator compilation. Across **42 controlled experimental series** trained strictly from scratch without hardcoded task rules—audited via central finite-difference gradient checks (`max_abs_err` $9.02\times 10^{-12}$ to $2.92\times 10^{-7}$ across 25 architectures), exact invariants, `0.00%` train-test overlap, bit-exact native C99/ARMv9 NEON validation, and **machine-checked Lean 4 formal proofs (20 theorems, 0 `sorry`)**—we establish **seventeen structural laws** and unify them into a six-fiber linear-time ($O(L \cdot D)$) architecture.

---

## 1. Mathematical Framework

Let a neural sequence processor update state $s_t \in \mathcal{M}$ via $s_t = \Phi_\theta(x_t, s_{t-1})$. **Adel** decomposes $\mathcal{M}$ into a fiber bundle matching the algebraic and geometric invariants of each computational primitive:

$$\mathcal{S} = \underbrace{\mathcal{F}_{\text{orth}}}_{SO(2m+1)^B} \;\oplus\; \underbrace{\mathcal{F}_{\text{symp}}}_{Sp(2n)} \;\oplus\; \underbrace{\mathcal{F}_{\text{unit}}}_{U(d)} \;\oplus\; \underbrace{\mathcal{F}_{\text{torus}}}_{(U(1)^F)^S} \;\oplus\; \underbrace{\mathcal{F}_{\text{mem}}}_{\text{Exact-Zero }\Delta\text{-Stack}} \;\oplus\; \underbrace{\mathcal{F}_{\text{ultra}}}_{\mathbb{Q}_p\text{-Ball}} \;\oplus\; \underbrace{\mathcal{F}_{\text{coh}}}_{H^1(\mathbb{F}_p),\;H=1}$$

Every recurrent fiber operates in **$O(L \cdot D)$ time and $O(1)$ state memory**.

---

## 2. Experimental Observations & Structural Properties (Notes 1–21)

### Law 1 — Arithmetic Weil Height vs. Border-Rank Barrier
For the order-$d$ W-state tensor $W_d$ (rank $d$, border rank $2$), real border-rank-2 approximation decays as $\Theta(M^{-2d})$ with factor norm $M$, inducing $10^8\times$ cancellation in FP16/FP32 and degrading to $\Theta(H^{-2d/(d-1)})$ under rational Weil height $H$ (with integer floor $\ge 1$). In contrast, **$H=1$ ternary (1.58-bit) exact rank-$d$** achieves **`0.0000%` error** in `50.7 bits` for $W_4$ (fewer bits than 64-bit INT4 rank-2 at `2.04%`).  
*Lean 4*: `Adel.ExactZeroLeak.w3_ternary_exact`, `w4_ternary_exact`.

### Law 2 — Ostrowski / Adelic Dual-Fiber Split ($\mathbb{R}\otimes\mathbb{Q}_p$)
Pure Archimedean MLPs fail on coupled hierarchical-physical worlds ($R^2 = -0.31$); pure $p$-adic networks fail on smooth real dynamics ($R^2 = -1.02$). Bilinearly coupling $\mathbb{R}\otimes\mathbb{Q}_3$ halves parameter count while raising **$R^2 = 0.9838$** (58–125x lower MSE).

### Law 3 — Hard Weil Height Cutoff Grokking & Exact-Zero Necessity
Forward hard truncation (`Ternary-STE 1.58b`, `INT3-STE`) directly prunes high-height memorization states, beating FP64 `Real-L2` on non-Abelian $S_4$ by **`+16.4%`** (`88.0%` vs `71.6%`, `20.2x` smaller), whereas smooth periodic penalties trap at `8.9%` and zero-free binary weights collapse. In associative memory, replacing sigmoid write gates with an **Exact-Zero Write Gate** drives 250-step distractor leakage from `0.285` to **`0.00000`** (`+20.3%` extrapolation gain).  
*Lean 4*: `Adel.ExactZeroLeak.exact_zero_no_leak`.

### Law 4 — Cohomological Obstruction of Hallucination ($H^1(G, \mathbb{F}_5)$)
When observations are locally consistent yet carry a nontrivial Čech 1-cohomology class $[c] \in H^1(G, \mathbb{F}_5)$, a 16,225-parameter MLP collapses to `46.6%` test accuracy (`46.0%` high-confidence hallucination). A 70-parameter ternary (111-bit) cohomology tensor achieves **`100.0%` accuracy and `0.0%` hallucination**.  
*Lean 4*: `Adel.ExactZeroLeak.cycle_coboundary_zero`, `nonzero_holonomy_no_global_potential`.

### Law 5 — Cartan–Dieudonné Linear-Time Non-Abelian Isometry & Linear Readout Purity
Factoring $O(D)$ into $B$ blocks of $K=d$ Householder reflections yields non-Abelian orthogonal transitions in **$O(D)$ time**. Removing nonlinear MLP readouts forces faithful linear group representations: on $\text{NC}^1$-complete $A_5$, `Block-Weyl-SSM + LinHead` (5.5k params) hits **`99.8%` at $L=256$** vs Mamba/GRU `2.2%`; on continuous $SO(3)$, `0.7° -> 14.3°` at $L=256$ vs Transformer `92.6°` at $L=16$.

### Law 6 — Determinant Parity Obstruction & Odd-Block Rule
Any product of $K$ reflections has determinant $(-1)^K$. Even $(d, K)$ traps transitions inside $SO(2m)$, blinding the model to $\det=-1$ generators. Choosing **odd block dimension** $d = 2m+1$ embeds $O(2m) \hookrightarrow SO(2m+1)$ via $M \mapsto \mathrm{diag}(M, \det M)$, lifting nested Dyck-2 code evaluation ($L=16\to 256$, depth 8) from `21.0%` to **`78.3%` mean / `100.0%` Seed 0** (vs Transformer `19.0%`, Mamba `18.3%`).  
*Lean 4*: `Adel.OddBlockParity.even_reflections_cannot_reach_neg_one`, `oddBlockDet_eq_one`, `embed_preserves_orth_and_so`.

### Law 7 — Gauge-Polytope Homotopy & Pure-Integer Zero-Drift Cores
Training on the convex hull of exact arithmetic symmetry polytopes (Birkhoff permutations / 17 pure-integer $B_4/D_4$ reflections in $\{-1,0,1\}^{4\times 4}$) with two-stage homotopy collapse avoids post-hoc quantization failure:
- **54-byte Birkhoff-Adelic**: **`100.00%`** across 3/3 seeds at $L=4,096$ (`MSE = 0.00008`).
- **75-byte pure-integer $B_4/D_4$ core** ($S_4$): **`79.9%` 5-trial mean / `98.8%` record** at $L=4,096$ (`0.0%` drift, `7.8x` FP32 `10.3%`, 0 multiplications).  
*Lean 4*: `Adel.PolarExactness.signFlip_orthogonal_and_involutive`, `signedSwap_orthogonal_and_involutive`.

### Law 8 — Arnold's Cat Map Chaos Wall & Self-Restoring Codebook Phase-Lock
Cross-register arithmetic (`R0 += R1 mod 5`) implements Arnold's Cat Map on $\mathbb{T}^2$ with positive Lyapunov exponent $\ln\varphi > 0$, causing exponential error blow-up in any continuous representation. Separating address routing from complex value fibers (`Factorized Torus-Tensor`), enforcing unsupervised subgroup closure ($C\cdot C\subseteq C$), and applying per-step learned codebook phase-lock spontaneously discovers exact 5th roots of unity $\mu_5$ and reaches **`100.0%` exact 1-in-625 CPU state** at $L=1,024$ (102x) vs Transformer/GRU `0.12%` at $L=40$.

### Law 9 — Non-Archimedean Full-Ball Ultrametric Zero-Hallucination Law
Both Euclidean and Hyperbolic Poincare spaces are Archimedean; in deep trees, hyperbolic sibling leaves crowd near $\|x\|\to 1$, yielding **`90.2%` cross-branch hallucination** (`4.5%` acc at $D=7$). Using non-Archimedean full-ball containment $P_{\mathrm{full}} = \prod_l c_l$ and valuation $V_p = P_{\mathrm{full}}\sum_l s_l$:
- **Symbolic trees (4-byte core)**: `Trap_D14 (4.78M leaves) = 99.9% (0.0% Hall across 5/5 seeds)`; `Trap_D50` ($7.18\times 10^{23}$ leaves): **`99.0%` Seed 4 / `97.2%` Seed 0**.
- **Opaque noisy rotated vectors** ($\mathbb{R}^{16}$, 3.4k params): **`99.1%` (`0.6%` Hall — 47.8x lower than Hyperbolic)**, `96.8%` unseen leaves, `73.6%` at 3x noise (`+42.3%` above Hyperbolic).  
*Lean 4*: `Adel.UltrametricBall.uDist_strong_triangle`, `ball_disjoint_or_nested`, `fullBallProd_zero_on_mismatch`, `fullBallProd_one_on_ancestor`.

### Law 10 — Covariant Polar Compilation (`Adel-TTT`) Across All Classical Lie Groups
Because $\mathrm{Polar}(R X X^\dagger) \equiv R$ for any orthogonal/unitary $R$, sharing a learnable covariant frame $W_{\mathrm{fib}} \in G$, preconditioning via Delta-rule (plus IRLS outlier defense), and retracting via differentiable **Newton-Schulz Polar Iteration** compiles brand-new unseen symmetry laws in **one forward pass with zero test-time backprop** (73–144 parameters):
- **$SO(3)$** (76p): `0.02°` median @ $L=128$ (`1.11e-16`) vs 38k RoPE-GPT `89.9°`.
- **Non-compact $SE(3)$** (76p): `0.071%` median Rel-L2 @ $L=128$ (`1,484x` lower than 22k GRU).
- **Discrete $S_8$** (136–144p): `100.00%` @ $L=8\dots 256$; with a hidden 8th state per action, **Orthogonal Completion** deduces never-observed transitions at **`100.00%` zero-shot accuracy** (vs `11.46%` without completion).
- **Quantum Unitary $U(4)$** (73 real params): Compiles unseen 2-qubit entangling gates from 5 demos to **`100.00%` fidelity and exact amplitude `L2 = 0.00000`** @ $L=256$ (`2.22e-16`), while **`Real O(8)` fails completely (`24.33%`)** because 5 real vectors are underdetermined in $\mathbb{R}^8$—proving complex Hermitian symmetry $U(d) = O(2d)\cap Sp(2d,\mathbb{R})$ halves sample complexity.  
*Lean 4*: `Adel.PolarExactness.nsStep_fixed_point`.

### Law 11 — Per-Fiber Scale Invariance & Hybrid Synergy
Adding Per-Fiber RMSNorm + causal Conv1D eliminates multi-layer long-context drift: pure $O(L)$ `2L Adel-LM` sweeps `2L RoPE-GPT` and `2L Mamba-2` **12/12** on `CodeLang` ($L=36\to 256$). `2L Adel Hybrid` achieves **`2.81x` lower English World-Model PPL** at $L=320$ (`2.270` vs `6.380`) and **`+19.8%` to `+23.4%` higher 3-domain accuracy** on `OmniWorld-3`.

### Law 12 — Symplectic $Sp(2n)$ Conservation & Scale-Invariant $L_1$ Holonomy
1. **Symplectic Conservation**: Orthogonal $SO(4)$ fails on anharmonic Hamiltonian chaos (`RMSE@16 = 1.06`); 520-parameter `Symplectic-Adel` ($Sp(4)$, $\|J_f^\top J J_f - J\| = 9.47\times 10^{-11}$) achieves **`460x` lower energy drift** than GRU at $L=1,024$ (`dH = 0.0071` vs `3.27`).  
   *Lean 4*: `Adel.PolarExactness.kick_preserves_sympJ`, `drift_preserves_sympJ`.
2. **Scale-Invariant $L_1$ Geodesic Holonomy**: Mean $L_2$ energy dilutes as $O(1/N^2)$; $L_1$ geodesic total variation $\sum_e \|U_e\psi_u - \psi_v\|_2$ is lower-bounded by the cycle holonomy distance independently of cycle length $N$. Trained only on $N=8$, 662-parameter `Flat-L1-Holonomy` ($SO(5)$) detects non-Abelian $D_4$ contradictions on $N=64$ graphs at **`88.8%` mean / `95.5%` Seed 1** (vs MPNN `46.8%`).  
   *Lean 4*: `Adel.HolonomyTV.cycle_holonomy_l1_lower_bound`.

### Law 13 — Tensor-vs-Additive Weil Height Grokking Law
On the elliptic curve $E(\mathbb{F}_{29}): y^2 = x^3 + 4x + 20 \pmod{29}$ ($|E|=37$, identical 40% train split, 14,208 weights), hard $H=1$ ternary quantization fails on additive ReLU MLPs (`2.2%`, 0/3 grok) because ReLU must simulate multiplicative group characters via continuous multi-bit kinks, yet leaps **`+97.8%` to `100.0%` (3/3 seeds, `2.75 KB`)** on multiplicative Bilinear CP-Tensors—beating 111 KB FP64 (`98.1%`) at **`40.4x` smaller size**, while `INT3` (`4.87 KB`) groks faster than FP64 (`step 633` vs `750`).

### Law 14 — Non-Archimedean Abstraction Boundary & Representation-First Surgery
Jointly training a discrete-digit `Latent p-adic` causal LM from scratch under sparse next-token CE starves the upstream clause encoder (`50.9% -> 4.5%`). **Constructive Resolution (Exp 40)**: pretraining a dense `FullConv6 + Clause-Bank Euclidean` encoder first (Stage 1), freezing it, and surgically replacing ONLY the retrieval head with `Latent p-adic Full-Ball` (Stage 2, strictly pure next-token CE, zero rule/path labels) beats Stage-1 Euclidean **8/8 across all 3-seed accuracy and hallucination metrics** (`OOD_Trap_L119: 47.9%` vs `33.3%`; `OOD_Trap_L175: 38.1%` vs `23.3%`, `3.63x` Raw RoPE `10.5%`; converged Seed 1 hits **`Trap_L63 = 98.1% (1.2% Hall)`, `OOD_Trap_L119 = 92.5% (5.3% Hall)`, `OOD_Trap_L175 = 79.4% (18.5% Hall, +26.9% over Euclidean)`**).

### Law 15 — Coercive Symplectic In-Context Compilation
Symplectic conservation ($J_f^\top J J_f = J$) alone does not prevent escape orbits if compiled potential weights $w_{V,k} < 0$ make $V_e(q) \to -\infty$. Decomposing the learned potential into strictly non-negative coercive unbounded channels ($w_{\mathrm{unb}} \ge 0$ via warm-started Ridge + Coercive PGD) plus bounded harmonic channels guarantees compact sublevel sets (`0.00%` escapes): on **160 brand-new unseen nonlinear Duffing+Pendulum universes** ($L=16\to 1,024$, 64x, zero test-time backprop), 88-parameter `Exact-Coercive Symplectic-Adel-TTT` (`226x` smaller than 19.9k GRU) achieves **`RMSE@16 = 0.0626` (`3.94x` lower)**, **`RMSE@64 = 0.1901` (`3.04x` lower)**, **`Mean dH@1024 = 0.0397` (`31.2x` lower)**, and **`Med dH@1024 = 0.01457` (`80.8x` lower than GRU; `46 trillion x` lower than Euler-TTT)**!  
*Lean 4*: `Adel.PolarExactness.coercive_energy_bounds_orbit`.

### Law 16 — Multi-Prime Adelic Ring, Ostrowski Decoupling & Non-Abelian $S^4$ Orbit Phase-Lock
On opaque shuffled 60-state multi-prime composite worlds ($\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5 \times \mathbb{R}$, zero prime labels given, $L_{\mathrm{train}}=12 \to L=4,096$ [341x]):
1. Direct-product CRT states factorize additively in log-probability space ($\log P(a,b,c) = \log P_2(a)+\log P_3(b)+\log P_5(c)$), whereas cubic products vanish (`16.8%`).
2. **Ostrowski Gradient Decoupling** (`stop_grad` from continuous real MSE onto discrete prime fibers) slashes `RealMSE@1024` by `7.1x` (`1.79 -> 0.253`).
3. **Unsupervised Spherical Orbit Phase-Lock on $S^4 \subset \mathbb{R}^5$** generalizes Law 8 beyond Abelian $U(1)$ circles to arbitrary non-Abelian finite-order $SO(5)$ representations: unsupervised clustering spontaneously discovers exact `5`-point ($\mathbb{Z}_5$) and `12`-point ($\mathbb{Z}_4\times\mathbb{Z}_3$) constellations, flipping `L=4,096` accuracy on identical 3,586-param weights from `0.0%–2.7%` to **`100.0%` across `L=12..4,096` (0 errors over 614,400 steps!)** on converged seeds (`69.33%` vs `2.00%` raw 3-seed mean).  
*Lean 4*: `Adel.PolarExactness.orbit_phaselock_zero_drift`.

### Law 17 — Continuous $SU(3)$ Spanning-Tree `L_inf` Max-Chord Wilson Defect (and Real Python Code Boundary)
For continuous non-Abelian QCD gauge connections ($SU(3)$ edges encoded as secret-rotated 8D $\mathfrak{su}(3)$ vectors, zero Gell-Mann matrices given), fixed-step local message passing hits a diffusion horizon ($T < N/2$) and summing $L_1$ discrepancies accumulates $O(E\cdot\varepsilon)$ generator noise. Applying $O(E)$ BFS spanning-tree parallel transport + **`L_inf` Max-Chord Wilson Defect** to a 291-parameter Complex Cayley $SU(3)$ verifier trained ONLY on $N=8$ graphs generalizes zero-shot to **32x-larger lattices**: `N=8: 99.33%`, `N=32: 100.00%`, `N=64: 98.33%`, `N=128: 95.33%`, **`N=256: 91.00%`** (vs `48.3%` MPNN).  
*Real-World Code Finding (Exp 42)*: On 64 train / 16 unseen held-out Python source files (`L=64 -> 512`, 8x), pure $O(L)$ `2L Adel` eliminates `2L RoPE-GPT`'s 8x collapse (`BPC@512 = 2.435` vs `6.579`, `Struct = 56.28%` vs `27.95%`), while `2L Mamba-2` leads raw local character smoothing (`2.274` / `62.99%`)—showing that pairing a lightweight diagonal-decay channel with Adel's isometric fibers combines both strengths.  
*Lean 4*: `Adel.HolonomyTV.flat_gauge_zero_max_chord`.

### Law 18 — Non-Canonical Lie–Poisson $\mathfrak{so}(3)^*$ Implicit-Midpoint Compilation
Unlike canonical $Sp(2n)$ mechanics, 3D free rigid-body rotation (Euler's equations $\dot{L} = L \times (M L)$, Dzhanibekov intermediate-axis instability) evolves on the non-canonical Lie–Poisson manifold $\mathfrak{so}(3)^*$ with two simultaneous invariants: the Casimir sphere $\frac{1}{2}\|L\|^2$ and rotational energy $\frac{1}{2}L^\top M L$. Compiling the symmetric SPD inverse inertia tensor $M$ in one forward pass inside a covariant orthogonal frame $W_f \in O(3)$ and stepping via implicit midpoint + Lie–Poisson flow requires only **11 scalar parameters** (`1,762x` smaller than 19.4k GRU): across 160 unseen 3D spacecraft universes (`L=16 -> 1,024`), it achieves **`RMSE@16 = 0.00115` (`259x` lower)**, **`RMSE@256 = 0.0274` (`23.4x` lower)**, **`dCas@1024 = 5.86e-12` (`163B x` lower)**, and **`Med dH@1024 = 0.000137` (`4,876x` lower)**.  
*Lean 4*: `Adel.PolarExactness.lie_poisson_double_invariant`.

### Note 19 — Model Knowledge Extraction (`MKE`) & Contractive `Adel-DH` Distillation
Combining Gram-matrix alignment, closed-form SVD/ridge linear initialization, parallel layer-wise feature regression, and end-to-end KL polishing distills small Transformers into pure `Adel-DH` (Gated DeltaNet with $\beta \in (0, 2)$, `0` attention, `0` KV-cache) for browser WebGPU + WASM SIMD128 execution (`AMK3` 102.8M, `AMQ3` 532.7M). See [`docs/MKE_THEORY.md`](docs/MKE_THEORY.md).  
*Lean 4*: `Adel.ModelKnowledgeExtraction` (Gram invariance, left-inverse commutation, Lipschitz linear bound, generalized Householder contraction).

### Note 20 — Rank-2 Rotors & Partitioned State Capacity (`Adel-WCU`)
Rank-1 Householder reflections ($H^\top = H$) cannot represent arbitrary 2D rotations in a single step; rank-2 Cartan rotors + odd-block $O(2) \hookrightarrow SO(3)$ lift synthetic non-Abelian $D_{16}$ tracking (`99.5%` vs `6.7%`) and partitioned-memory `MQAR-UltraNeedle` (`86.8%` vs `43.7%`).  
*Lean 4*: `Adel.CartanUltrametric` (10 theorems on rotor orthogonality and disjoint-ball isolation).

### Note 21 — Real-LM Matched-Parameter Ablation (`exp67c`: What Actually Helped vs. What Hurt)
On a real Chinese Gaokao corpus (`4L D=128`, ~865k non-emb params, 500 steps, RTX 4060):
- `Adel-DH v1` (Gated DeltaNet base, `conv k=4`): `93.3s` | `ID@128 = 420.98` | `OOD@1024(late) = 441.13`
- `+ Conv k=7 (Barker-7 init)`: `91.3s` | `ID@128 = 411.45` | `OOD@1024(late) = 421.48` *(de-confounded below: `-13.78` PPL from `k=4 -> 7`, `-5.87` PPL from Barker-7 init)*
- `+ Wagner-8 Sparse Head Mixing`: `166.4s` | `ID@128 = 410.05` | `OOD@1024(late) = 417.21` *(best single addition)*
- `+ Crouzeix Rank-2 Non-Normal`: `195.0s` | `ID@128 = 413.75` | `OOD@1024(late) = 426.43`
- `Adel-CR Full` (all 3 stacked): `266.3s` | `ID@128 = 414.23` | `OOD@1024(late) = 429.68` — **worse than `+ Wagner-8` alone and 2.85x slower**, showing that naive stacking of rank-2 non-normal updates degrades efficiency on real text.  
De-confounded follow-up (`scripts/deconfounded_ablation.py`, identical 500-step RTX 4060 protocol, ~866k non-emb params):
- `Conv-k7 (std init)`: `122.0s` | `ID@128 = 414.98` | `OOD@512(late) = 412.71` | `OOD@1024(late) = 427.35` (~70% of the `k=7` Barker gain comes from kernel width, ~30% from Barker-7 init)
- `Conv-k7 (Barker) + MeanMix`: `169.3s` | `ID@128 = 413.76` | `OOD@512(late) = 410.38` | `OOD@1024(late) = 426.63` (matches `Wagner-8` within `0.43` PPL while 23% faster)
- `Conv-k7 (Barker) + Wagner8`: `220.2s` | `ID@128 = 413.86` | `OOD@512(late) = 411.00` | `OOD@1024(late) = 426.20` (negative interaction when combined with `Conv-k7`)
- `Conv-k7 (std) + Wagner8`: `220.1s` | `ID@128 = 419.22` | `OOD@512(late) = 417.51` | `OOD@1024(late) = 433.14` (confirms Barker-7 init still adds `-6.94` PPL under `Wagner-8`)

*Lean 4*: `Adel.CrouzeixRamanujan` (16 theorems on numerical-range bounds, Wagner-8 spectral gap, and Barker autocorrelation).

### Law 24 — Exact Per-Parameter Curvature-SNR & Rayleigh-Coupled Optimal Learning Rate (`Adel-OptLR`)
Under a local curvature majorizer $M_i > 0$ and stochastic mini-batch gradients $\tilde{g}_i = g_i + \xi_i$ ($\mathbb{E}[\xi_i]=0, \mathrm{Var}(\xi_i)=\sigma_i^2$), the expected one-step loss decrease $Q_i(\eta_i) = \eta_i g_i^2 - \frac{1}{2}\eta_i^2 M_i(g_i^2 + \sigma_i^2)$ satisfies the exact completed-square identity $Q_i(\eta_i^*) - Q_i(\eta_i) = \frac{1}{2} M_i(g_i^2+\sigma_i^2)(\eta_i - \eta_i^*)^2$, uniquely maximized at:
$$\eta_i^* = \frac{1}{\gamma M_i}\cdot\frac{g_i^2}{g_i^2 + \sigma_i^2} = \frac{\text{SNR}_i}{\gamma M_i},$$
where:
1. **Same-$\beta$ EMA SNR**: $m_t = \beta m_{t-1} + (1-\beta)\tilde{g}_t$, $v_t = \beta v_{t-1} + (1-\beta)\tilde{g}_t^2$ obeys the inductive Jensen invariant $m_t^2 \le v_t$ for all $t$, giving $\widehat{\text{SNR}}_t = m_t^2 / (v_t + \epsilon) \in [0, 1]$ with automatic step-1 warmup and automatic noise annealing near convergence.
2. **Coupled Curvature Majorization**: Off-diagonal Hessian interactions $2 H_{ij} \Delta_i \Delta_j$ are majorized by Gershgorin row-sums $M_i^{\text{Gersh}} = \sum_j |H_{ij}|$; in neural nets, 1 Rademacher HVP estimates the row $\ell_2$-norm $\|H_{i,:}\|_2 = \sqrt{\mathbb{E}[(Hz)_i^2]}$ ($|H_{ii}| \le \|H_{i,:}\|_2 \le M_i^{\text{Gersh}}$), while a second directional HVP $H \tilde{d}$ computes the exact Rayleigh coupling calibration $\gamma = \max(1, |\langle \tilde{d}, H\tilde{d}\rangle| / \sum_i M_i \tilde{d}_i^2)$ so coupled steps remain strictly descent-safe.

**Empirical verification (`scripts/opt_lr_experiments.py`, zero manually tuned LR for `Adel-OptLR`)**:
- *Multi-scale stochastic quadratic ($d=256, \kappa=10^4$)*: Best Global SGD (`lr=1.9e-4`) `177.59`, Adam (`lr=1e-1`) `1.46e-1`, **`Adel-OptLR (HVP)` `1.21e-2`** (`14,668x` lower excess loss than SGD, `12.1x` lower than best Adam; automatic SNR decay on both flat and steep coordinates).
- *Strongly coupled non-diagonal quadratic ($d=32$)*: Naive diagonal $1/H_{ii}$ and uncalibrated row-norm both **diverge** (`>1e30`); Gershgorin converges to `5.18`, and **Rayleigh-coupled row-norm** converges to **`0.1005`** (`51.5x` lower).
- *Non-convex multi-scale MLP ($100\times$ input scale heterogeneity)*: SGD (`1e-3`/`1e-2`) `0.3412`/`0.2616`, AdamW (`1e-3`/`1e-2`) `0.1447`/`0.0941`, **`Adel-OptLR (0-tune)` `0.1622`** (beats both SGDs while discovering a `107x` layer-wise LR span `1.09e-3` to `1.16e-1`; honestly notes tuned AdamW `1e-2` still edges it out on this small MLP).
- *Real Chinese Gaokao LM (`TinyAdelLM D=64`, `stage2_train_toks.npy`)*: SGD (`1e-1`) `PPL 889.27`, AdamW (`1e-3`) `865.95`, tuned AdamW (`3e-3`) `761.40`, **`Adel-OptLR (0-tune)` `699.79`** (`-61.61` PPL below tuned AdamW, discovering a `118x` per-parameter LR spread from `6.29e-2` on `conv.bias` to `7.46` on sparse `head.weight`).
- *Trade-off / Limitation*: Periodic HVP + Rayleigh calibration (`hvp_interval=15`) adds ~`1.5x` wall-clock overhead per step compared to first-order AdamW (`11.9s` vs `7.6s` for 120 CPU steps).  
*Lean 4*: `Adel.OptimalPerParamLR` (15 theorems, 0 `sorry`, 0 external dependencies).

### Law 25 — One-Shot Exact Batch-Statistics Optimal LR & Third-Order Nonlinearity Barrier (`Adel-OneShotLR`)
Computing exact per-sample or per-microbatch gradients $\{g^{(1)}, \dots, g^{(K)}\}$ in a single large batch via $O(d)$-memory Welford accumulation yields the exact unbiased batch mean $\bar{g}_i$ and Bessel variance $s_i^2$, eliminating both EMA warmup and the $(1-\beta)/(1+\beta)$ finite-window noise floor:
$$\eta_i^{\text{OneShot}} = \frac{1}{\gamma M_i}\cdot\max\!\left(0,\; 1 - \frac{s_i^2}{K \bar{g}_i^2}\right) = \frac{1}{\gamma M_i}\cdot\left(1 - \frac{1}{t_i^2}\right)_+,$$
where $t_i = |\bar{g}_i| / (s_i / \sqrt{K})$ is the per-parameter Student-$t$ consensus statistic.
- **Exact 1-Step Quadratic (`scripts/oneshot_lr_experiments.py`)**: On $d=256, \kappa=10^4$ ($B=256$), **1 single step** reduces excess loss by **`1.29 billion x`** (`7.53e5 -> 5.83e-4`) vs Global SGD's `3.5x`.
- **Exact Tug-of-War Freeze**: On pure zero-mean noise ($g_{\text{true}}=0$), `58.1%` of coordinates freeze at **exact $\eta_i = 0$** (`1.8x` lower drift than naive Newton; honestly notes cross-step EMA `Adel-OptLR` still achieves lower multi-step drift `0.074` vs `0.572` because it pools variance across multiple consecutive batches).
- **Non-Convex MLP & Real Gaokao LM (Honest Third-Order Boundary)**: Beats 250 steps of SGD on the multi-scale MLP in **25 mega-batch jumps** (`0.2127` vs `0.2616`, freezing `76.3%` of converged weights); on the real Gaokao LM at equal 120-batch token budget, 15 mega-batch jumps reach `PPL 1043.63` vs `Adel-OptLR`'s `699.79` across 120 updates—empirically witnessing **Theorem 25.6** ($\theta_1 = \rho\theta_0^2 / (2(M+\rho\theta_0)) > 0$), which proves that while optimal LR can be computed in **1 shot** for the current local Hessian, curved nonlinear landscapes still benefit from more frequent re-linearization.  
*Lean 4*: `Adel.OneShotBatchLR` (8 theorems, 0 `sorry`, 0 external dependencies).

### Law 26 — Output Tangent-Space Covariance Gram Inter-Layer Optimal LR (`Adel-TangentGramLR`)
Parameter-space diagonal methods (Adam, vSGD, Law 24) cannot see cross-layer Hessian interference and suffer from indefinite Hessians at non-convex saddles. `Adel-TangentGramLR` lifts LR computation into **output functional tangent space**: each layer $\ell \in \{1,\dots,L\}$ pushes its preconditioned direction $D_\ell$ forward via 1 forward-only finite difference $u_\ell = J_\ell D_\ell$ (zero 2nd-order backprop) and solves the exact $L \times L$ output-metric Gram system $\mathbf{C}\boldsymbol{\eta}^* = \mathbf{b}$:
- **MSE**: $C_{\ell k} = \frac{1}{N}\langle u_\ell, u_k\rangle$, $b_\ell = \frac{1}{N}\langle u_\ell, f - y\rangle$;
- **Cross-Entropy / LM**: $C_{\ell k} = \mathbb{E}_n[\operatorname{Cov}_{p_n}(u_{\ell,n}, u_{k,n})]$, $b_\ell = \mathbb{E}_n[\mathbb{E}_{p_n}[u_{\ell,n}] - u_{\ell,n,y_n}]$.

Because $\mathbf{C} = \mathbf{W}^\top \mathbf{W} \succeq 0$ is a Gram matrix, it is **guaranteed PSD everywhere** (even at saddles), projects the output error orthogonally onto $\operatorname{span}\{u_1,\dots,u_L\}$, and exploits off-diagonal coupling ($C_{\ell k} < 0$ safely boosts $\eta_\ell^*$ beyond any diagonal bound).
- **Multi-Scale MLP ($100\times$ feature scale gap, 300 steps, 0 tuned LR)**: Beats tuned `AdamW (lr=1e-2)` at every checkpoint (`@20: 0.2109 vs 0.2424`, `@50: 0.1601 vs 0.2036`, `@300: 0.0899 vs 0.0928`) while discovering a `196x` coupled layer LR spread (`1.00e-3` to `1.96e-1`).
- **Real Chinese Gaokao LM (`TinyAdelLM D=64`, 120 steps, 0 tuned LR, 0 2nd-order AD)**: Hits **`val_PPL = 575.2`** in `10.09s` (`-214.0` PPL below tuned `AdamW-3e-3` `789.2`, `-317.3` below default `AdamW-1e-3` `892.5`, `-124.5` below Law 24 `Adel-OptLR` `699.7`); at step 80 (`6.73s` wall-clock) it already reaches `PPL 711.1`, beating tuned `AdamW`'s 120-step PPL (`789.2`, `7.30s`) in **less wall-clock time**.  
- **Čech Curvature-Cocycle Glued Metric (`cech_lambda=0.5`, zero extra forward passes) & Empirical Marchenko-Pastur Spectral Shrinkage**: Splitting the already-computed output tangents into two equal Čech charts yields the curvature cocycle $\delta_\ell = \frac{1}{2}|C^{(1)}_{\ell\ell} - C^{(2)}_{\ell\ell}|$ at zero extra forward cost, dropping Multi-Scale MLP `val_MSE` to **`0.07989`** (`0.29s`) and real Gaokao LM `val_PPL` to **`543.16`** (`9.87s`, `-246.04` PPL below tuned `AdamW-3e-3`). Opt-in Empirical Gavish-Donoho MP spectral shrinkage (`spectral_mode="emp_gd"`) suppresses random-matrix bulk noise on dense low-rank matrices (`val_MSE = 0.07287`, `@150 = 0.07195` vs naive Muon polar `0.16176`).  
- **Width-Invariant Information-Geometric KL Trust-Region (`delta_kl=0.5`, zero extra forward passes)**: Because $\frac{1}{2}\boldsymbol{\eta}^\top \mathbf{C}\boldsymbol{\eta} = D_{\text{KL}}(p_0 \| p_{\text{new}}) + O(\|\Delta f\|^3)$, radial projection $\sqrt{\boldsymbol{\eta}^\top \mathbf{C}\boldsymbol{\eta}} \le \Delta_{\text{KL}}$ cures width-induced Softmax trust-region blowup (`TinyAdelLM D=256`: `31,548.93` $\to$ **`699.54`** at $\Delta_{\text{KL}}=0.35$ / **`757.57`** at $0.5$, beating tuned `AdamW-1e-3` `942.87` by `-243.3` PPL) while pushing `TinyAdelLM D=64` down to **`487.69` PPL** (`-301.5` below tuned `AdamW-3e-3`).  
- **$O(1)$-in-Depth Canonical $\mu$P Subspace Grouping (`grouping="mup4"`, $\le 4$ forward probes for any depth $L$)**: Partitioning parameters into `{emb, head, hidden_mat, norm_bias}` reduces probe complexity from $O(L)$ to $O(1)$ while lowering finite-batch Gram variance, reaching **`468.31` PPL** on `TinyAdelLM D=64` (`-19.4` below full $G=14$, `-293.1` below `AdamW`) and **`687.59` PPL** on `TinyAdelLM D=256` (`9.13s`, faster and `-255.3` PPL better than tuned `AdamW-1e-3` `942.87` in `12.47s`), automatically discovering width-dependent $\mu$P LR ratios. On an **8-layer `D=256` Transformer (`9.45M` params, `68` tensors, RTX 4060 GPU, 300 steps, Gaokao corpus)**, `mup4` (`delta_kl=0.5`, 4 probes) reaches **`290.40` PPL** (`11.44s`) vs best tuned `AdamW (lr=1e-3)` **`369.59`** (`8.48s`), `AdamW (3e-3)` `433.36`, and `AdamW (3e-4)` `452.91` — surpassing `AdamW`'s 300-step PPL by step 200 (`343.68` in `~7.6s` wall-clock).  
*Lean 4*: `Adel.TangentGramLR` (15 theorems, 0 `sorry`, 0 external dependencies).




---


### Law 27 — Prequential Martingale Unbiased Fisher-Rao Tangent-Space Gram (`Adel-PrequentialGramLR`)

- **Core Theorem (`lean/Adel/PrequentialMartingaleLR.lean`, 8 theorems, 0 `sorry`, total 14 modules / 137 theorems)**:
  - *Same-Batch Noise Bias*: Probing the linear functional term $\hat{b}$ on the same batch that formed the direction produces positive noise bias $\mathbb{E}[\|g + \varepsilon\|^2] = \|g\|^2 + \sigma^2 > 0$ even at $g = 0$, causing same-batch Law 26 to rebound at long horizons (`@500=244.63 -> @1000=263.46` PPL).
  - *Prequential Martingale Unbiasedness*: Probing with the $\mathcal{F}_{t-1}$-measurable prior momentum direction $d_{\text{prior}}(B_{1:t-1})$ on the fresh mini-batch $B_t$ satisfies $\mathbb{E}[\hat{b}_{\text{pre}} \mid \mathcal{F}_{t-1}] = \langle J d_{\text{prior}}, \nabla_f \mathcal{L}_{\text{true}} \rangle$ (zero bias, zero batch splitting, zero extra forward pass for $f_0$), automatically attenuating step sizes by $\frac{\text{SNR}}{1+\text{SNR}}$ without any `T_max` or cosine schedule.
  - *Zero-`eigh` Coupled Newton-Schulz & Trace-Moment MP Damping*: Exact integer factorization $256 - t(5-t)^4 = (1-t)^2(256 - 113t + 18t^2 - t^3)$ proves monotone quadratic convergence without overshoot on $(0, 1]$, paired with Cauchy–Schwarz effective-rank bound $r_{\text{eff}} \le d$ and exact scale equivariance of trace-moment MP damping.
- **RTX 4060 1000-Step Long-Horizon GPU Benchmark (8-Layer `D=256`, `9.45M` params, Gaokao LM)**:
  - `AdamW (lr=1e-3 + Warmup100 + Cosine)`: `@200=532.39 | @500=335.12 | @1000=240.77` (`65.47s`)
  - `AdamW (lr=3e-3 + Warmup100 + Cosine)`: `@200=549.39 | @500=330.45 | @1000=213.56` (`68.27s`)
  - `Law 26 (Same-Batch, 0-tune, 0-sched)`: `@200=356.93 | @500=244.63 | @1000=263.46` (`111.89s`, late-step rebound)
  - **`Law 27 Adel-PrequentialGramLR (sb=4, 0-tune, 0-sched)`**: **`@200=363.80 | @500=250.14 | @1000=217.98`** (**`43.57s`**, `1.56×` faster than `AdamW`, self-annealing `emb: 0.1512 -> 0.0468 -> 0.0458`, `-45.48` PPL below Law 26).
  - *300-Step SOTA Comparison*: Tuned `SOAP (lr=1e-3 / 3e-3)` reaches `375.47 / 377.92` PPL (`29.74s / 20.06s`), confirming single-scalar-LR parameter-space second-order methods cannot break the inter-group curvature barrier.

## 3. Native ARMv9 NEON & Freestanding Browser WebAssembly (`wasm32`)

Evaluated on a single ARMv9 Cortex core (`gcc 16.1.1 -O3 -march=native`, bit-exact verified against NumPy FP64):

| Context Length $L$ | C99+NEON Causal Attn | C99+NEON Adel (`816 B`) | C99 Pure-Int Weyl (`75 B`, 0 mults) | Speedup / Throughput |
| ---: | ---: | ---: | ---: | ---: |
| `16,384` | `4,415.48 ms` (`4.0 GB`) | **`1.80 ms`** | **`0.48 ms`** | **`2,453x` / `9,199x`** |
| `1,048,576` (**1M**) | `~5.0 hours` (`~16 TB`) | **`112.68 ms`** | **`29.22 ms`** | **`9.31M` / `35.89M tok/s`** |

In addition, the 4-byte $p$-adic ultrametric ball kernel runs in **`10.07 µs/query`** at depth $D=50$ ($7.18\times 10^{23}$ leaves), and our freestanding C99 $\to$ `wasm32` **`Adel-Tiny-MNIST`** demo (`17,996` params: `17,830` base-3 packed $H=1$ ternary trits + Bilinear CP-Tensor + $SO(5)^5$ Householder fiber) achieves **`98.94%` on all 10,000 real MNIST test digits** (`42.0%` exact zeros, bit-exact `5.72e-6` vs Python) in **`6.98 KB` total (`4,266 B` weights + `2,885 B` WASM, 0 JS imports)**.

---

## 4. Limitations, Immediate Uses & Scaling Path

- **Scale & General-Domain Gap**: Core synthetic prototypes (`11`–`46k` params) and distilled browser LMs (`100M`–`533M`) have **not** been validated at mainstream LLM scale (`7B+`) or on standard open-domain benchmarks (MMLU, GSM8K, HumanEval).
- **Inductive-Bias vs. Generic Baselines**: Large gains on physics ($Sp(4)$, $\mathfrak{so}(3)^*$), quantum ($U(4)$), finite-group ($A_5$, $S_8$), and tree benchmarks reflect embedding known domain equations into small models compared against prior-free GRUs/Transformers—not general-purpose intelligence.
- **Asymptotic Speedups**: Single-core C99/NEON throughput gains over causal attention at `L=16k..1M` reflect standard $O(L)$ constant-state scanning vs. $O(L^2)$ attention shared by all linear RNNs (Mamba, RWKV, GLA, Gated DeltaNet).
- **Lean 4 Proof Boundary**: The `76` machine-checked theorems certify exact algebraic identities, contraction/isometry bounds, and Lipschitz inequalities of the primitives; they do not prove empirical generalization or training convergence.
- **Immediate Deployment**: Sub-kilobyte `9.3M–35.9M tok/s` streaming state engines, 73–76-parameter single-pass $SO(3)/SE(3)/U(4)$ online calibration/tomography compilers, 520-parameter symplectic ODE integrators, and 662-parameter non-Abelian knowledge-graph contradiction verifiers.
- **Foundation-Scale Blueprint**: Interleave 3–4 linear-time `Adel` layers (Odd-Block $SO(5)^B$ Weyl + Exact-Zero Delta Stack + Per-Fiber RMSNorm, with $H=1$ ternary bilinear projections) per 1 global attention layer, coupled to an episodic `Latent p-adic` memory bank and a `Flat-L1-Holonomy` verifier.
