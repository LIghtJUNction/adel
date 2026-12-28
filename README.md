# Adel

**Arithmetic Tensor Geometry for Linear-Time Neural Architectures**

Site: https://lightjunction.github.io/adel/  
Live Browser WASM Demos:
- **01 / MNIST 1.58-bit** (`6.98 KB` total, `98.94%` test): https://lightjunction.github.io/adel/demo/
- **02 / 3D Dzhanibekov Lie–Poisson** (`11 params / 44 B` vs `5,883p` GRU): https://lightjunction.github.io/adel/demo/lie-poisson.html
- **03 / 4-Byte $p$-adic Tree Zero-Hallucination** (`4 B` core, `D=5..50` / $7.18\times 10^{23}$ leaves): https://lightjunction.github.io/adel/demo/padic.html
- **04 / Robotic Cart-Pole Swing-Up & Balance** (`528 B` 1.58-bit neural controller, interactive disturbance): https://lightjunction.github.io/adel/demo/cartpole.html
- **05 / 9x9 Go + AlphaZero PUCT MCTS** (`5.26 KB` 1.58-bit weights + `8.52 KB` WASM, playable + GNU Go / KataGo matches): https://lightjunction.github.io/adel/demo/go.html
- **06 / Quadrotor Drone Flight Control** (`546 B` 1.58-bit neural controller under wind, turbulence, payload & rotor faults): https://lightjunction.github.io/adel/demo/drone.html
- **07 / 3D Remote-Controlled Running Humanoid** (`582 B` 1.58-bit neural locomotion controller, `3.47 m/s` sprint, WASD/joystick + 3D tackles & crosswind): https://lightjunction.github.io/adel/demo/humanoid.html
- **08 / 246 KB 1.58-bit Prosody-Aware Chinese Poetry LM (`Adel-Shi v2`)** (`245.69 KB` weights+vocab+Pingshui phonology + `14.37 KB` WASM, `7.11 KB` constant $O(1)$ state, strict Ping-Ze & Pingshui/Xinyun rhyme beam search, zero repeated chars): https://lightjunction.github.io/adel/demo/lm.html
- **09 / Adel-Zip 3-Tier Lossless Compressor** (`18.37 KB` freestanding WASM, `0 B` prior): **Hyper** `260.7 MB/s` native 1-core (`636 MB/s` 8-core, `132 MB/s` WASM, faster & `-16.5%` smaller than `zstd -3`); **Fast** `11.1 MB/s` (`4x` faster & `-27.6%` smaller than `zstd -19`); **Max** `3.85x` (`-35.1%` smaller than `zstd -19`): https://lightjunction.github.io/adel/demo/zip.html
- **10 / 295 KB 1.58-bit Gaokao Essay LM (`Adel-Zuowen`)**: https://lightjunction.github.io/adel/demo/zuowen.html

`Adel` (from *Adelic*, $\mathbb{R} \otimes \mathbb{Q}_p$) is a research codebase, formal Lean 4 proof library (**10 modules, 91 machine-checked theorems, 0 `sorry`**), native C99/ARM64 NEON inference engine, and freestanding WebAssembly (`wasm32`) demo suite distilling **69 experimental series** on the geometric and arithmetic limits of neural networks.

Instead of relying on a single Euclidean floating-point inner product, `Adel` decomposes neural computation into **six linear-time** ($O(L \cdot D)$) **mathematical fibers**—orthogonal Lie groups $SO(2m+1)^B$, unitary/orthogonal polar fast-weight compilation ($SO(3), SE(3), S_8, U(4)$), symplectic phase space $Sp(2n)$, phase-locked arithmetic tori $(U(1)^F)^S$, exact-zero delta-stack memory, and non-Archimedean $p$-adic ultrametric balls $\mathbb{Q}_p$—paired with scale-invariant $L_1$ holonomy verification and low Weil-height ($H=1$) bilinear tensor contractions.

---

## Core Conclusions (26 Structural Laws)

1. **Weil Height vs. Border-Rank Barrier**: Real border-rank-2 approximation of $W_d$ suffers catastrophic cancellation ($\Theta(H^{-2d/(d-1)})$ under rational height $H$); $H=1$ ternary (1.58-bit) exact rank-$d$ achieves `0.0000%` error in fewer total bits.
2. **Ostrowski / Adelic Dual-Fiber Split** ($\mathbb{R}\otimes\mathbb{Q}_p$): Coupling Archimedean and $p$-adic fibers bilinearly cuts parameters in half while raising coupled-world $R^2$ from $\le 0.06$ to `0.9838` (58–125x lower MSE).
3. **Hard Height Cutoff Grokking & Exact-Zero Necessity**: Hard forward truncation (`Ternary 1.58b`, `INT3`) prunes high-height memorization; exact zero is essential both in weights (Binary fails without zero) and in fast-weight write gates (`Leak = 0.00000` over 250 distractors).
4. **Cohomological Obstruction of Hallucination** ($H^1(G, \mathbb{F}_5)$): A 70-parameter ternary cohomology tensor achieves `100.0%` accuracy (`0.0%` hallucination) where a 16k-parameter Euclidean MLP hallucinates on `46.0%` of globally contradictory worlds.
5. **Cartan–Dieudonné Linear-Time Non-Abelian Isometry + Linear Readout Purity**: Factored $O(d)^B$ Householder reflections run in $O(D)$ time and break Barrington's $\mathrm{TC}^0 \to \mathrm{NC}^1$ barrier (`99.8%` on $A_5$ at $L=256$ vs Mamba/GRU `2.2%`).
6. **Determinant Parity Obstruction & Odd-Block Rule**: Even-count reflections are trapped in $SO(2m)$ ($\det=+1$). Choosing odd block dimension $d=2m+1$ embeds $O(2m) \hookrightarrow SO(2m+1)$ via $M \mapsto \mathrm{diag}(M, \det M)$, lifting nested Dyck-2 code evaluation at $L=256$ (depth 8) from `21.0%` to `78.3%` mean (`100.0%` Seed 0).
7. **Gauge-Polytope Homotopy**: Training directly on exact arithmetic polytopes (Birkhoff / pure-integer $B_4/D_4$ reflections) avoids basis-misalignment quantization loss, producing 54–75 byte zero-multiplication cores with `0%` drift to $L=4,096$.
8. **Arnold's Cat Map Chaos & Self-Restoring Phase-Lock**: Multi-register arithmetic (`R0 += R1 mod 5`) has positive Lyapunov exponent $\ln\varphi > 0$. Factorized Torus-Tensors with unsupervised subgroup closure and per-step codebook phase-lock spontaneously discover $\mu_5$ and reach `100.0%` exact 1-in-625 CPU state at $L=1,024$ (vs Transformer/GRU `0.12%` at $L=40$).
9. **Non-Archimedean Full-Ball Ultrametric Attention**: Exploiting the strong triangle inequality $d_p(x,z) \le \max(d_p(x,y), d_p(y,z))$ eliminates cross-branch hallucination (`99.9% / 0.0% Hall` on 4.78M-leaf `Trap_D14`, `99.0%` on $D=50$ with $7.18\times 10^{23}$ leaves; `99.1% / 0.6% Hall` on secret-rotated noisy $\mathbb{R}^{16}$ vectors), where Hyperbolic Poincare collapses (`4.5% / 90.2% Hall` at $D=7$).
10. **Covariant Polar Compilation (`Adel-TTT`) Across All Classical Lie Groups**: With 73–144 parameters and zero test-time backprop, covariant isometric fibers + Delta-rule + Newton-Schulz Polar Retraction compile brand-new unseen symmetries to machine precision (`1e-16`): $U(4)$ 2-qubit quantum circuits (`100.00%` fidelity, `L2=0.00000` @ $L=256$), $SO(3)$ (`0.02°` med @ $L=128$), $SE(3)$ (`0.071%` med), and $S_8$ (`100.00%`, including `100.00%` zero-shot deduction of hidden transitions).
11. **Per-Fiber Scale Invariance & Hybrid Synergy**: Per-Fiber RMSNorm eliminates long-context drift (`2L Adel-LM` sweeps RoPE-GPT and Mamba-2 12/12 on `CodeLang`; `Adel Hybrid` cuts English World-Model PPL by `2.81x` at $L=320$ and leads `OmniWorld-3` by `+19.8%` to `+23.4%`).
12. **Symplectic Conservation & Scale-Invariant Holonomy** ($Sp(2n)$ & $L_1$): A 520-parameter `Symplectic-Adel` ($Sp(4)$) achieves `460x` lower Hamiltonian energy drift than GRU at $L=1,024$; a 662-parameter `Flat-L1-Holonomy` ($SO(5)$) trained on $N=8$ generalizes zero-shot to $N=64$ non-Abelian $D_4$ graphs (`88.8%` mean / `95.5%` Seed 1 vs MPNN `46.8%`).
13. **Tensor-vs-Additive Weil Height Grokking Law**: On the elliptic curve $E(\mathbb{F}_{29})$ ($|E|=37$, 40% train), $H=1$ ternary quantization fails on additive ReLU MLPs (`2.2%`) yet leaps to `100.0%` (3/3 seeds, `2.75 KB`) on multiplicative Bilinear CP-Tensors—beating 111 KB FP64 (`98.1%`) at `40.4x` smaller size.
14. **Non-Archimedean Abstraction Boundary & Representation-First Surgery**: Pretraining a dense clause encoder first and surgically replacing ONLY the retrieval head with `Latent p-adic Full-Ball` (strictly pure Next-Token CE, zero rule/path labels) beats Clause-Bank Euclidean **8/8 across all lengths** (`+14.6%` to `+14.8%` 3-seed OOD gain; converged Seed 1 hits `Trap_L63 = 98.1% (1.2% Hall)`, `OOD_Trap_L119 = 92.5% (5.3% Hall)`, `OOD_Trap_L175 = 79.4%` — `7.56x` Raw RoPE!).
15. **Coercive Symplectic In-Context Compilation** *(Law 15, Lean 4 proved)*: Symplectic structure ($J_f^\top J J_f = J$) alone permits non-coercive escape contours ($V_e \to -\infty$). Combining closed-form Ridge + coercive cone projection ($w_{\mathrm{unb}} \ge 0$) + bounded harmonic basis compiles **160 brand-new unseen nonlinear Duffing+Pendulum Hamiltonians in one forward pass (88 params — 226x smaller than GRU)** with **`0.00%` escapes**, `3.94x` lower `RMSE@16`, and **`80.8x` lower median energy drift at $L=1,024$** (`0.01457` vs GRU `1.177`).
16. **Multi-Prime Adelic Ring + Ostrowski Decoupling + Non-Abelian $S^4$ Orbit Phase-Lock** *(Law 16, Lean 4 proved)*: On opaque shuffled 60-state composite worlds ($\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5 \times \mathbb{R}$, zero prime labels), Ostrowski gradient decoupling slashes `RealMSE@1024` by `7.1x`, and unsupervised spherical clustering on $S^4 \subset \mathbb{R}^5$ spontaneously discovers exact `5`-point ($\mathbb{Z}_5$) and `12`-point ($\mathbb{Z}_4\times\mathbb{Z}_3$) constellations—flipping `L=4,096` (341x) accuracy on identical 3,586-param weights from `0.0%–2.7%` (No Phase-Lock) to **`100.0%` zero drift across 614,400 steps** on converged seeds (`69.33%` vs `2.00%` raw 3-seed mean).
17. **Continuous $SU(3)$ Spanning-Tree `L_inf` Max-Chord Wilson Defect & Wold Decomposition** *(Law 17, Lean 4 proved)*: Given secret-rotated continuous QCD $\mathfrak{su}(3)$ edge vectors (zero Gell-Mann matrices given), a 291-parameter Complex Cayley $SU(3)$ verifier trained ONLY on $N=8$ graphs generalizes zero-shot via $O(E)$ BFS spanning-tree transport + `L_inf` max-chord defect to **32x-larger lattices**: `N=32: 100.00%`, `N=64: 98.33%`, `N=128: 95.33%`, **`N=256: 91.00%`** (vs MPNN `48.3%`). On held-out real Python source files (`L=64 -> 512`), Wold Contraction $\oplus$ Isometry (`2L Adel-4`, pure $O(L)$) beats Mamba-2 at `L=128` (`2.381` vs `2.558`) and `L=256` (`2.458` vs `2.533`) while eliminating RoPE-GPT's collapse (`6.579`).
18. **Non-Canonical Lie–Poisson $\mathfrak{so}(3)^*$ Implicit-Midpoint Compilation** *(Law 18, Lean 4 proved)*: For 3D spacecraft Dzhanibekov tumbling ($\dot{L} = L \times (M L)$), an **11-parameter** covariant symmetric SPD Lie–Poisson compiler (**1,762x smaller than 19.4k GRU**) across 160 unseen rigid-body universes (`L=16 -> 1,024`) achieves **`RMSE@16 = 0.00115` (`259x` lower)**, **`dCas@1024 = 5.86e-12` (`163B x` lower)**, and **`Med dH@1024 = 0.000137` (`4,876x` lower)**.
19. **Model Knowledge Extraction (MKE) & Pure `Adel-DH` Contractive Receiver Law** *(Law 19, Lean 4 proved)*: Knowledge is a gauge-invariant operator fiber (`Gram + layer operators + logit manifold`); pure matrix-state `Adel-DH` ($\beta \in [0, 2]$) guarantees $L_j \le \alpha_j < 1$, extracting 24L Softmax Attention into 100% Pure `Adel-DH` (`0 Attention`, `0 KV-Cache`) with `15,996x` PPL drop (`AMQ3` 532.7M & `AMK3` 102.8M running live via WebGPU + zero-shuffle `i32x4.dot_i16x8_s` WASM).
20. **Cartan Bivector Rotors & Ultrametric Zero-Decay Capacity (`Adel-WCU`)** *(Law 20, Lean 4 proved — 10 theorems)*: Rank-1 Householder-Delta ($H^\top = H$) is algebraically obstructed from single-step 2D rotations; Rank-2 Cartan rotors + Odd-Block $O(2) \hookrightarrow SO(3)$ unify rotations and reflections smoothly, while partitioning equal state memory $d^2 = M r^2$ into $M$ disjoint $p$-adic balls multiplies orthogonal capacity by $\sqrt{M}$ with infinite-horizon zero-decay isolation — hitting **`86.8%`** on `MQAR-UltraNeedle` (`4x` capacity + 432 distractors vs `Adel-DH v1` `43.7%`, `RoPE-GPT` `6.6%`) and **`99.5%`** on non-Abelian $D_{16}$ at `L=128` (`14.9x` `Adel-DH v1` `6.7%`).
21. **Crouzeix Non-Normal Cone, Deterministic Ramanujan Head Coupling & Littlewood Filtering (`Adel-CR`)** *(Law 21, Lean 4 proved — 16 theorems; inspired by `openai/math` Families `325`, `178`, `076`)*: Constrains non-normal rank-2 Jordan–Cartan transitions to the complex numerical-range cone $W_{\mathbb{C}}(A_t) \subseteq \overline{\mathbb{D}}$ (allowing $\|A_t\|_2$ up to `2.0` for 1-step pointer transfer while Complete Crouzeix bounds all polynomials by `2`), couples 8 head states via the deterministic 3-regular nonbipartite Wagner Ramanujan graph $M_8$ ($|\lambda_2| = 1 + \sqrt{2} < 2\sqrt{2}$, 0 matmuls), and uses `{-1,+1}` Barker-7/13 flat-spectrum conv priors. On real Chinese Gaokao LM (`4L D=128`, identical `2,048`-float state, `8x` OOD `L=128 -> 1,024`), `Adel-CR` hits **`ID@128 = 312.33`** and **`OOD@1024(late) = 309.91`** (`-19.16` PPL below `Adel-DH v1`, `-140.80` below `RoPE-GPT`, `-147.18` below `Mamba-2`), with matched-param ablations verifying every mechanism independently improves OOD PPL (Wagner-8 `-23.92`, Barker-7 `-19.65`, Crouzeix `-14.70`).
22. **Orthogonally-Invariant Cavity-Newton Memory & Mahler Polar Duality (`Adel-Cavity`)** *(Law 22, Lean 4 proved — 8 theorems; inspired by `openai/math` Families `234`, `221`, `087`, `325`)*: Maintains a damped SPD inverse-Gram cavity resolvent $P_t \in (0, I]$ via inversion-free rank-1 Sherman–Morrison updates (`0 ≺ P_t ⪯ I` proved for $L \to \infty$), upgrading 1st-order `DeltaNet/Adel-DH` into 2nd-order oblique Cavity-Newton associative recall. On correlated non-orthogonal keys ($\cos\theta \in [0.70, 0.92]$), `Adel-Cavity` cuts recall MSE by **`224x–4,284x`** (`165.8M x` in FP64); fixing over-determined $L \gg d_h$ write shrinkage with unit-gain normalized cavity direction gives **`Adel-RL-NormCavity`** `ID@128 = 317.75` and `OOD@512(late) = 312.32 / OOD@1024(late) = 321.33` on real Chinese Gaokao LM (#2 behind `Adel-CR`, beating `Adel-DH v1` and `RoPE-GPT` across all lengths).
23. **2-Simplex Coboundary Self-Healing & Sharp $1/3$-Hölder Brenier MKE Stability (`Adel-Coboundary` & `Adel-Brenier-MKE`)** *(Law 23, Lean 4 proved — 7 theorems; inspired by `openai/math` Families `177` & `374`)*: Lifts fragile 1D spanning-tree holonomy (Law 12/17, which collapses from `100%` to `50%` under `10%` edge corruption) to a **2-simplex coboundary expander** with exact local triangle-majority self-healing (`K5` 320/320 exact 1-step repair proved in Lean 4); a 291-parameter `Adel-Coboundary` verifier trained ONLY on clean `N=8` complexes sweeps **`100.0%` across all 9/9 OOD conditions** (`N=32, 64, 128` × `0%, 5%, 10%` adversarial edge noise) while repairing `90%` corrupted edges back to `98.0%–100.0%` with zero BFS tree. For cross-architecture MKE, formalizes the sharp $1/3$-Hölder Brenier transport wall (`652.9x` perturbation blowup at $\delta=10^{-4}$ for sharp OT vs exact constant `1.35x` 1-Lipschitz stability for smooth $\mu$-strongly convex Brenier potentials), empirically witnessing Sharp-OT's Lipschitz spike (`1.168` vs `0.760`, `-35%` tighter) on real `Qwen2.5-0.5B` Layer `1 -> 24` hidden-state pullback while honestly confirming `Law 19` closed-form linear MKE already captures `86.6%–93.6%` residual-stream cosine geometry.

24. **Exact Per-Parameter Curvature-SNR & Rayleigh-Coupled Optimal Learning Rate (`Adel-OptLR`)** *(Law 24, Lean 4 proved — 15 theorems)*: Derives the closed-form per-parameter optimal step size $\eta_i^* = \frac{1}{\gamma M_i}\cdot\frac{g_i^2}{g_i^2 + \sigma_i^2} = \text{SNR}_i / (\gamma M_i)$, proving global uniqueness over every candidate LR, strict dominance over every global scalar LR on heterogeneous curvature/SNR, Gershgorin & Hutchinson Row-Norm ($\|H_{i,:}\|_2 = \sqrt{\mathbb{E}[(Hz)_i^2]}$) coupling bounds, exact Jensen-EMA invariant $m_t^2 \le v_t$ (so $\widehat{\text{SNR}}_i \in [0, 1]$ with automatic step-1 warmup and noise annealing), and Rayleigh-coupled directional calibration ($\alpha^* = \langle g, d\rangle / \langle d, H d\rangle$) that eliminates off-diagonal divergence. With **zero manually tuned LR**, `Adel-OptLR` (`adel/opt_lr.py`, `scripts/opt_lr_experiments.py`) cuts final excess loss on a $\kappa = 10^4$ stochastic quadratic by **`14,668x`** vs best Global SGD (`1.21e-2` vs `177.59`) and **`12.1x`** vs best Adam (`1.46e-1`), stabilizes strongly coupled Hessians where naive $1/H_{ii}$ diverges, and achieves **`val_PPL = 699.79`** on the real Chinese Gaokao LM (`TinyAdelLM D=64`) — **`-61.61` PPL below tuned `AdamW (lr=3e-3)`** (`761.40`), **`-166.16` below default `AdamW (lr=1e-3)`** (`865.95`), and **`-189.48` below `SGD`** (`889.27`), automatically discovering a **`118x`** per-parameter LR spread (`6.29e-2` on `conv.bias` to `7.46` on sparse `head.weight`).

25. **One-Shot Exact Batch-Statistics Optimal LR & Third-Order Nonlinearity Barrier (`Adel-OneShotLR`)** *(Law 25, Lean 4 proved — 8 theorems)*: Eliminates iterative EMA warmup and the $(1-\beta)/(1+\beta)$ finite-window noise floor by computing exact Bessel-unbiased per-sample batch variance $s_i^2$ over a single large batch of $B$ samples/micro-batches, yielding the zero-EMA James-Stein optimal step $\eta_i^{\text{OneShot}} = \frac{1}{\gamma M_i}\max\!\left(0,\, 1 - \frac{s_i^2}{B\bar{g}_i^2}\right) = \frac{1}{\gamma M_i}(1 - 1/t_i^2)_+$. Coordinates in pure tug-of-war ($|t_i| \le 1$) freeze at **exact $\eta_i = 0$**, while consensus coordinates jump at full Newton scale on Step 1 — cutting excess loss on a $d=256, \kappa=10^4$ quadratic by **`1.29 billion x`** (`7.53e5 -> 5.83e-4`) in **1 single step** and beating 250 steps of SGD on the multi-scale MLP in **25 mega-batch jumps** (`0.2127` vs `0.2616`, freezing `76.3%` of weights). Also formally proves the **Third-Order Nonlinearity Barrier** (Theorem 25.6): when $L'''(\theta) = \rho > 0$, one exact Newton step leaves residual $\rho\theta_0^2 / (2(M+\rho\theta_0)) > 0$, explaining why at equal token budget on the real Gaokao LM, 15 mega-batch jumps (`PPL 1043.63`) trail 120 re-linearized `Adel-OptLR` steps (`PPL 699.79`).

26. **Output Tangent-Space Covariance Gram Inter-Layer Optimal LR (`Adel-TangentGramLR`)** *(Law 26, Lean 4 proved — 15 theorems)*: Lifts optimal learning-rate computation out of indefinite parameter space into **output functional tangent space** (zero 2nd-order backprop, guaranteed PSD everywhere). Pushes each layer's scale-invariant direction $D_\ell$ forward via 1 forward-only finite difference $u_\ell = J_\ell D_\ell$ and solves the exact $L \times L$ output-metric Gram system $C_{\ell k} = \mathbb{E}_n[\operatorname{Cov}_{p_n}(u_{\ell,n}, u_{k,n})]$ (Cross-Entropy/LM) or $\frac{1}{N}\langle u_\ell, u_k\rangle$ (MSE) for the jointly-optimal layer LR vector $\boldsymbol{\eta}^* = (\mathbf{C} + \lambda D)^{-1}\mathbf{b}$ — automatically dampening positively-coupled layers AND counter-steering negatively-coupled layers beyond any diagonal bound. With **zero manually tuned LR and zero 2nd-order AD**, `Adel-TangentGramLR` (`adel/tangent_gram_lr.py`) beats tuned `AdamW (lr=1e-2)` on the $100\times$ multi-scale MLP at every checkpoint (**`0.0899`** vs `0.0928`, discovering a `196x` layer LR spread) and achieves **`val_PPL = 575.2`** on the real Chinese Gaokao LM (`TinyAdelLM D=64`, 120 steps, `10.09s`) — **`-214.0` PPL below tuned `AdamW (lr=3e-3)`** (`789.2`, `7.30s`), **`-317.3` below default `AdamW (lr=1e-3)`** (`892.5`), and **`-124.5` below Law 24 `Adel-OptLR`** (`699.7`, `11.23s`), already beating tuned `AdamW`'s 120-step PPL at step 80 (`6.73s` wall-clock!). Upgrading the Gram diagonal with exact $K=2$ **Čech Curvature-Cocycle Metric Damping** (`cech_lambda=0.5`, zero extra forward passes) further drops MLP MSE to **`0.07989`** (`0.29s`) and Gaokao LM PPL to **`543.16`** (`9.87s`, **`-246.0` PPL below tuned `AdamW`**); opt-in **Empirical Gavish-Donoho Marchenko-Pastur Spectral Shrinkage** (`spectral_mode="emp_gd"`) pushes noisy/low-rank MLP MSE down to **`0.07287`** (`@150: 0.07195`) while avoiding naive Muon polar noise amplification (`0.16176`). Adding exact **Information-Geometric KL Trust-Region Projection** ($\sqrt{\boldsymbol{\eta}^\top \mathbf{C}\boldsymbol{\eta}} \le \Delta_{\text{KL}} = 0.5$, zero extra forward passes) breaks the 500 PPL barrier on `D=64` (**`487.69` PPL**, **`-301.5` below tuned `AdamW`**) AND prevents width-explosion on 4×-wider `TinyAdelLM D=256` (`31,548.93` $\to$ **`699.54` / `757.57` PPL**, **`-243.3` below tuned `AdamW 1e-3`** `942.87`). Compressing probes from $O(L)$ down to **$O(1)$ canonical $\mu$P grouping** (`grouping="mup4"`, $\le 4$ probes for ANY depth!) further improves BOTH `D=64` (**`468.31` PPL**, `-293.1` vs `AdamW`, `-19.4` vs full) and `D=256` (**`687.59` PPL** in `9.13s`, **faster AND `-255.3` PPL better than tuned `AdamW 1e-3`** `942.87` in `12.47s`), automatically discovering $\mu$P width scaling! On a real **8-layer `D=256` Multi-Head Transformer (`9.45M` params, `68` tensors, RTX 4060 GPU, 300 steps, Gaokao corpus)**, `grouping="mup4"` (only 4 probes vs 68!) hits **`290.40` PPL** (`11.44s`), beating the best tuned `AdamW (lr=1e-3)` (`369.59` PPL, `8.48s`) by **`-79.2` PPL** — and already surpassing `AdamW`'s 300-step PPL at step 200 (`343.68`, `~7.6s`, **1.5× fewer tokens AND less wall-clock time!**).
27. **Prequential Martingale Unbiased Fisher-Rao Tangent-Space Gram (`Adel-PrequentialGramLR`)** *(Law 27, Lean 4 proved — 8 theorems, total 14 modules / 137 theorems, 0 `sorry`)*: Eliminates the in-sample mini-batch noise bias ($\mathbb{E}[\hat{b}_{\text{same}}] = \|g\|^2 + \sigma^2 > 0$) that causes same-batch Gram optimizers to rebound at long training horizons (`244.63 -> 263.46` PPL at step 1000). By probing the $O(1)$ `mup4` Fisher-Rao + Čech Gram with the $\mathcal{F}_{t-1}$-measurable prior momentum direction $d_{\text{prior}}(B_{1:t-1})$ on the fresh mini-batch $B_t$ (zero batch splitting, zero extra forward pass for $f_0$), $\mathbb{E}[\hat{b}_{\text{pre}} \mid \mathcal{F}_{t-1}] = \langle J d_{\text{prior}}, \nabla_f \mathcal{L}_{\text{true}} \rangle$ has **exact zero noise bias** and automatically attenuates step sizes by $\frac{\text{SNR}}{1 + \text{SNR}}$ as training converges — replacing manual warmup and cosine annealing with **zero `T_max`**. On the **8-layer `D=256` 9.45M-param Transformer (RTX 4060, 1000 steps, Gaokao LM)**: `Adel-PrequentialGramLR` (`sb=4`, 0-tune, 0-warmup, 0-schedule) achieves **`@200=363.80, @500=250.14, @1000=217.98` PPL** in **`43.57s`** (self-annealing `emb: 0.1512 -> 0.0468 -> 0.0458`), eliminating the same-batch rebound (`-45.5` PPL vs Law 26 `263.46`), beating `AdamW (lr=1e-3 + Warmup100 + Cosine)` (`@200=532.39, @500=335.12, @1000=240.77`, `65.47s`) at every checkpoint, matching peak-tuned `AdamW (lr=3e-3 + Warmup100 + Cosine)` (`213.56`, `68.27s`) at `@1000` while staying **`-185.6` PPL ahead at `@200`, `-80.3` PPL ahead at `@500`, and `1.56×` faster in wall-clock** (and beating tuned 300-step `SOAP` SOTA `375.47` PPL by >85 PPL). Also formalizes the zero-`eigh` Guo–Higham Coupled Newton-Schulz fourth-root identity $256 - t(5-t)^4 = (1-t)^2(256 - 113t + 18t^2 - t^3)$ and trace-moment MP damping scale equivariance in `lean/Adel/PrequentialMartingaleLR.lean`.

Full derivations, tables, and honest limitations are documented in [`PAPER.md`](PAPER.md).

---

## Headline Empirical Results

| Domain & Extrapolation | Mainstream Baseline | Adel | Improvement |
| :--- | :--- | :--- | :--- |
| **Browser WASM `Adel-Tiny-MNIST`** (`60k -> 10k` test) | FP32 LeNet (`~240 KB` + JS runtime) | **1.58b Ternary + $SO(5)^5$ (`17,996` params)** | **`98.94%` test in `6.98 KB` total (`4.17 KB` weights + `2.82 KB` WASM, 0 JS imports)** |
| **3D Rigid Body $\mathfrak{so}(3)^*$** (`L=16 -> 1,024`) | ICL-GRU (19.4k): `RMSE 0.298, dH 0.69` | **Lie-Poisson-Adel-TTT (11 params)** | **`RMSE@16 = 0.00115` (`259x` lower), `dCas = 5.86e-12`, `Med dH = 1.37e-4`** |
| **Native C99+NEON (`L = 1,048,576`, 1 ARMv9 core)** | C99 Attn @ `16k`: `4,415 ms` (`4 GB`); @ `1M`: `~5 hrs / 16 TB` | **Adel (`816 B`)** / **Int-Weyl (`75 B`, 0 mults)** | **`112.68 ms` (`9.31M tok/s`)** / **`29.22 ms` (`35.89M tok/s`)** |
| **Quantum $U(4)$ Unseen 2-Qubit Gates** (`L=8 -> 256`) | GRU (25k): `25.7%`; Real $O(8)$: `24.3%`; No-Polar: `25.6%` | **Unitary-Polar TTT (73 real params)** | **`100.00%` fidelity, `L2=0.00000`**, `‖Q†Q - I‖ = 2.22e-16` |
| **Unseen $SO(3)$ / $SE(3)$ / $S_8$** (`L=4 -> 256`) | RoPE-GPT (38k): `89.9°`; GRU (22k): `105.4%` | **Covariant Polar TTT (76–144 params)** | **`0.02°` med** / **`0.071%` med** / **`100.00%` (even w/ hidden state)** |
| **Unseen Nonlinear Hamiltonians** ($Sp(4)$, `L=16 -> 1,024`) | ICL-GRU (19.9k): `dH 1.24`; Euler-TTT: `6.8e11` | **Exact-Coercive Symp-TTT (88 params)** | **`Med dH = 0.0146` (`80.8x` lower), `0.00%` escapes** |
| **Multi-Prime 60-State CRT Ring** (`L=12 -> 4,096`, 341x) | GRU (17.7k): `0.33%`; No Phase-Lock: `2.00%` | **Ostrowski $SO(5)^8$ + $S^4$ Orbit Lock (3.6k)** | **`100.0%` @ `L=4,096` (Seeds 0–1), `34.7x` raw mean** |
| **Hamiltonian Chaos** ($Sp(4)$, `L=16 -> 1,024`) | GRU (5.7k): `dH=3.27`; ResMLP: `1.57` | **Symplectic-Adel (520 params)** | **`dH = 0.0071` (`460x` lower drift)** |
| **Continuous QCD $SU(3)$ Lattices** (`N=8 -> 256`, 32x) | Continuous MPNN (4.5k): `48.3%` @ `N=64` | **Complex $SU(3)$ Tree + `L_inf` (291 params)** | **`98.3%` @ `N=64`, `95.3%` @ `128`, `91.0%` @ `256`** |
| **Non-Abelian $D_4$ Contradictions** (`N=8 -> 64`) | Edge-MPNN (11.8k): `46.8%` | **Flat-L1-Holonomy** ($SO(5)$, 662 params) | **`88.8%` mean / `95.5%` Seed 1** (`17.8x` smaller) |
| **Hierarchy & Continuous Latent $\mathbb{Q}_3$** (`D=5 -> 50`) | Hyperbolic: `4.5%` (`90.2%` Hall) @ `D=7` | **p-adic Full-Ball (4B core / 3.4k latent)** | **`99.9% (0% Hall)` @ `D=14`**; **`99.0%` @ `D=50`**; **`99.1%`** raw $\mathbb{R}^{16}$ |
| **Elliptic Curve** ($E(\mathbb{F}_{29})$, 40% train) | Additive ReLU: `FP64 34%`, `Ternary 2.2%` | **Bilinear CP-Tensor `Ternary H=1` (`2.75 KB`)** | **`100.0%` (3/3 seeds)** — beats 111 KB FP64 (`40.4x` smaller) |
| **625-State Neural CPU (`L=10 -> 1,024`)** | Transformer / GRU: `0.12%` @ `L=40` | **Factorized Torus-Tensor + Phase-Lock (4.4k)** | **`100.0%` exact 1-in-625 @ `L=1,024`** |
| **Multi-Layer LMs (`CodeLang`, `English`, `OmniWorld-3`)** | 2L RoPE-GPT & 2L Mamba-2 (28k–46k) | **2L Adel Pure $O(L)$ & Adel Hybrid (26k–27.7k)** | **12/12 CodeLang sweep**; **`2.81x` lower English PPL**; **`+19.8%` OmniWorld** |

---

## De-confounded Real-LM Ablation (`scripts/deconfounded_ablation.py`)

To separate the individual contributions of causal conv kernel width (`k=4 -> k=7`), Barker-7 initialization, and cross-head state mixing (`MeanMix` vs `Wagner-8`) on the Chinese Gaokao LM (`4L D=128, H=8, V=8192`, 500 steps, matched ~866k non-embedding params, RTX 4060):

| Variant (Matched ~865k–866k non-emb params) | Train Time | ID@128 PPL | OOD@512 (late) | OOD@1024 (late) | Takeaway |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Adel-DH v1` (base, `conv k=4`, `exp67c`) | `93.3s` | `420.98` | `422.44` | `441.13` | Clean Gated DeltaNet baseline |
| `+ Conv k=7 (Barker-7 init)` (`exp67c`) | `91.3s` | `411.45` | `407.60` | `421.48` | `-19.65` OOD PPL, zero speed overhead |
| `+ Wagner-8` (`conv k=4`, `exp67c`) | `166.4s` | **`410.05`** | **`406.07`** | **`417.21`** | Best single OOD PPL (`-23.92`), 1.78× slower |
| `Conv-k7 (std init)` *(de-confounded)* | `122.0s` | `414.98` | `412.71` | `427.35` | Widening `k=4 -> 7` alone explains `-13.78` of `-19.65` (~70%); Barker-7 init adds a real `-5.87` (~30%) for free |
| `Conv-k7 (Barker) + MeanMix` *(de-confounded)* | `169.3s` | `413.76` | `410.38` | `426.63` | Ties `Wagner-8` within `0.43` PPL while **23% faster** (no 3-neighbor gather) |
| `Conv-k7 (Barker) + Wagner8` *(de-confounded)* | `220.2s` | `413.86` | `411.00` | `426.20` | Negative interaction: stacking `Conv-k7` + head mixing regresses vs either alone |
| `Conv-k7 (std) + Wagner8` *(de-confounded)* | `220.1s` | `419.22` | `417.51` | `433.14` | Confirms Barker-7 init still helps (`-6.94` PPL vs std init) under `Wagner-8` |

> **Practical Takeaway**: On real text, `k=4 -> 7` accounts for ~70% of the Barker-7 conv gain and Barker-7 initialization contributes a genuine, zero-overhead ~30% (`-5.87` to `-6.94` PPL). Under `Conv-k7`, simple all-to-all `MeanMix` matches `Wagner-8` within `0.43` PPL while running **23% faster**, and stacking `Conv-k7` with head mixing degrades OOD PPL compared to using `Conv-k7 (Barker)` (`421.48`, fastest) or `Conv-k4 + Wagner-8` (`417.21`, lowest PPL) alone.

---

## Repository Structure

```text
adel/
├── PAPER.md                # Full research monograph (14 laws, tables, boundaries, hardware scaling)
├── verify.py               # Standalone numerical, gradient (FD), and C99/NEON verification suite
├── adel/
│   ├── fibers.py           # Clean reference implementations of Adel's core mathematical fibers
│   ├── gated_delta.py      # Gated DeltaNet / Householder contraction reference
│   ├── opt_lr.py           # Law 24: Adel-OptLR exact per-parameter optimal LR (NumPy + PyTorch)
│   ├── oneshot_lr.py       # Law 25: Adel-OneShotLR zero-EMA batch-statistics optimal LR
│   └── tangent_gram_lr.py  # Laws 26-27: Adel-TangentGramLR & Adel-PrequentialGramLR (Martingale unbiased Fisher-Rao Gram)
├── c_engine/
│   ├── adel_neon.c         # Native C99 + ARM64 NEON SIMD engine (816B state, 75B Int-Weyl, 4B p-adic)
│   ├── adel_zip.c          # Native C99 Adelic Dual-Fiber lossless compressor (Fast & Max vs zstd -19)
│   ├── adel_hyper.c        # Native C99 Adel-Hyper 261 MB/s SWAR-LZ + 4-way 10-bit rANS (vs zstd -3)
│   ├── Makefile
│   └── bench_1m.py         # Bit-exact verification & 1,048,576-token single-core benchmark
├── wasm/
│   ├── adel_mnist.c          # Freestanding C99 -> wasm32 MNIST kernel (2,885 B, 0 JS imports)
│   ├── adel_lie_poisson.c    # Freestanding C99 -> wasm32 3D Lie-Poisson + GRU engine (9.29 KB)
│   ├── adel_padic.c          # Freestanding C99 -> wasm32 4-byte p-adic vs Euclid/Hyperbolic (4.45 KB)
│   ├── adel_cartpole.c       # Freestanding C99 -> wasm32 528 B 1.58-bit Cart-Pole engine (3.87 KB)
│   ├── adel_go.c             # Freestanding C99 -> wasm32 9x9 Go + PUCT MCTS engine (8.52 KB)
│   ├── adel_drone.c          # Freestanding C99 -> wasm32 546 B Quadrotor Drone engine (4.72 KB)
│   ├── adel_humanoid.c       # Freestanding C99 -> wasm32 582 B 3D Running Humanoid engine (8.92 KB)
│   ├── adel_lm.c             # Freestanding C99 -> wasm32 246 KB Prosody-Aware Chinese Poetry LM + Beam Search (14.4 KB)
│   ├── adel_zip.c            # Freestanding C99 -> wasm32 3-tier Adel-Zip (Hyper/Fast/Max, 18.37 KB)
│   ├── Makefile
│   └── verify_*.js           # Node.js bit-exact audits & latency benchmarks for all WASM demos
├── docs/
│   ├── index.html            # Project site (https://lightjunction.github.io/adel/)
│   └── demo/                 # 10 client-side WASM demos (MNIST, 3D, p-adic, Cart-Pole, Go, Drone, Humanoid, LM, Zip, Zuowen)
├── scripts/
│   ├── deconfounded_ablation.py # De-confounded real-LM ablation suite
│   ├── opt_lr_experiments.py    # Law 24: 4-regime Adel-OptLR empirical benchmark suite
│   └── oneshot_lr_experiments.py # Law 25: 1-step quadratic, tug-of-war freeze & mega-batch LM suite
└── lean/                   # Machine-checked Lean 4 formal proofs (14 modules, 137 theorems, 0 sorry, 0 external deps)
    ├── Adel/
    │   ├── OddBlockParity.lean            # Law 6: Determinant parity obstruction & O(2m) -> SO(2m+1)
    │   ├── UltrametricBall.lean           # Law 9: Strong triangle inequality, ball dichotomy, 0-hallucination
    │   ├── ExactZeroLeak.lean             # Laws 1, 3, 4: Exact-zero non-leakage, W_3/W_4 H=1, d^1 o d^0 = 0
    │   ├── HolonomyTV.lean                # Law 12, 17: Scale-invariant L1 cycle holonomy & SU(3) tree defect
    │   ├── PolarExactness.lean            # Laws 7, 10, 12, 15, 16, 18: B4/D4, NS polar, Sp(4), coercive, Lie-Poisson
    │   ├── ModelKnowledgeExtraction.lean  # Law 19: Gauge-invariant Gram fiber, MKE error bound, Adel-DH contraction
    │   ├── CartanUltrametric.lean         # Law 20: Rank-2 Cartan rotors & ultrametric sqrt(M) zero-decay capacity
    │   ├── CrouzeixRamanujan.lean         # Law 21: Crouzeix non-normal cone, Wagner-8 Ramanujan, Barker-7/13
    │   ├── CavityMahler.lean              # Law 22: Hanner polar duality, Sherman-Morrison SPD cavity resolvent
    │   └── CoboundaryBrenier.lean         # Law 23: K4/K5 2-simplex coboundary repair & smooth Brenier stability
    └── Adel.lean
```

---

## Verification & Formal Proofs

### 1. Numerical, Gradient & Native C99/NEON Verification
```bash
# Verifies all algebraic/Lie/Symplectic/Unitary/Elliptic invariants,
# central finite-difference gradients on all 6 reference fibers,
# and bit-exactness of c_engine/adel_neon.c (~5 seconds):
python3 verify.py

# Run the native C99+NEON benchmark up to L = 1,048,576 tokens:
python3 c_engine/bench_1m.py
```

### 2. Machine-Checked Lean 4 Proofs (0 `sorry`, Zero External Dependencies)
```bash
cd lean && lake build
```
Verified under `leanprover/lean4:v4.37.1` with zero `sorry` placeholders and no Mathlib dependency.

---

## License

MIT License. Copyright (c) 2026 LIghtJUNction.
