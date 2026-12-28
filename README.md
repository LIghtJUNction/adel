# Adel

**Structured Linear-Time Neural Primitives, Freestanding C99/NEON/WASM Engines & Lean 4 Algebraic Checks**

Live Browser WASM Demos (offline, zero JS imports): https://lightjunction.github.io/adel/
- **01 / MNIST 1.58-bit** (`6.98 KB` total: `4.17 KB` weights + `2.82 KB` WASM, `98.94%` test): https://lightjunction.github.io/adel/demo/
- **02 / 3D Dzhanibekov Rigid Body** (`11`-param Lie–Poisson integrator vs `5,883`-param GRU): https://lightjunction.github.io/adel/demo/lie-poisson.html
- **03 / 4-Byte Ultrametric Tree Lookup** (`4 B` core, `D=5..50`): https://lightjunction.github.io/adel/demo/padic.html
- **04 / Cart-Pole Swing-Up & Balance** (`528 B` 1.58-bit neural controller): https://lightjunction.github.io/adel/demo/cartpole.html
- **05 / 9x9 Go + AlphaZero PUCT MCTS** (`5.26 KB` 1.58-bit weights + `8.52 KB` WASM): https://lightjunction.github.io/adel/demo/go.html
- **06 / Quadrotor Drone Control** (`546 B` 1.58-bit neural controller): https://lightjunction.github.io/adel/demo/drone.html
- **07 / 3D Running Humanoid Control** (`582 B` 1.58-bit locomotion controller): https://lightjunction.github.io/adel/demo/humanoid.html
- **08 / 246 KB Chinese Poetry LM (`Adel-Shi v2`)** (`245.69 KB` weights+vocab+phonology + `14.37 KB` WASM, `7.11 KB` $O(1)$ state): https://lightjunction.github.io/adel/demo/lm.html
- **09 / Adel-Zip Lossless Compressor** (`18.37 KB` WASM; LP2 delta + byte-plane split + SWAR-LZ + 10-bit rANS): https://lightjunction.github.io/adel/demo/zip.html
- **10 / Chinese Gaokao Essay & Distilled LM (`Adel-Zuowen` / `AMK3` / `AMQ3`)** (Gated DeltaNet / Householder linear RNN, `0` KV-cache, WASM SIMD128 + WebGPU): https://lightjunction.github.io/adel/demo/zuowen.html
- **11 / 470 KB Wavelet Image Generator (`Adel-Hua v1`)** (`470.49 KiB` weights + `22.74 KiB` WASM, [`LIghtJUNction/adel-hua`](https://github.com/LIghtJUNction/adel-hua)): https://lightjunction.github.io/adel/demo/hua.html

---

## What This Repository Actually Is

`Adel` is an engineering-focused research sandbox containing:
1. **Freestanding zero-dependency C99 / ARM64 NEON / `wasm32` SIMD128 inference kernels** (no libc, no JS imports) for ultra-small quantized models (1.58-bit ternary, Q4/Q8 group-quantized linear RNNs) and an experimental lossless compressor.
2. **Self-contained NumPy reference modules** (`adel/fibers.py`, `adel/gated_delta.py`) with hand-derived analytic backpropagation audited against central finite differences (`verify.py`).
3. **Structured inductive-bias prototypes** for physics, symmetry, and finite-state tasks (orthogonal Householder blocks, symplectic integrators, unitary polar retraction, ultrametric prefix matching) plus a **Gated DeltaNet / Householder linear-time LM** (`Adel-DH`).
4. **Lean 4 algebraic verification modules** (`lean/Adel/`, 8 modules, 76 theorems, `0 sorry`, zero external dependencies) checking elementary algebraic identities, contraction/isometry bounds, and Lipschitz error inequalities.

---

## Prior Art & Honest Attribution

To avoid overstating novelty or obscuring standard algorithms behind custom names, here is how `Adel`'s components map to established literature:

| Adel Component | Underlying Method & Academic Lineage | What Adel Adds |
| :--- | :--- | :--- |
| **`Adel-DH` (LM Mixer)** | **Gated DeltaNet** (Yang et al., 2024): $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ with $\beta_t \in (0, 2)$ enabling negative eigenvalues for state tracking (Grazzi et al., ICLR 2025), plus causal Conv1D, RMSNorm, SwiGLU. | Freestanding C99/WASM SIMD128 Q4/Q8 kernels, WebGPU runtime, and small-scale ablations (e.g., sparse head mixing, Conv-k7). |
| **`Symplectic-Adel` / `Lie-Poisson`** | **Hamiltonian / Symplectic Neural Networks** (Greydanus et al., 2019; Jin et al., SympNets, 2020) and geometric numerical integrators (Hairer et al.). | Compact parameterizations (`11`–`520` params) + single-pass coercive ridge compilation for synthetic physics benchmarks. |
| **`Odd-Block Weyl`** | **Householder / Orthogonal RNNs** and Cartan–Dieudonné reflections; $\mathrm{NC}^1$ state tracking (Merrill et al., 2024). | Explicit $O(2m) \hookrightarrow SO(2m+1)$ odd-block embedding (`diag(M, det M)`) and pure-integer $B_4/D_4$ reflections. |
| **`MKE` (Distillation)** | **Gram/CKA representation alignment** (Kornblith et al., 2019) + closed-form SVD/ridge linear initialization + parallel layer-wise feature regression + KL logit distillation. | End-to-end distillation recipes converting small Transformers into pure `Adel-DH` linear RNNs for browser deployment. |
| **`Adel-Hyper` / `Adel-Zip`** | Classical lossless compression: **16-bit 2nd-order linear prediction (LP2) + byte-plane split + SWAR-64 LZ77 + 10-bit rANS**. | Compact, freestanding C99/WASM implementation (note: the earlier "Adelic R-Fiber" label was purely metaphorical; it is standard signal prediction + LZ + rANS). |

---

## Benchmarks (Separated by Scope)

### A. Domain-Specific Inductive-Bias Benchmarks (Synthetic / Known-Structure Tasks)

> **Fairness Caveat**: In these experiments, `Adel` embeds the exact mathematical structure of the task (e.g., Euler's rigid-body equations, $Sp(2n)$ symplectic splitting, $U(4)$ unitary polar projection, or tree prefix containment) and is compared against generic sequence models (GRU / RoPE-GPT) that have no such prior. Large parameter and error reductions here measure **inductive-bias efficiency on matched domains**, not general-purpose superiority.

| Task & Extrapolation | Generic Baseline | Structured Adel Module | Observed Result |
| :--- | :--- | :--- | :--- |
| **3D Rigid Body $\mathfrak{so}(3)^*$** (`L=16 -> 1,024`) | ICL-GRU (19.4k): `RMSE 0.298, dH 0.69` | Implicit-Midpoint Lie–Poisson (11 params) | `RMSE@16 = 0.00115`, `dCas = 5.86e-12`, `Med dH = 1.37e-4` |
| **Unseen 2-Qubit $U(4)$ Gates** (`L=8 -> 256`) | GRU (25k): `25.7%`; Real $O(8)$: `24.3%` | Unitary-Polar TTT (73 real params) | `100.00%` fidelity, `‖Q†Q - I‖ = 2.22e-16` |
| **Unseen Nonlinear Hamiltonians** ($Sp(4)$, `L=16 -> 1,024`) | ICL-GRU (19.9k): `dH 1.24` | Coercive Symplectic-TTT (88 params) | `Med dH = 0.0146`, `0.00%` escape orbits |
| **Hamiltonian Chaos** ($Sp(4)$, `L=16 -> 1,024`) | GRU (5.7k): `dH = 3.27` | Symplectic-Adel (520 params) | `dH = 0.0071` |
| **Symbolic Tree Prefix Lookup** (`D=5 -> 50`) | Poincare Hyperbolic (`D=7`): `4.5%` | Ultrametric Full-Ball (`4 B` core) | `99.9%` (`D=14`), `97.2%–99.0%` (`D=50`) |
| **Non-Abelian $A_5$ / Dyck-2** (`L=256`) | Mamba/GRU: `2.2%` ($A_5$); `18.3%` (Dyck-2) | Odd-Block $SO(5)^B$ Weyl | `99.8%` ($A_5$); `78.3%` mean / `100%` Seed 0 (Dyck-2) |
| **Elliptic Curve $E(\mathbb{F}_{29})$** (40% train) | ReLU MLP (`FP64 34%`, `Ternary 2.2%`) | Bilinear CP-Tensor `Ternary` (`2.75 KB`) | `100.0%` (3/3 seeds) |

### B. Small-Scale Language Modeling & Honest Component Ablation

On a real Chinese Gaokao corpus (`4L, D=128, H=8, V=8192`, ~865k non-embedding params, 500 steps, RTX 4060, `exp67c` matched-parameter ablation):

| Variant (Matched ~865k non-emb params) | Train Time | ID@128 PPL | OOD@512 (late) | OOD@1024 (late) | Takeaway |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Adel-DH v1` (Gated DeltaNet base, `conv k=4`) | `93.3s` | `420.98` | `422.44` | `441.13` | Clean linear-time baseline |
| `+ Conv k=7 (Barker-7 init)` | `91.3s` | `411.45` | `407.60` | `421.48` | `-19.65` OOD PPL, zero speed cost *(note: confounded with `k=4 -> 7` width; see `scripts/deconfounded_ablation.py`)* |
| **`+ Wagner-8 Sparse Head Mixing`** | `166.4s` | **`410.05`** | **`406.07`** | **`417.21`** | **Best single addition (`-23.92` OOD PPL)**, 1.78x slower |
| `+ Crouzeix Rank-2 Non-Normal` | `195.0s` | `413.75` | `410.55` | `426.43` | High overhead (2.1x slower) for modest gain |
| `Adel-CR Full` (all 3 combined) | `266.3s` | `414.23` | `413.86` | `429.68` | **Regresses** vs `+ Wagner-8` alone and is **2.85x slower** — do not stack Crouzeix blindly |

### C. Native C99 / ARMv9 NEON & Browser WASM Engineering

Evaluated on a single ARMv9 Cortex core (`gcc 16.1.1 -O3 -march=native`, bit-exact verified against NumPy FP64):

| Context Length $L$ | Naive C99 Causal Attn ($O(L^2)$) | C99+NEON Adel Block (`816 B` state, $O(L)$) | C99 Pure-Int Weyl (`75 B`, 0 mults) |
| ---: | ---: | ---: | ---: |
| `16,384` | `4,415.48 ms` (`4.0 GB`) | `1.80 ms` | `0.48 ms` |
| `1,048,576` (`1M`) | `~5.0 hours` (`~16 TB`, est.) | `112.68 ms` (`9.31M tok/s`) | `29.22 ms` (`35.89M tok/s`) |

> **Asymptotic Note**: The large speedup at `L=16k..1M` is the expected $O(L)$ vs $O(L^2)$ scaling advantage shared by all constant-state linear RNNs (Mamba, RWKV, GLA, Gated DeltaNet), not a property unique to `Adel`.

---

## Scope & Limitations

- **Scale**: Core experiments range from `11` to `46k` parameters (up to `100M–533M` for MKE-distilled browser models). Nothing in this repository has been trained or validated at mainstream LLM scale (`7B+`) or on standard open-domain NLP benchmarks (MMLU, GSM8K, HumanEval).
- **Lean 4 Proofs**: The `76` theorems in `lean/Adel/` (0 `sorry`, Lean `v4.37.1`) mechanically verify **algebraic identities, determinant parity, matrix contraction/isometry bounds, ultrametric inequalities, and Lipschitz error propagation**. They verify the internal mathematical consistency of the primitives—they do **not** prove generalization, optimization convergence, or superiority over Transformers.
- **Documentation History**: Full experimental logs and structural notes are in [`PAPER.md`](PAPER.md) and [`docs/MKE_THEORY.md`](docs/MKE_THEORY.md).

---

## Repository Structure

```text
adel/
├── README.md                       # Honest overview, prior art, separated benchmarks
├── PAPER.md                        # Technical notes across experimental series & limitations
├── verify.py                       # Numerical invariants, FD gradient checks & C99 bit-exactness
├── adel/
│   ├── fibers.py                   # Structured primitives (Weyl, Polar TTT, Symplectic, p-adic, Holonomy)
│   └── gated_delta.py              # Reference Gated DeltaNet / Householder mixer (base, mean, wagner8)
├── scripts/
│   └── deconfounded_ablation.py    # Controlled PyTorch ablation (k=7 init vs Barker-7, mean vs Wagner-8)
├── c_engine/
│   ├── adel_neon.c                 # Native C99 + ARM64 NEON kernels (816B block, 75B Int-Weyl, 4B p-adic)
│   ├── adel_zip.c / adel_hyper.c   # Lossless compressor (LP2 delta + byte-plane + SWAR-LZ + 10-bit rANS)
│   └── bench_1m.py                 # Bit-exact verification & 1M-token single-core throughput benchmark
├── wasm/                           # Freestanding C99 -> wasm32 kernels & Node.js verification scripts
├── docs/                           # Project site, MKE_THEORY.md & 11 live offline WASM demos
└── lean/                           # Machine-checked Lean 4 algebraic proofs (8 modules, 76 theorems, 0 sorry)
```

---

## Quick Verification

```bash
# 1. Run algebraic invariants, analytic vs finite-difference gradients, and C99 bit-exactness (~5s):
python3 verify.py

# 2. Run native C99+NEON throughput benchmark up to L = 1,048,576:
python3 c_engine/bench_1m.py

# 3. Run Lean 4 algebraic proof suite (zero external dependencies):
cd lean && lake build
```

---

## License

MIT License. Copyright (c) 2026 LIghtJUNction.
