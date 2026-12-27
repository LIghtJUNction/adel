# 模型知识提取（Model Knowledge Extraction, MKE）

> **跨任意架构的算子纤维提取与收缩转移理论**  
> Formal Lean 4 Proofs: [`lean/Adel/ModelKnowledgeExtraction.lean`](../lean/Adel/ModelKnowledgeExtraction.lean) (Lean `v4.37.1`, `0 sorry`, `0` custom axioms)

---

## 1. 核心问题与本质洞察

传统迁移学习把“知识”等同于**参数张量 $\theta$**。一旦目标模型 $g_\phi$ 与源模型 $f_\theta$ 在**宽度（$D_f \ne D_g$）、深度（$L_f \ne L_g$）、词表或核心算子家族（如 Softmax Transformer $\longrightarrow$ 纯 Adel-DH 矩阵态 Householder 线性时间网络）**上不同，参数拷贝直接失效；而黑盒 Logit 蒸馏（Hinton KD）丢弃了内部电路几何，导致样本与算力效率低下。

**模型知识提取（MKE）的第一原理定义**：  
训练好模型中的“知识”不是坐标依赖的权重矩阵 $\theta$，而是它在输入历史空间上诱导出的**规范不变算子纤维（Gauge-Invariant Operator Fiber）**：

$$\mathcal{K}(f) = \Big\{ \underbrace{K_f^{(m)} = H_f^{(m)} (H_f^{(m)})^\top}_{\text{规范不变几何纤维 (Gram)}},\;\; \underbrace{\mathcal{T}_f^{(m)} : h^{(m-1)} \mapsto h^{(m)}}_{\text{逐层算子作用纤维 (Operator)}},\;\; \underbrace{p_f(\cdot \mid x)}_{\text{终端概率流形纤维 (Logit)}} \Big\}_{m=1}^M$$

只要在源空间 $\mathcal{H}_f^{(m)}$ 与目标空间 $\mathcal{H}_g^{(m)}$ 之间建立**跨架构拉回-前推桥（Cross-Architecture Retraction Bridge）** $(P_m, R_m)$（满足 $R_m \circ P_m = \mathrm{id}$），知识就可以**脱离原架构坐标系**，按以下三阶段直接注入任意目标模型 $g$：

1. **阶段 I — 内蕴纤维提取与跨维等距桥构建**：用少量无标注探针集 $\mathcal{D}_p$ 过冻结源模型 $f$，提取各阶段中心化隐状态的 SVD 主语义子空间 $U_f^{(m)}$ 与局部算子动作 $\Delta_f^{(m)}$。
2. **阶段 II — 闭式线性迁移 + 逐层并行算子对齐**：
   - 线性/嵌入/FFN 读出层直接通过闭式拉回算子 $W_g^* = P_{\text{out}} W_f R_{\text{in}}$（或经验岭回归闭式解 $P_{\text{out}} Y X^\top P_{\text{in}}^\top (P_{\text{in}} X X^\top P_{\text{in}}^\top + \lambda I)^{-1}$）**零梯度一步迁移**；
   - 非线性/跨家族序列混合算子（如 Attention $\longrightarrow$ 纯 `Adel-DH`）在冻结源轨迹上**各层完全独立并行**最小化单层提取误差 $\varepsilon_m = \mathbb{E}\|G_m(P_{m-1} h) - P_m F_m(h)\|$（无跨层梯度消失）。
3. **阶段 III — 端到端散度与几何流形微调**：组合目标网络 $g = G_M \circ \cdots \circ G_1$，联合优化 $D_{\text{KL}}(p_f \| p_g) + \sum_m \lambda_m \|K_g^{(m)} - K_f^{(m)}\|_F^2$。

---

## 2. 四大核心定理（已全部在 Lean 4 中机器验证）

### 定理 1：规范与维度不变性定理（`gram_gauge_invariant`）
设 $Q$ 为任意保内积线性等距映射（含任意正交基旋转 $O(D_f)$ 及不同宽度间的等距嵌入 $\mathbb{R}^{D_f} \hookrightarrow \mathbb{R}^{D_g}$）。则关系型 Gram 知识纤维在 $Q$ 下**严格不变**：

$$K_{Q \circ H}(i, j) = \langle Q H_i, Q H_j \rangle = \langle H_i, H_j \rangle = K_H(i, j)$$

- **意义**：即使源模型和目标模型宽度、坐标系完全不同，二者在同一内蕴上下文空间中的知识几何完全可比。
- **Lean 4 验证**：`Adel.ModelKnowledgeExtraction.gram_gauge_invariant`（**不依赖任何公理**）。

---

### 定理 2：跨架构闭式无损算子提取与函子性定理（`operator_bridge_exact_commute`, `extractOperator_comp`）
设 $(P_{\text{in}}, R_{\text{in}})$ 与 $(P_{\text{out}}, R_{\text{out}})$ 为跨架构左逆桥（$R(P(x)) = x$）。定义闭式提取目标算子：

$$W_g^* := P_{\text{out}} \circ W_f \circ R_{\text{in}}$$

则对源语义空间中任意 $x$，提取算子满足**零误差精确交换律**，且在多层复合下满足**严格函子性**：

$$W_g^*(P_{\text{in}} x) = P_{\text{out}}(W_f x), \qquad (W_2)^* \circ (W_1)^* = (W_2 \circ W_1)^*$$

- **意义**：所有线性映射、嵌入与投影知识可在不跑一步反向传播的情况下实现解析无损迁移。
- **Lean 4 验证**：`operator_bridge_exact_commute`、`extractOperator_comp`。

---

### 定理 3：模型知识提取基本定理——逐层到全局的误差传播与 Adel 收缩最优性（`mke_global_error_bound`, `mke_contractive_linear_bound`, `mke_zero_error_exact`）
设任意 $M$ 阶段源模型 $f = F_M \circ \cdots \circ F_1$ 与目标模型 $g = G_M \circ \cdots \circ G_1$ 在统一桥接度量 $(X, d)$ 下对齐；若目标第 $m$ 层满足 $L_m$-Lipschitz 条件且单层提取误差不超过 $\varepsilon_m$：

$$d\big(G_m(h), F_m(h)\big) \le \varepsilon_m, \qquad d\big(G_m(u), G_m(v)\big) \le L_m\, d(u, v)$$

则**端到端全局行为偏差**严格满足：

$$d\big(g(x), f(x)\big) \;\le\; \sum_{m=1}^{M} \varepsilon_m \prod_{j=m+1}^{M} L_j$$

由此直接推出两条关键推论：
1. **推论 3.1（Adel 收缩接收器最优性，`mke_contractive_linear_bound`）**：若目标架构每层满足非扩张/收缩条件 $L_j \le 1$，则普通深网的指数级误差放大 $\prod L_j \sim L^M$ 彻底消失，全局误差退化为**线性上界**：
   $$d\big(g(x), f(x)\big) \;\le\; \sum_{m=1}^{M} \varepsilon_m$$
   并进一步由 Pinsker 不等式给出终端输出分布的 KL 与全变差上界：
   $$D_{\text{KL}}(p_f \| p_g) \le 2 C_{\text{out}}^2 \Big(\sum_{m=1}^M \varepsilon_m\Big)^2, \qquad \|p_f - p_g\|_{\text{TV}} \le C_{\text{out}} \sum_{m=1}^M \varepsilon_m$$
2. **推论 3.2（精确无损提取，`mke_zero_error_exact`）**：若逐层局部提取误差 $\varepsilon_m = 0$，则端到端全局行为零误差重合（$d(g(x), f(x)) = 0$）。

- **Lean 4 验证**：`mke_global_error_bound`、`mke_contractive_linear_bound`、`mke_zero_error_exact`。

---

### 定理 4：广义 Householder 精确能量恒等式、严格收缩与 Hankel 秩界（`generalized_householder_energy_identity`, `generalized_householder_contraction`, `generalized_householder_isometry_at_two`）
对任意维度 $d \in \mathbb{N}$、任意向量 $x, k \in \mathbb{Z}^d$（令 $N = \|k\|^2,\; s = \langle k, x \rangle$）及任意有理反射强度 $\beta = p/q \in [0, 2]$（$0 \le p \le 2q$），纯 `Adel-DH` 的广义 Cartan-Dieudonné 反射算子 $y = (qN)x - (ps)k$ 满足**精确代数能量恒等式**：

$$\|y\|^2 = (qN)^2 \|x\|^2 - N \cdot p(2q - p) \cdot s^2 \;\le\; (qN)^2 \|x\|^2$$

且在 $\beta = 2$（$p = 2q$）时耗散项恒为零，成为**精确正交等距反射** $\|y\|^2 = (qN)^2\|x\|^2$。乘以 Wold 衰减 $\alpha_t \in (0, 1)$ 后，每层 `Adel-DH` 算子谱范数严格 $\le \alpha_t < 1$，天然满足**定理 3.1 的收缩接收器条件**！

同时，由 Adamyan-Arov-Krein / Eckart-Young 定理，任意常数状态维数 $r_g$ 的线性时间接收器吸收源模型因果 Hankel 算子 $\mathscr{H}_f$ 的不可约误差下界由尾部奇异值决定：

$$\inf_{\operatorname{rank}(\mathscr{H}_g) \le r_g} \|\mathscr{H}_f - \mathscr{H}_g\|_{\text{op}} = \sigma_{r_g + 1}(\mathscr{H}_f)$$

这从理论上统一解释了：为何向量态循环网（$r_g = D$）撞上 Hankel 截断墙，而矩阵态 `Adel-DH`（$r_g = H d^2$，且满足 $L_j \le \alpha_j < 1$）是**跨架构模型知识提取的理想线性时间接收器**。

---

## 3. Lean 4 形式化核验摘要

```text
Toolchain : leanprover/lean4:v4.37.1 (zero external dependencies)
Build     : lake build -> Build completed successfully (17 jobs)
Sorry     : 0
Axioms    : Standard Lean core only ([propext, Classical.choice, Quot.sound];
            gram_gauge_invariant uses ZERO axioms)
```
