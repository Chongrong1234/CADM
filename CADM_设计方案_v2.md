# CADM: Cross-Architecture Distribution Matching（v2 严谨重构）

## 跨架构分布匹配即插即用插件 —— 修订版

---

## 重构说明

本版本修复了 v1 方案中的以下关键问题：

| # | v1 问题 | v2 修复 | 位置 |
|---|--------|--------|------|
| 1 | CA-NCFM 异构架构参数插值不合法 | 改为**特征空间插值** | §4.3 |
| 2 | L_consist 强制绝对表示一致（语义错误） | 改为**中心化余弦一致性**（相对结构对齐） | §3.2 |
| 3 | 三角不等式 bound trivial | 降级为 motivation，新增**梯度冲突分析** | §3.5, §7 |
| 4 | L_consist 与 L_match 梯度冲突未分析 | 新增**梯度假说检验** + 交替优化策略 | §3.5 |
| 5 | 熵正则化只防跨类坍缩 | 新增**类内 diversity 正则化** | §3.2 |
| 6 | L_match_multi 与 L_base_DM 冗余 | 统一为 L_match（多架构 DM 即包含主架构） | §3.1 |
| 7 | CNN/ViT 嵌入维度不匹配 | 共享 projection head | §5.1 |
| 8 | 随机架构对采样忽略难度差异 | 引入**难度加权采样** | §3.3 |

---

## 一、问题形式化

### 1.1 现有 DM 方法的核心局限

传统分布匹配（DM）方法的优化目标为：

\[
S^* = \arg\min_S \mathbb{E}_{\theta \sim P_\theta}\left[\left\|\frac{1}{|T|}\sum_{x \in T} \phi_\theta(x) - \frac{1}{|S|}\sum_{s \in S} \phi_\theta(s)\right\|^2\right]
\]

其中 \(\theta \sim P_\theta\) 仅表示**同一架构的不同随机初始化**，而非不同架构。

**单架构优化的核心问题：** 合成数据 S 学会了在 ConvNet-3 的嵌入空间中模仿真实数据分布，但不同架构的嵌入空间具有不同的几何结构——ConvNet-3 认为"猫和狗相似"并不蕴含 ResNet-18 也持有相同的相对关系。这在数学上等价于：

\[
D(\mu_{\theta_A}(S), \mu_{\theta_A}(T)) \approx 0 \quad\not\Rightarrow\quad D(\mu_{\theta_B}(S), \mu_{\theta_B}(T)) \approx 0
\]

**一个具体的思想实验：** 假设真实数据有两个类别 {猫, 狗}。在 ConvNet-3 的嵌入空间中，类中心之间的距离 d_A(猫, 狗) = 2.3；在 ViT 的嵌入空间中，d_B(猫, 狗) = 5.7。一个仅用 ConvNet-3 蒸馏的合成数据集可能精确复现 d_A ≈ 2.3，但在 ViT 下，其类间距离可能坍缩为 d_B ≈ 0.4 或膨胀为 d_B ≈ 12.1——当用 ViT 训练分类器时，这导致严重的分布偏移。

### 1.2 CADM 的核心洞察（修正版）

现有跨架构方法（MetaDD, Model Pool, IID）通过聚合多架构信息来提升泛化，但它们共享一个隐含假设：**在多架构上匹配真实数据分布，等价于合成数据本身具备架构不变性。** 这个假设不成立。

**CADM 的核心洞察是：** 跨架构泛化的充分条件是合成数据的**内部类间关系结构**在不同架构视角下保持**自洽**。具体而言，如果通过 ConvNet 观察到的 "猫-狗相似度 / 猫-车相似度" 的比例关系与通过 ViT 观察到的比例关系一致，那么合成数据捕获的就是架构无关的语义结构——即使不同架构的绝对特征尺度差异很大。

**形式化：** 令 \(\mathcal{R}_\theta(S)\) 表示合成数据 S 在架构 θ 下的**相对关系结构**（由类条件均值的成对余弦相似度矩阵定义）。CADM 的核心目标是：

\[
\boxed{S^* = \arg\min_S \left[ \underbrace{\sum_{k=1}^{K} D_{match}(\mu_{\theta_k}(S), \mu_{\theta_k}(T))}_{\text{多架构分布匹配}} + \lambda \cdot \underbrace{\sum_{a \neq b} D_{struct}(\mathcal{R}_{\theta_a}(S), \mathcal{R}_{\theta_b}(S))}_{\text{跨架构结构自洽性}} \right]}
\]

关键区别：\(D_{struct}\) 衡量的是**关系结构**的一致性，而非**绝对表示**的一致性。

---

## 二、CADM 框架总览

```
                              ┌──────────────────────────────────────────┐
                              │         Architecture Pool                │
                              │  Θ_pool = {θ₁, θ₂, ..., θ_K}           │
                              │                                          │
                              │  ConvNet-3  ResNet-18  VGG-11  ViT-Tiny │
                              │  (纯卷积)   (残差)    (经典)  (Transformer)│
                              └──────────┬───────────────────────────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    │                    │                    │
                    ▼                    ▼                    ▼
              ┌──────────┐        ┌──────────┐        ┌──────────┐
              │  θ₁ =    │        │  θ₂ =    │        │  θ_K =   │
              │ ConvNet-3│        │ ResNet-18│        │ ViT-Tiny │
              │  + proj  │        │  + proj  │        │  + proj  │
              └────┬─────┘        └────┬─────┘        └────┬─────┘
                   │                   │                   │
     ┌─────────────┼───────┐   ┌───────┼───────┐   ┌─────┼─────────────┐
     │             │       │   │       │       │   │     │             │
     ▼             ▼       ▼   ▼       ▼       ▼   ▼     ▼             ▼
  μ_θ₁(T)      μ_θ₁(S)       μ_θ₂(T)  μ_θ₂(S)       μ_θ_K(T)      μ_θ_K(S)
     │             │           │        │             │               │
     └──────┬──────┘           └───┬────┘             └──────┬────────┘
            │                      │                         │
            ▼                      ▼                         ▼
     ┌──────────────┐      ┌──────────────┐         ┌──────────────┐
     │  L_match(θ₁) │      │  L_match(θ₂) │         │  L_match(θ_K)│
     │ = ║μ_T-μ_S║² │      │ = ║μ_T-μ_S║² │   ...   │ = ║μ_T-μ_S║² │
     └──────┬───────┘      └──────┬───────┘         └──────┬───────┘
            │                     │                        │
            └─────────────────────┼────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │  L_match = Σ_k L_match  │
                    │  (多架构分布匹配)         │
                    └────────────┬────────────┘
                                 │
    ┌────────────────────────────┼────────────────────────────┐
    │                            │                            │
    ▼                            ▼                            ▼
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
│ R_θ₁(S) vs       │   │ R_θ₁(S) vs       │   │ R_θ₂(S) vs       │
│ R_θ₂(S)          │   │ R_θ₃(S)          │   │ R_θ_K(S)         │
│                  │   │                  │   │                  │
│ 相对结构一致性    │   │ 相对结构一致性    │   │ 相对结构一致性    │
│ L_struct₁₂       │   │ L_struct₁₃       │   │ L_struct_K-1,K   │
└──────┬───────────┘   └──────┬───────────┘   └──────┬───────────┘
       │                      │                      │
       └──────────────────────┼──────────────────────┘
                              │
                              ▼
                    ┌──────────────────────────────┐
                    │  L_struct = Σ_{a≠b}          │
                    │  D_struct(R_θa(S), R_θb(S))  │
                    └────────────┬─────────────────┘
                                 │
                                 ▼
            ┌──────────────────────────────────────────┐
            │  L_total = L_match                       │
            │          + λ_struct · L_struct            │
            │          + λ_div · L_diversity            │
            │          [+ λ_cross · L_cross_eval]       │
            └──────────────────────────────────────────┘
```

---

## 三、损失函数详细设计（严谨重构）

### 3.1 多架构分布匹配损失 L_match

对于架构池 \(\Theta_{pool} = \{\theta_1, \ldots, \theta_K\}\)，每个架构 θ_k 后接一个共享的 projection head \(g_\phi(\cdot)\) 将不同维度的特征映射到统一的 d 维空间。特征映射为 \(\tilde{\phi}_{\theta_k}(x) = g_\phi(\phi_{\theta_k}(x))\)。

\[
L_{match} = \frac{1}{K}\sum_{k=1}^{K} \sum_{c=1}^{C} \left\|\frac{1}{|T_c|}\sum_{x \in T_c} \tilde{\phi}_{\theta_k}(x) - \frac{1}{|S_c|}\sum_{s \in S_c} \tilde{\phi}_{\theta_k}(s)\right\|^2
\]

**设计说明：**
- L_match 统一覆盖了所有池内架构（包括原 DM 方法的主架构），不再需要单独的 L_base_DM 项——消除了 v1 中的冗余。
- Projection head g_φ 是一个轻量的 2 层 MLP（d_in → 256 → 128），参数在所有架构间共享。它解决 CNN（~512-dim spatial-pooled）和 ViT（~192-dim cls_token）嵌入维度不一致的问题。
- 当基础方法有特定损失（如 NCFM 的 NCFD）时，L_match 可替换为该方法的原生损失——CADM 的 L_struct 和 L_diversity 作为附加项独立于 L_match 的具体形式。

### 3.2 跨架构相对结构一致性损失 L_struct ⭐ 核心创新（修正版）

#### 3.2.1 v1 版本的问题

原方案将 L_consist 定义为绝对表示的一致性：

\[
L_{consist}^{v1} = \|\mu_{\theta_a}(S_c) - \mu_{\theta_b}(S_c)\|^2
\]

**逻辑错误：** 真实数据在不同架构下的绝对表示天然不同（\( \|\mu_A(T_c) - \mu_B(T_c)\|^2 \) 通常很大）。强迫合成数据的绝对表示在不同架构间一致，等价于强迫合成数据偏离真实数据的自然行为——这会导致 L_consist 和 L_match 的结构性梯度冲突。

#### 3.2.2 v2 修正：中心化余弦结构一致性

**正确的问题：** 不是"不同架构看到相同的绝对值"，而是"不同架构看到相同的**相对关系结构**"。

**定义（相对关系结构）：** 对于架构 θ，合成数据 S 的相对关系结构 \(\mathcal{R}_\theta(S)\) 由类条件均值的**中心化方向**定义：

\[
\tilde{\mu}_\theta(S_c) = \mu_\theta(S_c) - \bar{\mu}_\theta(S), \quad \bar{\mu}_\theta(S) = \frac{1}{C}\sum_{c=1}^{C} \mu_\theta(S_c)
\]

\[
v_\theta(S_c) = \frac{\tilde{\mu}_\theta(S_c)}{\|\tilde{\mu}_\theta(S_c)\|_2}
\]

其中 \(\tilde{\mu}_\theta(S_c)\) 是去除了全局偏移后的类条件表示，\(v_\theta(S_c)\) 是其单位方向向量。

**L_struct 定义：**

\[
\boxed{L_{struct} = \frac{1}{K(K-1)}\sum_{a=1}^{K}\sum_{b \neq a} \sum_{c=1}^{C} \left(1 - v_{\theta_a}(S_c)^\top v_{\theta_b}(S_c)\right)}
\]

**直觉：** 它不关心 \(\|\mu_A(S_c)\|\) 是否等于 \(\|\mu_B(S_c)\|\)（不同架构的嵌入尺度天然不同），也不关心全局均值是否一致（不同架构有不同的"原点"）。它只关心：**从全局均值出发，类别 c 指向的方向在架构 A 和架构 B 中是否一致**。

**验证该设计满足性质：**
1. **平移不变性：** 对任意全局偏移 t，L_struct(μ + t) = L_struct(μ)。不同架构的全局均值差异不影响 loss。
2. **缩放不变性：** 对任意放缩因子 σ > 0，L_struct(σ·μ) = L_struct(μ)。不同架构的特征尺度差异不影响 loss。
3. **正交补完备性：** L_struct = 0 当且仅当对于所有架构对 (a,b) 和所有类别 c，\(v_{\theta_a}(S_c)\) 和 \(v_{\theta_b}(S_c)\) 指向完全相同的方向——即类间相对几何完全一致。

#### 3.2.3 防坍缩机制（修正版）

**类间坍缩防护——熵正则化：**

\[
L_{entropy} = -\frac{1}{K}\sum_{k=1}^{K} H(p_\theta(S)), \quad p_\theta(S)_c = \frac{\exp(\|\tilde{\mu}_\theta(S_c)\|/\tau)}{\sum_{j=1}^{C} \exp(\|\tilde{\mu}_\theta(S_j)\|/\tau)}
\]

其中 τ 是温度参数。这一项鼓励所有类别的中心远离全局均值（类间分离），防止所有 v_θ(S_c) 坍缩到同一个方向。

**类内坍缩防护——Diversity 正则化（新增）：**

\[
L_{diversity} = -\frac{1}{K}\sum_{k=1}^{K} \frac{1}{C}\sum_{c=1}^{C} \frac{1}{|S_c|}\sum_{s \in S_c} \|\tilde{\phi}_{\theta_k}(s) - \mu_{\theta_k}(S_c)\|^2
\]

这一项鼓励**同一类别内**的合成样本在嵌入空间中保持一定分散度，防止类别内所有样本映射到完全相同的特征（per-class collapse）。这是 v1 中熵正则化无法覆盖的防护。

#### 3.2.4 设计选择矩阵（修正版）

| 选择维度 | 选项 | v2 推荐 | 理由 |
|---------|------|--------|------|
| 结构度量 D_struct | 余弦距离 / 秩相关 / 归一化 MMD | **余弦距离**（中心化后） | 平移+缩放不变，计算简单，无超参数 |
| 匹配粒度 | 逐类 / 全局 / 两者 | **逐类**（类条件方向对齐） | 全局结构由逐类对齐间接保证 |
| 二阶结构 | 仅方向 / 方向+类间距离比 | **仅方向 (v1)** | 类间距离比作为消融选项 |
| 架构对采样 | 全对 / 随机 / 难度加权 | **难度加权采样** | 见 §3.3 |

### 3.3 难度加权架构对采样

v1 使用随机采样架构对。但不同架构对的"对齐难度"差异很大——ConvNet-3 ↔ ConvNet-5 天然接近，ConvNet-3 ↔ ViT-Tiny 则差异悬殊。随机采样可能使"困难对"得不到充分优化。

**修正方案：** 维护每个架构对 (a,b) 的 L_struct 的指数移动平均（EMA）：

\[
\bar{L}_{struct}^{(a,b)} \leftarrow \beta \cdot \bar{L}_{struct}^{(a,b)} + (1-\beta) \cdot L_{struct}^{(a,b)}
\]

每轮迭代以概率 \(p(a,b) \propto \bar{L}_{struct}^{(a,b)}\) 采样架构对（即历史结构差异越大的对越可能被采样）。

**效果：** 优化资源自动聚焦于"最难对齐"的架构对，提升样本效率。

### 3.4 跨架构显式评估损失 L_cross_eval

与 v1 相同——每 I_cross 次迭代在 held-out 验证架构 θ_val（不参与训练）上计算分布匹配质量：

\[
L_{cross\_eval} = \sum_{c=1}^{C} \left\|\mu_{\theta_{val}}(T_c) - \mu_{\theta_{val}}(S_c)\right\|^2
\]

### 3.5 梯度冲突分析与优化策略（新增）

#### 3.5.1 冲突分析

L_match 和 L_struct 在 v2 修正后仍有潜在的梯度冲突，但严重程度大幅降低：

**v1 冲突（严重）：** L_match 推动 μ_A(S) → μ_A(T)，L_consist 推动 μ_A(S) → μ_B(S)。如果 μ_A(T) 和 μ_B(T) 相距很远，两个梯度近乎反向。

**v2 冲突（缓解）：** L_match 推动 μ_A(S) → μ_A(T)，L_struct 推动 v_A(S) → v_B(S)（方向对齐，不要求模长一致）。两个目标不再直接冲突：S 可以同时满足 μ_A(S) 靠近 μ_A(T)（通过调整模长）且 v_A(S) 靠近 v_B(S)（通过调整方向）。

**梯度冲突的形式化检验：** 定义梯度冲突角：

\[
\cos(\theta_{conflict}) = \frac{\nabla_S L_{match} \cdot \nabla_S L_{struct}}{\|\nabla_S L_{match}\| \cdot \|\nabla_S L_{struct}\|}
\]

在训练过程中监控 cos(θ_conflict)。如果 cos(θ_conflict) 持续 < -0.5（梯度方向几乎相反），则表明存在未解决的冲突，需要降低 λ_struct；如果 cos(θ_conflict) > 0（梯度方向一致），则 L_struct 与 L_match 协同优化。

**这一监控指标本身是一个有价值的诊断工具**，可用于指导 λ_struct 的在线调整。

#### 3.5.2 总损失与优化策略

\[
\boxed{L_{total} = L_{match} + \lambda_{struct} \cdot L_{struct} + \lambda_{ent} \cdot L_{entropy} + \lambda_{div} \cdot L_{diversity} + \lambda_{cross} \cdot L_{cross\_eval}}
\]

**优化策略（默认：联合优化）：** 所有损失项同时反向传播。λ_struct 建议从 0.01 开始，根据梯度冲突角的监控结果动态调整。

**备选：交替优化（当检测到严重梯度冲突时启用）：**
- 奇数步：仅优化 L_match + L_entropy + L_diversity
- 偶数步：仅优化 L_struct
- 效果等价于在 L_match 约束的可行域内寻找结构一致性最优解

---

## 四、CA-NCFM：跨架构 Min-Max 扩展（修正版）

### 4.1 动机

不同架构对不同类别和频率成分的"检查难度"不同——ResNet 可能对某个类的低频结构敏感，ViT 对另一个类的高频纹理敏感。使用固定权重组合架构信息忽略了这种异质性。CA-NCFM 通过 min-max 博弈**自动发现并针对性地优化最不利的架构-频率组合**。

### 4.2 问题形式化

回顾 NCFM [Wang et al., CVPR 2025] 的 min-max 框架：

\[
\min_S \max_{\psi} \text{NCFD}(S, T; f_\theta, \psi)
\]

其中 ψ 是频率采样网络，NCFD 在频率空间中衡量分布差异。

**CA-NCFM 扩展：**

\[
\boxed{\min_S \max_{\alpha \in \Delta^{K-1}, \psi \in \Psi} \text{NCFD}(S, T; \mu_{mixed}, \psi)}
\]

其中 \(\mu_{mixed}(S) = \sum_{k=1}^{K} \alpha_k \cdot \mu_{\theta_k}(S)\)，α = softmax(w)，w ∈ ℝ^K 可学习。Δ^{K-1} 是 K 维单纯形。

**关键修正（v1 → v2）：** v1 在参数空间做插值 \(\theta_{mixed} = \sum_k \alpha_k \theta_k\)——这在异构架构间不成立（ConvNet-3 和 ResNet-18 的参数张量形状不同）。v2 改为在**特征空间**做插值，绕过参数量不匹配问题，且特征空间插值具有自然的几何解释。

### 4.3 特征空间架构插值

**定义（混合架构的分布表示）：**

\[
\mu_{mixed}(S) = \sum_{k=1}^{K} \alpha_k \cdot \tilde{\phi}_{\theta_k}(S), \quad \alpha = \text{softmax}(w), \quad w \in \mathbb{R}^K
\]

其中 \(\tilde{\phi}_{\theta_k}(x) = g_\phi(\phi_{\theta_k}(x))\) 是经共享 projection head 映射后的特征。

**直觉：** 这等价于构建了一个"虚拟架构"，其嵌入空间中的每个点都是 K 个真实架构嵌入的凸组合。通过调整 α，我们可以连续地在不同架构的"视角"之间平滑切换。

**梯度流分析：**

\[
\nabla_w \text{NCFD} \propto \frac{\partial \text{NCFD}}{\partial \mu_{mixed}} \cdot \frac{\partial \mu_{mixed}}{\partial \alpha} \cdot \frac{\partial \alpha}{\partial w}
\]

其中 \(\frac{\partial \mu_{mixed}}{\partial \alpha_k} = \tilde{\phi}_{\theta_k}(S)\)，梯度流是良定义的。**关键优势：** 不需要反向传播通过架构 θ_k 的参数——只需要其前向特征输出。这比参数空间插值更稳定且更高效。

**理论依据：** 特征空间的凸组合对应于架构集成（ensemble）的预测平均。在分布匹配的语境下，\(\mu_{mixed}\) 是 K 个架构对数据分布的"联合视角"——通过对抗性地调整 α，我们找到最能暴露合成数据分布缺陷的视角组合。

### 4.4 CA-NCFM 算法（修正版）

```
算法: CA-NCFM (v2 修正版)

输入:  真实数据集 T, 合成数据集 S (随机初始化),
       架构池 Θ_pool = {θ_1, ..., θ_K},
       共享 projection head g_φ,
       频率网络 ψ,
       可学习架构混合权重 w ∈ R^K

参数:  T_outer (外层迭代), T_inner (内层迭代),
       η_S, η_ψ, η_w (学习率),
       λ_struct, λ_ent, λ_div

1.  初始化 S (从真实数据随机采样)
2.  初始化 w = (1/K, ..., 1/K) (均匀混合)
3.  for t_outer = 1 to T_outer:
4.      // ====== 步骤 1: 内层 Max (更新 ψ 和 w) ======
5.      for t_inner = 1 to T_inner:
6.          采样一批真实数据 x ~ T, 合成数据 s ~ S
7.          // 在所有 K 个架构上提取特征（修正：特征空间操作）
8.          for k = 1 to K:
9.              h_k_real = g_φ(φ_{θ_k}(x))
10.             h_k_syn  = g_φ(φ_{θ_k}(s))
11.         end for
12.         // 特征空间混合（修正：非参数空间）
13.         α = softmax(w)
14.         h_mixed_real = Σ_k α_k · h_k_real
15.         h_mixed_syn  = Σ_k α_k · h_k_syn
16.         // NCFD 计算
17.         采样频率: t = ψ(ε), ε ~ N(0, I)
18.         L_ncfd = ∥Chf(t; h_mixed_real) - Chf(t; h_mixed_syn)∥²
19.         // 最大化 NCFD (更新 ψ 和 w)
20.         ψ = ψ + η_ψ · ∇_ψ L_ncfd
21.         w = w + η_w · ∇_w L_ncfd
22.     end for
23.
24.     // ====== 步骤 2: 外层 Min (更新 S) ======
25.     重新采样批次
26.     // 主损失: 在最不利混合视角下的 NCFD
27.     L_main = NCFD(S, T; h_mixed, ψ)
28.     // 相对结构一致性损失（修正版）
29.     for k = 1 to K:
30.         计算 v_{θ_k}(S_c) = normalized centered class means  // 见 §3.2.2
31.     end for
32.     L_struct = Σ_{a≠b} Σ_c (1 - v_{θ_a}(S_c)^⊤ v_{θ_b}(S_c))  // 余弦结构一致性
33.     // 防坍缩损失
34.     L_entropy = -Σ_k H(p_{θ_k}(S))        // 类间熵正则化
35.     L_diversity = -Σ_k Σ_c Var(s ∈ S_c)    // 类内多样性
36.     // 总损失
37.     L_total = L_main
38.              + λ_struct · L_struct
39.              + λ_ent · L_entropy
40.              + λ_div · L_diversity
41.     // 更新合成数据
42.     S = S - η_S · ∇_S L_total
43. end for
44. return S
```

### 4.5 与标准 NCFM 的关系（修正版）

| 维度 | NCFM | CA-NCFM (v2) |
|------|------|-------------|
| 特征提取器 | 固定单架构 | **K 个架构的特征凸组合** |
| 架构空间 | 离散（一个架构） | **连续（单纯形 Δ^{K-1}）** |
| Max 对象 | 仅频率网络 ψ | **ψ + 架构混合权重 w** |
| 插值空间 | N/A | **特征空间（非参数空间）** |
| 分布度量 | NCFD（单架构特征） | **NCFD（混合特征）+ 相对结构一致性** |
| 额外计算 | 基准 | **K 次前向传播 + 单纯形梯度** |

**CA-NCFM 退化为 NCFM 的条件：** 当 K=1 或 α = (1, 0, ..., 0)（只有单一架构被激活）时，CA-NCFM 完全等价于标准 NCFM。这保证了向后兼容性。

---

## 五、即插即用兼容性设计

### 5.1 架构池 + Projection Head（修正版）

**修正要点：** 每个池内架构后接一个共享的 projection head g_φ，将异构嵌入空间映射到统一的 d 维空间。

```
架构池配置:
┌─────────────────┬──────────┬──────────────┬──────────────────────┐
│ 架构             │ 参数量    │ 原始嵌入维度  │ 经 g_φ 后维度 (d=128) │
├─────────────────┼──────────┼──────────────┼──────────────────────┤
│ ConvNet-3       │ ~0.3M    │ 128          │ 128                  │
│ ConvNet-5       │ ~0.6M    │ 256          │ 128                  │
│ ResNet-18 (mini)│ ~1.1M    │ 512          │ 128                  │
│ VGG-11 (mini)   │ ~1.3M    │ 512          │ 128                  │
│ MobileNetV2     │ ~0.6M    │ 1280         │ 128                  │
│ ViT-Tiny        │ ~5M      │ 192          │ 128                  │
└─────────────────┴──────────┴──────────────┴──────────────────────┘
```

**Projection head g_φ 设计：** 2 层 MLP + BatchNorm + ReLU，所有架构共享。在 CADM 训练期间与 S 一起优化（不冻结），使之适应跨架构对齐任务。

### 5.2 接口定义（修正版）

```python
class CADM_Plugin:
    """
    跨架构分布匹配插件 v2
    核心改动: feature-space interpolation + cosine structure consistency
    """
    def __init__(self, base_method, arch_pool, shared_proj_head, config):
        self.base_method = base_method
        self.arch_pool = arch_pool       # List[torch.nn.Module], 每个已包含共享 proj_head
        self.proj_head = shared_proj_head
        self.K = len(arch_pool)

        # 损失权重
        self.lambda_struct  = config.get('lambda_struct', 0.05)
        self.lambda_entropy = config.get('lambda_entropy', 0.01)
        self.lambda_diversity = config.get('lambda_diversity', 0.01)
        self.lambda_cross_eval = config.get('lambda_cross_eval', 0.0)

        # 架构混合 (for CA-NCFM mode)
        self.use_ca = config.get('use_ca_ncfm', False)
        if self.use_ca:
            self.w = nn.Parameter(torch.zeros(self.K))  # learnable mixing weights

        # 难度加权采样的 EMA 追踪
        self.register_buffer('struct_ema', torch.ones(K, K))
        self.ema_beta = 0.9

        # 梯度冲突监控
        self.grad_conflict_history = []

    def compute_loss(self, S, T, iteration):
        # S: 合成数据, T: 真实数据批次

        # 1. 在所有架构上提取特征
        all_feats_S = []  # [K, B, d]
        all_feats_T = []
        for k, arch in enumerate(self.arch_pool):
            with torch.no_grad() if self.use_ca else torch.enable_grad():
                feats_S = self.proj_head(arch(S, return_features=True))
                feats_T = self.proj_head(arch(T, return_features=True))
            all_feats_S.append(feats_S)
            all_feats_T.append(feats_T)
        all_feats_S = torch.stack(all_feats_S)  # [K, B, d]
        all_feats_T = torch.stack(all_feats_T)  # [K, B, d]

        # 2. 主要损失：多架构分布匹配
        if self.use_ca:
            # CA-NCFM模式：特征空间混合
            alpha = F.softmax(self.w, dim=0)
            mixed_S = (alpha.unsqueeze(-1).unsqueeze(-1) * all_feats_S).sum(dim=0)
            mixed_T = (alpha.unsqueeze(-1).unsqueeze(-1) * all_feats_T).sum(dim=0)
            loss_main = self.base_method.compute_loss_from_features(mixed_S, mixed_T)
        else:
            # 标准模式：逐架构匹配
            loss_main = sum(
                self.base_method.compute_loss_from_features(all_feats_S[k], all_feats_T[k])
                for k in range(self.K)
            ) / self.K

        # 3. 跨架构相对结构一致性 ⭐ (v2 修正：余弦结构对齐)
        # 计算逐类中心化方向
        class_means_S = []  # [K, C, d]
        for k in range(self.K):
            means = compute_class_conditional_means(all_feats_S[k], S.labels)
            class_means_S.append(means)
        class_means_S = torch.stack(class_means_S)  # [K, C, d]

        # 全局均值中心化
        global_mean = class_means_S.mean(dim=1, keepdim=True)  # [K, 1, d]
        centered_means = class_means_S - global_mean  # [K, C, d]
        # 归一化到单位方向
        directions = F.normalize(centered_means, dim=-1, eps=1e-8)  # [K, C, d]

        # 余弦一致性：架构对之间逐类方向对齐
        loss_struct = 0.0
        n_pairs = 0
        for a in range(self.K):
            for b in range(a+1, self.K):
                loss_struct += (1.0 - (directions[a] * directions[b]).sum(dim=-1)).mean()
                n_pairs += 1
        loss_struct /= n_pairs

        # 更新架构对难度 EMA
        with torch.no_grad():
            self.struct_ema[a, b] = (self.ema_beta * self.struct_ema[a, b]
                                     + (1 - self.ema_beta) * loss_struct.item())
            self.struct_ema[b, a] = self.struct_ema[a, b]

        # 4. 防坍缩正则化
        # 类间熵 (prevent inter-class collapse)
        class_norms = centered_means.norm(dim=-1)  # [K, C]
        class_probs = F.softmax(class_norms / self.tau, dim=-1)  # [K, C]
        loss_entropy = -torch.sum(class_probs * torch.log(class_probs + 1e-8), dim=-1).mean()

        # 类内 diversity (prevent intra-class collapse) — v2 新增
        loss_diversity = 0.0
        for k in range(self.K):
            for c in range(self.num_classes):
                mask = (S.labels == c)
                if mask.sum() > 1:
                    class_feats = all_feats_S[k, mask]  # [n_c, d]
                    class_center = class_feats.mean(dim=0)
                    loss_diversity -= (class_feats - class_center).norm(dim=-1).mean()
        loss_diversity /= (self.K * self.num_classes)

        # 5. 跨架构显式评估 (可选)
        loss_cross_eval = 0.0
        if self.val_arch is not None and iteration % self.I_cross == 0:
            val_feats_S = self.proj_head(self.val_arch(S, return_features=True))
            val_feats_T = self.proj_head(self.val_arch(T, return_features=True))
            loss_cross_eval = self.base_method.compute_loss_from_features(val_feats_S, val_feats_T)

        # 6. 总损失
        loss_total = (loss_main
                      + self.lambda_struct * loss_struct
                      + self.lambda_entropy * loss_entropy
                      + self.lambda_diversity * loss_diversity
                      + self.lambda_cross_eval * loss_cross_eval)

        # 7. 梯度冲突监控 (detached, 仅用于诊断)
        if iteration % 50 == 0:
            grad_main = torch.autograd.grad(
                loss_main, S, retain_graph=True, create_graph=False)[0]
            grad_struct = torch.autograd.grad(
                self.lambda_struct * loss_struct, S, retain_graph=True, create_graph=False)[0]
            cos_sim = F.cosine_similarity(
                grad_main.flatten(), grad_struct.flatten(), dim=0)
            self.grad_conflict_history.append(cos_sim.item())

        return loss_total, {
            'loss_main': loss_main.item(),
            'loss_struct': loss_struct.item(),
            'loss_entropy': loss_entropy.item(),
            'loss_diversity': loss_diversity.item(),
            'loss_cross_eval': loss_cross_eval.item(),
            'grad_conflict_cos': self.grad_conflict_history[-1] if self.grad_conflict_history else 0,
            'arch_weights': F.softmax(self.w, dim=0).detach().cpu().numpy() if self.use_ca else None,
        }
```

### 5.3 难度加权架构对采样（修正版）

```python
def sample_arch_pair(self):
    """基于历史 L_struct EMA 的难度加权采样"""
    if self.training:
        # 获取上三角的 EMA 值
        triu_indices = torch.triu_indices(self.K, self.K, offset=1)
        ema_values = self.struct_ema[triu_indices[0], triu_indices[1]]
        # 难度加权概率
        probs = F.softmax(ema_values / self.sample_temp, dim=0)
        # 采样
        idx = torch.multinomial(probs, 1).item()
        a, b = triu_indices[0, idx].item(), triu_indices[1, idx].item()
        return a, b
    else:
        # 评估时使用全对
        return None  # 信号：遍历所有对
```

### 5.4 计算开销分析（修正版）

| 组件 | v1 估算 | v2 实际 | 说明 |
|------|--------|--------|------|
| 多架构前向传播 | +1×（随机对） | **+K×, K=4-6** | v2 的 CA-NCFM 需要所有 K 个架构的特征用于混合 |
| 跨架构结构一致性 | O(C × d) | **O(C × d)** | 不变 |
| 架构权重优化 | O(K) | **O(K)** | 不变 |
| 总体额外开销 | ~1.3-1.5× | **~2-3×（K=4-6）** | v2 更诚实；适当设计后仍远小于梯度匹配（5-50×） |

**v2 开销增大的原因是诚实的：** 特征空间插值需要同时拥有所有 K 个架构的特征才能形成混合视角。但 K 个架构的前向传播可以并行化（batch 操作），且 K 被限制在 4-6 个轻量模型——单卡 A100/RTX 4090 上足以应对。

---

## 六、理论分析框架（修正版）

### 6.1 三角不等式动机（降级为非正式 motivation）

> **注：** 以下分析不作为独立理论贡献，仅用于说明 L_match 和 L_struct 联合优化的直觉基础。

对于任意两个架构 A, B，合成数据 S 在架构 B 上的分布匹配误差可以被分解：

\[
D(\mu_B(S), \mu_B(T)) \leq D(\mu_B(S), \mu_A(S)) + D(\mu_A(S), \mu_A(T)) + D(\mu_A(T), \mu_B(T))
\]

其中：
- 第一项 \(D(\mu_B(S), \mu_A(S))\) 衡量合成数据的**架构间表示差异**。v2 的 L_struct 通过要求相对方向对齐来约束此项（虽然不直接最小化，但方向对齐限制了该项的增长）。
- 第二项 \(D(\mu_A(S), \mu_A(T))\) 被 L_match 直接优化。
- 第三项是真实数据在不同架构下的固有差异——这是问题本身的难度上界，任何方法都无法消除。

**v2 的改进：** 通过在相对结构层面而非绝对表示层面施加约束，CADM v2 以更松的约束换取了更少的梯度冲突——它不强迫 μ_B(S) ≈ μ_A(S)，而是强迫它们的方向结构一致，从而在 bound 的 tightness 和优化可行性之间取得了更好的权衡。

### 6.2 L_struct 与架构间 Fisher 信息对齐的联系（新增，可选理论深化）

**非正式论述：** 相对结构一致性有一个深层的信息几何解释。不同架构的嵌入函数 φ_θ 定义了数据流形上的不同坐标系。如果合成数据 S 在所有坐标系中保持一致的类间相对结构，那么 S 的分布位于这些坐标系的"交集中"——即位于数据流形上对架构选择不敏感的区域。这等价于要求不同架构在 S 附近具有对齐的 Fisher 信息矩阵，使得 S 对所有架构的归纳偏置都不敏感。

这一联系可作为论文的 Discussion 段落，定位未来工作的理论方向。

---

## 七、实验设计方案（修订版）

### 7.1 核心实验矩阵

**数据集：** CIFAR-10, CIFAR-100, TinyImageNet
**IPC：** {1, 10, 50}
**基础方法：** DM, IDM, M3D, DANCE, NCFM
**蒸馏架构池：** {ConvNet-3, ResNet-10, VGG-11, ViT-Tiny}
**评估架构（跨架构测试）：** ConvNet-3, ResNet-10, ResNet-18, DenseNet-121, VGG-11, MobileNetV2, ViT-Tiny

### 7.2 诊断实验（v2 新增，关键）

| 诊断指标 | 测量什么 | 为什么重要 |
|---------|---------|-----------|
| **梯度冲突角 cos(θ_conflict)** | ∇_S L_match 与 ∇_S L_struct 的方向一致性 | 验证 v2 修正是否真正缓解了梯度冲突 |
| **相对结构一致性 vs 绝对表示一致性** | 对比 v2（余弦）和 v1（L2）的优化轨迹 | 证明 v2 设计选择的必要性 |
| **类内特征方差** | 消融 L_diversity 前后的 per-class feature variance | 验证类内坍缩是否发生及 L_diversity 的有效性 |
| **架构对 EMA 分布** | 难度加权采样的实际采样分布 | 验证哪些架构对确实更难对齐 |
| **架构权重 α 的收敛轨迹** | CA-NCFM 的 w 如何随训练变化 | 验证 min-max 是否发现了有意义的架构偏好 |

### 7.3 消融实验（修订版）

| 消融维度 | v2 变体 |
|---------|--------|
| L_struct 形式 | {v1 L2绝对距离, v2 余弦结构, v2 余弦+中心化, v2 仅秩相关} |
| L_struct 权重 λ_struct | {0, 0.01, 0.05, 0.1, 0.5} |
| L_diversity 有无 | {无, 有} |
| 架构池组成 | {仅ConvNet变体, 仅ResNet变体, 混合(Conv+Res+VGG), 混合+ViT} |
| 架构对采样策略 | {全对, 随机, 难度加权} |
| CA-NCFM 的 T_inner | {1, 3, 5} |
| 特征空间 vs 参数空间插值 | {CA-NCFM-v2(特征空间), CA-NCFM-v1(参数空间, 仅同构池)} |

### 7.4 关键对比基线

| 类别 | 方法 | 与 CADM 的关系 |
|------|------|---------------|
| 跨架构 DD | **MetaDD** [Zhao et al., 2024] | CAM-based 特征分解 vs CADM 的相对结构一致性 |
| 跨架构 DD | **Model Pool** [Zhou et al., 2024] | 固定权重多模型聚合 vs CADM 的 min-max 对抗 |
| DM 增强 | **IID** [Deng et al., CVPR 2024] | 单架构协方差+中心化 vs CADM 的跨架构结构对齐 |
| 单架构 DM | DM, IDM, M3D, DANCE, NCFM | CADM 作为 wrapper 的增益 |
| 非 DM 路线 | SRe2L, MTT, DC | 跨范式泛化验证 |

---

## 八、预期贡献总结（修订版）

1. **CADM v2 框架：** 提出成对跨架构相对结构一致性损失（余弦方向对齐 + 中心化），解决 v1 中绝对表示对齐的语义矛盾
2. **CA-NCFM v2：** 提出特征空间（而非参数空间）架构插值的 min-max 框架，使异构架构池的对抗优化成为可能
3. **防坍缩双层机制：** 类间熵正则化 + 类内 diversity 正则化，系统性地防止分布坍缩
4. **梯度冲突诊断框架：** 引入 cos(θ_conflict) 作为在线优化健康指标
5. **全面验证：** 6 方法 × 3 数据集 × 3 IPC × 7 跨架构目标，与 MetaDD/Model Pool/IID 直接对比

---

## 九、潜在风险与应对（修订版）

| 风险 | 等级 | v2 应对策略 |
|------|------|-----------|
| 特征空间插值的混合表示可能不自然（不同架构的特征空间曲率不同） | 🟡 中 | 通过 projection head g_φ 将异构特征映射到统一空间；在消融中对比特征空间 vs 同构参数空间插值 |
| L_struct 与 L_match 仍存在残差梯度冲突 | 🟡 中 | 监控 cos(θ_conflict)；若持续 < -0.5 则切换为交替优化策略 |
| 架构池 K=4-6 导致开销从 1.5× 增至 2-3× | 🟢 低 | 仍远低于梯度匹配方案；K 个前向传播可并行 batch 化 |
| 难度加权采样可能导致训练早期过拟合到最难的对 | 🟢 低 | 使用 temperature 控制采样分布的尖锐度；训练初期使用均匀采样 warmup |
| Projection head g_φ 可能成为信息瓶颈 | 🟢 低 | g_φ 与 S 联合优化；消融不同 g_φ 容量（1层 vs 2层 vs 3层 MLP） |

---

## 十、v1 → v2 方法修改清单

| v1 组件 | v1 问题 | v2 修改 | 影响范围 |
|---------|--------|--------|---------|
| L_consist: ║μ_a - μ_b║² | 强制绝对表示相等，与真实数据行为矛盾 | L_struct: 1-cos(v_a, v_b)，中心化后余弦方向对齐 | §3.2 重写 |
| CA-NCFM: θ_mixed = Σα_k·θ_k | 异构架构参数维度不匹配 | h_mixed = Σα_k·h_k，特征空间插值 | §4.3-4.4 重写 |
| 熵正则化 H(μ(S)) | 仅防跨类坍缩 | 新增 L_diversity 防类内坍缩 | §3.2.3 新增 |
| 随机架构对采样 | 忽略难度差异 | 难度加权采样（基于 L_struct EMA） | §3.3 重写 |
| 三角不等式 "理论保证" | trivial，不构成理论贡献 | 降级为 motivational argument | §6.1 降级 |
| 无梯度冲突分析 | 未分析 L_consist 与 L_match 的冲突 | 引入 cos(θ_conflict) 监控+交替优化备选 | §3.5 新增 |
| 无 projection head | CNN/ViT 嵌入维度不匹配 | 共享 2层 MLP projection head g_φ | §5.1 新增 |
| L_base_DM + L_match_multi | 冗余损失项 | 统一为 L_match（覆盖池内所有架构） | §3.1 简化 |
| 计算开销 ~1.3-1.5× | 低估（基于不现实的假设） | 诚实估计 ~2-3×（K=4-6），并行 batch 优化 | §5.4 修正 |
