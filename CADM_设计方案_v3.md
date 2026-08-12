# CADM: Cross-Architecture Distribution Matching（v3 方法设计）

> v3 定位：**只做方法设计**。实验设计、诊断指标、消融矩阵留待后续单独文档。
> v3 相对 v2 的主线：把"对齐"从绝对空间搬到关系空间，把锚点从"S 自洽"换成"T 的结构"，
> 由此删掉 projection head、熵正则、diversity 正则、难度加权采样与整个 CA-NCFM min-max 模块。

---

## 〇、v3 设计原则（v2 → v3 的简化逻辑）

| v2 的复杂来源 | 问题本质 | v3 决策 |
|---|---|---|
| 共享 projection head g_φ | 为"维度统一"引入的可学习组件会吸收对齐梯度（shortcut），S 学不到东西 | **关系空间（Gram 矩阵）维度天然无关，head 整体删除**，embedder 纯黑箱 |
| L_entropy + L_diversity | "无锚点对齐"（只要求 R_a(S)≈R_b(S)）允许在错误位置自洽，被迫加补丁防坍缩 | **锚点改为真实数据的结构 G_m(T)**，坍缩解被目标排除，两个补丁删除 |
| L_entropy 本身 | 数学错误：最大化基于 ‖μ̃_c‖ 的熵只让类间模长均匀，不带来角度分散 | 随补丁一起删除 |
| CA-NCFM 特征混合 min-max | max over 单纯形的线性目标收敛到顶点（退化为选最难单架构）；异构空间凸组合无坐标系意义；~2-3× 开销 | **整体移除**，worst-case 叙事由 L_equiv 的 equivalence test 替代 |
| 难度加权采样 + EMA | 补偿"全对计算 vs 随机采样"的设计不一致 | 每步分层采样（每架构随机 1 个 ckpt），无需加权机制 |
| λ_struct/λ_ent/λ_div/λ_cross + τ + sample_temp | 超参数预算膨胀 | **只剩 λ_gram, λ_eq 两个** |

---

## 一、问题形式化与核心洞察

### 1.1 问题

传统分布匹配的优化目标：

\[
S^* = \arg\min_S \mathbb{E}_{\theta \sim P_\theta}\left[\left\|\mu_\theta(T) - \mu_\theta(S)\right\|^2\right]
\]

其中 θ ~ P_θ 仅是同一架构的不同随机初始化。单架构优化学到的 S 在该架构的嵌入几何中模仿真实数据，但不同架构的嵌入空间几何不同：

\[
D(\mu_{\theta_A}(S), \mu_{\theta_A}(T)) \approx 0 \quad\not\Rightarrow\quad D(\mu_{\theta_B}(S), \mu_{\theta_B}(T)) \approx 0
\]

### 1.2 核心洞察：普遍性 = 多视角约束的交集（涌现，而非强加）

v2 试图**显式**强迫 S 在不同架构下的表示互相对齐。v3 改变策略：

> 真实数据结构中存在一个架构无关的语义骨架（如"猫-狗相似度高于猫-车"），它是全部架构视角的交集。如果 S 被约束为在**每一个**架构视角内部都复现 T 的结构，那么 S 能携带的只能是这个交集——**普遍性作为约束的交集涌现，不需要任何跨架构的直接比较**。

由此得到 v3 的两个基本决策：

- **决策 1（换空间）：** 结构用类中心的余弦 Gram 矩阵 G ∈ ℝ^{C×C} 表示。G 与嵌入维度 d_m 无关、与全局原点无关、与特征尺度无关。因此 9 个 embedder 可以在**各自原生空间**内独立计算，不需要任何共享组件。
- **决策 2（换锚点）：** 对齐目标是 T 的结构 G_m(T)，不是其他架构下 S 的结构。坍缩解（所有类中心同方向）的 Gram 矩阵趋近秩一 ±1 矩阵，与 G_m(T) 系统性不同——**坍缩在目标层面被排除**，无需熵/diversity 正则。

### 1.3 与 v2 目标的对应关系

v2 的大目标 `多架构匹配 + 跨架构结构自洽` 在 v3 中变为：

\[
\boxed{S^* = \arg\min_S \Big[ \underbrace{\textstyle\sum_m D_{mean}(\mu_m(S), \mu_m(T))}_{\text{一阶矩：逐 embedder}} + \lambda_{gram}\underbrace{\textstyle\sum_m \|G_m(S) - G_m(T)\|_F^2}_{\text{二阶结构：逐 embedder}} + \lambda_{eq}\underbrace{\textstyle\sum_{a<b}\mathrm{relu}(D_{ab}(S) - (\sigma_a+\sigma_b))}_{\text{可选：显式跨架构等价}} \Big]}
\]

前两项均在每个 embedder 自己的空间内闭合；第三项是唯一的跨架构项，且 margin 自校准（§3.4）。

---

## 二、Embedder 池：3 架构 × 3 Checkpoint

### 2.1 池构成

架构选择覆盖差异尽可能大的归纳偏置（默认配置，可扩展）：

| 架构 | 归纳偏置 | 角色 |
|---|---|---|
| ConvNet-3 | 浅层纯卷积，局部性 | 轻量基线 |
| ResNet-18 | 残差连接，深层卷积 | 主流 CNN |
| ViT-Tiny | 全局自注意力 | 非卷积视角 |

每个架构取 **3 个 checkpoint**，共 9 个 embedder {f_m}，m = 1..9。所有 embedder **全程冻结**（参数不更新，但对输入 S 保留梯度通路，见 §5.2）。

### 2.2 Checkpoint 的选择

**默认：同一架构、3 个独立随机初始化（seed）训练到收敛的模型。** 理由：

- σ_a（§2.3）的语义是"该架构的结构估计在重采样下的噪声底"。独立 seed 给出近似 i.i.d. 的重采样波动，与 equivalence test 的解释自洽。
- 收敛模型给出稳定的结构目标 G_m(T)。

**备选（留作消融）：** 同一训练轨迹的 early / mid / late 快照。它编码训练动态多样性，但三个 ckpt 强相关，会低估 σ_a。

### 2.3 噪声底 σ_a：一次性预计算的自然尺度

对架构 a 的 3 个 checkpoint (i, j)，在真实数据 T 上计算结构估计的成对差异：

\[
\sigma_a = \frac{1}{3}\sum_{i<j} \left\| G_{a,i}(T) - G_{a,j}(T) \right\|_F, \qquad a \in \{1,2,3\}
\]

由于 embedder 冻结、T 固定，**σ_a 是常数，训练开始前算一次即可**。它的作用：给出"同一架构换 checkpoint 也会产生多大结构差异"的自然尺度——跨架构对齐的合理终点不是差异为零（v2 的过强假设），而是**差异落入同架构重采样噪声之内**（§3.4）。

---

## 三、损失函数设计（核心）

### 3.1 记号

- f_m：第 m 个 embedder（冻结），输出维度 d_m 各不相同（无所谓）。
- μ_m(S_c) = (1/|S_c|) Σ_{s∈S_c} f_m(s) ∈ ℝ^{d_m}：S 的类条件均值。
- 中心化类均值：ν_m,c = μ_m(S_c) − μ̄_m，其中 μ̄_m = (1/C) Σ_c μ_m(S_c)。
- 结构矩阵（余弦 Gram）：

\[
G_m(S)[c, c'] = \cos(\nu_{m,c},\ \nu_{m,c'}) = \frac{\nu_{m,c}^\top \nu_{m,c'}}{\|\nu_{m,c}\| \cdot \|\nu_{m,c'}\|} \in \mathbb{R}^{C \times C}
\]

- μ_m(T_c)、G_m(T)：真实数据侧对应量。**embedder 冻结 ⇒ 它们是常量，训练前一次性预计算**（大数据集可用全量统计或 EMA 批次估计）。

### 3.2 L_match：逐 embedder 一阶矩匹配

\[
L_{match} = \frac{1}{9}\sum_{m=1}^{9}\ \sum_{c=1}^{C} \frac{1}{d_m}\left\| \mu_m(S_c) - \mu_m(T_c) \right\|_2^2
\]

- 在**各自原生空间**内计算，不需要任何跨空间比较——这是"维度统一执念"可以放弃的第一处证据。
- 1/d_m 归一使不同维度 embedder 的贡献量级可比。
- 若挂接到特定基础方法（DM / IDM / NCFM），此项可整体替换为该方法的原生逐模型损失；L_gram 与 L_equiv 作为附加项与之正交。

### 3.3 L_gram：二阶结构蒸馏 ⭐ 核心项

\[
\boxed{L_{gram} = \frac{1}{9}\sum_{m=1}^{9} \left\| G_m(S) - G_m(T) \right\|_F^2}
\]

（Frobenius 范数可按 1/C² 归一以便跨数据集比较，常数因子可吸收进 λ_gram。）

**性质：**

1. **维度无关**：G_m ∈ ℝ^{C×C}，9 个 embedder 的 d_m 不同完全不影响定义与比较。projection head 失去存在理由。
2. **不变性**：对嵌入的任意全局平移（中心化消除）、任意正缩放（余弦消除）不变——不同架构的原点与尺度差异被构造性地排除，而非靠损失去硬拉。
3. **有锚 ⇒ 防坍缩**：若 S 类间坍缩（ν_m,c 全部同向），G_m(S) 退化为秩一 ±1 矩阵；若类内坍缩到单点，ν → 0，Gram 奇异。两种坍缩解都与 G_m(T)（真实数据有非平凡的类间区分度）系统性不匹配。因此 L_gram 的最小值不在坍缩处取得——v2 的 L_entropy 与 L_diversity 两项正则的职能被目标函数本身吸收，**删除**。
4. **一阶 + 二阶的统一视角**：L_match（均值差）与 L_gram（中心化二阶结构差）合并后，恰好对应逐 embedder 的**二阶多项式核 MMD**：

\[
\mathrm{MMD}^2_{k}(S, T; f_m), \qquad k(u, v) = \left(\langle u, v \rangle / d_m + 1\right)^2
\]

展开后的一阶项即均值匹配、二阶项即中心化 Gram 匹配（差权重与常数因子）。论文表述上可以把 §3.2 + §3.3 统一叙述为"**在每个 embedder 的原生表示上做多项式核 MMD**"，一项原则覆盖两项损失。

### 3.4 L_equiv：自校准的显式跨架构等价（可选第二创新点）

L_match + L_gram 中，跨架构普遍性是**涌现**的。如需一个**显式**的跨架构项（回应"你哪一步做了跨架构对齐"的质疑，也作为消融中检验涌现 vs 显式的开关），加入：

\[
\boxed{L_{equiv} = \frac{1}{|\mathcal{P}|}\sum_{(a,i),\,(b,j) \in \mathcal{P}} \mathrm{relu}\Big( \left\| G_{a,i}(S) - G_{b,j}(S) \right\|_F - (\sigma_a + \sigma_b) \Big)}
\]

其中 P 为跨架构 embedder 对集合，σ_a 由 §2.3 预计算。

**设计要点：**

- **hinge 而非 MSE**：目标不是"差异为零"（v2 的过强约束，必然与 L_match 结构性冲突），而是"差异不超过同架构重采样噪声"——即**跨架构结构差异与同架构 checkpoint 噪声统计上不可区分**（equivalence test 的形式化）。达到 margin 后梯度为零，自动让位于 L_match/L_gram，**构造性地消除了 v2 §3.5 的梯度冲突问题**。
- **零超参 margin**：σ_a + σ_b 由真实数据和冻结 embedder 决定，无需手调，无需 EMA 难度加权。
- 该项同样维度无关（比较的是 C×C 矩阵），依旧不需要 projection head。

### 3.5 总损失与超参数预算

\[
L_{total} = L_{match} + \lambda_{gram} \cdot L_{gram} + \lambda_{eq} \cdot L_{equiv}
\]

| | v2 | v3 |
|---|---|---|
| 损失项 | 5（match/struct/entropy/diversity/cross_eval） | 3（其中 1 项可选） |
| 损失权重 | 4 个 λ | **2 个 λ（λ_eq 可置 0）** |
| 其他超参 | τ、sample_temp、ema_beta、T_inner、η_w、I_cross | 无 |
| 可学习辅助组件 | 共享 proj head、混合权重 w、频率网络 ψ | **无** |

默认起始值：λ_gram = 1.0，λ_eq = 0.1（最终取值留待实验阶段）。

### 3.6 梯度健康诊断（监控，不是机制）

保留 v2 唯一有价值的机制性设计，但降级为纯诊断：每 I_diag 步记录

\[
\cos\theta = \frac{\langle \nabla_S L_{match},\ \nabla_S (\lambda_{gram} L_{gram}) \rangle}{\|\nabla_S L_{match}\| \cdot \|\nabla_S (\lambda_{gram} L_{gram})\|}
\]

预期 v3 中 cosθ 显著高于 v2（锚定结构匹配与均值匹配同向成分大）。若持续 < −0.5，说明 λ_gram 过大或池内某架构的目标结构估计异常，作为调参信号。不参与损失。

---

## 四、训练算法

```
算法: CADM v3

输入:  真实数据 T, 合成数据 S (从真实样本初始化),
       冻结 embedder 池 {f_m} = 3 架构 × 3 ckpt,
       λ_gram, λ_eq, 学习率 η_S, 迭代数 T_outer

──── 一次性预计算（embedder 冻结 ⇒ 以下全部为常量）────
1.  for m = 1..9:  μ_m(T_c) ∀c,  G_m(T)
2.  for a = 1..3:  σ_a = mean_{i<j} ‖G_{a,i}(T) − G_{a,j}(T)‖_F

──── 训练循环 ────
3.  for t = 1..T_outer:
4.      // 分层采样：每个架构随机抽 1 个 ckpt → 3 个 embedder
5.      M_t = {f_{1,i}, f_{2,j}, f_{3,k}},  i,j,k ~ Uniform{1,2,3}
6.      // 前向 S（梯度只流入 S，不流入 embedder 参数）
7.      for m ∈ M_t:
8.          计算 μ_m(S_c), 中心化得 ν_m,c, 构造 G_m(S)
9.      // 三项损失
10.     L_match = (1/3) Σ_{m∈M_t} Σ_c ‖μ_m(S_c) − μ_m(T_c)‖² / d_m
11.     L_gram  = (1/3) Σ_{m∈M_t} ‖G_m(S) − G_m(T)‖_F²
12.     L_equiv = mean_{a≠b} relu( ‖G_a(S) − G_b(S)‖_F − (σ_a + σ_b) )
13.     L = L_match + λ_gram·L_gram + λ_eq·L_equiv
14.     S ← S − η_S · ∇_S L
15.     (每 I_diag 步) 记录 cosθ = cos(∇L_match, ∇λ_gram·L_gram)   // 诊断
16. return S
```

**采样策略说明：** 每步 3 个 embedder（每架构一个），保证任何时刻 L_equiv 的 3 个跨架构对都可计算；步间 ckpt 轮换使 9 个视角在期望意义下均等覆盖。Gram 项 O(C²) 几乎免费，成本全在前向。

**每步开销：** 仅 S（IPC×C 张图）的 3 次前向 + 1 次反传；T 侧统计全部预计算。相对单架构 DM ≈ 3×S-forward，总量级 ~1.3–1.5×（v2 为 2–3×）。

---

## 五、实现要点

### 5.1 接口骨架

```python
class CADM:
    """跨架构分布匹配 v3：无 projection head、无辅助可学习组件。"""

    def __init__(self, arch_pool, num_classes, lambda_gram=1.0, lambda_eq=0.1):
        # arch_pool: List[List[nn.Module]]，外层 3 个架构，内层各 3 个 ckpt
        self.arch_pool = arch_pool
        self.C = num_classes
        self.lambda_gram = lambda_gram
        self.lambda_eq = lambda_eq
        # 冻结全部 embedder 参数（★ 但对输入 S 的梯度必须保留，见 §5.2）
        for arch in arch_pool:
            for f in arch:
                f.eval()
                for p in f.parameters():
                    p.requires_grad_(False)

    @torch.no_grad()
    def precompute(self, T):
        """一次性预计算真实数据侧常量目标与噪声底。"""
        self.mu_T, self.G_T = [], []     # 每个 embedder: [C, d_m], [C, C]
        for arch in self.arch_pool:
            Gs = []
            for f in arch:
                mu = class_means(f(T.images), T.labels, self.C)   # [C, d_m]
                G = cosine_gram(center(mu))                        # [C, C]
                self.mu_T.append(mu); Gs.append(G)
            self.G_T.append(Gs)
        # σ_a：同架构 3 个 ckpt 的成对结构距离均值（常数）
        self.sigma = [
            torch.stack([(Gs[i] - Gs[j]).norm(p='fro')
                         for i, j in combinations(range(3), 2)]).mean()
            for Gs in self.G_T
        ]

    def compute_loss(self, S_images, S_labels):
        feats, Gs, G_targets = [], [], []
        for a, arch in enumerate(self.arch_pool):
            i = random.randrange(3)                    # 分层采样：每架构 1 个 ckpt
            f = arch[i]
            h = f(S_images)                            # ★ 梯度流入 S，不流入 f 的参数
            mu = class_means(h, S_labels, self.C)
            feats.append((mu, self.mu_T[3*a + i], h.size(-1)))
            Gs.append(cosine_gram(center(mu)))
            G_targets.append(self.G_T[a][i])           # 采样到的 ckpt 对应的目标结构

        l_match = torch.stack([
            (mu - mu_T).pow(2).sum(-1).mean() / d for mu, mu_T, d in feats
        ]).mean()
        l_gram = torch.stack([
            (G_s - G_t).pow(2).mean()                  # mean 已含 1/C² 缩放
            for G_s, G_t in zip(Gs, G_targets)
        ]).mean()
        l_equiv = torch.stack([
            F.relu((Gs[a] - Gs[b]).norm(p='fro') - (self.sigma[a] + self.sigma[b]))
            for a, b in combinations(range(3), 2)
        ]).mean()

        return l_match + self.lambda_gram * l_gram + self.lambda_eq * l_equiv
```

（`class_means` / `center` / `cosine_gram` 为常规辅助函数；`cosine_gram` 内部做中心化 + L2 归一 + 外积，含 eps 保护。）

### 5.2 梯度流纪律（v2 致命 bug 的修正）

v2 在 CA 模式下用 `torch.no_grad()` 包裹特征提取，**同时切断了损失对 S 的梯度，min 步整体失效**。v3 的纪律是：

- embedder **参数**：`requires_grad_(False)`——不更新、不占优化器状态；
- embedder **输入（即 S）**：正常保留 autograd 通路——∇_S L 必须能穿过冻结网络回传到像素。

"不回传进 θ" 与 "不回传进 S" 是两回事，实现时用参数冻结而非 no_grad。

### 5.3 常量目标的预计算

embedder 冻结 ⇒ μ_m(T_c)、G_m(T)、σ_a 全部是与训练无关的常量：

- 小数据集（CIFAR-10/100）：用全量 T 算一次，最准；
- 大数据集：用充分大的固定子集，或用前若干步的批次 EMA 估计后冻结。

这使得训练期每步只需前向 S 本身——v3 比"每步重新前向 T 批次"的 v2 再省一半前向。

---

## 六、设计性质总结

**L_gram/L_equiv 的不变量表：**

| 变换 | 影响 | 机制 |
|---|---|---|
| 嵌入全局平移 | 无 | 中心化 |
| 嵌入正缩放 | 无 | 余弦归一 |
| 嵌入维度不同 | 无 | Gram 是 C×C，与 d_m 解耦 |
| 架构归纳偏置差异 | 被 margin σ_a+σ_b 吸收 | equivalence hinge |
| 类间坍缩 / 类内坍缩 | 被目标结构 G_m(T) 排除 | 有锚对齐 |

**v2 → v3 修改清单：**

| v2 组件 | v3 处置 |
|---|---|
| L_match（多架构逐架构匹配） | 保留，加 1/d_m 归一，目标改为预计算常量 |
| L_struct（中心化余弦方向对齐，无锚） | 重写为 L_gram（有锚 Gram 结构蒸馏） |
| L_entropy | 删除（功能被锚点吸收；且原定义数学上不成立） |
| L_diversity | 删除（同上） |
| 难度加权采样 + EMA | 删除，改为每架构每步随机 1 ckpt 的分层采样 |
| 共享 projection head | 删除（Gram 维度无关） |
| CA-NCFM（特征混合 min-max、w、ψ） | 整体移除 |
| L_cross_eval（held-out 进损失） | 移除（评估泄漏）；跨架构评估只出现在评测阶段 |
| 梯度冲突 cosθ | 保留为纯诊断 |
| —（新增） | σ_a 噪声底预计算 + L_equiv 自校准 hinge |
| 理论包装 | 三角不等式 motivation → **逐 embedder 多项式核 MMD + equivalence test** 双视角 |

**待后续文档：** 实验矩阵、诊断实验、消融、baseline 对比、λ 灵敏度。
