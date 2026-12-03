# 第二次指导会议后：方法实现、原理核查与代码审查说明

> 状态：代码与配置准备阶段。本文只陈述已经落到当前仓库中的实现和可验证事实，**不填写尚未运行的实验结果**。正式 GPU 结果必须按 `42/43/44` 三个完整 pipeline seed 汇总。

## 1. 本轮工作的边界

本轮目标不是立刻跑完所有长实验，而是把老师提出的每个问题落实成可审查、可单测、可直接部署到 GPU 的实现，并把不同实验口径隔离清楚。当前主线仍为：

\[
L_{total}=L_{DM}+\lambda_{task}L_{task}.
\]

其中 Qwen 项在论文和汇报中统一称为 **Task-Specific Loss（任务特定损失）**。为了兼容已经产生的配置、日志和缓存，代码字段仍保留 `qwen_oracle` / `l_qwen_oracle`；它们是工程兼容名，不代表论文中继续把该项称为“Oracle Loss”。

必须始终区分以下三类实验：

1. `dm`：官方 DM 基线复现；
2. `dm_qwen_vl_oracle_centroid`：DM 加 Qwen Task-Specific Loss，是使用测试集类别质心的 oracle 消融；
3. `rded` / `dm_rded`：RDED 原版筛选，或只用 RDED 替换 DM 初始化。

测试集 Qwen 质心使用了测试图像，因此第 2 类是研究机制的 oracle 对照，不是无测试信息的标准数据集蒸馏方法。论文表格和结论中必须显式标注这一点。

## 2. 老师问题与代码落点总览

| 会议任务 | 当前实现 | 主要文件 |
| --- | --- | --- |
| T1 近质心/Herding 初始化 | 在 Qwen 归一化空间中，把全部训练图按到本类测试质心的距离排序，确定性取最近样本 | `method/qwen_experiment_utils.py`、`method/dm_qwen_vl_oracle_centroid.py` |
| T2 取消人为 32→64 放大，改 2×2 同类拼图 | 40 张可学习 32×32 图按官方 RDED 位置优先顺序组成 10 张 64×64 图；无 crop/resize/pad | 同上；`model/qwen_vl_embedder.py` |
| T3 RDED 基线和 DM+RDED | 严格 observer 加载、官方筛选流程、统一评测；另有独立原论文训练协议 | `model/rded_observer.py`、`method/rded.py`、`scripts/evaluate_rded_official.py` |
| T4 DM 整体均值、训练集聚类 | `dm_global_mean`；DM 加训练集 K-means/greedy NP 配置 | `method/distribution_matching.py`、`config/np_kmeans_greedy.yaml` |
| T5 Task-Specific Loss 与模型尺寸 | 文档术语统一；官方 Qwen3-VL-Embedding 8B/2B 两种合法尺寸 | Qwen 方法配置与 `config/experiments/qwen_second_meeting/` |
| T6 动量排查 | 官方 0.5；消融 0、0.5、0.9；损失曲线与数值稳定门禁 | DM/Qwen 配置、`scripts/validate_loss_stability.py` |
| U1 Qwen 尺寸、patch、RoPE、mask | 本文第 4 节 | `model/qwen_vl_embedder.py` |
| U2 增强清单和可微性 | 本文第 5 节 | `utils/diffaugment.py` |
| V1/V2 曲线和余弦图 | 训练/测试 loss，质心热力图与折线图 | `scripts/plot_eval_curves.py`、`scripts/plot_qwen_diagnostics.py` |
| FFCV 提速评估 | 不进入当前 CIFAR/Qwen 可微热路径，保留为大规模静态数据可选项 | 本文第 11 节 |

## 3. 官方 DM：什么保持不变，为什么每类抽 256 张

### 3.1 当前标准 DM 的逐步流程

每个蒸馏 step：

1. 新建一个随机初始化的 frozen `ConvNet3IN`；
2. 对每个类别从真实训练集**随机无放回抽取 256 张**；
3. 取该类全部 IPC 张合成图；
4. 对真实/合成图使用同一随机种子的 Siamese DiffAugment；
5. 在随机网络 embedding 空间分别计算真实均值和合成均值；
6. 计算该类均值的平方距离；
7. 十类损失求和；
8. 只更新合成图，随后投影回 CIFAR 合法归一化像素区间。

因此“256 张”不是从测试集预先固定抽 256 张，也不是把 250/256 张单独划成一个测试集；它是官方 DM 每个 step、每个类别重新采样的 `batch_real=256` Monte-Carlo 均值估计。完整训练集均值的计算成本更高，而且会改变官方基线。官方实现的默认参数可直接核查：[DatasetCondensation `main_DM.py`](https://github.com/VICO-UoE/DatasetCondensation/blob/master/main_DM.py)。

当前标准配置锁定：

| 项目 | 值 |
| --- | --- |
| iterations | 20000 |
| batch_real_per_class | 256 |
| image_lr | 1.0 |
| image SGD momentum | 0.5 |
| random network | ConvNet3IN |
| DM class reduction | sum |
| DiffAugment | official Siamese |
| strategy | color_crop_cutout_flip_scale_rotate |

### 3.2 为什么不删除 momentum=0.5

老师的质疑值得做消融，但 `momentum=0.5` 不是本项目擅自添加的参数；官方 DM 代码明确使用：

```python
optimizer_img = torch.optim.SGD([image_syn], lr=args.lr_img, momentum=0.5)
```

所以正式 DM baseline 必须保留 0.5，否则就不再是官方 DM。正确处理方式是：

- 0.5：标准基线；
- 0.0：回答“完全无动量是否更稳定/更好”；
- 0.9：高动量对照；
- 三者分别跑完整 seed 42/43/44；
- 同时画蒸馏 loss 与下游训练/测试 loss，不能用单个 seed 的偶然结果下结论。

## 4. Qwen 输入尺寸、patch、RoPE 和 attention mask

### 4.1 32×32 是否可以直接送入

可以把 32×32 作为输入交给官方 processor，但它不会以 32×32 原样进入视觉塔。Qwen3-VL 的 smart-resize 将边长对齐到 `IMAGE_FACTOR=32`，并受像素下限/上限约束。官方 Qwen3-VL-Embedding 实现给出：

- `IMAGE_BASE_FACTOR=16`；
- `IMAGE_FACTOR=32`；
- `MIN_PIXELS=4×32×32=4096`；
- `MAX_PIXELS=1800×32×32`。

来源：[Qwen3-VL-Embedding 官方仓库](https://github.com/QwenLM/Qwen3-VL-Embedding)、[官方模型实现](https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py)。

32×32 只有 1024 像素，小于 4096，因此 processor 会把它调整到至少 64×64。结论不是“完全不用放大”，而是：

- **单张 32×32 路径**：模型预处理必然需要 32→64；手工提前做一次同样放大只是重复控制步骤，不能创造细节；
- **2×2 拼图路径**：四张完整 32×32 图自然构成 64×64，已经满足最小像素约束，不再发生空间插值。

当前 adapter 先让官方 processor 生成 `image_grid_thw` 和目标画布元数据，再用前向与 PIL 一致、反向用 STE 的 tensor 路径生成 patch。若输入已经是 64×64，则只保留真实 PIL 的 uint8 边界，直接跳过 64→64 bicubic 调用。

### 4.2 64×64 会产生多少视觉 patch/token

Qwen3-VL 的视觉 patch size 为 16，spatial merge size 为 2。64×64 首先形成 4×4 的空间 patch 网格，再以 2×2 patch 合并，因此得到 2×2 的合并后空间 token 网格，即 4 个视觉 token（另有模型内部的时间 patch 组织）。

这说明拼图的收益不是“让 token 数无限增加”，而是在相同最小画布和 token 网格下，让每个区域来自真实 32×32 图，而不是一张图的插值放大纹理。

### 4.3 RoPE 与 attention mask 在这里做什么

Qwen3-VL 使用多模态旋转位置编码，把视觉 token 的时间、高度、宽度坐标注入 attention。`image_grid_thw` 决定视觉网格坐标；spatial merge 后的视觉 token 与文本模板 token 一同进入多模态序列。attention mask 屏蔽 padding，embedding adapter 取每个样本最后一个非 padding token 的 hidden state，再做 L2 归一化。

2B 官方配置的文本/视觉输出维度为 2048，8B embedding 输出维度为 4096。2B 配置同时声明 patch size 16、spatial merge 2 和 interleaved MRoPE。来源：[Qwen3-VL-Embedding-2B 配置](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/main/config.json)、[Qwen3-VL 官方仓库](https://github.com/QwenLM/Qwen3-VL)。

## 5. 官方 DM 增强清单与“可微”到底是什么意思

当前 `DiffAugmentParams.aug_mode='S'`：每次从策略中随机选一个增强 family；真实图与合成图用同一 seed 和同一增强参数。其实现与官方 DatasetCondensation 路径一致。

| family | 当前算子 | 对合成像素的梯度 | 不连续部分 |
| --- | --- | --- | --- |
| color | brightness/saturation/contrast | 有；加减乘和均值运算 | 随机系数本身不优化 |
| crop | pad 后整数 gather | 被选像素有梯度 | crop 位移为整数，对位移坐标不可微 |
| cutout | 乘 0/1 mask | 未遮挡区有梯度，遮挡区梯度为 0 | mask 位置离散 |
| flip | `where` + 水平排列 | 有，是像素置换 | 翻转开关离散 |
| scale | `affine_grid` + `grid_sample` | 有，双线性采样对像素可微 | 随机尺度不优化 |
| rotate | `affine_grid` + `grid_sample` | 有，双线性采样对像素可微 | 随机角度不优化 |

因此笼统地说“crop 不可微，所以不能用于数据集蒸馏”不准确。crop 的**离散坐标**不可微，但在固定抽样坐标下，输出仍对被选择的合成像素可求梯度；数据集蒸馏更新的是像素，不是随机 crop 坐标。官方 DiffAugment 的 tensor 算子可参照：[MIT-HAN DiffAugment](https://github.com/mit-han-lab/data-efficient-gans/blob/master/DiffAugment-stylegan2-pytorch/DiffAugment_pytorch.py)。

## 6. Task-Specific Loss 的精确定义

以类别 `c` 为例。对每张 Qwen 输入得到 embedding：

\[
e_i=\frac{f_Q(x_i)}{\|f_Q(x_i)\|_2}.
\]

类别质心使用“先逐图归一化、再求均值、再归一化”：

\[
\mu_c=\frac{\frac{1}{n_c}\sum_i e_i}
{\left\|\frac{1}{n_c}\sum_i e_i\right\|_2}.
\]

测试集目标质心 `μ_test,c` 预先缓存；合成质心每个蒸馏 step 重算。每类损失是 4096 维（8B）或 2048 维（2B）上的 MSE：

\[
L_{task,c}=\frac{1}{D}\sum_{d=1}^{D}
(\mu^{syn}_{c,d}-\mu^{test}_{c,d})^2.
\]

十个类别**求和**：

\[
L_{task}=\sum_{c=1}^{10}L_{task,c},\qquad
L_{total}=L_{DM}+\lambda_{task}L_{task}.
\]

这正是“特征维度做 MSE，类别做求和”的实现。不是先把十类再平均，也不是把所有图混成一个全局质心。

显存控制上，每类 Qwen 图单独前向并立即用 `autograd.grad` 取对合成图的梯度，释放该类 8B 图后再处理下一类；最后与 DM 梯度线性相加。它与一次性构造 `L_DM + λL_task` 后反向在数学上等价，但不会同时保留十个 Qwen 大图。

### 6.1 质心 MSE 与 cosine 的关系

两个质心均为单位向量时：

\[
\text{MSE}(a,b)=\frac{2-2\cos(a,b)}{D},
\quad
\cos(a,b)=1-\frac{D}{2}\text{MSE}(a,b).
\]

诊断代码用此公式从每类 MSE 恢复 cosine，并因浮点误差钳制到 `[-1,1]`。图中必须把纵轴固定在 `[-1,1]`，避免只展示 0.999 附近的截断视图造成误判。

## 7. T1：近质心（Herding-style）初始化

当前算法是“按类中心距离排序的确定性近邻初始化”，不是经典 herding 的迭代残差版本。为避免术语误导，报告中建议写“nearest-to-centroid / Herding-style initialization”。

对每一类：

1. 缓存该类测试集 Qwen 单位质心；
2. 计算该类全部真实训练图的单位 Qwen embedding；
3. 计算到测试质心的 squared Euclidean distance；
4. 稳定排序，距离相同按训练集原索引顺序；
5. IPC10 取最近 10 张；
6. 若实验规定“10 张一轮、IPC20 重复”，则 `cycle_size=10`，第二轮确定性重复同一组，不切换成随机样本。

单位向量的 squared Euclidean 与 cosine distance 单调等价。缓存同时校验：模型 ID/revision、adapter SHA、数据 fingerprint、类别完整排列、标签不跨类、embedding 维度和归一化方式；任何不匹配直接报错。

## 8. T2：RDED 式同类 2×2 拼图

### 8.1 精确布局

每类先选择 40 张 32×32 可学习源图，组成 10 张 64×64 Qwen 输入。布局使用官方 RDED 的 position-major 顺序：若排序为 `0..39`，第 `i` 张 mosaic 包含：

```text
top-left     = i
top-right    = i + 10
bottom-left  = i + 20
bottom-right = i + 30
```

映射仅由 `reshape/permute/reshape` 完成，无插值、裁剪、padding，梯度从 64×64 每个象限原样回到对应 32×32 源图。

### 8.2 IPC 口径

该实验的真实合成预算是每类 40 张 32×32 可学习图，因此：

- DM 分支看到 IPC40；
- 下游统一评测也训练在 IPC40；
- Qwen 分支看到每类 10 张 64×64 mosaic；
- 结果必须标为 **source IPC40 / Qwen mosaics 10**，绝不能因 Qwen 输入数为 10 而报告成 IPC10。

### 8.3 为什么需要独立测试质心缓存

单图 embedding 后求均值与“先拼四图再 embedding”不等价，因为视觉塔是非线性的。mosaic 实验必须用同一种 2×2 布局重新构造测试集 Qwen 输入并缓存目标质心，不能复用 single-image cache。

## 9. T3：RDED 原版与 DM+RDED

### 9.1 官方 RDED 合成流程

`rded` 对每类：

1. 无放回抽取 `mipc=300` 个真实候选；
2. 每个候选做 5 次 square `RandomResizedCrop`；
3. 用官方 `ConvNet depth=3, width=128, BN, ReLU, AvgPool` observer 计算目标类交叉熵；
4. 每个候选只保留最低 CE crop；
5. 按 CE 升序选 `IPC × factor²` 个 patch；
6. 用官方 position-major 顺序拼图；
7. 复现官方 `astype(uint8) -> JPEG -> ImageFolder` 边界，将解码后像素
   作为 canonical artifact。

CIFAR-10 官方脚本的 `factor=1`，所以选出的仍是 10 张 32×32 图；老师提出的 Qwen 2×2 完整图拼接是另一个 `factor=2` 设计，不能把两者写成同一实验。

observer 只接受配置明确声明的 state key，`strict=True` 加载；缺文件、键不对、结构不匹配均直接失败。产物元数据记录 checkpoint 路径和 SHA-256，不允许随机 observer 兜底。

官方仓库与实现依据：[RDED](https://github.com/LINs-lab/RDED)。

### 9.2 两套评测口径

必须同时保留、分表报告：

| 口径 | 入口 | 用途 |
| --- | --- | --- |
| CADM 统一评测 | `scripts/evaluate_synthetic.py` | 与 DM/CAPM 在相同 ConvNet3IN、SGD、1000 epoch 协议下公平比较 |
| RDED 论文协议 | `scripts/evaluate_rded_official.py` | 复现 RDED 自己报告数字的训练定义 |

canonical RDED artifact 在合成阶段只经过一次官方 JPEG 保存/读取边界；统一评测和 DM+RDED 初始化使用同一份解码后像素，论文评测器不再二次 JPEG 压缩。RDED 论文训练协议另包括 ImageNet mean/std、ShufflePatches、RandomResizedCrop、水平翻转、teacher CutMix 软标签、temperature=20、KL batchmean、AdamW（矩阵 weight decay，bias/1D 不 decay）、300 epoch 和官方 cosine lambda schedule。两套数字不能放在同一列直接比较。

### 9.3 DM+RDED

`dm_rded` 只替换初始化：先得到严格 RDED 选择结果，再进入与 `dm` 完全相同的 20000-step 随机网络、真实采样、DiffAugment、SGD、clamp 流程。observer 构建/加载消耗的全局 RNG 会被保存和恢复，避免无关地改变后续 DM 随机网络序列。

## 10. T4：DM 整体平均与训练集聚类

### 10.1 `dm_global_mean`

它仍为每类抽相同数量真实图，保证 class-balanced；区别只是把十类真实图拼起来、十类合成图拼起来，计算一个全局特征均值误差。这样允许不同类别方向的误差相互抵消，所以它是机制消融，不是官方 DM 替代品。

### 10.2 DM + train-only K-means prototypes

`config/np_kmeans_greedy.yaml` 只从真实**训练集**预计算 teacher-pool 特征及 K-means prototypes，不读取测试图像或测试标签。每个 step 在抽到的 frozen teacher view 中，用 greedy prototype matching 约束合成图，并用 `ema_tanh` 平衡相对 DM 的量级。正式 λ 仍为 5、1、0.2。

缓存签名包含数据集、IPC、seed、归一化、teacher checkpoint 元数据；不匹配直接失败。它回答“训练集内部多中心是否比单类均值更有用”，与测试质心 Qwen oracle 是两种信息边界完全不同的实验。

## 11. FFCV 是否应该接入

FFCV 的优势是把静态数据离线写入 `.beton`，用编译/并行 decoder 和 pipeline 提高磁盘数据吞吐。参考：[libffcv/ffcv](https://github.com/libffcv/ffcv)。

当前 CIFAR/Qwen 热路径不接入，原因是：

1. CIFAR 原始 uint8 数组已在内存中；`extract_all_images` 已向量化转换，不存在大量 JPEG 磁盘解码瓶颈；
2. Qwen Task-Specific Loss 的输入是每 step 更新的 `nn.Parameter` 合成图，必须保持从 Qwen patch tensor 回到合成像素的 autograd；离线 `.beton` decoder 不能替代这条动态可微路径；
3. 预计算测试质心/训练排序只执行一次，并已缓存，FFCV 的工程复杂度很难摊销；
4. 引入另一套 resize/颜色/量化实现会增加与官方 Qwen processor 前向不一致的风险。

FFCV 可在 TinyImageNet/ImageNet 等静态、磁盘受限的真实数据扫描中作为后续可选优化，但必须先用 profiler 证明 DataLoader/decoder 是瓶颈，并做逐像素/标签顺序一致性测试。

## 12. 可视化与稳定性门禁

### 12.1 蒸馏 loss

每个 distiller 的 `history.json` 保存每 step loss；Qwen 方法额外保存：

- total loss；
- DM loss；
- raw Task-Specific Loss；
- DM 梯度范数、Task-Specific 梯度范数；
- `|λ|·||g_task|| / ||g_DM||`；
- 两分支梯度 cosine；
- 每类质心 MSE 与 cosine。

数值门禁：

```bash
.venv/bin/python scripts/validate_loss_stability.py \
  --history results/.../history.json \
  --out logs/.../loss_stability.json
```

它只判断 NaN/Inf、负平方损失、绝对爆炸和 peak/head 比率；它不把“loss 下降”等同于下游精度提升。

### 12.2 下游训练/测试曲线

统一 evaluator 现在把每 epoch train loss/top1 和每 `test_interval` epoch test loss/top1 写进 eval JSON 的 `curves`：

```bash
.venv/bin/python scripts/plot_eval_curves.py \
  --eval-json logs/..._eval.json \
  --arch ConvNet3IN \
  --output logs/..._curve.png
```

### 12.3 Qwen cosine 图

```bash
.venv/bin/python scripts/plot_qwen_diagnostics.py \
  --history results/.../history.json \
  --diagnostics results/.../diagnostics.json \
  --output-dir logs/.../qwen
```

输出 total/DM/task loss 图、类别×step cosine 热力图、cosine mean/min/max 与两分支梯度 cosine 折线；所有 cosine 图范围固定 `[-1,1]`。

## 13. 模型版本选择

当前只加入官方 `Qwen3-VL-Embedding-8B` 与 `Qwen3-VL-Embedding-2B`：二者有明确的 multimodal embedding 模型、processor、pooling 契约和输出维度，属于可解释的 model-size ablation。

没有把普通的 Qwen2.5-VL 或 Qwen3.5 生成模型直接当 embedding 模型。它们没有与当前官方 embedding 系列等价的 pooling/训练目标；任意抽一个 hidden state 会同时改变模型、表征目标和 pooling，无法把结果归因于“版本更强”。若未来官方发布对应 VL-Embedding checkpoint，再按同样的 provenance/cache contract 接入。

## 14. 不可违反的报告规则

1. 只汇报真实 artifact 和真实 JSON，不补写预测结果；
2. 每个配置跑 seed 42/43/44 三条完整 pipeline；
3. 每个 seed 只取 `accs.ConvNet3IN` 一个标量；
4. 汇报 `mean ± sample std`，不是同一合成集多次评测的方差；
5. Qwen mosaic 写 source IPC40；
6. 测试质心 Qwen 写 oracle/test-informed；
7. RDED 统一评测和 RDED 论文协议分栏；
8. 任何 cache/checkpoint 缺失直接失败，不用随机替代；
9. 所有正式任务放 tmux，NVTX/profiler 标记不得拆除。

## 15. 仍需在目标 GPU 上验证的唯一硬门禁

本机单测可以证明配置合并、缓存签名、布局、梯度、RDED/DM 控制流和评测统计；但不能
替代真实 Qwen 权重的 CUDA 前向。正式挂长任务前，分别对 8B-single、8B-mosaic64、
2B-single 运行 `scripts/run_qwen_experiment_preflight.sh`。它比较官方 processor 与
可微 adapter、验证非零有限输入梯度，并完成 10-step 真实反向。具体 tmux 命令见
`docs/SECOND_MEETING_EXPERIMENT_MATRIX.md`。这一步需要老师/公司 GPU，未通过时不得开始
20,000-step 正式实验。

## 16. 当前验证证据与未完成边界

截至 2026-12-03，本地 CPU 全量回归为 `195 passed, 17 skipped, 3 warnings`。
本轮新增用例覆盖：近质心排序与循环规则、RDED position-major 布局、
torchvision 官方 RandomResizedCrop 随机流、JPEG 边界、observer strict load/SHA、
RDED 论文训练 CPU smoke、Qwen 类别求和损失、single/mosaic cache 隔离、
同尺寸无冗余 resize 且保留梯度、三 seed sample std、可视化、数值稳定门禁和
旧 artifact 严格续跑验收。

另已完成：

- 全部第二次会议 experiment patch 经严格 YAML 合并加载；
- `run_second_meeting_matrix.sh` 与 `run_qwen_experiment_preflight.sh` 通过 Bash 语法检查；
- 新 Python 入口通过 `py_compile` 与 `--help` 导入检查；
- 本文、实验手册和根 README 的本地相对链接均可解析。

`17 skipped` 是需要 CUDA/真实 Qwen 资产的条件用例，不能用 CPU mock 宣称通过。
因此代码层面的剩余门禁只是第 15 节列出的真实 GPU preflight；它不是正式
实验，但在老师公司算力上启动长队列前必须完成。
