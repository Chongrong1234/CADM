# DM + Qwen3-VL Oracle 实验冻结说明

更新日期：2026-11-18。本文档是正式实验前的实现契约，不是实验结果。

## 1. 实验定位

方法名称为 **DM + Qwen3-VL test-centroid Oracle**，必须在论文和表格中标注
**Oracle / transductive**。它在蒸馏时使用 CIFAR-10 真实测试集的类标签与类质心，
不是可与非转导 DM 并列声称的标准 baseline。

## 2. 官方 DM 契约

依据 `DM.pdf` 的公式 (6)、Algorithm 1 和附录实验设置，本仓库的 DM 分支冻结为：

| 项目 | 实现契约 |
| --- | --- |
| 网络 | 每步重新随机初始化 frozen `ConvNet3IN`；3 个 Conv-IN-ReLU-AvgPool block，width=128 |
| 真实数据 | 每类无放回采样 256 张 |
| 合成数据 | 每类使用该类全部 IPC=10 图像 |
| 增强 | 每类真实/合成图像共享同一个官方 Siamese DiffAugment 随机参数 |
| 损失 | 每类特征均值差的平方 L2 和，再对类别求和；不除以类别数 |
| 前向 | 按 Algorithm 1 逐类做真实/合成前向，不用跨类合并 batch 替代 |
| 优化 | SGD，image LR=1.0，momentum=0.5，20,000 iterations，真实图像初始化 |
| 评测 | 官方 `range(Epoch+1)` 语义；在 `Epoch//2+1` 后重建 SGD，lr×0.1 并清空 momentum |

### 2.1 论文—官方代码—当前实现—最终选择核对表

| 项目 | 论文/方法定义 | 官方代码事实 | 当前实现与最终选择 |
| --- | --- | --- | --- |
| 数据 split | DM 蒸馏只使用训练集；评测使用独立 test | `get_dataset` 返回 train/test，DM 循环只从 train 取样 | 保持；Qwen Oracle 额外读取完整 test，明确标为 transductive |
| 每类真实 batch | 每类抽取 `batch_real=256` | `np.random.permutation(class_indices)[:256]`，无放回 | 仅 DM 系改为无放回；样本不足直接报错；torch generator 是可复现工程实现 |
| 随机网络 | 每轮新的随机 ConvNet，参数冻结 | `get_network` 后 `net.train()`，再冻结参数 | `dm`、CAPM 第一项、Qwen 第一项共用网络构造，保持 `train()` 模式 |
| 特征端点 | 网络 embedding 的 class mean | 官方使用 `net.embed(...)` | 使用本地 `EmbedderPool.forward_embed` 的同一 embedding 端点 |
| DiffAugment | Siamese 变换同时作用于 real/synthetic | 同一 seed 两次 `DiffAugment` 调用 | 同一官方 token/seed 复用；随机 seed 由受控 generator 提供，记录为可复现偏差 |
| 特征 reduction | 每类特征均值差的平方 L2 | `torch.sum((mean_real-mean_syn)**2)` | 特征维 sum、类别 sum；不除以类别数 |
| 优化器 | 合成图像 SGD | `lr_img=1`、`momentum=.5` | 完全相同；每步后额外保留仓库统一合法像素 clamp，作为数值安全投影 |
| 初始化 | `init=real` 时每类随机真实图像 | `np.random.permutation` 每类选 IPC 张 | 每类真实图像、无放回；使用受控 torch generator，语义相同但不追求 NumPy 位级随机流一致 |
| 蒸馏步数 | 论文设置 20,000 iterations | 官方脚本 `range(Iteration+1)` 会在最终评测点后多执行一次更新 | 采用论文定义的 20,000 次更新，避免把官方循环边界副作用算入方法；此工程偏差已明确记录 |
| 评测训练 | 官方 `Epoch+1`、中点重建 SGD | `evaluate_synset` 在 `Epoch//2+1` 重建 optimizer 并清空 momentum | `scheduler=dm_official` 已逐项复现；项目结果仍固定每 seed `repeats=1`，不采用官方 20-repeat 方差 |

原论文没有“抽取 250 张图像作为 DM 测试集”的步骤。附录中的 batch size 250
用于 NAS proxy 训练，与 DM 蒸馏目标无关。DM 本身在蒸馏期间不读取测试集。

为遵守本项目的 NaN 安全红线，每步后仍会把合成图像投影回合法归一化像素区间。
这是仓库统一安全约束，需在最终方法说明中披露。

## 3. Qwen Oracle 数学定义

对每张图像的 4096 维 embedding 先做 L2 归一化。对类别 `c` 定义：

```text
z_i = normalize(f_qwen(x_i))
mu_c = normalize(mean_i(z_i))
L_Qwen = sum_c mean_d((mu_syn[c,d] - mu_test[c,d])^2)
L_total = L_DM + lambda * L_Qwen
```

- `mu_test` 使用 CIFAR-10 完整 test split（1000 张/类，共10000张）一次预计算；
- `test_batch_size=10` 只是模型吞吐批大小，不是抽样数量；
- 合成侧每类全部 10 张图像共同形成一个质心；
- MSE 只对 4096 个特征维度取平均，10 个类别的损失求和；
- 不是“每张合成图像分别匹配类质心后再求和”，那会引入类内塌缩项，与当前质心匹配定义不同。

Qwen 分支看未增强的合成图像；DM 分支仍使用官方 Siamese DiffAugment。
因此相对官方 DM 的唯一方法变量是额外的 Qwen Oracle 损失。

## 4. 32×32 图像和 Qwen 分块

Qwen 官方 embedding 脚本的图像 factor 是 32，`min_pixels=4096`。因此 CIFAR-10
的 32×32 输入会由官方预处理自动调整为 64×64，并形成：

```text
64x64 / patch_size 16 = 4x4 raw patches
4x4 / merge_size 2 = 2x2 = 4 visual tokens
```

结论是：普通、不需要梯度的 Qwen 推理不需要在 processor 前额外放大，官方路径会
自动完成。但在合成图像优化里，PIL/qwen-vl-utils 会切断输入梯度，所以仍需要一个
等价的可微 32→64 resize。这不是重复放大，而是对官方自动预处理的可微重现。当前
锁定的 `qwen-vl-utils` 实现调用未指定 resample 参数的 `PIL.Image.resize`；在该 RGB
路径它实际使用 Pillow BICUBIC。该可微复现逐项重现 Pillow 的 BICUBIC 边缘权重重归一化、
22-bit 固定点系数和两次 uint8 舍入，并用 straight-through 反向保持合成图梯度。

真实测试集质心必须通过官方 `process_vision_info -> processor(do_resize=False)` 路径构建；
可微路径仅用于合成图像，并通过独立远端 gate 比较 pixel tensor、embedding 与输入梯度。

## 5. 缓存与可追溯性

正式运行只读预计算缓存。缓存 schema v3 包含：完整类样本数、测试张量 fingerprint、split、模型 ID/revision、
本地 adapter/配置与官方脚本 hash、权重 shard 的名称/大小/mtime、依赖版本、processor 参数、
数据归一化参数与 `l2norm_image_mean_l2norm_v1` 质心算法版本。任一项不符时直接失败，
不重用旧缓存。

预处理/梯度 gate 的配置签名不包含 `test_centroid_cache` 的**文件路径**：路径可以因会话
写权限而变化，不能改变方法定义；缓存本体则由其内部 provenance（模型、数据、processor、
算法版本等）严格校验，任何内容或语义不符都会失败。

## 6. 正式实验前 gate（按顺序）

1. 本地全量 pytest 通过。
2. 远端运行 `smoke_qwen_vl_adapter.py`，batch size=10；确认 32→64、4 个 visual token、
   `input_ids` / `attention_mask` / `image_grid_thw` 完全一致、pixel 差异在阈值内、
   embedding 最小 cosine 达标且输入梯度有限非零。
3. 单独预计算完整测试集质心缓存，检查每类 count=1000、shape=(10,4096)。
4. 用预计算缓存运行 1 iteration 的带 profiler smoke，确认显存不 OOM、loss/gradient 有限、
   合成图像更新后仍在合法区间；它会记录当前配置签名和
   `abs(lambda)*||g_Qwen||/||g_DM||`。
5. 用同一 cache 跑 10--100 iteration，检查全部记录的 loss/梯度有限、最终合成图在合法
   区间，并生成 short-run gate。
6. 正式队列脚本在循环前还会拒绝旧 cache schema、错误模型/revision、非归一化质心、
   缺失类计数、dataset fingerprint 或 adapter provenance 的 cache。
7. 只有以上 gate 全部通过，才可在 tmux 中设置 `ALLOW_FORMAL_QWEN=1`启动正式队列。

### 6.1 2026-11-18 GPU0 预检记录（不是正式结果）

- 真实 Qwen3-VL-Embedding-8B checkpoint、CIFAR-10 test 全量 cache、GPU0（RTX 3090）均已实际验证；cache 为 schema v3。
- 官方/可微路径：`pixel_max_abs=1.19e-7`、最低 embedding cosine=`0.999087`，
  `input_gradient_norm=0.3912`，token metadata 三项完全一致。
- 1-step profiler smoke：显存峰值约 16.9 GB，loss/gradient 有限；100-step short run：
  318 s、峰值约 18.3 GB、最终图像仍在合法归一化范围。
- `abs(lambda)||g_Qwen||/||g_DM||` 在 λ=1 首步约 `2.05e-5`，第 100 步约 `1.48e-4`；
  这是必须如实报告的数值事实，不做隐式重标定。
- 当前 SSH 用户对共享 `CADM_checkpoints/cache` 没有写权限；隔离目录中的
  `CIFAR10_qwen3vl_embedding8b_test_centroids_v3b.pt` 已通过同一 provenance gate。
  正式队列需通过 `QWEN_CENTROID_CACHE` 显式指向该已验证 cache，或由有权限账号先生成
  canonical `v3`，不能使用旧 `v1`。
- 以上只证明实现和运行门禁，不构成正式 3λ×3seed 结果，也不应写入 baseline 主表。

## 7. 旧试跑证据（不能作为正式结果）

2026-10-21 的可行性试跑在 `gpu-server-1` 物理 GPU 1（RTX 3090 24 GB）上进行，
以 `CUDA_VISIBLE_DEVICES=1` 单卡运行；使用隔离环境
`/mnt/data2/dynasty/envs/cadm_qwen_py312`。该环境经核实为 Python 3.12.15、
torch 2.8.0+cu128、torchvision 0.23.0、transformers 4.57.6、
qwen-vl-utils 0.0.14、accelerate 1.10.1，因此本次 overlay lock 以这一组版本为准。

旧试跑是 **no-augmentation / cache v1 / max_pixels=460800** 的早期实现，且只跑了
seed 42、lambda=1；其 `ConvNet3IN` 结果 41.36% 不能与本次官方-DM 对照或正式三 seed
表格混用。它只说明单卡顺序逐类回传可在约 18.13 GB 峰值显存内完成。

同一旧日志还显示一个必须在新 preflight 中复核的风险：未加权
`||g_Qwen|| / ||g_DM||` 约为 `1.02e-6` 至 `1.51e-5`。即使 lambda=5，
加权比上界也只有约 `7.56e-5`，Qwen 项可能几乎不影响优化。新实现会把
`abs(lambda) * ||g_Qwen|| / ||g_DM||` 写入 diagnostics 和 TensorBoard；它是报告项，
不会在未获额外方法授权时擅自重标定 lambda。

```bash
python scripts/smoke_qwen_vl_adapter.py --device cuda --batch-size 10 \
  --json-path /mnt/data2/dynasty/CADM_logs/qwen_oracle_3seed/qwen_adapter_parity.json

# 全量 10,000 张缓存写入不打开 torch.profiler：它会累积巨量 trace；NVTX 仍常驻。
# 算子级 profiler 只用于随后的一步 smoke。
python scripts/precompute_qwen_test_centroids.py --device cuda

python scripts/run_method.py --method dm_qwen_vl_oracle_centroid \
  --config config/methods/dm_qwen_vl_oracle_centroid.yaml \
  --override distill.iterations=1 --override run_tag=qwen_oracle_preflight \
  --device cuda --profile

python scripts/validate_qwen_oracle_gates.py \
  --parity-json /mnt/data2/dynasty/CADM_logs/qwen_oracle_3seed/qwen_adapter_parity.json \
  --preflight-diagnostics results/dm_qwen_vl_oracle_centroid/qwen_oracle_preflight_CIFAR10_ipc10_seed42/diagnostics.json \
  --short-run-json /mnt/data2/dynasty/CADM_logs/qwen_oracle_3seed/qwen_short_run_gate.json

# Generate the required short-run report before the command above.
python scripts/run_method.py --method dm_qwen_vl_oracle_centroid \
  --config config/methods/dm_qwen_vl_oracle_centroid.yaml \
  --override distill.iterations=100 --override run_tag=qwen_oracle_short100 --device cuda
python scripts/validate_qwen_oracle_short_run.py \
  --artifact results/dm_qwen_vl_oracle_centroid/qwen_oracle_short100_CIFAR10_ipc10_seed42/artifact.pt \
  --meta results/dm_qwen_vl_oracle_centroid/qwen_oracle_short100_CIFAR10_ipc10_seed42/meta.json \
  --history results/dm_qwen_vl_oracle_centroid/qwen_oracle_short100_CIFAR10_ipc10_seed42/history.json \
  --diagnostics results/dm_qwen_vl_oracle_centroid/qwen_oracle_short100_CIFAR10_ipc10_seed42/diagnostics.json \
  --report-json /mnt/data2/dynasty/CADM_logs/qwen_oracle_3seed/qwen_short_run_gate.json \
  --min-iterations 100
```

正式网格为 `lambda in {5.0, 1.0, 0.2}` 与 pipeline seeds `{42,43,44}`，
`eval.repeats=1`。三个 seed 的 `ConvNet3IN` top-1 报 mean ± sample std。

