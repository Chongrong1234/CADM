# CADM/CAPM Final Handoff

## 无增强 DM + Qwen Oracle 正式实验已启动（2026-11-23）

- SSH 会话端口 `61034`；只使用物理 GPU1 RTX 3090，不触碰已被他人占用的 GPU0。
- 实验代码：`/mnt/data2/work/wangchao/CADM_qwen_noaug_20261123/capm`。
- tmux：`qwen_noaug_formal_gpu1_20261123`。
- 结果根目录：`/mnt/data2/work/wangchao/CADM_runs/formal_qwen_oracle_noaug_20261123_gpu1`。
- 方法：`dm_qwen_vl_oracle_centroid_noaug`；DM 主项保持官方逐类算法，
  强制 `dsa=false`、`eval.augment_train=false`，Qwen 使用完整 CIFAR-10 test
  分类质心。
- 队列顺序：`lambda={5.0,1.0,0.2}`，每组 seeds `{42,43,44}`，每 seed 独立
  20,000-step 蒸馏 + ConvNet3IN 单次评测。
- 基线口径：严格无增强 DM `41.93±1.08`（TRIAL_LOG 中的有效旧结果）。
- 验证：服务器 pytest `183 passed, 3 skipped`；Qwen adapter 像素最大误差
  `1.19e-7`、最小 embedding cosine `0.999087`；10-step 反传/缓存/图像边界门禁
  全部通过。
- 数值提醒：`lambda=1` 首步 Qwen/DM 加权梯度比仅 `2.07e-5`；本轮不
  修改用户指定的 lambda 网格，结果解释时必须保留该诊断。

## 正式 Qwen Oracle 已转移至 GPU1（2026-11-21）

- 新 SSH 会话端口 `61034` 映射 `CUDA_VISIBLE_DEVICES=1`；当前使用物理 GPU1 RTX 3090。
- tmux `qwen_formal_gpu1_20261121`：按 λ=5.0、1.0、0.2 顺序执行，每组 seeds 42/43/44。
- 新结果根目录：`/mnt/data2/work/wangchao/CADM_runs/formal_qwen_oracle_20261121_gpu1`。
- 已通过 gate 的 v3b cache 与前次相同；本次首个 λ=5 seed42 已启动，首步 loss `282.166321`。
- 前次 GPU0/GPU1 暂停运行未留下 artifact/eval，不能计入结果。

## 正式 Qwen Oracle 队列已暂停（2026-11-21）

- SSH 会话：`gpu-server-1`，当前通过端口 61033；GPU0/GPU1 均为 RTX 3090。
- tmux `qwen_formal_l500_20261121`：GPU0，λ=5.0，seeds 42/43/44 顺序执行。
- tmux `qwen_formal_l100_20261121`：GPU1，λ=1.0，seeds 42/43/44 顺序执行。
- 已向两个训练 session 和 watcher 发送 Ctrl-C，并清理对应 tmux session；两张 GPU 已释放。
- 结果根目录：`/mnt/data2/work/wangchao/CADM_runs/formal_qwen_oracle_20261121`。
- 三组共享已通过 provenance gate 的 `v3b` Qwen test-centroid cache；当前只记录运行状态，
  尚未产生可汇报的正式准确率结果。
- 本次暂停前 λ=5.0 日志到 `300/20000`（loss `59.65`），λ=1.0 日志到 `100/20000`；
  未生成 artifact 或评测 JSON，因此不计入正式结果。

## 预正式实验审查（2026-11-18，历史记录）

- 当前连接的是 `gpu-server-1` 的 GPU0；本轮检查使用隔离目录
  `/mnt/data2/work/wangchao/CADM_qwen_preflight_20261118`，没有写入正式
  `CADM_logs/results/checkpoints` 产物。
- DM 官方契约、Qwen adapter、Qwen 测试集质心缓存和短程反向传播预检均已完成。
  远端全量测试为 `181 passed, 3 skipped`（672 warnings，均为既有依赖/环境警告）。
- Qwen adapter parity：像素最大误差 `1.19e-7`，最小 embedding cosine `0.999087`；
  CUDA 一步峰值约 `16.9 GB`，100 步约 `318 s / 18.3 GB`。
- 当前隔离缓存为 schema-3、最终 adapter provenance 对应的 `v3b` 缓存；正式运行前
  仍需在正式缓存目录重新预计算/确认同一 provenance，不能直接复用旧 v3 缓存。
- 正式队列脚本默认路径已从旧 `v2` 修正为 `v3`，并在启动循环前校验 schema、模型/版本、
  归一化质心、类计数、dataset fingerprint 和 adapter provenance 的基本完整性；方法构造
  时仍会执行完整数据 fingerprint/provenance 校验。
- 当前 SSH 用户 `wangchao` 对 `/mnt/data2/dynasty/CADM_checkpoints/cache` 无写权限；尝试
  预计算 canonical `v3` 在创建 lock 文件时即失败，未改动旧 `v1`。正式运行应显式指定
  已通过 gate 的隔离 `v3b` cache，并把日志/结果写入 `wangchao` 可写的实验目录，或由
  有权限的账号单独预计算 canonical `v3` 后再启动。
- `precompute_qwen_test_centroids.py` 已增加 cache 目录可写性前置检查，今后会在加载 8B
  模型前直接给出上述权限错误。
- 正式队列的完整环境变量、tmux 命令和 λ group 划分见
  `docs/DM_QWEN_FORMAL_LAUNCH.md`；该清单不会自动启动训练。
- 100 步预检中 Qwen 加权梯度与 DM 梯度比约 `1.48e-4`（首步约 `2.05e-5`），
  因此 Qwen 项当前是极弱辅助项；这不是失败，但正式结果解释必须保留该诊断。
- 结论：代码和预检尚未发现阻塞性错误；正式 20k 更新、3 seed、λ={5,1,0.2}
  队列尚未启动，需在用户确认后按 tmux 协议启动。

## gpu-server-1 接续快照（2026-10-16）

- 项目目录：`/home/dynasty/CADM`，分支 `main`，`origin=https://github.com/Chongrong1234/CADM`。
- 解释器：`/home/dynasty/.conda/envs/cadm_py312/bin/python`（Python 3.12.15，PyTorch 2.3.0+cu121，CUDA 可用）。
- 运行环境：先 `source capm/REMOTE_ENV.sh`；数据根目录为 `/mnt/data2/dynasty/CADM_data`。
- 产物目录：`/mnt/data2/dynasty/CADM_checkpoints`、`/mnt/data2/dynasty/CADM_logs`、`/mnt/data2/dynasty/CADM_results`，项目内 `checkpoints/logs/results` 为对应符号链接。
- GPU：启动前用队列脚本的 `GPU=auto`（或 `GPU=all`）检查空闲状态；不固定只用 0/1。
- 当前阻塞：远端目前只有真实 SVHN 文件，尚未放入 CIFAR 数据、CAPM teacher/target checkpoints 和官方 cache；按工程红线不得生成替代资产，正式 3-seed 队列尚未启动。
- 代码修复：prototype/test-centroid cache 已加跨进程锁和原子替换；固定 HDBSCAN cache 去除 seed；DM/M3D history 仅 rank0 写；所有 image distiller 更新后钳制；NCFM CPU buffer 不再强制 pinned memory；数据 loader 不再自动联网下载。
- 验证状态：远端全量 pytest 为 `154 passed, 9 skipped`（SVHN 已加载，其余缺失数据按预期跳过）；CPU/CUDA model smoke 通过，CAPM/分布式测试 `16 passed, 1 skipped`。资产补齐后必须重新跑全量 163 项、CPU/CUDA smoke 和双卡 DDP smoke，再开 tmux 正式队列。

Snapshot: 2026-08-18T17:13:54Z

## Current Goal

当前目标是验证 DM-first CAPM：

- 第一项必须是标准 DM 风格：每步随机初始化 frozen ConvNet，在随机 ConvNet embedding 里做 class-wise feature mean matching。
- 第二项是辅助 NP/prototype loss，使用 teacher pool 的归一化 prototype matching。
- 当前不再跑 raw NP control，不再跑旧 all-baseline 队列。
- `dm_oracle_centroid_l100` 已补齐 3seed，用作显式贴近评测分布的 transductive/oracle 诊断。
- 当前实验方差来自完整 pipeline seed 重复，而不是同一个 synthetic set 上做 20 repeats eval。

## Active Protocol

Seeds:

```text
42, 43, 44
```

Per seed 的实验集合：

```text
dm
random
capm lambda_np=1.0  balance on
```

2026-08-19：λ=2/0.25/0.01 的旧超参结果（磁盘产物、日志、飞书表行）已按用户要求全部清除；λ 网格统一为 {5.0, 1.0, 0.2}。

所有 `config/methods/*.yaml` 的 `eval.repeats` 已统一改成 `1`。评测阶段每个 pipeline seed 只跑一次 evaluator；最终均值和方差从三个 pipeline seed 聚合。

Runtime optimizations currently enabled:

- DM/CAPM real-data sampling uses a per-process class tensor cache on the target device, so each iteration samples by tensor indexing instead of repeatedly reading individual dataset items.
- Synthetic evaluation trains for the configured epochs but only scans the test set at the final epoch.
- Evaluation logging is reduced to configured epoch intervals and final epoch.

## Worker State

Lark bridge 仍在 tmux。主 3-seed DM/random/CAPM 队列已经完成，`dm_oracle_centroid_l100` 也已经完成。

2026-08-19 起 NP 项统一为增强 + 视角归一化实现，旧随机网络 `dm_oracle_centroid` 已删除，
由 `dm_pool_oracle_centroid`（embedding pool 测试质心）取代；CAPM 新增
`prototype_matching=random`（随机分配质心、不一一匹配）对照。

Active workers (2026-08-19):

| tmux session | GPU | Jobs | Status |
| --- | ---: | --- | --- |
| `capm_nprand_l500/l100/l020` | 0/1 | `capm nprandom 3λ × 3seed` | **complete**（l100: 50.31±0.44 超 DM +1.05） |
| `pool_oracle_centroid_*` | 0/1 | `dm_pool_oracle_centroid 3λ × 3seed` | **complete**（λ5=48.89±1.12, λ1=49.10±0.68, λ02=49.50±0.45；seed44 NaN 重跑已成功） |
| `pool_conv_l5/l1/l02` | 0/1 | `dm_pool_oracle_centroid_conv 3λ × 3seed` | **complete**（λ5=48.86±0.67, λ1=48.87±0.81, λ02=49.16±0.95；单视角不超 DM） |
| `capm_greedy_l500/l020` | 0/1 | kmeans-greedy λ5/λ0.2 补跑 | **cancelled**（用户决定不补跑，让算力给 HDBSCAN；λ0.2 仅 seed42=48.79） |
| `hdbscan_q_gpu0/gpu1` | 0/1 | HDBSCAN CAPM 2匹配 × 3λ × 3seed | **complete**（greedy λ1=50.66±0.26 为当前最佳） |
| `real_upper_q` | 0 | 真实数据上界 × 3seed | **complete**（87.96±0.20） |
| `ep100_q_gpu1` | 1 | pool 仅 epoch100 ckpt 3λ × 3seed | **complete**（λ1=49.93±0.79） |
| `dsa_pool_q` | 0 | DSA 重训 pool | **complete**（→ dsapool/dsapoolhdb 已用） |
| `dsapool_q_gpu1` | 1 | DSA pool K-means 3λ × 3seed | **complete**（λ1=49.60±0.57，全 λ 不如标准 pool） |
| `dsapoolhdb_q_gpu0` | 0 | DSA pool + HDBSCAN 3λ × 3seed | **complete**（λ1=48.93±0.94） |

HDBSCAN 聚类消融（2026-08-19 起）：`utils/capm_targets.py` 新增 `cluster_method="hdbscan"`，
递归二分实现（PCA→16 维、leaf 选择、噪声并入最近子簇、min_cluster_size 25→3 逐级降级），
保证每类恰好 IPC=10 簇且全覆盖；配置 `config/methods/capm_cifar10_ipc10_hdbscan.yaml`；
队列脚本 `scripts/run_capm_hdbscan_queue.sh`（QUEUE_GROUPS/WAIT；注意勿用 GROUPS 作 env 名，
它是 bash 只读数组）。单次 HDBSCAN 在该特征空间只能找到 0-3 个自然簇，top-k 方案不可行，
递归强制细分是解释实验结果时需要记住的前提。旧 λ=2/0.25/0.01 产物、日志、表行已删。

Active workers (2026-08-21):

| tmux session | GPU | Jobs | Status |
| --- | ---: | --- | --- |
| `base_q_gpu0` | 0 | 官方 baseline 3seed（dc dsa dcc dsac cafe cafe_dsa wmdd m3d herding） | running（至 cafe_dsa） |
| `base_q_gpu1` | 1 | 官方 baseline 3seed（datadam idm iid dsdm dance ncfm optical kcenter idc） | running（至 iid） |
| `ncfm_noaug_q_gpu0` | 0 | 无增强 NCFM 基线 × 3seed（先补训 `ConvNet_epoch20.pt` embedder） | running |
| `hdbnat_q_gpu1` | 1 | HDBSCAN-natural CAPM random 匹配 3λ × 3seed | running |

2026-08-21 新增实验与代码：

- `ncfm_noaug`（注册于 `method/ncfm.py`，配置 `config/methods/ncfm_noaug.yaml`）：
  蒸馏 `dsa: false` 且评测 `augment_train: false`（评测增强复用 config 的 dsa 开关，
  dsa=false 时 augment_train 必须为 false，否则 utils/evaluate.py 报错）。
  NCFM 的 embedder checkpoint `ConvNet_epoch20.pt` 此前从未训练（base_q_gpu1 的 ncfm
  也会用到），由 `train_checkpoint_pool.py --config config/methods/ncfm.yaml --archs ConvNet` 补齐。
- `cluster_method="hdbscan_natural"`（`utils/capm_targets.py::_hdbscan_natural_centers`）：
  单次 HDBSCAN（PCA→16 维、eom 选择、min_cluster_size=25、min_samples=5），簇数不设目标、
  出几个算几个；噪声并入最近质心，全噪声时回退为每类单簇。每类簇数可变，prototype/weights/
  medoids 以变长 list 存储（kmeans/hdbscan 仍是定长 tensor）；`init=medoid` 与该模式不兼容
  （`method/capm.py` 已加明确报错）。实测 CIFAR-10 该特征空间每类仅 1-3 个自然簇。
- 配置 `config/methods/capm_cifar10_ipc10_hdbscan_natural.yaml`：`prototype_matching: random`
  （均匀随机分配合成图到质心、可重复、无每质心配额），缓存无 {seed}（聚类确定性、跨 seed 共享）。
  队列 `GPU=1 QUEUE_GROUPS="lambda5:random lambda1:random lambda02:random"
  CONFIG=...hdbscan_natural.yaml MTAG_PREFIX=hdbnat LOG_ROOT=.../hdbnat_3seed PARALLEL=2
  bash scripts/run_capm_hdbscan_queue.sh`。

Active workers (2026-08-24):

| tmux session | GPU | Jobs | Status |
| --- | ---: | --- | --- |
| `noaug_q_gpu0` | 0 | 无增强纯 base 重跑：`dm_noaug dc dcc` × 3seed | **complete** |
| `noaug_q_gpu1` | 1 | 无增强纯 base 重跑：`cafe wmdd herding kcenter random` × 3seed | **complete** |
| `ncfm_noaug_gpu1` | 1 | `ncfm_noaug` seed44 补跑 | **complete**（seed44=54.50） |
| `ncfm_r42_gpu0` | 0 | `ncfm_noaug` seed42 重跑（重建后 pool） | **complete**（seed42=55.67） |
| `ncfm_r43_gpu1` | 1 | `ncfm_noaug` seed43 重跑（重建后 pool） | **complete**（seed43=53.49） |
| `noaug_abl_gpu0` | 0 | 无增强消融队列：`iid_noaug idm_noaug optical_noaug` × 3seed | **complete** |
| `noaug_abl_gpu1` | 1 | 无增强消融队列：先重训 DANCE 无增强池，再 `dance capm datadam dsdm m3d idc dream`（均 noaug 配置）× 3seed | **complete** |
| `ncfm_noaug_fix` | 1 | ncfm_noaug 兜底：等 noaug_abl_gpu1 结束后补齐缺失 seed | 已退出（无需补齐，全部 skip） |

2026-08-24 无增强消融队列（增强系基线 + CAPM 关增强，3seed）：

- 目的：给"增强贡献"提供对照——把默认开增强的方法用配置直接关增强跑 3seed
  （蒸馏 `dsa: false` + 评测 `eval.augment_train: false`；IID 另关 `partition_augment`）。
- 新增配置（`config/methods/`）：`idc_noaug / dream_noaug / m3d_noaug / idm_noaug /
  iid_noaug / datadam_noaug / optical_noaug / dsdm_noaug / dance_noaug.yaml`
  （各为同名默认配置的全量拷贝，仅翻转增强相关键）与
  `capm_cifar10_ipc10_hdbscan_noaug.yaml`（canonical HDBSCAN greedy λ=1 配方的无增强版）。
- `dance_noaug` 额外把 `pretrain.dir` 指向 `checkpoints/dance_noaug/CIFAR10`，
  队列前置 `train_dance_models.py` 重训 20 个无增强 premodel（原 dance_official 池带
  DiffAugment 训练，严格无增强必须重训）。
- CAPM 无增强走 `run_capm.py --config ..._noaug.yaml --run-name {label}_seed{S} --seed {S} --amp`，
  产物 `checkpoints/distill/{label}_seed{S}/syn_final.pt`；教师池/聚类/原型缓存与增强版共享
  （缓存签名不含 dsa；init 缓存 `CIFAR10_init_ConvNet3IN_epoch200_hdbscan_v1.pt` 本次新建）。
- 队列脚本 `scripts/run_noaug_ablation_queue.sh`（entry 形如 `method:label`，PARALLEL=2），
  产物 `results_noaug/`（CAPM 在 checkpoints/distill/），eval JSON 落
  `/root/autodl-tmp/CADM_logs/noaug_3seed/{label}_seed{S}_ConvNet3IN_eval.json`。
- 代码审计结论（关增强的可行性）：dm/idc/dream/idm/iid/datadam/optical/dsdm/m3d/capm 均可由
  配置干净关闭；dsa/dsac/cafe_dsa 为类属性硬编码（`use_dsa=True`，只能 strategy=none 恒等绕行）；
  ncfm 反向（禁增强，dsa=true 直接报错）；wmdd/dc/dcc/cafe 默认即无增强。
- 与官方论文口径偏差（审计发现，未改代码）：本地 NCFM 只有无增强形态但官方实际用
  DiffAugment(color_crop_cutout)（`method/ncfm.py` 禁增强+配置注释"official"有误导性）；
  本地 WMDD 无增强，官方恢复阶段有 RRC+flip+jitter；IDC/DREAM/DANCE 本地蒸馏用全 6 算子
  DSA 策略而官方为 color_crop_cutout。

2026-08-24 无增强基线重跑（纯 base 表）：

- 用户要求飞书 `results` 表的 `maintable（无增强）` 工作表只收无数据增强/trick 的纯 base
  方法，表头四列：`方法/base | 数据集 | IPC | 3seed聚合结果(mean±std)`；不记逐 seed
  明细列，数据全部待重跑出来后填写，旧数据行已清空。
- 新增 `dm_noaug`（注册于 `method/distribution_matching.py`，配置
  `config/methods/dm_noaug.yaml`）：标准 DM 去掉全部增强（`dsa: false` +
  `eval.augment_train: false`），与 `ncfm_noaug` 同属 noaug 兼容名。
- 队列脚本 `scripts/run_noaug_baselines_queue.sh`（沿用 fixed 队列结构，PARALLEL=2），
  产物落 `results_noaug/`、eval JSON 落 `/root/autodl-tmp/CADM_logs/noaug_3seed/`。
- 结果（CIFAR-10 IPC10，3seed）：random 26.49±1.17 / herding 31.57±1.32 / kcenter
  21.03±2.04 / dc 45.07±0.44 / dcc 48.35±0.94 / **dm_noaug 41.93±1.08**（带增强 dm
  49.26，DiffAugment 值 +7.3）/ **cafe 45.65±0.27**（修复后实现，对齐官方 46.3，旧
  39.92 作废）/ wmdd 23.58±1.20。已填飞书表。
- `ncfm_noaug` pool 一致性事故：`ncfm_official` pool 于 2026-08-22 15:05–15:27 重建，
  seed42/43（旧 pool，38.28/35.95）与 seed44（新 pool，54.50）不可聚合；旧 eval/artifact
  已归档 `*.oldpool`，seed42/43 用当前 pool 重跑完成（55.67/53.49），**最终 54.55±1.09**，
  飞书表已回填。注：重跑蒸馏产物曾误落 `results_ncfm_official/`（手动启动漏传
  `paths.results_dir`），已移回 `results/ncfm_noaug/`。
- 消融队列结果已全部出来并填入飞书表（共 20 行）：dance_noaug 51.57±0.07 /
  m3d_noaug 51.59±0.66 / iid_noaug 44.43±0.20 / idm_noaug 43.86±0.49 / idc_noaug
  42.97±0.15 / dream_noaug 43.22±0.10 / optical_noaug 42.27±0.50 / dsdm_noaug
  40.65±0.48 / datadam_noaug 34.87±1.89 / capm_hdbscan_noaug 41.62±0.26。
  要点：无增强下 ncfm(54.55) > m3d(51.59) ≈ dance(51.57) 居前三；CAPM 无增强版
  41.62 与 dm_noaug 41.93 持平——CAPM 的增强版优势（50.66 vs 49.26）剥离增强后消失。
- pytest 125 项全绿（含 `dm_noaug` 注册/配置覆盖）。
- 代码改动（dm_noaug、队列脚本、测试）尚未 commit，待用户确认后 push。

2026-08-26 混合批次清除（用户裁定：有效结果只留 capm_noaug 纯无增强臂 + capm 完整增强正式结果）：

- 已删除：`results_noaug/`、`CADM_logs/noaug_3seed/`、`CADM_checkpoints/distill/
  capm_cifar10_ipc10_hdbscan_noaug_seed{42,43,44}`、`CADM_checkpoints/dance_noaug/`、
  `CADM_results/ncfm/`（空壳）、`results_ncfm_official/`（空壳）、`CADM_logs/
  ncfm_official/` 内 2 个 ncfm_noaug eval json。
- 已回滚代码痕迹：`dm_noaug`（method/distribution_matching.py）与 `ncfm_noaug`
  （method/ncfm.py，含日志前缀改回 `[ncfm ...]`）注册删除；11 个
  `config/methods/*_noaug.yaml`、`scripts/run_noaug_{baselines,ablation}_queue.sh`、
  `docs/methods/ncfm_noaug.html` 删除；`scripts/gen_roadmap_docs.py` 去掉 ncfm_noaug
  条目并重新生成 roadmap。
- 上面 2026-08-24 两节的结果表仅作历史记录保留（其中 dance/m3d/ncfm 三行已于
  2026-08-25 被裁定口径不纯作废）；飞书 `maintable（无增强）` 相应行已清除，
  由 capm_noaug 纯口径结果（random/dm/m3d/capm 已完成，cafe/idm/iid/dance/ncfm
  在 noaug_lane0/1 跑着）陆续回填。
- pytest 回滚后需重新跑绿确认（见当次会话记录）。

2026-08-19 缓存与利用率修复：HDBSCAN 原型缓存文件原按 seed 分文件（签名里 kmeans_seed=0 已统一），
导致每 seed 重算 ~25min CPU 聚类、GPU 空转。已 cp seed42 缓存到 seed43/44 文件名（key 相同可直接命中），
dsapool_hdbscan 配置的 cache_path 去掉 {seed}。蒸馏阶段单任务 GPU util 仅 12-33%、显存 ~2.6GB，
两个队列脚本（run_capm_hdbscan_queue.sh / run_real_upper_3seed.sh）新增 PARALLEL=2：组内 seed 分两 lane
同卡并发，util 提升到 57-86%。单 seed 失败不再中止队列（run_one/run_seed 容错继续）。

2026-08-19 NaN 事故与修复：`dm_pool_oracle_centroid` 此前不钳制合成图，seed44 两个跑在
~1e4 步梯度尖刺致 NaN。修复：`dataset_info` 现携带 mean/std（`dataset/data.py`、
`run_method.py`），`DMPoolOracleCentroid` 每步把合成图钳回合法归一化区间（与 CAPM 一致），
并非有限损失步跳过。失败日志已归档为 `*.nan_failed`，重跑使用修复后代码。

`dm_pool_oracle_centroid_conv`：单视角 pool = ConvNet3IN-epoch200（评测架构本身，
`target_archs_official`），配置 `config/methods/dm_pool_oracle_centroid_conv.yaml`，
脚本 `run_pool_oracle_centroid_3seed.sh` 新增 `CONFIG`/`NAME` 环境变量支持变体。

Completed experiment workers:

| tmux session | GPU | Jobs | Status |
| --- | ---: | --- | --- |
| `cadm_w_dm_gpu0` | 0 | `dm:42 dm:43 dm:44` | complete |
| `cadm_w_random_gpu0` | 0 | `random:42 random:43 random:44` | complete |
| `cadm_w_capm_l100_gpu0` | 0 | `capm_l100:42 capm_l100:43 capm_l100:44` | complete |
| `cadm_w_capm_l025_gpu1` | 1 | `capm_l025:42 capm_l025:43 capm_l025:44` | complete |
| `cadm_w_capm_l001_gpu1` | 1 | `capm_l001:42 capm_l001:43 capm_l001:44` | complete |
| `dm_oracle_l100_seed43` | 0 | `dm_oracle_centroid_l100:43` | complete |
| `dm_oracle_l100_seed44` | 1 | `dm_oracle_centroid_l100:44` | complete |

Bridge:

| tmux session | Purpose |
| --- | --- |
| `lark_codex_bridge` | Lark IM to Codex bridge |

Workers were restarted with cache enabled at 2026-08-17T14:53:34Z.

At snapshot time, one separate CAPM exploratory run was observed on GPU0:

```text
cifar10_ipc10_capm_dmfirst_l100_epochlinear_seed44
```

This is not part of the main completed DM/random/CAPM ratio table below.

Completed result:

| Method | Seed 42 | Seed 43 | Seed 44 | Mean | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random` | 26.61 | 27.60 | 25.27 | 26.49 | 1.17 |
| `dm` | 48.24 | 49.99 | 49.54 | 49.26 | 0.91 |
| `capm_dmfirst_l100_bal` | 48.02 | 49.47 | 48.49 | 48.66 | 0.74 |
| `dm_oracle_centroid_l100` | 49.24 | 50.06 | 49.71 | 49.67 | 0.41 |

（2026-08-19：`capm_dmfirst_l025_bal` 49.03±0.96、`capm_dmfirst_l001_bal` 49.26±0.84 及 λ=2 全部产物/日志/飞书表行已按用户要求删除，此处仅留历史备注。）

## Logs And Artifacts

Main log directory:

```bash
/root/autodl-tmp/CADM_logs/pipeline_3seed
```

Worker logs:

```bash
/root/autodl-tmp/CADM_logs/pipeline_3seed/worker_dm_gpu0.log
/root/autodl-tmp/CADM_logs/pipeline_3seed/worker_random_gpu0.log
/root/autodl-tmp/CADM_logs/pipeline_3seed/worker_capm_l100_gpu0.log
```

（worker_capm_l025/l001 日志已随旧 λ 结果一并删除。）

Per-run eval JSONs will be written as:

```text
/root/autodl-tmp/CADM_logs/pipeline_3seed/<method_or_run>_seed<seed>_ConvNet3IN_eval.json
```

Artifacts:

```bash
/root/autodl-tmp/CADM_results
/root/autodl-tmp/CADM_checkpoints/distill
```

Runtime symlinks inside repo:

```bash
capm/checkpoints -> /root/autodl-tmp/CADM_checkpoints
capm/logs       -> /root/autodl-tmp/CADM_logs
capm/results    -> /root/autodl-tmp/CADM_results
```

## Code Entry Points

Current pipeline:

- `scripts/run_current_pipeline_3seed.sh`
- `scripts/run_method.py`
- `scripts/run_capm.py`
- `scripts/evaluate_synthetic.py`
- `scripts/materialize_selector_artifact.py`

Method implementations:

- CAPM: `method/capm.py`
- DM: `method/distribution_matching.py`
- random selector: `method/coreset_baselines.py`

Important support code:

- CAPM losses: `loss/capm.py`
- CAPM target/prototype cache: `utils/capm_targets.py`
- official DiffAugment: `utils/diffaugment.py`
- eval loop: `utils/evaluate.py`

Cache implementation:

- `method/common.py::real_batch_per_class(..., device=...)`
- `method/capm.py` passes `self.device`.
- `method/distribution_matching.py` passes `self.device`.
- `utils/evaluate.py::train_net(..., test_interval=...)` supports final-only synthetic evaluation.

## CAPM Design

Current CAPM loss:

```text
L_total = L_DM + lambda_np * L_NP_balanced
```

DM term:

- Fresh random frozen ConvNet every iteration.
- Current model config: `ConvNet3IN`.
- Class-wise mean matching in raw random ConvNet feature space.
- Official DiffAugment is enabled.
- `loss_reduction: sum`.
- `batch_real_per_class: 256`.
- `ipc: 10`.

NP/prototype term:

- Teacher pool: `ConvNet3`, `VGG11`, `ResNet18`, `MobileNetV2`, `ViTTiny`, `MLPMixerS`.
- Checkpoints: epochs `20, 40, ..., 200`.
- Synthetic features are standardized by each teacher view's real-data feature mean/std.
- Prototype distance is feature-dimension normalized.
- Matching mode: `greedy`.

Balanced NP:

```text
L_NP_balanced =
  cap_multiplier * EMA(L_DM) * tanh(L_NP_raw / (cap_multiplier * EMA(L_NP_raw) + eps))
```

Current balance config:

```yaml
np_balance:
  enabled: true
  mode: ema_tanh
  ema_decay: 0.99
  cap_multiplier: 3.0
  eps: 1.0e-8
```

Logging detail:

- `l_np_raw`: raw normalized prototype loss.
- `l_np`: balanced auxiliary loss before multiplying by `lambda_np`.
- Actual auxiliary contribution is `lambda_np * l_np`.

## Cleanup State

Already cleaned:

- old CAPM / all_baselines / oracle logs
- old distill checkpoints and result artifacts
- Python `__pycache__`
- `.pytest_cache`
- temporary failed partial pipeline outputs

Preserved:

- official teacher checkpoints
- official target checkpoints
- CAPM prototype cache directory
- active pipeline logs/checkpoints/results
- Lark bridge logs/state

Do not delete while experiments are running:

```bash
/root/autodl-tmp/CADM_logs/pipeline_3seed
/root/autodl-tmp/CADM_results
/root/autodl-tmp/CADM_checkpoints/distill
/root/autodl-tmp/CADM_logs/lark_codex_bridge
```

Do not delete official assets:

```bash
/root/autodl-tmp/CADM_checkpoints/embedders_official
/root/autodl-tmp/CADM_checkpoints/target_archs_official
/root/autodl-tmp/CADM_checkpoints/cache
```

## Monitoring Commands

Processes:

```bash
ps -eo pid,ppid,pgid,sid,stat,etime,%cpu,%mem,cmd | grep -E 'run_current_pipeline_3seed|run_capm|run_method|evaluate_synthetic|lark_codex_bridge' | grep -v grep
```

tmux:

```bash
tmux ls | grep -E 'cadm_w_|lark_codex_bridge'
```

GPU:

```bash
nvidia-smi
```

Logs:

```bash
tail -n 80 /root/autodl-tmp/CADM_logs/pipeline_3seed/worker_dm_gpu0.log
tail -n 80 /root/autodl-tmp/CADM_logs/pipeline_3seed/worker_random_gpu0.log
tail -n 80 /root/autodl-tmp/CADM_logs/pipeline_3seed/worker_capm_l100_gpu0.log
```

Eval JSONs:

```bash
find /root/autodl-tmp/CADM_logs/pipeline_3seed -maxdepth 1 -name '*_eval.json' -printf '%TY-%Tm-%Td %TH:%TM:%TS %p %s bytes\n' | sort
```

## Aggregation

After all three seeds finish, aggregate each method over seeds `42,43,44`.

Expected eval JSON fields:

```json
{
  "accs": {"ConvNet3IN": ...},
  "repeat_accs": {"ConvNet3IN": [single_value]}
}
```

For each method, use one scalar per seed. Report mean and std across the three seed-level scalar accuracies.

## Lark Bridge

Script:

```bash
/root/CADM/capm/scripts/lark_codex_bridge.py
```

State/log:

```bash
/root/autodl-tmp/CADM_logs/lark_codex_bridge/state.json
/root/autodl-tmp/CADM_logs/lark_codex_bridge/bridge.log
```

Current behavior:

- Prefix is empty, so messages can be natural text.
- `/new` starts a new Codex thread.
- `status` returns bridge status.
- Requests are sequential.
- Allowed sender defaults to `ou_f42e500fcde36d9c0283f181a549ec48`.

Do not `kill -9` the Lark event consumer. Use SIGTERM if it must be stopped.
