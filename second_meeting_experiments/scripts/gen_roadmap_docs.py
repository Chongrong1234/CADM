"""Generate roadmap.html (parent) and docs/methods/<name>.html (children).

Bidirectional links: index links to every method page; every method page links
back to ../../roadmap.html. Regenerate after roadmap/result changes:

    .venv/bin/python scripts/gen_roadmap_docs.py
"""

import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "roadmap.html"
METHOD_DIR = ROOT / "docs" / "methods"

# ---------------------------------------------------------------------------
# Method metadata. result/status 数据来源于 TRIAL_LOG.md / HANDOFF.md。
# ---------------------------------------------------------------------------

FAMILIES = [
    ("ours", "主方法（Ours)"),
    ("diag", "诊断 / Oracle"),
    ("coreset", "Coreset 选择器"),
    ("grad", "梯度匹配"),
    ("dist", "分布匹配"),
    ("feat", "特征 / 注意力匹配"),
    ("param", "参数化 / 轨迹"),
    ("ot", "最优传输 / 度量"),
    ("latent", "隐空间 / 分布函数匹配"),
]

METHODS = [
    dict(
        name="capm", family="ours", kind="distiller",
        impl="method/capm.py", config="config/methods/capm_cifar10_ipc10.yaml",
        runner=".venv/bin/python scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml",
        title="CAPM（本项目主方法）",
        desc="DM-first 的数据集蒸馏：第一项是标准 DM——每步随机初始化 frozen ConvNet3IN，"
             "在随机网络特征空间做 class-wise mean matching（官方 DiffAugment、loss_reduction=sum、"
             "batch_real_per_class=256）；第二项是辅助的 teacher-pool prototype matching"
             "（6 架构 × 10 epoch checkpoint 池，特征按各视角真实数据 mean/std 标准化，"
             "距离按特征维归一化），经 ema_tanh 平衡（np_balance）。"
             "L_total = L_DM + lambda_np * L_NP_balanced，λ ∈ {5.0, 1.0, 0.2}。",
        result="当前最佳：HDBSCAN 聚类 + greedy 匹配 λ=1 → 50.66±0.26（DM 49.26±0.91，+1.40）。",
        notes=[
            "聚类方式消融：kmeans / 递归二分 HDBSCAN（强制每类 IPC=10 簇）/ hdbscan_natural（每类 1-3 个自然簇，变长 list 缓存）。",
            "分配模式：greedy（一一匹配）与 random（均匀随机、可重复、无配额）；random 已超 DM，收益不依赖 greedy 结构。",
            "λ=5 在各变体下均塌缩（44-47），健康区间为 λ ∈ {1.0, 0.2}。",
            "注意 CAPM 不走统一 registry，专用入口 scripts/run_capm.py；init=medoid 与 hdbscan_natural 不兼容（已加显式报错）。",
        ],
    ),
    dict(
        name="dm_pool_oracle_centroid", family="diag", kind="distiller",
        impl="method/distribution_matching.py", config="config/methods/dm_pool_oracle_centroid.yaml",
        runner=".venv/bin/python scripts/run_method.py --method dm_pool_oracle_centroid --config config/methods/dm_pool_oracle_centroid.yaml",
        title="DM + Pool 测试质心（oracle 诊断）",
        desc="DM 基础上加入 frozen embedding pool 的测试集质心匹配项（transductive/oracle，"
             "蒸馏阶段访问测试分布，结果必须与严格 hold-out 基线分开报告）。"
             "质心缓存于 checkpoints/cache/*pool_test_centroids*。变体 dm_pool_oracle_centroid_conv "
             "使用单视角 ConvNet3IN-epoch200（即评测架构本身）。",
        result="λ5/1/0.2 = 48.89±1.12 / 49.10±0.68 / 49.50±0.57；单视角 conv 版 = 48.86±0.67 / 48.87±0.81 / 49.16±0.95。均不超 DM（49.26）。",
        notes=["曾发生 seed44 NaN 事故：合成图未钳制导致梯度尖刺；现已每步钳回合法归一化区间（dataset_info 携带 mean/std）。"],
    ),
    dict(
        name="dm_qwen_vl_oracle_centroid", family="diag", kind="distiller",
        impl="method/dm_qwen_vl_oracle_centroid.py",
        config="config/methods/dm_qwen_vl_oracle_centroid.yaml",
        runner=".venv/bin/python scripts/run_method.py --method dm_qwen_vl_oracle_centroid --config config/methods/dm_qwen_vl_oracle_centroid.yaml",
        title="DM + Qwen Task-Specific Loss（oracle）",
        desc="官方 DM 加冻结 Qwen3-VL-Embedding 类质心约束。测试集目标质心属于 "
             "test-informed/oracle 诊断；支持 nearest-to-centroid 初始化、2×2 同类完整图 "
             "mosaic，以及官方 2B/8B embedding 尺寸消融。",
        result="第二次指导会议后的新矩阵尚未运行，不填写预测结果。",
        notes=[
            "论文术语使用 Task-Specific Loss；qwen_oracle 是兼容既有缓存/日志的工程字段。",
            "2×2 mosaic 的真实预算是 source IPC40，不得报告为 IPC10。",
            "详细说明见 docs/SECOND_MEETING_IMPLEMENTATION.md。",
        ],
    ),
    dict(
        name="rded", family="dist", kind="distiller",
        impl="method/rded.py", config="config/methods/rded.yaml",
        runner=".venv/bin/python scripts/run_method.py --method rded --config config/methods/rded.yaml",
        title="RDED（官方选择基线）",
        desc="严格加载官方 CIFAR Conv3 observer，对每类候选做多 crop 评分、排序和 "
             "position-major 组合，并只物化一次官方 JPEG 保存/解码边界。"
             "统一 CADM evaluator 与 RDED 论文 retraining evaluator 分离。",
        result="新正式 3-seed 结果待跑。",
        notes=["observer checkpoint strict=True 加载并记录 SHA-256；缺失时直接失败。"],
    ),
    dict(
        name="dm_rded", family="dist", kind="distiller",
        impl="method/rded.py", config="config/methods/dm_rded.yaml",
        runner=".venv/bin/python scripts/run_method.py --method dm_rded --config config/methods/dm_rded.yaml",
        title="DM + RDED 初始化",
        desc="只用严格 RDED selection 替换 DM 的初始图；后续随机网络、真实采样、"
             "DiffAugment、SGD、clamp 与官方 DM 相同。",
        result="新正式 3-seed 结果待跑。", notes=[],
    ),
    dict(
        name="dm_global_mean", family="dist", kind="distiller",
        impl="method/distribution_matching.py", config="config/methods/dm_global_mean.yaml",
        runner=".venv/bin/python scripts/run_method.py --method dm_global_mean --config config/methods/dm_global_mean.yaml",
        title="DM Global Mean（消融）",
        desc="保持 class-balanced 真实采样，但把 class-wise sum 替换为一个全局均值匹配；"
             "允许类间误差抵消，仅作为老师提出的机制消融。",
        result="新正式 3-seed 结果待跑。", notes=[],
    ),
    dict(name="random", family="coreset", kind="selector", impl="method/coreset_baselines.py",
         config="config/methods/random.yaml",
         runner=".venv/bin/python scripts/run_method.py --method random --config config/methods/random.yaml",
         title="Random（均匀随机选择）", desc="每类均匀随机抽取 IPC 个真实样本，作为所有方法的下界参照。",
         result="26.49±1.17（3-seed 协议）。", notes=[]),
    dict(name="herding", family="coreset", kind="selector", impl="method/coreset_baselines.py",
         config="config/methods/herding.yaml",
         runner=".venv/bin/python scripts/run_method.py --method herding --config config/methods/herding.yaml",
         title="Herding", desc="经典 herding coreset：按特征均值贪心挑选样本。",
         result="修正版（results_v2）30.17±0.61，对齐官方 31.6±0.7；旧实现 11.80±2.46 已废弃。",
         notes=["v1 低于 random 系实现问题，修正版已对齐官方。"]),
    dict(name="kcenter", family="coreset", kind="selector", impl="method/coreset_baselines.py",
         config="config/methods/kcenter.yaml",
         runner=".venv/bin/python scripts/run_method.py --method kcenter --config config/methods/kcenter.yaml",
         title="k-Center Greedy", desc="贪心 k-center 覆盖式样本选择。注册别名：k-center / k_center。",
         result="21.07±2.83（官方表格数值 14.7±0.7 本身异常）。", notes=[]),
    dict(name="dc", family="grad", kind="distiller", impl="method/gradient_matching.py",
         config="config/methods/dc.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dc --config config/methods/dc.yaml",
         title="DC（Gradient Matching）", desc="Dataset Condensation 原始梯度匹配：合成数据上训练的梯度与真实数据梯度逐步匹配。",
         result="44.83±0.94，对齐官方 44.9±0.5。", notes=[]),
    dict(name="dsa", family="grad", kind="distiller", impl="method/gradient_matching.py",
         config="config/methods/dsa.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dsa --config config/methods/dsa.yaml",
         title="DSA（Differentiable Siamese Augmentation）", desc="梯度匹配 + 对真实/合成数据施加同一可微增强。",
         result="50.99±0.72（官方 52.1±0.5，-1.1）。", notes=[]),
    dict(name="dcc", family="grad", kind="distiller", impl="method/gradient_matching.py",
         config="config/methods/dcc.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dcc --config config/methods/dcc.yaml",
         title="DCC（Dataset Condensation with Contrastive signals）", desc="梯度匹配加入对比信号。",
         result="48.31±0.79（官方 49.4±0.5，-1.1）。", notes=[]),
    dict(name="dsac", family="grad", kind="distiller", impl="method/gradient_matching.py",
         config="config/methods/dsac.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dsac --config config/methods/dsac.yaml",
         title="DSAC（DSA + DCC 组合）", desc="DCC 与 DSA 增强的组合变体。",
         result="50.83±0.65（官方表无此格）。", notes=[]),
    dict(name="dm", family="dist", kind="distiller", impl="method/distribution_matching.py",
         config="config/methods/dm.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dm --config config/methods/dm.yaml",
         title="DM（Distribution Matching）", desc="随机冻结编码器特征空间中的类均值分布匹配；本仓库的核心参照基线。",
         result="49.26±0.91（3-seed 协议；CAPM 的对比锚点）。", notes=[]),
    dict(name="idm", family="dist", kind="distiller", impl="method/idm.py",
         config="config/methods/idm.yaml",
         runner=".venv/bin/python scripts/run_method.py --method idm --config config/methods/idm.yaml",
         title="IDM（Improved Distribution Matching）", desc="本地实现为裸分布匹配。与论文差距已定位：缺官方组件 tiled 4×16x16 增强初始化 + number_sign_augment、accuracy 加权 syn_ce 项、queue-net 动量/weight_decay。",
         result="50.47±1.08（官方 58.6±0.1，-8.1）；修正版重跑进行中。", notes=[]),
    dict(name="iid", family="dist", kind="distiller", impl="method/iid.py",
         config="config/methods/iid.yaml",
         runner=".venv/bin/python scripts/run_method.py --method iid --config config/methods/iid.yaml",
         title="IID（Inter-sample & Inter-feature Relations）", desc="利用样本间与特征间关系的分布匹配。",
         result="修正版（results_v2）59.37±0.16，对齐官方 59.9±0.1；旧实现 48.26±1.26 已废弃。", notes=[]),
    dict(name="m3d", family="dist", kind="distiller", impl="method/distribution_matching.py",
         config="config/methods/m3d.yaml",
         runner=".venv/bin/python scripts/run_method.py --method m3d --config config/methods/m3d.yaml",
         title="M3D（Maximum Mean Discrepancy）", desc="多核 MMD 最小化的分布匹配：一个冻结随机编码器服务 ipm 个连续迭代，每类独立优化步，合成图经 IDC 风格 factor 解码器扩展。",
         result="修正版（results_v2）55.88±0.60（官方 63.5±0.2，仍 -7.6）；旧实现 41.37±0.28 已废弃。", notes=[]),
    dict(name="dsdm", family="dist", kind="distiller", impl="method/dsdm.py",
         config="config/methods/dsdm.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dsdm --config config/methods/dsdm.yaml",
         title="DSDM（Diversified Semantic Distribution Matching）", desc="多样化语义分布匹配。",
         result="修正版重跑排队中（fixed_q_gpu0b）。", notes=[]),
    dict(name="dance", family="dist", kind="distiller", impl="method/dance.py",
         config="config/methods/dance.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dance --config config/methods/dance.yaml",
         title="DANCE（Dual-View Distribution Alignment）", desc="双视角分布对齐。依赖 scripts/train_dance_models.py 预训模型。",
         result="统一协议基线队列已完成（见 roadmap 主表）。", notes=[]),
    dict(name="cafe", family="feat", kind="distiller", impl="method/cafe.py",
         config="config/methods/cafe.yaml",
         runner=".venv/bin/python scripts/run_method.py --method cafe --config config/methods/cafe.yaml",
         title="CAFE（Learning to Condense by Aligning Features）", desc="按官方实现复刻的特征对齐蒸馏（github.com/kaiwang960112/CAFE）。",
         result="v1 39.92±0.74（官方 46.3±0.6，-6.4）；修正版重跑进行中。", notes=[]),
    dict(name="cafe_dsa", family="feat", kind="distiller", impl="method/cafe.py",
         config="config/methods/cafe_dsa.yaml",
         runner=".venv/bin/python scripts/run_method.py --method cafe_dsa --config config/methods/cafe_dsa.yaml",
         title="CAFE + DSA", desc="CAFE 特征对齐叠加 DSA 可微增强。注册别名：cafe+dsa / cafe-dsa。",
         result="v1 46.83±0.62；修正版重跑排队中。", notes=[]),
    dict(name="datadam", family="feat", kind="distiller", impl="method/datadam.py",
         config="config/methods/datadam.yaml",
         runner=".venv/bin/python scripts/run_method.py --method datadam --config config/methods/datadam.yaml",
         title="DataDAM（Attention Matching）", desc="基于注意力匹配的高效蒸馏。",
         result="v1 39.96±1.96。", notes=[]),
    dict(name="idc", family="param", kind="distiller", impl="method/idc.py",
         config="config/methods/idc.yaml",
         runner=".venv/bin/python scripts/run_method.py --method idc --config config/methods/idc.yaml",
         title="IDC（Efficient Synthetic-Data Parameterization）", desc="多格式（multi-formation）合成数据参数化 + 轨迹匹配。",
         result="v1 46.30±0.55。", notes=[]),
    dict(name="dream", family="param", kind="distiller", impl="method/idc.py",
         config="config/methods/dream.yaml",
         runner=".venv/bin/python scripts/run_method.py --method dream --config config/methods/dream.yaml",
         title="DREAM（Representative Matching）", desc="高效代表性匹配蒸馏（与 IDC 同文件实现）。",
         result="统一协议基线队列已完成（见 roadmap 主表）。", notes=[]),
    dict(name="wmdd", family="ot", kind="distiller", impl="method/wmdd.py",
         config="config/methods/wmdd.yaml",
         runner=".venv/bin/python scripts/run_method.py --method wmdd --config config/methods/wmdd.yaml",
         title="WMDD（Wasserstein Metric）", desc="基于 Wasserstein 度量的数据集蒸馏。",
         result="v1 22.58±1.06。", notes=[]),
    dict(name="optical", family="ot", kind="distiller", impl="method/optical.py",
         config="config/methods/optical.yaml",
         runner=".venv/bin/python scripts/run_method.py --method optical --config config/methods/optical.yaml",
         title="OPTICAL（OT Contribution Allocation）", desc="在分布匹配之上做最优传输贡献分配。",
         result="v1 49.29±0.43。", notes=[]),
    dict(name="ncfm", family="latent", kind="distiller", impl="method/ncfm.py",
         config="config/methods/ncfm.yaml",
         runner=".venv/bin/python scripts/run_method.py --method ncfm --config config/methods/ncfm.yaml",
         title="NCFM（Neural Characteristic Function Matching）", desc="官方 NCFM 蒸馏循环。需要 scripts/train_ncfm_pool.py / train_checkpoint_pool.py 预训 embedder（含 ConvNet_epoch20.pt）。",
         result="无增强纯口径由 capm_noaug 分支负责（见 capm_noaug/AGENTS.md）。", notes=[]),
]

# ---------------------------------------------------------------------------
# 结果表（数据：TRIAL_LOG.md 2026-08-22 快照）
# ---------------------------------------------------------------------------

MAIN_TABLE = {
    "title": "主结果（CIFAR-10 IPC10，ConvNet3IN，3-seed 协议 mean±std）",
    "headers": ["方法", "mean±std", "说明"],
    "rows": [
        ["random", "26.49±1.17", "下界"],
        ["dm", "49.26±0.91", "核心参照基线"],
        ["capm（kmeans greedy λ1）", "48.66±0.74", "首个 DM-first CAPM"],
        ["capm（hdbscan greedy λ1）", "50.66±0.26", "当前最佳，+1.40 vs DM"],
        ["capm（hdbscan random λ1）", "50.51±0.48", "random 分配同样有效"],
        ["真实数据上界", "87.96±0.20", "full real data upper bound"],
    ],
}

ABLATION_TABLE = {
    "title": "CAPM 消融（λ × 变体，random/greedy 为合成图→质心分配模式）",
    "headers": ["变体", "λ=5.0", "λ=1.0", "λ=0.2"],
    "rows": [
        ["kmeans · random", "47.59±0.47", "50.31±0.44", "49.90±0.96"],
        ["kmeans · greedy", "—", "48.66±0.74", "—"],
        ["hdbscan · random", "44.10±1.01", "50.51±0.48", "50.30±0.37"],
        ["hdbscan · greedy", "44.36±0.65", "50.66±0.26", "50.06±0.17"],
        ["hdbscan_natural · random", "43.42±0.45", "50.12±0.48", "50.11±0.10"],
        ["ep100 单 checkpoint 池 · random", "45.12±0.38", "49.93±0.79", "50.05±0.57"],
        ["DSA 重训池 · random", "46.10±0.25", "49.60±0.57", "49.26±0.54"],
        ["DSA 池 + hdbscan · random", "45.93±0.82", "48.93±0.94", "49.44±0.62"],
        ["pool 测试质心（oracle 诊断）", "48.89±1.12", "49.10±0.68", "49.50±0.57"],
    ],
}

BASELINE_TABLE = {
    "title": "官方 baseline 复现（统一 3-seed 协议；修正版 = results_v2 修正实现重跑）",
    "headers": ["方法", "本仓库 v1", "修正版 v2", "官方论文", "结论"],
    "rows": [
        ["dc", "44.83±0.94", "—", "44.9±0.5", "对齐"],
        ["dsa", "50.99±0.72", "—", "52.1±0.5", "-1.1"],
        ["dcc", "48.31±0.79", "—", "49.4±0.5", "-1.1"],
        ["dsac", "50.83±0.65", "—", "—", "DCC+DSA 组合"],
        ["cafe", "39.92±0.74", "重跑中", "46.3±0.6", "-6.4"],
        ["cafe_dsa", "46.83±0.62", "排队", "—", ""],
        ["datadam", "39.96±1.96", "—", "—", ""],
        ["idm", "50.47±1.08", "重跑中", "58.6±0.1", "差距已定位：缺官方组件"],
        ["iid", "48.26±1.26", "59.37±0.16", "59.9±0.1", "修正版对齐"],
        ["m3d", "41.37±0.28", "55.88±0.60", "63.5±0.2", "修正版仍 -7.6"],
        ["optical", "49.29±0.43", "—", "—", ""],
        ["wmdd", "22.58±1.06", "—", "—", ""],
        ["idc", "46.30±0.55", "—", "—", ""],
        ["herding", "11.80±2.46", "30.17±0.61", "31.6±0.7", "修正版对齐"],
        ["kcenter", "21.07±2.83", "—", "14.7±0.7", "官方数值本身异常"],
    ],
}

PHASES = [
    ("阶段 1 · 统一框架", "所有方法注册进统一 registry（registry/methods.py），统一入口 "
     "scripts/run_method.py，统一产物 artifact.pt + meta.json（results/{method}/{dataset}_ipc{ipc}_seed{seed}/）。"
     "CAPM 因流程特殊保留专用入口 scripts/run_capm.py。"),
    ("阶段 2 · DM-first CAPM 主实验（已完成）", "dm / random / capm × seeds {42,43,44}，eval.repeats=1，"
     "方差来自三个完整 pipeline seed。确立 DM=49.26±0.91 参照与 CAPM 基本盘。"),
    ("阶段 3 · NP 项消融（已完成）", "λ 网格 {5.0, 1.0, 0.2}；greedy vs random 分配；kmeans vs 递归二分 HDBSCAN "
     "vs HDBSCAN-natural；pool 构成（ep100 单 checkpoint、DSA 重训池）。结论：λ=5 塌缩；λ∈{1.0,0.2} 健康；"
     "random 分配已超 DM；强制 IPC=10 簇不逊于自然簇数；当前最佳 hdbscan greedy λ1 = 50.66±0.26。"),
    ("阶段 4 · 官方 baseline 复现与修正（进行中）", "统一协议下 idm/iid/m3d/cafe/herding 低于原论文；"
     "修正版重跑（results_v2 + run_baselines_fixed_queue.sh）中 herding/iid 已对齐官方，m3d +14.5 后仍 -7.6；"
     "cafe/idm/cafe_dsa/dsdm 排队。IDM 差距定位为缺 tiled aug init、syn_ce、net_decay。"),
    ("阶段 5 · 汇总与写作（下一步）", "补齐修正版 baseline，合并主表（ ours vs 官方），"
     "整理 CAPM 消融结论，进入论文撰写。真实数据上界 87.96±0.20，IPC10 仍有 ~37 点空间。"),
]

CSS = """
:root{--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--accent:#0969da;--bg:#ffffff;--soft:#f6f8fa;}
*{box-sizing:border-box;}
body{font-family:-apple-system,"Segoe UI","Noto Sans SC","PingFang SC",sans-serif;color:var(--fg);
background:var(--bg);margin:0;line-height:1.65;}
.wrap{max-width:980px;margin:0 auto;padding:32px 20px 64px;}
h1{font-size:1.7rem;border-bottom:2px solid var(--line);padding-bottom:.3em;}
h2{font-size:1.25rem;margin-top:2em;border-bottom:1px solid var(--line);padding-bottom:.2em;}
h3{font-size:1.05rem;margin-top:1.4em;}
a{color:var(--accent);text-decoration:none;} a:hover{text-decoration:underline;}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--soft);
border-radius:6px;font-size:.9em;}
code{padding:.15em .4em;} pre{padding:12px 14px;overflow-x:auto;border:1px solid var(--line);}
table{border-collapse:collapse;width:100%;margin:1em 0;font-size:.92rem;}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top;}
th{background:var(--soft);}
.muted{color:var(--muted);}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:.78rem;background:var(--soft);
border:1px solid var(--line);color:var(--muted);margin-right:6px;}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px;margin:1em 0;}
.card{border:1px solid var(--line);border-radius:8px;padding:12px 14px;background:var(--bg);}
.card h3{margin:0 0 4px;font-size:1rem;}
.card p{margin:4px 0 0;font-size:.86rem;color:var(--muted);}
.nav{margin:14px 0;font-size:.92rem;}
.phase{border-left:3px solid var(--accent);padding:4px 14px;margin:14px 0;background:var(--soft);border-radius:0 6px 6px 0;}
ul{padding-left:1.4em;}
footer{margin-top:3em;padding-top:1em;border-top:1px solid var(--line);color:var(--muted);font-size:.82rem;}
"""


def esc(s):
    return html.escape(str(s), quote=True)


def render_table(t):
    out = [f"<h2>{esc(t['title'])}</h2>", "<table>", "<tr>" +
           "".join(f"<th>{esc(h)}</th>" for h in t["headers"]) + "</tr>"]
    for row in t["rows"]:
        out.append("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def page(title, body, rel_css):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · CADM/CAPM Roadmap</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
{body}
<footer>由 <code>scripts/gen_roadmap_docs.py</code> 生成；数据源：HANDOFF.md / TRIAL_LOG.md（2026-08-22 快照）。</footer>
</div>
</body>
</html>
"""


def method_href(m):
    return f"docs/methods/{m['name']}.html"


def render_index():
    by_family = {}
    for m in METHODS:
        by_family.setdefault(m["family"], []).append(m)

    parts = [
        "<h1>CADM/CAPM 实现 Roadmap 总览</h1>",
        '<p class="muted">数据集蒸馏研究仓库 · 主 benchmark：CIFAR-10, IPC=10, 评测架构 ConvNet3IN · '
        '协议：seeds {42,43,44}，eval.repeats=1，mean±std 聚合自三个 pipeline seed。'
        '权威状态见 <code>HANDOFF.md</code> / <code>TRIAL_LOG.md</code>，协作约束见 <code>AGENTS.md</code>。</p>',
        "<h2>Roadmap 阶段</h2>",
    ]
    for title, text in PHASES:
        parts.append(f'<div class="phase"><strong>{esc(title)}</strong><br>{esc(text)}</div>')

    parts.append(render_table(MAIN_TABLE))
    parts.append(render_table(ABLATION_TABLE))
    parts.append(render_table(BASELINE_TABLE))

    parts.append("<h2>方法索引（点击进入子页面）</h2>")
    fam_names = dict(FAMILIES)
    for fam_key, fam_label in FAMILIES:
        ms = by_family.get(fam_key)
        if not ms:
            continue
        parts.append(f"<h3>{esc(fam_label)}</h3>")
        parts.append('<div class="cards">')
        for m in ms:
            parts.append(
                f'<div class="card"><h3><a href="{method_href(m)}">{esc(m["title"])}</a></h3>'
                f'<p><span class="badge">{esc(m["kind"])}</span><code>{esc(m["name"])}</code></p>'
                f"<p>{esc(m['result'] or '')}</p></div>"
            )
        parts.append("</div>")

    parts.append("<h2>快速命令</h2>")
    parts.append("<pre>.venv/bin/python -m pytest tests/ -q\n"
                 ".venv/bin/python scripts/run_method.py --method dm --config config/methods/dm.yaml\n"
                 ".venv/bin/python scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml</pre>")
    return page("总览", "\n".join(parts), "roadmap")


def render_method(m, siblings):
    back = '<p class="nav">← <a href="../../roadmap.html">返回 Roadmap 总览</a></p>'
    body = [back, f"<h1>{esc(m['title'])}</h1>"]
    body.append(
        f'<p><span class="badge">{esc(m["kind"])}</span>'
        f'<span class="badge">注册名 <code>{esc(m["name"])}</code></span></p>'
    )
    body.append("<table>")
    body.append(f'<tr><th>实现文件</th><td><code>{esc(m["impl"])}</code></td></tr>')
    body.append(f'<tr><th>配置</th><td><code>{esc(m["config"])}</code></td></tr>')
    body.append(f'<tr><th>运行</th><td><code>{esc(m["runner"])}</code></td></tr>')
    body.append("</table>")
    body.append(f"<h2>方法说明</h2><p>{esc(m['desc'])}</p>")
    if m.get("result"):
        body.append(f"<h2>结果 / 状态</h2><p>{esc(m['result'])}</p>")
    if m.get("notes"):
        body.append("<h2>备注</h2><ul>" +
                    "".join(f"<li>{esc(n)}</li>" for n in m["notes"]) + "</ul>")
    sib = [s for s in siblings if s["name"] != m["name"]]
    if sib:
        body.append("<h2>同族方法</h2><ul>" +
                    "".join(f'<li><a href="{s["name"]}.html">{esc(s["title"])}</a></li>'
                            for s in sib) + "</ul>")
    body.append(back)
    return page(m["name"], "\n".join(body), f"docs/methods/{m['name']}")


def main():
    METHOD_DIR.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(render_index(), encoding="utf-8")
    by_family = {}
    for m in METHODS:
        by_family.setdefault(m["family"], []).append(m)
    for m in METHODS:
        (METHOD_DIR / f"{m['name']}.html").write_text(
            render_method(m, by_family[m["family"]]), encoding="utf-8")
    print(f"wrote {INDEX}")
    print(f"wrote {len(METHODS)} method pages under {METHOD_DIR}")


if __name__ == "__main__":
    main()
