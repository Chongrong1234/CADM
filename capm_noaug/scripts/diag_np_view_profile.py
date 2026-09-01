"""NP 视角诊断：合成图被哪些架构视角主导？

对给定合成集（可多个），在 CAPM 教师池的每个视角（arch × checkpoint epoch）上测量：

- ``l_np``    ：逐类 greedy 原型匹配损失（生产口径，cdist²/D），衡量该视角下
                合成图离真实原型还有多远；
- ``l_dm``    ：逐类均值匹配误差，衡量全局位置；
- ``grad_norm``：L_NP 对合成图像素的梯度总范数——采样是逐视角均匀的，
                因此单次"访问"的像素梯度范数就是该视角对 NP 项的相对影响力；
- ``real_np`` ：真实参照——每类随机抽 ipc 张真实图（重复 20 次取均值）在同视角
                同原型下的 greedy 损失，作为该视角的可达尺度；
- ``sat_ratio``：l_np / real_np，>1 表示该视角下合成图比普通真实子样更"不满意"。

采样频率由设计保证均匀（Uniform(Q)），本脚本回答的是"每次影响的强度"。

用法：
    python scripts/diag_np_view_profile.py \
        --config config/methods/capm_cifar10_ipc10_hdbscan.yaml --seed 42 \
        --syn capm=results/capm/CIFAR10_ipc10_seed42/artifact.pt \
              capm_r50init=results_r50init/capm/CIFAR10_ipc10_seed42/artifact.pt \
        --out /root/autodl-tmp/CADM_noaug_logs/r50xarch/np_view_profile_seed42.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from dataset import load_dataset
from loss.capm import class_mean_loss, greedy_prototype_loss
from method.common import class_tensor_cache
from model.embedder_pool import EmbedderPool
from utils.config import load_recipe_config
from utils.profiling import nvtx_range
from utils.seed import set_seeds


def parse_args():
    p = argparse.ArgumentParser(description="CAPM NP 视角主导性诊断")
    p.add_argument("--config", required=True)
    p.add_argument("--syn", nargs="+", required=True,
                   help="name=artifact.pt 列表，artifact 含 images/labels")
    p.add_argument("--seed", type=int, default=None, help="目标缓存 seed（默认取 config.seed）")
    p.add_argument("--real-draws", type=int, default=20, help="真实参照每类抽样次数")
    p.add_argument("--out", default=None, help="JSON 输出路径")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def view_np_dm(pool, view, target, images, labels, num_classes, feature_dim):
    """单视角下合成集的 L_NP(greedy)/L_DM 值；images 需带梯度。"""
    net = pool.get(view)
    features = pool.forward_embed(net, images)
    features = (features - target["feature_mean"]) / target["feature_std"]
    np_terms, dm_terms = [], []
    for c in range(num_classes):
        fc = features[labels == c]
        np_terms.append(greedy_prototype_loss(fc, target["prototypes"][c]))
        dm_terms.append(class_mean_loss(fc, target["class_means"][c]))
    return torch.stack(np_terms).mean(), torch.stack(dm_terms).mean()


def real_reference_np(pool, view, target, class_tensors, generator, feature_dim, draws):
    """真实参照：每类随机 ipc 张真实图的 greedy 原型损失，多次抽样取均值。"""
    net = pool.get(view)
    vals = []
    with torch.no_grad():
        for _ in range(draws):
            terms = []
            for c, tensor in enumerate(class_tensors):
                picks = torch.randint(tensor.shape[0], (target["prototypes"].shape[1],),
                                      generator=generator)
                fc = pool.forward_embed(net, tensor[picks])
                fc = (fc - target["feature_mean"]) / target["feature_std"]
                terms.append(greedy_prototype_loss(fc, target["prototypes"][c]))
            vals.append(torch.stack(terms).mean())
    return torch.stack(vals).mean()


def profile_artifact(name, images, labels, pool, targets, class_tensors, num_classes,
                     generator, draws, device):
    """对单个合成集跑全部视角，返回 per-view 记录列表。"""
    records = []
    images = images.to(device)
    labels = labels.to(device)
    with nvtx_range(f"diag.profile.{name}"):
        for view in pool.views:
            view_name = pool.view_name(view)
            target = {k: v.to(device) if torch.is_tensor(v) else v
                      for k, v in targets["views"][view].items()
                      if k in ("feature_mean", "feature_std", "class_means", "prototypes")}
            feature_dim = int(target["class_means"].shape[1])
            grad_images = images.detach().clone().requires_grad_(True)
            l_np, l_dm = view_np_dm(pool, view, target, grad_images, labels,
                                    num_classes, feature_dim)
            l_np.backward()
            grad_norm = float(grad_images.grad.norm().item())
            real_np = real_reference_np(pool, view, target, class_tensors,
                                        generator, feature_dim, draws)
            records.append({
                "view": view_name,
                "arch": view_name.rsplit("_epoch", 1)[0],
                "epoch": int(view_name.rsplit("_epoch", 1)[1]),
                "feature_dim": feature_dim,
                "l_np": float(l_np.item()),
                "l_dm": float(l_dm.item()),
                "grad_norm": grad_norm,
                "real_np": float(real_np.item()),
                "sat_ratio": float(l_np.item()) / max(float(real_np.item()), 1e-12),
            })
    return records


def aggregate_by_arch(records):
    """视角记录 → 每架构聚合（10 个 epoch 视角取均值）。"""
    archs: dict = {}
    for r in records:
        archs.setdefault(r["arch"], []).append(r)
    total_grad = sum(r["grad_norm"] for r in records)
    table = []
    for arch, rows in sorted(archs.items()):
        n = len(rows)
        grad = sum(r["grad_norm"] for r in rows)
        table.append({
            "arch": arch,
            "feature_dim": rows[0]["feature_dim"],
            "l_np": sum(r["l_np"] for r in rows) / n,
            "l_dm": sum(r["l_dm"] for r in rows) / n,
            "grad_norm": grad / n,
            "grad_share": grad / max(total_grad, 1e-12),
            "real_np": sum(r["real_np"] for r in rows) / n,
            "sat_ratio": sum(r["sat_ratio"] for r in rows) / n,
        })
    return table


def print_table(name, table):
    print(f"\n=== {name}: per-arch profile (mean over 10 epoch views) ===")
    print(f"{'arch':<12} {'dim':>5} {'l_np':>8} {'l_dm':>8} {'gradN':>9} "
          f"{'grad%':>6} {'real_np':>8} {'sat×':>6}")
    for row in sorted(table, key=lambda r: -r["grad_share"]):
        print(f"{row['arch']:<12} {row['feature_dim']:>5} {row['l_np']:>8.4f} "
              f"{row['l_dm']:>8.4f} {row['grad_norm']:>9.4f} "
              f"{100 * row['grad_share']:>5.1f}% {row['real_np']:>8.4f} "
              f"{row['sat_ratio']:>6.2f}")


def main():
    args = parse_args()
    cfg = load_recipe_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seeds(seed)
    device = args.device
    channel, im_size, num_classes, _, _, _, dst_train, _ = load_dataset(
        cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))

    with nvtx_range("diag.build_pool"):
        pool = EmbedderPool(
            archs=list(cfg["pool"]["archs"]),
            checkpoint_epochs=list(cfg["pool"]["checkpoint_epochs"]),
            checkpoint_dir=cfg["pool"]["ckpt_dir"],
            dataset_name=cfg["dataset"],
            channel=channel, num_classes=num_classes, im_size=im_size,
            device=device,
        )
    cache_path = cfg["precompute"]["cache_path"].format(
        dataset=cfg["dataset"], seed=seed)
    targets = torch.load(cache_path, map_location="cpu", weights_only=True)
    class_tensors = class_tensor_cache(dst_train, num_classes, device=device)
    generator = torch.Generator().manual_seed(seed)

    result = {}
    for spec in args.syn:
        name, path = spec.split("=", 1)
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        records = profile_artifact(name, artifact["images"], artifact["labels"],
                                   pool, targets, class_tensors, num_classes,
                                   generator, args.real_draws, device)
        table = aggregate_by_arch(records)
        print_table(name, table)
        result[name] = {"per_arch": table, "per_view": records}

    out = args.out or f"np_view_profile_seed{seed}.json"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\n[diag] wrote {out}")


if __name__ == "__main__":
    main()
