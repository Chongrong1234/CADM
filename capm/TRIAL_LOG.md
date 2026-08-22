# Trial Log

## Goal
Make CAPM first-term behavior match standard DM, and keep the teacher-pool centroid/prototype term as an auxiliary regularizer.

## Current Canonical CAPM

Config:
- `config/methods/capm_cifar10_ipc10.yaml`

Loss:
- `L_total = L_DM + lambda_np * L_NP`
- `L_DM`: standard DM class-mean matching in a fresh random frozen `ConvNet3IN`.
- `L_NP`: teacher-pool prototype matching, auxiliary only.
- Balanced version uses `ema_tanh` to scale/cap NP relative to DM.

Main settings:
- Dataset: CIFAR-10
- IPC: 10
- Pipeline seeds: `42, 43, 44`
- Evaluation: `repeats=1` inside each pipeline seed
- Distill iterations: 20000
- Init: cluster (2026-08-23: per-class clusters in well-trained ConvNet3IN-epoch200
  embedding from `target_archs_official`; each synthetic image starts at the medoid
  of a uniformly sampled, with-replacement cluster center; previously real images)
- Optimizer: Adam, image LR 0.01 (2026-08-23: switched from SGD lr=1.0 momentum=0.5;
  Adam lr needs a short-pilot sanity check before full queues)
- DiffAugment: official, `color_crop_cutout_flip_scale_rotate`
- Real batch per class: 256
- Loss reduction: sum

## Current Protocol

Protocol:
- The old one-seed / repeated-eval protocol is stopped.
- All configs now use `eval.repeats: 1`.
- Variance/std should come from three full pipeline seeds, not 20 eval repeats on the same synthetic set.

2026-08-19 unification:
- Every NP/prototype/centroid term now always uses the same augmented synthetic view as the DM branch, computed in the view's normalized feature space. The legacy no-augment NP path (`np_augment` toggle) was removed.
- The legacy random-network `dm_oracle_centroid` was removed; `dm_pool_oracle_centroid` (test centroids from the frozen embedding pool, cached in `checkpoints/cache/*pool_test_centroids*`) is the only DM+评测中心 implementation.
- CAPM `prototype_matching` gained a `random` mode: uniform random synthetic→centroid assignment with replacement, no one-to-one matching (control for greedy matching).

Pipeline script:
- `scripts/run_current_pipeline_3seed.sh`

Run status:
- Main 3-seed DM/random/CAPM queue completed.
- Seeds: `42,43,44`.
- Logs: `/root/autodl-tmp/CADM_logs/pipeline_3seed`.

Runtime optimization notes:
- DM/CAPM now cache real training tensors by class on the target device and sample via tensor indexing.
- Evaluation now skips intermediate test-set scans and tests only at the final epoch.
- This required deleting old partial logs/results and restarting the workers.

Experiment set:
- `dm`
- `random`
- `capm_dmfirst_l100_bal`: `lambda_np=1.0`, balance on
- (2026-08-19) The `lambda_np=0.25 / 0.01 / 2.0` sweep results were deleted per user request (disk artifacts, logs, and sheet rows); the canonical lambda grid is now {5.0, 1.0, 0.2}.

Active experiments (2026-08-19):
- `dm_pool_oracle_centroid`: lambda ∈ {5.0, 1.0, 0.2} × seeds {42,43,44}, logs `/root/autodl-tmp/CADM_logs/pool_oracle_centroid`, script `scripts/run_pool_oracle_centroid_3seed.sh`. COMPLETE:
  - λ=5.0: 47.66 / 49.85 / 49.16 → 48.89 ± 1.12
  - λ=1.0: 48.37 / 49.71 / 49.23 → 49.10 ± 0.68
  - λ=0.2: 48.86 / 49.97 / 49.67 → 49.50 ± 0.57
  - seed44 of λ=5/λ=1 NaN'd mid-distill (no image clamping; gradient spike at ~iter 10k). Fixed: synthetic images are now clamped to the valid normalized range every step (dataset_info carries mean/std), plus a non-finite-loss step skip; reruns with the fix succeeded (49.16 / 49.23, artifacts in valid range). NaN logs archived as `*.nan_failed`.
  - Readout: pool test centroids do not beat plain DM (49.26) at any lambda; λ=0.2 is closest (-0.24... +0.24).
- `capm_dmfirst_nprandom_l{500,100,020}_bal`: CAPM with `prototype_matching=random`, lambda_np ∈ {5.0, 1.0, 0.2} × seeds {42,43,44}, balance on. Logs `/root/autodl-tmp/CADM_logs/nprandom_3seed`, script `scripts/run_capm_nprandom_3seed.sh`. COMPLETE:
  - λ=5.0: 47.22 / 48.12 / 47.42 → 47.59 ± 0.47
  - λ=1.0: 49.82 / 50.43 / 50.67 → 50.31 ± 0.44 (+1.05 vs DM)
  - λ=0.2: 48.79 / 50.38 / 50.52 → 49.90 ± 0.96 (+0.64 vs DM)
  - Readout: random synthetic→centroid assignment (no one-to-one matching) already beats DM at λ=1; the NP gain does not depend on the greedy matching structure.
- `dm_pool_oracle_centroid_conv`: single-view pool = ConvNet3IN-epoch200 (the eval architecture itself), config `config/methods/dm_pool_oracle_centroid_conv.yaml`, lambda ∈ {5.0, 1.0, 0.2} × seeds {42,43,44}. Logs `/root/autodl-tmp/CADM_logs/pool_oracle_centroid_conv`, results `results/dm_pool_oracle_centroid_conv_*`. COMPLETE:
  - λ=5.0: 48.09 / 49.29 / 49.21 → 48.86 ± 0.67
  - λ=1.0: 47.95 / 49.45 / 49.22 → 48.87 ± 0.81
  - λ=0.2: 48.08 / 49.87 / 49.52 → 49.16 ± 0.95
  - Readout: even with the eval architecture itself as the only pool view, test centroids do not beat plain DM (49.26); best is λ=0.2 at -0.10.
- `capm_hdbscan_{random,greedy}_l{500,100,020}`: clustering-function ablation — prototypes come from recursive-bisection HDBSCAN (PCA to 16 dims, leaf selection, noise folded into nearest sub-cluster, exactly IPC clusters per class, full coverage) instead of K-means. Config `config/methods/capm_cifar10_ipc10_hdbscan.yaml`, script `scripts/run_capm_hdbscan_queue.sh` (env QUEUE_GROUPS/WAIT), logs `/root/autodl-tmp/CADM_logs/hdbscan_3seed`. COMPLETE:
  - random: λ5 = 44.10±1.01 | λ1 = 50.51±0.48 | λ0.2 = 50.30±0.37
  - greedy: λ5 = 44.36±0.65 | λ1 = **50.66±0.26** (best CAPM so far, +1.40 vs DM) | λ0.2 = 50.06±0.17
  - Readout vs K-means (random 47.59/50.31/49.90; greedy λ1 48.66): at λ=1 and λ=0.2 HDBSCAN is equal-or-better (greedy λ1 +2.00, random λ0.2 +0.40); at λ=5 HDBSCAN collapses (-3.5 random), consistent with the λ-too-big pattern already seen for K-means (47.59). Clustering choice matters most where the NP term is healthy.
  - Note: a single HDBSCAN call finds only 0-3 natural density clusters per class in these embedding spaces (verified on ConvNet3 features), so plain top-k HDBSCAN is impossible; recursive bisection with a decreasing min_cluster_size floor (25→…→3) forces exactly 10 clusters. Interpreting the comparison should keep this forcing in mind.
  - 2026-08-19: the kmeans-greedy λ=5/λ=0.2 top-up runs were cancelled by the user to free GPUs for this ablation (λ=0.2 seed42 finished at 48.79, not a complete 3-seed result).
- `real_upper_convin`: full-real-data upper bound — 87.93 / 88.17 / 87.78 → **87.96 ± 0.20**. Best CAPM (50.66) is 37.3 points below; IPC10 headroom remains large.
- `capm_ep100random_l{500,100,020}`: pool-composition ablation, single epoch=100 checkpoint per arch. COMPLETE: λ5 = 45.12±0.38 | λ1 = 49.93±0.79 | λ0.2 = 50.05±0.57. Readout vs full-grid pool (K-means random 47.59 / 50.31 / 49.90): -2.47 at λ5, -0.38 at λ1, +0.15 at λ0.2 — the 10-checkpoint epoch grid gives a small gain at moderate λ; a single mid-training checkpoint carries most of the pool value.
- `dsa_embedder_pool`: DSA-retrained pool complete (final-snapshot test_top1 ≈ 81.8 vs ~84 unaugmented).
- `capm_dsapool_random_l{500,100,020}`: DSA-pool K-means. COMPLETE: λ5 = 46.10±0.25 | λ1 = 49.60±0.57 | λ0.2 = 49.26±0.54. Readout vs official pool (same K-means random recipe): -1.49 / -0.71 / -0.64 — DSA-trained embedders are consistently worse at every λ; augmentation invariance makes class features more single-blob and the prototypes less informative.
- `capm_dsapoolhdb_random_l{500,100,020}`: DSA-pool × HDBSCAN. COMPLETE: λ5 = 45.93±0.82 | λ1 = 48.93±0.94 | λ0.2 = 49.44±0.62. Readout: consistent with the two factors stacking — DSA pool hurts at moderate λ, HDBSCAN does not rescue it (vs official+HDBSCAN 50.51 at λ1, -1.58).

Active experiments (2026-08-21):
- `ncfm_noaug`: NCFM baseline with no augmentation anywhere (distill `dsa: false`, eval `augment_train: false`), seeds {42,43,44}, config `config/methods/ncfm_noaug.yaml` (registered in `method/ncfm.py`), logs `/root/autodl-tmp/CADM_logs/ncfm_noaug_3seed`, tmux `ncfm_noaug_q_gpu0`. Required training the missing `ConvNet_epoch20.pt` embedder checkpoint first (also unblocks the `ncfm` entry in the baseline sweep). RUNNING.
- `capm_hdbnat_random_l{500,100,020}`: HDBSCAN-natural CAPM — single HDBSCAN call per class decides the cluster count (no forced IPC=10; measured 1-3 natural clusters per class in these embedding spaces), noise folded to nearest centroid, all-noise fallback = one whole-class cluster; synthetic→centroid assignment is uniform random with replacement, no per-centroid quota. Variable-length per-class prototype lists in the cache. Config `config/methods/capm_cifar10_ipc10_hdbscan_natural.yaml`, logs `/root/autodl-tmp/CADM_logs/hdbnat_3seed`, tmux `hdbnat_q_gpu1`, 3λ × 3seed. RUNNING.
- IDM gap diagnosis (2026-08-21, no code change): local IDM 50.47±1.08 vs paper ~58.6 explained by missing official components — `--aug` tiled 4×16x16 init + number_sign_augment (4× effective samples), `--syn_ce --ce_weight 0.5` (accuracy-weighted synthetic CE term), and queue-net momentum/weight_decay (`--net_decay`). Local `method/idm.py` implements bare distribution matching only.

Oracle diagnostic (superseded):
- Old `dm_oracle_centroid` (random-network test batches) results below are kept for reference only; the method was removed in favor of `dm_pool_oracle_centroid`.

## Completed / Reference Results

Current 3-seed protocol, `ConvNet3IN`, one evaluation per pipeline seed:

| Method | Seed 42 | Seed 43 | Seed 44 | Mean | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random` | 26.61 | 27.60 | 25.27 | 26.49 | 1.17 |
| `dm` | 48.24 | 49.99 | 49.54 | 49.26 | 0.91 |
| `capm_dmfirst_l100_bal` | 48.02 | 49.47 | 48.49 | 48.66 | 0.74 |
| `dm_oracle_centroid_l100` | 49.24 | 50.06 | 49.71 | 49.67 | 0.41 |

(2026-08-19) `capm_dmfirst_l025_bal` (49.03±0.96) and `capm_dmfirst_l001_bal` (49.26±0.84) rows were removed with their artifacts per user request; kept here as historical note only.

Readout:
- DM + eval/test centroid loss is `+0.41` over the current DM mean under the same 3-seed protocol.
- The gain is modest but directionally consistent across seeds relative to seed42 DM and close to or above the DM mean for seed43/44.
- Because this experiment accesses test/eval images during distillation, report it separately from strict hold-out baselines.

- Official DM baseline on `ConvNet3IN`, 20 repeats: `48.97 +/- 0.65`.
- DC baseline on `ConvNet3IN`, 20 repeats: `45.2055 +/- 0.5936`.

Baseline protocol note:
- The old broad baseline queue was stopped and its records were deleted.
- Do not use the old seed42 + 20-repeat baseline records for current comparison.
- Re-run baselines through the 3-seed pipeline only.

(2026-08-21) HDBSCAN natural-cluster-count (hdbnat) ablation, random assignment, `np_balance` on:

| Method | Seed 42 | Seed 43 | Seed 44 | Mean | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: |
| `capm_hdbnat_random_l500` | 43.94 | 43.11 | 43.21 | 43.42 | 0.45 |
| `capm_hdbnat_random_l100` | 49.66 | 50.08 | 50.61 | 50.12 | 0.48 |
| `capm_hdbnat_random_l020` | 50.08 | 50.22 | 50.02 | 50.11 | 0.10 |

(2026-08-21) Official-baseline reproduction, strict 3-seed pipeline (sheet rows 47-62). Ours vs base.PNG (CIFAR-10 IPC10):

| Method | Ours | Official | Note |
| --- | ---: | ---: | --- |
| `dc` | 44.83±0.94 | 44.9±0.5 | match |
| `dsa` | 50.99±0.72 | 52.1±0.5 | -1.1 |
| `dcc` | 48.31±0.79 | 49.4±0.5 | -1.1 |
| `dsac` | 50.83±0.65 | — | DCC+DSA combo |
| `cafe` | 39.92±0.74 | 46.3±0.6 | -6.4 |
| `cafe_dsa` | 46.83±0.62 | — | |
| `datadam` | 39.96±1.96 | — | |
| `idm` | 50.47±1.08 | 58.6±0.1 | -8.1 |
| `iid` | 48.26±1.26 | 59.9±0.1 | -11.6 |
| `m3d` | 41.37±0.28 | 63.5±0.2 | -22, reproduction suspect |
| `optical` | 49.29±0.43 | — | |
| `wmdd` | 22.58±1.06 | — | |
| `idc` | 46.30±0.55 | — | |
| `herding` | 11.80±2.46 | 31.6±0.7 | below random, suspect |
| `kcenter` | 21.07±2.83 | 14.7±0.7 | official cell itself anomalous |

Gradient-matching family (dc/dsa/dcc/dsac) and dm land close to official; several distribution/feature-matching methods underperform their papers under our unified protocol (notably m3d, iid, idm, cafe); herding falls below random — worth a config review before citing.

(2026-08-22) Fixed-official-implementation reruns, `results_v2` + `baselines_fixed_3seed` logs, script `scripts/run_baselines_fixed_queue.sh`. Completed so far:

| Method | Seed 42 | Seed 43 | Seed 44 | Mean | Sample Std | Old (suspect) | Official |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `herding` | 30.60 | 29.47 | 30.44 | 30.17 | 0.61 | 11.80±2.46 | 31.6±0.7 |
| `iid` | 59.19 | 59.49 | 59.43 | 59.37 | 0.16 | 48.26±1.26 | 59.9±0.1 |
| `m3d` | 56.57 | 55.54 | 55.52 | 55.88 | 0.60 | 41.37±0.28 | 63.5±0.2 |

Readout: the fixed herding/iid implementations now match their official numbers; m3d improved +14.5 but remains ~7.6 below paper. Still running: `cafe` (lane A seed42→43, lane B seed44), `idm` (same lane split), then `cafe_dsa` on GPU1 and `dsdm` (fixed_q_gpu0b, waits for fixed_q_gpu0).

Reference (fixed 10 prototypes/class, recursive-bisect HDBSCAN, random): λ5 = 44.10±1.01, λ1 = 50.51±0.48, λ02 = 50.30±0.37.
Readout: natural cluster counts track the fixed-10 variant closely at the meaningful settings (λ1: -0.39; λ02: -0.19; λ5: -0.68 in the collapsed regime). Letting HDBSCAN pick the cluster count (mostly 1-3 per class per view) does not beat forcing exactly IPC prototypes.
Logs: `/root/autodl-tmp/CADM_logs/hdbnat_3seed/`; sheet: maintable rows 43-46.

## Obsolete Trial Notes

Old CAPM protocol:
- First term matched teacher-pool class means in normalized teacher embedding spaces.
- Second term matched prototypes in the same teacher pool.
- Sweep: `lambda_np = 1.0 / 0.25 / 0.01`.
- Quick results stayed near `33%`.

Conclusion:
- These results are obsolete.
- `lambda_np=0.01` did not recover DM because the first term itself was not standard DM.
- The main issue was protocol mismatch, not only NP weight scale.

## Next Readout

When a CAPM run finishes:
- Check `syn_final.pt`.
- Inspect the per-seed `ConvNet3IN` eval JSON in `/root/autodl-tmp/CADM_logs/pipeline_3seed`.
- Aggregate across seeds `42,43,44`.
- Compare against the new 3-seed DM/random runs first; old 20-repeat DM/DC numbers are historical context only.
- If a balanced setting reaches the DM range, promote it to fuller repeated validation.
