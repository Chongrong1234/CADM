# capm_noaug

`/root/CADM/capm` 的严格无数据增强对照分支：9 个方法（dm, m3d, cafe, idm, iid,
dance, ncfm, capm + random selector）剥离全部增强机制（DiffAugment/DSA、
multi-formation/factor decode、partition augment、mix init、eval 增强、cutmix）。

协作者约束与使用说明见 [AGENTS.md](AGENTS.md)。解释器固定用
`/root/CADM/capm/.venv/bin/python`（本工程无独立 venv）。

```bash
cd /root/CADM/capm_noaug
/root/CADM/capm/.venv/bin/python -m pytest tests/ -q
```
