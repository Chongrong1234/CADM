"""Static guard: no-augmentation tokens must stay out of capm_noaug sources."""

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BANNED_CODE_TOKENS = [
    "diffaugment",
    "diff_augment",
    "DiffAugment",
    "dsa_strategy",
    "_augment_pair",
    "augment_train",
    "cutmix",
    "RandomCrop",
    "RandomHorizontalFlip",
]
BANNED_CONFIG_RE = re.compile(r"dsa|augment|diffaug|factor|decode", re.IGNORECASE)
# image_scheduler_factor 是 PyTorch ReduceLROnPlateau 的 factor 参数名（学习率衰减系数），
# 与已剥离的 decode/factor 图像分解机制无关，显式豁免。
CONFIG_ALLOWLIST = ("image_scheduler_factor",)

SOURCE_DIRS = ["method", "utils", "scripts", "dataset", "model", "registry", "loss"]


def _source_files():
    files = []
    for dirname in SOURCE_DIRS:
        for path in sorted((PROJECT_ROOT / dirname).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            files.append(path)
    return files


def test_banned_tokens_absent_from_source():
    violations = []
    for path in _source_files():
        text = path.read_text(encoding="utf-8")
        for token in BANNED_CODE_TOKENS:
            if token in text:
                violations.append(f"{path.relative_to(PROJECT_ROOT)}: {token}")
    assert not violations, "banned augmentation tokens found:\n" + "\n".join(violations)


def test_banned_keys_absent_from_method_configs():
    violations = []
    for path in sorted((PROJECT_ROOT / "config" / "methods").glob("*.yaml")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if BANNED_CONFIG_RE.search(stripped):
                if any(name in stripped for name in CONFIG_ALLOWLIST):
                    continue
                violations.append(f"{path.name}:{lineno}: {stripped}")
    assert not violations, "banned config keys found:\n" + "\n".join(violations)
