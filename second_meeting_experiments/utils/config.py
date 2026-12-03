"""分层配置加载：方法默认 YAML ← 用户 --config 覆盖 ← CLI --override key=value。

- 默认值取自 config/methods/{method}.yaml（一个方法一个文件）；
- --config 与 --override 只能修改默认文件中已存在的键，**非法键直接报错**
  （防止拼写错误静默失效）；嵌套键用点号路径（如 distill.iterations=100）；
- override 的值用 yaml.safe_load 解析（支持 int/float/bool/list/str），
  并与默认值做类型校验（int→float 可晋升，bool 严格区分于 int）；
- 返回带类型校验的 dict。cfg["dataset_info"] 为运行时由脚本注入的数据集信息
  （channel/im_size/num_classes/class_names），不允许出现在用户配置中。
"""

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import yaml

CONFIG_ROOT = Path(__file__).resolve().parent.parent / "config"
METHODS_DIR = CONFIG_ROOT / "methods"
RUNTIME_KEYS = ("dataset_info",)


class ConfigError(ValueError):
    """配置键非法或类型不匹配。"""


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件 {path} 应为键值映射")
    return data


def _type_ok(default: Any, value: Any) -> bool:
    if default is None:
        return True
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, type(default))


def _merge(defaults: Dict[str, Any], patch: Mapping[str, Any], path: str, source: str) -> None:
    """严格深合并：patch 的每个键必须已存在于 defaults，且叶子类型兼容。"""
    for key, value in patch.items():
        here = f"{path}.{key}" if path else str(key)
        if key in RUNTIME_KEYS and path == "":
            raise ConfigError(f"'{here}' 为运行时注入键，不允许出现在 {source} 中")
        if key not in defaults:
            raise ConfigError(f"{source} 含非法键 '{here}'（方法默认配置中不存在）")
        default = defaults[key]
        if isinstance(default, dict):
            if not isinstance(value, Mapping):
                raise ConfigError(f"'{here}' 应为映射，{source} 给出 {type(value).__name__}")
            _merge(default, value, here, source)
        else:
            if not _type_ok(default, value):
                raise ConfigError(f"'{here}' 类型不匹配：默认 {type(default).__name__}"
                                  f"({default!r})，{source} 给出 {type(value).__name__}({value!r})")
            defaults[key] = value


def _apply_override(cfg: Dict[str, Any], item: str) -> None:
    """应用一条 key=value 覆盖（key 支持点号路径），键必须已存在且类型兼容。"""
    if "=" not in item:
        raise ConfigError(f"--override 参数 '{item}' 缺少 '='，格式应为 key=value")
    key_path, raw = item.split("=", 1)
    keys = key_path.strip().split(".")
    value = yaml.safe_load(raw)
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise ConfigError(f"--override '{item}'：'{k}' 不是已存在的配置节")
        node = node[k]
    leaf = keys[-1]
    if leaf not in node or isinstance(node[leaf], dict):
        raise ConfigError(f"--override '{item}'：键 '{key_path}' 在方法默认配置中不存在")
    default = node[leaf]
    if not _type_ok(default, value):
        raise ConfigError(f"--override '{item}' 类型不匹配：默认 "
                          f"{type(default).__name__}({default!r})")
    node[leaf] = value


def load_method_config(method: str, user_config: Optional[str] = None,
                       overrides: Iterable[str] = ()) -> Dict[str, Any]:
    """加载方法配置：config/methods/{method}.yaml ← user_config ← overrides。"""
    from registry import canonical_name

    method = canonical_name(method)
    default_path = METHODS_DIR / f"{method}.yaml"
    if not default_path.exists():
        raise ConfigError(f"方法默认配置不存在：{default_path}")
    cfg = _load_yaml(default_path)
    if user_config:
        user_path = Path(user_config)
        if not user_path.exists():
            raise ConfigError(f"--config 文件不存在：{user_path}")
        _merge(cfg, _load_yaml(user_path), path="", source=f"--config {user_path}")
    for item in overrides:
        _apply_override(cfg, item)
    return cfg


def load_recipe_config(path: str) -> Dict[str, Any]:
    """加载端到端实验配方。"""
    return _load_yaml(Path(path))


def load_np_config(
    path: str,
    main_cfg: Mapping[str, Any],
    overrides: Iterable[str] = (),
) -> Dict[str, Any]:
    """加载 NP 正则即插即用配置，并从主配置继承 dataset/seed/normalization/ipc。

    NP 配置是独立 YAML（不参与方法默认配置的严格合并），其中 pool /
    precompute / lambda_np / prototype_matching / np_balance 等键由
    method/np_regularizer.py 消费；dataset 等运行上下文始终跟随主配置，
    保证原型缓存与当前数据管线一致。
    """
    np_cfg = _load_yaml(Path(path))
    for key in ("dataset", "seed", "normalization", "ipc"):
        np_cfg.setdefault(key, main_cfg[key])
    for item in overrides:
        _apply_override(np_cfg, item)
    return np_cfg
