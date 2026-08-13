from .config import load_method_config


def load_cadm_cfg(method: str, config_path=None, overrides=()):
    return load_method_config(method, user_config=config_path, overrides=overrides)
