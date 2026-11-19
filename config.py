"""Config loading: an experiment YAML inherits from the file named in its `base` key."""
import os

import yaml


def _merge(base, override):
    """Recursively overlay `override` onto `base` and return the result."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base_name = cfg.pop("base", None)
    if base_name is not None:
        base_path = os.path.join(os.path.dirname(path), base_name)
        cfg = _merge(load_config(base_path), cfg)
    if "name" not in cfg:
        cfg["name"] = os.path.splitext(os.path.basename(path))[0]
    return cfg
