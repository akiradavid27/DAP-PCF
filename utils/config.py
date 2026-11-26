"""
Config loader with hierarchical merging.

Usage:
    from utils.config import load_config
    cfg = load_config("configs/ucf101_pcf.yaml")

The merge is recursive: nested dicts are merged key-by-key,
not replaced wholesale. So if ucf101_pcf.yaml only specifies
paths.videos_root, all other paths.* values come from default.yaml.
"""

import os
import yaml
import copy
from pathlib import Path


def _deep_merge(base: dict, override: dict) -> dict:
    """
    Recursively merge override dict into base dict.
    override values take precedence. Nested dicts are merged, not replaced.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class Config:
    """
    Dot-accessible configuration object.
    Allows both cfg.model.d_model and cfg['model']['d_model'] access.
    """

    def __init__(self, data: dict):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __repr__(self):
        return f"Config({self._data})"

    def to_dict(self) -> dict:
        """Convert back to a plain dict (for saving/logging)."""
        result = {}
        for key, value in self._data.items():
            if isinstance(value, dict):
                result[key] = Config(value).to_dict()
            else:
                result[key] = value
        return result


def load_config(config_path: str) -> Config:
    """
    Load configuration from a YAML file, merging with default.yaml.
    
    Args:
        config_path: Path to the server-specific config file.
                     If "configs/default.yaml" is passed, no merge occurs.
    
    Returns:
        Config object with all parameters accessible via dot notation.
    """
    config_path = Path(config_path)

    # Find default.yaml relative to the provided config
    default_path = config_path.parent / "default.yaml"

    # Load default config
    if default_path.exists():
        with open(default_path, "r") as f:
            default_cfg = yaml.safe_load(f)
    else:
        default_cfg = {}

    # Load server-specific config
    with open(config_path, "r") as f:
        server_cfg = yaml.safe_load(f)

    # If the user passed default.yaml itself, no merge needed
    if config_path.name == "default.yaml":
        merged = default_cfg
    else:
        merged = _deep_merge(default_cfg, server_cfg)

    # Create output directories if they don't exist
    if "paths" in merged:
        for dir_key in ["checkpoints_dir", "logs_dir", "vocab_dir", "features_root"]:
            dir_path = merged["paths"].get(dir_key, "")
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)

    return Config(merged)


def save_config(cfg: Config, save_path: str):
    """Save config to YAML file (for experiment reproducibility)."""
    with open(save_path, "w") as f:
        yaml.dump(cfg.to_dict(), f, default_flow_style=False, sort_keys=False)
