"""Configuration loader — merges default.yaml with an override config."""

import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load configuration.

    If config_path is given, merge it on top of default.yaml.
    If not given, return default.yaml only.

    Assumption: default.yaml lives in <repo_root>/configs/default.yaml.
    """
    # Locate repo root relative to this file's location
    repo_root = Path(__file__).parent.parent.parent
    default_path = repo_root / "configs" / "default.yaml"

    with open(default_path) as f:
        config = yaml.safe_load(f)

    if config_path is not None:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            # Try relative to repo root first, then CWD
            candidate = repo_root / config_path
            if candidate.exists():
                config_path = candidate
        with open(config_path) as f:
            override = yaml.safe_load(f)
        config = _deep_merge(config, override)

    return config


class AttrDict(dict):
    """Dict that allows attribute-style access (cfg.key instead of cfg['key'])."""

    def __getattr__(self, key: str) -> Any:
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(key)
        return AttrDict(val) if isinstance(val, dict) else val

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value
