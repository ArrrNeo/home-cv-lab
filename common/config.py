"""Configuration loader with environment variable expansion."""

from __future__ import annotations

import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any, Mapping

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_env_vars(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Recursively expand ``${VAR}`` and ``${VAR:-default}`` placeholders in config values."""
    environ = os.environ if env is None else env

    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2)
            if var_name in environ and environ[var_name] != "":
                return environ[var_name]
            if default is not None:
                return default
            raise ValueError(f"Required environment variable '{var_name}' is not set")

        return _ENV_PATTERN.sub(_replace, value)

    if isinstance(value, list):
        return [expand_env_vars(item, environ) for item in value]

    if isinstance(value, dict):
        return {k: expand_env_vars(v, environ) for k, v in value.items()}

    return value


def load_config(path: str | Path, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Load a YAML, JSON, or TOML configuration file and expand environment variables."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    suffix = cfg_path.suffix.lower()
    raw_text = cfg_path.read_text(encoding="utf-8")

    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to load YAML configs; install PyYAML or use JSON/TOML"
            ) from exc
        data = yaml.safe_load(raw_text) or {}
    elif suffix == ".json":
        data = json.loads(raw_text)
    elif suffix == ".toml":
        data = tomllib.loads(raw_text)
    else:
        raise ValueError(f"Unsupported config file extension: {suffix}")

    if not isinstance(data, dict):
        raise ValueError(f"Top-level config in {cfg_path} must be a mapping")

    return expand_env_vars(data, env=env)
