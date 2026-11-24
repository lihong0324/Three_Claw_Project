"""Read the compact inference config and restore list-valued fields safely."""

import ast
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .paths import DefaultPaths, project_path


def _restore_lists(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _restore_lists(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_lists(item) for item in value]
    if isinstance(value, str) and value.lstrip().startswith("["):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value
        return parsed if isinstance(parsed, list) else value
    return value


def load_config(path: str | Path | None = None) -> dict:
    config_path = project_path(path or DefaultPaths().config)
    with config_path.open("r", encoding="utf-8") as handle:
        config = _restore_lists(json.load(handle))
    if "diffusion_config" not in config or "pointnet_config" not in config:
        raise ValueError(f"Invalid contact config: {config_path}")
    return deepcopy(config)
