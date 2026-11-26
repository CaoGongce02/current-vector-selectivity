"""Pure validation helpers for model-interface experiments."""

from __future__ import annotations

import json
import os
import posixpath
import re
from pathlib import Path, PurePosixPath
from typing import Any


MODEL_ROOT = PurePosixPath(os.environ.get("IICP_MODEL_ROOT", "/data/model"))


def _normalized_server_path(path: str | Path | PurePosixPath) -> PurePosixPath:
    """Normalize a Linux server path independently of the client OS."""
    normalized = PurePosixPath(posixpath.normpath(str(path)))
    if not normalized.is_absolute():
        raise ValueError(f"server path must be absolute: {normalized}")
    return normalized


def require_path_below(
    path: str | Path | PurePosixPath,
    root: str | Path | PurePosixPath,
) -> PurePosixPath:
    """Return a normalized server path after proving it is below ``root``."""
    normalized = _normalized_server_path(path)
    normalized_root = _normalized_server_path(root)
    try:
        normalized.relative_to(normalized_root)
    except ValueError as exc:
        raise ValueError(f"path escapes allowed root: {normalized}") from exc
    if normalized == normalized_root:
        raise ValueError("a model must be a snapshot below the model root")
    return normalized


def load_model_registry(path: str | Path) -> dict[str, Any]:
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    if registry.get("schema_version") != 1:
        raise ValueError("unsupported model registry schema")

    configured_root = _normalized_server_path(registry.get("model_root", ""))
    if configured_root != MODEL_ROOT:
        raise ValueError(f"model registry root must be {MODEL_ROOT}")

    models = registry.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("model registry must contain at least one model")
    for name, entry in models.items():
        if not isinstance(name, str) or not name:
            raise ValueError("model registry contains an empty model name")
        if not isinstance(entry, dict) or "path" not in entry:
            raise ValueError(f"model registry entry lacks a path: {name}")
        require_path_below(entry["path"], MODEL_ROOT)
        overrides = entry.get("read_only_shard_overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError(f"model shard overrides must be an object: {name}")
        for target, override in overrides.items():
            if PurePosixPath(target).name != target or not target.endswith(".safetensors"):
                raise ValueError(f"invalid override target for {name}: {target}")
            if not isinstance(override, dict):
                raise ValueError(f"invalid override record for {name}: {target}")
            source = str(override.get("source", ""))
            if PurePosixPath(source).name != source or not source.endswith(".safetensors.new"):
                raise ValueError(f"invalid override source for {name}: {source}")
            if not re.fullmatch(r"[0-9a-f]{64}", str(override.get("sha256", ""))):
                raise ValueError(f"invalid override sha256 for {name}: {target}")
            if int(override.get("size", 0)) <= 0:
                raise ValueError(f"invalid override size for {name}: {target}")
    return registry


def resolve_model_path(
    registry: dict[str, Any], model_name: str
) -> PurePosixPath:
    try:
        raw_path = registry["models"][model_name]["path"]
    except KeyError as exc:
        available = sorted(registry.get("models", {}))
        raise KeyError(
            f"unknown model {model_name!r}; available models: {available}"
        ) from exc
    return require_path_below(raw_path, MODEL_ROOT)


def map_relative_layers(
    relative_layers: list[float], num_hidden_layers: int
) -> list[int]:
    """Map fractions to one-based hidden-state indices.

    Hugging Face hidden-state tuple index zero is the embedding output, so
    indices 1..N correspond to transformer layers 1..N.
    """
    if num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")
    mapped = [
        max(1, min(num_hidden_layers, int(round(float(value) * num_hidden_layers))))
        for value in relative_layers
    ]
    if len(set(mapped)) != len(mapped):
        raise ValueError(
            "relative layers collapse to duplicate indices for this architecture"
        )
    return mapped
