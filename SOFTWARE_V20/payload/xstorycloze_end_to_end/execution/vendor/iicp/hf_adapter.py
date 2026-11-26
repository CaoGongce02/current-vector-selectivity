"""Offline Hugging Face architecture adapters for frozen IICP models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)


def load_offline_model(
    model_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: dict[str, str] | None = None,
    model_name: str | None = None,
    shard_overrides: dict[str, dict[str, Any]] | None = None,
    overlay_root: str | Path | None = None,
) -> torch.nn.Module:
    """Load a registered local snapshot with the matching frozen auto class."""
    load_path = Path(model_path)
    if shard_overrides:
        if model_name is None or overlay_root is None:
            raise ValueError("read-only shard overrides require a model name and overlay root")
        load_path = materialize_readonly_overlay(
            load_path, model_name, shard_overrides, Path(overlay_root)
        )
    config = AutoConfig.from_pretrained(
        load_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    loader = (
        AutoModelForImageTextToText
        if str(getattr(config, "model_type", "")) == "gemma3"
        else AutoModelForCausalLM
    )
    model = loader.from_pretrained(
        load_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        device_map=device_map or {"": "cuda:0"},
        low_cpu_mem_usage=True,
    )
    model._iicp_loader_path = str(load_path)
    model._iicp_read_only_shard_overrides = json.loads(
        json.dumps(shard_overrides or {}, sort_keys=True)
    )
    return model


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize_readonly_overlay(
    model_path: Path,
    model_name: str,
    shard_overrides: dict[str, dict[str, Any]],
    overlay_root: Path,
) -> Path:
    """Create a symlink-only loader view after verifying registered shard hashes."""
    contract = json.dumps(shard_overrides, sort_keys=True, separators=(",", ":"))
    contract_hash = hashlib.sha256(contract.encode("utf-8")).hexdigest()
    overlay = overlay_root / model_name / contract_hash
    overlay.mkdir(parents=True, exist_ok=True)
    verified = {}
    for target_name, record in sorted(shard_overrides.items()):
        source_name = str(record["source"])
        if Path(target_name).name != target_name or Path(source_name).name != source_name:
            raise ValueError("shard override names must be basenames")
        source = model_path / source_name
        if not source.is_file():
            raise FileNotFoundError(f"registered override source is missing: {source}")
        if source.stat().st_size != int(record["size"]):
            raise RuntimeError(f"registered override size mismatch: {source}")
        actual = _sha256(source)
        if actual != str(record["sha256"]):
            raise RuntimeError(f"registered override sha256 mismatch: {source}")
        verified[target_name] = {
            "source": str(source),
            "sha256": actual,
            "size": source.stat().st_size,
        }
    for source in model_path.iterdir():
        if not source.is_file():
            continue
        target = overlay / source.name
        link_source = model_path / str(
            shard_overrides.get(source.name, {}).get("source", source.name)
        )
        if target.exists() or target.is_symlink():
            if target.resolve() != link_source.resolve():
                raise RuntimeError(f"stale read-only model overlay link: {target}")
        else:
            target.symlink_to(link_source)
    manifest = {
        "schema_version": 1,
        "model_name": model_name,
        "model_path": str(model_path),
        "contract_sha256": contract_hash,
        "verified_overrides": verified,
        "model_bytes_copied": False,
        "shared_model_directory_modified": False,
    }
    manifest_path = overlay / "IICP_READ_ONLY_OVERLAY.json"
    encoded = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if manifest_path.exists():
        if manifest_path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("read-only model overlay manifest mismatch")
    else:
        manifest_path.write_text(encoded, encoding="utf-8")
    return overlay


def transformer_layers(model: torch.nn.Module) -> Any:
    """Return the decoder layers for supported text and multimodal wrappers."""
    candidates = (
        ("model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
    )
    for path in candidates:
        value: Any = model
        for attribute in path:
            value = getattr(value, attribute, None)
            if value is None:
                break
        if value is not None:
            return value
    raise TypeError(
        "unsupported architecture: no registered decoder-layer path found"
    )


def hidden_size(model: torch.nn.Module) -> int:
    """Return the residual-stream width for text-only or Gemma3 configs."""
    config = getattr(model, "config", None)
    direct = getattr(config, "hidden_size", None)
    if direct is not None:
        return int(direct)
    text_config = getattr(config, "text_config", None)
    nested = getattr(text_config, "hidden_size", None)
    if nested is not None:
        return int(nested)
    raise TypeError("unsupported architecture: hidden size is unavailable")
