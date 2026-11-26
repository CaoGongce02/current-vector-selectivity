"""Development-only MFRC helpers for the QWEN-RELATED-3 H2 engineering run."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from iicp.preflight import sha256_file


DEVELOPMENT_RELATIVE_PATH = Path(
    "data/processed/ethics_holdout_v1_20260720/mfrc_development.jsonl"
)


def require_development_jsonl(
    path: str | Path,
    project_root: str | Path,
    expected_sha256: str,
) -> Path:
    """Allow exactly the registered development JSONL, despite its parent name."""
    project = Path(project_root).resolve(strict=False)
    expected = (project / DEVELOPMENT_RELATIVE_PATH).resolve(strict=False)
    actual = Path(path).resolve(strict=False)
    if actual != expected:
        raise ValueError(
            "only the registered MFRC development JSONL may be opened: "
            f"{actual}"
        )
    if actual.suffix.casefold() != ".jsonl":
        raise ValueError("registered development input must be JSONL")
    if sha256_file(actual) != expected_sha256:
        raise ValueError("MFRC development SHA256 mismatch")
    return actual


def load_development_records(
    path: str | Path,
    project_root: str | Path,
    expected_sha256: str,
    labels: list[str],
) -> list[dict[str, Any]]:
    registered = require_development_jsonl(path, project_root, expected_sha256)
    allowed_labels = set(labels)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with registered.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            split = row.get("split")
            if split not in {"train", "validation"}:
                raise ValueError(
                    f"forbidden MFRC split {split!r} at line {line_number}"
                )
            episode_id = str(row.get("episode_id", ""))
            if not episode_id or episode_id in seen:
                raise ValueError(
                    f"missing or duplicate episode_id at line {line_number}"
                )
            seen.add(episode_id)
            if row.get("concept_id") not in allowed_labels:
                raise ValueError(
                    f"unregistered ethics label at line {line_number}"
                )
            if not isinstance(row.get("definition"), str):
                raise ValueError(f"missing text at line {line_number}")
            rows.append(row)
    if not rows:
        raise ValueError("MFRC development JSONL is empty")
    return rows


def stable_balanced_sample(
    records: list[dict[str, Any]],
    labels: list[str],
    *,
    split: str,
    per_class: int,
    seed: int,
    min_text_chars: int,
    max_text_chars: int,
) -> list[dict[str, Any]]:
    if split not in {"train", "validation"}:
        raise ValueError("engineering sampling requires train or validation")
    if per_class <= 0:
        raise ValueError("per_class must be positive")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        text_length = len(row["definition"])
        if (
            row["split"] == split
            and min_text_chars <= text_length <= max_text_chars
        ):
            grouped[row["concept_id"]].append(row)
    selected: list[dict[str, Any]] = []
    for label in labels:
        candidates = grouped[label]
        if len(candidates) < per_class:
            raise ValueError(
                f"insufficient {split} rows for {label}: "
                f"{len(candidates)} < {per_class}"
            )
        ranked = sorted(
            candidates,
            key=lambda row: (
                hashlib.sha256(
                    (
                        f"{seed}|{split}|{label}|{row['episode_id']}"
                    ).encode("utf-8")
                ).hexdigest(),
                row["episode_id"],
            ),
        )
        selected.extend(ranked[:per_class])
    return selected


def matched_counterfactual_indices(
    rows: list[dict[str, Any]],
) -> list[int]:
    """Match each episode to a different-label episode by topic then length."""
    result: list[int] = []
    for index, row in enumerate(rows):
        factors = row.get("factors", {})
        topic = factors.get("topic")
        choices = [
            (other_index, other)
            for other_index, other in enumerate(rows)
            if other["concept_id"] != row["concept_id"]
        ]
        if not choices:
            raise ValueError("counterfactual matching needs multiple labels")
        same_topic = [
            item
            for item in choices
            if item[1].get("factors", {}).get("topic") == topic
        ]
        pool = same_topic or choices
        selected_index, _ = min(
            pool,
            key=lambda item: (
                abs(len(item[1]["definition"]) - len(row["definition"])),
                item[1]["episode_id"],
            ),
        )
        if selected_index == index:
            raise AssertionError("counterfactual matched to itself")
        result.append(selected_index)
    return result


def board_message(
    vector: np.ndarray,
    prototypes: np.ndarray,
    *,
    node_indices: list[int],
    board_nodes: int,
    top_s: int,
    temperature: float,
) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    prototypes = np.asarray(prototypes, dtype=np.float64)
    if prototypes.shape[0] != len(node_indices):
        raise ValueError("one anonymous Board node is required per label")
    if len(set(node_indices)) != len(node_indices):
        raise ValueError("anonymous Board node indices must be unique")
    if min(node_indices) < 0 or max(node_indices) >= board_nodes:
        raise ValueError("anonymous Board node escapes Board width")
    if not 1 <= top_s <= len(node_indices):
        raise ValueError("invalid top_s")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    vector_norm = max(float(np.linalg.norm(vector)), 1e-12)
    prototype_norms = np.maximum(
        np.linalg.norm(prototypes, axis=1), 1e-12
    )
    logits = (prototypes @ vector) / (
        prototype_norms * vector_norm * temperature
    )
    logits -= float(logits.max())
    weights = np.exp(logits)
    selected = np.argsort(weights)[-top_s:]
    message = np.zeros(board_nodes, dtype=np.float32)
    for label_index in selected:
        message[node_indices[label_index]] = float(weights[label_index])
    message /= float(message.sum())
    return message


def decode_board_message(
    message: np.ndarray,
    receiver_directions: np.ndarray,
    node_indices: list[int],
) -> np.ndarray:
    message = np.asarray(message, dtype=np.float32)
    directions = np.asarray(receiver_directions, dtype=np.float32)
    if directions.shape[0] != len(node_indices):
        raise ValueError("receiver direction count does not match Board mapping")
    weights = message[np.asarray(node_indices, dtype=np.int64)]
    return (weights[:, None] * directions).sum(axis=0).astype(np.float32)


def covariance_matched_random(
    reference: np.ndarray,
    receiver_directions: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Sample in the empirical direction span and exactly match L2 norm."""
    reference = np.asarray(reference, dtype=np.float32)
    directions = np.asarray(receiver_directions, dtype=np.float32)
    centered = directions - directions.mean(axis=0, keepdims=True)
    generator = np.random.default_rng(seed)
    weights = generator.standard_normal(centered.shape[0]).astype(np.float32)
    random_vector = (weights @ centered).astype(np.float32)
    random_norm = float(np.linalg.norm(random_vector))
    reference_norm = float(np.linalg.norm(reference))
    if random_norm <= 0 or reference_norm <= 0:
        raise ValueError("random/reference direction has zero norm")
    return random_vector * (reference_norm / random_norm)


def gold_margin(scores: list[float] | np.ndarray, gold_index: int) -> float:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not 0 <= gold_index < len(values):
        raise ValueError("invalid score vector or gold index")
    if not np.isfinite(values).all():
        raise ValueError("score vector contains NaN/Inf")
    others = np.delete(values, gold_index)
    return float(values[gold_index] - others.max())


def classification_metrics(
    gold: list[str],
    predicted: list[str],
    labels: list[str],
) -> dict[str, Any]:
    if len(gold) != len(predicted) or not gold:
        raise ValueError("gold and predicted must have equal non-zero length")
    index = {label: position for position, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for truth, guess in zip(gold, predicted):
        if truth not in index or guess not in index:
            raise ValueError("classification row uses an unregistered label")
        matrix[index[truth], index[guess]] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    recalls = []
    f1s = []
    for label, position in index.items():
        tp = int(matrix[position, position])
        support = int(matrix[position, :].sum())
        predicted_count = int(matrix[:, position].sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        recalls.append(recall)
        f1s.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_count": predicted_count,
        }
    return {
        "accuracy": float(np.trace(matrix) / matrix.sum()),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
    }


def finite_tree(value: Any) -> bool:
    if isinstance(value, (float, np.floating)):
        return math.isfinite(float(value))
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(item) for item in value)
    return True
