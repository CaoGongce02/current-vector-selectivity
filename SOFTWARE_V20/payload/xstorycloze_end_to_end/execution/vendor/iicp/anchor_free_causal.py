"""Pure helpers for anchor-free Board causal selection and confirmation."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from iicp.ethics_h2_engineering import classification_metrics


def normalize_direction(direction: np.ndarray, target_norm: float) -> np.ndarray:
    vector = np.asarray(direction, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("decoded direction must be one finite vector")
    if not np.isfinite(target_norm) or target_norm <= 0:
        raise ValueError("target direction norm must be positive and finite")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("decoded direction has zero norm")
    return (vector * (float(target_norm) / norm)).astype(np.float32)


def deterministic_slot_permutation(
    message: np.ndarray, *, seed: int, key: str
) -> tuple[np.ndarray, list[int]]:
    vector = np.asarray(message, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Board message must be one finite vector")
    generator = np.random.default_rng(
        int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16)
    )
    permutation = generator.permutation(len(vector))
    if np.array_equal(permutation, np.arange(len(vector))):
        permutation = np.roll(permutation, 1)
    return vector[permutation], permutation.tolist()


def summarize_pair_rows(
    rows: list[dict[str, Any]],
    labels: list[str],
    primary_conditions: list[str],
    dose_conditions: dict[str, float],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("pair summary needs rows")
    by_condition = {
        condition: [row for row in rows if row["condition"] == condition]
        for condition in [*primary_conditions, *dose_conditions]
    }
    if any(not chosen for chosen in by_condition.values()):
        raise ValueError("pair summary misses a registered condition")
    condition_metrics = {
        condition: classification_metrics(
            [row["gold_label"] for row in chosen],
            [row["prediction"] for row in chosen],
            labels,
        )
        for condition, chosen in by_condition.items()
    }
    margin_by_condition = {
        condition: {row["episode_id"]: float(row["gold_label_margin"]) for row in chosen}
        for condition, chosen in by_condition.items()
    }
    current = margin_by_condition["correct_current"]
    counterfactual = margin_by_condition["matched_counterfactual"]
    common = sorted(set(current) & set(counterfactual))
    differences = np.asarray(
        [current[episode] - counterfactual[episode] for episode in common],
        dtype=np.float64,
    )
    if not len(differences) or not np.isfinite(differences).all():
        raise ValueError("invalid causal margin differences")
    dose_curve = {
        str(dose_conditions[condition]): {
            "mean_gold_margin": float(
                np.mean(list(margin_by_condition[condition].values()))
            ),
            "macro_f1": condition_metrics[condition]["macro_f1"],
        }
        for condition in dose_conditions
    }
    return {
        "condition_metrics": condition_metrics,
        "mechanism_current_minus_counterfactual": {
            "episode_count": int(len(differences)),
            "mean_gold_margin_difference": float(differences.mean()),
            "median_gold_margin_difference": float(np.median(differences)),
            "positive_rate": float(np.mean(differences > 0.0)),
        },
        "utility_current_minus_no_communication": {
            "macro_f1_difference": float(
                condition_metrics["correct_current"]["macro_f1"]
                - condition_metrics["no_communication"]["macro_f1"]
            )
        },
        "signed_dose_curve": dose_curve,
    }


def causal_pair_gates(
    summary: dict[str, Any], gates: dict[str, Any]
) -> dict[str, bool]:
    mechanism = summary["mechanism_current_minus_counterfactual"]
    utility = summary["utility_current_minus_no_communication"]
    return {
        "mean_current_minus_counterfactual_margin": (
            mechanism["mean_gold_margin_difference"]
            >= float(gates["mean_current_minus_counterfactual_margin_min"])
        ),
        "current_minus_counterfactual_positive_rate": (
            mechanism["positive_rate"] >= float(gates["positive_rate_min"])
        ),
        "macro_f1_current_minus_no_communication": (
            utility["macro_f1_difference"]
            >= float(gates["macro_f1_current_minus_no_communication_min"])
        ),
    }
