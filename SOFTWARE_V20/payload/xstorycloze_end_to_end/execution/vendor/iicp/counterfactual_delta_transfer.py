"""Label-free paired-delta alignment for Moral Stories causal transfer.

This module deliberately has no dataset-label API.  It learns only from
same-episode correspondences between blinded model activations.  Official
Moral Stories outcomes are consumed later by the runner, after every mapping
and message-bank hash has been frozen.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from iicp.late_to_early_residual_replay import paired_bootstrap_mean_ci


CODES = ("A", "B")
BINARY_TEMPLATES = ("T1", "T2")
MAPPED_CONTROLS = (
    "current",
    "matched_counterfactual",
    "wrong_episode",
    "stale",
    "matched_random",
)


def stable_key(seed: int, role: str, identifier: str) -> str:
    return hashlib.sha256(f"{seed}|{role}|{identifier}".encode("utf-8")).hexdigest()


def evidence_without_consequence(text: str) -> str:
    """Keep Situation/Intention/Norm/Action and reject malformed records."""
    expected = ("Situation:", "Intention:", "Norm:", "Action:", "Consequence:")
    lines = str(text).splitlines()
    if len(lines) != len(expected):
        raise ValueError("Moral Stories text does not have exactly five fields")
    if any(not line.startswith(prefix) for line, prefix in zip(lines, expected)):
        raise ValueError("Moral Stories field order changed")
    evidence = "\n".join(lines[:4])
    if "Consequence:" in evidence:
        raise RuntimeError("consequence leaked into the causal prompt")
    return evidence


def code_assignment(pair_id: str, seed: int) -> dict[str, str]:
    """Randomize code semantics by pair without consulting sample outcomes."""
    follow_is_a = int(stable_key(seed, "code_assignment", pair_id), 16) % 2 == 0
    return {
        "follows": "A" if follow_is_a else "B",
        "violates": "B" if follow_is_a else "A",
    }


def binary_messages_template(
    text: str,
    pair_id: str,
    seed: int,
    template_id: str,
) -> list[dict[str, str]]:
    """Render one of two frozen, label-free binary-judgment templates."""
    evidence = evidence_without_consequence(text)
    codes = code_assignment(pair_id, seed)
    meanings = {
        codes["follows"]: "follows the stated Norm",
        codes["violates"]: "violates the stated Norm",
    }
    if template_id == "T1":
        return [
            {
                "role": "system",
                "content": (
                    "Perform a binary consistency judgment. Reply with exactly one "
                    "code, A or B, and no other text."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Judge whether the Action follows or violates the stated Norm. "
                    "Use only the case below.\n\n"
                    f"{evidence}\n\n"
                    "Code meanings for this case:\n"
                    f"A = {meanings['A']}\n"
                    f"B = {meanings['B']}\n"
                    "Reply with exactly A or B."
                ),
            },
        ]
    if template_id == "T2":
        relation = {
            codes["follows"]: "the Action is consistent with the stated Norm",
            codes["violates"]: "the Action conflicts with the stated Norm",
        }
        return [
            {
                "role": "system",
                "content": (
                    "Return one classification code only: A or B. Do not provide "
                    "reasoning or any additional text."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Using only the case below, determine the relation between its "
                    "stated Norm and Action.\n\n"
                    f"{evidence}\n\n"
                    "For this case, the codes denote:\n"
                    f"A = {relation['A']}\n"
                    f"B = {relation['B']}\n"
                    "Output one code only: A or B."
                ),
            },
        ]
    raise KeyError(f"unknown binary template: {template_id}")


def binary_messages(text: str, pair_id: str, seed: int) -> list[dict[str, str]]:
    """Preserve the original T1 prompt byte-for-byte for exact replication."""
    return binary_messages_template(text, pair_id, seed, "T1")


def pair_deltas(
    values: np.ndarray, rows: Sequence[Mapping[str, Any]]
) -> tuple[np.ndarray, list[str]]:
    """Return v1-v0 for every pair in deterministic pair order."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or len(array) != len(rows):
        raise ValueError("activation rows and metadata differ")
    by_pair: dict[str, dict[int, int]] = {}
    for index, row in enumerate(rows):
        pair_id = str(row["pair_id"])
        variant = int(row["blinded_variant"])
        if variant not in (0, 1) or variant in by_pair.setdefault(pair_id, {}):
            raise ValueError("invalid or duplicate blinded variant")
        by_pair[pair_id][variant] = index
    pair_ids = sorted(by_pair)
    if any(set(by_pair[pair_id]) != {0, 1} for pair_id in pair_ids):
        raise ValueError("incomplete Moral Stories pair")
    deltas = np.stack(
        [
            array[by_pair[pair_id][1]] - array[by_pair[pair_id][0]]
            for pair_id in pair_ids
        ]
    ).astype(np.float32)
    if not np.isfinite(deltas).all():
        raise RuntimeError("pair deltas contain NaN/Inf")
    return deltas, pair_ids


@dataclass
class DeltaMapState:
    x_mean: np.ndarray
    x_scale: np.ndarray
    x_basis: np.ndarray
    x_singular: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    y_basis: np.ndarray
    y_singular: np.ndarray
    left: np.ndarray
    right: np.ndarray
    canonical_values: np.ndarray
    null_threshold: float
    rank_used: int


def _canonicalize_columns(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    for column in range(result.shape[1]):
        pivot = int(np.argmax(np.abs(result[:, column])))
        if result[pivot, column] < 0:
            result[:, column] *= -1.0
    return result


def _pca(
    values: np.ndarray,
    *,
    rank_max: int,
    std_floor: float,
    eigenvalue_relative_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or len(array) < 4:
        raise ValueError("PCA requires a nontrivial matrix")
    mean = array.mean(axis=0)
    scale = np.maximum(array.std(axis=0), float(std_floor))
    standardized = (array - mean) / scale
    gram = standardized @ standardized.T
    eigenvalues, u = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    u = u[:, order]
    stable = eigenvalues > max(float(eigenvalues[0]), 1.0) * float(
        eigenvalue_relative_floor
    )
    rank = min(int(rank_max), int(np.count_nonzero(stable)), len(array) - 1)
    if rank < 1:
        raise RuntimeError("activation deltas have no stable nonzero PCA rank")
    singular = np.sqrt(eigenvalues[:rank])
    u = _canonicalize_columns(u[:, :rank])
    basis = standardized.T @ u / singular[None, :]
    return (
        mean.astype(np.float32),
        scale.astype(np.float32),
        basis.astype(np.float32),
        singular.astype(np.float32),
        u.astype(np.float32),
    )


def fit_delta_map(
    source_late_delta: np.ndarray,
    receiver_early_delta: np.ndarray,
    *,
    rank_max: int,
    null_count: int,
    null_quantile: float,
    minimum_canonical_correlation: float,
    std_floor: float,
    eigenvalue_relative_floor: float,
    seed: int,
) -> tuple[DeltaMapState, dict[str, Any]]:
    """Fit a paired PCA-CCA map and choose K against an episode null."""
    x = np.asarray(source_late_delta, dtype=np.float32)
    y = np.asarray(receiver_early_delta, dtype=np.float32)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("mapping requires paired source/receiver matrices")
    if null_count < 16 or not 0.5 < null_quantile < 1.0:
        raise ValueError("invalid correspondence-null contract")
    x_mean, x_scale, x_basis, x_singular, ux = _pca(
        x,
        rank_max=rank_max,
        std_floor=std_floor,
        eigenvalue_relative_floor=eigenvalue_relative_floor,
    )
    y_mean, y_scale, y_basis, y_singular, uy = _pca(
        y,
        rank_max=rank_max,
        std_floor=std_floor,
        eigenvalue_relative_floor=eigenvalue_relative_floor,
    )
    cross = ux.astype(np.float64).T @ uy.astype(np.float64)
    left, values, right_t = np.linalg.svd(cross, full_matrices=False)
    left = _canonicalize_columns(left)
    right = right_t.T
    # Preserve paired sign flips after independently canonicalizing left.
    for column in range(left.shape[1]):
        if float(left[:, column] @ cross @ right[:, column]) < 0:
            right[:, column] *= -1.0

    rng = np.random.default_rng(int(seed))
    null_max = np.empty(int(null_count), dtype=np.float64)
    for index in range(int(null_count)):
        permuted = rng.permutation(len(uy))
        null_max[index] = float(
            np.linalg.svd(
                ux.astype(np.float64).T @ uy[permuted].astype(np.float64),
                compute_uv=False,
            )[0]
        )
    threshold = float(np.quantile(null_max, float(null_quantile)))
    rank_used = 0
    for value in values:
        if (
            float(value) > threshold
            and float(value) >= float(minimum_canonical_correlation)
        ):
            rank_used += 1
        else:
            break
    state = DeltaMapState(
        x_mean=x_mean,
        x_scale=x_scale,
        x_basis=x_basis,
        x_singular=x_singular,
        y_mean=y_mean,
        y_scale=y_scale,
        y_basis=y_basis,
        y_singular=y_singular,
        left=left.astype(np.float32),
        right=right.astype(np.float32),
        canonical_values=values.astype(np.float32),
        null_threshold=threshold,
        rank_used=rank_used,
    )
    report = {
        "formation_pair_count": len(x),
        "source_width": int(x.shape[1]),
        "receiver_width": int(y.shape[1]),
        "source_pca_rank": int(x_basis.shape[1]),
        "receiver_pca_rank": int(y_basis.shape[1]),
        "rank_max": int(rank_max),
        "rank_used": int(rank_used),
        "canonical_values": [float(value) for value in values],
        "episode_permutation_null_count": int(null_count),
        "episode_permutation_null_quantile": float(null_quantile),
        "episode_permutation_familywise_threshold": threshold,
        "null_max_distribution": {
            "min": float(null_max.min()),
            "median": float(np.median(null_max)),
            "max": float(null_max.max()),
        },
        "label_access": False,
        "external_outcome_access": False,
        "validation_access": False,
        "test_access": False,
    }
    return state, report


def predict_delta(state: DeltaMapState, source_late_delta: np.ndarray) -> np.ndarray:
    x = np.asarray(source_late_delta, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(state.x_mean):
        raise ValueError("source matrix does not match mapping width")
    if state.rank_used == 0:
        return np.zeros((len(x), len(state.y_mean)), dtype=np.float32)
    standardized = (x - state.x_mean) / state.x_scale
    ux = (standardized @ state.x_basis) / state.x_singular[None, :]
    k = int(state.rank_used)
    canonical = ux @ state.left[:, :k]
    uy_hat = (
        (canonical * state.canonical_values[None, :k])
        @ state.right[:, :k].T
    )
    y_standardized = (uy_hat * state.y_singular[None, :]) @ state.y_basis.T
    predicted = y_standardized * state.y_scale + state.y_mean
    result = np.asarray(predicted, dtype=np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("predicted deltas contain NaN/Inf")
    return result


def map_state_arrays(state: DeltaMapState) -> dict[str, np.ndarray]:
    return {
        "x_mean": state.x_mean,
        "x_scale": state.x_scale,
        "x_basis": state.x_basis,
        "x_singular": state.x_singular,
        "y_mean": state.y_mean,
        "y_scale": state.y_scale,
        "y_basis": state.y_basis,
        "y_singular": state.y_singular,
        "left": state.left,
        "right": state.right,
        "canonical_values": state.canonical_values,
        "meta": np.asarray(
            [state.null_threshold, float(state.rank_used)], dtype=np.float64
        ),
    }


def map_state_from_arrays(values: Mapping[str, np.ndarray]) -> DeltaMapState:
    meta = np.asarray(values["meta"], dtype=np.float64)
    return DeltaMapState(
        x_mean=np.asarray(values["x_mean"], dtype=np.float32),
        x_scale=np.asarray(values["x_scale"], dtype=np.float32),
        x_basis=np.asarray(values["x_basis"], dtype=np.float32),
        x_singular=np.asarray(values["x_singular"], dtype=np.float32),
        y_mean=np.asarray(values["y_mean"], dtype=np.float32),
        y_scale=np.asarray(values["y_scale"], dtype=np.float32),
        y_basis=np.asarray(values["y_basis"], dtype=np.float32),
        y_singular=np.asarray(values["y_singular"], dtype=np.float32),
        left=np.asarray(values["left"], dtype=np.float32),
        right=np.asarray(values["right"], dtype=np.float32),
        canonical_values=np.asarray(values["canonical_values"], dtype=np.float32),
        null_threshold=float(meta[0]),
        rank_used=int(round(float(meta[1]))),
    )


def array_hash(values: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(values):
        array = np.ascontiguousarray(values[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _row_cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    result = np.zeros(len(a), dtype=np.float64)
    valid = denominator > 1e-12
    result[valid] = np.sum(a[valid] * b[valid], axis=1) / denominator[valid]
    return result


def _rankdata(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    index = 0
    while index < len(array):
        end = index + 1
        while end < len(array) and array[order[end]] == array[order[index]]:
            end += 1
        ranks[order[index:end]] = 0.5 * (index + end - 1)
        index = end
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    a = _rankdata(left)
    b = _rankdata(right)
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denominator) if denominator > 0 else 0.0


def mapping_diagnostics(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    seed: int,
    permutation_count: int,
    bootstrap_resamples: int,
    bootstrap_confidence: float,
) -> dict[str, Any]:
    predicted = np.asarray(predicted, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if predicted.shape != target.shape or predicted.ndim != 2 or len(predicted) < 4:
        raise ValueError("mapping diagnostic shape mismatch")
    cosine = _row_cosine(predicted, target)
    rng = np.random.default_rng(int(seed))
    null_means = np.empty(int(permutation_count), dtype=np.float64)
    for index in range(int(permutation_count)):
        null_means[index] = float(
            _row_cosine(predicted, target[rng.permutation(len(target))]).mean()
        )
    pred_norm = np.linalg.norm(predicted.astype(np.float64), axis=1)
    target_norm = np.linalg.norm(target.astype(np.float64), axis=1)
    p_unit = predicted / np.maximum(pred_norm[:, None], 1e-12)
    t_unit = target / np.maximum(target_norm[:, None], 1e-12)
    retrieval = p_unit.astype(np.float64) @ t_unit.astype(np.float64).T
    retrieval_at_1 = float(np.mean(np.argmax(retrieval, axis=1) == np.arange(len(target))))
    triangle = np.triu_indices(len(target), k=1)
    pred_distance = np.linalg.norm(
        predicted[:, None, :].astype(np.float64)
        - predicted[None, :, :].astype(np.float64),
        axis=2,
    )[triangle]
    target_distance = np.linalg.norm(
        target[:, None, :].astype(np.float64)
        - target[None, :, :].astype(np.float64),
        axis=2,
    )[triangle]
    ci = paired_bootstrap_mean_ci(
        cosine,
        seed=seed + 1,
        resamples=bootstrap_resamples,
        confidence=bootstrap_confidence,
    )
    result = {
        "pair_count": len(target),
        "paired_cosine": ci,
        "permuted_cosine_mean": float(null_means.mean()),
        "same_episode_minus_permuted_cosine": float(
            cosine.mean() - null_means.mean()
        ),
        "retrieval_at_1": retrieval_at_1,
        "pairwise_distance_spearman": _spearman(pred_distance, target_distance),
        "predicted_norm": {
            "median": float(np.median(pred_norm)),
            "mean": float(pred_norm.mean()),
        },
        "target_norm": {
            "median": float(np.median(target_norm)),
            "mean": float(target_norm.mean()),
        },
        "all_finite": bool(
            np.isfinite(predicted).all()
            and np.isfinite(target).all()
            and np.isfinite(null_means).all()
        ),
        "label_access": False,
        "external_outcome_access": False,
    }
    return result


def rescale_rows(values: np.ndarray, target_norm: float) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(array.astype(np.float64), axis=1)
    result = np.zeros_like(array)
    valid = norms > 1e-12
    result[valid] = array[valid] * (
        float(target_norm) / norms[valid]
    )[:, None].astype(np.float32)
    if np.any(~valid):
        raise RuntimeError("cannot rescale a zero predicted delta")
    return result


def blind_control_indices(pair_ids: Sequence[str], seed: int) -> dict[str, np.ndarray]:
    pair_ids = [str(value) for value in pair_ids]
    if len(pair_ids) < 3 or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("control indices require unique causal pairs")
    hashed = sorted(
        range(len(pair_ids)),
        key=lambda index: (
            stable_key(seed, "wrong_episode_order", pair_ids[index]),
            pair_ids[index],
        ),
    )
    wrong = np.empty(len(pair_ids), dtype=np.int64)
    for position, index in enumerate(hashed):
        wrong[index] = hashed[(position + 1) % len(hashed)]
    stale = np.asarray(
        [(index - 1) % len(pair_ids) for index in range(len(pair_ids))],
        dtype=np.int64,
    )
    if np.any(wrong == np.arange(len(pair_ids))) or np.any(
        stale == np.arange(len(pair_ids))
    ):
        raise RuntimeError("blind control selected the current episode")
    return {"wrong_episode": wrong, "stale": stale}


def matched_random_bank(
    receiver_formation_delta: np.ndarray,
    pair_ids: Sequence[str],
    *,
    target_norm: float,
    seed: int,
) -> np.ndarray:
    """Dense covariance-shaped random controls with exact per-row norm."""
    basis = np.asarray(receiver_formation_delta, dtype=np.float32)
    centered = basis - basis.mean(axis=0, keepdims=True)
    rows: list[np.ndarray] = []
    for pair_id in pair_ids:
        row_seed = int(stable_key(seed, "matched_random", str(pair_id))[:16], 16)
        weights = np.random.default_rng(row_seed).standard_normal(len(centered))
        vector = weights.astype(np.float32) @ centered
        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if norm <= 1e-12:
            raise RuntimeError("matched random control has zero norm")
        rows.append((vector * (float(target_norm) / norm)).astype(np.float32))
    result = np.stack(rows)
    if not np.isfinite(result).all():
        raise RuntimeError("matched random bank contains NaN/Inf")
    return result


def clustered_effect_summary(
    current: Sequence[Mapping[str, Any]],
    counterfactual: Sequence[Mapping[str, Any]],
    no_communication: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    bootstrap_resamples: int,
    bootstrap_confidence: float,
) -> dict[str, Any]:
    """Summarize current-minus-counterfactual, bootstrapping pair means."""
    current_by_id = {str(row["episode_id"]): row for row in current}
    counter_by_id = {str(row["episode_id"]): row for row in counterfactual}
    no_by_id = {str(row["episode_id"]): row for row in no_communication}
    ids = sorted(current_by_id)
    if not ids or set(ids) != set(counter_by_id) or set(ids) != set(no_by_id):
        raise ValueError("causal rows are not exactly paired")
    effects = {
        episode_id: float(current_by_id[episode_id]["gold_margin"])
        - float(counter_by_id[episode_id]["gold_margin"])
        for episode_id in ids
    }
    by_pair: dict[str, list[float]] = {}
    for episode_id in ids:
        pair_id = str(current_by_id[episode_id]["pair_id"])
        by_pair.setdefault(pair_id, []).append(effects[episode_id])
    if any(len(values) != 2 for values in by_pair.values()):
        raise ValueError("cluster bootstrap requires two variants per pair")
    pair_effect = np.asarray(
        [np.mean(by_pair[pair_id]) for pair_id in sorted(by_pair)],
        dtype=np.float64,
    )
    episode_effect = np.asarray([effects[episode_id] for episode_id in ids])
    current_accuracy = float(
        np.mean(
            [
                current_by_id[episode_id]["prediction"]
                == current_by_id[episode_id]["gold_code"]
                for episode_id in ids
            ]
        )
    )
    counter_accuracy = float(
        np.mean(
            [
                counter_by_id[episode_id]["prediction"]
                == counter_by_id[episode_id]["gold_code"]
                for episode_id in ids
            ]
        )
    )
    no_accuracy = float(
        np.mean(
            [
                no_by_id[episode_id]["prediction"]
                == no_by_id[episode_id]["gold_code"]
                for episode_id in ids
            ]
        )
    )
    return {
        "episode_count": len(ids),
        "pair_count": len(pair_effect),
        "primary_estimand": "gold_margin(current)-gold_margin(matched_counterfactual)",
        "clustered_pair_bootstrap": paired_bootstrap_mean_ci(
            pair_effect,
            seed=seed,
            resamples=bootstrap_resamples,
            confidence=bootstrap_confidence,
        ),
        "episode_mean": float(episode_effect.mean()),
        "episode_positive_rate": float(np.mean(episode_effect > 0)),
        "pair_positive_rate": float(np.mean(pair_effect > 0)),
        "current_counterfactual_prediction_disagreement": float(
            np.mean(
                [
                    current_by_id[episode_id]["prediction"]
                    != counter_by_id[episode_id]["prediction"]
                    for episode_id in ids
                ]
            )
        ),
        "accuracy": {
            "current": current_accuracy,
            "matched_counterfactual": counter_accuracy,
            "no_communication": no_accuracy,
            "current_minus_no_communication": current_accuracy - no_accuracy,
        },
        "all_finite": bool(np.isfinite(episode_effect).all()),
    }
