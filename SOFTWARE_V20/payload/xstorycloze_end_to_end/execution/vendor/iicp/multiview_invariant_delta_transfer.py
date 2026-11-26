"""Label-free multi-view invariant transport for paired late-layer deltas.

The fitted object is a single MAXVAR-GCCA common space across registered
model/template views.  It uses only same-episode correspondence.  No outcome,
ethics category, orientation, causal score, or fixed Board prototype enters
the fit.  Parallel analysis against independently permuted episode rows
selects the shared rank, including the valid rank-zero outcome.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping

import numpy as np


def _stable_seed(seed: int, key: str, role: str) -> int:
    payload = json.dumps(
        [int(seed), str(key), str(role)],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16) % (2**32)


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(value).view(np.uint8)
    ).hexdigest()


def _validate_views(
    views: Mapping[str, np.ndarray],
) -> tuple[tuple[str, ...], dict[str, np.ndarray], int]:
    if len(views) < 2:
        raise ValueError("at least two views are required")
    names = tuple(str(name) for name in views)
    if len(set(names)) != len(names):
        raise ValueError("view names must be unique")
    matrices: dict[str, np.ndarray] = {}
    row_count: int | None = None
    for name in names:
        matrix = np.asarray(views[name], dtype=np.float64)
        if (
            matrix.ndim != 2
            or matrix.shape[0] < 4
            or matrix.shape[1] < 1
            or not np.isfinite(matrix).all()
        ):
            raise ValueError(f"invalid finite 2-D view: {name}")
        if row_count is None:
            row_count = int(matrix.shape[0])
        elif matrix.shape[0] != row_count:
            raise ValueError("all views must share the episode row count")
        matrices[name] = matrix
    assert row_count is not None
    return names, matrices, row_count


def _view_pca(
    values: np.ndarray,
    *,
    rank_max: int,
    eigenvalue_relative_floor: float,
) -> dict[str, np.ndarray | int | float]:
    mean = values.mean(axis=0)
    centered = values - mean
    gram = centered @ centered.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    if not len(eigenvalues) or float(eigenvalues[0]) <= 0:
        raise ValueError("view has no positive centered variance")
    threshold = max(
        float(eigenvalues[0]) * float(eigenvalue_relative_floor),
        np.finfo(np.float64).eps,
    )
    positive_count = int(np.sum(eigenvalues > threshold))
    rank = min(
        int(rank_max),
        positive_count,
        values.shape[0] - 1,
        values.shape[1],
    )
    if rank < 1:
        raise ValueError("view PCA rank collapsed")
    selected_values = eigenvalues[:rank]
    selected_vectors = eigenvectors[:, :rank]
    singular_values = np.sqrt(selected_values)
    components = (
        centered.T @ selected_vectors
    ) / singular_values[None, :]
    scales = singular_values / math.sqrt(values.shape[0] - 1)
    whitened_scores = (centered @ components) / scales[None, :]
    q_basis = whitened_scores / math.sqrt(values.shape[0] - 1)
    return {
        "mean": mean,
        "components": components,
        "scales": scales,
        "whitened_scores": whitened_scores,
        "q_basis": q_basis,
        "rank": rank,
        "largest_eigenvalue": float(eigenvalues[0]),
        "smallest_retained_eigenvalue": float(selected_values[-1]),
    }


def _ordered_eigensystem(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]


def _fix_column_signs(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    for index in range(result.shape[1]):
        column = result[:, index]
        pivot = int(np.argmax(np.abs(column)))
        if column[pivot] < 0:
            result[:, index] *= -1.0
    return result


def _fit_fixed_rank(
    names: tuple[str, ...],
    matrices: Mapping[str, np.ndarray],
    *,
    pca_rank_max: int,
    pca_eigenvalue_relative_floor: float,
    requested_shared_rank: int,
    encoder_ridge_relative: float,
    decoder_ridge_relative: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    row_count = next(iter(matrices.values())).shape[0]
    pca: dict[str, dict[str, Any]] = {}
    for name in names:
        pca[name] = _view_pca(
            matrices[name],
            rank_max=int(pca_rank_max),
            eigenvalue_relative_floor=float(
                pca_eigenvalue_relative_floor
            ),
        )
    observed_operator = np.zeros(
        (row_count, row_count),
        dtype=np.float64,
    )
    for name in names:
        q_basis = np.asarray(pca[name]["q_basis"], dtype=np.float64)
        observed_operator += q_basis @ q_basis.T
    observed_operator /= float(len(names))
    observed_values, observed_vectors = _ordered_eigensystem(
        observed_operator
    )
    available_rank = min(
        row_count - 1,
        sum(int(pca[name]["rank"]) for name in names),
    )
    shared_rank = min(int(requested_shared_rank), available_rank)
    consensus = _fix_column_signs(
        observed_vectors[:, :shared_rank]
    ) * math.sqrt(row_count - 1)
    view_states: dict[str, dict[str, np.ndarray]] = {}
    formation_predictions: dict[str, np.ndarray] = {}
    for name in names:
        whitened = np.asarray(
            pca[name]["whitened_scores"],
            dtype=np.float64,
        )
        view_rank = whitened.shape[1]
        if shared_rank:
            encoder_ridge = (
                float(encoder_ridge_relative) * (row_count - 1)
            )
            encoder = np.linalg.solve(
                whitened.T @ whitened
                + encoder_ridge * np.eye(view_rank),
                whitened.T @ consensus,
            )
            predicted = whitened @ encoder
            decoder_ridge = (
                float(decoder_ridge_relative) * (row_count - 1)
            )
            decoder = np.linalg.solve(
                consensus.T @ consensus
                + decoder_ridge * np.eye(shared_rank),
                consensus.T
                @ (
                    matrices[name]
                    - np.asarray(pca[name]["mean"])[None, :]
                ),
            )
        else:
            encoder = np.zeros((view_rank, 0), dtype=np.float64)
            predicted = np.zeros((row_count, 0), dtype=np.float64)
            decoder = np.zeros(
                (0, matrices[name].shape[1]),
                dtype=np.float64,
            )
        formation_predictions[name] = predicted.astype(np.float32)
        view_states[name] = {
            "mean": np.asarray(pca[name]["mean"], dtype=np.float32),
            "components": np.asarray(
                pca[name]["components"],
                dtype=np.float32,
            ),
            "scales": np.asarray(
                pca[name]["scales"],
                dtype=np.float32,
            ),
            "encoder": encoder.astype(np.float32),
            "decoder": decoder.astype(np.float32),
        }
    state = {
        "view_names": names,
        "shared_rank": int(shared_rank),
        "consensus": consensus.astype(np.float32),
        "views": view_states,
        "formation_predictions": formation_predictions,
    }
    metadata = {
        "view_pca_ranks": {
            name: int(pca[name]["rank"]) for name in names
        },
        "available_shared_rank": int(available_rank),
        "observed_shared_eigenvalues": observed_values[
            : min(int(requested_shared_rank), len(observed_values))
        ].tolist(),
    }
    return state, metadata


def _component_agreement(
    predictions: Mapping[str, np.ndarray],
    names: tuple[str, ...],
) -> np.ndarray:
    rank = next(iter(predictions.values())).shape[1]
    if rank == 0:
        return np.empty(0, dtype=np.float64)
    standardized: list[np.ndarray] = []
    for name in names:
        value = np.asarray(predictions[name], dtype=np.float64)
        centered = value - value.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(centered, axis=0, keepdims=True)
        standardized.append(centered / np.maximum(norm, 1e-12))
    pair_scores: list[np.ndarray] = []
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            pair_scores.append(
                np.sum(
                    standardized[left] * standardized[right],
                    axis=0,
                )
            )
    return np.mean(np.stack(pair_scores, axis=0), axis=0)


def fit_multiview_maxvar_gcca(
    views: Mapping[str, np.ndarray],
    *,
    pca_rank_max: int,
    pca_eigenvalue_relative_floor: float,
    rank_calibration_count: int,
    component_agreement_min: float,
    null_count: int,
    null_quantile: float,
    maximum_shared_rank: int,
    encoder_ridge_relative: float,
    decoder_ridge_relative: float,
    seed: int,
    key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a shared latent with formation-internal held-out rank selection."""

    names, matrices, row_count = _validate_views(views)
    if int(pca_rank_max) < 1 or int(maximum_shared_rank) < 0:
        raise ValueError("rank bounds are invalid")
    if (
        int(rank_calibration_count) < 4
        or int(rank_calibration_count) > row_count - 4
    ):
        raise ValueError("rank calibration count is invalid")
    if int(null_count) < 1:
        raise ValueError("null_count must be positive")
    if not -1.0 <= float(component_agreement_min) <= 1.0:
        raise ValueError("component_agreement_min is invalid")
    if not 0.5 < float(null_quantile) < 1.0:
        raise ValueError("null_quantile must be between 0.5 and 1")
    if (
        float(pca_eigenvalue_relative_floor) <= 0
        or float(encoder_ridge_relative) < 0
        or float(decoder_ridge_relative) < 0
    ):
        raise ValueError("floor and ridge values must be non-negative")

    split_rng = np.random.default_rng(
        _stable_seed(seed, key, "formation-rank-split")
    )
    shuffled = split_rng.permutation(row_count)
    calibration_indices = np.sort(
        shuffled[: int(rank_calibration_count)]
    )
    core_indices = np.sort(
        shuffled[int(rank_calibration_count) :]
    )
    core_views = {
        name: matrices[name][core_indices] for name in names
    }
    candidate_state, core_metadata = _fit_fixed_rank(
        names,
        core_views,
        pca_rank_max=int(pca_rank_max),
        pca_eigenvalue_relative_floor=float(
            pca_eigenvalue_relative_floor
        ),
        requested_shared_rank=int(maximum_shared_rank),
        encoder_ridge_relative=float(encoder_ridge_relative),
        decoder_ridge_relative=float(decoder_ridge_relative),
    )
    candidate_rank = int(candidate_state["shared_rank"])
    calibration_predictions = {
        name: encode_view(
            candidate_state,
            name,
            matrices[name][calibration_indices],
        )
        for name in names
    }
    observed_agreement = _component_agreement(
        calibration_predictions,
        names,
    )
    null_rng = np.random.default_rng(
        _stable_seed(seed, key, "held-out-rank-null")
    )
    null_agreement = np.empty(
        (int(null_count), candidate_rank),
        dtype=np.float64,
    )
    for null_index in range(int(null_count)):
        permuted = {
            name: calibration_predictions[name][
                null_rng.permutation(len(calibration_indices))
            ]
            for name in names
        }
        null_agreement[null_index] = _component_agreement(
            permuted,
            names,
        )
    thresholds = (
        np.quantile(
            null_agreement,
            float(null_quantile),
            axis=0,
        )
        if candidate_rank
        else np.empty(0, dtype=np.float64)
    )
    shared_rank = 0
    for observed, threshold in zip(observed_agreement, thresholds):
        if (
            observed <= threshold
            or observed < float(component_agreement_min)
        ):
            break
        shared_rank += 1
    rank_ceiling_hit = bool(
        candidate_rank > 0 and shared_rank == candidate_rank
    )

    state, full_metadata = _fit_fixed_rank(
        names,
        matrices,
        pca_rank_max=int(pca_rank_max),
        pca_eigenvalue_relative_floor=float(
            pca_eigenvalue_relative_floor
        ),
        requested_shared_rank=int(shared_rank),
        encoder_ridge_relative=float(encoder_ridge_relative),
        decoder_ridge_relative=float(decoder_ridge_relative),
    )
    finite_arrays: list[np.ndarray] = [
        observed_agreement,
        thresholds,
        null_agreement,
        np.asarray(state["consensus"]),
    ]
    for name in names:
        finite_arrays.extend(state["views"][name].values())
    audit = {
        "method": (
            "six_view_MAXVAR_GCCA_formation_internal_heldout_"
            "parallel_analysis_linear_encoder_decoder_v1_1"
        ),
        "view_names": list(names),
        "view_count": len(names),
        "formation_episode_count": row_count,
        "rank_selection_core_episode_count": len(core_indices),
        "rank_selection_calibration_episode_count": len(
            calibration_indices
        ),
        "rank_selection_core_index_sha256": array_sha256(
            core_indices.astype(np.int64)
        ),
        "rank_selection_calibration_index_sha256": array_sha256(
            calibration_indices.astype(np.int64)
        ),
        "pca_rank_max": int(pca_rank_max),
        "pca_eigenvalue_relative_floor": float(
            pca_eigenvalue_relative_floor
        ),
        "view_pca_ranks": full_metadata["view_pca_ranks"],
        "core_view_pca_ranks": core_metadata["view_pca_ranks"],
        "null_method": (
            "formation_internal_calibration_independent_episode_"
            "permutation_per_view"
        ),
        "null_count": int(null_count),
        "null_quantile": float(null_quantile),
        "maximum_shared_rank": int(maximum_shared_rank),
        "candidate_shared_rank": candidate_rank,
        "component_agreement_min": float(component_agreement_min),
        "componentwise_calibration_agreement": (
            observed_agreement.tolist()
        ),
        "permutation_null_thresholds": thresholds.tolist(),
        "shared_rank": int(shared_rank),
        "rank_ceiling_hit": rank_ceiling_hit,
        "full_observed_shared_eigenvalues": full_metadata[
            "observed_shared_eigenvalues"
        ],
        "encoder_ridge_relative": float(encoder_ridge_relative),
        "decoder_ridge_relative": float(decoder_ridge_relative),
        "rank_zero_allowed": True,
        "formation_label_access": False,
        "causal_gold_access": False,
        "all_finite": all(
            np.isfinite(value).all() for value in finite_arrays
        ),
    }
    return state, audit


def encode_view(
    state: Mapping[str, Any],
    view_name: str,
    values: np.ndarray,
) -> np.ndarray:
    if view_name not in state["views"]:
        raise KeyError(f"unknown view: {view_name}")
    view = state["views"][view_name]
    matrix = np.asarray(values, dtype=np.float64)
    mean = np.asarray(view["mean"], dtype=np.float64)
    components = np.asarray(view["components"], dtype=np.float64)
    scales = np.asarray(view["scales"], dtype=np.float64)
    encoder = np.asarray(view["encoder"], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != mean.shape[0]:
        raise ValueError("view values have the wrong width")
    whitened = (
        (matrix - mean[None, :]) @ components
    ) / scales[None, :]
    result = whitened @ encoder
    if not np.isfinite(result).all():
        raise ValueError("encoded view is not finite")
    return result.astype(np.float32)


def decode_view(
    state: Mapping[str, Any],
    view_name: str,
    latent: np.ndarray,
) -> np.ndarray:
    if view_name not in state["views"]:
        raise KeyError(f"unknown view: {view_name}")
    view = state["views"][view_name]
    values = np.asarray(latent, dtype=np.float64)
    mean = np.asarray(view["mean"], dtype=np.float64)
    decoder = np.asarray(view["decoder"], dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != int(state["shared_rank"])
    ):
        raise ValueError("latent values have the wrong shared rank")
    result = mean[None, :] + values @ decoder
    if not np.isfinite(result).all():
        raise ValueError("decoded view is not finite")
    return result.astype(np.float32)


def translate_view(
    state: Mapping[str, Any],
    source_view: str,
    target_view: str,
    values: np.ndarray,
) -> np.ndarray:
    return decode_view(
        state,
        target_view,
        encode_view(state, source_view, values),
    )


def state_to_arrays(
    state: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    names = tuple(str(name) for name in state["view_names"])
    arrays: dict[str, np.ndarray] = {
        "view_names": np.asarray(names),
        "shared_rank": np.asarray(
            [int(state["shared_rank"])],
            dtype=np.int64,
        ),
        "consensus": np.asarray(
            state["consensus"],
            dtype=np.float32,
        ),
    }
    for index, name in enumerate(names):
        view = state["views"][name]
        for field in (
            "mean",
            "components",
            "scales",
            "encoder",
            "decoder",
        ):
            arrays[f"view_{index}_{field}"] = np.asarray(
                view[field],
                dtype=np.float32,
            )
        arrays[f"view_{index}_formation_prediction"] = np.asarray(
            state["formation_predictions"][name],
            dtype=np.float32,
        )
    return arrays


def state_from_arrays(
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    names = tuple(str(value) for value in arrays["view_names"].tolist())
    shared_rank = int(np.asarray(arrays["shared_rank"]).reshape(-1)[0])
    views: dict[str, dict[str, np.ndarray]] = {}
    formation_predictions: dict[str, np.ndarray] = {}
    for index, name in enumerate(names):
        views[name] = {
            field: np.asarray(
                arrays[f"view_{index}_{field}"],
                dtype=np.float32,
            )
            for field in (
                "mean",
                "components",
                "scales",
                "encoder",
                "decoder",
            )
        }
        formation_predictions[name] = np.asarray(
            arrays[f"view_{index}_formation_prediction"],
            dtype=np.float32,
        )
    state = {
        "view_names": names,
        "shared_rank": shared_rank,
        "consensus": np.asarray(
            arrays["consensus"],
            dtype=np.float32,
        ),
        "views": views,
        "formation_predictions": formation_predictions,
    }
    for name in names:
        if views[name]["encoder"].shape[1] != shared_rank:
            raise ValueError("serialized encoder rank mismatch")
        if views[name]["decoder"].shape[0] != shared_rank:
            raise ValueError("serialized decoder rank mismatch")
    return state


def state_array_sha256(
    arrays: Mapping[str, np.ndarray],
) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        digest.update(name.encode("utf-8"))
        value = np.ascontiguousarray(arrays[name])
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(
            json.dumps(value.shape, separators=(",", ":")).encode("ascii")
        )
        digest.update(value.view(np.uint8))
    return digest.hexdigest()
