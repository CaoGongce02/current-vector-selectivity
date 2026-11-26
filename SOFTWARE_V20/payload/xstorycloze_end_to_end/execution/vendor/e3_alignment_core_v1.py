#!/usr/bin/env python3
"""E3 formation-only rank-2 constructors, banks, and paired inference."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


MODELS = (
    "qwen3_8b",
    "llama_3_2_3b_instruct",
    "qwen3_14b",
    "gemma_3_12b_it",
    "deepseek_r1_distill_qwen_7b",
)
FIXED_EDGES = (
    ("qwen3_8b", "llama_3_2_3b_instruct"),
    ("llama_3_2_3b_instruct", "qwen3_8b"),
    ("qwen3_8b", "qwen3_14b"),
    ("qwen3_14b", "qwen3_8b"),
)
CONSTRUCTIONS = ("pairwise_rank2", "cohort3_rank2", "joint5_rank2")
HET3 = ("qwen3_8b", "llama_3_2_3b_instruct", "gemma_3_12b_it")
QWEN3 = ("qwen3_8b", "qwen3_14b", "deepseek_r1_distill_qwen_7b")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def stable_seed(base: int, *parts: str) -> int:
    raw = "|".join([str(int(base)), *(str(part) for part in parts)]).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16) % (2**32)


def array_bundle_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(value.shape, separators=(",", ":")).encode("ascii"))
        digest.update(value.view(np.uint8))
    return digest.hexdigest()


@dataclass(frozen=True)
class AlignmentConfig:
    shared_rank: int = 2
    pca_rank_max: int = 64
    pca_eigenvalue_relative_floor: float = 1e-8
    encoder_ridge_relative: float = 0.1
    decoder_ridge_relative: float = 0.0


def _pca(values: np.ndarray, config: AlignmentConfig) -> dict[str, np.ndarray]:
    matrix = np.asarray(values, dtype=np.float64)
    require(matrix.ndim == 2 and matrix.shape[0] >= 4, "invalid view matrix")
    require(np.isfinite(matrix).all(), "nonfinite view matrix")
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    gram = centered @ centered.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    require(len(eigenvalues) > 0 and float(eigenvalues[0]) > 0.0, "view has no variance")
    floor = max(float(eigenvalues[0]) * config.pca_eigenvalue_relative_floor, np.finfo(np.float64).eps)
    rank = min(config.pca_rank_max, int(np.sum(eigenvalues > floor)), matrix.shape[0] - 1, matrix.shape[1])
    require(rank >= config.shared_rank, "PCA rank below shared rank")
    singular = np.sqrt(eigenvalues[:rank])
    components = (centered.T @ eigenvectors[:, :rank]) / singular[None, :]
    scales = singular / math.sqrt(matrix.shape[0] - 1)
    whitened = (centered @ components) / scales[None, :]
    return {"mean": mean, "components": components, "scales": scales, "whitened": whitened}


def _fix_signs(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    for index in range(result.shape[1]):
        pivot = int(np.argmax(np.abs(result[:, index])))
        if result[pivot, index] < 0:
            result[:, index] *= -1.0
    return result


def fit_fixed_rank_gcca(views: Mapping[str, np.ndarray], config: AlignmentConfig) -> dict[str, Any]:
    names = tuple(str(name) for name in views)
    require(len(names) >= 4 and len(set(names)) == len(names), "invalid view set")
    matrices = {name: np.asarray(views[name], dtype=np.float64) for name in names}
    row_counts = {value.shape[0] for value in matrices.values()}
    require(len(row_counts) == 1, "formation row count differs across views")
    row_count = next(iter(row_counts))
    pca = {name: _pca(matrices[name], config) for name in names}
    operator = np.zeros((row_count, row_count), dtype=np.float64)
    for name in names:
        q_basis = pca[name]["whitened"] / math.sqrt(row_count - 1)
        operator += q_basis @ q_basis.T
    operator /= len(names)
    eigenvalues, eigenvectors = np.linalg.eigh(operator)
    order = np.argsort(eigenvalues)[::-1]
    consensus = _fix_signs(eigenvectors[:, order[: config.shared_rank]]) * math.sqrt(row_count - 1)
    state_views: dict[str, dict[str, np.ndarray]] = {}
    predictions: dict[str, np.ndarray] = {}
    for name in names:
        whitened = pca[name]["whitened"]
        encoder_ridge = config.encoder_ridge_relative * (row_count - 1)
        encoder = np.linalg.solve(
            whitened.T @ whitened + encoder_ridge * np.eye(whitened.shape[1]),
            whitened.T @ consensus,
        )
        decoder_ridge = config.decoder_ridge_relative * (row_count - 1)
        decoder = np.linalg.solve(
            consensus.T @ consensus + decoder_ridge * np.eye(config.shared_rank),
            consensus.T @ (matrices[name] - pca[name]["mean"][None, :]),
        )
        predictions[name] = (whitened @ encoder).astype(np.float32)
        state_views[name] = {
            "mean": pca[name]["mean"].astype(np.float32),
            "components": pca[name]["components"].astype(np.float32),
            "scales": pca[name]["scales"].astype(np.float32),
            "encoder": encoder.astype(np.float32),
            "decoder": decoder.astype(np.float32),
        }
    state = {
        "view_names": names,
        "shared_rank": config.shared_rank,
        "consensus": consensus.astype(np.float32),
        "views": state_views,
        "formation_predictions": predictions,
        "metadata": {
            "method": "fixed_rank_MAXVAR_GCCA_formation_only_v1",
            "row_count": row_count,
            "shared_rank": config.shared_rank,
            "pca_rank_max": config.pca_rank_max,
            "pca_eigenvalue_relative_floor": config.pca_eigenvalue_relative_floor,
            "encoder_ridge_relative": config.encoder_ridge_relative,
            "decoder_ridge_relative": config.decoder_ridge_relative,
            "label_access": False,
            "outcome_access": False,
        },
    }
    validate_state(state, names)
    return state


def encode_view(state: Mapping[str, Any], name: str, values: np.ndarray) -> np.ndarray:
    require(name in state["views"], f"unknown view: {name}")
    view = state["views"][name]
    matrix = np.asarray(values, dtype=np.float64)
    mean = np.asarray(view["mean"], dtype=np.float64)
    require(matrix.ndim == 2 and matrix.shape[1] == len(mean), "encode width mismatch")
    whitened = ((matrix - mean[None, :]) @ np.asarray(view["components"], dtype=np.float64)) / np.asarray(view["scales"], dtype=np.float64)[None, :]
    result = whitened @ np.asarray(view["encoder"], dtype=np.float64)
    require(np.isfinite(result).all(), "nonfinite encoding")
    return result.astype(np.float32)


def decode_view(state: Mapping[str, Any], name: str, latent: np.ndarray) -> np.ndarray:
    require(name in state["views"], f"unknown view: {name}")
    view = state["views"][name]
    z = np.asarray(latent, dtype=np.float64)
    require(z.ndim == 2 and z.shape[1] == int(state["shared_rank"]), "decode rank mismatch")
    result = np.asarray(view["mean"], dtype=np.float64)[None, :] + z @ np.asarray(view["decoder"], dtype=np.float64)
    require(np.isfinite(result).all(), "nonfinite decoding")
    return result.astype(np.float32)


def rescale_rows(values: np.ndarray, target_norm: float) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    require(np.all(norms > 1e-12), "mapped residual collapsed")
    return (matrix * (float(target_norm) / norms)[:, None]).astype(np.float32)


def mapped_antisymmetric(state: Mapping[str, Any], sender: str, receiver: str, sender_values: np.ndarray, target_norm: float) -> np.ndarray:
    latent = encode_view(state, f"T2__{sender}", sender_values)
    positive = decode_view(state, f"T2__{receiver}", latent)
    negative = decode_view(state, f"T2__{receiver}", -latent)
    return rescale_rows(0.5 * (positive.astype(np.float64) - negative.astype(np.float64)), target_norm)


def receiver_random_directions(
    receiver_view: Mapping[str, np.ndarray], pair_ids: Sequence[str], *, target_norm: float, base_seed: int, receiver: str
) -> np.ndarray:
    components = np.asarray(receiver_view["components"], dtype=np.float64)
    scales = np.asarray(receiver_view["scales"], dtype=np.float64)
    rows = []
    for pair_id in pair_ids:
        rng = np.random.default_rng(stable_seed(base_seed, receiver, str(pair_id), "shared_pca_covariance_random"))
        vector = components @ (rng.standard_normal(len(scales)) * scales)
        norm = float(np.linalg.norm(vector))
        require(norm > 1e-12, "random residual collapsed")
        rows.append((vector * (float(target_norm) / norm)).astype(np.float32))
    result = np.stack(rows)
    require(np.isfinite(result).all(), "nonfinite random residual")
    return result


def state_to_arrays(state: Mapping[str, Any]) -> dict[str, np.ndarray]:
    names = tuple(state["view_names"])
    arrays: dict[str, np.ndarray] = {
        "view_names": np.asarray(names),
        "shared_rank": np.asarray([state["shared_rank"]], dtype=np.int64),
        "consensus": np.asarray(state["consensus"], dtype=np.float32),
    }
    for index, name in enumerate(names):
        for field in ("mean", "components", "scales", "encoder", "decoder"):
            arrays[f"view_{index}_{field}"] = np.asarray(state["views"][name][field], dtype=np.float32)
        arrays[f"view_{index}_formation_prediction"] = np.asarray(state["formation_predictions"][name], dtype=np.float32)
    return arrays


def state_from_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    names = tuple(str(value) for value in np.asarray(arrays["view_names"]).tolist())
    rank = int(np.asarray(arrays["shared_rank"]).reshape(-1)[0])
    state = {
        "view_names": names,
        "shared_rank": rank,
        "consensus": np.asarray(arrays["consensus"], dtype=np.float32),
        "views": {},
        "formation_predictions": {},
    }
    for index, name in enumerate(names):
        state["views"][name] = {field: np.asarray(arrays[f"view_{index}_{field}"], dtype=np.float32) for field in ("mean", "components", "scales", "encoder", "decoder")}
        state["formation_predictions"][name] = np.asarray(arrays[f"view_{index}_formation_prediction"], dtype=np.float32)
    validate_state(state, names)
    return state


def validate_state(state: Mapping[str, Any], expected_names: Sequence[str]) -> None:
    names = tuple(state["view_names"])
    require(names == tuple(expected_names), "state view order mismatch")
    require(int(state["shared_rank"]) == 2, "state is not rank 2")
    require(set(state["views"]) == set(names), "state view set mismatch")
    for name in names:
        view = state["views"][name]
        require(np.asarray(view["encoder"]).shape[1] == 2, "encoder rank mismatch")
        require(np.asarray(view["decoder"]).shape[0] == 2, "decoder rank mismatch")
        require(all(np.isfinite(np.asarray(value)).all() for value in view.values()), "state contains nonfinite values")


def validate_role_firewall(fit_ids: Sequence[str], evaluation_ids: Sequence[str], candidate_ids: Sequence[str]) -> dict[str, int]:
    fit, evaluation, candidate = set(fit_ids), set(evaluation_ids), set(candidate_ids)
    require(len(fit) == len(fit_ids) == 512, "formation IDs are not 512 unique pairs")
    require(len(evaluation) == len(evaluation_ids) == 28, "evaluation IDs are not 28 unique pairs")
    require(len(candidate) == len(candidate_ids) == 156, "candidate IDs are not 156 unique pairs")
    require(not fit & evaluation, "formation/evaluation overlap")
    require(not fit & candidate, "formation/candidate overlap")
    require(evaluation <= candidate, "evaluation targets absent from candidate pool")
    return {"fit_evaluation_overlap": 0, "fit_candidate_overlap": 0, "evaluation_candidate_overlap": len(evaluation & candidate)}


def fit_new_states(formation_views: Mapping[str, np.ndarray], config: AlignmentConfig) -> dict[str, dict[str, Any]]:
    expected = tuple(f"{template}__{model}" for model in MODELS for template in ("T1", "T2"))
    require(set(formation_views) == set(expected), "formation must contain exactly ten T1/T2 views")
    result = {
        "pairwise_qwen3_8b__llama_3_2_3b_instruct": fit_fixed_rank_gcca(
            {name: formation_views[name] for name in expected if name.split("__", 1)[1] in {"qwen3_8b", "llama_3_2_3b_instruct"}}, config
        ),
        "pairwise_qwen3_8b__qwen3_14b": fit_fixed_rank_gcca(
            {name: formation_views[name] for name in expected if name.split("__", 1)[1] in {"qwen3_8b", "qwen3_14b"}}, config
        ),
        "joint5": fit_fixed_rank_gcca({name: formation_views[name] for name in expected}, config),
    }
    return result


def state_key(construction: str, sender: str, receiver: str) -> str:
    pair = frozenset((sender, receiver))
    if construction == "pairwise_rank2":
        if pair == frozenset(("qwen3_8b", "llama_3_2_3b_instruct")):
            return "pairwise_qwen3_8b__llama_3_2_3b_instruct"
        if pair == frozenset(("qwen3_8b", "qwen3_14b")):
            return "pairwise_qwen3_8b__qwen3_14b"
    if construction == "cohort3_rank2":
        return "cohort3_het3" if "llama_3_2_3b_instruct" in pair else "cohort3_qwen_family"
    if construction == "joint5_rank2":
        return "joint5"
    raise RuntimeError("edge/construction outside frozen E3 grid")


def _max_stat_intervals(vectors: Mapping[str, Mapping[str, float]], *, seed: int, resamples: int, confidence: float) -> dict[str, Any]:
    keys = tuple(sorted(vectors))
    pair_ids = tuple(sorted(next(iter(vectors.values()))))
    require(all(tuple(sorted(value)) == pair_ids for value in vectors.values()), "bootstrap pair grid mismatch")
    matrix = np.asarray([[float(vectors[key][pair]) for pair in pair_ids] for key in keys], dtype=np.float64)
    require(np.isfinite(matrix).all(), "nonfinite inferential vector")
    points = matrix.mean(axis=1)
    rng = np.random.default_rng(seed)
    boot = np.empty((resamples, len(keys)), dtype=np.float64)
    for index in range(resamples):
        draw = rng.integers(0, len(pair_ids), size=len(pair_ids))
        boot[index] = matrix[:, draw].mean(axis=1)
    critical = float(np.quantile(np.max(np.abs(boot - points[None, :]), axis=1), confidence))
    return {
        "method": "shared_draw_pair_cluster_max_absolute_deviation",
        "confidence": confidence,
        "resamples": resamples,
        "critical_value": critical,
        "cells": {key: {"point": float(points[i]), "ci_low": float(points[i] - critical), "ci_high": float(points[i] + critical)} for i, key in enumerate(keys)},
    }


def _split_family_intervals(
    splits: Mapping[str, Mapping[str, float]], *, seed: int, resamples: int, confidence: float
) -> dict[str, Any]:
    level_keys = tuple(sorted(splits))
    pair_ids = tuple(sorted(next(iter(splits.values()))))
    require(len(level_keys) == 6 and all(tuple(sorted(value)) == pair_ids for value in splits.values()), "split grid mismatch")
    level_matrix = np.asarray([[float(splits[key][pair]) for pair in pair_ids] for key in level_keys], dtype=np.float64)
    reduction_keys = ("joint5_split_reduction|inbound", "joint5_split_reduction|outbound")

    def derived(level_means: np.ndarray) -> np.ndarray:
        by_key = {key: level_means[index] for index, key in enumerate(level_keys)}
        return np.asarray(
            [
                abs(by_key[f"cohort3_rank2|{direction}"]) - abs(by_key[f"joint5_rank2|{direction}"])
                for direction in ("inbound", "outbound")
            ],
            dtype=np.float64,
        )

    level_points = level_matrix.mean(axis=1)
    reduction_points = derived(level_points)
    points = np.concatenate((level_points, reduction_points))
    keys = level_keys + reduction_keys
    rng = np.random.default_rng(seed)
    boot = np.empty((resamples, len(keys)), dtype=np.float64)
    for index in range(resamples):
        draw = rng.integers(0, len(pair_ids), size=len(pair_ids))
        level_means = level_matrix[:, draw].mean(axis=1)
        boot[index] = np.concatenate((level_means, derived(level_means)))
    critical = float(np.quantile(np.max(np.abs(boot - points[None, :]), axis=1), confidence))
    return {
        "method": "shared_draw_pair_cluster_max_absolute_deviation_with_bootstrap_recomputed_absolute_split_reduction",
        "confidence": confidence,
        "resamples": resamples,
        "critical_value": critical,
        "cells": {key: {"point": float(points[i]), "ci_low": float(points[i] - critical), "ci_high": float(points[i] + critical)} for i, key in enumerate(keys)},
    }


def build_inference(rows: Sequence[Mapping[str, Any]], *, seed: int, resamples: int, confidence: float) -> dict[str, Any]:
    require(len(rows) > 0, "no scorer rows")
    grouped: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for row in rows:
        alignment, edge, pair_id = str(row["alignment"]), str(row["edge"]), str(row["pair_id"])
        require(alignment in CONSTRUCTIONS, "unknown alignment")
        require(tuple(edge.split("->")) in FIXED_EDGES, "unknown edge")
        key = (alignment, edge, pair_id)
        grouped.setdefault(key, {"primary": [], "secondary": []})
        arms = row["arms"]
        grouped[key]["primary"].append(float(arms["own"]["gold_margin"]) - float(arms["semantic_hard_wrong"]["gold_margin"]))
        grouped[key]["secondary"].append(float(arms["own"]["gold_margin"]) - float(arms["matched_random"]["gold_margin"]))
    require(all(len(value["primary"]) == len(value["secondary"]) == 2 for value in grouped.values()), "each pair cell must have two variants")
    level: dict[str, dict[str, dict[str, float]]] = {"primary": {}, "secondary": {}}
    for endpoint in level:
        for (alignment, edge, pair_id), values in grouped.items():
            cell = f"{alignment}|{edge}"
            level[endpoint].setdefault(cell, {})[pair_id] = float(np.mean(values[endpoint]))
    require(all(len(level[endpoint]) == 12 and all(len(vector) == 28 for vector in level[endpoint].values()) for endpoint in level), "inference grid must be 12 cells by 28 pairs")
    context: dict[str, dict[str, dict[str, float]]] = {"primary": {}, "secondary": {}}
    for endpoint in level:
        for sender, receiver in FIXED_EDGES:
            edge = f"{sender}->{receiver}"
            base = level[endpoint][f"cohort3_rank2|{edge}"]
            for alignment in ("pairwise_rank2", "joint5_rank2"):
                other = level[endpoint][f"{alignment}|{edge}"]
                context[endpoint][f"{alignment}_minus_cohort3|{edge}"] = {pair: other[pair] - base[pair] for pair in base}
    result = {
        "primary_levels": _max_stat_intervals(level["primary"], seed=stable_seed(seed, "primary_levels"), resamples=resamples, confidence=confidence),
        "primary_context_changes": _max_stat_intervals(context["primary"], seed=stable_seed(seed, "primary_context"), resamples=resamples, confidence=confidence),
        "secondary_levels": _max_stat_intervals(level["secondary"], seed=stable_seed(seed, "secondary_levels"), resamples=resamples, confidence=confidence),
        "secondary_context_changes": _max_stat_intervals(context["secondary"], seed=stable_seed(seed, "secondary_context"), resamples=resamples, confidence=confidence),
    }
    splits: dict[str, dict[str, float]] = {}
    for alignment in CONSTRUCTIONS:
        for direction, left_edge, right_edge in (
            ("inbound", "llama_3_2_3b_instruct->qwen3_8b", "qwen3_14b->qwen3_8b"),
            ("outbound", "qwen3_8b->llama_3_2_3b_instruct", "qwen3_8b->qwen3_14b"),
        ):
            left = level["primary"][f"{alignment}|{left_edge}"]
            right = level["primary"][f"{alignment}|{right_edge}"]
            splits[f"{alignment}|{direction}"] = {pair: left[pair] - right[pair] for pair in left}
    result["split_family"] = _split_family_intervals(splits, seed=stable_seed(seed, "split_family"), resamples=resamples, confidence=confidence)
    return result
