"""Pure helpers for the development-only causal bottleneck localization run.

The module deliberately accepts arrays and identifiers only.  It cannot load
dataset payloads, labels for fitting, validation records, or holdout files.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


PRIMARY_CHANNELS = ("E", "L", "D_raw", "C", "I")
CODECS = (
    "af3c_32slot_global_signed_top4",
    "fixed_dct_dense_rank4",
    "fixed_four_group_signed_top1_each",
)


def exact_norm_rows(
    values: np.ndarray, target_norm: float, *, minimum_norm: float = 1e-12
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("directions must be a finite two-dimensional matrix")
    if not np.isfinite(target_norm) or target_norm <= 0:
        raise ValueError("target norm must be finite and positive")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if np.any(norms <= minimum_norm):
        raise ValueError("direction contains a near-zero row")
    scaled = matrix * (float(target_norm) / norms)[:, None]
    # One second pass removes float32 rounding without changing direction.
    second = np.linalg.norm(scaled.astype(np.float64), axis=1)
    scaled = scaled * (float(target_norm) / second)[:, None]
    if not np.isfinite(scaled).all():
        raise RuntimeError("normalized direction contains NaN/Inf")
    return scaled.astype(np.float32)


def build_self_raw_bank(
    fit_values: np.ndarray, selection_values: np.ndarray, target_norm: float
) -> tuple[np.ndarray, dict[str, Any]]:
    fit = np.asarray(fit_values, dtype=np.float32)
    selection = np.asarray(selection_values, dtype=np.float32)
    if fit.ndim != 2 or selection.ndim != 2 or fit.shape[1] != selection.shape[1]:
        raise ValueError("fit and selection channel matrices are incompatible")
    center = fit.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = selection - center[None, :]
    bank = exact_norm_rows(centered, target_norm)
    norms = np.linalg.norm(bank.astype(np.float64), axis=1)
    return bank, {
        "fit_center_sha256": hashlib.sha256(center.tobytes()).hexdigest(),
        "selection_centered_l2_mean": float(
            np.linalg.norm(centered.astype(np.float64), axis=1).mean()
        ),
        "target_norm": float(target_norm),
        "norm_max_abs_error": float(np.max(np.abs(norms - float(target_norm)))),
        "all_finite": bool(np.isfinite(bank).all()),
        "construction_label_access": False,
        "validation_access": False,
    }


def deterministic_permutation(count: int, seed: int, key: str) -> np.ndarray:
    if count < 2:
        raise ValueError("permutation requires at least two rows")
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    local_seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(local_seed)
    order = rng.permutation(count)
    identity = np.arange(count)
    for shift in range(count):
        candidate = np.roll(order, shift)
        if not np.any(candidate == identity):
            return candidate.astype(np.int64)
    raise RuntimeError("failed to construct deterministic derangement")


def covariance_correlation(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("covariance comparison requires equal matrices")
    ca = np.cov(a, rowvar=False)
    cb = np.cov(b, rowvar=False)
    va = ca.reshape(-1)
    vb = cb.reshape(-1)
    if np.std(va) == 0 or np.std(vb) == 0:
        return 1.0 if np.array_equal(va, vb) else 0.0
    return float(np.corrcoef(va, vb)[0, 1])


def _fixed_dct_basis(width: int, rank: int = 4) -> np.ndarray:
    if width < rank or rank <= 0:
        raise ValueError("invalid DCT rank")
    positions = np.arange(width, dtype=np.float64)[:, None]
    frequencies = np.arange(rank, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * (positions + 0.5) * frequencies / float(width))
    basis[:, 0] *= 1.0 / np.sqrt(float(width))
    if rank > 1:
        basis[:, 1:] *= np.sqrt(2.0 / float(width))
    return basis.astype(np.float32)


def apply_fixed_budget_codec(
    dense: np.ndarray, method: str, *, communicated_values: int = 4
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = np.asarray(dense, dtype=np.float32)
    squeeze = matrix.ndim == 1
    if squeeze:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] < communicated_values:
        raise ValueError("invalid dense Board message")
    if method not in CODECS:
        raise ValueError(f"unregistered codec: {method}")
    width = matrix.shape[1]
    encoded = np.zeros_like(matrix)
    metadata: dict[str, Any] = {
        "method": method,
        "slot_width": width,
        "communicated_real_values": communicated_values,
        "label_access": False,
    }
    if method == "af3c_32slot_global_signed_top4":
        order = np.argsort(-np.abs(matrix), axis=1, kind="stable")
        chosen = order[:, :communicated_values]
        np.put_along_axis(encoded, chosen, np.take_along_axis(matrix, chosen, axis=1), axis=1)
        metadata["active_slot_count_min"] = int(np.count_nonzero(encoded, axis=1).min())
        metadata["active_slot_count_max"] = int(np.count_nonzero(encoded, axis=1).max())
    elif method == "fixed_dct_dense_rank4":
        basis = _fixed_dct_basis(width, communicated_values)
        coefficients = matrix @ basis
        encoded = coefficients @ basis.T
        metadata["basis_sha256"] = hashlib.sha256(basis.tobytes()).hexdigest()
        metadata["rank"] = communicated_values
        metadata["active_slot_count_min"] = width
        metadata["active_slot_count_max"] = width
    else:
        if width % communicated_values != 0:
            raise ValueError("slot width must divide into four fixed groups")
        group_width = width // communicated_values
        for group in range(communicated_values):
            start = group * group_width
            stop = start + group_width
            local = matrix[:, start:stop]
            selected = np.argmax(np.abs(local), axis=1)
            encoded[np.arange(len(matrix)), start + selected] = local[
                np.arange(len(matrix)), selected
            ]
        metadata["group_width"] = group_width
        metadata["active_slot_count_min"] = int(np.count_nonzero(encoded, axis=1).min())
        metadata["active_slot_count_max"] = int(np.count_nonzero(encoded, axis=1).max())
    metadata["finite"] = bool(np.isfinite(encoded).all())
    metadata["encoded_sha256"] = hashlib.sha256(encoded.tobytes()).hexdigest()
    return (encoded[0] if squeeze else encoded), metadata


def causal_gate(
    current: np.ndarray,
    counterfactual: np.ndarray,
    *,
    mean_min: float,
    positive_rate_min: float,
) -> dict[str, Any]:
    current_values = np.asarray(current, dtype=np.float64)
    counter_values = np.asarray(counterfactual, dtype=np.float64)
    if current_values.shape != counter_values.shape or current_values.ndim != 1:
        raise ValueError("paired causal margins must be equal one-dimensional arrays")
    effect = current_values - counter_values
    if not np.isfinite(effect).all():
        raise ValueError("causal margin contains NaN/Inf")
    mean = float(effect.mean())
    positive_rate = float(np.mean(effect > 0))
    return {
        "episode_count": len(effect),
        "mean_causal_margin": mean,
        "positive_rate": positive_rate,
        "mean_gate": mean >= float(mean_min),
        "positive_rate_gate": positive_rate >= float(positive_rate_min),
        "mechanism_gate": mean >= float(mean_min)
        and positive_rate >= float(positive_rate_min),
        "values": effect.tolist(),
    }


def oracle_compatibility(snapshot: dict[str, Any]) -> dict[str, Any]:
    recorded = snapshot["compatibility_with_depth_delta_v1"]
    required = (
        "development_file_hash_matches",
        "readout_version_name_matches",
        "model_sets_match",
        "selection_episode_count_matches",
        "selection_episode_ids_hash_matches",
        "board_state_hash_matches",
        "decoder_state_hash_matches",
        "injection_contract_hash_matches",
        "source_hash_matches",
    )
    exact = all(recorded.get(key) is True for key in required)
    return {
        "exactly_gate_reusable": exact,
        "background_only": not exact,
        "mismatches": [key for key in required if recorded.get(key) is not True],
        "verdict": "exact_reuse" if exact else "background_only_not_gate_reusable",
    }
