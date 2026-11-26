"""Depth-residual channels for the development-only anchor-free Board v1.

All fitting functions accept arrays only.  Labels, category definitions,
validation records, and causal metrics are intentionally absent from this API.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
try:
    import torch
except ModuleNotFoundError:  # Local CPU-only contract tests do not require torch.
    torch = None  # type: ignore[assignment]

from iicp.anchor_free_board import AF1State, decode_state
from iicp.anchor_free_causal import normalize_direction


CHANNELS = ("E", "L", "D_raw", "C", "I")


@dataclass
class PredictorState:
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    components: np.ndarray
    coefficients: np.ndarray
    rank_requested: int
    rank_used: int
    lambda_relative: float
    lambda_absolute: float
    eigenvalues: np.ndarray


@dataclass
class ChannelNormalizer:
    mean: np.ndarray
    scale: np.ndarray


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def frozen_depth_indices(block_count: int) -> tuple[int, int]:
    if block_count < 3:
        raise ValueError("depth-delta requires at least three transformer blocks")
    early = max(1, block_count // 3)
    late = min(block_count - 1, (2 * block_count) // 3)
    if not 1 <= early < late < block_count:
        raise AssertionError("invalid frozen depth indices")
    return early, late


def module_path_for(model: torch.nn.Module, target: torch.nn.Module) -> str:
    matches = [name for name, module in model.named_modules() if module is target]
    if len(matches) != 1:
        raise RuntimeError("hook module does not have exactly one runtime path")
    return matches[0]


def _hook_vector(output: Any, position: int) -> torch.Tensor:
    hidden = output[0] if isinstance(output, tuple) else output
    if hidden.ndim != 3:
        raise RuntimeError("transformer block hook did not return a 3D hidden state")
    return hidden[0, position].detach().float().cpu()


def extract_depth_pair_chat(
    bundle: Any,
    messages: list[dict[str, str]],
    *,
    ell_e_1based: int,
    ell_l_1based: int,
    max_tokens: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract E/L in one forward at one native-chat answer-boundary token."""
    if torch is None:
        raise RuntimeError("torch is required for depth extraction")
    from iicp.latent_channel import render_native_chat
    if len(bundle.layers) <= ell_l_1based:
        raise ValueError("frozen late layer escapes the model")
    expected = frozen_depth_indices(len(bundle.layers))
    if expected != (ell_e_1based, ell_l_1based):
        raise ValueError("configured E/L layers differ from the frozen depth rule")
    rendered, prompt_ids = render_native_chat(bundle, messages, max_tokens)
    position = len(prompt_ids) - 1
    captured: dict[str, torch.Tensor] = {}

    def capture_e(_module: Any, _inputs: Any, output: Any) -> None:
        captured["E"] = _hook_vector(output, position)

    def capture_l(_module: Any, _inputs: Any, output: Any) -> None:
        captured["L"] = _hook_vector(output, position)

    early_module = bundle.layers[ell_e_1based - 1]
    late_module = bundle.layers[ell_l_1based - 1]
    hook_e = early_module.register_forward_hook(capture_e)
    hook_l = late_module.register_forward_hook(capture_l)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
    attention_mask = torch.ones_like(input_ids)
    try:
        with torch.inference_mode():
            outputs = bundle.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
    finally:
        hook_e.remove()
        hook_l.remove()
    if set(captured) != {"E", "L"}:
        raise RuntimeError("one or both frozen depth hooks did not fire")
    hidden_e = outputs.hidden_states[ell_e_1based][0, position].float().cpu()
    hidden_l = outputs.hidden_states[ell_l_1based][0, position].float().cpu()
    hook_e_error = float(torch.max(torch.abs(captured["E"] - hidden_e)).item())
    hook_l_error = float(torch.max(torch.abs(captured["L"] - hidden_l)).item())
    if hook_e_error != 0.0 or hook_l_error != 0.0:
        raise RuntimeError("hook outputs disagree with hidden_states block outputs")
    e = captured["E"].numpy().astype(np.float32, copy=True)
    l = captured["L"].numpy().astype(np.float32, copy=True)
    if not np.isfinite(e).all() or not np.isfinite(l).all():
        raise RuntimeError("depth extraction contains NaN/Inf")
    audit = {
        "rendered_prompt_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "prompt_token_count": len(prompt_ids),
        "answer_boundary_token_index": position,
        "answer_boundary_token_id": int(prompt_ids[position]),
        "same_forward": True,
        "same_token_position": True,
        "ell_E_1based": ell_e_1based,
        "ell_L_1based": ell_l_1based,
        "hook_E_runtime_path": module_path_for(bundle.model, early_module),
        "hook_L_runtime_path": module_path_for(bundle.model, late_module),
        "hook_E_vs_hidden_states_max_abs_error": hook_e_error,
        "hook_L_vs_hidden_states_max_abs_error": hook_l_error,
    }
    del input_ids, attention_mask, outputs, hidden_e, hidden_l
    return e, l, audit


def _feature_scale(values: np.ndarray, floor: float) -> np.ndarray:
    scale = np.asarray(values, dtype=np.float64).std(axis=0)
    return np.maximum(scale, float(floor)).astype(np.float32)


def fit_reduced_rank_predictor(
    early_fit: np.ndarray,
    late_fit: np.ndarray,
    *,
    rank: int,
    lambda_relative: float,
    std_floor: float,
    eigenvalue_relative_floor: float,
) -> tuple[PredictorState, dict[str, Any]]:
    """Fit a deterministic label-free reduced-rank ridge predictor E -> L."""
    x = np.asarray(early_fit, dtype=np.float32)
    y = np.asarray(late_fit, dtype=np.float32)
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError("predictor requires paired 2D E/L arrays with equal shape")
    if len(x) < 2 or rank <= 0 or lambda_relative <= 0:
        raise ValueError("invalid predictor contract")
    x_mean = x.mean(axis=0).astype(np.float32)
    y_mean = y.mean(axis=0).astype(np.float32)
    x_scale = _feature_scale(x - x_mean, std_floor)
    y_scale = _feature_scale(y - y_mean, std_floor)
    xs = ((x - x_mean) / x_scale).astype(np.float64)
    ys = ((y - y_mean) / y_scale).astype(np.float64)
    count = len(xs)
    kernel = (xs @ xs.T) / float(count)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    positive = eigenvalues > max(float(eigenvalues[0]), 1.0) * float(
        eigenvalue_relative_floor
    )
    rank_used = min(int(rank), int(np.count_nonzero(positive)), count - 1)
    if rank_used < 1:
        raise RuntimeError("predictor design has no stable nonzero rank")
    values = eigenvalues[:rank_used]
    vectors = eigenvectors[:, :rank_used]
    for column in range(rank_used):
        pivot = int(np.argmax(np.abs(vectors[:, column])))
        if vectors[pivot, column] < 0:
            vectors[:, column] *= -1.0
    lambda_absolute = float(lambda_relative) * float(np.mean(values))
    singular = np.sqrt(float(count) * values)
    components = (xs.T @ vectors / singular[None, :]).astype(np.float32)
    coefficients = (
        (singular / (float(count) * (values + lambda_absolute)))[:, None]
        * (vectors.T @ ys)
    ).astype(np.float32)
    state = PredictorState(
        x_mean=x_mean,
        x_scale=x_scale,
        y_mean=y_mean,
        y_scale=y_scale,
        components=components,
        coefficients=coefficients,
        rank_requested=int(rank),
        rank_used=rank_used,
        lambda_relative=float(lambda_relative),
        lambda_absolute=lambda_absolute,
        eigenvalues=values.astype(np.float32),
    )
    predicted = predict_centered_late(state, x)
    actual = y - y_mean
    residual = actual - predicted
    denominator = float(np.sum(actual.astype(np.float64) ** 2))
    r2 = 1.0 - float(np.sum(residual.astype(np.float64) ** 2)) / denominator
    diagnostics = {
        "fit_r2": r2,
        "fit_residual_l2_mean": float(np.linalg.norm(residual, axis=1).mean()),
        "fit_target_l2_mean": float(np.linalg.norm(actual, axis=1).mean()),
        "rank_requested": int(rank),
        "rank_used": rank_used,
        "lambda_relative": float(lambda_relative),
        "lambda_absolute": lambda_absolute,
        "largest_eigenvalue": float(values[0]),
        "smallest_retained_eigenvalue": float(values[-1]),
        "retained_condition_number": float(values[0] / values[-1]),
        "predictor_sha256": predictor_sha256(state),
        "label_access": False,
        "validation_access": False,
    }
    if not all(np.isfinite(value) for value in (r2, lambda_absolute, values[0], values[-1])):
        raise RuntimeError("predictor diagnostics contain NaN/Inf")
    return state, diagnostics


def predict_centered_late(state: PredictorState, early: np.ndarray) -> np.ndarray:
    x = np.asarray(early, dtype=np.float32)
    xs = (x - state.x_mean) / state.x_scale
    predicted_scaled = (xs @ state.components) @ state.coefficients
    return (predicted_scaled * state.y_scale).astype(np.float32)


def predictor_sha256(state: PredictorState) -> str:
    return array_sha256(
        state.x_mean,
        state.x_scale,
        state.y_mean,
        state.y_scale,
        state.components,
        state.coefficients,
        state.eigenvalues,
        np.asarray(
            [state.rank_requested, state.rank_used, state.lambda_relative, state.lambda_absolute],
            dtype=np.float64,
        ),
    )


def predictor_to_arrays(state: PredictorState) -> dict[str, np.ndarray]:
    return {
        "x_mean": state.x_mean,
        "x_scale": state.x_scale,
        "y_mean": state.y_mean,
        "y_scale": state.y_scale,
        "components": state.components,
        "coefficients": state.coefficients,
        "eigenvalues": state.eigenvalues,
        "meta": np.asarray(
            [state.rank_requested, state.rank_used, state.lambda_relative, state.lambda_absolute],
            dtype=np.float64,
        ),
    }


def predictor_from_arrays(values: dict[str, np.ndarray]) -> PredictorState:
    meta = np.asarray(values["meta"], dtype=np.float64)
    return PredictorState(
        x_mean=np.asarray(values["x_mean"], dtype=np.float32),
        x_scale=np.asarray(values["x_scale"], dtype=np.float32),
        y_mean=np.asarray(values["y_mean"], dtype=np.float32),
        y_scale=np.asarray(values["y_scale"], dtype=np.float32),
        components=np.asarray(values["components"], dtype=np.float32),
        coefficients=np.asarray(values["coefficients"], dtype=np.float32),
        eigenvalues=np.asarray(values["eigenvalues"], dtype=np.float32),
        rank_requested=int(meta[0]),
        rank_used=int(meta[1]),
        lambda_relative=float(meta[2]),
        lambda_absolute=float(meta[3]),
    )


def fit_channel_normalizer(values: np.ndarray, std_floor: float) -> ChannelNormalizer:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or len(array) < 2:
        raise ValueError("channel normalizer requires a nontrivial matrix")
    return ChannelNormalizer(
        mean=array.mean(axis=0).astype(np.float32),
        scale=_feature_scale(array, std_floor),
    )


def normalize_channel(state: ChannelNormalizer, values: np.ndarray) -> np.ndarray:
    return ((np.asarray(values, dtype=np.float32) - state.mean) / state.scale).astype(
        np.float32
    )


def build_raw_channels(
    early: np.ndarray,
    late: np.ndarray,
    predictor: PredictorState,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    e = np.asarray(early, dtype=np.float32)
    l = np.asarray(late, dtype=np.float32)
    if e.shape != l.shape:
        raise ValueError("E/L shapes differ")
    d_raw = (l - e).astype(np.float32)
    c = predict_centered_late(predictor, e)
    centered_l = (l - predictor.y_mean).astype(np.float32)
    innovation = (centered_l - c).astype(np.float32)
    reconstruction = (c + innovation).astype(np.float32)
    error = reconstruction - centered_l
    diagnostics = {
        "D_raw_identity_max_abs_error": float(np.max(np.abs(d_raw - (l - e)))),
        "C_plus_I_reconstruction_max_abs_error": float(np.max(np.abs(error))),
        "C_plus_I_reconstruction_relative_l2_error": float(
            np.linalg.norm(error) / max(float(np.linalg.norm(centered_l)), 1e-12)
        ),
        "E_l2_mean": float(np.linalg.norm(e, axis=1).mean()),
        "L_l2_mean": float(np.linalg.norm(l, axis=1).mean()),
        "D_raw_l2_mean": float(np.linalg.norm(d_raw, axis=1).mean()),
        "C_l2_mean": float(np.linalg.norm(c, axis=1).mean()),
        "I_l2_mean": float(np.linalg.norm(innovation, axis=1).mean()),
    }
    channels = {"E": e, "L": l, "D_raw": d_raw, "C": c, "I": innovation}
    if not all(np.isfinite(value).all() for value in channels.values()):
        raise RuntimeError("raw channel contains NaN/Inf")
    return channels, diagnostics


def global_topk_message(
    dense_by_channel: dict[str, np.ndarray], top_k: int
) -> dict[str, np.ndarray]:
    names = list(dense_by_channel)
    if not names or len(names) != len(set(names)):
        raise ValueError("global top-k requires unique nonempty channels")
    widths = {np.asarray(dense_by_channel[name]).shape for name in names}
    if len(widths) != 1 or len(next(iter(widths))) != 1:
        raise ValueError("channel messages must be equal-width vectors")
    width = next(iter(widths))[0]
    concatenated = np.concatenate(
        [np.asarray(dense_by_channel[name], dtype=np.float32) for name in names]
    )
    if not 1 <= top_k <= len(concatenated):
        raise ValueError("invalid global top-k")
    indices = np.arange(len(concatenated))
    chosen = np.lexsort((indices, -np.abs(concatenated)))[:top_k]
    sparse = np.zeros_like(concatenated)
    sparse[chosen] = concatenated[chosen]
    return {
        name: sparse[index * width : (index + 1) * width]
        for index, name in enumerate(names)
    }


def concatenate_message(message: dict[str, np.ndarray], channel_order: list[str]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(message[name], dtype=np.float32) for name in channel_order]
    )


def deterministic_rescaled_permutation(
    values: np.ndarray, seed: int, key: str
) -> tuple[np.ndarray, np.ndarray]:
    """Permute rows label-free and rescale each row to its original L2 norm."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or len(array) < 2:
        raise ValueError("permutation control requires at least two rows")
    digest = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).digest()
    shift = 1 + int.from_bytes(digest[:8], "big") % (len(array) - 1)
    permutation = np.roll(np.arange(len(array)), shift)
    result = array[permutation].copy()
    source_norm = np.linalg.norm(array, axis=1)
    result_norm = np.linalg.norm(result, axis=1)
    if np.any(source_norm <= 0) or np.any(result_norm <= 0):
        raise ValueError("cannot norm-match a zero message")
    result *= (source_norm / result_norm)[:, None]
    return result.astype(np.float32), permutation


def covariance_correlation(left: np.ndarray, right: np.ndarray) -> float:
    a = np.cov(np.asarray(left, dtype=np.float64), rowvar=False).ravel()
    b = np.cov(np.asarray(right, dtype=np.float64), rowvar=False).ravel()
    if np.std(a) <= 0 or np.std(b) <= 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def build_sender_message_banks(
    dense_channels: dict[str, np.ndarray],
    representations: dict[str, list[str]],
    *,
    top_k: int,
    seed: int,
    sender_key: str,
) -> tuple[dict[str, list[dict[str, np.ndarray]]], dict[str, Any]]:
    if set(dense_channels) != set(CHANNELS):
        raise ValueError("all five depth channels are required")
    count = len(next(iter(dense_channels.values())))
    if any(len(value) != count for value in dense_channels.values()):
        raise ValueError("channel episode counts differ")
    placebo_i, placebo_permutation = deterministic_rescaled_permutation(
        dense_channels["I"], seed, f"{sender_key}|placebo_I"
    )
    banks: dict[str, list[dict[str, np.ndarray]]] = {}
    audits: dict[str, Any] = {}
    for representation, specified in representations.items():
        channels = ["I" if name == "placebo_I" else name for name in specified]
        if len(channels) != len(set(channels)):
            raise ValueError("a representation repeats a channel")
        messages = []
        for row in range(count):
            dense = {
                channel: (
                    placebo_i[row]
                    if specified[index] == "placebo_I"
                    else dense_channels[channel][row]
                )
                for index, channel in enumerate(channels)
            }
            messages.append(global_topk_message(dense, top_k))
        matrix = np.stack([concatenate_message(item, channels) for item in messages])
        random_matrix, random_permutation = deterministic_rescaled_permutation(
            matrix, seed, f"{sender_key}|{representation}|matched_random"
        )
        random_messages = []
        width = matrix.shape[1] // len(channels)
        for row in random_matrix:
            random_messages.append(
                {
                    channel: row[index * width : (index + 1) * width]
                    for index, channel in enumerate(channels)
                }
            )
        banks[representation] = messages
        banks[f"{representation}__matched_random"] = random_messages
        random_norm_error = float(
            np.max(
                np.abs(np.linalg.norm(matrix, axis=1) - np.linalg.norm(random_matrix, axis=1))
                / np.maximum(np.linalg.norm(matrix, axis=1), 1e-12)
            )
        )
        audits[representation] = {
            "channels": channels,
            "total_active_slots_min": int(
                min(np.count_nonzero(row) for row in matrix)
            ),
            "total_active_slots_max": int(
                max(np.count_nonzero(row) for row in matrix)
            ),
            "matched_random_total_active_slots_min": int(
                min(np.count_nonzero(row) for row in random_matrix)
            ),
            "matched_random_total_active_slots_max": int(
                max(np.count_nonzero(row) for row in random_matrix)
            ),
            "matched_random_norm_relative_error_max": random_norm_error,
            "matched_random_covariance_correlation": covariance_correlation(
                matrix, random_matrix
            ),
            "message_sha256": array_sha256(matrix),
            "matched_random_message_sha256": array_sha256(random_matrix),
            "matched_random_permutation_sha256": array_sha256(random_permutation),
        }
    return banks, {
        "representation_audits": audits,
        "placebo_I_permutation_sha256": array_sha256(placebo_permutation),
        "placebo_I_norm_relative_error_max": float(
            np.max(
                np.abs(
                    np.linalg.norm(dense_channels["I"], axis=1)
                    - np.linalg.norm(placebo_i, axis=1)
                )
                / np.maximum(np.linalg.norm(dense_channels["I"], axis=1), 1e-12)
            )
        ),
        "sender_message_receiver_independent": True,
    }


def decode_global_message(
    message: dict[str, np.ndarray],
    states: dict[str, AF1State],
    normalizers: dict[str, dict[str, ChannelNormalizer]],
    receiver: str,
    target_norm: float,
) -> np.ndarray:
    contributions = []
    for channel, sparse in message.items():
        normalized_direction = decode_state(
            states[channel], receiver, np.asarray(sparse)[None, :]
        )[0]
        raw_direction = normalized_direction * normalizers[channel][receiver].scale
        contributions.append(raw_direction.astype(np.float32))
    if not contributions:
        raise ValueError("cannot decode an empty global message")
    combined = np.sum(contributions, axis=0).astype(np.float32)
    return normalize_direction(combined, target_norm)


def predictor_diagnostics_on_split(
    state: PredictorState, early: np.ndarray, late: np.ndarray, role: str
) -> dict[str, Any]:
    predicted = predict_centered_late(state, early)
    actual = np.asarray(late, dtype=np.float32) - state.y_mean
    residual = actual - predicted
    denominator = float(np.sum(actual.astype(np.float64) ** 2))
    r2 = 1.0 - float(np.sum(residual.astype(np.float64) ** 2)) / max(
        denominator, 1e-12
    )
    return {
        "role": role,
        "r2": r2,
        "residual_l2_mean": float(np.linalg.norm(residual, axis=1).mean()),
        "target_l2_mean": float(np.linalg.norm(actual, axis=1).mean()),
        "residual_to_target_norm_ratio": float(
            np.linalg.norm(residual) / max(float(np.linalg.norm(actual)), 1e-12)
        ),
        "all_finite": bool(np.isfinite(residual).all() and np.isfinite(r2)),
    }
