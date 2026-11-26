"""Label-free anchor-free Board formation and engineering metrics."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


def stable_rank_key(seed: int, episode_id: str, role: str) -> str:
    return hashlib.sha256(f"{seed}|{role}|{episode_id}".encode()).hexdigest()


def select_label_free_roles(
    records: list[dict[str, Any]],
    *,
    seed: int,
    fit_count: int,
    formation_eval_count: int,
    min_text_chars: int,
    max_text_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    forbidden = {"concept_id", "gold_label", "label", "labels", "candidate_labels"}
    if any(set(row) & forbidden for row in records):
        raise PermissionError("formation records expose a forbidden label field")
    eligible = [
        row
        for row in records
        if row.get("split") == "train"
        and min_text_chars <= len(str(row.get("definition", ""))) <= max_text_chars
    ]
    eligible.sort(
        key=lambda row: (
            stable_rank_key(seed, str(row["episode_id"]), "anchor_free_formation"),
            str(row["episode_id"]),
        )
    )
    required = fit_count + formation_eval_count
    if len(eligible) < required:
        raise ValueError(f"insufficient label-free train rows: {len(eligible)} < {required}")
    fit = eligible[:fit_count]
    evaluation = eligible[fit_count:required]
    if {row["episode_id"] for row in fit} & {
        row["episode_id"] for row in evaluation
    }:
        raise RuntimeError("formation fit/evaluation roles overlap")
    return fit, evaluation


def topk_signed(values: np.ndarray, top_k: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Board activations must be a finite matrix")
    if not 1 <= top_k <= array.shape[1]:
        raise ValueError("invalid top_k")
    output = np.zeros_like(array)
    order = np.argsort(-np.abs(array), axis=1, kind="stable")[:, :top_k]
    rows = np.arange(array.shape[0])[:, None]
    output[rows, order] = array[rows, order]
    return output


def cosine_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("cosine inputs must be equal-shaped matrices")
    denominator = np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12
    )
    return np.sum(a * b, axis=1) / denominator


def deterministic_permutation(count: int, seed: int, name: str) -> np.ndarray:
    if count < 2:
        raise ValueError("permutation control requires at least two rows")
    generator = np.random.default_rng(
        int(hashlib.sha256(f"{seed}|{name}".encode()).hexdigest()[:16], 16)
    )
    permutation = generator.permutation(count)
    if np.any(permutation == np.arange(count)):
        permutation = np.roll(np.arange(count), 1)
    return permutation


def paired_sign_flip_pvalue(differences: Iterable[float]) -> float:
    values = np.asarray(list(differences), dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 1.0
    observed = float(values.mean())
    if len(values) <= 18:
        exceed = 0
        total = 1 << len(values)
        for mask in range(total):
            signs = np.array(
                [1.0 if (mask >> index) & 1 else -1.0 for index in range(len(values))]
            )
            exceed += float(np.mean(values * signs)) >= observed
        return float((exceed + 1) / (total + 1))
    # Deterministic Monte Carlo is sufficient for the prespecified engineering gate.
    generator = np.random.default_rng(20260721)
    signs = generator.choice((-1.0, 1.0), size=(10000, len(values)))
    simulated = np.mean(signs * values[None, :], axis=1)
    return float((np.sum(simulated >= observed) + 1) / (len(simulated) + 1))


def effective_rank(values: np.ndarray, relative_floor: float = 0.01) -> int:
    singular = np.linalg.svd(np.asarray(values, dtype=np.float64), compute_uv=False)
    if len(singular) == 0 or singular[0] <= 0:
        return 0
    return int(np.sum(singular >= relative_floor * singular[0]))


def linear_assignment_max(similarity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy Hungarian assignment maximizing a square similarity matrix."""
    scores = np.asarray(similarity, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("assignment requires a square matrix")
    if not np.isfinite(scores).all():
        raise ValueError("assignment matrix contains NaN/Inf")
    n = scores.shape[0]
    cost = scores.max() - scores
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minimum = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                current = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if current < minimum[j]:
                    minimum[j] = current
                    way[j] = j0
                if minimum[j] < delta:
                    delta = minimum[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    columns = np.zeros(n, dtype=np.int64)
    for j in range(1, n + 1):
        columns[p[j] - 1] = j - 1
    return np.arange(n, dtype=np.int64), columns


def column_correlations(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError("correlation inputs must share rows")
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    numerator = a.T @ b
    denominator = np.maximum(
        np.linalg.norm(a, axis=0)[:, None]
        * np.linalg.norm(b, axis=0)[None, :],
        1e-12,
    )
    return numerator / denominator


def match_seed_activations(
    reference: np.ndarray, candidate: np.ndarray
) -> dict[str, Any]:
    correlations = column_correlations(reference, candidate)
    rows, columns = linear_assignment_max(np.abs(correlations))
    matched = correlations[rows, columns]
    return {
        "columns": columns.tolist(),
        "signed_correlations": matched.tolist(),
        "absolute_correlations": np.abs(matched).tolist(),
        "median_absolute_correlation": float(np.median(np.abs(matched))),
    }


def principal_subspace_correlations(
    left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """Return canonical correlations between two centered activation subspaces."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("subspace inputs must be equal-shaped matrices")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("subspace inputs contain NaN/Inf")
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    qa, _ = np.linalg.qr(a, mode="reduced")
    qb, _ = np.linalg.qr(b, mode="reduced")
    values = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.clip(values, 0.0, 1.0)


def orthogonal_procrustes_align(
    reference: np.ndarray, candidate: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Align candidate columns to reference using a label-free orthogonal map."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Procrustes inputs must be equal-shaped matrices")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Procrustes inputs contain NaN/Inf")
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(bc.T @ ac, full_matrices=False)
    rotation = u @ vt
    return b @ rotation, rotation


def shared_spectral_canonicalize(
    state: "AF1State", fit_views: dict[str, np.ndarray]
) -> tuple["AF1State", dict[str, Any]]:
    """Fix rotational non-identifiability with a deterministic shared episode basis.

    The transform uses only paired, label-stripped formation-fit activations.  It is
    an orthogonal reparameterization: dense encoder/decoder reconstruction is
    preserved, while the Board axes are ordered by shared singular value and have
    deterministic signs.
    """
    models = sorted(state.encoders)
    if set(models) != set(fit_views):
        raise ValueError("fit views do not match state models")
    dense = [encode_state(state, model, fit_views[model]) for model in models]
    if len({value.shape for value in dense}) != 1:
        raise ValueError("paired fit activations must share shape")
    shared = np.mean(np.stack(dense, axis=0), axis=0).astype(np.float64)
    _, singular_values, vt = np.linalg.svd(shared, full_matrices=False)
    rotation = vt.T
    scores = shared @ rotation
    signs = np.ones(scores.shape[1], dtype=np.float64)
    sign_anchor_rows = []
    for column in range(scores.shape[1]):
        anchor = int(np.argmax(np.abs(scores[:, column])))
        sign_anchor_rows.append(anchor)
        if scores[anchor, column] < 0:
            signs[column] = -1.0
    transform = rotation * signs[None, :]
    transformed = AF1State(
        means={key: value.copy() for key, value in state.means.items()},
        scales={key: value.copy() for key, value in state.scales.items()},
        encoders={
            model: (state.encoders[model] @ transform).astype(np.float32)
            for model in models
        },
        decoders={
            model: (transform.T @ state.decoders[model]).astype(np.float32)
            for model in models
        },
        latent_scales=state.latent_scales.copy(),
        losses=list(state.losses),
        seed=state.seed,
    )
    gram_error = float(
        np.max(np.abs(transform.T @ transform - np.eye(transform.shape[1])))
    )
    return transformed, {
        "singular_values": singular_values.tolist(),
        "sign_anchor_rows": sign_anchor_rows,
        "orthogonality_max_abs_error": gram_error,
        "uses_gold_labels": False,
    }


def truncate_state(state: "AF1State", slots: int) -> "AF1State":
    """Retain a prefix of canonical Board directions fixed before the reported execution."""
    current = next(iter(state.encoders.values())).shape[1]
    if not 1 <= slots <= current:
        raise ValueError("invalid stable slot count")
    if any(value.shape[1] != current for value in state.encoders.values()):
        raise ValueError("encoder slot dimensions differ")
    if any(value.shape[0] != current for value in state.decoders.values()):
        raise ValueError("decoder slot dimensions differ")
    return AF1State(
        means={key: value.copy() for key, value in state.means.items()},
        scales={key: value.copy() for key, value in state.scales.items()},
        encoders={key: value[:, :slots].copy() for key, value in state.encoders.items()},
        decoders={key: value[:slots].copy() for key, value in state.decoders.items()},
        latent_scales=state.latent_scales[:slots].copy(),
        losses=list(state.losses),
        seed=state.seed,
    )


def rotate_state(state: "AF1State", rotation: np.ndarray) -> "AF1State":
    """Apply one shared orthogonal Board-coordinate transform to every model."""
    matrix = np.asarray(rotation, dtype=np.float64)
    slots = next(iter(state.encoders.values())).shape[1]
    if matrix.shape != (slots, slots) or not np.isfinite(matrix).all():
        raise ValueError("invalid Board rotation")
    error = float(np.max(np.abs(matrix.T @ matrix - np.eye(slots))))
    if error > 1e-5:
        raise ValueError("Board transform is not orthogonal")
    return AF1State(
        means={key: value.copy() for key, value in state.means.items()},
        scales={key: value.copy() for key, value in state.scales.items()},
        encoders={
            key: (value @ matrix).astype(np.float32)
            for key, value in state.encoders.items()
        },
        decoders={
            key: (matrix.T @ value).astype(np.float32)
            for key, value in state.decoders.items()
        },
        latent_scales=state.latent_scales.copy(),
        losses=list(state.losses),
        seed=state.seed,
    )


def canonical_slot_transform(
    encoders: dict[str, np.ndarray],
    decoders: dict[str, np.ndarray],
    fit_activations: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    models = sorted(encoders)
    k = next(iter(encoders.values())).shape[1]
    usage = np.mean(
        np.concatenate([np.abs(fit_activations[model]) for model in models], axis=0),
        axis=0,
    )
    fingerprints = []
    signs = np.ones(k, dtype=np.float64)
    for slot in range(k):
        vector = np.concatenate([decoders[model][slot] for model in models])
        nonzero = np.flatnonzero(np.abs(vector) > 1e-12)
        if len(nonzero) and vector[nonzero[0]] < 0:
            signs[slot] = -1.0
        fingerprint = hashlib.sha256(vector.astype(np.float32).tobytes()).hexdigest()
        fingerprints.append(fingerprint)
    order = np.array(
        sorted(range(k), key=lambda slot: (-usage[slot], fingerprints[slot])),
        dtype=np.int64,
    )
    transformed_encoders = {
        model: encoders[model][:, order] * signs[order][None, :] for model in models
    }
    transformed_decoders = {
        model: decoders[model][order] * signs[order][:, None] for model in models
    }
    return transformed_encoders, transformed_decoders, order, signs[order]


@dataclass
class AF1State:
    means: dict[str, np.ndarray]
    scales: dict[str, np.ndarray]
    encoders: dict[str, np.ndarray]
    decoders: dict[str, np.ndarray]
    latent_scales: np.ndarray
    losses: list[dict[str, float]]
    seed: int


def fit_af1(
    views: dict[str, np.ndarray], config: dict[str, Any], seed: int, device: str
) -> AF1State:
    """Fit the frozen AF-1 multi-view sparse linear crosscoder."""
    import torch

    names = sorted(views)
    row_counts = {np.asarray(views[name]).shape[0] for name in names}
    if len(names) != 3 or len(row_counts) != 1:
        raise ValueError("AF-1 requires three paired views")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    means = {name: np.asarray(views[name], dtype=np.float32).mean(axis=0) for name in names}
    scales = {}
    standardized = {}
    for name in names:
        centered = np.asarray(views[name], dtype=np.float32) - means[name]
        scale = centered.std(axis=0)
        scale = np.maximum(scale, float(config["feature_std_floor"])).astype(np.float32)
        scales[name] = scale
        standardized[name] = centered / scale
    k = int(config["slots"])
    encoders = torch.nn.ParameterDict()
    decoders = torch.nn.ParameterDict()
    for index, name in enumerate(names):
        generator = torch.Generator(device="cpu").manual_seed(seed + index * 97)
        encoder = torch.randn(standardized[name].shape[1], k, generator=generator) / math.sqrt(
            standardized[name].shape[1]
        )
        decoder = torch.randn(k, standardized[name].shape[1], generator=generator) / math.sqrt(k)
        encoders[name] = torch.nn.Parameter(encoder.to(device))
        decoders[name] = torch.nn.Parameter(decoder.to(device))
    parameters = list(encoders.parameters()) + list(decoders.parameters())
    optimizer = torch.optim.Adam(parameters, lr=float(config["learning_rate"]))
    tensors = {
        name: torch.as_tensor(standardized[name], device=device) for name in names
    }
    count = next(iter(row_counts))
    batch_size = int(config["batch_size"])
    generator = torch.Generator(device="cpu").manual_seed(seed + 5000)
    losses: list[dict[str, float]] = []
    for epoch in range(int(config["epochs"])):
        permutation = torch.randperm(count, generator=generator)
        epoch_parts: dict[str, list[float]] = {
            key: []
            for key in ("total", "alignment", "reconstruction", "variance", "decorrelation", "sparsity", "group")
        }
        for start in range(0, count, batch_size):
            index = permutation[start : start + batch_size].to(device)
            batch = {name: tensors[name].index_select(0, index) for name in names}
            latent = {name: batch[name] @ encoders[name] for name in names}
            alignment = sum(
                torch.mean((latent[left] - latent[right]) ** 2)
                for i, left in enumerate(names)
                for right in names[i + 1 :]
            ) / 3.0
            reconstruction = sum(
                torch.mean((latent[sender] @ decoders[receiver] - batch[receiver]) ** 2)
                for sender in names
                for receiver in names
            ) / 9.0
            stacked = torch.cat([latent[name] for name in names], dim=0)
            variance = torch.relu(
                float(config["variance_target"])
                - torch.sqrt(stacked.var(dim=0, unbiased=False) + 1e-4)
            ).mean()
            centered = stacked - stacked.mean(dim=0, keepdim=True)
            covariance = centered.T @ centered / max(len(stacked) - 1, 1)
            off_diagonal = covariance - torch.diag(torch.diag(covariance))
            decorrelation = (off_diagonal**2).sum() / k
            sparsity = stacked.abs().mean()
            group_terms = []
            for slot in range(k):
                total = sum(
                    torch.sum(encoders[name][:, slot] ** 2)
                    + torch.sum(decoders[name][slot] ** 2)
                    for name in names
                )
                group_terms.append(torch.sqrt(total + 1e-8))
            group = torch.stack(group_terms).mean()
            weights = config["loss_weights"]
            total = (
                float(weights["alignment"]) * alignment
                + float(weights["reconstruction"]) * reconstruction
                + float(weights["variance"]) * variance
                + float(weights["decorrelation"]) * decorrelation
                + float(weights["sparsity"]) * sparsity
                + float(weights["group_ard"]) * group
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip_norm"]))
            optimizer.step()
            for key, value in (
                ("total", total),
                ("alignment", alignment),
                ("reconstruction", reconstruction),
                ("variance", variance),
                ("decorrelation", decorrelation),
                ("sparsity", sparsity),
                ("group", group),
            ):
                epoch_parts[key].append(float(value.detach().cpu()))
        if epoch % int(config["loss_log_every_epochs"]) == 0 or epoch + 1 == int(config["epochs"]):
            losses.append(
                {"epoch": epoch + 1, **{key: float(np.mean(value)) for key, value in epoch_parts.items()}}
            )
    raw_encoders = {name: encoders[name].detach().cpu().numpy().astype(np.float32) for name in names}
    raw_decoders = {name: decoders[name].detach().cpu().numpy().astype(np.float32) for name in names}
    fit_latent = {name: standardized[name] @ raw_encoders[name] for name in names}
    latent_scale = np.maximum(
        np.concatenate([fit_latent[name] for name in names], axis=0).std(axis=0),
        float(config["latent_std_floor"]),
    ).astype(np.float32)
    normalized_encoders = {name: raw_encoders[name] / latent_scale[None, :] for name in names}
    normalized_decoders = {name: raw_decoders[name] * latent_scale[:, None] for name in names}
    normalized_fit = {name: standardized[name] @ normalized_encoders[name] for name in names}
    normalized_encoders, normalized_decoders, _, _ = canonical_slot_transform(
        normalized_encoders, normalized_decoders, normalized_fit
    )
    return AF1State(
        means=means,
        scales=scales,
        encoders=normalized_encoders,
        decoders=normalized_decoders,
        latent_scales=latent_scale,
        losses=losses,
        seed=seed,
    )


def encode_state(state: AF1State, model: str, vectors: np.ndarray) -> np.ndarray:
    standardized = (
        np.asarray(vectors, dtype=np.float32) - state.means[model]
    ) / state.scales[model]
    return standardized @ state.encoders[model]


def decode_state(state: AF1State, receiver: str, messages: np.ndarray) -> np.ndarray:
    standardized = np.asarray(messages, dtype=np.float32) @ state.decoders[receiver]
    return standardized * state.scales[receiver]


def formation_metrics(
    state: AF1State,
    eval_views: dict[str, np.ndarray],
    *,
    top_k: int,
    seed: int,
    gates: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    models = sorted(eval_views)
    dense = {model: encode_state(state, model, eval_views[model]) for model in models}
    sparse = {model: topk_signed(dense[model], top_k) for model in models}
    permutation = deterministic_permutation(len(next(iter(dense.values()))), seed, "formation")
    pair_alignment = {}
    for index, left in enumerate(models):
        for right in models[index + 1 :]:
            same = cosine_rows(dense[left], dense[right])
            permuted = cosine_rows(dense[left], dense[right][permutation])
            differences = same - permuted
            pair_alignment[f"{left}<->{right}"] = {
                "same_episode_mean_cosine": float(same.mean()),
                "permuted_mean_cosine": float(permuted.mean()),
                "mean_difference": float(differences.mean()),
                "sign_flip_pvalue": paired_sign_flip_pvalue(differences),
            }
    recognition = {}
    for sender in models:
        for receiver in models:
            if sender == receiver:
                continue
            decoded = sparse[sender] @ state.decoders[receiver]
            actual = (
                np.asarray(eval_views[receiver], dtype=np.float32)
                - state.means[receiver]
            ) / state.scales[receiver]
            same = cosine_rows(decoded, actual)
            permuted = cosine_rows(decoded, actual[permutation])
            differences = same - permuted
            recognition[f"{sender}->{receiver}"] = {
                "same_episode_mean_cosine": float(same.mean()),
                "permuted_mean_cosine": float(permuted.mean()),
                "mean_difference": float(differences.mean()),
                "sign_flip_pvalue": paired_sign_flip_pvalue(differences),
            }
    combined = np.concatenate([sparse[model] for model in models], axis=0)
    active = np.sum(np.max(np.abs(combined), axis=0) > float(gates["active_slot_abs_min"]))
    metrics = {
        "active_slot_count": int(active),
        "effective_rank": effective_rank(combined),
        "pair_alignment": pair_alignment,
        "receiver_recognition": recognition,
        "per_sender_nonzero_rate": {
            model: float(np.mean(np.any(np.abs(sparse[model]) > 0, axis=1)))
            for model in models
        },
        "exact_top_k": all(
            np.all(np.sum(np.abs(sparse[model]) > 0, axis=1) == top_k)
            for model in models
        ),
        "all_finite": all(
            np.isfinite(value).all() for value in [*dense.values(), *sparse.values()]
        ),
    }
    return metrics, {f"dense__{key}": value for key, value in dense.items()} | {
        f"sparse__{key}": value for key, value in sparse.items()
    }


def evaluate_formation_gates(
    metrics: dict[str, Any], seed_stability: dict[str, Any], gates: dict[str, Any]
) -> dict[str, bool]:
    return {
        "all_finite": metrics["all_finite"] is True,
        "no_all_zero_or_single_slot_collapse": (
            metrics["active_slot_count"] >= int(gates["active_slot_count_min"])
            and all(value == 1.0 for value in metrics["per_sender_nonzero_rate"].values())
        ),
        "active_effective_rank": metrics["effective_rank"] >= int(gates["effective_rank_min"]),
        "same_episode_alignment": all(
            value["mean_difference"] >= float(gates["similarity_difference_min"])
            and value["sign_flip_pvalue"] <= float(gates["paired_pvalue_max"])
            for value in metrics["pair_alignment"].values()
        ),
        "receiver_recognizability": all(
            value["mean_difference"] >= float(gates["recognition_difference_min"])
            and value["sign_flip_pvalue"] <= float(gates["paired_pvalue_max"])
            for value in metrics["receiver_recognition"].values()
        ),
        "three_seed_stability": (
            seed_stability["median_absolute_activation_correlation"]
            >= float(gates["seed_median_abs_activation_correlation_min"])
        ),
        "signed_topk_contract": metrics["exact_top_k"] is True,
    }
