"""Helpers for development-only late-to-early residual replay.

Array fitting APIs deliberately accept no labels, validation records, holdout
paths, or causal metrics.  Gold labels enter only the separate evaluation
summary after every representation and intervention parameter is frozen.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from iicp.anchor_free_depth_delta import (
    CHANNELS,
    PredictorState,
    build_raw_channels,
    extract_depth_pair_chat,
)
from iicp.causal_bottleneck_localization import (
    covariance_correlation,
    deterministic_permutation,
    exact_norm_rows,
)
from iicp.ethics_h2_engineering import classification_metrics, matched_counterfactual_indices


PRIMARY_CHANNELS = tuple(CHANNELS)
PRIMARY_RHO = 0.10
PRIMARY_SIGN = 1


def stage1_production_batch_size_gate(
    config: dict[str, Any], shard_results: list[dict[str, Any]]
) -> bool:
    """Verify batch size from the frozen contract and every scored shard.

    The semantic readout version is intentionally irrelevant to this gate.
    Each shard obtains its runtime evidence from the readout instrumentation
    audit, while the config supplies the frozen production value.
    """
    return (
        config["two_pass_contract"].get("production_batch_size") == 1
        and bool(shard_results)
        and all(
            result.get("checks", {}).get("production_batch_size_one") is True
            for result in shard_results
        )
    )


def registered_episode_excluded(
    role_id_groups: list[list[str]], episode_id: str
) -> bool:
    """Audit a registered exclusion from IDs only, without payload access."""
    return all(str(episode_id) not in {str(value) for value in group} for group in role_id_groups)


def label_evidence(config: dict[str, Any], text: str) -> str:
    """Build the frozen natural-label evidence without consulting the gold."""
    glossary = "\n".join(
        f"{config['display_names'][label]}: {config['frozen_definitions'][label]}"
        for label in config["labels"]
    )
    return (
        "Text to classify:\n"
        f"{text}\n\n"
        "Frozen MFRC category glossary:\n"
        f"{glossary}"
    )


def replay_messages(config: dict[str, Any], text: str) -> list[dict[str, str]]:
    from iicp.latent_channel import choice_messages

    candidates = [config["display_names"][label] for label in config["labels"]]
    return choice_messages(candidates, label_evidence(config, text))


def prompt_token_sha256(token_ids: list[int]) -> str:
    values = np.asarray(token_ids, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def extract_replay_pair(
    bundle: Any,
    config: dict[str, Any],
    text: str,
    *,
    ell_e_1based: int,
    ell_l_1based: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Pass 1: prompt-only E/L extraction at the true answer boundary."""
    from iicp.latent_channel import render_native_chat

    messages = replay_messages(config, text)
    rendered, prompt_ids = render_native_chat(
        bundle, messages, int(config["readout"]["max_prompt_tokens"])
    )
    e, l, audit = extract_depth_pair_chat(
        bundle,
        messages,
        ell_e_1based=ell_e_1based,
        ell_l_1based=ell_l_1based,
        max_tokens=int(config["readout"]["max_prompt_tokens"]),
    )
    rendered_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    if audit["rendered_prompt_sha256"] != rendered_sha:
        raise RuntimeError("pass-1 prompt render changed between audit calls")
    if audit["prompt_token_count"] != len(prompt_ids):
        raise RuntimeError("pass-1 prompt token count changed")
    if audit["answer_boundary_token_id"] != int(prompt_ids[-1]):
        raise RuntimeError("pass-1 answer boundary token changed")
    audit.update(
        {
            "prompt_token_ids_sha256": prompt_token_sha256(prompt_ids),
            "pass1_input_token_count": len(prompt_ids),
            "pass1_candidate_continuation_token_count": 0,
            "gold_answer_continuation_appended": False,
            "pass1_absolute_no_intervention": True,
            "messages_sha256": hashlib.sha256(
                repr(messages).encode("utf-8")
            ).hexdigest(),
        }
    )
    return e, l, audit


def source_indices(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    count = len(rows)
    if count < 2:
        raise ValueError("replay controls require at least two episodes")
    counter = matched_counterfactual_indices(rows)
    wrong: list[int] = []
    for index, row in enumerate(rows):
        offset = next(
            value
            for value in range(1, count)
            if rows[(index + value) % count]["concept_id"] != row["concept_id"]
        )
        wrong.append((index + offset) % count)
    return {
        "current": list(range(count)),
        "matched_counterfactual": counter,
        "wrong_episode": wrong,
        "stale": [(index - 1) % count for index in range(count)],
    }


def fit_replay_banks(
    fit_e: np.ndarray,
    fit_l: np.ndarray,
    selection_e: np.ndarray,
    selection_l: np.ndarray,
    predictor: PredictorState,
    *,
    rho_values: list[float],
    seed: int,
    key: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Construct fit-centered identity-coordinate banks at frozen early-layer doses."""
    fit_raw, fit_diag = build_raw_channels(fit_e, fit_l, predictor)
    selection_raw, selection_diag = build_raw_channels(selection_e, selection_l, predictor)
    reference = fit_e - np.asarray(fit_e, dtype=np.float64).mean(axis=0).astype(np.float32)
    reference_median_norm = float(
        np.median(np.linalg.norm(reference.astype(np.float64), axis=1))
    )
    if not np.isfinite(reference_median_norm) or reference_median_norm <= 0:
        raise RuntimeError("invalid formation-fit early residual norm reference")
    banks: dict[str, dict[str, np.ndarray]] = {}
    random_banks: dict[str, dict[str, np.ndarray]] = {}
    audits: dict[str, Any] = {}
    for channel in PRIMARY_CHANNELS:
        center = fit_raw[channel].mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = selection_raw[channel] - center[None, :]
        order = deterministic_permutation(len(centered), int(seed), f"{key}:{channel}")
        banks[channel] = {}
        random_banks[channel] = {}
        audits[channel] = {
            "fit_center_sha256": hashlib.sha256(center.tobytes()).hexdigest(),
            "random_order_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
            "rho": {},
        }
        for rho in rho_values:
            name = f"{float(rho):.2f}"
            target = float(rho) * reference_median_norm
            bank = exact_norm_rows(centered, target)
            random_bank = bank[order].copy()
            bank_norm = np.linalg.norm(bank.astype(np.float64), axis=1)
            random_norm = np.linalg.norm(random_bank.astype(np.float64), axis=1)
            banks[channel][name] = bank
            random_banks[channel][name] = random_bank
            audits[channel]["rho"][name] = {
                "target_norm": target,
                "norm_max_abs_error": float(np.max(np.abs(bank_norm - target))),
                "random_norm_max_abs_error": float(
                    np.max(np.abs(random_norm - target))
                ),
                "random_covariance_correlation": covariance_correlation(bank, random_bank),
            }
    return banks, random_banks, {
        "target_norm_reference": "median_l2_of_formation_fit_E_centered",
        "reference_median_norm": reference_median_norm,
        "channels": audits,
        "fit_channel_diagnostics": fit_diag,
        "selection_channel_diagnostics": selection_diag,
        "construction_label_access": False,
        "validation_access": False,
    }


def paired_bootstrap_mean_ci(
    values: np.ndarray,
    *,
    seed: int,
    resamples: int,
    confidence: float,
) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("bootstrap requires a finite one-dimensional paired effect")
    if not 0 < confidence < 1 or resamples < 100:
        raise ValueError("invalid bootstrap contract")
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(array), size=(int(resamples), len(array)))
    means = array[indices].mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    return {
        "mean": float(array.mean()),
        "ci_low": float(np.quantile(means, alpha)),
        "ci_high": float(np.quantile(means, 1.0 - alpha)),
        "confidence": float(confidence),
        "resamples": int(resamples),
    }


def summarize_stage1_slice(
    current: list[dict[str, Any]],
    counterfactual: list[dict[str, Any]],
    no_communication: list[dict[str, Any]],
    labels: list[str],
    gates: dict[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one frozen model/channel/rho/sign slice."""
    current_by_id = {row["episode_id"]: row for row in current}
    counter_by_id = {row["episode_id"]: row for row in counterfactual}
    no_by_id = {row["episode_id"]: row for row in no_communication}
    ids = sorted(current_by_id)
    if not ids or set(ids) != set(counter_by_id) or set(ids) != set(no_by_id):
        raise ValueError("stage-1 summary requires exactly paired episode IDs")
    effect = np.asarray(
        [
            current_by_id[key]["gold_label_margin"]
            - counter_by_id[key]["gold_label_margin"]
            for key in ids
        ],
        dtype=np.float64,
    )
    current_metrics = classification_metrics(
        [current_by_id[key]["gold_label"] for key in ids],
        [current_by_id[key]["prediction"] for key in ids],
        labels,
    )
    no_metrics = classification_metrics(
        [no_by_id[key]["gold_label"] for key in ids],
        [no_by_id[key]["prediction"] for key in ids],
        labels,
    )
    delta_f1 = float(current_metrics["macro_f1"] - no_metrics["macro_f1"])
    mechanism_mean = float(effect.mean())
    positive_rate = float(np.mean(effect > 0))
    current_correct = np.asarray(
        [current_by_id[key]["prediction"] == current_by_id[key]["gold_label"] for key in ids]
    )
    no_correct = np.asarray(
        [no_by_id[key]["prediction"] == no_by_id[key]["gold_label"] for key in ids]
    )
    prediction_disagreement = float(
        np.mean(
            [
                current_by_id[key]["prediction"] != counter_by_id[key]["prediction"]
                for key in ids
            ]
        )
    )
    return {
        "episode_count": len(ids),
        "causal_margin": paired_bootstrap_mean_ci(
            effect,
            seed=seed,
            resamples=int(gates["bootstrap_resamples"]),
            confidence=float(gates["bootstrap_confidence_level"]),
        ),
        "positive_rate": positive_rate,
        "current_counterfactual_prediction_disagreement": prediction_disagreement,
        "final_label_flip_rate_vs_no_communication": float(
            np.mean(
                [
                    current_by_id[key]["prediction"] != no_by_id[key]["prediction"]
                    for key in ids
                ]
            )
        ),
        "rescue_rate": float(np.mean(current_correct & ~no_correct)),
        "harm_rate": float(np.mean(~current_correct & no_correct)),
        "rescue_minus_harm": float(
            np.mean(current_correct & ~no_correct) - np.mean(~current_correct & no_correct)
        ),
        "current_metrics": current_metrics,
        "no_communication_metrics": no_metrics,
        "delta_macro_f1": delta_f1,
        "gates": {
            "mean_causal_margin": mechanism_mean >= float(gates["mean_causal_margin_min"]),
            "positive_rate": positive_rate >= float(gates["positive_rate_min"]),
            "delta_macro_f1": delta_f1 >= float(gates["delta_macro_f1_min"]),
        },
        "causal_margin_values": effect.tolist(),
    }
