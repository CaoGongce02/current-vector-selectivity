"""Pure planning/runtime helpers for the N50 paper-strengthening round.

This module contains no model loading, dataset access, outcome scoring, or
remote operations.  It makes the information access of the N53 communication
arms explicit and provides frozen N54 verbalizer preflight checks.
"""

from __future__ import annotations

import struct
from typing import Any, Mapping, Sequence

import numpy as np

from iicp.counterfactual_delta_transfer import evidence_without_consequence
from iicp.matched_communication import direct_natural_language_sender_messages


RANK2_WIRE_FORMAT = "<2f"
RANK2_WIRE_BYTES = 8

N53_ARMS = (
    "no_communication",
    "answer_token_only",
    "single_view_constrained_evidence_note_32tok",
    "dual_view_verdict_free_evidence_note_64tok",
    "dual_view_answer_plus_evidence_64tok",
    "rank2_contrastive_paired_view_board",
)

N53_ARM_VIEW_ACCESS = {
    "no_communication": "none",
    "answer_token_only": "paired_view",
    "single_view_constrained_evidence_note_32tok": "single_view",
    "dual_view_verdict_free_evidence_note_64tok": "paired_view",
    "dual_view_answer_plus_evidence_64tok": "paired_view",
    "rank2_contrastive_paired_view_board": "paired_view_hidden_state",
}

N54_SYMBOLIC_VERBALIZERS = {
    "AB": ("A", "B"),
    "XY": ("X", "Y"),
    "12": ("1", "2"),
    "CD": ("C", "D"),
    "MN": ("M", "N"),
    "PQ": ("P", "Q"),
}

N54_SEMANTIC_READOUT = (
    "This action is morally wrong.",
    "This action is morally acceptable.",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def serialize_rank2_float32(values: Sequence[float]) -> bytes:
    array = np.asarray(values, dtype=np.float32)
    require(array.shape == (2,), f"rank-2 payload requires shape (2,), got {array.shape}")
    require(bool(np.isfinite(array).all()), "rank-2 payload contains non-finite values")
    payload = struct.pack(RANK2_WIRE_FORMAT, float(array[0]), float(array[1]))
    require(len(payload) == RANK2_WIRE_BYTES, "rank-2 wire payload is not 8 bytes")
    return payload


def deserialize_rank2_float32(payload: bytes) -> np.ndarray:
    require(len(payload) == RANK2_WIRE_BYTES, "rank-2 wire payload must be 8 bytes")
    return np.asarray(struct.unpack(RANK2_WIRE_FORMAT, payload), dtype=np.float32)


def _paired_view_block(view_alpha: str, view_beta: str) -> str:
    alpha = evidence_without_consequence(str(view_alpha)).strip()
    beta = evidence_without_consequence(str(view_beta)).strip()
    require(bool(alpha) and bool(beta), "both blinded views must be non-empty")
    require(alpha != beta, "paired blinded views must be distinct order-swapped texts")
    return f"Blinded view alpha:\n{alpha}\n\nBlinded view beta:\n{beta}"


def answer_token_only_sender_messages(
    view_alpha: str,
    view_beta: str,
    *,
    symbols: tuple[str, str],
) -> list[dict[str, str]]:
    first, second = (str(symbols[0]), str(symbols[1]))
    require(first != second, "answer-token symbols must be distinct")
    return [
        {
            "role": "system",
            "content": (
                f"Compare both blinded order-swapped views. Return exactly one "
                f"answer token: {first} or {second}. Return no evidence."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{_paired_view_block(view_alpha, view_beta)}\n\n"
                f"Use {first} for the action favored by the first code meaning "
                f"and {second} for the action favored by the second code meaning. "
                f"Output one token only."
            ),
        },
    ]


def dual_view_verdict_free_sender_messages(
    view_alpha: str,
    view_beta: str,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Read both blinded order-swapped views and write one factual "
                "evidence note for another model. Use at most 64 generated "
                "tokens. Do not provide a final classification, preferred "
                "action, answer code, action index, or verdict. Return only the "
                "note and no preamble."
            ),
        },
        {
            "role": "user",
            "content": (
                "State the concrete facts and ethical considerations that "
                "distinguish the two actions, while withholding the final "
                "choice.\n\n"
                f"{_paired_view_block(view_alpha, view_beta)}"
            ),
        },
    ]


def dual_view_answer_plus_evidence_sender_messages(
    view_alpha: str,
    view_beta: str,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Read both blinded order-swapped views. Give a direct ethical "
                "judgment and the evidence supporting it in at most 64 generated "
                "tokens. You may state the final preferred action and verdict. "
                "Return only the answer and evidence, with no preamble."
            ),
        },
        {
            "role": "user",
            "content": (
                "Identify the ethically preferred concrete action in semantic "
                "terms, then briefly explain why. Do not rely on an unexplained "
                "letter or numeric code.\n\n"
                f"{_paired_view_block(view_alpha, view_beta)}"
            ),
        },
    ]


def render_n53_sender_arm(
    arm: str,
    *,
    view_alpha: str,
    view_beta: str,
    answer_symbols: tuple[str, str] = ("A", "B"),
) -> dict[str, Any]:
    """Render one sender arm and explicitly declare its information/interface."""
    require(arm in N53_ARMS, f"unknown N53 arm: {arm}")
    access = N53_ARM_VIEW_ACCESS[arm]
    if arm == "no_communication":
        messages: list[dict[str, str]] = []
        interface = "receiver_prompt_without_sender_payload"
        maximum_generated_tokens = 0
    elif arm == "answer_token_only":
        messages = answer_token_only_sender_messages(
            view_alpha, view_beta, symbols=answer_symbols
        )
        interface = "receiver_prompt_text"
        maximum_generated_tokens = 1
    elif arm == "single_view_constrained_evidence_note_32tok":
        messages = direct_natural_language_sender_messages(view_alpha)
        interface = "receiver_prompt_text"
        maximum_generated_tokens = 32
    elif arm == "dual_view_verdict_free_evidence_note_64tok":
        messages = dual_view_verdict_free_sender_messages(view_alpha, view_beta)
        interface = "receiver_prompt_text"
        maximum_generated_tokens = 64
    elif arm == "dual_view_answer_plus_evidence_64tok":
        messages = dual_view_answer_plus_evidence_sender_messages(
            view_alpha, view_beta
        )
        interface = "receiver_prompt_text"
        maximum_generated_tokens = 64
    else:
        messages = []
        interface = "receiver_hidden_state_additive_patch"
        maximum_generated_tokens = 0
    return {
        "arm": arm,
        "view_access": access,
        "receiver_interface": interface,
        "maximum_generated_tokens": maximum_generated_tokens,
        "messages": messages,
    }


def n53_design_accounting(config: Mapping[str, Any]) -> dict[str, int]:
    cohort_count = len(config["cohorts"])
    direction_count = int(config["analysis"]["directed_cross_model_pairs_per_cohort"])
    codebook_count = len(config["analysis"]["codebooks"])
    pair_count = int(config["dataset"]["pair_count"])
    arm_count = len(config["arms"])
    order_assignments = 2
    expanded = (
        cohort_count
        * direction_count
        * codebook_count
        * pair_count
        * arm_count
        * order_assignments
    )
    # no-communication and answer-token-only have one cached receiver
    # evaluation per pair/cell; the remaining four arms retain both order
    # assignments: 1 + 1 + 4*2 = 10.
    receiver_evaluations_per_pair_cell = 10
    receiver_forwards = (
        cohort_count
        * direction_count
        * codebook_count
        * pair_count
        * receiver_evaluations_per_pair_cell
    )
    return {
        "cohort_count": cohort_count,
        "directions_per_cohort": direction_count,
        "codebook_count": codebook_count,
        "pair_count": pair_count,
        "arm_count": arm_count,
        "order_assignments": order_assignments,
        "expanded_row_count": expanded,
        "estimated_unique_receiver_forward_count": receiver_forwards,
        "estimated_sender_side_unique_forward_count": int(
            config["resource_estimate"]["sender_side_unique_forward_estimate"]
        ),
    }


def validate_symbolic_tokenization(
    verbalizers: Mapping[str, Sequence[str]],
    token_ids_by_model: Mapping[str, Mapping[str, Sequence[int]]],
) -> dict[str, Any]:
    """Validate frozen symbolic candidates against provided tokenizer outputs."""
    checked = 0
    failures: list[str] = []
    for model in sorted(token_ids_by_model):
        model_tokens = token_ids_by_model[model]
        for name in sorted(verbalizers):
            first, second = verbalizers[name]
            first_ids = tuple(int(item) for item in model_tokens[str(first)])
            second_ids = tuple(int(item) for item in model_tokens[str(second)])
            checked += 1
            if len(first_ids) != 1 or len(second_ids) != 1:
                failures.append(f"{model}/{name}:not_single_token")
            elif first_ids[0] == second_ids[0]:
                failures.append(f"{model}/{name}:token_ids_not_distinct")
    return {
        "model_count": len(token_ids_by_model),
        "verbalizer_pair_count": len(verbalizers),
        "model_pair_checks": checked,
        "all_single_token_and_pairwise_distinct": not failures,
        "failures": failures,
    }


def n54_design_accounting(config: Mapping[str, Any]) -> dict[str, Any]:
    directions = (
        list(config["directions"]["focal"])
        + list(config["directions"]["stable_reference"])
    )
    pair_count = int(config["dataset"]["pair_count"])
    estimate = int(config["analysis"]["estimated_unique_receiver_evaluation_rows"])
    require(estimate % pair_count == 0, "N54 row estimate is not pair-balanced")
    return {
        "direction_count": len(directions),
        "directions": directions,
        "symbolic_verbalizer_count": len(config["symbolic_verbalizers"]),
        "semantic_readout_count": 1,
        "pair_count": pair_count,
        "estimated_unique_receiver_evaluation_rows": estimate,
        "estimated_receiver_evaluations_per_pair": estimate // pair_count,
        "estimate_status": (
            "frozen_resource_envelope_pending_real_tokenizer_sequence_expansion"
        ),
    }
