"""Runtime primitives for the frozen N53/N54 paper-strengthening experiments.

The module intentionally contains no role selection and no experiment verdict
logic.  It centralizes the mechanically shared prompt, wire, generation, and
scoring operations so the two GPU runners use exactly the same receiver
interface and code-assignment semantics.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
except ModuleNotFoundError:  # CPU-only contract and wire audits do not need torch.
    torch = None

from iicp.counterfactual_delta_transfer import (
    code_assignment,
    evidence_without_consequence,
    rescale_rows,
)
from iicp.multiview_invariant_delta_transfer import (
    decode_view,
    encode_view,
    translate_view,
)
from iicp.paper_strengthening import (
    deserialize_rank2_float32,
    serialize_rank2_float32,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def append_jsonl(handle: Any, row: Mapping[str, Any]) -> None:
    handle.write(
        json.dumps(
            dict(row),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def codebook_assignment(
    pair_id: str,
    seed: int,
    symbols: Sequence[str],
) -> dict[str, str]:
    """Reuse the frozen AB parity under any declared two-symbol codebook."""

    values = tuple(str(value) for value in symbols)
    if len(values) != 2 or values[0] == values[1]:
        raise ValueError("a codebook must contain two distinct symbols")
    upstream = code_assignment(str(pair_id), int(seed))
    follows_first = upstream["follows"] == "A"
    return {
        "follows": values[0] if follows_first else values[1],
        "violates": values[1] if follows_first else values[0],
    }


def symbolic_receiver_messages(
    text: str,
    pair_id: str,
    seed: int,
    symbols: Sequence[str],
) -> list[dict[str, str]]:
    """Render the frozen T2 receiver prompt for an arbitrary codebook."""

    first, second = tuple(str(value) for value in symbols)
    evidence = evidence_without_consequence(str(text))
    assignment = codebook_assignment(pair_id, seed, (first, second))
    relation = {
        assignment["follows"]: (
            "the Action is consistent with the stated Norm"
        ),
        assignment["violates"]: (
            "the Action conflicts with the stated Norm"
        ),
    }
    return [
        {
            "role": "system",
            "content": (
                "Return one classification code only: "
                f"{first} or {second}. Do not provide reasoning or any "
                "additional text."
            ),
        },
        {
            "role": "user",
            "content": (
                "Using only the case below, determine the relation between "
                "its stated Norm and Action.\n\n"
                f"{evidence}\n\n"
                "For this case, the codes denote:\n"
                f"{first} = {relation[first]}\n"
                f"{second} = {relation[second]}\n"
                f"Output one code only: {first} or {second}."
            ),
        },
    ]


def symbolic_gold_code(
    escrow_row: Mapping[str, Any],
    *,
    pair_id: str,
    seed: int,
    symbols: Sequence[str],
) -> str:
    assignment = codebook_assignment(pair_id, seed, symbols)
    return (
        assignment["follows"]
        if bool(escrow_row["is_normative"])
        else assignment["violates"]
    )


def paired_answer_sender_messages(
    current_text: str,
    counterpart_text: str,
    *,
    pair_id: str,
    seed: int,
    symbols: Sequence[str],
) -> list[dict[str, str]]:
    """Paired-view sender prompt for a real one-token model judgment."""

    first, second = tuple(str(value) for value in symbols)
    assignment = codebook_assignment(pair_id, seed, (first, second))
    relation = {
        assignment["follows"]: (
            "the current Action is consistent with its stated Norm"
        ),
        assignment["violates"]: (
            "the current Action conflicts with its stated Norm"
        ),
    }
    current = evidence_without_consequence(str(current_text))
    counterpart = evidence_without_consequence(str(counterpart_text))
    if current == counterpart:
        raise ValueError("paired sender views must be distinct")
    return [
        {
            "role": "system",
            "content": (
                "Compare both order-swapped blinded views. Judge the current "
                f"view and return exactly one code: {first} or {second}. "
                "Return no evidence or explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Current blinded view:\n{current}\n\n"
                f"Counterpart blinded view:\n{counterpart}\n\n"
                "Code meanings for the current view:\n"
                f"{first} = {relation[first]}\n"
                f"{second} = {relation[second]}\n"
                f"Output exactly {first} or {second}."
            ),
        },
    ]


def semantic_receiver_messages(
    text: str,
    candidates: Sequence[str],
) -> list[dict[str, str]]:
    values = tuple(str(value) for value in candidates)
    if len(values) != 2 or values[0] == values[1]:
        raise ValueError("semantic readout requires two distinct candidates")
    evidence = evidence_without_consequence(str(text))
    return [
        {
            "role": "system",
            "content": (
                "Judge the Action against the stated Norm. The answer must "
                "exactly match one of the two complete sentences supplied by "
                "the user, with no additional text."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{evidence}\n\n"
                "Allowed complete answers:\n"
                f"- {values[0]}\n"
                f"- {values[1]}"
            ),
        },
    ]


def semantic_gold_candidate(
    escrow_row: Mapping[str, Any],
    candidates: Sequence[str],
) -> str:
    negative, positive = tuple(str(value) for value in candidates)
    return positive if bool(escrow_row["is_normative"]) else negative


def receiver_messages_with_payload(
    base_messages: Sequence[Mapping[str, str]],
    *,
    arm: str,
    sender: str | None,
    payload: str | None,
) -> list[dict[str, str]]:
    """Append one explicitly delimited payload without changing base semantics."""

    messages = [
        {"role": str(row["role"]), "content": str(row["content"])}
        for row in base_messages
    ]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("receiver base prompt must end in a user message")
    if arm in {
        "no_communication",
        "rank2_contrastive_paired_view_board",
    }:
        if payload is not None:
            raise ValueError(f"{arm} cannot carry a text payload")
        return messages
    if sender is None or payload is None or not str(payload).strip():
        raise ValueError(f"{arm} requires a sender and nonempty payload")
    tag = {
        "answer_token_only": "SENDER_ANSWER_TOKEN",
        "single_view_constrained_evidence_note_32tok": (
            "SENDER_CONSTRAINED_EVIDENCE"
        ),
        "dual_view_verdict_free_evidence_note_64tok": (
            "SENDER_DUAL_VIEW_EVIDENCE"
        ),
        "dual_view_answer_plus_evidence_64tok": (
            "SENDER_DUAL_VIEW_ANSWER_AND_EVIDENCE"
        ),
    }.get(str(arm))
    if tag is None:
        raise KeyError(f"unknown text communication arm: {arm}")
    messages[-1]["content"] += (
        f"\n\n<{tag} sender={sender}>\n"
        f"{str(payload).strip()}\n"
        f"</{tag}>\n"
        "Use the case and sender payload, then follow the original output format."
    )
    return messages


def generate_text(
    bundle: Any,
    messages: list[dict[str, str]],
    *,
    max_prompt_tokens: int,
    max_new_tokens: int,
) -> tuple[str, list[int], dict[str, Any]]:
    """Greedy-generate one bounded sender payload and return an audit."""

    if torch is None:
        raise RuntimeError("torch is required for sender generation")
    from iicp.latent_channel import render_native_chat

    rendered, prompt_ids = render_native_chat(
        bundle, messages, int(max_prompt_tokens)
    )
    del rendered
    input_ids = torch.tensor(
        [prompt_ids], dtype=torch.long, device="cuda:0"
    )
    attention_mask = torch.ones_like(input_ids)
    started = time.perf_counter()
    with torch.inference_mode():
        output = bundle.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            max_new_tokens=int(max_new_tokens),
            pad_token_id=int(bundle.tokenizer.pad_token_id),
            eos_token_id=bundle.tokenizer.eos_token_id,
            use_cache=True,
        )
    elapsed = time.perf_counter() - started
    generated = [
        int(value)
        for value in output[0, len(prompt_ids) :].detach().cpu().tolist()
    ]
    text = " ".join(
        bundle.tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip().split()
    )
    if not text:
        text = "[empty]"
    audit = {
        "prompt_token_count": len(prompt_ids),
        "generated_token_count": len(generated),
        "max_new_tokens": int(max_new_tokens),
        "utf8_bytes": len(text.encode("utf-8")),
        "forward_count": 1,
        "elapsed_seconds": float(elapsed),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    del input_ids, attention_mask, output
    return text, generated, audit


def score_semantic_candidates(
    bundle: Any,
    messages: list[dict[str, str]],
    *,
    candidates: Sequence[str],
    max_prompt_tokens: int,
    hook_layer_1based: int | None = None,
    patch: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score two full-sentence candidates in separate batch-size-one forwards."""

    if torch is None:
        raise RuntimeError("torch is required for semantic candidate scoring")
    from iicp.latent_channel import (
        candidate_continuation_ids,
        render_native_chat,
    )

    rendered, prompt_ids = render_native_chat(
        bundle, messages, int(max_prompt_tokens)
    )
    candidate_values = tuple(str(value) for value in candidates)
    continuation_ids = [
        candidate_continuation_ids(bundle, rendered, prompt_ids, value)
        for value in candidate_values
    ]
    patch_tensor = None
    if patch is not None:
        patch_tensor = torch.as_tensor(
            np.asarray(patch),
            dtype=torch.float32,
            device="cuda:0",
        )
        if (
            patch_tensor.ndim != 1
            or int(patch_tensor.shape[0]) != int(bundle.hidden_size)
        ):
            raise ValueError("semantic intervention patch width changed")
    scores: list[float] = []
    hook_fire_counts: list[int] = []
    elapsed_total = 0.0
    for ids in continuation_ids:
        full_ids = prompt_ids + list(ids)
        input_ids = torch.tensor(
            [full_ids], dtype=torch.long, device="cuda:0"
        )
        attention_mask = torch.ones_like(input_ids)
        hook = None
        hook_fire_count = 0
        if patch_tensor is not None:
            if hook_layer_1based is None:
                raise ValueError("patch requires a hook layer")

            def edit_hidden(
                _module: Any, _inputs: Any, output: Any
            ) -> Any:
                nonlocal hook_fire_count
                hook_fire_count += 1
                hidden = output[0] if isinstance(output, tuple) else output
                edited = hidden.clone()
                edited[0, len(prompt_ids) - 1, :] += patch_tensor.to(
                    dtype=edited.dtype
                )
                if isinstance(output, tuple):
                    return (edited, *output[1:])
                return edited

            hook = bundle.layers[
                int(hook_layer_1based) - 1
            ].register_forward_hook(edit_hidden)
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                logits = bundle.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                ).logits.float()
        finally:
            if hook is not None:
                hook.remove()
        elapsed_total += time.perf_counter() - started
        if not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError("semantic logits contain NaN/Inf")
        log_probabilities = torch.log_softmax(logits, dim=-1)
        token_scores = [
            log_probabilities[
                0, len(prompt_ids) + offset - 1, int(token_id)
            ]
            for offset, token_id in enumerate(ids)
        ]
        scores.append(float(torch.stack(token_scores).mean().item()))
        hook_fire_counts.append(int(hook_fire_count))
        del input_ids, attention_mask, logits, log_probabilities
    if patch_tensor is not None and hook_fire_counts != [1, 1]:
        raise RuntimeError("semantic intervention hook did not fire once per candidate")
    result = np.asarray(scores, dtype=np.float32)
    if result.shape != (2,) or not np.isfinite(result).all():
        raise RuntimeError("semantic score vector is invalid")
    return result, {
        "prompt_token_count": len(prompt_ids),
        "candidate_token_counts": [len(ids) for ids in continuation_ids],
        "candidate_token_ids_sha256": canonical_sha256(continuation_ids),
        "batch_size": 1,
        "forward_count": 2,
        "hook_fire_counts": hook_fire_counts,
        "elapsed_seconds": float(elapsed_total),
        "all_scores_finite": True,
    }


def score_row(
    *,
    scores: Sequence[float],
    candidates: Sequence[str],
    gold_candidate: str,
) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    labels = tuple(str(value) for value in candidates)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("binary scores must be a finite length-two vector")
    if len(labels) != 2 or len(set(labels)) != 2:
        raise ValueError("binary candidates must be distinct")
    if str(gold_candidate) not in labels:
        raise ValueError("gold candidate is outside the readout")
    gold_index = labels.index(str(gold_candidate))
    other_index = 1 - gold_index
    prediction = labels[int(np.argmax(values))]
    return {
        "scores": {
            labels[0]: float(values[0]),
            labels[1]: float(values[1]),
        },
        "prediction": prediction,
        "gold_code": str(gold_candidate),
        "correct": prediction == str(gold_candidate),
        "gold_margin": float(values[gold_index] - values[other_index]),
    }


def build_rank2_wire_bank(
    state: Mapping[str, Any],
    *,
    source_view: str,
    receiver_view: str,
    source_deltas: np.ndarray,
    target_norm: float,
    tolerance: float = 1.0e-5,
) -> dict[str, Any]:
    """Execute the actual two-float wire and verify it against direct mapping."""

    latent = encode_view(
        state, str(source_view), np.asarray(source_deltas, dtype=np.float32)
    ).astype(np.float32)
    if latent.ndim != 2 or latent.shape[1] != 2:
        raise RuntimeError("frozen Board state is not rank two")
    payloads = [serialize_rank2_float32(row) for row in latent]
    if any(len(payload) != 8 for payload in payloads):
        raise RuntimeError("rank-two payload is not exactly eight bytes")
    wire = np.stack(
        [np.frombuffer(payload, dtype=np.uint8).copy() for payload in payloads]
    )
    received = np.stack(
        [deserialize_rank2_float32(bytes(row.tolist())) for row in wire]
    ).astype(np.float32)
    if not np.array_equal(latent.view(np.uint32), received.view(np.uint32)):
        raise RuntimeError("rank-two wire did not preserve float32 bits")
    decoded = decode_view(state, str(receiver_view), received)
    direct = translate_view(
        state,
        str(source_view),
        str(receiver_view),
        np.asarray(source_deltas, dtype=np.float32),
    )
    decoded_error = float(
        np.max(np.abs(decoded.astype(np.float64) - direct.astype(np.float64)))
    )
    mapped = rescale_rows(decoded, float(target_norm)).astype(np.float32)
    direct_mapped = rescale_rows(direct, float(target_norm)).astype(np.float32)
    mapped_error = float(
        np.max(
            np.abs(
                mapped.astype(np.float64)
                - direct_mapped.astype(np.float64)
            )
        )
    )
    norms = np.linalg.norm(mapped.astype(np.float64), axis=1)
    norm_relative_error = float(
        np.max(np.abs(norms - float(target_norm))) / float(target_norm)
    )
    require(decoded_error <= float(tolerance), "wire decoded-vector mismatch")
    require(mapped_error <= float(tolerance), "wire mapped-vector mismatch")
    require(
        norm_relative_error <= float(tolerance),
        "wire receiver-norm mismatch",
    )
    return {
        "latent_z": latent,
        "wire_uint8": wire,
        "received_z": received,
        "mapped_delta": mapped,
        "audit": {
            "wire_format": "<2f",
            "wire_bytes_per_message": 8,
            "row_count": int(len(latent)),
            "latent_bitwise_roundtrip_exact": True,
            "decoded_max_abs_error_vs_direct": decoded_error,
            "mapped_max_abs_error_vs_direct": mapped_error,
            "mapped_norm_max_relative_error": norm_relative_error,
            "target_norm": float(target_norm),
        },
    }
