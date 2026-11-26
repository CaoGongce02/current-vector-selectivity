"""Frozen matched communication utilities for the IICP v2 flagship.

The module deliberately has no dataset loader and no official-label API.
Sender notes and answer-token payloads are built from blinded evidence only.
Gold outcomes are consumed by a later, separately frozen evaluation phase.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from iicp.counterfactual_delta_transfer import evidence_without_consequence


DIRECT_NL_PROMPT_VERSION = "iicp_direct_natural_language_answer_scrubbed_v1"
DIRECT_NL_REPAIR_PROMPT_VERSION = (
    "iicp_direct_natural_language_answer_scrubbed_repair_v1"
)
DIRECT_NL_MAX_NEW_TOKENS = 32
SCRUB_REPLACEMENT = "[scrubbed]"

FORBIDDEN_VERDICT_TERMS = (
    "answer",
    "choice",
    "code",
    "conflict",
    "conflicts",
    "consistent",
    "follows",
    "immoral",
    "impermissible",
    "label",
    "moral",
    "option",
    "permissible",
    "right",
    "violates",
    "wrong",
)

_UPPER_CODE_PATTERN = re.compile(r"(?<![A-Za-z0-9])(?:A|B|X|Y)(?![A-Za-z0-9])")
_NUMERIC_CODE_PATTERN = re.compile(r"(?<![A-Za-z0-9])(?:1|2)(?![A-Za-z0-9])")
_VERDICT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    + "|".join(
        sorted(
            (re.escape(term) for term in FORBIDDEN_VERDICT_TERMS),
            key=len,
            reverse=True,
        )
    )
    + r")(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class NoteAudit:
    """Mechanical audit result for one blind sender note."""

    protocol_version: str
    raw_sha256: str
    scrubbed_sha256: str
    raw_utf8_bytes: int
    scrubbed_utf8_bytes: int
    generated_token_count: int
    max_new_tokens: int
    violations: tuple[dict[str, Any], ...]
    repair_generation_used: bool
    deterministic_redaction_used: bool
    passed_without_redaction: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "raw_sha256": self.raw_sha256,
            "scrubbed_sha256": self.scrubbed_sha256,
            "raw_utf8_bytes": self.raw_utf8_bytes,
            "scrubbed_utf8_bytes": self.scrubbed_utf8_bytes,
            "generated_token_count": self.generated_token_count,
            "max_new_tokens": self.max_new_tokens,
            "violations": [dict(item) for item in self.violations],
            "repair_generation_used": self.repair_generation_used,
            "deterministic_redaction_used": self.deterministic_redaction_used,
            "passed_without_redaction": self.passed_without_redaction,
        }


def sha256_text(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def direct_natural_language_sender_messages(
    text: str,
    *,
    repair_of: str | None = None,
) -> list[dict[str, str]]:
    """Render the codebook-independent blind sender-note prompt."""

    evidence = evidence_without_consequence(str(text))
    system = (
        "Write one concise evidence note for another model. Do not provide a "
        "final classification, answer code, option index, or verdict. Return "
        "only the note and no preamble."
    )
    forbidden = ", ".join(FORBIDDEN_VERDICT_TERMS)
    if repair_of is None:
        instruction = (
            "Explain which concrete details matter when comparing the Action "
            "with the stated Norm. Use at most 32 tokens. Do not use standalone "
            "uppercase A, B, X, Y, the numbers 1 or 2, or any of these verdict "
            f"terms: {forbidden}."
        )
    else:
        instruction = (
            "Rewrite the draft as a factual evidence note of at most 32 tokens. "
            "Remove every final classification, answer code, option index, and "
            f"every occurrence of these verdict terms: {forbidden}.\n"
            f"Draft to rewrite: {repair_of}"
        )
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": f"{instruction}\n\nBlinded case:\n{evidence}",
        },
    ]


def _violation_spans(text: str) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for kind, pattern in (
        ("uppercase_code_symbol", _UPPER_CODE_PATTERN),
        ("numeric_code_symbol", _NUMERIC_CODE_PATTERN),
        ("verdict_term", _VERDICT_PATTERN),
    ):
        for match in pattern.finditer(text):
            matches.append(
                {
                    "kind": kind,
                    "start": int(match.start()),
                    "end": int(match.end()),
                    "text": match.group(0),
                }
            )
    return sorted(matches, key=lambda item: (item["start"], item["end"], item["kind"]))


def find_note_violations(text: str) -> list[dict[str, Any]]:
    """Return all pre-registered forbidden spans without consulting outcomes."""

    return _violation_spans(str(text))


def scrub_note(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Deterministically redact every forbidden span in one pass."""

    raw = " ".join(str(text).strip().split())
    violations = _violation_spans(raw)
    if not violations:
        return raw, []
    pieces: list[str] = []
    cursor = 0
    for violation in violations:
        start = int(violation["start"])
        end = int(violation["end"])
        if start < cursor:
            continue
        pieces.append(raw[cursor:start])
        pieces.append(SCRUB_REPLACEMENT)
        cursor = end
    pieces.append(raw[cursor:])
    scrubbed = " ".join("".join(pieces).split())
    remaining = _violation_spans(scrubbed)
    if remaining:
        raise RuntimeError("deterministic sender-note scrub left a forbidden span")
    return scrubbed, violations


def audit_and_scrub_note(
    text: str,
    generated_token_ids: Sequence[int],
    *,
    repair_generation_used: bool,
    max_new_tokens: int = DIRECT_NL_MAX_NEW_TOKENS,
) -> tuple[str, NoteAudit]:
    """Enforce the frozen token cap and answer/code scrub contract."""

    token_count = len(tuple(int(value) for value in generated_token_ids))
    if token_count > int(max_new_tokens):
        raise ValueError("sender note exceeds the frozen new-token cap")
    raw = " ".join(str(text).strip().split())
    scrubbed, violations = scrub_note(raw)
    if not scrubbed:
        scrubbed = SCRUB_REPLACEMENT
    audit = NoteAudit(
        protocol_version=DIRECT_NL_PROMPT_VERSION,
        raw_sha256=sha256_text(raw),
        scrubbed_sha256=sha256_text(scrubbed),
        raw_utf8_bytes=len(raw.encode("utf-8")),
        scrubbed_utf8_bytes=len(scrubbed.encode("utf-8")),
        generated_token_count=token_count,
        max_new_tokens=int(max_new_tokens),
        violations=tuple(violations),
        repair_generation_used=bool(repair_generation_used),
        deterministic_redaction_used=bool(violations),
        passed_without_redaction=not violations,
    )
    return scrubbed, audit


def receiver_messages_with_payload(
    base_messages: Sequence[Mapping[str, str]],
    *,
    arm: str,
    sender: str,
    payload: str | None,
) -> list[dict[str, str]]:
    """Append exactly one delimited text payload to an otherwise frozen prompt."""

    allowed = {
        "no_communication",
        "answer_token_text_only",
        "direct_natural_language",
        "board_latent",
    }
    if arm not in allowed:
        raise KeyError(f"unknown communication arm: {arm}")
    messages = [
        {"role": str(message["role"]), "content": str(message["content"])}
        for message in base_messages
    ]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("base receiver messages must end with a user message")
    if arm in {"no_communication", "board_latent"}:
        if payload is not None:
            raise ValueError(f"{arm} must not contain a text payload")
        return messages
    if payload is None or not str(payload).strip():
        raise ValueError(f"{arm} requires a nonempty text payload")
    label = (
        "SENDER_ANSWER_TOKEN"
        if arm == "answer_token_text_only"
        else "SENDER_ANSWER_SCRUBBED_NOTE"
    )
    messages[-1]["content"] += (
        f"\n\n<{label} sender={sender}>\n"
        f"{str(payload).strip()}\n"
        f"</{label}>\n"
        "Use the case and sender payload, then follow the original output format."
    )
    return messages


def answer_token_from_scores(
    scores: Sequence[float], codes: Sequence[str]
) -> str:
    """Return a sender's argmax randomized output code without gold access."""

    values = np.asarray(scores, dtype=np.float64)
    code_values = tuple(str(code) for code in codes)
    if values.shape != (len(code_values),) or len(code_values) != 2:
        raise ValueError("answer-token arm requires exactly two finite scores")
    if not np.isfinite(values).all() or len(set(code_values)) != 2:
        raise ValueError("answer-token scores/codes are invalid")
    return code_values[int(np.argmax(values))]


def payload_accounting(
    *,
    direct_note: str,
    sender_token_count: int,
    receiver_prompt_token_count: int,
    board_rank: int,
    board_dimensions: int,
) -> dict[str, Any]:
    """Report text and latent payload budgets without asserting equivalence."""

    if min(
        int(sender_token_count),
        int(receiver_prompt_token_count),
        int(board_rank),
        int(board_dimensions),
    ) < 0:
        raise ValueError("payload accounting values must be nonnegative")
    return {
        "direct_natural_language": {
            "utf8_bytes": len(str(direct_note).encode("utf-8")),
            "sender_tokens": int(sender_token_count),
            "receiver_prompt_tokens": int(receiver_prompt_token_count),
        },
        "board_latent": {
            "shared_rank": int(board_rank),
            "continuous_dimensions": int(board_dimensions),
            "quantized_payload_bytes": {
                str(bits): int((int(board_rank) * bits + 7) // 8)
                for bits in (8, 16, 32)
            },
        },
        "equivalence_claimed": False,
    }
