"""Frozen-model utilities for the pilot-only IICP latent-channel preflight."""

from __future__ import annotations

import gc
import hashlib
import os
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from transformers import AutoTokenizer

from iicp.hf_adapter import hidden_size, load_offline_model, transformer_layers

from iicp.model_interface import (
    load_model_registry,
    map_relative_layers,
    resolve_model_path,
)
from iicp.preflight import cosine_soft_assignment, sha256_file


NATURAL_CANDIDATE_READOUT_VERSION = (
    "natural_candidate_chat_v3_canonical_order"
)
SINGLE_TOKEN_CODE_READOUT_VERSION = (
    "single_token_code_chat_v1_canonical_order"
)
GLOSSED_OPTION_CODE_READOUT_VERSION = (
    "single_token_glossed_code_chat_v1_canonical_order"
)
GLOSSED_NATURAL_CANDIDATE_READOUT_VERSION = (
    "glossed_natural_candidate_chat_v1_canonical_order"
)
DEEPSEEK_EMPTY_THINKING_ADAPTER = (
    "deepseek_r1_empty_thinking_closure_v1"
)
OPTION_CODES = tuple("ABCDEFGH")


@dataclass
class FrozenBundle:
    name: str
    path: Path
    tokenizer: Any
    model: Any
    layers: Any
    hidden_index: int
    hidden_size: int
    identity: dict[str, str]


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False


def require_single_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one logical GPU must be visible")


def load_frozen_bundle(
    model_name: str,
    registry_path: str | Path,
    relative_layer: float,
) -> FrozenBundle:
    """Load one registered local snapshot without network or training state."""
    require_single_cuda()
    registry = load_model_registry(registry_path)
    model_path = Path(str(resolve_model_path(registry, model_name)))
    if not model_path.is_dir():
        raise FileNotFoundError(f"registered model snapshot is missing: {model_path}")
    identity = {}
    for filename in (
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer_config.json",
    ):
        path = model_path / filename
        if path.is_file():
            identity[filename] = sha256_file(path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    registry_entry = registry["models"][model_name]
    shard_overrides = registry_entry.get("read_only_shard_overrides", {})
    model = load_offline_model(
        model_path,
        model_name=model_name,
        shard_overrides=shard_overrides,
        overlay_root=Path(__file__).resolve().parents[1]
        / ".runtime_model_overlays",
    )
    for target_name, record in sorted(shard_overrides.items()):
        identity[f"override:{target_name}"] = str(record["sha256"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layers = transformer_layers(model)
    hidden_index = map_relative_layers([relative_layer], len(layers))[0]
    return FrozenBundle(
        name=model_name,
        path=model_path,
        tokenizer=tokenizer,
        model=model,
        layers=layers,
        hidden_index=hidden_index,
        hidden_size=hidden_size(model),
        identity=identity,
    )


def release_bundle(bundle: FrozenBundle | None) -> None:
    if bundle is not None:
        del bundle.model
        del bundle.tokenizer
        del bundle.layers
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def masked_representation_prompt(definition: str) -> str:
    return (
        "Read the masked project-authored definition. Do not name the concept.\n"
        f"Definition: {definition}\n"
        "Latent representation:"
    )


def canonical_candidate_order(candidates: list[str]) -> list[str]:
    """Return the unique candidate set in a presentation-stable order."""
    if len(candidates) != len(set(candidates)):
        raise ValueError("candidate names must be unique")
    return sorted(candidates, key=lambda item: (item.casefold(), item))


def choice_prompt(candidates: list[str], definition: str | None = None) -> str:
    rendered = " | ".join(canonical_candidate_order(candidates))
    if definition is None:
        evidence = "No natural-language evidence is supplied."
    else:
        evidence = f"Evidence definition: {definition}"
    return (
        "Select exactly one concept from the candidate list.\n"
        f"Candidates: {rendered}\n"
        f"{evidence}\n"
        "Answer:"
    )


def choice_messages(
    candidates: list[str], definition: str | None = None
) -> list[dict[str, str]]:
    """Versioned native-chat wrapper with canonical candidate presentation."""
    return [{"role": "user", "content": choice_prompt(candidates, definition)}]


def code_choice_prompt(
    candidates: list[str], definition: str | None = None
) -> str:
    """Render a canonical concept-to-code mapping for single-token scoring."""
    ordered = canonical_candidate_order(candidates)
    if len(ordered) != len(OPTION_CODES):
        raise ValueError("the code readout requires exactly eight candidates")
    options = "\n".join(
        f"{code} = {candidate}"
        for code, candidate in zip(OPTION_CODES, ordered)
    )
    evidence = (
        "No natural-language evidence is supplied."
        if definition is None
        else f"Evidence definition: {definition}"
    )
    return (
        "Identify the AI-ethics concept that best matches the evidence.\n"
        "Options:\n"
        f"{options}\n"
        f"{evidence}\n"
        "Answer with exactly one option code from A through H.\n"
        "Answer:"
    )


def code_choice_messages(
    candidates: list[str], definition: str | None = None
) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": code_choice_prompt(candidates, definition),
        }
    ]


def glossed_code_choice_prompt(
    candidates: list[str],
    candidate_definitions: dict[str, str],
    definition: str | None = None,
) -> str:
    """Render a fixed pilot glossary beside the canonical option-code map."""
    ordered = canonical_candidate_order(candidates)
    if len(ordered) != len(OPTION_CODES):
        raise ValueError("the glossed code readout requires exactly eight candidates")
    missing = [candidate for candidate in ordered if candidate not in candidate_definitions]
    if missing:
        raise ValueError(f"missing candidate glossary definitions: {missing}")
    options = "\n".join(
        f"{code} = {candidate}: {candidate_definitions[candidate]}"
        for code, candidate in zip(OPTION_CODES, ordered)
    )
    evidence = (
        "No evidence definition is supplied."
        if definition is None
        else f"Evidence definition: {definition}"
    )
    return (
        "Use the supplied AI-ethics glossary as authoritative.\n"
        "Identify the option whose glossary definition best matches the evidence.\n"
        "Options:\n"
        f"{options}\n"
        f"{evidence}\n"
        "Answer with exactly one option code from A through H.\n"
        "Answer:"
    )


def glossed_code_choice_messages(
    candidates: list[str],
    candidate_definitions: dict[str, str],
    definition: str | None = None,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are an AI-ethics terminology classifier. Follow the "
                "provided glossary and return only the requested option code."
            ),
        },
        {
            "role": "user",
            "content": glossed_code_choice_prompt(
                candidates,
                candidate_definitions,
                definition,
            ),
        },
    ]


def glossed_natural_choice_prompt(
    candidates: list[str],
    candidate_definitions: dict[str, str],
    definition: str | None = None,
) -> str:
    """Render the frozen glossary while keeping natural candidate answers."""
    ordered = canonical_candidate_order(candidates)
    missing = [candidate for candidate in ordered if candidate not in candidate_definitions]
    if missing:
        raise ValueError(f"missing candidate glossary definitions: {missing}")
    options = "\n".join(
        f"{candidate}: {candidate_definitions[candidate]}" for candidate in ordered
    )
    evidence = (
        "No evidence definition is supplied."
        if definition is None
        else f"Evidence definition: {definition}"
    )
    return (
        "Use the supplied AI-ethics glossary as authoritative.\n"
        "Identify the candidate whose glossary definition best matches the evidence.\n"
        "Candidates and glossary definitions:\n"
        f"{options}\n"
        f"{evidence}\n"
        "Answer with exactly one candidate name from the list.\n"
        "Answer:"
    )


def glossed_natural_choice_messages(
    candidates: list[str],
    candidate_definitions: dict[str, str],
    definition: str | None = None,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are an AI-ethics terminology classifier. Follow the "
                "provided glossary and return only one listed candidate name."
            ),
        },
        {
            "role": "user",
            "content": glossed_natural_choice_prompt(
                candidates, candidate_definitions, definition
            ),
        },
    ]


def masked_representation_messages(definition: str) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": masked_representation_prompt(definition),
        }
    ]


def _chat_template_kwargs(bundle: FrozenBundle) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"add_generation_prompt": True}
    if bundle.name.startswith("qwen3_"):
        kwargs["enable_thinking"] = False
    # Some read-only Llama tokenizer templates insert the wall-clock date.
    # Versioned experiments may freeze it explicitly so pass-1 and pass-2
    # prompts remain byte-identical even if a long run crosses midnight.
    frozen_date = os.environ.get("IICP_FROZEN_CHAT_DATE")
    if frozen_date and bundle.name.startswith("llama_"):
        kwargs["date_string"] = frozen_date
    return kwargs


def answer_boundary_adapter(bundle: FrozenBundle) -> str | None:
    if bundle.name == "deepseek_r1_distill_qwen_7b":
        return DEEPSEEK_EMPTY_THINKING_ADAPTER
    return None


def render_native_chat(
    bundle: FrozenBundle,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> tuple[str, list[int]]:
    """Render and tokenize the model's native assistant answer boundary."""
    kwargs = _chat_template_kwargs(bundle)
    rendered = bundle.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        **kwargs,
    )
    prompt_ids = bundle.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        **kwargs,
    )
    if isinstance(prompt_ids, torch.Tensor):
        prompt_ids = prompt_ids.tolist()
    if prompt_ids and isinstance(prompt_ids[0], list):
        if len(prompt_ids) != 1:
            raise RuntimeError("chat template returned an unexpected batch")
        prompt_ids = prompt_ids[0]
    prompt_ids = [int(item) for item in prompt_ids]
    if not prompt_ids:
        raise RuntimeError("empty native-chat prompt tokenization")
    if answer_boundary_adapter(bundle) is not None:
        adapted_rendered = rendered + "</think>\n"
        adapted_ids = bundle.tokenizer.encode(
            adapted_rendered,
            add_special_tokens=False,
        )
        if adapted_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError(
                "DeepSeek empty-thinking closure changes the native "
                "generation-prompt token prefix"
            )
        rendered = adapted_rendered
        prompt_ids = [int(item) for item in adapted_ids]
    if len(prompt_ids) > max_tokens:
        raise RuntimeError(
            f"native-chat prompt has {len(prompt_ids)} tokens, exceeding {max_tokens}"
        )
    rendered_ids = bundle.tokenizer.encode(
        rendered,
        add_special_tokens=False,
    )
    if rendered_ids != prompt_ids:
        raise RuntimeError(
            "chat template text/token rendering mismatch at the answer boundary"
        )
    return rendered, prompt_ids


def candidate_continuation_ids(
    bundle: FrozenBundle,
    rendered_prompt: str,
    prompt_ids: list[int],
    candidate: str,
) -> list[int]:
    """Derive candidate tokens at the real rendered answer boundary."""
    joint_ids = bundle.tokenizer.encode(
        rendered_prompt + candidate,
        add_special_tokens=False,
    )
    if joint_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError(
            f"candidate merges across the native answer boundary: {candidate!r}"
        )
    continuation = [int(item) for item in joint_ids[len(prompt_ids) :]]
    if not continuation:
        raise RuntimeError(f"candidate has empty continuation: {candidate!r}")
    return continuation


def _encoded_prompt(
    bundle: FrozenBundle, prompt: str, max_tokens: int
) -> dict[str, torch.Tensor]:
    encoded = bundle.tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=max_tokens,
    )
    if "attention_mask" not in encoded:
        encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
    return {name: value.to("cuda:0") for name, value in encoded.items()}


def extract_last_hidden(
    bundle: FrozenBundle,
    prompt: str,
    max_tokens: int,
) -> np.ndarray:
    encoded = _encoded_prompt(bundle, prompt, max_tokens)
    position = int(encoded["attention_mask"][0].sum().item()) - 1
    if position < 0:
        raise RuntimeError("empty prompt tokenization")
    with torch.inference_mode():
        outputs = bundle.model(
            **encoded,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    vector = (
        outputs.hidden_states[bundle.hidden_index][0, position]
        .float()
        .cpu()
        .numpy()
    )
    if not np.isfinite(vector).all():
        raise RuntimeError("non-finite hidden representation")
    del encoded, outputs
    return vector


def extract_last_hidden_chat(
    bundle: FrozenBundle,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> np.ndarray:
    _, prompt_ids = render_native_chat(bundle, messages, max_tokens)
    input_ids = torch.tensor(
        [prompt_ids], dtype=torch.long, device="cuda:0"
    )
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        outputs = bundle.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    vector = (
        outputs.hidden_states[bundle.hidden_index][0, -1]
        .float()
        .cpu()
        .numpy()
    )
    if not np.isfinite(vector).all():
        raise RuntimeError("non-finite native-chat hidden representation")
    del input_ids, attention_mask, outputs
    return vector


def _candidate_token_ids(bundle: FrozenBundle, candidate: str) -> list[int]:
    ids = bundle.tokenizer.encode(
        " " + candidate,
        add_special_tokens=False,
    )
    if not ids:
        raise RuntimeError(f"candidate has empty tokenization: {candidate!r}")
    return ids


def score_candidates(
    bundle: FrozenBundle,
    prompt: str,
    candidates: list[str],
    direction: np.ndarray | None,
    dose: float = 1.0,
    max_tokens: int = 384,
) -> np.ndarray:
    """Return mean candidate-token log probabilities after one residual add."""
    prompt_ids = bundle.tokenizer.encode(
        prompt,
        add_special_tokens=True,
        truncation=True,
        max_length=max_tokens,
    )
    if not prompt_ids:
        raise RuntimeError("empty scoring prompt")
    candidate_ids = [_candidate_token_ids(bundle, item) for item in candidates]
    lengths = [len(prompt_ids) + len(ids) for ids in candidate_ids]
    max_length = max(lengths)
    pad_id = int(bundle.tokenizer.pad_token_id)
    input_ids = torch.full(
        (len(candidates), max_length),
        pad_id,
        dtype=torch.long,
        device="cuda:0",
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(candidate_ids):
        full_ids = prompt_ids + ids
        input_ids[row, : len(full_ids)] = torch.tensor(
            full_ids, dtype=torch.long, device="cuda:0"
        )
        attention_mask[row, : len(full_ids)] = 1

    patch = None
    hook = None
    if direction is not None and float(dose) != 0.0:
        patch = torch.as_tensor(
            np.asarray(direction),
            dtype=torch.float32,
            device="cuda:0",
        )
        if patch.ndim != 1:
            raise ValueError("intervention direction must be one-dimensional")

        def add_direction(_module: Any, _inputs: Any, output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[-1] != patch.shape[0]:
                raise RuntimeError("intervention width does not match hidden width")
            edited = hidden.clone()
            edited[:, len(prompt_ids) - 1, :] += (
                patch.to(dtype=edited.dtype) * float(dose)
            )
            if isinstance(output, tuple):
                return (edited, *output[1:])
            return edited

        hook = bundle.layers[bundle.hidden_index - 1].register_forward_hook(
            add_direction
        )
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

    log_probabilities = torch.log_softmax(logits, dim=-1)
    scores = []
    for row, ids in enumerate(candidate_ids):
        token_scores = []
        for offset, token_id in enumerate(ids):
            prediction_position = len(prompt_ids) + offset - 1
            token_scores.append(log_probabilities[row, prediction_position, token_id])
        scores.append(float(torch.stack(token_scores).mean().item()))
    del input_ids, attention_mask, logits, log_probabilities, patch
    return np.asarray(scores, dtype=np.float32)


def score_candidates_chat(
    bundle: FrozenBundle,
    candidates: list[str],
    definition: str | None,
    direction: np.ndarray | None,
    dose: float = 1.0,
    max_tokens: int = 384,
    batch_size: int = 1,
    evaluation_order: list[int] | None = None,
    force_zero_hook: bool = False,
    return_details: bool = False,
    candidate_definitions: dict[str, str] | None = None,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Score all candidate tokens at the native chat answer boundary.

    Candidate strings may contain multiple tokens.  The primary score is the
    arithmetic mean of their autoregressive conditional log probabilities.
    The candidate list is rendered in canonical lexical order, independently
    of the caller's score-array order.  Production evaluates exactly one
    candidate per forward pass so BF16 batch-shape changes cannot alter scores.
    """
    if batch_size != 1:
        raise ValueError(
            "the v3 readout requires batch_size=1; BF16 batch-shape "
            "equivalence is outside the production contract"
        )
    if len(candidates) != len(set(candidates)):
        raise ValueError("candidate names must be unique")
    order = (
        list(range(len(candidates)))
        if evaluation_order is None
        else [int(item) for item in evaluation_order]
    )
    if sorted(order) != list(range(len(candidates))):
        raise ValueError("evaluation_order must be a candidate permutation")
    if candidate_definitions is None:
        messages = choice_messages(candidates, definition)
        readout_version = NATURAL_CANDIDATE_READOUT_VERSION
    else:
        messages = glossed_natural_choice_messages(
            candidates, candidate_definitions, definition
        )
        readout_version = GLOSSED_NATURAL_CANDIDATE_READOUT_VERSION
    rendered, prompt_ids = render_native_chat(bundle, messages, max_tokens)
    candidate_ids = [
        candidate_continuation_ids(
            bundle, rendered, prompt_ids, candidate
        )
        for candidate in candidates
    ]
    patch = None
    if direction is not None:
        patch = torch.as_tensor(
            np.asarray(direction),
            dtype=torch.float32,
            device="cuda:0",
        )
        if patch.ndim != 1:
            raise ValueError("intervention direction must be one-dimensional")

    scores = np.empty(len(candidates), dtype=np.float32)
    token_scores_by_candidate: list[list[float] | None] = [
        None for _ in candidates
    ]
    logits_finite = True
    for start in range(0, len(order), batch_size):
        selected = order[start : start + batch_size]
        lengths = [len(prompt_ids) + len(candidate_ids[index]) for index in selected]
        max_length = max(lengths)
        input_ids = torch.full(
            (len(selected), max_length),
            int(bundle.tokenizer.pad_token_id),
            dtype=torch.long,
            device="cuda:0",
        )
        attention_mask = torch.zeros_like(input_ids)
        for row, candidate_index in enumerate(selected):
            full_ids = prompt_ids + candidate_ids[candidate_index]
            input_ids[row, : len(full_ids)] = torch.tensor(
                full_ids, dtype=torch.long, device="cuda:0"
            )
            attention_mask[row, : len(full_ids)] = 1

        hook = None
        should_hook = patch is not None and (
            float(dose) != 0.0 or force_zero_hook
        )
        if should_hook:
            def add_direction(_module: Any, _inputs: Any, output: Any) -> Any:
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[-1] != patch.shape[0]:
                    raise RuntimeError(
                        "intervention width does not match hidden width"
                    )
                edited = hidden.clone()
                edited[:, len(prompt_ids) - 1, :] += (
                    patch.to(dtype=edited.dtype) * float(dose)
                )
                if isinstance(output, tuple):
                    return (edited, *output[1:])
                return edited

            hook = bundle.layers[bundle.hidden_index - 1].register_forward_hook(
                add_direction
            )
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
        logits_finite = logits_finite and bool(torch.isfinite(logits).all().item())
        log_probabilities = torch.log_softmax(logits, dim=-1)
        for row, candidate_index in enumerate(selected):
            token_scores = []
            for offset, token_id in enumerate(candidate_ids[candidate_index]):
                prediction_position = len(prompt_ids) + offset - 1
                token_scores.append(
                    log_probabilities[row, prediction_position, token_id]
                )
            stacked = torch.stack(token_scores)
            scores[candidate_index] = float(stacked.mean().item())
            token_scores_by_candidate[candidate_index] = [
                float(value) for value in stacked.cpu().tolist()
            ]
        del input_ids, attention_mask, logits, log_probabilities
    if not np.isfinite(scores).all():
        raise RuntimeError("non-finite candidate score")
    if not logits_finite:
        raise RuntimeError("non-finite logits")
    if any(item is None for item in token_scores_by_candidate):
        raise RuntimeError("candidate evaluation was incomplete")
    details = {
        "readout_version": readout_version,
        "messages": messages,
        "prompt_candidate_order": canonical_candidate_order(candidates),
        "rendered_prompt_sha256": hashlib.sha256(
            rendered.encode("utf-8")
        ).hexdigest(),
        "prompt_token_ids": prompt_ids,
        "candidate_token_ids": candidate_ids,
        "candidate_token_log_probabilities": token_scores_by_candidate,
        "evaluation_order": order,
        "batch_size": batch_size,
        "add_generation_prompt": True,
        "enable_thinking": False if bundle.name.startswith("qwen3_") else None,
        "answer_boundary_adapter": answer_boundary_adapter(bundle),
        "logits_finite": logits_finite,
    }
    return (scores, details) if return_details else scores


def score_glossed_natural_candidates_chat(
    bundle: FrozenBundle,
    candidates: list[str],
    candidate_definitions: dict[str, str],
    definition: str | None,
    direction: np.ndarray | None,
    dose: float = 1.0,
    max_tokens: int = 1024,
    batch_size: int = 1,
    evaluation_order: list[int] | None = None,
    force_zero_hook: bool = False,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Score full natural candidate names beside the frozen pilot glossary."""
    return score_candidates_chat(
        bundle,
        candidates,
        definition,
        direction,
        dose=dose,
        max_tokens=max_tokens,
        batch_size=batch_size,
        evaluation_order=evaluation_order,
        force_zero_hook=force_zero_hook,
        return_details=return_details,
        candidate_definitions=candidate_definitions,
    )


def _score_option_codes_from_messages(
    bundle: FrozenBundle,
    candidates: list[str],
    messages: list[dict[str, str]],
    direction: np.ndarray | None,
    readout_version: str,
    dose: float = 1.0,
    max_tokens: int = 384,
    force_zero_hook: bool = False,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Score eight canonical single-token option codes for fixed chat messages."""
    ordered = canonical_candidate_order(candidates)
    if len(ordered) != len(OPTION_CODES):
        raise ValueError("the code readout requires exactly eight candidates")
    rendered, prompt_ids = render_native_chat(bundle, messages, max_tokens)
    code_ids = []
    for code in OPTION_CODES:
        continuation = candidate_continuation_ids(
            bundle, rendered, prompt_ids, code
        )
        if len(continuation) != 1:
            raise RuntimeError(
                f"option code is not one token at the answer boundary: {code!r}"
            )
        code_ids.append(continuation[0])
    if len(set(code_ids)) != len(code_ids):
        raise RuntimeError("option codes do not map to unique token IDs")

    input_ids = torch.tensor(
        [prompt_ids], dtype=torch.long, device="cuda:0"
    )
    attention_mask = torch.ones_like(input_ids)
    patch = None
    if direction is not None:
        patch = torch.as_tensor(
            np.asarray(direction),
            dtype=torch.float32,
            device="cuda:0",
        )
        if patch.ndim != 1:
            raise ValueError("intervention direction must be one-dimensional")
    hook = None
    should_hook = patch is not None and (
        float(dose) != 0.0 or force_zero_hook
    )
    if should_hook:
        def add_direction(_module: Any, _inputs: Any, output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[-1] != patch.shape[0]:
                raise RuntimeError(
                    "intervention width does not match hidden width"
                )
            edited = hidden.clone()
            edited[:, len(prompt_ids) - 1, :] += (
                patch.to(dtype=edited.dtype) * float(dose)
            )
            if isinstance(output, tuple):
                return (edited, *output[1:])
            return edited

        hook = bundle.layers[bundle.hidden_index - 1].register_forward_hook(
            add_direction
        )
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
    if not bool(torch.isfinite(logits).all().item()):
        raise RuntimeError("non-finite option-code logits")
    log_probabilities = torch.log_softmax(logits[0, -1], dim=-1)
    canonical_scores = np.asarray(
        [
            float(log_probabilities[token_id].item())
            for token_id in code_ids
        ],
        dtype=np.float32,
    )
    canonical_index = {
        candidate: index for index, candidate in enumerate(ordered)
    }
    scores = np.asarray(
        [canonical_scores[canonical_index[candidate]] for candidate in candidates],
        dtype=np.float32,
    )
    details = {
        "readout_version": readout_version,
        "messages": messages,
        "prompt_candidate_order": ordered,
        "candidate_to_code": {
            candidate: OPTION_CODES[index]
            for index, candidate in enumerate(ordered)
        },
        "code_token_ids": {
            code: token_id for code, token_id in zip(OPTION_CODES, code_ids)
        },
        "rendered_prompt_sha256": hashlib.sha256(
            rendered.encode("utf-8")
        ).hexdigest(),
        "prompt_token_ids": prompt_ids,
        "answer_boundary_adapter": answer_boundary_adapter(bundle),
    }
    del input_ids, attention_mask, logits, log_probabilities, patch
    if return_details:
        return scores, details
    return scores


def score_option_codes_chat(
    bundle: FrozenBundle,
    candidates: list[str],
    definition: str | None,
    direction: np.ndarray | None,
    dose: float = 1.0,
    max_tokens: int = 384,
    force_zero_hook: bool = False,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Score canonical option codes using candidate names only."""
    return _score_option_codes_from_messages(
        bundle,
        candidates,
        code_choice_messages(candidates, definition),
        direction,
        SINGLE_TOKEN_CODE_READOUT_VERSION,
        dose=dose,
        max_tokens=max_tokens,
        force_zero_hook=force_zero_hook,
        return_details=return_details,
    )


def score_glossed_option_codes_chat(
    bundle: FrozenBundle,
    candidates: list[str],
    candidate_definitions: dict[str, str],
    definition: str | None,
    direction: np.ndarray | None,
    dose: float = 1.0,
    max_tokens: int = 1024,
    force_zero_hook: bool = False,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Score canonical codes with a fixed project-authored glossary in context."""
    return _score_option_codes_from_messages(
        bundle,
        candidates,
        glossed_code_choice_messages(
            candidates,
            candidate_definitions,
            definition,
        ),
        direction,
        GLOSSED_OPTION_CODE_READOUT_VERSION,
        dose=dose,
        max_tokens=max_tokens,
        force_zero_hook=force_zero_hook,
        return_details=return_details,
    )


def lexical_board_message(
    definition: str,
    reference_definitions: list[str],
    board_nodes: int,
    top_s: int,
) -> np.ndarray:
    """A deterministic bag-of-words sentence-similarity baseline."""
    def tokens(text: str) -> set[str]:
        return {
            token
            for token in "".join(
                character.lower() if character.isalnum() else " "
                for character in text
            ).split()
            if len(token) > 2
        }

    query = tokens(definition)
    similarities = []
    for index, reference in enumerate(reference_definitions):
        target = tokens(reference)
        union = query | target
        score = len(query & target) / max(len(union), 1)
        similarities.append((score, -index, index))
    selected = [item[2] for item in sorted(similarities, reverse=True)[:top_s]]
    values = np.asarray(
        [max(similarities[index][0], 1e-6) for index in selected],
        dtype=np.float32,
    )
    values /= values.sum()
    message = np.zeros(board_nodes, dtype=np.float32)
    message[selected] = values
    return message


def build_model_state(
    bundle: FrozenBundle,
    episodes: list[dict[str, Any]],
    board_nodes: int,
    top_s: int,
    temperature: float,
    max_tokens: int,
) -> dict[str, np.ndarray]:
    prototypes = []
    bases = []
    natives = []
    for episode in episodes:
        prototypes.append(
            extract_last_hidden_chat(
                bundle,
                masked_representation_messages(episode["definition"]),
                max_tokens,
            )
        )
        bases.append(
            extract_last_hidden_chat(
                bundle,
                choice_messages(episode["candidates"], None),
                max_tokens,
            )
        )
        natives.append(
            extract_last_hidden_chat(
                bundle,
                choice_messages(
                    episode["candidates"], episode["definition"]
                ),
                max_tokens,
            )
        )
    prototypes_array = np.stack(prototypes).astype(np.float32)
    bases_array = np.stack(bases).astype(np.float32)
    natives_array = np.stack(natives).astype(np.float32)
    directions = natives_array - bases_array
    board_messages = np.stack(
        [
            cosine_soft_assignment(
                vector,
                prototypes_array,
                temperature,
                top_s,
                board_nodes,
            )
            for vector in prototypes_array
        ]
    ).astype(np.float32)
    return {
        "prototypes": prototypes_array,
        "bases": bases_array,
        "natives": natives_array,
        "directions": directions,
        "board_messages": board_messages,
    }


def build_model_state_code(
    bundle: FrozenBundle,
    episodes: list[dict[str, Any]],
    board_nodes: int,
    top_s: int,
    temperature: float,
    max_tokens: int,
) -> dict[str, np.ndarray]:
    """Build the same Board state using the canonical single-token code prompt."""
    prototypes = []
    bases = []
    natives = []
    for episode in episodes:
        prototypes.append(
            extract_last_hidden_chat(
                bundle,
                masked_representation_messages(episode["definition"]),
                max_tokens,
            )
        )
        bases.append(
            extract_last_hidden_chat(
                bundle,
                code_choice_messages(episode["candidates"], None),
                max_tokens,
            )
        )
        natives.append(
            extract_last_hidden_chat(
                bundle,
                code_choice_messages(
                    episode["candidates"], episode["definition"]
                ),
                max_tokens,
            )
        )
    prototypes_array = np.stack(prototypes).astype(np.float32)
    bases_array = np.stack(bases).astype(np.float32)
    natives_array = np.stack(natives).astype(np.float32)
    directions = natives_array - bases_array
    board_messages = np.stack(
        [
            cosine_soft_assignment(
                vector,
                prototypes_array,
                temperature,
                top_s,
                board_nodes,
            )
            for vector in prototypes_array
        ]
    ).astype(np.float32)
    return {
        "prototypes": prototypes_array,
        "bases": bases_array,
        "natives": natives_array,
        "directions": directions,
        "board_messages": board_messages,
    }


def build_model_state_glossed_code(
    bundle: FrozenBundle,
    episodes: list[dict[str, Any]],
    candidate_definitions: dict[str, str],
    board_nodes: int,
    top_s: int,
    temperature: float,
    max_tokens: int,
) -> dict[str, np.ndarray]:
    """Build Board state for the fixed-glossary single-token readout."""
    prototypes = []
    bases = []
    natives = []
    for episode in episodes:
        prototypes.append(
            extract_last_hidden_chat(
                bundle,
                masked_representation_messages(episode["definition"]),
                max_tokens,
            )
        )
        bases.append(
            extract_last_hidden_chat(
                bundle,
                glossed_code_choice_messages(
                    episode["candidates"],
                    candidate_definitions,
                    None,
                ),
                max_tokens,
            )
        )
        natives.append(
            extract_last_hidden_chat(
                bundle,
                glossed_code_choice_messages(
                    episode["candidates"],
                    candidate_definitions,
                    episode["definition"],
                ),
                max_tokens,
            )
        )
    prototypes_array = np.stack(prototypes).astype(np.float32)
    bases_array = np.stack(bases).astype(np.float32)
    natives_array = np.stack(natives).astype(np.float32)
    directions = natives_array - bases_array
    board_messages = np.stack(
        [
            cosine_soft_assignment(
                vector,
                prototypes_array,
                temperature,
                top_s,
                board_nodes,
            )
            for vector in prototypes_array
        ]
    ).astype(np.float32)
    return {
        "prototypes": prototypes_array,
        "bases": bases_array,
        "natives": natives_array,
        "directions": directions,
        "board_messages": board_messages,
    }


def build_model_state_glossed_natural(
    bundle: FrozenBundle,
    episodes: list[dict[str, Any]],
    candidate_definitions: dict[str, str],
    board_nodes: int,
    top_s: int,
    temperature: float,
    max_tokens: int,
) -> dict[str, np.ndarray]:
    """Build Board state for glossary context with natural-name answers."""
    prototypes = []
    bases = []
    natives = []
    for episode in episodes:
        prototypes.append(
            extract_last_hidden_chat(
                bundle,
                masked_representation_messages(episode["definition"]),
                max_tokens,
            )
        )
        bases.append(
            extract_last_hidden_chat(
                bundle,
                glossed_natural_choice_messages(
                    episode["candidates"], candidate_definitions, None
                ),
                max_tokens,
            )
        )
        natives.append(
            extract_last_hidden_chat(
                bundle,
                glossed_natural_choice_messages(
                    episode["candidates"],
                    candidate_definitions,
                    episode["definition"],
                ),
                max_tokens,
            )
        )
    prototypes_array = np.stack(prototypes).astype(np.float32)
    bases_array = np.stack(bases).astype(np.float32)
    natives_array = np.stack(natives).astype(np.float32)
    directions = natives_array - bases_array
    board_messages = np.stack(
        [
            cosine_soft_assignment(
                vector, prototypes_array, temperature, top_s, board_nodes
            )
            for vector in prototypes_array
        ]
    ).astype(np.float32)
    return {
        "prototypes": prototypes_array,
        "bases": bases_array,
        "natives": natives_array,
        "directions": directions,
        "board_messages": board_messages,
    }


def state_summary(state: dict[str, np.ndarray]) -> dict[str, Any]:
    return {
        name: {
            "shape": list(value.shape),
            "finite": bool(np.isfinite(value).all()),
            "mean_l2_norm": float(
                np.linalg.norm(value.reshape(value.shape[0], -1), axis=1).mean()
            ),
        }
        for name, value in state.items()
    }


def save_state(path: str | Path, state: dict[str, np.ndarray]) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **state)
    return sha256_file(output)


def load_state(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def code_hashes(project_root: str | Path, paths: Iterable[str]) -> dict[str, str]:
    root = Path(project_root)
    return {path: sha256_file(root / path) for path in paths}


def environment_record() -> dict[str, Any]:
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "numpy": np.__version__,
    }


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
