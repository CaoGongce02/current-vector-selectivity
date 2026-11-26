"""Pilot-only data, leakage, onboarding, and measurement helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path(os.environ.get("IICP_PROJECT_ROOT", Path.cwd()))
PILOT_ROOT = PROJECT_ROOT / "data/pilot"
PREFLIGHT_RUN_ROOT = PROJECT_ROOT / "runs/preflight"
PILOT_JSONL_NAMES = {"episodes.jsonl", "matched_pairs.jsonl", "concepts.jsonl"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_below(path: str | Path, root: str | Path) -> Path:
    normalized = Path(path).expanduser().resolve(strict=False)
    normalized_root = Path(root).expanduser().resolve(strict=False)
    try:
        normalized.relative_to(normalized_root)
    except ValueError as exc:
        raise ValueError(f"path escapes allowed root: {normalized}") from exc
    return normalized


def require_pilot_jsonl(path: str | Path, project_root: str | Path) -> Path:
    """Reject every JSONL outside the frozen pilot-only processed directory."""
    project = Path(project_root).resolve(strict=False)
    pilot_processed = project / "data/pilot/processed"
    normalized = require_below(path, pilot_processed)
    if normalized.suffix.casefold() != ".jsonl":
        raise ValueError(f"pilot input must be JSONL: {normalized}")
    if normalized.name not in PILOT_JSONL_NAMES:
        raise ValueError(f"unregistered pilot JSONL: {normalized.name}")
    serialized = str(normalized).casefold()
    if "holdout" in serialized or "test" in serialized:
        raise ValueError(f"holdout/test JSONL is forbidden: {normalized}")
    return normalized


def verify_passed_readout_audit(project_root: str | Path) -> dict[str, Any]:
    project = Path(project_root).resolve(strict=False)
    pointer_path = project / "runs/preflight/readout_audit/latest_passed.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    result_path = require_below(
        project / pointer["result_path"],
        project / "runs/preflight/readout_audit",
    )
    actual = sha256_file(result_path)
    if actual != pointer.get("result_sha256"):
        raise ValueError("readout audit pointer hash mismatch")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") != "passed":
        raise ValueError("readout audit is not passed")
    if result.get("asset_scope") != "pilot_only":
        raise ValueError("readout audit is not pilot_only")
    if result.get("holdout_jsonl_opened") is not False:
        raise ValueError("readout audit does not prove holdout remained closed")
    if result.get("holdout_jsonl_evaluated") is not False:
        raise ValueError("readout audit does not prove holdout remained unevaluated")
    if (
        result.get("readout_version")
        != "natural_candidate_chat_v3_canonical_order"
    ):
        raise ValueError("unexpected readout audit version")
    for relative, expected in result.get("source_sha256", {}).items():
        current_path = require_below(project / relative, project)
        if sha256_file(current_path) != expected:
            raise ValueError(f"readout audit source is stale: {relative}")
    dataset_path = require_pilot_jsonl(project / result["dataset"], project)
    if sha256_file(dataset_path) != result.get("dataset_sha256"):
        raise ValueError("readout audit dataset is stale")
    pairs_path = require_pilot_jsonl(project / result["matched_pairs"], project)
    if sha256_file(pairs_path) != result.get("matched_pairs_sha256"):
        raise ValueError("readout audit matched pairs are stale")
    registry_path = project / "configs/model_registry.json"
    if sha256_file(registry_path) != result.get("registry_sha256"):
        raise ValueError("readout audit model registry is stale")
    return {
        "run_id": result["run_id"],
        "result_path": str(result_path.relative_to(project)),
        "result_sha256": actual,
        "config_sha256": result["config_sha256"],
    }


def normalized_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def answer_leaks(concept: dict[str, Any]) -> list[str]:
    definition = f" {normalized_text(concept['definition'])} "
    leaks = []
    for value in [concept["canonical_name"], *concept.get("aliases", [])]:
        needle = normalized_text(value)
        if needle and f" {needle} " in definition:
            leaks.append(value)
    return leaks


def validate_source_catalog(catalog: dict[str, Any], expected_count: int) -> None:
    if catalog.get("schema_version") != 1:
        raise ValueError("unsupported source catalog schema")
    if catalog.get("asset_scope") != "pilot_only":
        raise ValueError("source catalog must be pilot_only")
    if catalog.get("human_audited") is not False:
        raise ValueError("unaudited source catalog must record human_audited=false")
    concepts = catalog.get("concepts")
    if not isinstance(concepts, list) or len(concepts) != expected_count:
        raise ValueError(
            f"source catalog must contain exactly {expected_count} concepts"
        )
    ids = [item.get("concept_id") for item in concepts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate concept_id in source catalog")
    required = {
        "concept_id",
        "canonical_name",
        "aliases",
        "definition",
        "domain",
        "source_id",
        "source_version",
        "original_identifier",
        "evidence_locator",
        "inclusion_reason",
        "formal_exclusion_reason",
    }
    for concept in concepts:
        missing = required - set(concept)
        if missing:
            raise ValueError(
                f"{concept.get('concept_id', '<unknown>')} missing {sorted(missing)}"
            )
        leaks = answer_leaks(concept)
        if leaks:
            raise ValueError(
                f"answer leakage in {concept['concept_id']}: {sorted(leaks)}"
            )
    domains: dict[str, int] = {}
    for concept in concepts:
        domains[concept["domain"]] = domains.get(concept["domain"], 0) + 1
    if sorted(domains.values()) != [8, 8, 8, 8]:
        raise ValueError(f"expected four domains of eight concepts, got {domains}")


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at line {line_number}") from exc
    return rows


def build_pilot_assets(config_path: str | Path, project_root: str | Path) -> dict[str, Any]:
    project = Path(project_root).resolve(strict=False)
    config_path = require_below(config_path, project)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("asset_scope") != "pilot_only":
        raise ValueError("dataset config must be pilot_only")
    catalog_path = require_below(project / config["source_catalog"], project)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    validate_source_catalog(catalog, int(config["concept_count"]))

    concepts = sorted(catalog["concepts"], key=lambda item: item["concept_id"])
    domain_members: dict[str, list[dict[str, Any]]] = {}
    for concept in concepts:
        domain_members.setdefault(concept["domain"], []).append(concept)
    rng = random.Random(int(config["seed"]))
    episodes = []
    for concept in concepts:
        candidates = [item["canonical_name"] for item in domain_members[concept["domain"]]]
        rng.shuffle(candidates)
        episodes.append(
            {
                "episode_id": f"pilot_v1_{concept['concept_id']}",
                "concept_id": concept["concept_id"],
                "canonical_name": concept["canonical_name"],
                "definition": concept["definition"],
                "domain": concept["domain"],
                "candidates": candidates,
                "correct_index": candidates.index(concept["canonical_name"]),
                "source_id": concept["source_id"],
                "source_version": concept["source_version"],
                "asset_scope": "pilot_only",
                "formal_eligible": False,
                "human_audited": False,
                "prompt_template_group": "pilot_v1",
            }
        )

    pairs = []
    for domain in sorted(domain_members):
        members = sorted(domain_members[domain], key=lambda item: item["concept_id"])
        for left_index, right_index in ((0, 1), (2, 3), (4, 5)):
            left = members[left_index]
            right = members[right_index]
            for target, counterfactual in ((left, right), (right, left)):
                pairs.append(
                    {
                        "pair_id": (
                            f"pilot_pair_{target['concept_id']}"
                            f"__{counterfactual['concept_id']}"
                        ),
                        "target_concept_id": target["concept_id"],
                        "counterfactual_concept_id": counterfactual["concept_id"],
                        "domain": domain,
                        "asset_scope": "pilot_only",
                        "formal_eligible": False,
                        "pairing_rule": "within-domain disjoint directed pair",
                    }
                )
    if len(pairs) != int(config["matched_pair_count"]):
        raise ValueError("matched pair count does not match frozen config")

    output_root = require_below(project / config["output_root"], project)
    concepts_path = output_root / "concepts.jsonl"
    episodes_path = output_root / "episodes.jsonl"
    pairs_path = output_root / "matched_pairs.jsonl"
    write_jsonl(concepts_path, concepts)
    write_jsonl(episodes_path, episodes)
    write_jsonl(pairs_path, pairs)

    exclusion = {
        "schema_version": 1,
        "asset_scope": "pilot_only",
        "formal_experiment_stages": ["H2", "H3", "H4", "H5"],
        "forbidden_artifact_roots": [
            "data/pilot",
            "runs/preflight",
            "logs/preflight",
            "cache/preflight",
            "checkpoints/preflight",
        ],
        "forbidden_config_files": [
            "configs/pilot_dataset_v1.json",
            "configs/preflight_p1.json",
            "configs/preflight_p2.json",
            "configs/preflight_p3.json",
            "configs/readout_audit_v1.json",
            "configs/preflight_p1_readout_v2.json",
            "configs/preflight_p2_readout_v2.json",
            "configs/preflight_p3_readout_v2.json",
            "configs/readout_audit_v2.json",
            "configs/preflight_p1_readout_v3.json",
            "configs/preflight_p2_readout_v3.json",
            "configs/preflight_p3_readout_v3.json",
        ],
        "forbidden_run_stages": ["P1", "P2", "P3"],
        "excluded_concept_ids": [item["concept_id"] for item in concepts],
        "excluded_episode_ids": [item["episode_id"] for item in episodes],
        "excluded_pair_ids": [item["pair_id"] for item in pairs],
        "excluded_prompt_template_groups": ["pilot_v1"],
        "excluded_seeds": [91001, 91021, 92022, 93023, 94024],
        "required_formal_start": (
            "Fresh Board initialization, adapters, couplings, caches and "
            "checkpoints; no P1-P3 artifact may be loaded."
        ),
        "reason": "P1-P3 engineering preflight assets must never enter formal experiments.",
    }
    exclusion_path = require_below(project / config["formal_exclusion_path"], project)
    write_json(exclusion_path, exclusion)

    outputs = {}
    for path in (concepts_path, episodes_path, pairs_path, exclusion_path):
        outputs[str(path.relative_to(project))] = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "schema_version": 1,
        "asset_scope": "pilot_only",
        "scientific_claim_authorized": False,
        "human_audited": False,
        "config": str(config_path.relative_to(project)),
        "config_sha256": sha256_file(config_path),
        "source_catalog": str(catalog_path.relative_to(project)),
        "source_catalog_sha256": sha256_file(catalog_path),
        "source_documents": config["source_documents"],
        "selection_rule": "32 predeclared concepts, four domains of eight; project paraphrases with answer names removed",
        "split": "pilot_only; no train/validation/test reuse in H2-H5",
        "concept_count": len(concepts),
        "episode_count": len(episodes),
        "matched_pair_count": len(pairs),
        "candidate_count": int(config["candidate_count"]),
        "seed": int(config["seed"]),
        "outputs": outputs,
        "external_quarantine_opened": False,
    }
    manifest_path = output_root / "manifest.json"
    write_json(manifest_path, manifest)
    return {**manifest, "manifest_path": str(manifest_path.relative_to(project))}


def entropy(probabilities: np.ndarray) -> float:
    values = np.asarray(probabilities, dtype=np.float64)
    positive = values[values > 0]
    return float(-(positive * np.log2(positive)).sum())


def normalize_posterior(weights: np.ndarray) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("posterior has no finite positive mass")
    return values / total


def expected_binary_information_gain(
    posterior: np.ndarray, predicted_success: np.ndarray
) -> float:
    posterior = normalize_posterior(posterior)
    predicted = np.asarray(predicted_success, dtype=bool)
    probability_success = float(posterior[predicted].sum())
    before = entropy(posterior)
    after = 0.0
    for outcome, probability in (
        (True, probability_success),
        (False, 1.0 - probability_success),
    ):
        if probability <= 0:
            continue
        conditioned = posterior * (predicted == outcome)
        conditioned = normalize_posterior(conditioned)
        after += probability * entropy(conditioned)
    return before - after


def choose_aid_query(
    posterior: np.ndarray,
    candidate_predictions: np.ndarray,
    unused_queries: list[int],
) -> int:
    scores = []
    for query in unused_queries:
        score = expected_binary_information_gain(
            posterior, candidate_predictions[:, query]
        )
        scores.append((score, -query, query))
    return max(scores)[2]


def update_binary_posterior(
    posterior: np.ndarray,
    predicted_success: np.ndarray,
    observed_success: bool,
) -> np.ndarray:
    likelihood = (
        np.asarray(predicted_success, dtype=bool) == bool(observed_success)
    ).astype(np.float64)
    return normalize_posterior(np.asarray(posterior) * likelihood)


def mapping_accuracy(mapping: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.asarray(mapping) == np.asarray(truth)))


def directional_log_odds(
    target_log_probability: float, counterfactual_log_probability: float
) -> float:
    return float(target_log_probability - counterfactual_log_probability)


def assert_formal_config_clean(value: Any) -> None:
    serialized = json.dumps(value, sort_keys=True).casefold()
    forbidden = (
        "data/pilot",
        "runs/preflight",
        "pilot_only",
        "pilot_v1",
        "91001",
        "91021",
        "92022",
        "93023",
    )
    found = [token for token in forbidden if token in serialized]
    if found:
        raise ValueError(f"formal config references pilot assets: {found}")


def stable_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def cosine_soft_assignment(
    vector: np.ndarray,
    prototypes: np.ndarray,
    temperature: float,
    top_s: int,
    board_nodes: int,
) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    vector = np.asarray(vector, dtype=np.float64)
    prototypes = np.asarray(prototypes, dtype=np.float64)
    vector_norm = max(float(np.linalg.norm(vector)), 1e-12)
    prototype_norms = np.maximum(np.linalg.norm(prototypes, axis=1), 1e-12)
    logits = (prototypes @ vector) / (prototype_norms * vector_norm * temperature)
    logits -= float(logits.max())
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()
    selected = np.argsort(probabilities)[-top_s:]
    message = np.zeros(board_nodes, dtype=np.float32)
    message[selected] = probabilities[selected].astype(np.float32)
    message /= message.sum()
    return message


def decode_board_message(
    message: np.ndarray, receiver_directions: np.ndarray
) -> np.ndarray:
    message = np.asarray(message, dtype=np.float32)
    directions = np.asarray(receiver_directions, dtype=np.float32)
    if message.shape[0] < directions.shape[0]:
        raise ValueError("board message has fewer nodes than receiver prototypes")
    return (message[: directions.shape[0], None] * directions).sum(axis=0)


def random_norm_matched(
    reference: np.ndarray, seed: int
) -> np.ndarray:
    reference = np.asarray(reference, dtype=np.float32)
    generator = np.random.default_rng(seed)
    random_vector = generator.standard_normal(reference.shape).astype(np.float32)
    random_norm = float(np.linalg.norm(random_vector))
    reference_norm = float(np.linalg.norm(reference))
    if random_norm == 0:
        raise ValueError("random direction has zero norm")
    return random_vector * (reference_norm / random_norm)


def chance_accuracy(candidate_count: int) -> float:
    if candidate_count <= 0:
        raise ValueError("candidate_count must be positive")
    return 1.0 / candidate_count


def normalized_auc(budgets: list[int], values: list[float]) -> float:
    if len(budgets) != len(values) or len(budgets) < 2:
        raise ValueError("budgets and values must have equal length >= 2")
    width = budgets[-1] - budgets[0]
    if width <= 0:
        raise ValueError("budget range must be positive")
    area = float(np.trapezoid(np.asarray(values), np.asarray(budgets)))
    return area / width


def finite_float(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
