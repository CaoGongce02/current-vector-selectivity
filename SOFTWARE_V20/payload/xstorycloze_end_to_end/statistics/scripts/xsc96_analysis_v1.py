#!/usr/bin/env python3
"""Frozen story-cluster analysis for XStoryCloze-English 96-target campaign.

The command-line entry point verifies the coordinator release, final contract,
and frozen source package before opening any outcome manifest or row file.
Pure functions support synthetic known-answer tests only before handoff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_ROOT = ROOT.parent
RELEASE_AUTHORITY_SHA256 = "34f13656190e8db0f8352ee16723d2100d61722d018407b767794bf9f8801799"
RELEASE_COORDINATOR = "ANONYMOUS_COORDINATOR"
ROW_SCHEMA = "iicp_xsc96_receiver_result_row_v1"
ARMS = ("exact_zero", "generic_only", "current", "matched_donor")
PRIMARY_ARM, DONOR_ARM = "current", "matched_donor"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl_new(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def require_below(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"path escapes declared root: {resolved}") from exc
    return resolved


def mean(values: Sequence[float]) -> float:
    require(bool(values), "empty values")
    return sum(values) / len(values)


def sample_sd(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def quantile(values: Sequence[float], probability: float) -> float:
    require(bool(values), "empty quantile")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def shared_story_draws(story_count: int, draws: int, seed: int) -> list[tuple[int, ...]]:
    rng = random.Random(seed)
    return [tuple(rng.randrange(story_count) for _ in range(story_count)) for _ in range(draws)]


def standardized_effect(values: Sequence[float]) -> tuple[float | None, str]:
    sd = sample_sd(values)
    return (None, "undefined_zero_story_sd") if sd == 0.0 else (mean(values) / sd, "mean_divided_by_sample_story_sd")


def simultaneous_family(vectors: Mapping[str, Mapping[str, float]], story_ids: Sequence[str], draws: Sequence[Sequence[int]]) -> dict[str, Any]:
    observed: dict[str, float] = {}
    bootstrap: dict[str, list[float]] = {}
    standard_errors: dict[str, float] = {}
    for name, vector in vectors.items():
        require(set(vector) == set(story_ids), f"story pairing mismatch for {name}")
        values = [float(vector[story]) for story in story_ids]
        observed[name] = mean(values)
        bootstrap[name] = [sum(values[index] for index in draw) / len(values) for draw in draws]
        standard_errors[name] = sample_sd(bootstrap[name])
    max_statistics = [
        max(
            [abs(bootstrap[name][draw_index] - observed[name]) / standard_errors[name] for name in vectors if standard_errors[name] > 0.0],
            default=0.0,
        )
        for draw_index in range(len(draws))
    ]
    critical = quantile(max_statistics, 0.95)
    contrasts: dict[str, Any] = {}
    for name, vector in vectors.items():
        values = [float(vector[story]) for story in story_ids]
        effect, effect_status = standardized_effect(values)
        lo, hi = observed[name] - critical * standard_errors[name], observed[name] + critical * standard_errors[name]
        contrasts[name] = {
            "mean": observed[name],
            "bootstrap_standard_error": standard_errors[name],
            "simultaneous_ci95": [lo, hi],
            "direction_of_point_estimate": "positive" if observed[name] > 0 else "negative" if observed[name] < 0 else "zero",
            "direction_of_interval": "positive" if lo > 0 else "negative" if hi < 0 else "crosses_zero",
            "standardized_effect": effect,
            "standardized_effect_status": effect_status,
            "story_positive_rate": sum(value > 0.0 for value in values) / len(values),
            "story_zero_rate": sum(value == 0.0 for value in values) / len(values),
            "n_stories": len(story_ids),
        }
    return {
        "method": "shared_story_cluster_studentized_max_absolute_deviation",
        "family_size": len(vectors),
        "confidence_level": 0.95,
        "critical_value": critical,
        "story_count": len(story_ids),
        "story_id_sha256": canonical_sha256(list(story_ids)),
        "contrasts": contrasts,
    }


def descriptive_summary(vector: Mapping[str, float], story_ids: Sequence[str], draws: Sequence[Sequence[int]]) -> dict[str, Any]:
    require(set(vector) == set(story_ids), "descriptive story pairing mismatch")
    values = [float(vector[story]) for story in story_ids]
    boot = [sum(values[index] for index in draw) / len(values) for draw in draws]
    effect, status = standardized_effect(values)
    return {
        "mean": mean(values),
        "descriptive_percentile_ci95": [quantile(boot, 0.025), quantile(boot, 0.975)],
        "sample_story_sd": sample_sd(values),
        "standardized_effect": effect,
        "standardized_effect_status": status,
        "n_stories": len(story_ids),
        "multiplicity_status": "secondary_descriptive_unadjusted",
    }


def validate_release_before_outcome(release: Mapping[str, Any]) -> None:
    require(release.get("schema") == "iicp_xsc96_role_c_outcome_handoff_release_v1", "release schema mismatch")
    require(release.get("status") == "XSC96_ROLE_C_OUTCOME_HANDOFF_RELEASE", "outcome handoff is not released")
    require(release.get("release_coordinator") == RELEASE_COORDINATOR, "release coordinator mismatch")
    require(release.get("release_authority_sha256") == RELEASE_AUTHORITY_SHA256, "release authority mismatch")
    for key in ("final_scientific_contract_sha256", "analysis_source_manifest_sha256", "outcome_manifest_sha256"):
        require(is_sha256(release.get(key)), f"release {key} invalid")
    require(bool(release.get("run_id")) and bool(release.get("outcome_root_path")) and bool(release.get("outcome_manifest_path")), "release path/run ID missing")


def validate_final_contract(contract: Mapping[str, Any], release: Mapping[str, Any]) -> dict[str, Any]:
    require(contract.get("status") == "COORDINATOR_FROZEN_FINAL_SCIENTIFIC_CONTRACT", "final scientific contract not frozen")
    require(contract.get("release_authority_sha256") == RELEASE_AUTHORITY_SHA256, "final contract authority mismatch")
    require(int(contract.get("target_story_count")) == 96, "final contract target count mismatch")
    require(contract.get("arms") == list(ARMS), "final contract arm mismatch")
    cohorts = contract.get("cohorts")
    paths = contract.get("directed_paths")
    swaps, repetitions = contract.get("presentation_swap_ids"), contract.get("readout_repetition_ids")
    require(isinstance(cohorts, list) and len(cohorts) == 2, "final contract cohort roster invalid")
    names = [str(item.get("name")) for item in cohorts]
    require(names == ["HET-3", "Qwen-aligned"], "final contract cohort names/order invalid")
    require(isinstance(paths, list) and len(paths) == 12, "final contract directed path count invalid")
    require(isinstance(swaps, list) and len(swaps) >= 2 and isinstance(repetitions, list) and len(repetitions) >= 1, "swap/readout roster invalid")
    path_map: dict[tuple[str, str], tuple[str, str]] = {}
    for path in paths:
        key = (str(path.get("cohort")), str(path.get("path")))
        require(key[0] in names and key[1], "final path invalid")
        require(key not in path_map, "duplicate final path")
        path_map[key] = (str(path.get("sender_model")), str(path.get("receiver_model")))
    require(sum(key[0] == "HET-3" for key in path_map) == 6 and sum(key[0] == "Qwen-aligned" for key in path_map) == 6, "path count by cohort invalid")
    gate = contract.get("gate_contract")
    require(isinstance(gate, Mapping) and all(key in gate for key in ("cohort_min_margin", "interaction_min_absolute_margin", "threshold_neighborhood")), "final gate missing")
    require(float(gate["cohort_min_margin"]) > 0.0 and float(gate["interaction_min_absolute_margin"]) > 0.0, "final gate numeric invalid")
    require(isinstance(gate["threshold_neighborhood"], list) and len(gate["threshold_neighborhood"]) >= 3, "final threshold neighborhood invalid")
    return {"cohorts": names, "path_map": path_map, "swaps": [str(value) for value in swaps], "repetitions": [str(value) for value in repetitions], "gate": dict(gate)}


def validate_rows(rows: Sequence[Mapping[str, Any]], final: Mapping[str, Any]) -> dict[str, Any]:
    path_map = final["path_map"]
    cohorts, swaps, repetitions = final["cohorts"], final["swaps"], final["repetitions"]
    expected = 96 * len(path_map) * len(swaps) * len(repetitions)
    require(len(rows) == expected, f"row count {len(rows)} != {expected}")
    grid: set[tuple[str, str, str, str, str]] = set()
    stories: set[str] = set()
    run_ids, label_hashes, evaluators = set(), set(), set()
    guardrail_failures: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        require(row.get("schema") == ROW_SCHEMA, f"row {index} schema mismatch")
        story, cohort, path = str(row.get("story_id")), str(row.get("cohort")), str(row.get("directed_path"))
        swap, repetition = str(row.get("presentation_swap_id")), str(row.get("readout_repetition_id"))
        require(story and cohort in cohorts and (cohort, path) in path_map, f"row {index} story/cohort/path mismatch")
        require(path_map[(cohort, path)] == (str(row.get("sender_model")), str(row.get("receiver_model"))), f"row {index} sender/receiver mismatch")
        require(swap in swaps and repetition in repetitions, f"row {index} swap/readout mismatch")
        key = (story, cohort, path, swap, repetition)
        require(key not in grid, f"duplicate atomic row {key}")
        grid.add(key); stories.add(story)
        run_ids.add(str(row.get("run_id", ""))); label_hashes.add(str(row.get("official_label_sha256", ""))); evaluators.add(str(row.get("official_evaluator_id", "")))
        require(is_sha256(row.get("official_label_sha256")) and is_sha256(row.get("candidate_order_sha256")), f"row {index} label/candidate hash invalid")
        require(bool(row.get("official_evaluator_id")), f"row {index} evaluator missing")
        require(isinstance(row.get("answer_position_randomized"), bool) and row["answer_position_randomized"], f"row {index} answer position randomization missing")
        arms = row.get("arms")
        require(isinstance(arms, Mapping) and set(arms) == set(ARMS), f"row {index} arm set mismatch")
        target_norm = float(row.get("target_norm"))
        require(math.isfinite(target_norm) and target_norm > 0.0, f"row {index} target norm invalid")
        prompts, hooks = set(), set()
        for arm_name in ARMS:
            arm = arms[arm_name]
            require(isinstance(arm, Mapping), f"row {index} {arm_name} invalid")
            for field in ("gold_candidate_margin", "raw_norm", "rescale_factor", "final_norm"):
                require(math.isfinite(float(arm.get(field))), f"row {index} {arm_name} {field} nonfinite")
            require(isinstance(arm.get("correct"), bool) and isinstance(arm.get("decided"), bool), f"row {index} {arm_name} booleans invalid")
            require(not arm["correct"] or arm["decided"], f"row {index} undecided arm marked correct")
            require(isinstance(arm.get("hook_fire_count"), int) and arm["hook_fire_count"] >= 0, f"row {index} hook invalid")
            require(is_sha256(arm.get("prompt_token_sha256")), f"row {index} prompt hash invalid")
            prompts.add(arm["prompt_token_sha256"]); hooks.add(arm["hook_fire_count"])
            tolerance = max(2e-4, 2e-7 * target_norm)
            if arm_name == "exact_zero":
                if abs(float(arm["final_norm"])) > tolerance:
                    guardrail_failures.append({"row_key": list(key), "check": "zero_final_norm"})
            else:
                if abs(float(arm["final_norm"]) - target_norm) > tolerance:
                    guardrail_failures.append({"row_key": list(key), "check": f"{arm_name}_final_norm_matches_target"})
                if abs(float(arm["raw_norm"]) * float(arm["rescale_factor"]) - float(arm["final_norm"])) > tolerance:
                    guardrail_failures.append({"row_key": list(key), "check": f"{arm_name}_rescale_identity"})
        if len(prompts) != 1:
            guardrail_failures.append({"row_key": list(key), "check": "prompt_hash_mismatch"})
        if len(hooks) != 1 or next(iter(hooks)) <= 0:
            guardrail_failures.append({"row_key": list(key), "check": "hook_count_mismatch_or_zero"})
    require(len(stories) == 96, "unique story count mismatch")
    require(len(run_ids) == len(label_hashes) == len(evaluators) == 1 and "" not in run_ids, "run/label/evaluator inconsistency")
    return {"story_ids": sorted(stories), "run_id": next(iter(run_ids)), "official_label_sha256": next(iter(label_hashes)), "official_evaluator_id": next(iter(evaluators)), "expected_rows": expected, "observed_rows": len(rows), "guardrail_failures": guardrail_failures}


def validate_assignment(rows: Sequence[Mapping[str, Any]], story_ids: Sequence[str]) -> dict[str, Any]:
    require(len(rows) == len(story_ids), "assignment row count mismatch")
    targets, donors = set(), set()
    for row in rows:
        target, donor = str(row.get("target_story_id")), str(row.get("donor_story_id"))
        require(target in story_ids and donor and target != donor, "target/donor disjointness failure")
        require(target not in targets and donor not in donors, "assignment target or donor reuse")
        targets.add(target); donors.add(donor)
    require(targets == set(story_ids), "assignment target coverage mismatch")
    return {"target_count": len(targets), "unique_donor_count": len(donors), "target_donor_disjoint": True, "donor_reuse": False, "dependency_assumption": "all repeated measurements are nested within story; donor uniqueness is verified but does not create independent within-story observations"}


def build_story_vectors(rows: Sequence[Mapping[str, Any]], final: Mapping[str, Any], story_ids: Sequence[str]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    cell_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["story_id"]), str(row["cohort"]), str(row["directed_path"]))].append(row)
        cell_rows[(str(row["cohort"]), str(row["directed_path"]))].append(row)
    effects: dict[str, dict[str, list[float]]] = {cohort: defaultdict(list) for cohort in final["cohorts"]}
    for (story, cohort, _path), values in grouped.items():
        expected_nested = len(final["swaps"]) * len(final["repetitions"])
        require(len(values) == expected_nested, "path story nested repetition mismatch")
        effects[cohort][story].append(mean([float(row["arms"][PRIMARY_ARM]["gold_candidate_margin"]) - float(row["arms"][DONOR_ARM]["gold_candidate_margin"]) for row in values]))
    cohort_vectors = {cohort: {story: mean(effects[cohort][story]) for story in story_ids} for cohort in final["cohorts"]}
    require(all(len(effects[cohort][story]) == 6 for cohort in final["cohorts"] for story in story_ids), "directions must be nested, not independent")
    primary = {
        "HET_current_minus_matched_donor": cohort_vectors["HET-3"],
        "Qwen_current_minus_matched_donor": cohort_vectors["Qwen-aligned"],
        "HET_minus_Qwen_interaction": {story: cohort_vectors["HET-3"][story] - cohort_vectors["Qwen-aligned"][story] for story in story_ids},
    }
    cell_vectors: dict[str, dict[str, float]] = {}
    forest_rows: list[dict[str, Any]] = []
    for (cohort, path), values in sorted(cell_rows.items()):
        by_story: dict[str, list[float]] = defaultdict(list)
        for row in values:
            by_story[str(row["story_id"])].append(float(row["arms"][PRIMARY_ARM]["gold_candidate_margin"]) - float(row["arms"][DONOR_ARM]["gold_candidate_margin"]))
        key = f"{cohort}|{path}"
        cell_vectors[key] = {story: mean(by_story[story]) for story in story_ids}
    return primary, cell_vectors, forest_rows, cohort_vectors


def behavior_vectors(rows: Sequence[Mapping[str, Any]], story_ids: Sequence[str]) -> dict[str, dict[str, float]]:
    by_story: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_story[str(row["story_id"])].append(row)
    def vector(function: Callable[[Mapping[str, Any]], float]) -> dict[str, float]:
        return {story: mean([function(row) for row in by_story[story]]) for story in story_ids}
    vectors: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        vectors[f"{arm}_accuracy"] = vector(lambda row, arm=arm: float(bool(row["arms"][arm]["correct"])))
        vectors[f"{arm}_coverage"] = vector(lambda row, arm=arm: float(bool(row["arms"][arm]["decided"])))
    vectors["paired_accuracy_difference"] = {story: vectors["current_accuracy"][story] - vectors["matched_donor_accuracy"][story] for story in story_ids}
    vectors["current_correct_donor_incorrect"] = vector(lambda row: float(row["arms"]["current"]["correct"] and not row["arms"]["matched_donor"]["correct"]))
    vectors["donor_correct_current_incorrect"] = vector(lambda row: float(row["arms"]["matched_donor"]["correct"] and not row["arms"]["current"]["correct"]))
    return vectors


def behavior_by_cohort(rows: Sequence[Mapping[str, Any]], story_ids: Sequence[str], cohort: str, draws: Sequence[Sequence[int]]) -> dict[str, Any]:
    vectors = behavior_vectors([row for row in rows if row["cohort"] == cohort], story_ids)
    return {name: descriptive_summary(value, story_ids, draws) for name, value in vectors.items()}


def classification(primary: Mapping[str, Any], gate: Mapping[str, Any]) -> dict[str, Any]:
    threshold = float(gate["cohort_min_margin"])
    interaction_threshold = float(gate["interaction_min_absolute_margin"])
    def cohort_status(name: str) -> str:
        row = primary[name]
        if row["simultaneous_ci95"][0] > 0.0 and row["mean"] >= threshold:
            return "positive_success"
        if row["simultaneous_ci95"][1] <= 0.0:
            return "negative_failure"
        if row["simultaneous_ci95"][0] > 0.0:
            return "positive_but_subthreshold"
        return "inconclusive"
    h, q, interaction = cohort_status("HET_current_minus_matched_donor"), cohort_status("Qwen_current_minus_matched_donor"), primary["HET_minus_Qwen_interaction"]
    hetero = abs(interaction["mean"]) >= interaction_threshold and interaction["direction_of_interval"] != "crosses_zero"
    if hetero:
        branch = "interaction_only_or_heterogeneous"
    elif h == q == "positive_success":
        branch = "both_cohorts_positive"
    elif h == "positive_success" and q != "positive_success":
        branch = "HET_only"
    elif q == "positive_success" and h != "positive_success":
        branch = "Qwen_only"
    elif h == q == "negative_failure":
        branch = "neither"
    else:
        branch = "inconclusive"
    consequences = {
        "both_cohorts_positive": "controlled selectivity supported on both frozen systems; scope remains this task/interface/roster",
        "HET_only": "support is limited to HET-3; no Qwen-aligned transfer claim",
        "Qwen_only": "support is limited to Qwen-aligned; no HET-3 transfer claim",
        "neither": "no positive selectivity claim from this comparison; negative evidence remains visible",
        "interaction_only_or_heterogeneous": "heterogeneity is the supported rung; do not state homogeneous cross-system transfer",
        "inconclusive": "no directional confirmation; report continuous estimates and uncertainty without null-equivalence language",
    }
    return {"branch": branch, "cohort_status": {"HET-3": h, "Qwen-aligned": q}, "interaction_detected_at_practical_floor": hetero, "interaction_direction": interaction["direction_of_interval"], "evidence_rung_and_scope": consequences[branch]}


def analyze_rows(rows: Sequence[Mapping[str, Any]], final: Mapping[str, Any], assignment_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pairing = validate_rows(rows, final)
    story_ids = pairing["story_ids"]
    assignment = validate_assignment(assignment_rows, story_ids)
    draws = shared_story_draws(len(story_ids), 10000, 2026080303)
    primary_vectors, cell_vectors, _unused, _cohort_vectors = build_story_vectors(rows, final, story_ids)
    primary_family = simultaneous_family(primary_vectors, story_ids, draws)
    cell_family = simultaneous_family(cell_vectors, story_ids, draws)
    forest_rows: list[dict[str, Any]] = []
    for key, effect in cell_family["contrasts"].items():
        cohort, path = key.split("|", 1)
        sender, receiver = final["path_map"][(cohort, path)]
        vectors = behavior_vectors([row for row in rows if row["cohort"] == cohort and row["directed_path"] == path], story_ids)
        forest_rows.append({
            "schema": "iicp_xsc96_forest_row_v1", "cohort": cohort, "path": path, "sender_model": sender, "receiver_model": receiver, "effect": effect,
            "absolute_accuracy": {arm: mean(list(vectors[f"{arm}_accuracy"].values())) for arm in ARMS},
            "paired_accuracy_difference": mean(list(vectors["paired_accuracy_difference"].values())),
            "prediction_flips": {"current_correct_donor_incorrect": mean(list(vectors["current_correct_donor_incorrect"].values())), "donor_correct_current_incorrect": mean(list(vectors["donor_correct_current_incorrect"].values()))},
            "coverage": {arm: mean(list(vectors[f"{arm}_coverage"].values())) for arm in ARMS},
        })
    behavior = {cohort: behavior_by_cohort(rows, story_ids, cohort, draws) for cohort in final["cohorts"]}
    robustness: list[dict[str, Any]] = []
    for cohort in final["cohorts"]:
        paths = [path for (cohort_key, path) in final["path_map"] if cohort_key == cohort]
        models = sorted({model for path in paths for model in final["path_map"][(cohort, path)]})
        for kind, omitted in [("receiver", model) for model in models] + [("path", path) for path in paths] + [("model", model) for model in models]:
            selected = []
            for path in paths:
                sender, receiver = final["path_map"][(cohort, path)]
                keep = (kind == "receiver" and receiver != omitted) or (kind == "path" and path != omitted) or (kind == "model" and sender != omitted and receiver != omitted)
                if keep:
                    selected.append(cell_vectors[f"{cohort}|{path}"])
            require(bool(selected), "robustness exclusion removed all paths")
            vector = {story: mean([item[story] for item in selected]) for story in story_ids}
            robustness.append({"cohort": cohort, "type": f"leave_one_{kind}_out", "omitted": omitted, "summary": descriptive_summary(vector, story_ids, draws)})
    summary = {
        "schema": "iicp_xsc96_role_c_analysis_summary_v1",
        "status": "COMPLETE" if not pairing["guardrail_failures"] else "INVALID_GUARDRAIL_FAILURE",
        "run_id": pairing["run_id"],
        "release_authority_sha256": RELEASE_AUTHORITY_SHA256,
        "pairing": pairing,
        "assignment_dependency_proof": assignment,
        "statistics": {"draws": 10000, "seed": 2026080303, "independent_unit": "unique_story_id", "within_story_repetitions": "aggregated before inference"},
        "primary_family": primary_family,
        "cell_family": cell_family,
        "behavior": behavior,
        "robustness": robustness,
        "decision": classification(primary_family["contrasts"], final["gate"]),
        "terminal_promotion_eligible": not pairing["guardrail_failures"],
    }
    per_story_primary = [{"schema": "iicp_xsc96_story_primary_row_v1", "story_id": story, **{name: vector[story] for name, vector in primary_vectors.items()}} for story in story_ids]
    per_story_cells = [{"schema": "iicp_xsc96_story_cell_row_v1", "story_id": story, "cell": key, "current_minus_matched_donor": vector[story]} for key, vector in sorted(cell_vectors.items()) for story in story_ids]
    return {"summary": summary, "forest_rows": forest_rows, "per_story_primary": per_story_primary, "per_story_cells": per_story_cells}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcome-release", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    release = load_json(args.outcome_release)
    validate_release_before_outcome(release)
    source_manifest = ROOT / "package_source_manifest_v1_2.json"
    require(source_manifest.is_file() and sha256_file(source_manifest) == release["analysis_source_manifest_sha256"], "frozen source package mismatch")
    outcome_root = Path(str(release["outcome_root_path"]))
    final_contract_path = require_below(Path(str(release["final_scientific_contract_path"])), CAMPAIGN_ROOT)
    require(sha256_file(final_contract_path) == release["final_scientific_contract_sha256"], "final contract bytes mismatch")
    final = validate_final_contract(load_json(final_contract_path), release)
    outcome_manifest_path = require_below(Path(str(release["outcome_manifest_path"])), outcome_root)
    require(sha256_file(outcome_manifest_path) == release["outcome_manifest_sha256"], "outcome manifest bytes mismatch")
    manifest = load_json(outcome_manifest_path)
    require(manifest.get("status") == "COMPLETE" and manifest.get("run_id") == release["run_id"], "outcome manifest incomplete/run mismatch")
    rows_path = require_below(outcome_manifest_path.parent / str(manifest["rows_path"]), outcome_root)
    assignment_path = require_below(outcome_manifest_path.parent / str(manifest["donor_assignment_path"]), outcome_root)
    require(sha256_file(rows_path) == manifest["rows_sha256"] and sha256_file(assignment_path) == manifest["donor_assignment_sha256"], "outcome input hash mismatch")
    analysis = analyze_rows(load_jsonl(rows_path), final, load_jsonl(assignment_path))
    output_dir = require_below(args.output_dir, ROOT); output_dir.mkdir(parents=True, exist_ok=False)
    files = {"forest_source.jsonl": analysis["forest_rows"], "per_story_primary.jsonl": analysis["per_story_primary"], "per_story_cells.jsonl": analysis["per_story_cells"]}
    for name, values in files.items(): write_jsonl_new(output_dir / name, values)
    analysis["summary"]["source_files"] = {name: {"sha256": sha256_file(output_dir / name), "row_count": len(values)} for name, values in files.items()}
    write_json_new(output_dir / "summary.json", analysis["summary"])
    write_json_new(output_dir / "analysis_result_manifest.json", {"schema": "iicp_xsc96_role_c_result_manifest_v1", "status": analysis["summary"]["status"], "run_id": release["run_id"], "files": {path.name: sha256_file(path) for path in output_dir.iterdir() if path.is_file()}})
    print(json.dumps({"status": analysis["summary"]["status"], "output_dir": str(output_dir)}, sort_keys=True))
    return 0 if analysis["summary"]["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
