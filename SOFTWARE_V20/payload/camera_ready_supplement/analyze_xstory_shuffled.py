#!/usr/bin/env python3
"""Analyze the frozen XStoryCloze shuffled-donor add-on experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


COHORTS = ("HET-3", "Qwen-aligned")
EXPECTED_STORIES = 96
EXPECTED_ROWS = 2304
EXPECTED_WITHIN_STORY_ROWS = 12
EXPECTED_ASSIGNMENT_SHA = "678e78f3719dce3335a6382f6a37743c2e15d6629d4bc29538ffd941189fac53"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(row["story_id"]),
        str(row["cohort"]),
        str(row["directed_path"]),
        str(row["presentation_swap_id"]),
        str(row["readout_repetition_id"]),
    )


def validate_rows(rows: list[dict[str, Any]], label: str) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    require(len(rows) == EXPECTED_ROWS, f"{label}: row count {len(rows)} != {EXPECTED_ROWS}")
    indexed = {key(row): row for row in rows}
    require(len(indexed) == EXPECTED_ROWS, f"{label}: duplicate row keys")
    stories = {str(row["story_id"]) for row in rows}
    require(len(stories) == EXPECTED_STORIES, f"{label}: story count drift")
    require({str(row["cohort"]) for row in rows} == set(COHORTS), f"{label}: cohort drift")
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        counts[(str(row["story_id"]), str(row["cohort"]))] += 1
        require(set(row["arms"]) == {"exact_zero", "generic_only", "current", "matched_donor"}, f"{label}: arm set drift")
    require(all(value == EXPECTED_WITHIN_STORY_ROWS for value in counts.values()), f"{label}: unequal within-story rows")
    require(len(counts) == EXPECTED_STORIES * len(COHORTS), f"{label}: missing story/cohort cell")
    return indexed


def compare_reproduction(
    original: dict[tuple[str, str, str, str, str], dict[str, Any]],
    rerun: dict[tuple[str, str, str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    require(set(original) == set(rerun), "rerun row-key set differs from released rows")
    max_margin_abs_diff = 0.0
    max_norm_abs_diff = 0.0
    correctness_mismatches = 0
    token_hash_mismatches = 0
    identity_mismatches = 0
    for row_key in sorted(original):
        old = original[row_key]
        new = rerun[row_key]
        for field in (
            "story_id",
            "cohort",
            "sender_model",
            "receiver_model",
            "directed_path",
            "presentation_swap_id",
            "readout_repetition_id",
            "candidate_order_sha256",
            "official_label_sha256",
        ):
            if old[field] != new[field]:
                identity_mismatches += 1
        max_norm_abs_diff = max(max_norm_abs_diff, abs(float(old["target_norm"]) - float(new["target_norm"])))
        for arm in ("exact_zero", "generic_only", "current"):
            old_arm = old["arms"][arm]
            new_arm = new["arms"][arm]
            max_margin_abs_diff = max(
                max_margin_abs_diff,
                abs(float(old_arm["gold_candidate_margin"]) - float(new_arm["gold_candidate_margin"])),
            )
            if bool(old_arm["correct"]) != bool(new_arm["correct"]):
                correctness_mismatches += 1
            if old_arm["prompt_token_sha256"] != new_arm["prompt_token_sha256"]:
                token_hash_mismatches += 1
            if old_arm["candidate_token_sha256"] != new_arm["candidate_token_sha256"]:
                token_hash_mismatches += 1
    result = {
        "status": "PASS",
        "margin_tolerance": 1e-6,
        "target_norm_tolerance": 1e-6,
        "max_margin_absolute_difference": max_margin_abs_diff,
        "max_target_norm_absolute_difference": max_norm_abs_diff,
        "correctness_mismatches": correctness_mismatches,
        "token_hash_mismatches": token_hash_mismatches,
        "identity_mismatches": identity_mismatches,
    }
    if not (
        max_margin_abs_diff <= 1e-6
        and max_norm_abs_diff <= 1e-6
        and correctness_mismatches == 0
        and token_hash_mismatches == 0
        and identity_mismatches == 0
    ):
        result["status"] = "FAIL_BLOCK_SHUFFLED_OUTCOME"
        raise RuntimeError("non-donor rerun reproduction gate failed: " + json.dumps(result, sort_keys=True))
    return result


def story_table(
    original_rows: Iterable[dict[str, Any]], rerun_rows: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    old_cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    new_cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in original_rows:
        old_cells[(str(row["story_id"]), str(row["cohort"]))].append(row)
    for row in rerun_rows:
        new_cells[(str(row["story_id"]), str(row["cohort"]))].append(row)
    require(set(old_cells) == set(new_cells), "story/cohort cells differ across runs")
    records = []
    for story_id, cohort in sorted(old_cells):
        old = old_cells[(story_id, cohort)]
        new = new_cells[(story_id, cohort)]
        require(len(old) == len(new) == EXPECTED_WITHIN_STORY_ROWS, "story/cohort row count drift")

        def arm_mean(rows: list[dict[str, Any]], arm: str, field: str) -> float:
            return float(np.mean([float(row["arms"][arm][field]) for row in rows]))

        current_margin = arm_mean(new, "current", "gold_candidate_margin")
        shuffled_margin = arm_mean(new, "matched_donor", "gold_candidate_margin")
        matched_margin = arm_mean(old, "matched_donor", "gold_candidate_margin")
        current_accuracy = arm_mean(new, "current", "correct")
        shuffled_accuracy = arm_mean(new, "matched_donor", "correct")
        matched_accuracy = arm_mean(old, "matched_donor", "correct")
        records.append(
            {
                "story_id": story_id,
                "cohort": cohort,
                "current_margin": current_margin,
                "matched_margin": matched_margin,
                "shuffled_margin": shuffled_margin,
                "current_minus_shuffled_margin": current_margin - shuffled_margin,
                "matched_minus_shuffled_margin": matched_margin - shuffled_margin,
                "current_minus_matched_margin": current_margin - matched_margin,
                "current_accuracy": current_accuracy,
                "matched_accuracy": matched_accuracy,
                "shuffled_accuracy": shuffled_accuracy,
                "current_minus_shuffled_accuracy": current_accuracy - shuffled_accuracy,
                "matched_minus_shuffled_accuracy": matched_accuracy - shuffled_accuracy,
                "current_minus_matched_accuracy": current_accuracy - matched_accuracy,
            }
        )
    require(len(records) == EXPECTED_STORIES * len(COHORTS), "story table size drift")
    return records


def shared_max_t(
    margin_matrix: np.ndarray,
    accuracy_matrix: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    require(margin_matrix.shape == accuracy_matrix.shape == (EXPECTED_STORIES, 4), "contrast matrix shape drift")
    margin_point = margin_matrix.mean(axis=0)
    accuracy_point = accuracy_matrix.mean(axis=0)
    margin_se = margin_matrix.std(axis=0, ddof=1) / math.sqrt(EXPECTED_STORIES)
    accuracy_se = accuracy_matrix.std(axis=0, ddof=1) / math.sqrt(EXPECTED_STORIES)
    require(np.all(margin_se > 0) and np.all(accuracy_se > 0), "zero standard error blocks max-t")
    rng = np.random.default_rng(seed)
    margin_max = np.empty(replicates, dtype=np.float64)
    accuracy_max = np.empty(replicates, dtype=np.float64)
    chunk = 5000
    cursor = 0
    while cursor < replicates:
        size = min(chunk, replicates - cursor)
        draw = rng.integers(0, EXPECTED_STORIES, size=(size, EXPECTED_STORIES), endpoint=False)
        margin_means = margin_matrix[draw].mean(axis=1)
        accuracy_means = accuracy_matrix[draw].mean(axis=1)
        margin_max[cursor : cursor + size] = np.max(np.abs((margin_means - margin_point) / margin_se), axis=1)
        accuracy_max[cursor : cursor + size] = np.max(np.abs((accuracy_means - accuracy_point) / accuracy_se), axis=1)
        cursor += size

    def finish(point: np.ndarray, se: np.ndarray, maximum: np.ndarray) -> dict[str, Any]:
        critical = float(np.quantile(maximum, 0.95, method="linear"))
        return {
            "critical_value": critical,
            "point_estimates": point.tolist(),
            "standard_errors": se.tolist(),
            "simultaneous_ci95": [
                [float(value - critical * error), float(value + critical * error)]
                for value, error in zip(point, se, strict=True)
            ],
        }

    return finish(margin_point, margin_se, margin_max), finish(accuracy_point, accuracy_se, accuracy_max)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-rows", type=Path, required=True)
    parser.add_argument("--rerun-rows", type=Path, required=True)
    parser.add_argument("--rerun-manifest", type=Path, required=True)
    parser.add_argument("--controller-exit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=2026091702)
    args = parser.parse_args()

    require(not args.output_dir.exists(), "no-clobber output directory already exists")
    manifest = read_json(args.rerun_manifest)
    controller_exit = read_json(args.controller_exit)
    require(manifest.get("status") == "RESULTS_PENDING_INDEPENDENT_VERIFICATION", "rerun manifest status invalid")
    require(manifest.get("donor_assignment_sha256") == EXPECTED_ASSIGNMENT_SHA, "rerun assignment hash mismatch")
    require(int(manifest.get("rows", 0)) == EXPECTED_ROWS, "rerun manifest row count drift")
    require(
        controller_exit.get("model_run_exit") == 0 and controller_exit.get("independent_verifier_exit") == 0,
        "remote controller/verifier did not pass",
    )

    original_rows = read_jsonl(args.original_rows)
    rerun_rows = read_jsonl(args.rerun_rows)
    original = validate_rows(original_rows, "released")
    rerun = validate_rows(rerun_rows, "shuffled rerun")
    reproduction = compare_reproduction(original, rerun)
    records = story_table(original_rows, rerun_rows)

    by_story: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        by_story[record["story_id"]][record["cohort"]] = record
    story_ids = sorted(by_story)
    require(len(story_ids) == EXPECTED_STORIES, "paired story count drift")
    require(all(set(by_story[story_id]) == set(COHORTS) for story_id in story_ids), "unpaired cohort story")

    contrast_names = [
        "HET-3 current_minus_shuffled",
        "Qwen-aligned current_minus_shuffled",
        "HET-3 matched_minus_shuffled",
        "Qwen-aligned matched_minus_shuffled",
    ]
    margin_matrix = np.array(
        [
            [
                by_story[story_id]["HET-3"]["current_minus_shuffled_margin"],
                by_story[story_id]["Qwen-aligned"]["current_minus_shuffled_margin"],
                by_story[story_id]["HET-3"]["matched_minus_shuffled_margin"],
                by_story[story_id]["Qwen-aligned"]["matched_minus_shuffled_margin"],
            ]
            for story_id in story_ids
        ],
        dtype=np.float64,
    )
    accuracy_matrix = np.array(
        [
            [
                by_story[story_id]["HET-3"]["current_minus_shuffled_accuracy"],
                by_story[story_id]["Qwen-aligned"]["current_minus_shuffled_accuracy"],
                by_story[story_id]["HET-3"]["matched_minus_shuffled_accuracy"],
                by_story[story_id]["Qwen-aligned"]["matched_minus_shuffled_accuracy"],
            ]
            for story_id in story_ids
        ],
        dtype=np.float64,
    )
    margin, accuracy = shared_max_t(margin_matrix, accuracy_matrix, args.replicates, args.seed)

    def named(result: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "contrast": contrast_names[index],
                "estimate": result["point_estimates"][index],
                "standard_error": result["standard_errors"][index],
                "simultaneous_ci95": result["simultaneous_ci95"][index],
            }
            for index in range(4)
        ]

    original_current_minus_matched = {}
    for cohort in COHORTS:
        cohort_records = [record for record in records if record["cohort"] == cohort]
        original_current_minus_matched[cohort] = {
            "margin": float(np.mean([record["current_minus_matched_margin"] for record in cohort_records])),
            "accuracy": float(np.mean([record["current_minus_matched_accuracy"] for record in cohort_records])),
        }

    result = {
        "schema": "arr4041_xstory_shuffled_donor_analysis_v1",
        "status": "POST_SUBMISSION_REQUESTED_SENSITIVITY_COMPLETE",
        "estimand": "target_story_mean_within_story_equal_weight_over_six_paths_and_two_presentations",
        "contrast_order": contrast_names,
        "bootstrap": {
            "method": "shared_target_story_resampling_max_t_simultaneous_ci",
            "replicates": args.replicates,
            "seed": args.seed,
            "margin_family_critical_value": margin["critical_value"],
            "accuracy_family_critical_value": accuracy["critical_value"],
        },
        "reproduction_gate": reproduction,
        "margin_results": named(margin),
        "accuracy_results": named(accuracy),
        "original_current_minus_matched_descriptives": original_current_minus_matched,
        "input_sha256": {
            "original_rows": sha256(args.original_rows),
            "rerun_rows": sha256(args.rerun_rows),
            "rerun_manifest": sha256(args.rerun_manifest),
            "controller_exit": sha256(args.controller_exit),
        },
    }

    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "xstory_story_effects.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "xstory_shuffled_results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "XSTORY_SHUFFLED_ANALYSIS_OK "
        + " ".join(f"{item['contrast']}={item['estimate']:.6f}" for item in result["margin_results"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
