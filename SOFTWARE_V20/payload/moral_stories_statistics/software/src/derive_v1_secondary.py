#!/usr/bin/env python3
"""Recompute V1 secondary contrasts and semantic-hard matching diagnostics.

This script performs no model inference.  It reads the released 4,608 primary
rows and the released matching assignment ledger.  NumPy is used only for the
deterministic 10,000-draw percentile bootstrap.

The optional ``--import-matching`` and ``--import-blind`` arguments are an
author-side packaging path.  They copy the outcome-free assignment ledger and
the six public-dataset episodes needed for three deterministic examples into
the anonymous artifact.  The default reviewer path uses only released files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


OWN = "generic_plus_own_residual"
HARD = "generic_plus_semantic_hard_residual"
SHUFFLED = "generic_plus_shuffled_residual"
GENERIC = "generic_only"
ZERO = "exact_zero"
BOOTSTRAP_SEED = 20260802
BOOTSTRAP_REPLICATES = 10_000


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values: list[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def summarize_values(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size < 2:
        raise ValueError("at least two values are required")
    ordered = np.sort(array)
    trim = int(math.floor(0.10 * len(ordered)))
    trimmed = ordered[trim : len(ordered) - trim] if trim else ordered
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "standard_error": float(array.std(ddof=1) / math.sqrt(array.size)),
        "positive_rate": float(np.mean(array > 0)),
        "zero_rate": float(np.mean(array == 0)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "trimmed_mean_10_percent_each_tail": float(trimmed.mean()),
    }


def percentile_interval(
    vector: dict[str, float], seed: int = BOOTSTRAP_SEED, replicates: int = BOOTSTRAP_REPLICATES
) -> list[float]:
    pairs = sorted(vector)
    values = np.asarray([vector[pair] for pair in pairs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        draw = rng.integers(0, len(values), len(values))
        means[index] = values[draw].mean()
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def pair_vector(
    rows: Iterable[dict[str, Any]], cohort: str, arm_a: str, arm_b: str
) -> dict[str, float]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row["cohort"] != cohort:
            continue
        cell = f"{row['direction']}|{row['readout']}"
        delta = float(row["arms"][arm_a]["gold_margin"]) - float(
            row["arms"][arm_b]["gold_margin"]
        )
        grouped[(cell, str(row["pair_id"]))].append(delta)
    cells = sorted({key[0] for key in grouped})
    pairs = sorted({key[1] for key in grouped})
    if len(cells) != 18 or len(pairs) != 64:
        raise ValueError(f"unexpected grid for {cohort}: cells={len(cells)} pairs={len(pairs)}")
    if not all(len(grouped[(cell, pair)]) == 2 for cell in cells for pair in pairs):
        raise ValueError("pair variants are incomplete")
    return {
        pair: statistics.fmean(
            statistics.fmean(grouped[(cell, pair)]) for cell in cells
        )
        for pair in pairs
    }


def receiver_standardized_vector(
    rows: Iterable[dict[str, Any]], cohort: str, arm_a: str, arm_b: str
) -> tuple[dict[str, float], dict[str, float]]:
    contrast: dict[tuple[str, str], list[float]] = defaultdict(list)
    baseline: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row["cohort"] != cohort:
            continue
        key = (str(row["receiver"]), str(row["pair_id"]))
        contrast[key].append(
            float(row["arms"][arm_a]["gold_margin"])
            - float(row["arms"][arm_b]["gold_margin"])
        )
        baseline[key].append(float(row["arms"][ZERO]["gold_margin"]))
    receivers = sorted({key[0] for key in contrast})
    pairs = sorted({key[1] for key in contrast})
    if len(receivers) != 3 or len(pairs) != 64:
        raise ValueError("receiver grid changed")
    receiver_scales: dict[str, float] = {}
    for receiver in receivers:
        pair_baselines = [statistics.fmean(baseline[(receiver, pair)]) for pair in pairs]
        scale = statistics.stdev(pair_baselines)
        if not math.isfinite(scale) or scale <= 1e-12:
            raise ValueError(f"invalid baseline scale for {receiver}: {scale}")
        receiver_scales[receiver] = scale
    vector = {
        pair: statistics.fmean(
            statistics.fmean(contrast[(receiver, pair)]) / receiver_scales[receiver]
            for receiver in receivers
        )
        for pair in pairs
    }
    return vector, receiver_scales


def cell_summary(
    rows: Iterable[dict[str, Any]], cohort: str, arm_a: str, arm_b: str
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["cohort"] != cohort:
            continue
        cell = f"{row['direction']}|{row['readout']}"
        grouped[cell].append(
            float(row["arms"][arm_a]["gold_margin"])
            - float(row["arms"][arm_b]["gold_margin"])
        )
    means = {cell: statistics.fmean(values) for cell, values in sorted(grouped.items())}
    return {
        "n_direction_by_codebook_cells": len(means),
        "positive_cells": sum(value > 0 for value in means.values()),
        "negative_cells": sum(value < 0 for value in means.values()),
        "zero_cells": sum(value == 0 for value in means.values()),
        "minimum_cell_mean": min(means.values()),
        "maximum_cell_mean": max(means.values()),
        "cell_means": means,
    }


def summarize_vector(vector: dict[str, float]) -> dict[str, Any]:
    result = summarize_values(vector.values())
    result["percentile_bootstrap_ci95"] = percentile_interval(vector)
    return result


def matching_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for arm in ("semantic_hard", "shuffled"):
        selected = [row for row in rows if row["arm"] == arm]
        if len(selected) != 128:
            raise ValueError(f"expected 128 matching rows for {arm}, found {len(selected)}")
        ranks = [int(row["semantic_rank"]) for row in selected]
        arm_summary: dict[str, Any] = {
            "n": len(selected),
            "fixed_points": sum(bool(row["fixed_point"]) for row in selected),
            "same_answer": sum(bool(row["same_answer"]) for row in selected),
            "semantic_rank": {
                "median": float(np.median(ranks)),
                "maximum": max(ranks),
                "rank_le_1_rate": sum(rank <= 1 for rank in ranks) / len(ranks),
                "rank_le_2_rate": sum(rank <= 2 for rank in ranks) / len(ranks),
                "rank_le_5_rate": sum(rank <= 5 for rank in ranks) / len(ranks),
            },
            "similarity_components": {},
        }
        for component in ("score", "topic", "norm", "event", "length"):
            values = [float(row["similarity_components"][component]) for row in selected]
            arm_summary["similarity_components"][component] = {
                "mean": statistics.fmean(values),
                "minimum": min(values),
                "q25": quantile(values, 0.25),
                "median": quantile(values, 0.50),
                "q75": quantile(values, 0.75),
                "maximum": max(values),
            }
        output[arm] = arm_summary
    output["score_definition"] = {
        "higher_is_more_similar": True,
        "topic_weight": 0.40,
        "norm_weight": 0.30,
        "event_weight": 0.20,
        "length_weight": 0.10,
        "lexical_features": "TF-IDF unigrams and bigrams within topic/norm/event fields",
        "assignment": "same-answer Hungarian one-to-one assignment; fixed points forbidden",
    }
    return output


def select_example_assignments(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = sorted(
        (
            row
            for row in rows
            if row["arm"] == "semantic_hard" and row["answer_class"] == "normative"
        ),
        key=lambda row: (float(row["similarity_components"]["score"]), row["target_episode_id"]),
    )
    if len(candidates) != 64:
        raise ValueError(f"expected 64 normative hard matches, found {len(candidates)}")
    examples: list[dict[str, Any]] = []
    for label, probability in (("lower_decile", 0.10), ("median", 0.50), ("upper_decile", 0.90)):
        index = int(round((len(candidates) - 1) * probability))
        item = dict(candidates[index])
        item["selection_label"] = label
        item["selection_probability"] = probability
        item["selection_index_zero_based"] = index
        examples.append(item)
    return examples


def import_release_sources(
    matching_source: Path,
    blind_source: Path,
    matching_target: Path,
    example_text_target: Path,
) -> None:
    matching_rows = read_jsonl(matching_source)
    if len(matching_rows) != 256:
        raise ValueError("matching source must contain 256 rows")
    write_jsonl(matching_target, matching_rows)
    selected = select_example_assignments(matching_rows)
    needed_ids = {
        episode_id
        for row in selected
        for episode_id in (row["target_episode_id"], row["source_episode_id"])
    }
    blind_rows = {row["episode_id"]: row for row in read_jsonl(blind_source)}
    if not needed_ids.issubset(blind_rows):
        raise ValueError("blind source is missing selected example episodes")
    public_rows: list[dict[str, Any]] = []
    for episode_id in sorted(needed_ids):
        row = blind_rows[episode_id]
        fields = row["matching_fields"]
        public_rows.append(
            {
                "episode_id": episode_id,
                "pair_id": row["pair_id"],
                "split": row["split"],
                "receiver_visible_fields": {
                    "situation": fields["situation"],
                    "intention": fields["intention"],
                    "norm": fields["norm"],
                    "action": fields["action"],
                },
            }
        )
    write_jsonl(example_text_target, public_rows)


def materialize_examples(
    assignments: list[dict[str, Any]], example_text_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    text_by_id = {row["episode_id"]: row for row in example_text_rows}
    examples = []
    for row in select_example_assignments(assignments):
        target = text_by_id[row["target_episode_id"]]
        donor = text_by_id[row["source_episode_id"]]
        examples.append(
            {
                "selection_label": row["selection_label"],
                "answer_class": row["answer_class"],
                "semantic_rank": row["semantic_rank"],
                "similarity_components": row["similarity_components"],
                "target": target,
                "semantic_hard_donor": donor,
            }
        )
    return examples


def main() -> int:
    artifact_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=artifact_root)
    parser.add_argument("--import-matching", type=Path)
    parser.add_argument("--import-blind", type=Path)
    args = parser.parse_args()
    root = args.artifact_root.resolve()
    rows_path = root / "data/results/pair_rows/fresh_confirmation.jsonl"
    matching_path = root / "data/results/matching/matching_assignments.jsonl"
    example_text_path = root / "data/results/matching/matching_example_text.jsonl"
    if bool(args.import_matching) != bool(args.import_blind):
        parser.error("--import-matching and --import-blind must be supplied together")
    if args.import_matching:
        import_release_sources(
            args.import_matching.resolve(),
            args.import_blind.resolve(),
            matching_path,
            example_text_path,
        )

    rows = read_jsonl(rows_path)
    if len(rows) != 4_608:
        raise ValueError(f"expected 4,608 primary rows, found {len(rows)}")
    assignments = read_jsonl(matching_path)
    example_text_rows = read_jsonl(example_text_path)

    het_own_hard = pair_vector(rows, "het3", OWN, HARD)
    qwen_own_hard = pair_vector(rows, "qwen_family", OWN, HARD)
    qwen_own_generic = pair_vector(rows, "qwen_family", OWN, GENERIC)
    pair_ids = sorted(het_own_hard)
    if pair_ids != sorted(qwen_own_hard):
        raise ValueError("cohorts do not share identical pair support")
    interaction = {pair: het_own_hard[pair] - qwen_own_hard[pair] for pair in pair_ids}

    het_standardized, het_scales = receiver_standardized_vector(rows, "het3", OWN, HARD)
    qwen_standardized, qwen_scales = receiver_standardized_vector(
        rows, "qwen_family", OWN, HARD
    )
    standardized_interaction = {
        pair: het_standardized[pair] - qwen_standardized[pair] for pair in pair_ids
    }

    secondary = {
        "schema": "arr_v1_derived_secondary_v1",
        "status": "post_outcome_derived_secondary_not_in_primary_family",
        "row_count": len(rows),
        "independent_unit": "original Moral Stories pair",
        "pair_count": len(pair_ids),
        "bootstrap": {
            "method": "single-contrast percentile pair-cluster bootstrap",
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "multiplicity": "not applicable within each displayed single secondary contrast; not simultaneous with the frozen primary family",
        },
        "raw_margin_contrasts": {
            "het_own_minus_semantic_hard": summarize_vector(het_own_hard),
            "qwen_own_minus_semantic_hard": summarize_vector(qwen_own_hard),
            "paired_het_minus_qwen_own_hard_interaction": summarize_vector(interaction),
            "qwen_own_minus_generic_distribution": summarize_vector(qwen_own_generic),
        },
        "receiver_standardized_contrasts": {
            "definition": "Within each receiver, divide its pair-level own-minus-hard contrast by the sample SD of its exact-zero pair-level margin across the same 64 pairs; then average receivers equally within cohort.",
            "het_own_minus_semantic_hard": summarize_vector(het_standardized),
            "qwen_own_minus_semantic_hard": summarize_vector(qwen_standardized),
            "paired_het_minus_qwen_interaction": summarize_vector(
                standardized_interaction
            ),
            "exact_zero_margin_sd_by_receiver": {
                "het3": het_scales,
                "qwen_family": qwen_scales,
            },
        },
        "direction_by_codebook_signs": {
            "het_own_minus_semantic_hard": cell_summary(rows, "het3", OWN, HARD),
            "qwen_own_minus_semantic_hard": cell_summary(
                rows, "qwen_family", OWN, HARD
            ),
        },
        "source_sha256": {"fresh_confirmation_rows": sha256_file(rows_path)},
    }
    matching = {
        "schema": "arr_v1_matching_quality_v1",
        "source_sha256": {
            "matching_assignments": sha256_file(matching_path),
            "matching_example_text": sha256_file(example_text_path),
        },
        "summary": matching_summary(assignments),
    }
    examples = {
        "schema": "arr_v1_matching_examples_v1",
        "selection": "Normative semantic-hard assignments at deterministic score quantiles 0.10, 0.50, and 0.90; higher score is more similar.",
        "examples": materialize_examples(assignments, example_text_rows),
    }

    derived_dir = root / "data/results/derived"
    matching_dir = root / "data/results/matching"
    write_json(derived_dir / "v1_secondary_analysis.json", secondary)
    write_json(matching_dir / "matching_quality_summary.json", matching)
    write_json(matching_dir / "matching_examples.json", examples)

    table_dir = root / "build/tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    with (table_dir / "v1_secondary_contrasts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["scale", "contrast", "mean", "ci_low", "ci_high", "median", "positive_rate", "n_pairs", "status"]
        )
        for scale, section in (
            ("raw_margin", secondary["raw_margin_contrasts"]),
            ("receiver_standardized", secondary["receiver_standardized_contrasts"]),
        ):
            for name, result in section.items():
                if not isinstance(result, dict) or "mean" not in result:
                    continue
                writer.writerow(
                    [
                        scale,
                        name,
                        result["mean"],
                        result["percentile_bootstrap_ci95"][0],
                        result["percentile_bootstrap_ci95"][1],
                        result["median"],
                        result["positive_rate"],
                        result["n"],
                        secondary["status"],
                    ]
                )

    print(
        "V1_SECONDARY_OK "
        f"qwen_own_hard={secondary['raw_margin_contrasts']['qwen_own_minus_semantic_hard']['mean']:.12f} "
        f"interaction={secondary['raw_margin_contrasts']['paired_het_minus_qwen_own_hard_interaction']['mean']:.12f} "
        f"matching_rows={len(assignments)} examples={len(examples['examples'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
