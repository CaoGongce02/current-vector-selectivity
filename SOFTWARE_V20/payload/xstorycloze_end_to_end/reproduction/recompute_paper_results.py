#!/usr/bin/env python3
"""Recompute XStoryCloze primary and reviewer-facing secondary results.

The script starts from the 2,304 released receiver rows. It makes no model,
GPU, or network calls. All post-outcome secondary analyses are labeled as
such in the generated metadata.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


ARMS = ("exact_zero", "generic_only", "current", "matched_donor")
COHORTS = ("HET-3", "Qwen-aligned")
SEED = 2026080303
RESAMPLES = 10_000


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("empty mean")
    return sum(values) / len(values)


def quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def shared_draws(n: int) -> list[tuple[int, ...]]:
    rng = random.Random(SEED)
    return [tuple(rng.randrange(n) for _ in range(n)) for _ in range(RESAMPLES)]


def family_inference(
    vectors: Mapping[str, Sequence[float]], draws: Sequence[Sequence[int]]
) -> dict[str, object]:
    observed = {name: mean(values) for name, values in vectors.items()}
    boot = {
        name: [mean(values[index] for index in draw) for draw in draws]
        for name, values in vectors.items()
    }
    se = {name: statistics.stdev(values) for name, values in boot.items()}
    deviations = []
    for draw_index in range(len(draws)):
        deviations.append(
            max(
                abs(boot[name][draw_index] - observed[name]) / se[name]
                for name in vectors
                if se[name] > 0
            )
        )
    critical = quantile(deviations, 0.95)
    contrasts = {}
    for name in vectors:
        contrasts[name] = {
            "mean": observed[name],
            "bootstrap_standard_error": se[name],
            "simultaneous_ci95": [
                observed[name] - critical * se[name],
                observed[name] + critical * se[name],
            ],
            "n_stories": len(vectors[name]),
        }
    return {"critical_value": critical, "contrasts": contrasts}


def rank(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    output = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2
        for position in range(start, end):
            output[order[position]] = average_rank
        start = end
    return output


def correlation(left: Sequence[float], right: Sequence[float]) -> float:
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    denominator = math.sqrt(
        sum((x - left_mean) ** 2 for x in left)
        * sum((y - right_mean) ** 2 for y in right)
    )
    return numerator / denominator if denominator else float("nan")


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def classify(mean_value: float, ci: Sequence[float], threshold: float) -> str:
    low, high = ci
    if low > 0 and mean_value >= threshold:
        return "POSITIVE"
    if high <= 0:
        return "NEGATIVE"
    if low >= -threshold and high <= threshold:
        return "PRACTICALLY_NULL"
    return "INCONCLUSIVE"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--donor-quality", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = load_jsonl(args.rows)
    if len(rows) != 2304:
        raise SystemExit(f"expected 2304 rows, found {len(rows)}")
    stories = sorted({str(row["story_id"]) for row in rows})
    if len(stories) != 96:
        raise SystemExit("expected 96 unique stories")
    story_index = {story: index for index, story in enumerate(stories)}

    grid = set()
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if set(row["arms"]) != set(ARMS):
            raise SystemExit("arm schema mismatch")
        key = (
            str(row["story_id"]),
            str(row["cohort"]),
            str(row["directed_path"]),
            str(row["presentation_swap_id"]),
        )
        if key in grid:
            raise SystemExit("duplicate story/cohort/path/swap row")
        grid.add(key)
        grouped[key[:3]].append(row)
    if len(grouped) != 96 * 12 or any(len(values) != 2 for values in grouped.values()):
        raise SystemExit("story/path aggregation grid mismatch")

    path_cells: dict[tuple[str, str, str], dict[str, float]] = {}
    path_meta: dict[tuple[str, str, str], tuple[str, str]] = {}
    raw_differences = []
    for key, values in grouped.items():
        arm_margin = {
            arm: mean(float(row["arms"][arm]["gold_candidate_margin"]) for row in values)
            for arm in ARMS
        }
        arm_accuracy = {
            f"acc_{arm}": mean(float(bool(row["arms"][arm]["correct"])) for row in values)
            for arm in ARMS
        }
        path_cells[key] = {**arm_margin, **arm_accuracy}
        path_meta[key] = (str(values[0]["sender_model"]), str(values[0]["receiver_model"]))
        raw_differences.extend(
            float(row["arms"]["current"]["gold_candidate_margin"])
            - float(row["arms"]["matched_donor"]["gold_candidate_margin"])
            for row in values
        )

    cohort_story: dict[tuple[str, str], dict[str, float]] = {}
    for story in stories:
        for cohort in COHORTS:
            selected = [value for (s, c, _), value in path_cells.items() if s == story and c == cohort]
            if len(selected) != 6:
                raise SystemExit("each story/cohort must contain six directed paths")
            cohort_story[(story, cohort)] = {
                key: mean(row[key] for row in selected) for key in selected[0]
            }

    def vector(cohort: str, expression) -> list[float]:
        return [expression(cohort_story[(story, cohort)]) for story in stories]

    primary_vectors = {
        "HET_current_minus_matched_donor": vector(
            "HET-3", lambda row: row["current"] - row["matched_donor"]
        ),
        "Qwen_current_minus_matched_donor": vector(
            "Qwen-aligned", lambda row: row["current"] - row["matched_donor"]
        ),
    }
    primary_vectors["HET_minus_Qwen_interaction"] = [
        left - right
        for left, right in zip(
            primary_vectors["HET_current_minus_matched_donor"],
            primary_vectors["Qwen_current_minus_matched_donor"],
        )
    ]
    draws = shared_draws(len(stories))
    primary = family_inference(primary_vectors, draws)

    secondary_vectors = {}
    for cohort in COHORTS:
        short = "HET" if cohort == "HET-3" else "Qwen"
        secondary_vectors[f"{short}_current_minus_zero"] = vector(
            cohort, lambda row: row["current"] - row["exact_zero"]
        )
        secondary_vectors[f"{short}_donor_minus_zero"] = vector(
            cohort, lambda row: row["matched_donor"] - row["exact_zero"]
        )
        secondary_vectors[f"{short}_current_minus_generic"] = vector(
            cohort, lambda row: row["current"] - row["generic_only"]
        )
        secondary_vectors[f"{short}_current_minus_matched_donor"] = vector(
            cohort, lambda row: row["current"] - row["matched_donor"]
        )
    secondary = family_inference(secondary_vectors, draws)

    absolute_vectors = {
        f"{('HET' if cohort == 'HET-3' else 'Qwen')}_{arm}": vector(
            cohort, lambda row, selected_arm=arm: row[selected_arm]
        )
        for cohort in COHORTS
        for arm in ARMS
    }
    absolute = family_inference(absolute_vectors, draws)

    accuracy_rows = []
    for cohort in COHORTS:
        for arm in ARMS:
            values = vector(cohort, lambda row, selected_arm=arm: row[f"acc_{selected_arm}"])
            accuracy_rows.append(
                {"cohort": cohort, "arm": arm, "accuracy": mean(values), "n_stories": 96}
            )

    threshold_rows = []
    for threshold in (0.05, 0.10, 0.15):
        for name, result in primary["contrasts"].items():
            threshold_rows.append(
                {
                    "threshold": threshold,
                    "contrast": name,
                    "classification": classify(
                        float(result["mean"]), result["simultaneous_ci95"], threshold
                    ),
                }
            )

    leave_rows = []
    for cohort in COHORTS:
        cohort_keys = [key for key in path_cells if key[1] == cohort]
        senders = sorted({path_meta[key][0] for key in cohort_keys})
        receivers = sorted({path_meta[key][1] for key in cohort_keys})
        for kind, models, meta_index in (("sender", senders, 0), ("receiver", receivers, 1)):
            for model in models:
                story_values = []
                for story in stories:
                    selected = [
                        path_cells[key]["current"] - path_cells[key]["matched_donor"]
                        for key in cohort_keys
                        if key[0] == story and path_meta[key][meta_index] != model
                    ]
                    story_values.append(mean(selected))
                leave_rows.append(
                    {
                        "cohort": cohort,
                        "excluded_role": kind,
                        "excluded_model": model,
                        "mean_current_minus_donor": mean(story_values),
                        "n_stories": 96,
                    }
                )

    quality_rows = load_jsonl(args.donor_quality)
    quality = {str(row["target_story_id"]): float(row["absolute_similarity"]) for row in quality_rows}
    if set(quality) != set(stories):
        raise SystemExit("donor-quality target IDs do not match result stories")
    similarities = [quality[story] for story in stories]
    sorted_stories = sorted(stories, key=lambda story: (quality[story], story))
    quality_output = []
    for cohort in COHORTS:
        effects = {
            story: cohort_story[(story, cohort)]["current"]
            - cohort_story[(story, cohort)]["matched_donor"]
            for story in stories
        }
        values = [effects[story] for story in stories]
        quality_output.append(
            {
                "cohort": cohort,
                "subset": "all",
                "n": 96,
                "mean_similarity": mean(similarities),
                "mean_effect": mean(values),
                "pearson_r": correlation(similarities, values),
                "spearman_r": correlation(rank(similarities), rank(values)),
            }
        )
        for quartile in range(4):
            selected = sorted_stories[quartile * 24 : (quartile + 1) * 24]
            quality_output.append(
                {
                    "cohort": cohort,
                    "subset": f"cosine_q{quartile + 1}",
                    "n": 24,
                    "mean_similarity": mean(quality[story] for story in selected),
                    "mean_effect": mean(effects[story] for story in selected),
                    "pearson_r": "",
                    "spearman_r": "",
                }
            )

    def near_grid(value: float, spacing: float, tolerance: float = 1e-5) -> bool:
        return abs(value / spacing - round(value / spacing)) <= tolerance / spacing

    path_differences = [
        value["current"] - value["matched_donor"] for value in path_cells.values()
    ]
    grid_audit = {
        "status": "POST_OUTCOME_NUMERICAL_DIAGNOSTIC",
        "executed_inference_dtype": "torch.bfloat16",
        "logits_cast_after_forward": "float32",
        "raw_swap_level": {
            "n": len(raw_differences),
            "grid_spacing": 0.0625,
            "fraction_near_grid": mean(
                float(near_grid(value, 0.0625)) for value in raw_differences
            ),
        },
        "swap_averaged_story_path": {
            "n": len(path_differences),
            "grid_spacing": 0.03125,
            "fraction_near_grid": mean(
                float(near_grid(value, 0.03125)) for value in path_differences
            ),
        },
        "interpretation": "The audit reports numerical discretization; it does not replace a higher-precision rerun.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    primary_rows = [
        {
            "contrast": name,
            "mean": row["mean"],
            "ci_low": row["simultaneous_ci95"][0],
            "ci_high": row["simultaneous_ci95"][1],
            "bootstrap_se": row["bootstrap_standard_error"],
            "n_stories": row["n_stories"],
        }
        for name, row in primary["contrasts"].items()
    ]
    secondary_rows = [
        {
            "contrast": name,
            "mean": row["mean"],
            "ci_low": row["simultaneous_ci95"][0],
            "ci_high": row["simultaneous_ci95"][1],
            "bootstrap_se": row["bootstrap_standard_error"],
            "n_stories": row["n_stories"],
            "analysis_status": "POST_OUTCOME_SECONDARY",
        }
        for name, row in secondary["contrasts"].items()
    ]
    absolute_rows = [
        {
            "cohort_arm": name,
            "mean_margin": row["mean"],
            "ci_low": row["simultaneous_ci95"][0],
            "ci_high": row["simultaneous_ci95"][1],
            "n_stories": row["n_stories"],
            "analysis_status": "POST_OUTCOME_SECONDARY",
        }
        for name, row in absolute["contrasts"].items()
    ]
    write_csv(
        args.output_dir / "primary_table.csv",
        ("contrast", "mean", "ci_low", "ci_high", "bootstrap_se", "n_stories"),
        primary_rows,
    )
    write_csv(
        args.output_dir / "secondary_contrasts.csv",
        (
            "contrast",
            "mean",
            "ci_low",
            "ci_high",
            "bootstrap_se",
            "n_stories",
            "analysis_status",
        ),
        secondary_rows,
    )
    write_csv(
        args.output_dir / "absolute_margin_table.csv",
        ("cohort_arm", "mean_margin", "ci_low", "ci_high", "n_stories", "analysis_status"),
        absolute_rows,
    )
    write_csv(args.output_dir / "accuracy_table.csv", ("cohort", "arm", "accuracy", "n_stories"), accuracy_rows)
    write_csv(
        args.output_dir / "threshold_sensitivity.csv",
        ("threshold", "contrast", "classification"),
        threshold_rows,
    )
    write_csv(
        args.output_dir / "leave_one_model.csv",
        ("cohort", "excluded_role", "excluded_model", "mean_current_minus_donor", "n_stories"),
        leave_rows,
    )
    write_csv(
        args.output_dir / "donor_quality_sensitivity.csv",
        ("cohort", "subset", "n", "mean_similarity", "mean_effect", "pearson_r", "spearman_r"),
        quality_output,
    )
    (args.output_dir / "bf16_grid_audit.json").write_text(
        json.dumps(grid_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "schema": "xsc96_v7_reanalysis_v1",
        "primary_status": "PRESPECIFIED_BEFORE_REPORTED_EXECUTION",
        "secondary_status": "POST_OUTCOME_SECONDARY",
        "stories": 96,
        "rows": 2304,
        "seed": SEED,
        "resamples": RESAMPLES,
        "primary": primary,
        "secondary": secondary,
        "absolute_margins": absolute,
        "bf16_grid_audit": grid_audit,
    }
    (args.output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", "primary": primary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
