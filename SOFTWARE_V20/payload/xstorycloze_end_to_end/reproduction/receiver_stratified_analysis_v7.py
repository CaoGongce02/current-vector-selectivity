#!/usr/bin/env python3
"""Post-outcome receiver-stratified sensitivity for the released XSC96 rows.

The estimands and inferential family are frozen in V7_RESEARCH_CONTRACT.md.
This script performs no model inference and uses only the released result rows.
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


SEED = 2026080306
BOOTSTRAP_DRAWS = 10_000
SYSTEMS = ("HET-3", "Qwen-aligned")
RECEIVERS = {
    "HET-3": ("gemma_3_12b_it", "llama_3_2_3b_instruct", "qwen3_8b"),
    "Qwen-aligned": ("deepseek_r1_distill_qwen_7b", "qwen3_14b", "qwen3_8b"),
}


def mean(values):
    return sum(values) / len(values)


def se(values):
    return statistics.stdev(values) / math.sqrt(len(values))


def quantile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return ordered[lo]
    weight = position - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def trimmed_mean(values, proportion=0.10):
    ordered = sorted(values)
    trim = int(math.floor(len(ordered) * proportion))
    kept = ordered[trim : len(ordered) - trim]
    return mean(kept)


def load_story_receiver_effects(path):
    grouped = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            effect = (
                float(row["arms"]["current"]["gold_candidate_margin"])
                - float(row["arms"]["matched_donor"]["gold_candidate_margin"])
            )
            grouped[(row["story_id"], row["cohort"], row["receiver_model"])].append(effect)

    story_ids = sorted({key[0] for key in grouped})
    if len(story_ids) != 96:
        raise ValueError(f"expected 96 stories, found {len(story_ids)}")

    effects = {}
    for story_id in story_ids:
        for system in SYSTEMS:
            for receiver in RECEIVERS[system]:
                values = grouped[(story_id, system, receiver)]
                if len(values) != 4:
                    raise ValueError(
                        f"expected two senders x two presentations for {story_id}/{system}/{receiver}; "
                        f"found {len(values)}"
                    )
                effects[(story_id, system, receiver)] = mean(values)
    return story_ids, effects


def contrast_vectors(story_ids, effects):
    vectors = {}
    for system in SYSTEMS:
        for receiver in RECEIVERS[system]:
            key = f"{system}|{receiver}"
            vectors[key] = [effects[(story_id, system, receiver)] for story_id in story_ids]
    vectors["shared_qwen3_8b|HET-3_minus_Qwen-aligned"] = [
        effects[(story_id, "HET-3", "qwen3_8b")]
        - effects[(story_id, "Qwen-aligned", "qwen3_8b")]
        for story_id in story_ids
    ]
    return vectors


def simultaneous_intervals(vectors):
    names = list(vectors)
    n = len(next(iter(vectors.values())))
    observed = {name: mean(vectors[name]) for name in names}
    observed_se = {name: se(vectors[name]) for name in names}
    rng = random.Random(SEED)
    max_t = []
    for _ in range(BOOTSTRAP_DRAWS):
        indices = [rng.randrange(n) for _ in range(n)]
        draw_max = 0.0
        for name in names:
            sample = [vectors[name][index] for index in indices]
            sample_se = se(sample)
            if sample_se == 0.0:
                continue
            draw_max = max(draw_max, abs((mean(sample) - observed[name]) / sample_se))
        max_t.append(draw_max)
    critical = quantile(max_t, 0.95)
    rows = []
    for name in names:
        margin = critical * observed_se[name]
        rows.append(
            {
                "contrast": name,
                "mean": observed[name],
                "standard_error": observed_se[name],
                "simultaneous_ci_low": observed[name] - margin,
                "simultaneous_ci_high": observed[name] + margin,
                "n_story": n,
            }
        )
    return critical, rows


def system_robust_descriptives(story_ids, effects):
    rows = []
    for system in SYSTEMS:
        story_values = []
        for story_id in story_ids:
            story_values.append(mean([effects[(story_id, system, r)] for r in RECEIVERS[system]]))
        rows.append(
            {
                "system": system,
                "mean": mean(story_values),
                "median": statistics.median(story_values),
                "trimmed_mean_10pct": trimmed_mean(story_values, 0.10),
                "positive_story_fraction": sum(v > 0 for v in story_values) / len(story_values),
                "n_story": len(story_values),
            }
        )
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    story_ids, effects = load_story_receiver_effects(args.rows)
    vectors = contrast_vectors(story_ids, effects)
    critical, receiver_rows = simultaneous_intervals(vectors)
    robust_rows = system_robust_descriptives(story_ids, effects)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "receiver_stratified_simultaneous.csv", receiver_rows)
    write_csv(args.output_dir / "system_robust_descriptives.csv", robust_rows)
    summary = {
        "schema": "xsc96_receiver_stratified_sensitivity_v7",
        "status": "post_outcome_secondary",
        "seed": SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "independent_unit": "story",
        "n_story": len(story_ids),
        "family_size": len(receiver_rows),
        "studentized_max_abs_critical_value": critical,
        "receiver_contrasts": receiver_rows,
        "system_robust_descriptives": robust_rows,
    }
    (args.output_dir / "receiver_stratified_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
