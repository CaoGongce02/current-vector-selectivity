#!/usr/bin/env python3
"""Reproduce the V7 presentation-stratified secondary analysis and flip counts.

This script performs no model inference. It operates only on the released
XStoryCloze receiver rows and writes reviewer-facing CSV/JSON outputs.
"""
from __future__ import annotations

import csv
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "data" / "results" / "confirmation_rows_public.jsonl"
OUT = ROOT / "expected_output_v7"
SEED = 2026080303
DRAWS = 10_000


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def story_swap_effects(rows: list[dict]) -> dict[tuple[str, str, str], float]:
    cells: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        effect = (
            float(row["arms"]["current"]["gold_candidate_margin"])
            - float(row["arms"]["matched_donor"]["gold_candidate_margin"])
        )
        key = (str(row["story_id"]), str(row["cohort"]), str(row["presentation_swap_id"]))
        cells[key].append(effect)
    if any(len(values) != 6 for values in cells.values()):
        raise RuntimeError("expected six directed paths per story/cohort/presentation")
    return {key: float(np.mean(values)) for key, values in cells.items()}


def matrix_from_rows(rows: list[dict]) -> tuple[list[str], np.ndarray, list[str]]:
    effects = story_swap_effects(rows)
    stories = sorted({story for story, _, _ in effects})
    cohorts = ("HET-3", "Qwen-aligned")
    names: list[str] = []
    columns: list[np.ndarray] = []
    for cohort in cohorts:
        canonical = np.asarray([effects[(story, cohort, "canonical_ab")] for story in stories], dtype=float)
        swapped = np.asarray([effects[(story, cohort, "swapped_ba")] for story in stories], dtype=float)
        names.extend([f"{cohort} canonical", f"{cohort} swapped", f"{cohort} canonical - swapped"])
        columns.extend([canonical, swapped, canonical - swapped])
    return stories, np.column_stack(columns), names


def simultaneous_intervals(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(SEED)
    n = matrix.shape[0]
    observed = matrix.mean(axis=0)
    indices = rng.integers(0, n, size=(DRAWS, n))
    boot = matrix[indices].mean(axis=1)
    se = boot.std(axis=0, ddof=1)
    if np.any(se <= 0):
        raise RuntimeError("non-positive bootstrap standard error")
    critical = float(np.quantile(np.max(np.abs((boot - observed) / se), axis=1), 0.95))
    lower = observed - critical * se
    upper = observed + critical * se
    return observed, lower, upper, critical


def flip_counts(rows: list[dict]) -> list[dict[str, object]]:
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {
        "cells": 0,
        "current_only_correct": 0,
        "donor_only_correct": 0,
        "both_correct": 0,
        "both_wrong": 0,
    })
    for row in rows:
        key = (str(row["cohort"]), str(row["presentation_swap_id"]))
        current = bool(row["arms"]["current"]["correct"])
        donor = bool(row["arms"]["matched_donor"]["correct"])
        bucket = counts[key]
        bucket["cells"] += 1
        if current and not donor:
            bucket["current_only_correct"] += 1
        elif donor and not current:
            bucket["donor_only_correct"] += 1
        elif current and donor:
            bucket["both_correct"] += 1
        else:
            bucket["both_wrong"] += 1
    output = []
    for cohort in ("HET-3", "Qwen-aligned"):
        for presentation in ("canonical_ab", "swapped_ba"):
            output.append({"system": cohort, "presentation": presentation, **counts[(cohort, presentation)]})
        total = {name: 0 for name in next(iter(counts.values()))}
        for presentation in ("canonical_ab", "swapped_ba"):
            for name, value in counts[(cohort, presentation)].items():
                total[name] += value
        output.append({"system": cohort, "presentation": "all", **total})
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=ROWS)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    rows = load_rows(args.rows)
    stories, matrix, names = matrix_from_rows(rows)
    if len(rows) != 2304 or len(stories) != 96 or matrix.shape != (96, 6):
        raise RuntimeError(f"coverage drift: rows={len(rows)} stories={len(stories)} shape={matrix.shape}")
    observed, lower, upper, critical = simultaneous_intervals(matrix)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    contrast_rows = [
        {
            "contrast": name,
            "effect": f"{observed[index]:.9f}",
            "simultaneous_ci_low": f"{lower[index]:.9f}",
            "simultaneous_ci_high": f"{upper[index]:.9f}",
            "stories": len(stories),
            "draws": DRAWS,
            "seed": SEED,
        }
        for index, name in enumerate(names)
    ]
    with (output_dir / "presentation_order_contrasts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(contrast_rows[0]))
        writer.writeheader()
        writer.writerows(contrast_rows)
    flips = flip_counts(rows)
    with (output_dir / "prediction_flips.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flips[0]))
        writer.writeheader()
        writer.writerows(flips)
    summary = {
        "schema": "xsc96_v7_order_and_flips_secondary_v1",
        "status": "PASS",
        "analysis_status": "post-outcome secondary",
        "rows": len(rows),
        "stories": len(stories),
        "shared_draws": DRAWS,
        "seed": SEED,
        "simultaneous_family_size": len(names),
        "critical_value": critical,
        "contrasts": contrast_rows,
        "flips": flips,
    }
    (output_dir / "order_and_flips_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
