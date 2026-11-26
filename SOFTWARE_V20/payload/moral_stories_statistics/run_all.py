#!/usr/bin/env python3
"""Reconstruct the released Moral Stories statistics without model inference."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ROWS = ROOT / "data/results/pair_rows/fresh_confirmation.jsonl"
SUMMARY = ROOT / "data/results/aggregates/fresh_confirmation_summary.json"
CONFIG = ROOT / "software/configs/statistics.json"
ASSIGNMENTS = ROOT / "data/results/matching/matching_assignments.jsonl"
EXPECTED_SECONDARY = ROOT / "data/results/derived/v1_secondary_analysis.json"
FULL_CELLS = ROOT / "data/results/full_cells/fresh_confirmation_full_cells.json"
BUILD = ROOT / "build"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(actual: float, expected: float, label: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=BUILD,
                        help='Write regenerated files here; verification uses a temporary directory.')
    args = parser.parse_args()
    build = args.output_dir
    canonical = load_module("canonical_statistics", ROOT / "software/src/canonical_statistics.py")
    secondary = load_module("derive_secondary", ROOT / "software/src/derive_v1_secondary.py")
    rows = canonical.read_jsonl(ROWS)
    config = canonical.read_json(CONFIG)["fresh_confirmation"]
    expected_primary = canonical.read_json(SUMMARY)["primary_simultaneous"]
    if len(rows) != 4_608:
        raise AssertionError(f"expected 4,608 rows, found {len(rows)}")

    vectors = {
        definition["summary_key"]: canonical.pair_vector(
            rows, definition["cohort"], definition["arm_a"], definition["arm_b"]
        )
        for definition in config["primary_contrasts"]
    }
    primary = canonical.simultaneous(
        vectors, int(config["bootstrap_seed"]), int(config["bootstrap_replicates"])
    )
    canonical.verify(primary, expected_primary, 1e-12)

    own = secondary.OWN
    hard = secondary.HARD
    generic = secondary.GENERIC
    het = secondary.pair_vector(rows, "het3", own, hard)
    qwen = secondary.pair_vector(rows, "qwen_family", own, hard)
    qwen_generic = secondary.pair_vector(rows, "qwen_family", own, generic)
    interaction = {pair: het[pair] - qwen[pair] for pair in sorted(het)}
    expected_secondary = json.loads(EXPECTED_SECONDARY.read_text(encoding="utf-8"))
    reconstructed = {
        "het_own_minus_semantic_hard": secondary.summarize_vector(het),
        "qwen_own_minus_semantic_hard": secondary.summarize_vector(qwen),
        "paired_het_minus_qwen_own_hard_interaction": secondary.summarize_vector(interaction),
        "qwen_own_minus_generic_distribution": secondary.summarize_vector(qwen_generic),
    }
    for name, values in reconstructed.items():
        expected = expected_secondary["raw_margin_contrasts"][name]
        for field in ("mean", "median", "standard_error", "positive_rate", "minimum", "maximum"):
            close(float(values[field]), float(expected[field]), f"{name}.{field}")
        for index in (0, 1):
            close(
                float(values["percentile_bootstrap_ci95"][index]),
                float(expected["percentile_bootstrap_ci95"][index]),
                f"{name}.ci[{index}]",
            )

    assignments = secondary.read_jsonl(ASSIGNMENTS)
    matching = secondary.matching_summary(assignments)
    if len(assignments) != 256:
        raise AssertionError(f"expected 256 matching rows, found {len(assignments)}")
    if matching["semantic_hard"]["fixed_points"] != 0:
        raise AssertionError("semantic-hard assignment contains a fixed point")
    if matching["semantic_hard"]["same_answer"] != 128:
        raise AssertionError("semantic-hard assignment changed answer class")

    full_cells = json.loads(FULL_CELLS.read_text(encoding="utf-8"))
    if len(full_cells) != 144:
        raise AssertionError(f"expected 144 full cells, found {len(full_cells)}")

    synthetic = {
        name: {f"pair_{index:02d}": float(index + offset) for index in range(64)}
        for offset, name in enumerate(canonical.PRIMARY_NAMES)
    }
    synthetic_a = canonical.simultaneous(synthetic, 731, 500)
    synthetic_b = canonical.simultaneous(synthetic, 731, 500)
    if synthetic_a != synthetic_b:
        raise AssertionError("deterministic synthetic bootstrap test failed")

    build.mkdir(parents=True, exist_ok=True)
    output = {
        "status": "PASS",
        "scope": "released-row statistical reconstruction; no model inference",
        "rows": len(rows),
        "pairs": primary["pair_count"],
        "primary_contrasts": primary,
        "secondary_raw_margin_contrasts": reconstructed,
        "matching_rows": len(assignments),
        "full_cells": len(full_cells),
        "synthetic_test": "PASS",
        "numpy": np.__version__,
        "python": sys.version.split()[0],
    }
    (build / "reproduction_summary.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (build / "primary_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["contrast", "mean", "ci_low", "ci_high", "pairs"])
        for name in canonical.PRIMARY_NAMES:
            item = primary["contrasts"][name]
            writer.writerow([name, item["mean"], *item["simultaneous_ci95"], primary["pair_count"]])
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "software/src/donor_overlap_sensitivity_v7.py"),
            "--pair-rows",
            str(ROWS),
            "--assignments",
            str(ASSIGNMENTS),
            "--output-dir",
            str(build / "v7_sensitivity"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    overlap = json.loads((build / "v7_sensitivity/donor_overlap_summary.json").read_text(encoding="utf-8"))
    if overlap["arms"][0]["n_connected_components"] != 18:
        raise AssertionError("nearest-donor overlap graph drift")
    if overlap["arms"][1]["n_connected_components"] != 1:
        raise AssertionError("shuffled-donor overlap graph drift")
    print("MORAL_STATISTICS_OK rows=4608 pairs=64 primary=4 secondary=4 full_cells=144 donor_overlap=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
