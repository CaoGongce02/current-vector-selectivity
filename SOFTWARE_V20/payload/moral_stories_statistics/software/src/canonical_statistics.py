"""Canonical fresh-confirmation pair-cluster simultaneous inference.

This is a reviewer-facing extraction of the frozen aggregation algorithm. It
requires only Python and NumPy; it performs no model, GPU, or network calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PRIMARY_NAMES = (
    "HET_OWN_RESIDUAL_SELECTIVITY_VS_HARD",
    "HET_OWN_RESIDUAL_SELECTIVITY_VS_SHUFFLED",
    "QWEN_GENERIC_ONLY_CAUSAL_EFFECT",
    "QWEN_OWN_RESIDUAL_INCREMENT",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def pair_vector(
    rows: Iterable[dict[str, Any]], cohort: str, arm_a: str, arm_b: str
) -> dict[str, float]:
    by_cell_pair: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row["cohort"] != cohort:
            continue
        cell = f"{row['direction']}|{row['readout']}"
        delta = float(row["arms"][arm_a]["gold_margin"]) - float(
            row["arms"][arm_b]["gold_margin"]
        )
        by_cell_pair[(cell, str(row["pair_id"]))].append(delta)

    if not by_cell_pair or not all(len(values) == 2 for values in by_cell_pair.values()):
        raise ValueError("pair variants incomplete")
    cells = sorted({key[0] for key in by_cell_pair})
    pairs = sorted({key[1] for key in by_cell_pair})
    if len(cells) != 18 or len(pairs) != 64:
        raise ValueError("cell/pair dimensions changed")
    if not all((cell, pair) in by_cell_pair for cell in cells for pair in pairs):
        raise ValueError("cell/pair grid incomplete")
    return {
        pair: float(
            np.mean([np.mean(by_cell_pair[(cell, pair)]) for cell in cells])
        )
        for pair in pairs
    }


def simultaneous(
    vectors: dict[str, dict[str, float]], seed: int, replicates: int
) -> dict[str, Any]:
    names = list(vectors)
    pairs = sorted(next(iter(vectors.values())))
    if tuple(names) != PRIMARY_NAMES:
        raise ValueError("primary family changed")
    if not all(sorted(vectors[name]) == pairs for name in names):
        raise ValueError("pair support differs across contrasts")

    matrix = np.asarray(
        [[vectors[name][pair] for pair in pairs] for name in names], dtype=np.float64
    )
    observed = matrix.mean(axis=1)
    se = np.maximum(matrix.std(axis=1, ddof=1) / np.sqrt(len(pairs)), 1e-12)
    rng = np.random.default_rng(seed)
    maxima = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        draw = rng.integers(0, len(pairs), len(pairs))
        maxima[index] = np.max(
            np.abs((matrix[:, draw].mean(axis=1) - observed) / se)
        )
    critical = float(np.quantile(maxima, 0.95, method="higher"))
    contrasts = {
        name: {
            "mean": float(observed[index]),
            "standard_error": float(se[index]),
            "simultaneous_ci95": [
                float(observed[index] - critical * se[index]),
                float(observed[index] + critical * se[index]),
            ],
            "pair_positive_rate": float(np.mean(matrix[index] > 0)),
            "pair_zero_rate": float(np.mean(matrix[index] == 0)),
        }
        for index, name in enumerate(names)
    }
    return {
        "method": "studentized_max_absolute_deviation_shared_draw_pair_cluster_bootstrap",
        "contrast_count": len(names),
        "pair_count": len(pairs),
        "resamples": replicates,
        "seed": seed,
        "critical_value": critical,
        "pair_id_sha256": canonical_sha256(pairs),
        "contrasts": contrasts,
    }


def assert_close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(
            f"{label}: actual={actual!r} expected={expected!r} tolerance={tolerance}"
        )


def verify(result: dict[str, Any], expected: dict[str, Any], tolerance: float) -> None:
    assert result["seed"] == expected["seed"]
    assert result["resamples"] == expected["resamples"]
    assert result["pair_id_sha256"] == expected["pair_id_sha256"]
    assert_close(
        result["critical_value"], expected["critical_value"], tolerance, "critical"
    )
    for name in PRIMARY_NAMES:
        actual = result["contrasts"][name]
        frozen = expected["contrasts"][name]
        for field in (
            "mean",
            "standard_error",
            "pair_positive_rate",
            "pair_zero_rate",
        ):
            assert_close(actual[field], frozen[field], tolerance, f"{name}.{field}")
        for index in (0, 1):
            assert_close(
                actual["simultaneous_ci95"][index],
                frozen["simultaneous_ci95"][index],
                tolerance,
                f"{name}.simultaneous_ci95[{index}]",
            )


def parse_args() -> argparse.Namespace:
    artifact_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows",
        type=Path,
        default=artifact_root / "data/results/pair_rows/fresh_confirmation.jsonl",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=artifact_root / "software/configs/statistics.json",
    )
    parser.add_argument(
        "--expected-summary",
        type=Path,
        default=artifact_root
        / "data/results/aggregates/fresh_confirmation_summary.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=artifact_root / "build/canonical_statistics.json",
    )
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.rows)
    config = read_json(args.config)["fresh_confirmation"]
    if len(rows) != int(config["expected_row_count"]):
        raise ValueError("released row count changed")
    vectors = {
        definition["summary_key"]: pair_vector(
            rows,
            definition["cohort"],
            definition["arm_a"],
            definition["arm_b"],
        )
        for definition in config["primary_contrasts"]
    }
    result = simultaneous(
        vectors, int(config["bootstrap_seed"]), int(config["bootstrap_replicates"])
    )
    if args.verify:
        expected = read_json(args.expected_summary)["primary_simultaneous"]
        verify(result, expected, args.tolerance)
        result["verification"] = "pass"
        result["verification_tolerance"] = args.tolerance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"CANONICAL_STATISTICS_OK contrasts={len(PRIMARY_NAMES)} "
        f"pairs={result['pair_count']} resamples={result['resamples']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
