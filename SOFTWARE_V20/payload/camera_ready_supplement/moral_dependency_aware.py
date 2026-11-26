#!/usr/bin/env python3
"""Dependence-aware Moral Stories sensitivity from released V18 rows.

This is a post-submission reviewer-requested analysis.  It does not rematch
donors and does not claim unconditional coverage under a new matching draw.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np


ARM_KEYS = {
    "semantic_hard": "generic_plus_semantic_hard_residual",
    "shuffled": "generic_plus_shuffled_residual",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def student_t_cdf(x: float, df: int) -> float:
    """Numerical Student-t CDF using adaptive Simpson integration."""
    if df <= 0:
        raise ValueError("df must be positive")
    if x == 0:
        return 0.5
    sign = 1.0 if x > 0 else -1.0
    upper = abs(float(x))
    log_const = (
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * (math.log(df) + math.log(math.pi))
    )

    def density(value: float) -> float:
        return math.exp(log_const - 0.5 * (df + 1.0) * math.log1p(value * value / df))

    def simpson(a: float, b: float) -> float:
        c = (a + b) / 2.0
        return (b - a) * (density(a) + 4.0 * density(c) + density(b)) / 6.0

    def adapt(a: float, b: float, whole: float, tol: float, depth: int) -> float:
        c = (a + b) / 2.0
        left = simpson(a, c)
        right = simpson(c, b)
        if depth <= 0 or abs(left + right - whole) <= 15.0 * tol:
            return left + right + (left + right - whole) / 15.0
        return adapt(a, c, left, tol / 2.0, depth - 1) + adapt(
            c, b, right, tol / 2.0, depth - 1
        )

    area = adapt(0.0, upper, simpson(0.0, upper), 1e-12, 24)
    return 0.5 + sign * area


def student_t_ppf(probability: float, df: int) -> float:
    if not 0.5 < probability < 1.0:
        raise ValueError("only upper-half probabilities are supported")
    low, high = 0.0, 2.0
    while student_t_cdf(high, df) < probability:
        high *= 2.0
    for _ in range(80):
        middle = (low + high) / 2.0
        if student_t_cdf(middle, df) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def target_effects(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    buckets: dict[tuple[str, str], list[tuple[float, float, float, float]]] = defaultdict(list)
    for row in rows:
        if row["cohort"] != "het3":
            continue
        target = str(row["pair_id"])
        own = row["arms"]["generic_plus_own_residual"]
        for arm, donor_key in ARM_KEYS.items():
            donor = row["arms"][donor_key]
            buckets[(arm, target)].append(
                (
                    float(own["gold_margin"]),
                    float(donor["gold_margin"]),
                    float(bool(own["correct"])),
                    float(bool(donor["correct"])),
                )
            )
    output: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in ARM_KEYS}
    for (arm, target), values in buckets.items():
        if len(values) != 36:
            raise ValueError(f"{arm}/{target}: expected 36 rows, got {len(values)}")
        array = np.asarray(values, dtype=np.float64)
        output[arm][target] = {
            "margin_effect": float(np.mean(array[:, 0] - array[:, 1])),
            "accuracy_effect": float(np.mean(array[:, 2] - array[:, 3])),
            "current_accuracy": float(np.mean(array[:, 2])),
            "donor_accuracy": float(np.mean(array[:, 3])),
        }
    for arm in ARM_KEYS:
        if len(output[arm]) != 64:
            raise ValueError(f"{arm}: expected 64 target stories")
    return output


def assignment_graph(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, set[str]]], dict[str, dict[str, set[str]]]]:
    donors: dict[str, dict[str, set[str]]] = {
        arm: defaultdict(set) for arm in ARM_KEYS
    }
    graph: dict[str, dict[str, set[str]]] = {
        arm: defaultdict(set) for arm in ARM_KEYS
    }
    for row in rows:
        arm = str(row["arm"])
        if arm not in ARM_KEYS:
            continue
        target = str(row["target_pair_id"])
        donor = str(row["source_pair_id"])
        donors[arm][target].add(donor)
        graph[arm][target].add(donor)
        graph[arm][donor].add(target)
    return donors, graph


def connected_components(graph: dict[str, set[str]]) -> list[list[str]]:
    remaining = set(graph)
    components: list[list[str]] = []
    while remaining:
        root = min(remaining)
        seen: set[str] = set()
        queue: deque[str] = deque([root])
        while queue:
            node = queue.popleft()
            if node in seen:
                continue
            seen.add(node)
            queue.extend(sorted(graph[node] - seen))
        remaining -= seen
        components.append(sorted(seen))
    return sorted(components, key=lambda values: (-len(values), values[0]))


def component_statistics(
    values: dict[str, float], components: list[list[str]], seed: int, replicates: int
) -> dict[str, Any]:
    targets = set(values)
    cluster_values = [np.asarray([values[x] for x in component if x in targets]) for component in components]
    if any(len(item) == 0 for item in cluster_values):
        raise ValueError("component without a target effect")
    sums = np.asarray([float(np.sum(item)) for item in cluster_values])
    counts = np.asarray([len(item) for item in cluster_values], dtype=np.int64)
    observed = float(np.sum(sums) / np.sum(counts))
    cluster_scores = sums - counts * observed
    cluster_count = len(components)
    sample_count = int(np.sum(counts))
    cr1_se = math.sqrt(
        (cluster_count / (cluster_count - 1.0))
        * float(np.sum(cluster_scores * cluster_scores))
        / (sample_count * sample_count)
    )
    critical = student_t_ppf(0.975, cluster_count - 1)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    batch = 10000
    for start in range(0, replicates, batch):
        size = min(batch, replicates - start)
        indices = rng.integers(0, cluster_count, size=(size, cluster_count))
        draws[start : start + size] = np.sum(sums[indices], axis=1) / np.sum(
            counts[indices], axis=1
        )
    return {
        "observed_mean": observed,
        "cluster_count": cluster_count,
        "cluster_target_counts": counts.tolist(),
        "largest_cluster_target_share": float(np.max(counts) / sample_count),
        "cr1_cluster_standard_error": cr1_se,
        "t_degrees_of_freedom": cluster_count - 1,
        "t_critical_0.975": critical,
        "cr1_t_ci95": [observed - critical * cr1_se, observed + critical * cr1_se],
        "component_bootstrap": {
            "method": "resample_disconnected_story_components_with_replacement_target_weighted_mean",
            "replicates": replicates,
            "seed": seed,
            "percentile_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "bootstrap_standard_error": float(np.std(draws, ddof=1)),
        },
    }


def node_jackknife(
    values: dict[str, float], donors: dict[str, set[str]], graph: dict[str, set[str]]
) -> dict[str, Any]:
    observed = float(np.mean(list(values.values())))
    nodes = sorted(graph)
    leave_one = []
    retained_counts = []
    for node in nodes:
        retained = [
            value
            for target, value in values.items()
            if target != node and node not in donors[target]
        ]
        if not retained:
            raise ValueError("node deletion removed all target effects")
        leave_one.append(float(np.mean(retained)))
        retained_counts.append(len(retained))
    array = np.asarray(leave_one, dtype=np.float64)
    n_nodes = len(nodes)
    standard_error = math.sqrt(
        (n_nodes - 1.0) / n_nodes * float(np.sum((array - np.mean(array)) ** 2))
    )
    critical = student_t_ppf(0.975, n_nodes - 1)
    return {
        "method": "delete_one_story_node_from_target_and_donor_roles_network_jackknife",
        "node_count": n_nodes,
        "observed_mean": observed,
        "standard_error": standard_error,
        "t_degrees_of_freedom": n_nodes - 1,
        "t_critical_0.975": critical,
        "ci95": [observed - critical * standard_error, observed + critical * standard_error],
        "deletion_mean_range": [float(np.min(array)), float(np.max(array))],
        "retained_target_count_range": [min(retained_counts), max(retained_counts)],
    }


def write_target_csv(path: Path, effects: dict[str, dict[str, dict[str, float]]]) -> None:
    rows = []
    for arm in ARM_KEYS:
        for target, record in sorted(effects[arm].items()):
            rows.append({"arm": arm, "target_story_id": target, **record})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-rows", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=2026091701)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit("output directory already exists (no-clobber)")
    args.output_dir.mkdir(parents=True)

    rows = read_jsonl(args.pair_rows)
    assignments = read_jsonl(args.assignments)
    if len(rows) != 4608:
        raise ValueError(f"expected 4608 pair rows, got {len(rows)}")
    effects = target_effects(rows)
    donors, graphs = assignment_graph(assignments)

    output: dict[str, Any] = {
        "schema": "arr4041_moral_shared_story_dependence_v1",
        "status": "POST_SUBMISSION_REQUESTED_SENSITIVITY",
        "estimand": "frozen_assignment_target_story_mean_current_minus_donor",
        "coverage_boundary": "conditional_on_released_rows_and_frozen_assignment; no donor rematching",
        "input_sha256": {
            "pair_rows": sha256(args.pair_rows),
            "assignments": sha256(args.assignments),
        },
        "arms": {},
    }
    for arm in ARM_KEYS:
        components = connected_components(graphs[arm])
        arm_result: dict[str, Any] = {
            "graph": {
                "story_nodes": len(graphs[arm]),
                "edges": sum(len(x) for x in graphs[arm].values()) // 2,
                "component_count": len(components),
                "component_story_sizes": [len(x) for x in components],
            },
            "descriptives": {
                "target_story_count": len(effects[arm]),
                "margin_effect_mean": float(
                    np.mean([x["margin_effect"] for x in effects[arm].values()])
                ),
                "current_accuracy": float(
                    np.mean([x["current_accuracy"] for x in effects[arm].values()])
                ),
                "donor_accuracy": float(
                    np.mean([x["donor_accuracy"] for x in effects[arm].values()])
                ),
                "accuracy_effect_mean": float(
                    np.mean([x["accuracy_effect"] for x in effects[arm].values()])
                ),
            },
            "node_jackknife": {},
        }
        for endpoint in ("margin_effect", "accuracy_effect"):
            vector = {target: record[endpoint] for target, record in effects[arm].items()}
            arm_result["node_jackknife"][endpoint] = node_jackknife(
                vector, donors[arm], graphs[arm]
            )
        if len(components) > 1:
            arm_result["component_cluster"] = {}
            for endpoint in ("margin_effect", "accuracy_effect"):
                vector = {target: record[endpoint] for target, record in effects[arm].items()}
                arm_result["component_cluster"][endpoint] = component_statistics(
                    vector, components, args.seed, args.replicates
                )
        else:
            arm_result["component_cluster"] = {
                "status": "NOT_ESTIMABLE",
                "reason": "all_story_nodes_form_one_connected_component",
            }
        output["arms"][arm] = arm_result

    # Known-value and implementation gates.
    nearest = output["arms"]["semantic_hard"]["descriptives"]
    if not math.isclose(nearest["margin_effect_mean"], 1.9127061631944444, abs_tol=1e-12):
        raise AssertionError("submitted semantic-hard point estimate was not reproduced")
    if not math.isclose(nearest["current_accuracy"], 0.9353298611111112, abs_tol=1e-12):
        raise AssertionError("submitted current accuracy was not reproduced")
    if not math.isclose(nearest["donor_accuracy"], 0.8489583333333334, abs_tol=1e-12):
        raise AssertionError("submitted semantic-hard donor accuracy was not reproduced")
    if abs(student_t_ppf(0.975, 17) - 2.10981557783318) > 1e-10:
        raise AssertionError("Student-t numerical implementation failed known value")

    write_target_csv(args.output_dir / "target_story_effects.csv", effects)
    (args.output_dir / "moral_dependency_results.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "MORAL_DEPENDENCE_OK "
        f"targets=64 components={len(connected_components(graphs['semantic_hard']))} "
        f"replicates={args.replicates}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

