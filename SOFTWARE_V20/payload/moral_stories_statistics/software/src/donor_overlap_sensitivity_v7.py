#!/usr/bin/env python3
"""Dependency-aware deletion sensitivity for frozen Moral Stories donor assignments."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path


ARM_TO_ROW_KEY = {
    "semantic_hard": "generic_plus_semantic_hard_residual",
    "shuffled": "generic_plus_shuffled_residual",
}


def mean(values):
    return sum(values) / len(values)


def load_target_effects(pair_rows):
    grouped = defaultdict(list)
    with pair_rows.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["cohort"] != "het3":
                continue
            own = float(row["arms"]["generic_plus_own_residual"]["gold_margin"])
            for arm, row_key in ARM_TO_ROW_KEY.items():
                donor = float(row["arms"][row_key]["gold_margin"])
                grouped[(arm, row["pair_id"])].append(own - donor)
    effects = {}
    for key, values in grouped.items():
        if len(values) != 36:
            raise ValueError(
                f"expected 6 paths x 3 readouts x 2 variants for {key}; found {len(values)}"
            )
        effects[key] = mean(values)
    return effects


def load_assignments(path):
    donors = defaultdict(set)
    graph = {arm: defaultdict(set) for arm in ARM_TO_ROW_KEY}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            arm = row["arm"]
            if arm not in ARM_TO_ROW_KEY:
                continue
            target = row["target_pair_id"]
            source = row["source_pair_id"]
            donors[(arm, target)].add(source)
            graph[arm][target].add(source)
            graph[arm][source].add(target)
    return donors, graph


def connected_components(graph):
    remaining = set(graph)
    components = []
    while remaining:
        root = min(remaining)
        component = set()
        queue = deque([root])
        while queue:
            node = queue.popleft()
            if node in component:
                continue
            component.add(node)
            queue.extend(graph[node] - component)
        remaining -= component
        components.append(component)
    return sorted(components, key=lambda x: (-len(x), sorted(x)[0]))


def summarize_arm(arm, effects, donors, graph):
    targets = sorted(target for a, target in effects if a == arm)
    all_values = [effects[(arm, target)] for target in targets]
    nodes = sorted(graph[arm])
    components = connected_components(graph[arm])

    node_rows = []
    for node in nodes:
        retained = [
            effects[(arm, target)]
            for target in targets
            if target != node and node not in donors[(arm, target)]
        ]
        node_rows.append(
            {
                "arm": arm,
                "deleted_node": node,
                "retained_target_count": len(retained),
                "mean_after_deletion": mean(retained),
            }
        )

    component_rows = []
    for index, component in enumerate(components, start=1):
        retained = [
            effects[(arm, target)]
            for target in targets
            if target not in component and not (donors[(arm, target)] & component)
        ]
        component_rows.append(
            {
                "arm": arm,
                "component_index": index,
                "component_size": len(component),
                "retained_target_count": len(retained),
                "mean_after_deletion": mean(retained) if retained else None,
            }
        )

    estimable_components = [r for r in component_rows if r["mean_after_deletion"] is not None]
    summary = {
        "arm": arm,
        "n_target": len(targets),
        "n_graph_nodes": len(nodes),
        "n_edges": sum(len(neighbors) for neighbors in graph[arm].values()) // 2,
        "n_connected_components": len(components),
        "largest_component_size": max(len(c) for c in components),
        "mean_effect": mean(all_values),
        "node_deletion_min_mean": min(r["mean_after_deletion"] for r in node_rows),
        "node_deletion_max_mean": max(r["mean_after_deletion"] for r in node_rows),
        "node_deletion_min_retained_targets": min(r["retained_target_count"] for r in node_rows),
        "component_deletion_estimable_count": len(estimable_components),
        "component_deletion_min_mean": (
            min(r["mean_after_deletion"] for r in estimable_components)
            if estimable_components
            else None
        ),
        "component_deletion_max_mean": (
            max(r["mean_after_deletion"] for r in estimable_components)
            if estimable_components
            else None
        ),
        "component_sizes": [len(c) for c in components],
    }
    return summary, node_rows, component_rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-rows", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    effects = load_target_effects(args.pair_rows)
    donors, graph = load_assignments(args.assignments)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    node_rows = []
    component_rows = []
    for arm in ARM_TO_ROW_KEY:
        summary, arm_nodes, arm_components = summarize_arm(arm, effects, donors, graph)
        summaries.append(summary)
        node_rows.extend(arm_nodes)
        component_rows.extend(arm_components)

    write_csv(args.output_dir / "donor_node_deletion.csv", node_rows)
    write_csv(args.output_dir / "donor_component_deletion.csv", component_rows)
    output = {
        "schema": "moral_stories_donor_overlap_sensitivity_v7",
        "status": "post_outcome_integrity_sensitivity",
        "primary_interval_interpretation": "conditional_on_frozen_donor_pool_and_assignment",
        "sensitivity_interpretation": "deterministic_deletion_ranges_not_replacement_confidence_intervals",
        "arms": summaries,
    }
    (args.output_dir / "donor_overlap_summary.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
