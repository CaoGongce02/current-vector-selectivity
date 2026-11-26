#!/usr/bin/env python3
"""Independent raw-row/result verifier for XStoryCloze Role C.

It intentionally does not import xsc96_analysis_v1.  The pure verifier is
tested against synthetic rows; the CLI remains release-gated before data I/O.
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
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_ROOT = ROOT.parent
RELEASE_AUTHORITY_SHA256 = "34f13656190e8db0f8352ee16723d2100d61722d018407b767794bf9f8801799"
RELEASE_COORDINATOR = "ANONYMOUS_COORDINATOR"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def mean(values: Sequence[float]) -> float:
    require(bool(values), "empty values")
    return sum(values) / len(values)


def quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values); position = (len(ordered) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def independent_vectors(rows: Sequence[Mapping[str, Any]], final: Mapping[str, Any]) -> tuple[list[str], dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    paths = {(str(item["cohort"]), str(item["path"])): (str(item["sender_model"]), str(item["receiver_model"])) for item in final["directed_paths"]}
    swaps, reps = [str(x) for x in final["presentation_swap_ids"]], [str(x) for x in final["readout_repetition_ids"]]
    require(len(rows) == 96 * len(paths) * len(swaps) * len(reps), "independent row count mismatch")
    grid, stories = set(), set(); grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        story, cohort, path = str(row["story_id"]), str(row["cohort"]), str(row["directed_path"])
        key = (story, cohort, path, str(row["presentation_swap_id"]), str(row["readout_repetition_id"]))
        require(key not in grid and (cohort, path) in paths, "independent grid/path mismatch")
        require(paths[(cohort, path)] == (str(row["sender_model"]), str(row["receiver_model"])), "independent sender/receiver mismatch")
        require(set(row["arms"]) == {"exact_zero", "generic_only", "current", "matched_donor"}, "independent arm mismatch")
        grid.add(key); stories.add(story)
        grouped[(story, cohort, path)].append(float(row["arms"]["current"]["gold_candidate_margin"]) - float(row["arms"]["matched_donor"]["gold_candidate_margin"]))
    require(len(stories) == 96, "independent story count mismatch")
    story_ids = sorted(stories); cells: dict[str, dict[str, float]] = defaultdict(dict)
    for (story, cohort, path), values in grouped.items():
        require(len(values) == len(swaps) * len(reps), "independent nested count mismatch")
        cells[f"{cohort}|{path}"][story] = mean(values)
    require(len(cells) == 12 and all(set(vector) == set(story_ids) for vector in cells.values()), "independent cell coverage mismatch")
    primary: dict[str, dict[str, float]] = {}
    for cohort, label in (("HET-3", "HET_current_minus_matched_donor"), ("Qwen-aligned", "Qwen_current_minus_matched_donor")):
        selected = [vector for name, vector in cells.items() if name.startswith(f"{cohort}|")]
        primary[label] = {story: mean([vector[story] for vector in selected]) for story in story_ids}
    primary["HET_minus_Qwen_interaction"] = {story: primary["HET_current_minus_matched_donor"][story] - primary["Qwen_current_minus_matched_donor"][story] for story in story_ids}
    return story_ids, dict(cells), primary


def independent_final_contract(final: Mapping[str, Any]) -> bool:
    require(final.get("status") == "COORDINATOR_FROZEN_FINAL_SCIENTIFIC_CONTRACT", "independent final contract status invalid")
    require(final.get("release_authority_sha256") == RELEASE_AUTHORITY_SHA256, "independent final contract authority invalid")
    require(int(final.get("target_story_count")) == 96, "independent final contract story count invalid")
    require(final.get("arms") == ["exact_zero", "generic_only", "current", "matched_donor"], "independent final contract arms invalid")
    require(isinstance(final.get("gate_contract"), Mapping) and float(final["gate_contract"].get("cohort_min_margin", 0.0)) > 0.0 and float(final["gate_contract"].get("interaction_min_absolute_margin", 0.0)) > 0.0, "independent final gate invalid")
    return True


def independent_family(vectors: Mapping[str, Mapping[str, float]], story_ids: Sequence[str]) -> dict[str, Any]:
    rng = random.Random(2026080303)
    draws = [tuple(rng.randrange(len(story_ids)) for _ in story_ids) for _ in range(10000)]
    observed, boot, se = {}, {}, {}
    for name, vector in vectors.items():
        values = [float(vector[story]) for story in story_ids]; observed[name] = mean(values)
        boot[name] = [sum(values[index] for index in draw) / len(values) for draw in draws]
        se[name] = statistics.stdev(boot[name])
    critical = quantile([max([abs(boot[name][i] - observed[name]) / se[name] for name in vectors if se[name] > 0], default=0.0) for i in range(len(draws))], 0.95)
    return {"critical_value": critical, "contrasts": {name: {"mean": observed[name], "bootstrap_standard_error": se[name], "simultaneous_ci95": [observed[name] - critical * se[name], observed[name] + critical * se[name]]} for name in vectors}}


def independent_assignment(assignment_rows: Sequence[Mapping[str, Any]], story_ids: Sequence[str]) -> bool:
    require(len(assignment_rows) == len(story_ids), "independent assignment count mismatch")
    targets, donors = set(), set()
    for row in assignment_rows:
        target, donor = str(row.get("target_story_id")), str(row.get("donor_story_id"))
        require(target in story_ids and donor and target != donor, "independent assignment disjointness failure")
        require(target not in targets and donor not in donors, "independent assignment reuse")
        targets.add(target); donors.add(donor)
    return targets == set(story_ids)


def close(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12)


def verify_analysis(rows: Sequence[Mapping[str, Any]], final: Mapping[str, Any], assignment_rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], forest_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    final_contract_valid = independent_final_contract(final)
    story_ids, cells, primary = independent_vectors(rows, final)
    assignment_valid = independent_assignment(assignment_rows, story_ids)
    expected_primary, expected_cells = independent_family(primary, story_ids), independent_family(cells, story_ids)
    checks: dict[str, bool] = {
        "summary_schema": summary.get("schema") == "iicp_xsc96_role_c_analysis_summary_v1",
        "independent_unit": summary["statistics"]["independent_unit"] == "unique_story_id",
        "shared_draw_seed": summary["statistics"]["seed"] == 2026080303,
        "primary_family_size": summary["primary_family"]["family_size"] == 3,
        "cell_family_size": summary["cell_family"]["family_size"] == 12,
        "forest_row_count": len(forest_rows) == 12,
        "forest_unique_cells": len({(str(row["cohort"]), str(row["path"])) for row in forest_rows}) == 12,
        "independent_assignment_proof": assignment_valid,
        "independent_final_contract": final_contract_valid,
    }
    for name, expected in expected_primary["contrasts"].items():
        actual = summary["primary_family"]["contrasts"][name]
        checks[f"primary_{name}"] = close(actual["mean"], expected["mean"]) and close(actual["bootstrap_standard_error"], expected["bootstrap_standard_error"]) and all(close(a, b) for a, b in zip(actual["simultaneous_ci95"], expected["simultaneous_ci95"], strict=True))
    forest = {f"{row['cohort']}|{row['path']}": row for row in forest_rows}
    for name, expected in expected_cells["contrasts"].items():
        actual = summary["cell_family"]["contrasts"][name]
        checks[f"cell_{name}"] = name in forest and close(actual["mean"], expected["mean"]) and all(close(a, b) for a, b in zip(actual["simultaneous_ci95"], expected["simultaneous_ci95"], strict=True)) and close(forest[name]["effect"]["mean"], expected["mean"])
    return {"schema": "iicp_xsc96_role_c_independent_artifact_verification_v1", "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "check_count": len(checks), "pass_count": sum(checks.values()), "story_count": len(story_ids), "primary_family_size": 3, "cell_family_size": 12}


def validate_release(release: Mapping[str, Any]) -> None:
    require(release.get("schema") == "iicp_xsc96_role_c_outcome_handoff_release_v1" and release.get("status") == "XSC96_ROLE_C_OUTCOME_HANDOFF_RELEASE", "outcome release absent")
    require(release.get("release_coordinator") == RELEASE_COORDINATOR and release.get("release_authority_sha256") == RELEASE_AUTHORITY_SHA256, "release authority mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--outcome-release", type=Path, required=True); parser.add_argument("--analysis-result-dir", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    release = load_json(args.outcome_release); validate_release(release)
    source_manifest = ROOT / "package_source_manifest_v1_2.json"; require(sha256_file(source_manifest) == release["analysis_source_manifest_sha256"], "source manifest mismatch")
    root = Path(str(release["outcome_root_path"])).resolve(); contract_path = Path(str(release["final_scientific_contract_path"])).resolve(); manifest_path = Path(str(release["outcome_manifest_path"])).resolve()
    contract_path.relative_to(CAMPAIGN_ROOT.resolve()); manifest_path.relative_to(root)
    require(sha256_file(contract_path) == release["final_scientific_contract_sha256"] and sha256_file(manifest_path) == release["outcome_manifest_sha256"], "bound input hash mismatch")
    final, manifest = load_json(contract_path), load_json(manifest_path)
    rows_path = (manifest_path.parent / str(manifest["rows_path"])).resolve(); rows_path.relative_to(root)
    require(sha256_file(rows_path) == manifest["rows_sha256"], "rows hash mismatch")
    result_dir = args.analysis_result_dir.resolve(); result_dir.relative_to(ROOT.resolve())
    summary, forest = load_json(result_dir / "summary.json"), load_jsonl(result_dir / "forest_source.jsonl")
    assignment_path = (manifest_path.parent / str(manifest["donor_assignment_path"])).resolve(); assignment_path.relative_to(root)
    require(sha256_file(assignment_path) == manifest["donor_assignment_sha256"], "assignment hash mismatch")
    result = verify_analysis(load_jsonl(rows_path), final, load_jsonl(assignment_path), summary, forest)
    args.output.resolve().relative_to(ROOT.resolve()); args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle: json.dump(result, handle, indent=2, sort_keys=True); handle.write("\n")
    print(json.dumps(result, sort_keys=True)); return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
