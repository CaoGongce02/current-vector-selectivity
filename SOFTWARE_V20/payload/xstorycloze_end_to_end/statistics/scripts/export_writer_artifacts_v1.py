#!/usr/bin/env python3
"""Produce writer-ready CSV and figure-source inputs only from verified Role C results."""

from __future__ import annotations
import argparse, csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load(path: Path): return json.loads(path.read_text(encoding="utf-8-sig"))
def rows(path: Path): return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--result-dir", type=Path, required=True); parser.add_argument("--verification", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True); args = parser.parse_args()
    result_dir, output_dir = args.result_dir.resolve(), args.output_dir.resolve(); result_dir.relative_to(ROOT.resolve()); output_dir.relative_to(ROOT.resolve())
    verification = load(args.verification); assert verification["status"] == "PASS", "independent verification must pass"
    output_dir.mkdir(parents=True, exist_ok=False); summary, forest, cells = load(result_dir / "summary.json"), rows(result_dir / "forest_source.jsonl"), rows(result_dir / "per_story_cells.jsonl")
    with (output_dir / "primary_table.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["contrast", "mean", "ci_low", "ci_high", "direction", "standardized_effect", "n_stories"]); writer.writeheader()
        for name, value in summary["primary_family"]["contrasts"].items(): writer.writerow({"contrast": name, "mean": value["mean"], "ci_low": value["simultaneous_ci95"][0], "ci_high": value["simultaneous_ci95"][1], "direction": value["direction_of_interval"], "standardized_effect": value["standardized_effect"], "n_stories": value["n_stories"]})
    with (output_dir / "forest_table.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cohort", "path", "sender_model", "receiver_model", "mean", "ci_low", "ci_high", "direction", "n_stories"]); writer.writeheader()
        for row in forest:
            effect = row["effect"]; writer.writerow({"cohort": row["cohort"], "path": row["path"], "sender_model": row["sender_model"], "receiver_model": row["receiver_model"], "mean": effect["mean"], "ci_low": effect["simultaneous_ci95"][0], "ci_high": effect["simultaneous_ci95"][1], "direction": effect["direction_of_interval"], "n_stories": effect["n_stories"]})
    with (output_dir / "full_cell_table.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["story_id", "cell", "current_minus_matched_donor"]); writer.writeheader()
        for row in cells: writer.writerow({"story_id": row["story_id"], "cell": row["cell"], "current_minus_matched_donor": row["current_minus_matched_donor"]})
    with (output_dir / "figure_source.json").open("x", encoding="utf-8", newline="\n") as handle: json.dump({"schema": "iicp_xsc96_writer_figure_source_v1", "primary": summary["primary_family"], "forest": forest, "decision": summary["decision"]}, handle, indent=2, sort_keys=True); handle.write("\n")
    return 0
if __name__ == "__main__": raise SystemExit(main())
