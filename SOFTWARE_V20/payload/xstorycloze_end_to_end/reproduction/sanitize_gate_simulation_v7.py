#!/usr/bin/env python3
"""Create the reviewer-facing gate simulation record without private paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    output = {
        "schema": "xsc96_gate_power_simulation_public_v7",
        "status": source["status"],
        "source_record_sha256": sha256(args.source),
        "proposal_rationale": [
            "The 0.10 margin is an outcome-blind practical floor rather than a claim about nature.",
            "It is reported together with the 0.05/0.10/0.15 neighborhood and simultaneous interval evidence.",
            "Earlier task-margin magnitudes informed scale only; no earlier endpoint was copied as the XStoryCloze threshold.",
            "The two system contrasts and their paired interaction were retained as one family rather than pooled.",
        ],
        "proposed_numeric_gate": source["proposed_numeric_gate"],
        "simulation": source["simulation"],
        "privacy_note": (
            "Local paths, task/thread identifiers, private infrastructure identifiers, and "
            "historical-project pointers were removed; all planning assumptions, draws, seeds, "
            "critical values, scenarios, and registered threshold-neighborhood fields are preserved."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"SANITIZED_GATE_SIMULATION_OK sha256={sha256(args.output)}")


if __name__ == "__main__":
    main()
