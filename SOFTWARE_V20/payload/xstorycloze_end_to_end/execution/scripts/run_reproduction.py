#!/usr/bin/env python3
"""Portable entry point for reproducing either executed XStoryCloze stage."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xsc96_execution_controller_v1_2g import stage1, stage2


def parser() -> argparse.ArgumentParser:
    public_root = ROOT.parent
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("formation-instrument", "confirmation"), required=True)
    p.add_argument("--export-root", type=Path, required=True)
    p.add_argument("--stage-output", type=Path, required=True)
    p.add_argument("--run-id", default="public_reproduction")
    p.add_argument("--config", type=Path, default=ROOT / "release_execution_config_v7.json")
    p.add_argument("--runtime-root", type=Path, default=ROOT / "vendor" / "iicp")
    p.add_argument("--e3-source", type=Path, default=ROOT / "vendor" / "e3_alignment_core_v1.py")
    p.add_argument("--odd-source", type=Path, default=ROOT / "vendor" / "d1_odd_operator_v1.py")
    p.add_argument("--registry", type=Path, default=ROOT / "vendor" / "model_registry.json")
    p.add_argument(
        "--payload-binding",
        type=Path,
        default=ROOT / "public_payload_binding_v7.json",
    )
    p.add_argument(
        "--final-contract",
        type=Path,
        default=public_root / "contracts" / "final_scientific_contract_sanitized.json",
    )
    p.add_argument("--stage1-manifest", type=Path)
    p.add_argument("--donor-assignment", type=Path)
    return p


def main() -> int:
    args = parser().parse_args()
    args.coordinator_lease_sha256 = "PUBLIC_REPRODUCTION_NO_LEASE"
    if args.stage == "formation-instrument":
        stage1(args)
    else:
        if args.stage1_manifest is None or args.donor_assignment is None:
            raise SystemExit("confirmation requires --stage1-manifest and --donor-assignment")
        stage2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
