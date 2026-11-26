#!/usr/bin/env python3
"""Fail-closed verification of the public XStoryCloze reproduction chain."""
from __future__ import annotations

import hashlib
import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASHES = {
    "data/PROVENANCE.json": None,
    "data/roles/train_role_manifest.jsonl": "9c2253c7084f2eb7f1afd842eba173e26ad5021c01122f9e7ad246cbaf847247",
    "data/roles/eval_selected_role_manifest.jsonl": "5b2e4790856881c1abc4fa86cec54d8cf5a463beb5a6bb98de9e189f6216a282",
    "data/roles/presentation_swap_manifest.jsonl": "ca5f9230a6a67c89be33f62ed5223b7244905b0d6f78d3b0c9445b1ee9248a62",
    "data/matching/donor_manifest.jsonl": "b0f061bdea31ebd2dbcbf7e478b8cc298e9f8b51a861aeb1c02d070e334dcf5b",
    "data/matching/donor_assignment_id_only.jsonl": "8d648659e7350207223fa4df6f469361c8d15724adc3eaab3a3c7137b42f7f98",
    "data/construct_audit/matcher_quality_rows.jsonl": "c566911c69ac30da644b0cea91604f30263e0fe34a26e5189e571f57b62fb271",
    "data/results/confirmation_rows_public.jsonl": "e0b3855a92de65f7b7d2d473512b13be6e567cb8c8ce028d1e08a3ab8bd39c79",
    "data/tokenization/stage2_tokenizer_audit_public.jsonl": "49c1106e0a3e009216cffe984a119955065b761466f9644cb1837bf5a7eddf7f",
    "data/tokenization/stage2_tokenizer_identity_summary.json": None,
    "reproduction/prepare_inputs.py": None,
    "reproduction/rebuild_matching.py": None,
    "reproduction/recompute_paper_results.py": None,
    "reproduction/receiver_stratified_analysis_v7.py": None,
    "reproduction/public_model_registry.json": None,
    "reproduction/requirements-audit.txt": None,
    "reproduction/requirements-inference.txt": None,
    "reproduction/requirements-matching.txt": None,
    "reproduction/Dockerfile.audit": None,
    "execution/scripts/run_reproduction.py": None,
    "execution/release_execution_config_v7.json": None,
    "execution/public_payload_binding_v7.json": None,
    "execution/PUBLIC_EXECUTION_MANIFEST.json": None,
    "contracts/gate_power_simulation_public_v7.json": "5070e9adedfc84d1da638a0be208fc617e8ac43c66b03aee36e763e8291986d4",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def validate_roles_and_assignment() -> dict[str, int]:
    train = load_jsonl(ROOT / "data/roles/train_role_manifest.jsonl")
    selected = load_jsonl(ROOT / "data/roles/eval_selected_role_manifest.jsonl")
    swaps = load_jsonl(ROOT / "data/roles/presentation_swap_manifest.jsonl")
    assignment = load_jsonl(ROOT / "data/matching/donor_assignment_id_only.jsonl")
    manifest = load_jsonl(ROOT / "data/matching/donor_manifest.jsonl")
    require(len(train) == 360, "train role manifest must contain 360 rows")
    require(len(selected) == 352, "evaluation role manifest must contain 352 rows")
    require(len(swaps) == 352, "presentation swap manifest must contain 352 rows")
    require(len(assignment) == len(manifest) == 96, "assignment must contain 96 rows")
    targets = [str(row["target_story_id"]) for row in assignment]
    donors = [str(row["donor_story_id"]) for row in assignment]
    require(len(set(targets)) == len(set(donors)) == 96, "target/donor reuse detected")
    require(not set(targets) & set(donors), "target and donor sets overlap")
    manifest_pairs = {
        (str(row["target_story_id"]), str(row["donor_story_id"])) for row in manifest
    }
    require(set(zip(targets, donors)) == manifest_pairs, "ID-only and metric manifests disagree")
    require(all(float(row["cosine"]) >= 0.25 for row in manifest), "matcher cosine gate drift")
    return {"train_roles": len(train), "eval_roles": len(selected), "assignment_rows": 96}


def validate_results() -> dict[str, int]:
    rows = load_jsonl(ROOT / "data/results/confirmation_rows_public.jsonl")
    require(len(rows) == 2304, "released result row count must be 2304")
    require(all(row.get("run_id") == "public_released_execution" for row in rows), "run IDs not sanitized")
    stories = {str(row["story_id"]) for row in rows}
    paths = {(str(row["cohort"]), str(row["directed_path"])) for row in rows}
    swaps = {str(row["presentation_swap_id"]) for row in rows}
    require(len(stories) == 96 and len(paths) == 12 and len(swaps) == 2, "result grid drift")
    require(all(set(row["arms"]) == {"exact_zero", "generic_only", "current", "matched_donor"} for row in rows), "arm grid drift")
    targets = {
        str(row["target_story_id"])
        for row in load_jsonl(ROOT / "data/matching/donor_assignment_id_only.jsonl")
    }
    require(stories == targets, "result stories do not match the donor assignment")
    return {"rows": len(rows), "stories": len(stories), "paths": len(paths)}


def validate_tokenization_audit() -> dict[str, int]:
    rows = load_jsonl(ROOT / "data/tokenization/stage2_tokenizer_audit_public.jsonl")
    require(len(rows) == 2880, "tokenizer audit must contain 2880 records")
    records = [row["record"] for row in rows]
    models = {str(record["model"]) for record in records}
    require(len(models) == 5, "tokenizer audit must cover five checkpoints")
    require(all(record.get("truncation") is False for record in records), "prompt truncation detected")
    require(all(record.get("AB_distinct") is True for record in records), "A/B token identity collapsed")
    summary = json.loads(
        (ROOT / "data/tokenization/stage2_tokenizer_identity_summary.json").read_text(encoding="utf-8")
    )
    require(summary["records"] == 2880 and summary["truncations"] == 0, "tokenizer summary drift")
    require(set(summary["models"]) == models, "tokenizer summary model set drift")
    require(summary["full_audit_sha256"] == sha256(ROOT / "data/tokenization/stage2_tokenizer_audit_public.jsonl"), "tokenizer audit hash drift")
    return {"records": len(rows), "models": len(models), "truncations": 0}


def recompute_and_compare() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="xsc96_v7_verify_") as temporary:
        output = Path(temporary) / "outputs"
        command = [
            sys.executable,
            str(ROOT / "reproduction/recompute_paper_results.py"),
            "--rows",
            str(ROOT / "data/results/confirmation_rows_public.jsonl"),
            "--donor-quality",
            str(ROOT / "data/construct_audit/matcher_quality_rows.jsonl"),
            "--output-dir",
            str(output),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        order_command = [
            sys.executable,
            str(ROOT / "reproduction/order_and_flips_analysis.py"),
            "--rows",
            str(ROOT / "data/results/confirmation_rows_public.jsonl"),
            "--output-dir",
            str(output),
        ]
        subprocess.run(order_command, check=True, capture_output=True, text=True)
        receiver_command = [
            sys.executable,
            str(ROOT / "reproduction/receiver_stratified_analysis_v7.py"),
            "--rows",
            str(ROOT / "data/results/confirmation_rows_public.jsonl"),
            "--output-dir",
            str(output),
        ]
        subprocess.run(receiver_command, check=True, capture_output=True, text=True)
        expected_root = ROOT / "expected_output_v7"
        expected_names = sorted(path.name for path in expected_root.iterdir() if path.is_file())
        actual_names = sorted(path.name for path in output.iterdir() if path.is_file())
        require(actual_names == expected_names, "recomputed output file set mismatch")
        mismatches = [
            name
            for name in expected_names
            if sha256(output / name) != sha256(expected_root / name)
        ]
        require(not mismatches, f"recomputed paper outputs differ: {mismatches}")
        primary = json.loads((output / "analysis_summary.json").read_text(encoding="utf-8"))[
            "primary"
        ]["contrasts"]
        return {
            "files": len(expected_names),
            "primary": {
                name: {
                    "mean": value["mean"],
                    "simultaneous_ci95": value["simultaneous_ci95"],
                }
                for name, value in primary.items()
            },
        }


def main() -> int:
    try:
        for relative, expected in EXPECTED_HASHES.items():
            path = ROOT / relative
            require(path.is_file(), f"critical reproduction asset missing: {relative}")
            if expected is not None:
                require(sha256(path) == expected, f"critical asset hash drift: {relative}")
        registry = json.loads(
            (ROOT / "reproduction/public_model_registry.json").read_text(encoding="utf-8")
        )
        require(len(registry["models"]) == 5, "public model registry must list five checkpoints")
        for model in registry["models"].values():
            require(model.get("repository") and len(str(model.get("revision"))) == 40, "model identity incomplete")
            require("path" not in model, "public model registry must not contain local paths")
            require(len(model.get("identity", {})) == 4, "checkpoint identity file hashes incomplete")
        python_files = sorted((ROOT / "reproduction").glob("*.py"))
        with tempfile.TemporaryDirectory(prefix="xsc96_v7_compile_") as compile_root:
            for index, path in enumerate(python_files):
                py_compile.compile(
                    str(path), cfile=str(Path(compile_root) / f"{index}.pyc"), doraise=True
                )
        role_report = validate_roles_and_assignment()
        result_report = validate_results()
        tokenization_report = validate_tokenization_audit()
        recomputation = recompute_and_compare()
        report = {
            "status": "PASS_REPRODUCTION_CHAIN",
            "critical_assets": len(EXPECTED_HASHES),
            "compiled_public_scripts": len(python_files),
            "roles": role_report,
            "results": result_report,
            "tokenization": tokenization_report,
            "recomputation": recomputation,
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "FAIL_CLOSED", "reason": str(exc)}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
