#!/usr/bin/env python3
"""Build or verify the Camera Ready V19 reproducibility release."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "ARTIFACT_MANIFEST.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_files() -> list[Path]:
    return sorted(
        [
            path
            for path in ROOT.rglob("*")
            if path.is_file()
            and path != MANIFEST
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
        ],
        key=lambda value: value.relative_to(ROOT).as_posix(),
    )


def write_manifest() -> None:
    files = []
    for path in release_files():
        data = path.read_bytes()
        files.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        )
    payload = {
        "schema": "arr_v19_camera_ready_manifest_v1",
        "status": "MANIFEST_GENERATED_REQUIRES_VERIFICATION",
        "file_count": len(files),
        "files": files,
    }
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "WROTE_MANIFEST", "files": len(files)}, sort_keys=True))


def snapshot() -> tuple[dict[str, str], list[str]]:
    actual = {path.relative_to(ROOT).as_posix(): sha(path) for path in release_files()}
    caches = sorted(
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if "__pycache__" in path.parts or path.suffix == ".pyc"
    )
    return actual, caches


def run_checked(arguments: list[str], cwd: Path) -> str:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run(
        arguments,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode:
        raise RuntimeError(
            f"command failed ({done.returncode}): {' '.join(arguments)}\n{done.stdout}\n{done.stderr}"
        )
    return (done.stdout + done.stderr).strip()


def verify() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {item["path"]: item["sha256"] for item in manifest["files"]}
    before, caches = snapshot()
    failures = {
        path: {"expected": digest, "got": before.get(path, "MISSING")}
        for path, digest in expected.items()
        if before.get(path) != digest
    }
    extras = sorted(set(before) - set(expected))
    if failures or extras or caches:
        raise RuntimeError(
            json.dumps(
                {"hash_failures": failures, "unexpected_files": extras, "cache_files": caches},
                indent=2,
            )
        )

    legacy_release_keys = (
        b"coordinator_" + b"thread",
        b"campaign_" + b"authority_sha256",
    )
    placeholder_keys = (
        b"NO LICENSE " + b"GRANT",
        b"SUBMISSION " + b"PLACEHOLDER",
    )
    private_tokens = (
        re.compile(rb"(?:[A-Za-z]:\\Users\\|[A-Za-z]:\\Documents and Settings\\|/home/)", re.I),
        re.compile(rb"(?:main_freeze_campaign|qwen_cause_campaign|migration_20[0-9]{6}|attempt_[0-9]+)", re.I),
        re.compile(
            rb"(?:" + b"|".join(re.escape(key) for key in placeholder_keys) + rb")",
            re.I,
        ),
        re.compile(
            rb"(?:PENDING_AUTHORITATIVE|PENDING_FINAL_CONTRACT|PENDING_LIVE_TOKENIZER|"
            rb"PENDING_UNIFIED|PENDING_AUTHOR_DECISION|USER_PROVIDED_)",
            re.I,
        ),
        re.compile(rb"\b[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.I),
        re.compile(
            rb"(?:" + b"|".join(re.escape(key) for key in legacy_release_keys) + rb")",
            re.I,
        ),
    )
    privacy = []
    for path in release_files():
        if path == Path(__file__).resolve():
            continue
        data = path.read_bytes()
        if any(pattern.search(data) for pattern in private_tokens):
            privacy.append(path.relative_to(ROOT).as_posix())
    if privacy:
        raise RuntimeError(f"release hygiene failures: {privacy}")

    python_files = list(ROOT.rglob("*.py"))
    for path in python_files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")

    xsc = ROOT / "xstorycloze_end_to_end"
    outputs = {
        "xsc_release": run_checked(
            [sys.executable, "verify/verify_artifact_release.py"], xsc
        ),
        "xsc_reproduction_chain": run_checked(
            [sys.executable, "verify/verify_reproduction_chain.py"], xsc
        ),
        "xsc_order_and_flips": run_checked(
            [
                sys.executable,
                "reproduction/order_and_flips_analysis.py",
                "--rows",
                "data/results/confirmation_rows_public.jsonl",
                "--output-dir",
                "expected_output_v7",
            ],
            xsc,
        ),
        "xsc_smoke": run_checked([sys.executable, "smoke/run_smoke.py"], xsc),
    }
    # The runtime version belongs to this verification run, not the immutable
    # reference output. Keep regenerated files outside the release payload.
    with tempfile.TemporaryDirectory(prefix="moral_statistics_check_") as temporary:
        outputs["moral_statistics"] = run_checked(
            [sys.executable, "run_all.py", "--output-dir", temporary],
            ROOT / "moral_stories_statistics",
        )

    outputs['camera_ready_supplement'] = run_checked(
        [sys.executable, 'verify_supplement.py'], ROOT / 'camera_ready_supplement'
    )

    after, caches_after = snapshot()
    if after != before or caches_after:
        raise RuntimeError(
            json.dumps(
                {
                    "post_verification_hash_drift": after != before,
                    "cache_files": caches_after,
                },
                indent=2,
            )
        )
    print(
        json.dumps(
            {
                "status": "PASS",
                "files": len(expected),
                "python_files": len(python_files),
                "checks": sorted(outputs),
            },
            indent=2,
            sort_keys=True,
        )
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--write-manifest", action="store_true")
    args = p.parse_args()
    try:
        if args.write_manifest:
            write_manifest()
        else:
            verify()
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "FAIL",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
