#!/usr/bin/env python3
"""Verify hashes, file closure, and release hygiene for this subpackage."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "ARTIFACT_MANIFEST.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {item["path"]: item["sha256"] for item in manifest["files"]}
    actual = {
        path.relative_to(ROOT).as_posix(): sha(path)
        for path in ROOT.rglob("*")
        if path.is_file()
        and path != MANIFEST
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    hash_failures = [
        {"path": path, "got": actual.get(path, "MISSING"), "expected": digest}
        for path, digest in expected.items()
        if actual.get(path) != digest
    ]
    extras = sorted(set(actual) - set(expected))
    local_paths = (
        rb"(?:[A-Za-z]:\\" + b"Users\\" + rb"|[A-Za-z]:\\"
        + b"Documents and Settings\\" + rb"|/" + b"home/" + rb")"
    )
    internal_names = (
        b"(?:main_" + b"freeze_campaign|qwen_" + b"cause_campaign|migration_"
        + rb"20[0-9]{6}|attempt_" + rb"[0-9]+)"
    )
    legacy_release_keys = (
        b"coordinator_" + b"thread",
        b"campaign_" + b"authority_sha256",
    )
    sensitive = (
        re.compile(local_paths, re.I),
        re.compile(rb"(?:^|[^0-9])(?:10|127|172|192)\.(?:[0-9]{1,3}\.){2}[0-9]{1,3}(?:[^0-9]|$)"),
        re.compile(internal_names, re.I),
        re.compile(rb"\b[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.I),
        re.compile(
            rb"(?:" + b"|".join(re.escape(key) for key in legacy_release_keys) + rb")",
            re.I,
        ),
    )
    privacy_failures = []
    for rel, _ in actual.items():
        if rel in {"verify/verify_artifact_release.py"}:
            continue
        data = (ROOT / rel).read_bytes()
        if any(pattern.search(data) for pattern in sensitive):
            privacy_failures.append(rel)
    caches = [
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if "__pycache__" in path.parts or path.suffix == ".pyc"
    ]
    status = "PASS" if not hash_failures and not extras and not privacy_failures and not caches else "FAIL"
    output = {
        "status": status,
        "files_checked": len(expected),
        "hash_failures": hash_failures,
        "unexpected_files": extras,
        "privacy_failures": privacy_failures,
        "cache_files": caches,
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
