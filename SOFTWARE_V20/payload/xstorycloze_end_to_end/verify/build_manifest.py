#!/usr/bin/env python3
"""Rebuild the deterministic SHA-256 manifest for this subpackage."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ARTIFACT_MANIFEST.json"


def main() -> int:
    files = []
    for path in sorted(ROOT.rglob("*"), key=lambda value: value.relative_to(ROOT).as_posix()):
        if not path.is_file() or path == OUT or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        data = path.read_bytes()
        files.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        )
    payload = {
        "schema": "xsc96_complete_reproduction_artifact_manifest_v1",
        "status": "VERIFIED_RELEASE_COPY",
        "file_count": len(files),
        "files": files,
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "WROTE", "files": len(files)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
