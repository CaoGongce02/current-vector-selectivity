#!/usr/bin/env python3
"""Rebuild the exact XStoryCloze role export from the pinned public TSV files.

This command does not call a language model. It reconstructs every non-weight
input consumed by the released formation and confirmation entry points.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import role_matcher_core as core


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN_SHA = "1c9f0d6c82b2fde9ce0d44e405b49b9c5eb0fc9aa26a584479d0062d06262982"
EVAL_SHA = "158dae60560697f48ff71ba45d04c1ea6af68bdd0430aabdef194bf875b87380"
EXPECTED = {
    "formation_256.jsonl": "138e063314a39131b4b0ee86703f8ab3765200052c747da38e50b71fa7c7f155",
    "development_instrument_64.jsonl": "160d089259bac958934db20e14847555c88ad897c0ecf62ba4bea27f0355b469",
    "confirmation_targets_96.jsonl": "7e746bb6bf00f9911d113b0d7221588303ad54900848d4059b23657a01a8fa0e",
    "selected_assigned_donors_96.jsonl": "fd8f333ed2925ca0bd4c028f916fea461d2538ef895387ce2d0d26d1b77c33b2",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            )


def canonical_source_hash(row: dict[str, str]) -> str:
    source = {field: row[field] for field in core.HEADER}
    return sha256_bytes(
        json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )


def payload(row: dict[str, str], source_sha: str, source_line: int) -> dict[str, object]:
    answer = int(row["AnswerRightEnding"])
    swapped = core.swap_flag(row["InputStoryid"])
    presented = core.presented_gold(answer, swapped)
    return {
        "story_id": row["InputStoryid"],
        "context": [row[f"InputSentence{i}"] for i in range(1, 5)],
        "candidate1": row["RandomFifthSentenceQuiz1"],
        "candidate2": row["RandomFifthSentenceQuiz2"],
        "official_answer": answer,
        "source_raw_sha256": source_sha,
        "source_line": source_line,
        "source_record_sha256": canonical_source_hash(row),
        "display": {
            "swap": swapped,
            "presented_gold_index": presented,
            "display_candidate_order": [2, 1] if swapped else [1, 2],
            "renderer": "xsc96_receiver_visible_v1",
        },
    }


def read_train(path: Path) -> tuple[list[dict[str, str]], dict[str, tuple[dict[str, str], int]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != core.HEADER:
            raise RuntimeError("unexpected train header")
        rows = list(reader)
    by_id = {row["InputStoryid"]: (row, index) for index, row in enumerate(rows, start=2)}
    if len(rows) != 360 or len(by_id) != 360:
        raise RuntimeError("train snapshot must contain 360 unique rows")
    return rows, by_id


def read_eval(path: Path) -> tuple[list[core.Metadata], dict[str, tuple[dict[str, str], int]]]:
    metadata: list[core.Metadata] = []
    by_id: dict[str, tuple[dict[str, str], int]] = {}
    with path.open("rb") as handle:
        header = handle.readline().rstrip(b"\r\n").decode("ascii")
        if tuple(header.split("\t")) != core.HEADER:
            raise RuntimeError("unexpected evaluation header")
        for line_number, raw in enumerate(handle, start=2):
            meta = core.eval_metadata_from_bytes(raw, line_number)
            metadata.append(meta)
            values = raw.rstrip(b"\r\n").decode("utf-8").split("\t")
            if len(values) != len(core.HEADER):
                raise RuntimeError(f"invalid evaluation row at line {line_number}")
            by_id[meta.story_id] = (dict(zip(core.HEADER, values, strict=True)), line_number)
    if len(metadata) != 1511 or len(by_id) != 1511:
        raise RuntimeError("evaluation snapshot must contain 1511 unique rows")
    return metadata, by_id


def assert_role_manifests(
    train_roles: dict[str, list[dict[str, str]]],
    targets: list[core.Metadata],
    donor_candidates: list[core.Metadata],
) -> None:
    released_train = {
        (str(row["role"]), str(row["story_id"]), int(row["official_answer"]))
        for row in read_jsonl(DATA / "roles" / "train_role_manifest.jsonl")
    }
    computed_train = {
        (role, row["InputStoryid"], int(row["AnswerRightEnding"]))
        for role, rows in train_roles.items()
        for row in rows
    }
    if released_train != computed_train:
        raise RuntimeError("train role selection does not match the released manifest")

    released_eval = {
        (str(row["role"]), str(row["story_id"]), int(row["official_answer"]))
        for row in read_jsonl(DATA / "roles" / "eval_selected_role_manifest.jsonl")
    }
    computed_eval = {
        (role, row.story_id, row.answer)
        for role, rows in (("target", targets), ("donor_candidate", donor_candidates))
        for row in rows
    }
    if released_eval != computed_eval:
        raise RuntimeError("evaluation role selection does not match the released manifest")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-tsv", type=Path, required=True)
    parser.add_argument("--eval-tsv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    if sha256(args.train_tsv) != TRAIN_SHA or sha256(args.eval_tsv) != EVAL_SHA:
        raise SystemExit("pinned XStoryCloze mirror hash mismatch")

    train, train_by_id = read_train(args.train_tsv)
    eval_metadata, eval_by_id = read_eval(args.eval_tsv)
    train_roles = core.choose_train_roles(train)
    targets, donor_candidates, _ = core.choose_eval_roles(eval_metadata)
    assert_role_manifests(train_roles, targets, donor_candidates)

    donor_rows = read_jsonl(DATA / "matching" / "donor_manifest.jsonl")
    target_ids = {row.story_id for row in targets}
    donor_ids = {str(row["donor_story_id"]) for row in donor_rows}
    if len(target_ids) != 96 or len(donor_ids) != 96 or target_ids & donor_ids:
        raise SystemExit("released target/donor assignment violates the frozen design")

    formation_ids = sorted(row["InputStoryid"] for row in train_roles["formation"])
    development_ids = sorted(
        row["InputStoryid"] for row in train_roles["development_instrument"]
    )
    outputs = {
        "formation_256.jsonl": [
            payload(train_by_id[story][0], TRAIN_SHA, train_by_id[story][1])
            for story in formation_ids
        ],
        "development_instrument_64.jsonl": [
            payload(train_by_id[story][0], TRAIN_SHA, train_by_id[story][1])
            for story in development_ids
        ],
        "confirmation_targets_96.jsonl": [
            payload(eval_by_id[story][0], EVAL_SHA, eval_by_id[story][1])
            for story in sorted(target_ids)
        ],
        "selected_assigned_donors_96.jsonl": [
            payload(eval_by_id[story][0], EVAL_SHA, eval_by_id[story][1])
            for story in sorted(donor_ids)
        ],
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"status": "PASS", "files": {}}
    for name, rows in outputs.items():
        path = args.output_root / name
        write_jsonl(path, rows)
        digest = sha256(path)
        if digest != EXPECTED[name]:
            raise SystemExit(f"reconstructed payload hash mismatch: {name}: {digest}")
        report["files"][name] = {"rows": len(rows), "sha256": digest}
    (args.output_root / "reconstruction_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
