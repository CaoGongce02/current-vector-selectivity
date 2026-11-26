#!/usr/bin/env python3
"""Rebuild the frozen one-to-one donor assignment from the public eval TSV.

The embedding checkpoint and its exact revision are explicit inputs. Numerical
metrics are compared with tolerance; target--donor identities must match
exactly. This command makes no receiver-model calls.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

import role_matcher_core as core


ROOT = Path(__file__).resolve().parents[1]
REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


def load_selected(eval_tsv: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    metadata = []
    rows: dict[str, dict[str, str]] = {}
    with eval_tsv.open("rb") as handle:
        header = handle.readline().rstrip(b"\r\n").decode("ascii")
        if tuple(header.split("\t")) != core.HEADER:
            raise RuntimeError("unexpected evaluation header")
        for line_number, raw in enumerate(handle, start=2):
            meta = core.eval_metadata_from_bytes(raw, line_number)
            metadata.append(meta)
            values = raw.rstrip(b"\r\n").decode("utf-8").split("\t")
            rows[meta.story_id] = dict(zip(core.HEADER, values, strict=True))
    targets, donors, _ = core.choose_eval_roles(metadata)
    return [rows[row.story_id] for row in targets], [rows[row.story_id] for row in donors]


def record(row: dict[str, str], embedding: np.ndarray, norm: float) -> dict[str, object]:
    rendered = core.render(row, core.swap_flag(row["InputStoryid"]))
    return {
        "story_id": row["InputStoryid"],
        "answer": int(row["AnswerRightEnding"]),
        "rendered": rendered,
        "char_length": len(rendered),
        "words": core.word_count(rendered),
        "trigrams": core.trigrams(rendered),
        "embedding": embedding,
        "embedding_norm": norm,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-tsv", type=Path, required=True)
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-mpnet-base-v2",
        help="Hugging Face model ID or a local snapshot directory",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    targets_raw, donors_raw = load_selected(args.eval_tsv)
    rendered = [
        core.render(row, core.swap_flag(row["InputStoryid"]))
        for row in targets_raw + donors_raw
    ]
    model_path = Path(args.embedding_model)
    kwargs = {"device": "cpu", "local_files_only": args.local_files_only}
    if not model_path.exists():
        kwargs["revision"] = REVISION
    model = SentenceTransformer(args.embedding_model, **kwargs)
    raw = np.asarray(
        model.encode(
            rendered,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ),
        dtype=np.float32,
    )
    norms = np.linalg.norm(raw, axis=1)
    embeddings = raw / norms[:, None]
    records = [
        record(row, embeddings[index], float(norms[index]))
        for index, row in enumerate(targets_raw + donors_raw)
    ]
    targets, donors = records[:96], records[96:]

    cost = np.full((96, 256), 1e9, dtype=float)
    for target_index, target in enumerate(targets):
        for donor_index, donor in enumerate(donors):
            if target["answer"] != donor["answer"]:
                continue
            metric = core.edge_metrics(target, donor)
            if bool(metric["accepted"]):
                cost[target_index, donor_index] = float(metric["cost"]) + 1e-9 * (
                    target_index * 256 + donor_index
                )
    row_indices, column_indices = linear_sum_assignment(cost)
    if len(row_indices) != 96 or np.any(cost[row_indices, column_indices] >= 1e8):
        raise SystemExit("the frozen matcher does not admit a complete assignment")

    rebuilt = []
    for target_index, donor_index in zip(row_indices, column_indices, strict=True):
        metric = core.edge_metrics(targets[target_index], donors[donor_index])
        rebuilt.append(
            {
                "target_story_id": targets[target_index]["story_id"],
                "donor_story_id": donors[donor_index]["story_id"],
                "official_answer": targets[target_index]["answer"],
                **{
                    name: float(value)
                    for name, value in metric.items()
                    if name != "accepted"
                },
            }
        )
    rebuilt.sort(key=lambda row: str(row["target_story_id"]))
    released = [
        json.loads(line)
        for line in (ROOT / "data" / "matching" / "donor_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    released_ids = [(row["target_story_id"], row["donor_story_id"]) for row in released]
    rebuilt_ids = [(row["target_story_id"], row["donor_story_id"]) for row in rebuilt]
    if rebuilt_ids != released_ids:
        raise SystemExit("rebuilt donor identities differ from the frozen assignment")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        for row in rebuilt:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": "PASS_EXACT_ASSIGNMENT_IDENTITIES",
                "rows": len(rebuilt),
                "seed": core.SEED,
                "embedding_revision": REVISION,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
