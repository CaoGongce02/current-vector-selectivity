# V20 Data Supplement

Companion observations and reproducibility metadata for Software V20.

## Content and schema

* `payload/moral_stories_statistics/data/results/`: 4,608 released pair rows,
  donor assignment ledgers and full cells; supports statistical reconstruction.
* `payload/xstorycloze_end_to_end/data/`: public role/row IDs, exact one-to-one
  assignment, tokenization audits and 2,304 original four-arm receiver rows.
* `payload/camera_ready_supplement/data/rank/`: 11,520 new-configuration rows,
  2,304 original-setting bridge rows, extraction caches and six alignment states.
* `payload/camera_ready_supplement/data/shuffled/`: 96 shuffled donor IDs and
  2,304 new four-arm receiver rows. The historical `matched_donor` field in
  this particular outcome file denotes the shuffled assignment.
* `expected/`, `build/` and `paper_outputs/` subdirectories contain reference
  statistics and figure values, not additional independent observations.

JSONL is one UTF-8 JSON object per row; CSV has a header; NPZ arrays load with
`allow_pickle=False`. Receiver rows identify story, system, sender, receiver,
presentation order and arm. Arms contain gold margins, correctness, complete
and injected norms, and prompt/candidate hashes. Statistical units are stories,
not individual rows or forwards. The supplement README describes aggregation,
all five settings and the separately defined inferential families.

Target/donor IDs permit reconstruction from the pinned public dataset files.
The source dataset and checkpoint licenses still apply. This archive contains
no checkpoints or full gated benchmark dump. Dataset examples retained in the
original Moral Stories audit remain under the upstream dataset terms.

Extract both archives into sibling directories and keep their names. With
Python 3.12 and NumPy available, run from `SOFTWARE_V20/`:

```bash
python verify_with_data.py --data-root ../DATA_V20
```

This is an offline, CPU-only check: it validates both archives, all payload
hashes, original and supplementary statistical reconstructions, and synthetic
tests. It does not download data or checkpoints or execute model forwards.
For a persistent combined directory, add `--materialize ../assembled_V20`;
the directory must not already exist. Then read its root README and
`camera_ready_supplement/README.md` for the model-execution commands.

`SPLIT_CONTRACT.json` must match between Software and Data. A missing file,
changed hash, extra file, or mismatched version fails verification. Each
archive also has an `ARCHIVE_CONTENTS.json` manifest covering its own README,
licenses, entry point and payload. See the top-level `LICENSE` and
`THIRD_PARTY_NOTICES.md` for original and upstream terms. Checkpoint weights
are not distributed. The public XStoryCloze mirror is pinned; identity to the
original Rochester bytes is not asserted.
