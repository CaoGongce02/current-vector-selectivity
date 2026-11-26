# Reviewer-requested supplementary comparisons

These are post-submission sensitivity comparisons, not replacements for the
paper's original primary families. All five requested settings are reported:
rank 4, 6 and 8 at alpha 0.5; alpha 0.25 and 1.0 at rank 2. The original rank-2,
alpha-0.5 result is reused after an exact execution bridge.

## CPU verification

From the assembled artifact directory:

```bash
python camera_ready_supplement/verify_supplement.py
```

This recomputes the Moral Stories dependence checks (200,000 component draws),
the shuffled comparison (200,000 shared story draws), and the 15 rank/strength
contrasts (10,000 shared story draws). The supplementary families remain
separate from each other and from the original primary results. Accuracy in
the rank grid is descriptive. The verifier checks every added receiver row,
its donor, candidate/prompt hashes, intervention norm and hook count; it also
checks all 4,608 baseline-bridge arm margins and runs synthetic algebra tests.
Temporary outputs are outside the release tree.

## Files and units

`data/rank/runs/sensitivity/<receiver>/<configuration>.jsonl` contains 11,520
rows: five settings × 96 stories × 12 directed paths × two candidate orders.
Each row has `current` and `matched_donor` arms, raw gold margins, correctness,
norms, hook counts and token hashes. It is not a table of independent model
forwards. Six paths and two orders are averaged within each story and system.

`data/rank/runs/bridge/` contains 2,304 rows at the original setting.
`data/rank/runs/extraction/` contains the 192 target/donor T2 differences for
each of five models, with story order and hash metadata. `data/rank/inputs/`
contains six higher-rank alignment states fitted to the 256 original formation
rows and a publication projection of the configuration contract.

`data/shuffled/receiver_rows.jsonl` contains 2,304 four-arm rows. In this file
only, the historical field name `matched_donor` denotes the new shuffled
assignment; `data/shuffled/donor_assignment.jsonl` identifies the actual donor.
The other three arms are checked against the original published run. The
single `run_id` string was replaced with a public identifier; scientific fields
are unchanged. `rebuild_shuffled_assignment.py` regenerates the released
assignment byte-for-byte from the original IDs/labels and seed 2026091701.

`expected/` holds reference JSON/CSV tables. Their public projections omit
private input paths, not numerical results. Original hashes and exact
publication changes are retained in `PUBLICATION_PROVENANCE.json`.

## Re-executing the model comparisons

First reconstruct the four input payloads using
`xstorycloze_end_to_end/reproduction/prepare_inputs.py` and the pinned TSV files.
Obtain the five checkpoint revisions specified in the original public model
registry. Make a writable copy of `execution/vendor/model_registry.json` and
change only local `path` values. All model paths must be under the directory
passed as `--model-root`; model identity hashes remain checked.

Install `requirements-inference.txt` in an isolated environment. These are
direct pins, not a complete transitive lock. The original environment record
remains in the XStoryCloze component. The following wrapper applies the
executed Python-3.12/Transformers-5 compatibility fixes, including the fixed
chat-template date. In the commands below, `/path/to/` denotes user-owned
directories; no shared server or credentials are assumed.

```bash
python camera_ready_supplement/run_xstory_runtime.py \
  --model-root /path/to/checkpoints --registry /path/to/registry.json \
  --stage formation-instrument --export-root /path/to/inputs \
  --stage-output /path/to/stage1

python camera_ready_supplement/run_xstory_runtime.py \
  --model-root /path/to/checkpoints --registry /path/to/registry.json \
  --stage confirmation --export-root /path/to/inputs \
  --stage1-manifest /path/to/stage1/stage1_manifest.json \
  --donor-assignment camera_ready_supplement/data/shuffled/donor_assignment.jsonl \
  --stage-output /path/to/shuffled_run
```

For the rank/strength grid, every invocation below takes these common options:

```text
--work-root /path/to/new_sensitivity_run
--stage1-output /path/to/stage1
--export-root /path/to/inputs
--model-root /path/to/checkpoints
--registry /path/to/registry.json
```

Run `rank_alpha_runner.py prepare` once; run `extract --model MODEL` for each
of `gemma_3_12b_it`, `llama_3_2_3b_instruct`, `qwen3_8b`,
`deepseek_r1_distill_qwen_7b`, and `qwen3_14b`. Then run `bridge --model MODEL`
for all five and `verify-bridge` once. Only after the bridge succeeds, run
`sensitivity --model MODEL` for all five. The script refuses existing output
directories rather than silently repeating or overwriting a run. It uses the
same extraction, mapping and scoring routines as the executed campaign; only
filesystem bindings and public configuration paths were adapted for release.
The bridge checks exact published margins to 1e-5 and fails closed on execution
drift. A different hardware/software environment may fail this identity gate.

The published grid required 1,920 extraction forwards, 9,216 bridge forwards
and 46,080 new-setting forwards. Its BF16 execution is not a high-precision
sensitivity experiment. Packaging validation runs CPU tests and statistical
reconstruction, not a new GPU rerun of the portable execution entry point.
