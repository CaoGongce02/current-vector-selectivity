# XStoryCloze-English 96-target reproduction artifact

The package exposes the complete chain used by the paper:

`pinned public snapshot -> deterministic roles -> frozen one-to-one donor assignment -> rank-2 alignment -> receiver intervention -> 2,304 rows -> simultaneous inference`.

## Immediate offline verification

```bash
python verify/verify_reproduction_chain.py
python verify/verify_artifact_release.py
python smoke/run_smoke.py
```

The first command validates the released target/donor identities and full
result grid, then recomputes all files in `expected_output_v7/` from
`data/results/confirmation_rows_public.jsonl`.

`data/tokenization/stage2_tokenizer_audit_public.jsonl` releases all 2,880
executed prompt/tokenization audit records. It fixes the per-model chat
template, rendered-prompt and candidate-token hashes and verifies zero
truncations at the 512-token limit.

## Rebuild exact benchmark inputs

Obtain the two TSV files at the pinned mirror revision in
`data/PROVENANCE.json`, then run `reproduction/prepare_inputs.py`. Exact SHA-256
equality is required for all four reconstructed payload files. The artifact
also provides `reproduction/rebuild_matching.py`, the role/matcher seed, the
256-candidate bank IDs, the exact embedding revision, and the released 96-row
assignment.

## Execute the model pipeline

Use the checkpoint repositories and exact revisions in
`reproduction/public_model_registry.json`, update only the local `path` fields
in `execution/vendor/model_registry.json`, and run:

```bash
python execution/scripts/run_reproduction.py \
  --stage formation-instrument \
  --export-root /path/to/reconstructed_inputs \
  --stage-output /path/to/stage1_output

python execution/scripts/run_reproduction.py \
  --stage confirmation \
  --export-root /path/to/reconstructed_inputs \
  --stage1-manifest /path/to/stage1_manifest.json \
  --donor-assignment data/matching/donor_assignment_id_only.jsonl \
  --stage-output /path/to/stage2_output
```

Model weights are not redistributed; the three ungated and two gated
checkpoints remain under their upstream licenses. The executed BF16 environment
and post-forward FP32 logit cast are recorded in `environment_lock.json`.
