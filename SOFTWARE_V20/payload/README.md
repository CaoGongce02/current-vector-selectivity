# Camera Ready reproducibility material — V19

This material accompanies *Auditing Current-Vector Selectivity in Cross-Model
Residual Transfer*. The Software and Data archives are complementary parts of
one version. Their top-level `SPLIT_CONTRACT.json` files must match.

## Verify without a GPU or network

From the extracted Software directory:

```bash
python verify_with_data.py --data-root ../DATA_V19
```

The wrapper verifies exact archive membership and SHA-256 identities, assembles
the two payloads in a temporary directory, then executes the combined verifier.
Use Python 3.12 and NumPy (the executed supplementary analysis used NumPy 2.2.6).
No checkpoints, account credentials, dataset downloads or model forwards are
required for these offline checks. The artifact is not modified by verification.

## Components and scope

* `moral_stories_statistics/`: reconstructs the original Moral Stories tables
  and sensitivity summaries from the released rows. It is not a complete
  Moral Stories model-inference pipeline.
* `xstorycloze_end_to_end/`: public dataset/checkpoint identities, role selection,
  donor assignment, prompt/tokenization specification, model-execution source,
  all 2,304 original receiver rows, and statistical reconstruction. Running the
  model pipeline additionally requires the upstream datasets, licensed weights
  and a suitable GPU.
* `camera_ready_supplement/`: the reviewer-requested donor-dependence analyses,
  answer-stratified shuffled-donor comparison, and five rank/strength settings.
  It supplies the 2,304 shuffled rows, 11,520 new-configuration rows, 2,304
  baseline-bridge rows, extraction caches, six higher-rank alignment states,
  public execution adapters, analysis code and reference results. Its README
  separates CPU verification from model execution.

The combined verifier reconstructs original and supplementary statistics, runs
algebra/negative tests, checks exact baseline agreement and verifies that the
payload has not changed. It does not independently rerun neural inference.
Publication portability changes are documented in
`camera_ready_supplement/PUBLICATION_PROVENANCE.json`.

Historical filenames containing `v7` identify retained, byte-bound original
assets, not a different manuscript release. They have not been silently
renamed inside their scientific hash chains.

## License and data provenance

See `LICENSE` and `THIRD_PARTY_NOTICES.md`. Author-written code is provided under
the included MIT license. Dataset text, checkpoint weights and third-party code
retain their respective licenses. Model weights are not included. The pinned
XStoryCloze mirror is documented rather than claimed to be byte-identical to
the original Rochester distribution.
