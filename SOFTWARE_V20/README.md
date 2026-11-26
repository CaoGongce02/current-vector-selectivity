# V20 Software Supplement

Executable code for *Auditing Current-Vector Selectivity in Cross-Model Residual
Transfer*, Camera Ready revision. This archive contains analysis, inference,
input-reconstruction and validation code, direct environment pins, licenses,
and the companion-Data verification entry point.

The paper's original statistical chains and the reviewer-requested Moral
Stories dependence, XStoryCloze shuffled-donor, and five rank/strength
comparisons are all included. Historical `v7` filenames are retained inside
the original hash-bound components; this is the V20 publication bundle.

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
