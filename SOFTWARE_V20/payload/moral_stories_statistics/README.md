# Moral Stories statistical reconstruction

This package reconstructs the released Moral Stories tables and intervals from 4,608 pair-level result rows. It performs no model inference, GPU work, or network access.

Run:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

Expected terminal line:

```text
MORAL_STATISTICS_OK rows=4608 pairs=64 primary=4 secondary=4 full_cells=144
```

`build/reproduction_summary.json` records the reconstructed estimates. The primary script uses 10,000 shared pair-cluster bootstrap draws and checks every value against the released aggregate. `run_all.py` also reconstructs the four reported secondary raw-margin contrasts, validates the donor assignment ledger, checks the 144 full cells, and runs a deterministic synthetic bootstrap test.

The package boundary is statistical reconstruction from released rows. Model-forward reconstruction and unpublished role-selection metadata are outside this subpackage. Model weights and the full Moral Stories payload are not redistributed. The XStoryCloze component provides the public-data-to-inference reproduction chain for the cross-task execution prespecified before its reported receiver outcomes.
