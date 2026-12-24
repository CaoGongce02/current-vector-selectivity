# Auditing Current-Vector Selectivity in Cross-Model Residual Transfer

Findings of EACL 2027 · [Paper](https://arxiv.org/abs/2611.38621) · [PDF](https://arxiv.org/pdf/2611.38621)

- `SOFTWARE_V20/`: analysis, inference, input-reconstruction and validation code, environment pins, licenses, and the
  verification entry point. Start with `SOFTWARE_V20/README.md`.
- `DATA_V20/`: the released observations and reproducibility metadata (Moral Stories pair rows and donor assignments;
  XStoryCloze role/row IDs, one-to-one assignment and receiver rows; the rank/strength and shuffled-donor comparisons).
  See `DATA_V20/README.md` for the schema.

Offline check (CPU only, Python 3.12 with NumPy), from `SOFTWARE_V20/`:

```bash
python verify_with_data.py --data-root ../DATA_V20
```

It validates both packages and their hashes and reconstructs the paper's statistics; it does not download checkpoints
or run model forwards. Full XStoryCloze execution needs the five upstream checkpoints under their own licenses. Both
packages are hash-bound (`ARCHIVE_CONTENTS.json`, `SPLIT_CONTRACT.json`): keep their files unchanged.

Licenses: see `SOFTWARE_V20/LICENSE`, `DATA_V20/LICENSE` and the `THIRD_PARTY_NOTICES.md` files. Dataset and checkpoint
terms of the upstream sources still apply.

## Citation

```bibtex
@inproceedings{current-vector-selectivity-2027,
  title     = {Auditing Current-Vector Selectivity in Cross-Model Residual Transfer},
  author    = {Xie, Jiawei and Cao, Gongce and Lu, Enmeng and Chen, Yu and Peng, Yuxuan and Lyu, Mingyang and Fan, Jinyu and Yang, Shuai and Wang, Zhengqi and Zeng, Yi},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027}
}
```
