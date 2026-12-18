# Dataset acquisition

Dataset files are downloaded from their authoritative public records rather
than duplicated in this repository. From the repository root, run:

```bash
python scripts/download_datasets.py
```

The downloader verifies the SHA-256 digest of each file used in the submitted
experiments and writes:

- `data/raw/PROMISE-relabeled-NICE.csv` from the
  [NICE Zenodo record](https://doi.org/10.5281/zenodo.14590935), released under
  CC BY 4.0.
- `data/raw/PROMISE_exp.arff` from the public
  [PROMISE_exp source repository](https://github.com/AleksandarMitrevski/se-requirements-classification).

The raw and generated processed files remain ignored by Git. Their original
terms and attribution requirements continue to apply.

## Second multi-label dataset (journal extension)

- `data/raw/ISO25010_hierarchical_processed_requirements.xlsx` and
  `data/raw/ISO25010_taxonomy_nodes.csv` come from *Requirement Classification:
  Hierarchical Multi-Label Transformer Pipeline*, Mendeley Data,
  [doi:10.17632/2k7fkxxwbt.1](https://doi.org/10.17632/2k7fkxxwbt.1), CC BY 4.0
  (zip SHA-256 `a16a4f351a4e63b71bffe8af0d1a465720ae22e378cebbc190fa2dda4008a83e`;
  files taken from `data/4_splitting/` and `taxonomy/`).
- `quantum_re_nfr.datasets.load_iso25010` keeps rows with an NFR (2.x) label,
  drops the PROMISE source and every text that also occurs in NICE, giving
  4,144 requirements (7 ISO characteristics, 10.6 % multi-label) or 4,113
  requirements (27 sub-characteristics with >= 20 rows, 38.4 % multi-label).
