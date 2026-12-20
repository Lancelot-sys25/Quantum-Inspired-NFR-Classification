"""Direction A, review addition: pairwise Bayesian correlated t-tests between
any two models of the re-run (reports/ext_a/rerun), for every configuration.

ext_a_run.py only compares every model with dm_k3_iso. The paper also needs,
e.g., projector vs logistic regression, projector vs ISO-augmented logistic
regression and k=3 vs k=1. Same test, same correction (rho = test fraction),
same ROPE as ext_a_run.py.

    python scripts/ext_a_pairwise.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from quantum_re_nfr.stats import correlated_bayesian_ttest

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT / "reports" / "ext_a" / "rerun"

PAIRS = [
    ("dm_k3_iso", "fisat_hybrid_tfidf"),
    ("dm_k3_iso", "dm_k1_fisat"),
    ("dm_k3_iso", "emb_logreg"),
    ("dm_k3_iso_projector", "emb_logreg"),
    ("dm_k3_iso_projector", "emb_logreg_iso"),
    ("dm_k3_iso_projector", "emb_svm"),
    ("dm_k3_iso_projector", "dm_k3_data_projector"),
    ("dm_k3_iso_projector", "dm_k3_iso"),
    ("dm_k3_iso_projector", "setfit"),
    ("dm_k3_iso_projector", "iso_cosine_platt"),
    ("dm_k3_iso", "dm_k1_iso"),
    ("dm_k5_iso", "dm_k3_iso"),
    ("dm_k3_iso", "dm_k3_data"),
    ("emb_logreg_iso", "emb_logreg"),
    ("emb_logreg", "emb_logreg_tuned"),
    ("emb_svm", "emb_svm_tuned"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rope", type=float, default=0.01)
    p.add_argument("--out", default=str(RERUN / "pairwise_bayes.csv"))
    args = p.parse_args()
    rows = []
    for f in sorted(RERUN.glob("*_folds.csv")):
        tag = f.name[: -len("_folds.csv")]
        if "setfit_from_gpu" in tag:
            continue
        res = pd.read_csv(f)
        if "setfit" not in res.model.values and tag.startswith("nice_fewshot"):
            s = RERUN / "nice_fewshot_setfit_from_gpu_run_folds.csv"  # identical splits, see README
            if s.exists():
                sf = pd.read_csv(s)
                res = pd.concat([res, sf[sf.model == "setfit"]], ignore_index=True)
        fewshot = "shots" in res.columns and res["shots"].notna().any()
        keys = ["shots", "repeat"] if fewshot else ["repeat", "fold"]
        groups = list(res.groupby("shots")) if fewshot else [(None, res)]
        for shots, sub in groups:
            pivot = sub.pivot_table(index=[k for k in keys if k != "shots"], columns="model", values="macro_f1")
            frac = sub["n_test"].mean() / (sub["n_train"].mean() + sub["n_test"].mean())
            for a, b in PAIRS:
                if a not in pivot or b not in pivot:
                    continue
                d = (pivot[a] - pivot[b]).dropna().to_numpy()
                t = correlated_bayesian_ttest(d, frac, args.rope)
                rows.append({"config": tag, "shots": shots, "a": a, "b": b,
                             **{k: round(float(v), 4) for k, v in t.items()}})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
