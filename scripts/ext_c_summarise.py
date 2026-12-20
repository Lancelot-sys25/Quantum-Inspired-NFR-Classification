"""Direction C, review addition: pool the multi-seed CPU re-run
(reports/ext_c/rerun/nice_Qwen2.5-0.5B_s*_folds.csv) and compare heads.

Each seed is a different 5-fold partition and initialisation, so the pooled
data are a 3x5 repeated cross-validation; the Bayesian correlated t-test uses
rho = 1/5 (Nadeau-Bengio), ROPE 0.01, as in Direction A.

    python scripts/ext_c_summarise.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quantum_re_nfr.stats import correlated_bayesian_ttest

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT / "reports" / "ext_c" / "rerun"
METRICS = ["macro_f1", "micro_f1", "macro_ap", "lrap", "ece", "ece_platt", "eraser_comp", "eraser_suff"]
LOWER_IS_BETTER = {"ece", "ece_platt", "eraser_suff"}
PAIRS = [("born_logit", "linear"), ("cosine", "linear"), ("born_logit", "cosine"), ("born", "linear")]


def main():
    frames = [pd.read_csv(f) for f in sorted(RERUN.glob("nice_Qwen2.5-0.5B_s*_folds.csv"))]
    res = pd.concat(frames, ignore_index=True)
    cols = [c for c in res.columns if c not in ("seed", "fold", "head", "threshold")]
    summ = res.groupby("head")[cols].agg(["mean", "std", "count"]).round(4)
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(RERUN / "summary_all_seeds.csv")
    print(res.groupby("head").seed.unique())
    print(res.groupby("head")[cols].mean().round(4).T.to_string())
    rows = []
    for a, b in PAIRS:
        if a not in res["head"].values or b not in res["head"].values:
            continue
        pa = res[res["head"] == a].set_index(["seed", "fold"])
        pb = res[res["head"] == b].set_index(["seed", "fold"])
        idx = pa.index.intersection(pb.index)
        for m in METRICS:
            d = (pa.loc[idx, m] - pb.loc[idx, m]).to_numpy()
            if m in LOWER_IS_BETTER:
                d = -d  # positive = a better
            t = correlated_bayesian_ttest(d, 1 / 5, 0.01)
            rows.append({"a": a, "b": b, "metric": m, "n": len(d), "mean_a": pa.loc[idx, m].mean(),
                         "mean_b": pb.loc[idx, m].mean(), **{k: float(v) for k, v in t.items()}})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RERUN / "bayes_heads_all_seeds.csv", index=False)
    print(out[["a", "b", "metric", "n", "mean_a", "mean_b", "p_a_better", "p_rope", "p_b_better"]].to_string(index=False))


if __name__ == "__main__":
    main()
