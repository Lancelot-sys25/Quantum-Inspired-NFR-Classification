"""Direction B, step 5: mixed-effects logistic regression for the order effect.

One row per yes/no answer in the AB and BA conditions:
    yes ~ second + C(model) [+ second:C(model)]
          + (1 | item x asked label) + (1 | participant)
'second' = the label was asked as the second question. Random intercepts per
(item, asked label) absorb item content; random intercepts per participant
(model#sample) absorb response tendencies. Fitted with statsmodels'
variational Bayes binomial mixed GLM.

    python scripts/ext_b_mixed.py experiments/direction_b/llm_responses.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

ROOT = Path(__file__).resolve().parents[1]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.condition.isin(["AB", "BA"])].dropna(subset=["value"]).copy()
    d["yes"] = d["value"].astype(int)
    d["second"] = (d["step"] == d.groupby(["participant", "item_id", "condition"])["step"].transform("max")).astype(int)
    d["item_label"] = d["item_id"].astype(str) + ":" + d["asks"].astype(str)
    d["model"] = d["model"].astype(str).str.replace(r"[:.\-]", "_", regex=True)
    return d


def fit(d: pd.DataFrame, formula: str):
    vc = {"item_label": "0 + C(item_label)", "participant": "0 + C(participant)"}
    m = BinomialBayesMixedGLM.from_formula(formula, vc, d)
    return m.fit_vb()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_b"))
    args = p.parse_args()
    d = prepare(pd.concat([pd.read_csv(f) for f in args.inputs], ignore_index=True))
    print(f"{len(d)} answers, {d.item_label.nunique()} item-labels, {d.participant.nunique()} participants")
    assert d.groupby(["participant", "item_id", "condition"]).second.sum().eq(1).all()

    rows = []

    def record(scope, res):
        names = res.model.exog_names
        for i, n in enumerate(names):
            if "second" in n:
                mu, sd = res.fe_mean[i], res.fe_sd[i]
                rows.append({"scope": scope, "term": n, "logit": mu, "sd": sd, "lo": mu - 1.96 * sd, "hi": mu + 1.96 * sd,
                             "odds_ratio": np.exp(mu)})
                print(f"{scope:32s} {n:28s} {mu:+.3f} [{mu - 1.96 * sd:+.3f}, {mu + 1.96 * sd:+.3f}]  OR {np.exp(mu):.2f}")

    record("all pairs, all models", fit(d, "yes ~ second + C(model) + C(pair)"))
    for pair, g in d.groupby("pair"):
        record(pair, fit(g, "yes ~ second + C(model)"))
    # per-model slopes: separate fits keep the random-effect structure simple
    for model, g in d.groupby("model"):
        record(f"model {model}", fit(g, "yes ~ second + C(pair)"))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(Path(args.out) / "mixed_order_effect.csv", index=False)


if __name__ == "__main__":
    main()
