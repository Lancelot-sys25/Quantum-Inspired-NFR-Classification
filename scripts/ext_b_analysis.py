"""Direction B, step 3: test whether NFR judgments violate classical probability.

Input: one or more long-format CSV files with columns
    participant, source (human|llm), model (optional), item_id, pair,
    condition (AB|BA|CONJ), step, asks, value
(llm_responses.csv is produced by ext_b_llm_survey.py; human answers exported
from the form tool must be converted to the same columns, see README.md).

Analyses per source group and label pair
---------------------------------------
1. Order effect: P(yes to A | A asked first) vs P(yes to A | A asked second),
   same for B; participant-cluster bootstrap 95% CI.
2. QQ equality (Wang & Busemeyer, 2013): q = [p(yy)+p(nn)]_AB - [p(yy)+p(nn)]_BA.
   Any 2-outcome quantum model with Lüders projections predicts q = 0 while
   allowing order effects; a classical model without order effects predicts
   zero order effect.
3. Model comparison on the 8 cells (AB and BA joint answers):
     classical  - one joint distribution for both orders (3 free parameters)
     quantum    - 2-D real state and two rank-1 projectors (3 parameters)
     saturated  - separate distributions per order (6 parameters)
   reported with log-likelihood, AIC and BIC.
4. Conjunction: rate of r(A and B) > min(r(A), r(B)) (conjunction fallacy) and
   one-sided Wilcoxon test of r(A and B) - min(r(A), r(B)).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- data
def joint_answers(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (participant, item, condition in AB/BA) with answers a, b."""
    seq = df[df.condition.isin(["AB", "BA"])].copy()
    seq["label_a"] = seq.pair.str.split("|").str[0]
    seq["role"] = np.where(seq.asks == seq.label_a, "a", "b")
    wide = seq.pivot_table(index=["participant", "item_id", "pair", "condition"], columns="role", values="value", aggfunc="first")
    return wide.dropna().astype(int).reset_index()


def cell_counts(j: pd.DataFrame) -> dict[str, np.ndarray]:
    """counts[order] = [yy, yn, ny, nn] in terms of (A answer, B answer)."""
    out = {}
    for order in ("AB", "BA"):
        s = j[j.condition == order]
        out[order] = np.array([((s.a == 1) & (s.b == 1)).sum(), ((s.a == 1) & (s.b == 0)).sum(),
                               ((s.a == 0) & (s.b == 1)).sum(), ((s.a == 0) & (s.b == 0)).sum()], dtype=float)
    return out


# ---------------------------------------------------------------- models
def quantum_cells(theta, alpha, beta):
    """2-D real quantum model. Returns probabilities for AB and BA orders,
    each as [yy, yn, ny, nn] in terms of (A answer, B answer)."""
    ca, sa = np.cos(theta - alpha) ** 2, np.sin(theta - alpha) ** 2
    cb, sb = np.cos(theta - beta) ** 2, np.sin(theta - beta) ** 2
    c, s = np.cos(alpha - beta) ** 2, np.sin(alpha - beta) ** 2
    ab = np.array([ca * c, ca * s, sa * s, sa * c])          # A first, then B
    ba = np.array([cb * c, sb * s, cb * s, sb * c])          # B first, then A (cells in (A, B) terms)
    return ab, ba


def loglik(counts, probs):
    probs = np.clip(probs, 1e-12, 1)
    return float((counts * np.log(probs)).sum())


def fit_models(counts: dict[str, np.ndarray]) -> pd.DataFrame:
    n = counts["AB"].sum() + counts["BA"].sum()
    total = counts["AB"] + counts["BA"]
    rows = []
    # classical, order independent
    ll = loglik(total, total / max(total.sum(), 1))
    rows.append(("classical", 3, ll))
    # saturated, order dependent
    ll = sum(loglik(counts[o], counts[o] / max(counts[o].sum(), 1)) for o in ("AB", "BA"))
    rows.append(("saturated_order_dependent", 6, ll))
    # quantum 2-D
    best = -np.inf
    rng = np.random.default_rng(0)
    for start in rng.uniform(0, np.pi, size=(40, 3)):
        res = optimize.minimize(lambda p: -sum(loglik(counts[o], q) for o, q in zip(("AB", "BA"), quantum_cells(*p))), start, method="Nelder-Mead")
        best = max(best, -res.fun)
    rows.append(("quantum_2d", 3, best))
    frame = pd.DataFrame(rows, columns=["model", "params", "loglik"])
    frame["aic"] = 2 * frame.params - 2 * frame.loglik
    frame["bic"] = np.log(max(n, 1)) * frame.params - 2 * frame.loglik
    return frame


# ---------------------------------------------------------------- tests
def order_and_qq(j: pd.DataFrame, n_boot: int, seed: int) -> dict:
    def stats_of(s):
        ab, ba = s[s.condition == "AB"], s[s.condition == "BA"]
        if len(ab) == 0 or len(ba) == 0:
            return dict(order_a=np.nan, order_b=np.nan, qq=np.nan)
        return dict(
            order_a=ab.a.mean() - ba.a.mean(),            # A first minus A second
            order_b=ba.b.mean() - ab.b.mean(),            # B first minus B second
            qq=((ab.a == ab.b).mean()) - ((ba.a == ba.b).mean()),
        )

    point = stats_of(j)
    rng = np.random.default_rng(seed)
    people = j.participant.unique()
    groups = {p: g for p, g in j.groupby("participant")}
    boots = []
    for _ in range(n_boot):
        sample = pd.concat([groups[p] for p in rng.choice(people, size=len(people), replace=True)])
        boots.append(stats_of(sample))
    boots = pd.DataFrame(boots)
    out = {"n_responses": len(j), "n_participants": len(people)}
    for key, value in point.items():
        lo, hi = np.nanpercentile(boots[key], [2.5, 97.5]) if len(boots) else (np.nan, np.nan)
        out[key] = value
        out[f"{key}_ci_low"], out[f"{key}_ci_high"] = lo, hi
    # simple two-proportion z test for the order effect of A (ignores clustering; CI above does not)
    ab, ba = j[j.condition == "AB"], j[j.condition == "BA"]
    if len(ab) and len(ba):
        p = (ab.a.sum() + ba.a.sum()) / (len(ab) + len(ba))
        se = np.sqrt(p * (1 - p) * (1 / len(ab) + 1 / len(ba))) or np.nan
        out["order_a_z_p"] = 2 * stats.norm.sf(abs(point["order_a"] / se))
    return out


def conjunction(df: pd.DataFrame) -> pd.DataFrame:
    c = df[df.condition == "CONJ"].copy()
    if c.empty:
        return pd.DataFrame()
    c["label_a"] = c.pair.str.split("|").str[0]
    c["role"] = np.where(c.asks.str.contains("&"), "ab", np.where(c.asks == c.label_a, "a", "b"))
    w = c.pivot_table(index=["participant", "item_id", "pair"], columns="role", values="value", aggfunc="first").dropna().reset_index()
    w["excess"] = w.ab - np.minimum(w.a, w.b)
    rows = []
    for pair, g in list(w.groupby("pair")) + [("ALL", w)]:
        try:
            p = stats.wilcoxon(g.excess, alternative="greater").pvalue if (g.excess != 0).any() else 1.0
        except ValueError:
            p = np.nan
        rows.append({"pair": pair, "n": len(g), "fallacy_rate": (g.excess > 0).mean(),
                     "mean_excess": g.excess.mean(), "wilcoxon_p_greater": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def analyse(df: pd.DataFrame, name: str, n_boot: int, seed: int) -> tuple[list[dict], list[pd.DataFrame], pd.DataFrame]:
    j = joint_answers(df)
    order_rows, fits = [], []
    for pair, g in list(j.groupby("pair")) + [("ALL", j)]:
        order_rows.append({"group": name, "pair": pair, **order_and_qq(g, n_boot, seed)})
        if pair != "ALL":
            f = fit_models(cell_counts(g))
            f.insert(0, "pair", pair)
            f.insert(0, "group", name)
            fits.append(f)
    conj = conjunction(df)
    if not conj.empty:
        conj.insert(0, "group", name)
    return order_rows, fits, conj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_b"))
    args = p.parse_args()
    df = pd.concat([pd.read_csv(f) for f in args.inputs], ignore_index=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "model" not in df:
        df["model"] = np.nan

    groups = {"human": df[df.source == "human"], "llm_all": df[df.source == "llm"]}
    for model, g in df[df.source == "llm"].groupby("model"):
        groups[f"llm:{model}"] = g

    order_rows, fits, conjs = [], [], []
    for name, g in groups.items():
        if g.empty:
            continue
        o, f, c = analyse(g, name, args.bootstrap, args.seed)
        order_rows += o
        fits += f
        if not c.empty:
            conjs.append(c)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    order = pd.DataFrame(order_rows).round(4)
    fit = pd.concat(fits).round(3) if fits else pd.DataFrame()
    conj = pd.concat(conjs).round(4) if conjs else pd.DataFrame()
    order.to_csv(out / "order_effects_qq.csv", index=False)
    fit.to_csv(out / "model_comparison.csv", index=False)
    conj.to_csv(out / "conjunction.csv", index=False)
    lines = ["# Direction B - classical vs quantum probability", "",
             "## Order effects and QQ equality", "", order.to_markdown(index=False), "",
             "## Model comparison (lower AIC/BIC is better)", "", fit.to_markdown(index=False) if len(fit) else "_no data_", "",
             "## Conjunction judgments", "", conj.to_markdown(index=False) if len(conj) else "_no data_", ""]
    (out / "ext_b_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
