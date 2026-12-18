"""Direction B, step 4: item-level model comparison.

The pooled fits in ext_b_analysis.py give one quantum state per label pair,
although every requirement (item) clearly has its own state. Here every item i
gets its own parameters and the label pair shares the measurement structure:

  quantum_item         theta_i per item; projector angles phi_A, phi_B shared   (n + 2)
  indep_item           P(A)_i, P(B)_i, answers independent, no order effect     (2n)
  indep_item_order     indep_item + shared logit shift for the label asked
                       second (delta_A, delta_B)                                (2n + 2)
  classical_item       one joint distribution per item for both orders          (3n)
  saturated_item       one joint distribution per item and order                (6n)

Cells per order are [yy, yn, ny, nn] in terms of (A answer, B answer).

    python scripts/ext_b_itemfit.py experiments/direction_b/llm_responses.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit

from ext_b_analysis import joint_answers, quantum_cells

ROOT = Path(__file__).resolve().parents[1]


def item_counts(j: pd.DataFrame) -> np.ndarray:
    """(n_items, 2, 4): order AB/BA x cells."""
    out = []
    for _, g in j.groupby("item_id"):
        row = []
        for order in ("AB", "BA"):
            s = g[g.condition == order]
            row.append([((s.a == 1) & (s.b == 1)).sum(), ((s.a == 1) & (s.b == 0)).sum(),
                        ((s.a == 0) & (s.b == 1)).sum(), ((s.a == 0) & (s.b == 0)).sum()])
        out.append(row)
    return np.asarray(out, dtype=float)


def ll(counts, probs):
    return float((counts * np.log(np.clip(probs, 1e-12, 1))).sum())


def fit_quantum(C: np.ndarray, starts: int = 12, seed: int = 0) -> float:
    grid = np.linspace(0, np.pi, 1441)[:-1]  # theta step 0.125 degree

    def profile(phis):
        # profile likelihood: best theta per item on the grid (vectorised over items and grid)
        ab, ba = quantum_cells(grid, *phis)  # (4, G) each
        L = C[:, 0, :] @ np.log(np.clip(ab, 1e-12, 1)) + C[:, 1, :] @ np.log(np.clip(ba, 1e-12, 1))  # (n, G)
        return float(L.max(axis=1).sum())

    rng = np.random.default_rng(seed)
    best = -np.inf
    for start in rng.uniform(0, np.pi, size=(starts, 2)):
        res = optimize.minimize(lambda p: -profile(p), start, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-3})
        best = max(best, -res.fun)
    return best


def indep_cells(pa, pb):
    return np.array([pa * pb, pa * (1 - pb), (1 - pa) * pb, (1 - pa) * (1 - pb)])


def fit_indep(C: np.ndarray, order_shift: bool) -> float:
    n = len(C)

    def nll(p):
        la, lb = p[:n], p[n:2 * n]
        da, db = (p[2 * n], p[2 * n + 1]) if order_shift else (0.0, 0.0)
        total = 0.0
        for i, c in enumerate(C):
            # AB: A first (no shift), B second (shift db); BA: B first, A second (shift da)
            total += ll(c[0], indep_cells(expit(la[i]), expit(lb[i] + db)))
            total += ll(c[1], indep_cells(expit(la[i] + da), expit(lb[i])))
        return -total

    p0 = np.zeros(2 * n + (2 if order_shift else 0))
    res = optimize.minimize(nll, p0, method="L-BFGS-B")
    return -res.fun


def fit_all(C: np.ndarray) -> pd.DataFrame:
    n = len(C)
    N = C.sum()
    tot = C.sum(1)
    rows = [
        ("quantum_item", n + 2, fit_quantum(C)),
        ("indep_item", 2 * n, fit_indep(C, False)),
        ("indep_item_order", 2 * n + 2, fit_indep(C, True)),
        ("classical_item", 3 * n, sum(ll(t, t / max(t.sum(), 1)) for t in tot)),
        ("saturated_item", 6 * n, sum(ll(c[o], c[o] / max(c[o].sum(), 1)) for c in C for o in (0, 1))),
    ]
    f = pd.DataFrame(rows, columns=["model", "params", "loglik"])
    f["aic"] = 2 * f.params - 2 * f.loglik
    f["bic"] = np.log(N) * f.params - 2 * f.loglik
    f["n_items"], f["n_obs"] = n, int(N)
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_b"))
    args = p.parse_args()
    df = pd.concat([pd.read_csv(f) for f in args.inputs], ignore_index=True)
    df = df.dropna(subset=["value"])
    groups = {"llm_all": df}
    for m, g in df.groupby("model"):
        groups[f"llm:{m}"] = g
    frames = []
    for name, g in groups.items():
        j = joint_answers(g)
        for pair, jp in j.groupby("pair"):
            f = fit_all(item_counts(jp))
            f.insert(0, "pair", pair)
            f.insert(0, "group", name)
            frames.append(f)
            best = f.loc[f.bic.idxmin(), "model"]
            print(f"{name:20s} {pair:32s} best BIC: {best}")
    res = pd.concat(frames, ignore_index=True)
    out = Path(args.out)
    res.to_csv(out / "item_level_model_comparison.csv", index=False)
    wins = res.loc[res.groupby(["group", "pair"]).bic.idxmin()]
    print("\nBIC winners:\n", wins.model.value_counts().to_string())
    winsa = res.loc[res.groupby(["group", "pair"]).aic.idxmin()]
    print("\nAIC winners:\n", winsa.model.value_counts().to_string())
    pooled = res[res.group == "llm_all"].pivot(index="pair", columns="model", values="bic").round(1)
    print("\nllm_all BIC:\n", pooled.to_string())


if __name__ == "__main__":
    main()
