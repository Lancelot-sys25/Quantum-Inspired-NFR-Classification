"""Direction B, step 6: robustness checks requested in review.

1. design      : actual number of items per (pair, gold group) in items.csv.
2. conjunction : the observed conjunction-"fallacy" rate is compared with an
                 exchangeability null. If the three ratings of one dialogue
                 (A, B, A&B) were exchangeable (no special status for the
                 conjunction), the expected rate of r(A&B) > min(r(A), r(B)) is
                 the share of the 3! assignments of the three observed values in
                 which the value put in the A&B slot exceeds the minimum of the
                 other two (ties handled exactly). For three distinct values this
                 is 2/3. Cluster (participant) bootstrap CIs.
3. qq_tost     : two one-sided tests (TOST) for the QQ statistic with
                 equivalence bounds +-0.05, via the 90% participant-cluster
                 bootstrap CI (equivalent if the 90% CI lies inside the bounds).
4. implied_q   : q predicted by the fitted classical indep_item_order model
                 (independent answers + shift for the label asked second),
                 compared with the observed q. If the classical model also
                 predicts q ~ 0, q ~ 0 does not discriminate the two accounts.
5. quantum_3d  : a less restrictive quantum model: per-item real state in R^3
                 (2 parameters) and two shared rank-1 projectors in R^3
                 (4 parameters), 2n + 4 parameters, comparable to
                 indep_item_order (2n + 2).
6. recovery    : parameter-recovery simulation. Data with the design and sample
                 size of each pooled pair are simulated from (a) the fitted
                 quantum_item model and (b) the fitted indep_item_order model;
                 all item-level models are refitted and the BIC winner recorded.

    python scripts/ext_b_robustness.py experiments/direction_b/llm_responses.csv --tag original
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit

from ext_b_analysis import joint_answers, quantum_cells
from ext_b_itemfit import fit_all, indep_cells, item_counts, ll

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ 1 design
def design_table() -> pd.DataFrame:
    items = pd.read_csv(ROOT / "experiments" / "direction_b" / "items.csv")
    return items.groupby(["pair", "group"]).size().unstack(fill_value=0).reset_index()


# ------------------------------------------------------------- 2 conjunction
def conj_wide(df: pd.DataFrame) -> pd.DataFrame:
    c = df[df.condition == "CONJ"].copy()
    c["label_a"] = c.pair.str.split("|").str[0]
    c["role"] = np.where(c.asks.str.contains("&"), "ab", np.where(c.asks == c.label_a, "a", "b"))
    w = c.pivot_table(index=["participant", "model", "item_id", "pair"], columns="role", values="value", aggfunc="first")
    return w.dropna().reset_index()


def exchangeable_rate(a, b, ab) -> np.ndarray:
    """Expected P(slot_ab > min(slot_a, slot_b)) over the 6 assignments of the three values."""
    vals = np.stack([a, b, ab], axis=1)
    out = np.zeros(len(vals))
    for perm in itertools.permutations(range(3)):
        v = vals[:, perm]
        out += (v[:, 2] > np.minimum(v[:, 0], v[:, 1]))
    return out / 6


def conjunction_null(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    w = conj_wide(df)
    w["fallacy"] = (w.ab > np.minimum(w.a, w.b)).astype(float)
    w["null"] = exchangeable_rate(w.a.to_numpy(), w.b.to_numpy(), w.ab.to_numpy())
    w["above_max"] = (w.ab > np.maximum(w.a, w.b)).astype(float)
    w["excess"] = w.ab - np.minimum(w.a, w.b)
    rng = np.random.default_rng(seed)
    rows = []
    scopes = [("ALL", "ALL", w)] + [("pair", p, g) for p, g in w.groupby("pair")] + [("model", m, g) for m, g in w.groupby("model")]
    for kind, name, g in scopes:
        groups = [x for _, x in g.groupby("participant")]
        diffs = []
        for _ in range(n_boot):
            s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            diffs.append(s.fallacy.mean() - s.null.mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"scope": kind, "name": name, "n": len(g), "fallacy_rate": g.fallacy.mean(),
                     "exchangeable_null_rate": g.null.mean(), "difference": g.fallacy.mean() - g.null.mean(),
                     "diff_ci_low": lo, "diff_ci_high": hi, "rate_above_max": g.above_max.mean(),
                     "mean_excess": g.excess.mean(), "share_ties_any": float(((g.a == g.b) | (g.a == g.ab) | (g.b == g.ab)).mean())})
    return pd.DataFrame(rows)


def missing_bounds(raw: pd.DataFrame) -> pd.DataFrame:
    """Worst/best-case bounds on the conjunction-fallacy rate when CONJ trials
    with an unparseable rating are counted as non-fallacies (lower) or as
    fallacies (upper), instead of being dropped."""
    c = raw[raw.condition == "CONJ"].copy()
    c["label_a"] = c.pair.str.split("|").str[0]
    c["role"] = np.where(c.asks.str.contains("&"), "ab", np.where(c.asks == c.label_a, "a", "b"))
    w = c.set_index(["participant", "model", "item_id", "pair", "role"])["value"].unstack("role").reset_index()
    complete = w[["a", "b", "ab"]].notna().all(axis=1)
    fal = (w.ab > np.minimum(w.a, w.b)).astype(float)
    rows = []
    for kind, name, idx in [("ALL", "ALL", w.index)] + [("model", m, g.index) for m, g in w.groupby("model")]:
        cm, f = complete.loc[idx], fal.loc[idx]
        n, nm = len(idx), int((~cm).sum())
        rows.append({"scope": kind, "name": name, "trials": n, "incomplete": nm,
                     "rate_dropped": f[cm].mean(), "rate_lower": f.where(cm, 0).mean(), "rate_upper": f.where(cm, 1).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3 qq tost
def qq_of(s: pd.DataFrame) -> float:
    ab, ba = s[s.condition == "AB"], s[s.condition == "BA"]
    return (ab.a == ab.b).mean() - (ba.a == ba.b).mean()


def qq_tost(j: pd.DataFrame, bound: float, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pair, g in list(j.groupby("pair")) + [("ALL", j)]:
        groups = [x for _, x in g.groupby("participant")]
        boots = []
        for _ in range(n_boot):
            s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            boots.append(qq_of(s))
        lo90, hi90 = np.percentile(boots, [5, 95])
        lo95, hi95 = np.percentile(boots, [2.5, 97.5])
        rows.append({"pair": pair, "q": qq_of(g), "ci95_low": lo95, "ci95_high": hi95, "ci90_low": lo90, "ci90_high": hi90,
                     "bound": bound, "equivalent_tost": bool(lo90 > -bound and hi90 < bound)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- 4 implied q
def fit_indep_params(C: np.ndarray):
    n = len(C)

    def nll(p):
        la, lb, da, db = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]
        pa1, pb2 = expit(la), expit(lb + db)    # AB: A first, B second
        pa2, pb1 = expit(la + da), expit(lb)    # BA: B first, A second
        tot = 0.0
        for cells, pa, pb in ((C[:, 0, :], pa1, pb2), (C[:, 1, :], pa2, pb1)):
            probs = np.stack([pa * pb, pa * (1 - pb), (1 - pa) * pb, (1 - pa) * (1 - pb)], axis=1)
            tot += (cells * np.log(np.clip(probs, 1e-12, 1))).sum()
        return -tot

    res = optimize.minimize(nll, np.zeros(2 * n + 2), method="L-BFGS-B")
    p = res.x
    return p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1], -res.fun


def implied_q(j: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pair, g in j.groupby("pair"):
        C = item_counts(g)
        la, lb, da, db, _ = fit_indep_params(C)
        w_ab, w_ba = C[:, 0].sum(1), C[:, 1].sum(1)
        pa1, pb2, pa2, pb1 = expit(la), expit(lb + db), expit(la + da), expit(lb)
        agree_ab = (w_ab * (pa1 * pb2 + (1 - pa1) * (1 - pb2))).sum() / w_ab.sum()
        agree_ba = (w_ba * (pa2 * pb1 + (1 - pa2) * (1 - pb1))).sum() / w_ba.sum()
        rows.append({"pair": pair, "observed_q": qq_of(g), "classical_indep_order_implied_q": agree_ab - agree_ba,
                     "delta_a_logit": da, "delta_b_logit": db})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- 5 quantum 3d
def fib_sphere(m: int) -> np.ndarray:
    """m unit vectors on the upper hemisphere (a state and its negative are equivalent)."""
    i = np.arange(m) + 0.5
    z = i / m                       # z in (0, 1]
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def unit(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def q3_cells(states: np.ndarray, a: np.ndarray, b: np.ndarray):
    """states (G,3). Returns AB and BA cell probabilities, each (4, G), cells in (A, B) terms."""
    ca = states @ a                      # amplitude on A
    cb = states @ b
    ab_ = float(a @ b)

    def after_no(c_first, first, second):
        # state after a 'no' on `first`: psi - c*first, normalised; prob of yes on second
        perp = states - c_first[:, None] * first[None, :]
        norm2 = np.clip(1 - c_first ** 2, 1e-12, None)
        return (perp @ second) ** 2 / norm2

    pA, pB = ca ** 2, cb ** 2
    yes_b_after_yes_a = ab_ ** 2
    yes_b_after_no_a = after_no(ca, a, b)
    yes_a_after_no_b = after_no(cb, b, a)
    AB = np.stack([pA * yes_b_after_yes_a, pA * (1 - yes_b_after_yes_a),
                   (1 - pA) * yes_b_after_no_a, (1 - pA) * (1 - yes_b_after_no_a)])
    BA = np.stack([pB * yes_b_after_yes_a, (1 - pB) * yes_a_after_no_b,      # (A yes, B yes), (A yes, B no)
                   pB * (1 - yes_b_after_yes_a), (1 - pB) * (1 - yes_a_after_no_b)])
    return AB, BA


def fit_quantum3d(C: np.ndarray, starts: int = 8, seed: int = 0, grid: int = 4000) -> float:
    S = fib_sphere(grid)

    def profile(p):
        AB, BA = q3_cells(S, unit(p[0], p[1]), unit(p[2], p[3]))
        L = C[:, 0, :] @ np.log(np.clip(AB, 1e-12, 1)) + C[:, 1, :] @ np.log(np.clip(BA, 1e-12, 1))
        return float(L.max(axis=1).sum())

    rng = np.random.default_rng(seed)
    best = -np.inf
    for start in rng.uniform([0, 0, 0, 0], [np.pi, 2 * np.pi, np.pi, 2 * np.pi], size=(starts, 4)):
        res = optimize.minimize(lambda p: -profile(p), start, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 800})
        best = max(best, -res.fun)
    return best


def item_models_with_q3(j: pd.DataFrame, groups_name: str) -> pd.DataFrame:
    frames = []
    for pair, g in j.groupby("pair"):
        C = item_counts(g)
        f = fit_all(C)
        n, N = len(C), C.sum()
        llq3 = fit_quantum3d(C)
        f = pd.concat([f, pd.DataFrame([{"model": "quantum3d_item", "params": 2 * n + 4, "loglik": llq3,
                                         "aic": 2 * (2 * n + 4) - 2 * llq3, "bic": np.log(N) * (2 * n + 4) - 2 * llq3,
                                         "n_items": n, "n_obs": int(N)}])], ignore_index=True)
        f.insert(0, "pair", pair)
        f.insert(0, "group", groups_name)
        frames.append(f)
        print(f"{groups_name:22s} {pair:32s} BIC winner {f.loc[f.bic.idxmin(), 'model']}", flush=True)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 6 recovery
def fit_quantum_item_params(C: np.ndarray, starts: int = 12, seed: int = 0):
    grid = np.linspace(0, np.pi, 1441)[:-1]

    def L_of(phis):
        ab, ba = quantum_cells(grid, *phis)
        return C[:, 0, :] @ np.log(np.clip(ab, 1e-12, 1)) + C[:, 1, :] @ np.log(np.clip(ba, 1e-12, 1))

    rng = np.random.default_rng(seed)
    best, best_p = -np.inf, None
    for start in rng.uniform(0, np.pi, size=(starts, 2)):
        res = optimize.minimize(lambda p: -float(L_of(p).max(1).sum()), start, method="Nelder-Mead",
                                options={"xatol": 1e-3, "fatol": 1e-3})
        if -res.fun > best:
            best, best_p = -res.fun, res.x
    thetas = grid[L_of(best_p).argmax(1)]
    return thetas, best_p


def simulate(C: np.ndarray, probs_ab: np.ndarray, probs_ba: np.ndarray, rng) -> np.ndarray:
    out = np.zeros_like(C)
    for i in range(len(C)):
        out[i, 0] = rng.multinomial(int(C[i, 0].sum()), probs_ab[i] / probs_ab[i].sum())
        out[i, 1] = rng.multinomial(int(C[i, 1].sum()), probs_ba[i] / probs_ba[i].sum())
    return out


def recovery(j: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pair, g in j.groupby("pair"):
        C = item_counts(g)
        thetas, phis = fit_quantum_item_params(C)
        qab, qba = quantum_cells(thetas, *phis)            # (4, n)
        la, lb, da, db, _ = fit_indep_params(C)
        cab = indep_cells(expit(la), expit(lb + db)).T      # (n, 4)
        cba = indep_cells(expit(la + da), expit(lb)).T
        for truth, (pab, pba) in {"quantum_item": (qab.T, qba.T), "indep_item_order": (cab, cba)}.items():
            for r in range(reps):
                S = simulate(C, pab, pba, rng)
                f = fit_all(S)
                f = f.sort_values("bic")
                rows.append({"pair": pair, "truth": truth, "rep": r, "bic_winner": f.model.iloc[0],
                             "bic_margin_to_second": float(f.bic.iloc[1] - f.bic.iloc[0])})
        print(f"recovery {pair} done", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--tag", default="original")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--recovery-reps", type=int, default=5)
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_b" / "robustness"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(f) for f in args.inputs], ignore_index=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "bounds" not in args.skip:
        mb = missing_bounds(df).round(4)
        mb.to_csv(out / f"conjunction_missing_bounds_{args.tag}.csv", index=False)
        print(mb.to_string(index=False))
    df = df.dropna(subset=["value"])
    j = joint_answers(df)
    j = j.merge(df[["participant", "model"]].drop_duplicates(), on="participant", how="left")

    design_table().to_csv(out / "design_items_per_group.csv", index=False)
    print(design_table().to_string(index=False))
    if "conj" not in args.skip:
        cj = conjunction_null(df, args.bootstrap, args.seed).round(4)
        cj.to_csv(out / f"conjunction_null_{args.tag}.csv", index=False)
        print(cj.to_string(index=False))
    if "tost" not in args.skip:
        tq = qq_tost(j, 0.05, args.bootstrap, args.seed).round(4)
        tq.to_csv(out / f"qq_tost_{args.tag}.csv", index=False)
        print(tq.to_string(index=False))
    if "implied" not in args.skip:
        iq = implied_q(j).round(4)
        iq.to_csv(out / f"implied_q_{args.tag}.csv", index=False)
        print(iq.to_string(index=False))
    if "q3" not in args.skip:
        frames = [item_models_with_q3(j, "llm_all")]
        for m, g in j.groupby("model"):
            frames.append(item_models_with_q3(g, f"llm:{m}"))
        q3 = pd.concat(frames, ignore_index=True)
        q3.to_csv(out / f"item_models_with_quantum3d_{args.tag}.csv", index=False)
        wins = q3.loc[q3.groupby(["group", "pair"]).bic.idxmin()].model.value_counts()
        print("BIC winners incl. quantum3d:\n", wins.to_string())
    if "recovery" not in args.skip:
        rec = recovery(j, args.recovery_reps, args.seed)
        rec.to_csv(out / f"recovery_{args.tag}.csv", index=False)
        print(rec.groupby(["truth", "bic_winner"]).size().to_string())
        print(rec.groupby("truth").bic_margin_to_second.describe().round(1).to_string())


if __name__ == "__main__":
    main()
