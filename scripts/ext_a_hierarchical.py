"""Bayesian hierarchical comparison of two models across several configurations
(Corani, Benavoli, Demsar, Mangili & Zaffalon, 2017, Machine Learning 106).

Per configuration i (dataset x encoder) we take the per-repeat Macro-F1
differences, their mean d_i and the Nadeau-Bengio corrected standard error

    se_i^2 = (1/n_i + rho_i/(1 - rho_i)) * s_i^2,   rho_i = test fraction.

Model:  d_i ~ N(delta_i, se_i^2),  delta_i ~ Student-t_nu(delta0, sigma0),
priors  delta0 ~ U(-0.5, 0.5),  sigma0 ~ U(0, 0.5),  nu ~ Gamma(2, 0.1) on (1, inf).
delta_i is integrated out numerically and the posterior of (delta0, sigma0, nu) is computed
on an exact grid (no MCMC). Reported: posterior probabilities that the difference
on a *new* configuration, delta_new ~ t_nu(delta0, sigma0), is > rope, within
+-rope, or < -rope, plus the posterior of delta0.

    python scripts/ext_a_hierarchical.py --shots 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "reports" / "ext_a" / "full"
EXTRA = ROOT / "reports" / "ext_a" / "extra"
RERUN = ROOT / "reports" / "ext_a" / "rerun"

CONFIGS = {
    "NICE/mpnet": "nice_fewshot_st-all-mpnet-base-v2",
    "NICE/Qwen-mean": "nice_fewshot_mean-Qwen3-Embedding-0.6B",
    "NICE/Qwen-st": "nice_fewshot_st-Qwen3-Embedding-0.6B",
    "ISO-sub/mpnet": "iso25010_subc_fewshot_st-all-mpnet-base-v2",
}


def load(tag: str, source: str = "rerun") -> pd.DataFrame:
    if source == "rerun":
        df = pd.read_csv(RERUN / f"{tag}_folds.csv")
        if tag.startswith("nice") and "setfit" not in df.model.values:  # SetFit splits are identical across encoders
            s = pd.read_csv(RERUN / "nice_fewshot_setfit_from_gpu_run_folds.csv")  # identical splits
            df = pd.concat([df, s[s.model == "setfit"]], ignore_index=True)
        return df
    tag = tag.replace("nice_fewshot_st-all-mpnet", "nice_fewshot_all-mpnet")
    frames = [pd.read_csv(FULL / f"{tag}_folds.csv")]
    extra = EXTRA / f"{tag}_folds.csv"
    if not extra.exists():  # older main runs had no pooling prefix for mpnet
        extra = EXTRA / f"{tag.replace('_all-mpnet', '_st-all-mpnet')}_folds.csv"
    if extra.exists():
        e = pd.read_csv(extra)
        frames.append(e[~e.model.isin(frames[0].model.unique())])
    df = pd.concat(frames, ignore_index=True)
    if tag.startswith("nice") and "setfit" not in df.model.values:  # SetFit splits are identical across encoders
        s = pd.read_csv(FULL / f"{CONFIGS['NICE/mpnet']}_folds.csv")
        df = pd.concat([df, s[s.model == "setfit"]], ignore_index=True)
    return df


def summary_stats(df: pd.DataFrame, shots: int, a: str, b: str):
    sub = df[df.shots == shots]
    piv = sub.pivot_table(index="repeat", columns="model", values="macro_f1")
    if a not in piv or b not in piv:
        return None
    diff = (piv[a] - piv[b]).dropna().to_numpy()
    rho = sub.n_test.mean() / (sub.n_train.mean() + sub.n_test.mean())
    n = len(diff)
    se = np.sqrt((1 / n + rho / (1 - rho)) * diff.var(ddof=1))
    return diff.mean(), se, n


D0 = np.linspace(-0.5, 0.5, 401)
S0 = np.geomspace(0.001, 0.5, 60)
NU = np.geomspace(1.05, 100, 30)


def grid_posterior(d, se):
    """Exact posterior of (delta0, sigma0, nu) on a grid; delta_i integrated
    out numerically around each observed mean (+-6 se). Priors: delta0 uniform,
    sigma0 uniform on (0, 0.5) (grid is log-spaced, so weighted by its spacing),
    nu ~ Gamma(2, scale 10) truncated to (1, inf)."""
    logL = np.zeros((len(NU), len(S0), len(D0)))
    for di, si in zip(d, se):
        x = di + si * np.linspace(-6, 6, 121)  # delta_i nodes
        w = stats.norm.pdf(di, loc=x, scale=si) * (x[1] - x[0])  # (241,)
        for a, nu in enumerate(NU):
            z = (x[None, None, :] - D0[None, :, None]) / S0[:, None, None]  # (S0, D0, 241)
            logc = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
            dens = np.exp(logc - (nu + 1) / 2 * np.log1p(z * z / nu)) / S0[:, None, None]
            logL[a] += np.log(np.maximum(dens @ w, 1e-300))
    prior = stats.gamma.logpdf(NU, a=2, scale=10)[:, None, None] + np.log(np.gradient(S0))[None, :, None]
    lp = logL + prior
    post = np.exp(lp - lp.max())
    return post / post.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shots", type=int, nargs="+", default=[2, 5, 10])
    p.add_argument("--reference", default="dm_k3_iso_projector")
    p.add_argument("--others", nargs="+", default=["emb_logreg", "emb_logreg_iso", "iso_cosine_platt", "setfit", "dm_k3_data", "dm_k3_data_projector", "dm_k1_iso"])
    p.add_argument("--source", choices=["rerun", "original"], default="rerun")
    p.add_argument("--rope", type=float, default=0.01)
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_a" / "rerun" / "hierarchical_fewshot.csv"))
    args = p.parse_args()
    data = {name: load(tag, args.source) for name, tag in CONFIGS.items()}
    rng = np.random.default_rng(1)
    rows = []
    for shots in args.shots:
        for other in args.others:
            stats_ = {c: summary_stats(df, shots, args.reference, other) for c, df in data.items()}
            stats_ = {c: s for c, s in stats_.items() if s is not None}
            if len(stats_) < 2:
                continue
            d = np.array([s[0] for s in stats_.values()])
            se = np.array([s[1] for s in stats_.values()])
            post = grid_posterior(d, se)
            NUg, S0g, D0g = np.meshgrid(NU, S0, D0, indexing="ij")
            up = stats.t.sf((args.rope - D0g) / S0g, df=NUg)        # P(delta_new > rope)
            lo = stats.t.cdf((-args.rope - D0g) / S0g, df=NUg)      # P(delta_new < -rope)
            pd0 = post.sum(axis=(0, 1))
            cdf = np.cumsum(pd0)
            row = {"shots": shots, "reference": args.reference, "other": other, "configs": len(d),
                   "mean_diffs": "; ".join(f"{c}={v:+.3f}" for c, v in zip(stats_, d)),
                   "delta0_mean": float((pd0 * D0).sum()), "delta0_lo": float(D0[np.searchsorted(cdf, 0.025)]),
                   "delta0_hi": float(D0[np.searchsorted(cdf, 0.975)]),
                   "p_better": float((post * up).sum()), "p_rope": float((post * (1 - up - lo)).sum()), "p_worse": float((post * lo).sum()),
                   "p_delta0_pos": float(pd0[D0 > 0].sum())}
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    pd.DataFrame(rows).round(4).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
