"""Statistical comparison for repeated cross-validation.

Bayesian correlated t-test (Corani & Benavoli, 2015; Benavoli et al., 2017,
JMLR 18(77)) with a region of practical equivalence (ROPE), plus a corrected
resampled t-test (Nadeau & Bengio, 2003) as frequentist companion.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def correlated_bayesian_ttest(diff: np.ndarray, test_fraction: float, rope: float = 0.01, rho: float | None = None) -> dict:
    """diff: per-fold score differences (model A - model B) over all repetitions.

    test_fraction = n_test / n_total = correlation rho; the variance factor
    1/n + rho/(1-rho) = 1/n + n_test/n_train is the Nadeau & Bengio correction,
    valid for k-fold CV and for repeated random splits (few-shot).
    Returns posterior probabilities P(A better), P(practically equal), P(B better).
    """
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    if rho is None:
        rho = test_fraction
    mean = diff.mean()
    var = diff.var(ddof=1)
    if var == 0:
        var = 1e-12
    scale = np.sqrt((1.0 / n + rho / (1.0 - rho)) * var)
    posterior = stats.t(df=n - 1, loc=mean, scale=scale)
    p_left = posterior.cdf(-rope)
    p_rope = posterior.cdf(rope) - p_left
    p_right = 1.0 - posterior.cdf(rope)
    t_corr = mean / scale
    p_freq = 2 * stats.t.sf(abs(t_corr), df=n - 1)
    return {
        "mean_diff": mean,
        "p_a_better": p_right,
        "p_rope": p_rope,
        "p_b_better": p_left,
        "corrected_t": t_corr,
        "corrected_p": p_freq,
        "n_folds": n,
    }
