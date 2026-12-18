import numpy as np

from quantum_re_nfr.density_model import DensityMatrixLabelClassifier
from quantum_re_nfr.quantum_model import QuantumInspiredNFRClassifier
from quantum_re_nfr.stats import correlated_bayesian_ttest


def _toy(n=60, d=12, labels=3, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, labels)) < 0.35).astype(int)
    y[y.sum(1) == 0, 0] = 1
    centers = rng.normal(size=(labels, d)) * 2
    x = rng.normal(size=(n, d)) + y @ centers + 5.0  # positive offset like LLM embeddings
    return x, y


def test_k1_reduces_to_fisat_projection():
    x, y = _toy()
    dm = DensityMatrixLabelClassifier(k=1, init="data", center=False, anchor=0.0, refine_epochs=0).fit(x, y)
    states = QuantumInspiredNFRClassifier._normalize_states(x)
    basis = QuantumInspiredNFRClassifier._learn_label_basis(states, y)
    np.testing.assert_allclose(dm.born_scores(x), (states @ basis.T) ** 2, atol=1e-10)


def test_scores_are_probabilities_and_density_has_unit_trace():
    x, y = _toy()
    for operator in ("density", "projector"):
        dm = DensityMatrixLabelClassifier(k=3, init="data", refine_epochs=30, operator=operator).fit(x, y)
        s = dm.born_scores(x)
        assert s.min() >= -1e-9 and s.max() <= 1 + 1e-9
    dm = DensityMatrixLabelClassifier(k=3, init="data", refine_epochs=0).fit(x, y)
    np.testing.assert_allclose(np.trace(dm.density_matrices(), axis1=1, axis2=2), 1.0, atol=1e-10)
    g = dm.interference_matrix()
    np.testing.assert_allclose(np.diag(g), 1.0, atol=1e-10)


def test_token_explanation_is_exact():
    rng = np.random.default_rng(1)
    tokens = [rng.normal(size=(rng.integers(3, 9), 12)) + 5 for _ in range(60)]
    x = np.vstack([t.mean(0) for t in tokens])
    _, y = _toy()
    for operator in ("density", "projector"):
        _check_exact(DensityMatrixLabelClassifier(k=3, init="data", refine_epochs=20, operator=operator).fit(x, y), tokens, x, y)


def _check_exact(dm, tokens, x, y):
    scores = dm.born_scores(x)
    for i in range(5):
        for j in range(y.shape[1]):
            exp = dm.explain_tokens([str(t) for t in range(len(tokens[i]))], tokens[i], j)
            assert abs(exp.contributions.sum() + exp.anchor - scores[i, j]) < 1e-9
            assert abs(exp.score - scores[i, j]) < 1e-9


def test_sequential_projection_order_effect_exists():
    x, y = _toy()
    dm = DensityMatrixLabelClassifier(k=2, init="data", operator="projector", refine_epochs=0).fit(x, y)
    ab = dm.sequential_probability(x, 0, 1)
    ba = dm.sequential_probability(x, 1, 0)
    assert np.all((ab >= 0) & (ab <= 1))
    assert np.abs(ab - ba).max() > 1e-6


def test_correlated_ttest_direction():
    res = correlated_bayesian_ttest(np.full(100, 0.05) + np.linspace(-0.01, 0.01, 100), 0.1, rope=0.01)
    assert res["p_a_better"] > 0.9
