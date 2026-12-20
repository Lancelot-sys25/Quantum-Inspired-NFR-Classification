"""Direction A: density-matrix labels over LLM embeddings.

Protocols
---------
full     : R x K repeated (iteratively) stratified cross-validation; the global
           decision threshold of every model is tuned on an inner 80/20 split
           of the training fold, then the model is refit on the whole fold.
fewshot  : at most n training examples per label (n in --shots), the rest is
           the test set; repeated over --repeats seeds; fixed threshold 0.5.

Every model uses the same decision rule (threshold + "at least one label",
since every requirement in the datasets carries one or more NFR labels).

Example (pilot):
    python scripts/ext_a_run.py --dataset nice --protocol full --repeats 2 --folds 5
    python scripts/ext_a_run.py --dataset nice --protocol fewshot --shots 2 5 10 --repeats 5 --setfit
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, label_ranking_average_precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from quantum_re_nfr.datasets import NFRDataset, load_dataset
from quantum_re_nfr.density_model import DensityMatrixLabelClassifier
from quantum_re_nfr.encoders import TextEncoder
from quantum_re_nfr.iso25010 import scheme_of, senses_for
from quantum_re_nfr.quantum_model import HybridQuantumSVMNFRClassifier, QuantumInspiredContrastiveNFRClassifier
from quantum_re_nfr.stats import correlated_bayesian_ttest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_MODEL = "dm_k3_iso"
TUNE_C = [0.01, 0.1, 1.0, 10.0, 100.0]


# ----------------------------------------------------------------- models
def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def model_specs(args) -> dict:
    """name -> (kind, factory). kind 'text' gets texts, 'emb' gets embeddings."""
    seed = args.seed
    dm = lambda **kw: ("emb", lambda: DensityMatrixLabelClassifier(random_state=seed, **kw))  # noqa: E731
    specs = {
        "tfidf_svm": ("text", lambda: OneVsRestClassifier(Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LinearSVC(class_weight="balanced", dual="auto", random_state=seed))]))),
        "fisat_contrastive_tfidf": ("text", lambda: QuantumInspiredContrastiveNFRClassifier(random_state=seed)),
        "fisat_hybrid_tfidf": ("text", lambda: HybridQuantumSVMNFRClassifier(random_state=seed)),
        "emb_logreg": ("emb", lambda: OneVsRestClassifier(LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))),
        "emb_svm": ("emb", lambda: OneVsRestClassifier(LinearSVC(class_weight="balanced", dual="auto", random_state=seed))),
        # review additions: tuned baselines (full protocol only; inner 3-fold CV on the training fold)
        "emb_logreg_tuned": ("emb", lambda: OneVsRestClassifier(GridSearchCV(
            LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": TUNE_C}, cv=3, scoring="f1"))),
        "emb_svm_tuned": ("emb", lambda: OneVsRestClassifier(GridSearchCV(
            LinearSVC(class_weight="balanced", dual="auto", random_state=seed), {"C": TUNE_C}, cv=3, scoring="f1"))),
        # same ISO/IEC 25010 descriptions as the ISO-initialised models, given to classical models
        "emb_logreg_iso": ("emb_iso", lambda: OneVsRestClassifier(LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))),
        "iso_cosine_platt": ("iso_cos", None),
        "dm_k1_fisat": dm(k=1, init="data", center=False, anchor=0.0, refine_epochs=0),
        "dm_k1_iso": dm(k=1, init="iso"),
        "dm_k3_iso": dm(k=3, init="iso"),
        "dm_k5_iso": dm(k=5, init="iso"),
        "dm_k3_data": dm(k=3, init="data"),
        "dm_k3_iso_closedform": dm(k=3, init="iso", refine_epochs=0),
        "dm_k3_iso_projector": dm(k=3, init="iso", operator="projector"),
        "dm_k3_data_projector": dm(k=3, init="data", operator="projector"),
    }
    if args.setfit:
        specs["setfit"] = ("setfit", None)
    if args.models:
        specs = {k: v for k, v in specs.items() if k in args.models}
    return specs


def fit_predict(name, spec, data: NFRDataset, X, iso, tr, te, args) -> np.ndarray:
    kind, factory = spec
    ytr = data.y[tr]
    if kind == "setfit":
        return setfit_scores([data.texts[i] for i in tr], ytr, [data.texts[i] for i in te], args)
    if kind == "iso_cos":
        return iso_cosine_scores(X[tr], ytr, X[te], iso)
    model = factory()
    if kind == "emb_iso":
        # ISO descriptions as extra positive examples of their own label (negatives for no label)
        Xa = [X[tr]] + [d for d in iso if len(d)]
        ya = [ytr] + [np.tile(np.eye(len(iso), dtype=int)[j], (len(d), 1)) for j, d in enumerate(iso) if len(d)]
        model.fit(np.vstack(Xa), np.vstack(ya))
        return np.asarray(model.predict_proba(X[te]))
    if kind == "text":
        texts = np.array(data.texts, dtype=object)
        model.fit(list(texts[tr]), ytr)
        inputs = list(texts[te])
    else:
        if isinstance(model, DensityMatrixLabelClassifier):
            model.fit(X[tr], ytr, iso_senses=iso)
            return model.predict_proba(X[te])
        model.fit(X[tr], ytr)
        inputs = X[te]
    try:
        return np.asarray(model.predict_proba(inputs))
    except AttributeError:
        return _sig(np.asarray(model.decision_function(inputs)))


def iso_cosine_scores(Xtr, ytr, Xte, iso) -> np.ndarray:
    """Zero-shot nearest ISO description: score_j = max_m cos(x - mu, d_jm - mu) (mu = training mean),
    mapped to a probability by a per-label 1-D Platt (logistic) fit on the training fold.
    Labels without a description fall back to the cosine to their positive centroid."""
    mu = Xtr.mean(0)
    unit = lambda a: (a - mu) / np.linalg.norm(a - mu, axis=-1, keepdims=True).clip(1e-12)  # noqa: E731
    Ztr, Zte = unit(Xtr), unit(Xte)

    def raw(Z):
        cols = []
        for j, d in enumerate(iso):
            D = unit(d) if len(d) else unit(Xtr[ytr[:, j] == 1].mean(0, keepdims=True))
            cols.append((Z @ D.T).max(1))
        return np.stack(cols, 1)

    Str, Ste = raw(Ztr), raw(Zte)
    out = np.zeros_like(Ste)
    for j in range(Ste.shape[1]):
        if 0 < ytr[:, j].sum() < len(ytr):
            lr = LogisticRegression(class_weight="balanced").fit(Str[:, [j]], ytr[:, j])
            out[:, j] = lr.predict_proba(Ste[:, [j]])[:, 1]
        else:
            out[:, j] = _sig(10 * Ste[:, j])
    return out


def setfit_scores(train_texts, ytr, test_texts, args) -> np.ndarray:
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    model = SetFitModel.from_pretrained(args.setfit_model, multi_target_strategy="one-vs-rest")
    train = Dataset.from_dict({"text": list(train_texts), "label": [list(map(int, r)) for r in ytr]})
    targs = TrainingArguments(batch_size=16, num_epochs=1, num_iterations=args.setfit_iterations, seed=args.seed, report_to="none")
    Trainer(model=model, args=targs, train_dataset=train).train()
    proba = model.predict_proba(list(test_texts), as_numpy=True)
    proba = np.asarray(proba)
    if proba.ndim == 3:  # (L, n, 2) per-label binary probabilities
        proba = proba[:, :, 1].T
    return proba


# ---------------------------------------------------------------- metrics
def decide(scores: np.ndarray, threshold: float) -> np.ndarray:
    pred = (scores >= threshold).astype(int)
    empty = pred.sum(1) == 0
    pred[empty, scores[empty].argmax(1)] = 1
    return pred


def metrics(y, scores, threshold) -> dict:
    pred = decide(scores, threshold)
    present = y.sum(0) > 0
    return {
        "macro_f1": f1_score(y[:, present], pred[:, present], average="macro", zero_division=0),
        "micro_f1": f1_score(y, pred, average="micro", zero_division=0),
        "lrap": label_ranking_average_precision_score(y, scores),
        "macro_ap": average_precision_score(y[:, present], scores[:, present], average="macro"),
        "threshold": threshold,
    }


def best_threshold(y, scores) -> float:
    grid = np.arange(0.05, 0.96, 0.05)
    present = y.sum(0) > 0
    vals = [f1_score(y[:, present], decide(scores, t)[:, present], average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(vals))])


# ---------------------------------------------------------------- splits
def repeated_folds(y, folds, repeats, seed):
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

        for r in range(repeats):
            for f, (tr, te) in enumerate(MultilabelStratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + r).split(np.zeros(len(y)), y)):
                yield r, f, tr, te
    except ImportError:
        from sklearn.model_selection import KFold

        for r in range(repeats):
            for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed + r).split(y)):
                yield r, f, tr, te


def inner_split(y, tr, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(tr)
    cut = int(0.8 * len(perm))
    return perm[:cut], perm[cut:]


def fewshot_split(y, n_per_label, seed):
    """Greedy sample so that every label has at most n positives in training."""
    rng = np.random.default_rng(seed)
    counts = np.zeros(y.shape[1], dtype=int)
    chosen = []
    for i in rng.permutation(len(y)):
        labels = np.flatnonzero(y[i])
        if np.all(counts[labels] < n_per_label):
            chosen.append(i)
            counts[labels] += 1
        if np.all(counts >= n_per_label):
            break
    tr = np.array(sorted(chosen))
    te = np.setdiff1d(np.arange(len(y)), tr)
    return tr, te


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nice", choices=["nice", "promise_exp", "iso25010_char", "iso25010_sub"])
    p.add_argument("--encoder", default="st:sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--protocol", default="full", choices=["full", "fewshot"])
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--shots", type=int, nargs="+", default=[2, 5, 10])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", nargs="*")
    p.add_argument("--setfit", action="store_true")
    p.add_argument("--setfit-model", default="sentence-transformers/paraphrase-mpnet-base-v2")
    p.add_argument("--setfit-iterations", type=int, default=20)
    p.add_argument("--rope", type=float, default=0.01)
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_a"))
    args = p.parse_args()

    data = load_dataset(args.dataset)
    encoder = TextEncoder(args.encoder)
    t0 = time.time()
    X = encoder.encode(data.texts)
    scheme = scheme_of(data.name)
    iso = [encoder.encode(list(senses_for(label, scheme).values())) if senses_for(label, scheme) else np.zeros((0, X.shape[1])) for label in data.labels]
    print(f"{data.name}: {len(data)} texts, {len(data.labels)} labels, emb dim {X.shape[1]} ({time.time() - t0:.1f}s)")

    specs = model_specs(args)
    rows = []
    if args.protocol == "full":
        for r, f, tr, te in repeated_folds(data.y, args.folds, args.repeats, args.seed):
            itr, iva = inner_split(data.y, tr, args.seed + 1000 * r + f)
            for name, spec in specs.items():
                t1 = time.time()
                thr = best_threshold(data.y[iva], fit_predict(name, spec, data, X, iso, itr, iva, args))
                scores = fit_predict(name, spec, data, X, iso, tr, te, args)
                rows.append({"repeat": r, "fold": f, "model": name, **metrics(data.y[te], scores, thr), "seconds": time.time() - t1, "n_train": len(tr), "n_test": len(te)})
            print(f"repeat {r} fold {f} done")
    else:
        for shots in args.shots:
            for r in range(args.repeats):
                tr, te = fewshot_split(data.y, shots, args.seed + r)
                for name, spec in specs.items():
                    t1 = time.time()
                    scores = fit_predict(name, spec, data, X, iso, tr, te, args)
                    rows.append({"shots": shots, "repeat": r, "model": name, **metrics(data.y[te], scores, 0.5), "seconds": time.time() - t1, "n_train": len(tr), "n_test": len(te)})
                print(f"shots {shots} repeat {r} done (train={len(tr)})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # include the pooling kind (st/mean) so two encoders of one model never share a file
    tag = f"{data.name}_{args.protocol}_{encoder.kind}-{encoder.model_name.split('/')[-1]}"
    res = pd.DataFrame(rows)
    res.to_csv(out / f"{tag}_folds.csv", index=False)

    group = ["model"] if args.protocol == "full" else ["shots", "model"]
    summary = res.groupby(group)[["macro_f1", "micro_f1", "lrap", "macro_ap", "seconds"]].agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index().sort_values(group[:-1] + ["macro_f1_mean"], ascending=[True] * (len(group) - 1) + [False])
    summary.to_csv(out / f"{tag}_summary.csv", index=False)

    tests = []
    keys = ["repeat", "fold"] if args.protocol == "full" else ["shots", "repeat"]
    if REFERENCE_MODEL in specs:
        for subset_key, sub in ([(None, res)] if args.protocol == "full" else list(res.groupby("shots"))):
            pivot = sub.pivot_table(index=keys, columns="model", values="macro_f1")
            frac = sub["n_test"].mean() / (sub["n_train"].mean() + sub["n_test"].mean())
            for other in pivot.columns:
                if other == REFERENCE_MODEL:
                    continue
                t = correlated_bayesian_ttest((pivot[REFERENCE_MODEL] - pivot[other]).to_numpy(), frac, args.rope)
                tests.append({"shots": subset_key, "reference": REFERENCE_MODEL, "other": other, **{k: round(float(v), 4) for k, v in t.items()}})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / f"{tag}_bayes.csv", index=False)

    meta = {"dataset": data.name, "n": len(data), "labels": data.labels, "encoder": encoder.spec, "args": vars(args), "seconds_total": time.time() - t0}
    (out / f"{tag}_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    if len(tests):
        print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
