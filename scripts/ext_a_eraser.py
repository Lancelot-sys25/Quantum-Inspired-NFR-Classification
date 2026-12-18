"""Direction A: ERASER faithfulness of token-level explanations.

For every test requirement and every gold label j, each explanation method
ranks the (non-special) tokens; the top fraction q of tokens is then
  * removed      -> comprehensiveness = p_j(x) - p_j(x \\ top)      (higher = better)
  * kept alone   -> sufficiency       = p_j(x) - p_j(top only)     (lower  = better)
and the edited token sequence is *re-encoded* by the LLM (DeYoung et al., 2020).
AOPC averages over q in {0.05, 0.1, 0.2, 0.5}.

Methods (each explains its own model):
  dm_projector_intrinsic  exact Born decomposition of dm_k3_iso_projector
  dm_density_intrinsic    exact Born decomposition of dm_k3_iso
  dm_projector_occlusion  post-hoc leave-one-token-out (re-encoded) for the projector
  logreg_linear           exact linear attribution w . h_t / T of emb_logreg
  *_random                random tokens, same budget

    python scripts/ext_a_eraser.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from quantum_re_nfr.datasets import load_dataset
from quantum_re_nfr.density_model import DensityMatrixLabelClassifier
from quantum_re_nfr.encoders import TextEncoder
from quantum_re_nfr.iso25010 import senses_for

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (0.05, 0.1, 0.2, 0.5)


def split(y, seed):
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    tr, te = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(np.zeros(len(y)), y))
    return tr, te


class LogRegModel:
    """One logistic regression per label on mean-pooled states (linear in tokens)."""

    def fit(self, x, y):
        self.models = [LogisticRegression(max_iter=3000, class_weight="balanced").fit(x, y[:, j]) for j in range(y.shape[1])]
        return self

    def proba(self, x, j):
        return self.models[j].predict_proba(np.atleast_2d(x))[:, 1]

    def token_scores(self, H, j):
        return H @ self.models[j].coef_[0] / len(H)


def edited(ids, special, drop=None, keep=None):
    out = []
    for i, (tok, sp) in enumerate(zip(ids, special)):
        if sp:
            out.append(tok)
        elif keep is not None:
            if i in keep:
                out.append(tok)
        elif i not in drop:
            out.append(tok)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="mean:Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--random-trials", type=int, default=3)
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_a" / "eraser"))
    args = p.parse_args()

    data = load_dataset("nice")
    enc = TextEncoder(args.encoder, device=args.device)
    ids = enc.token_ids(data.texts)
    specials = [enc.special_mask(s) for s in ids]
    X, H = enc.encode_ids(ids, return_tokens=True)
    iso = [enc.encode_ids(enc.token_ids(list(senses_for(l).values()))) for l in data.labels]

    rows = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        tr, te = split(data.y, seed)
        proj = DensityMatrixLabelClassifier(k=3, init="iso", operator="projector", random_state=seed).fit(X[tr], data.y[tr], iso_senses=iso)
        dens = DensityMatrixLabelClassifier(k=3, init="iso", random_state=seed).fit(X[tr], data.y[tr], iso_senses=iso)
        lr = LogRegModel().fit(X[tr], data.y[tr])
        models = {
            "dm_projector": (lambda x, j: proj.predict_proba(np.atleast_2d(x))[:, j], lambda i, j: proj.explain_tokens([], H[i], j).contributions),
            "dm_density": (lambda x, j: dens.predict_proba(np.atleast_2d(x))[:, j], lambda i, j: dens.explain_tokens([], H[i], j).contributions),
            "logreg": (lambda x, j: lr.proba(x, j), lambda i, j: lr.token_scores(H[i], j)),
        }

        for i in te:
            cand = [t for t, sp in enumerate(specials[i]) if not sp]
            if len(cand) < 2:
                continue
            for j in np.flatnonzero(data.y[i]):
                for mname, (proba, explain) in models.items():
                    full = float(proba(X[i], j)[0])
                    rankings = {"intrinsic": [t for t in np.argsort(-explain(i, j)) if t in cand]}
                    if mname == "dm_projector":
                        occl = enc.encode_ids([edited(ids[i], specials[i], drop={t}) for t in cand])
                        drop = full - proba(occl, j)
                        rankings["occlusion"] = [cand[t] for t in np.argsort(-drop)]
                    for r in range(args.random_trials):
                        rankings[f"random{r}"] = list(rng.permutation(cand))
                    batch, meta = [], []
                    for method, ranked in rankings.items():
                        for q in FRACTIONS:
                            k = max(1, int(round(q * len(cand))))
                            top = set(ranked[:k])
                            batch += [edited(ids[i], specials[i], drop=top), edited(ids[i], specials[i], keep=top)]
                            meta.append((method, q))
                    states = enc.encode_ids(batch)
                    probs = proba(states, j)
                    for n, (method, q) in enumerate(meta):
                        rows.append({"seed": seed, "sample": int(i), "label": data.labels[j], "model": mname,
                                     "method": "random" if method.startswith("random") else method, "fraction": q,
                                     "full": full, "comprehensiveness": full - probs[2 * n], "sufficiency": full - probs[2 * n + 1]})
        print(f"seed {seed} done", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "eraser_detail.csv", index=False)
    per_instance = df.groupby(["seed", "sample", "label", "model", "method"])[["comprehensiveness", "sufficiency"]].mean().reset_index()
    summary = per_instance.groupby(["model", "method"]).agg(
        aopc_comprehensiveness=("comprehensiveness", "mean"), comp_sd=("comprehensiveness", "std"),
        aopc_sufficiency=("sufficiency", "mean"), suff_sd=("sufficiency", "std"), n=("sample", "size")).round(4).reset_index()
    summary.to_csv(out / "eraser_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
