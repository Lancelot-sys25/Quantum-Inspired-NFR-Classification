"""Accuracy vs. sub-sense validity of dm_k3_iso under different refinement
regularisation (l2 pull to the ISO initialisation; frozen mixture weights).

Same 80/20 splits (seeds 0-2) as ext_a_subsense_analysis.py. Reports Macro-AP
(threshold-free) and Macro-F1 (threshold 0.5 + at-least-one rule) on NICE
(Qwen-mean) and the ISO corpus characteristic view (mpnet), effective number of
senses, and on the ISO corpus the ARI between the dominant sub-sense and the
gold sub-characteristic.

    python scripts/ext_a_subsense_tradeoff.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, average_precision_score

from ext_a_eraser import split
from ext_a_run import decide
from ext_a_subsense_analysis import CHAR_CODE, entropy_eff
from quantum_re_nfr.datasets import load_dataset
from quantum_re_nfr.density_model import DensityMatrixLabelClassifier
from quantum_re_nfr.encoders import TextEncoder
from quantum_re_nfr.iso25010 import scheme_of, senses_for
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "closedform": dict(refine_epochs=0),
    "refined_l2=0.1 (default)": dict(l2_to_init=0.1),
    "refined_l2=1": dict(l2_to_init=1.0),
    "refined_l2=10": dict(l2_to_init=10.0),
    "refined_l2=0.1_frozen_w": dict(l2_to_init=0.1, freeze_weights=True),
    "refined_l2=1_frozen_w": dict(l2_to_init=1.0, freeze_weights=True),
    "refined_l2=10_frozen_w": dict(l2_to_init=10.0, freeze_weights=True),
}


def ari_iso(m, data, X, te, iso):
    vals = []
    psi = m.states(X[te])
    for j, lab in enumerate(data.labels):
        code = CHAR_CODE[lab]
        idx, gold = [], []
        for pos, i in enumerate(te):
            if data.y[i, j] == 1:
                leaves = [c for c in data.leaf_codes[i] if c.startswith(code + ".")]
                if len(leaves) == 1:
                    idx.append(pos)
                    gold.append(leaves[0])
        if len(set(gold)) < 2 or len(gold) < 10:
            continue
        amp = psi[idx] @ m.vectors_[j].T
        vals.append(adjusted_rand_score(gold, np.argmax(m.weights_[j][None] * amp**2, axis=1)))
    return float(np.mean(vals))


def main():
    rows = []
    for ds, spec in (("nice", "mean:Qwen/Qwen3-Embedding-0.6B"), ("iso25010_char", "st:sentence-transformers/all-mpnet-base-v2")):
        data = load_dataset(ds)
        enc = TextEncoder(spec, device="cpu")
        X = enc.encode(data.texts)
        iso = [enc.encode(list(senses_for(lab, scheme_of(data.name)).values())) for lab in data.labels]
        for seed in (0, 1, 2):
            tr, te = split(data.y, seed)
            for name, kw in VARIANTS.items():
                m = DensityMatrixLabelClassifier(k=3, init="iso", random_state=seed, **kw).fit(X[tr], data.y[tr], iso_senses=iso)
                P = m.predict_proba(X[te])
                yt = data.y[te]
                keep = yt.sum(0) > 0
                rows.append({"dataset": ds, "seed": seed, "variant": name,
                             "macro_ap": average_precision_score(yt[:, keep], P[:, keep], average="macro"),
                             "macro_f1": f1_score(yt, decide(P, 0.5), average="macro", zero_division=0),
                             "eff_senses": np.mean([entropy_eff(w) for w in m.weights_]),
                             "ari": ari_iso(m, data, X, te, iso) if ds == "iso25010_char" else np.nan})
                print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports" / "ext_a" / "rerun" / "subsense_tradeoff.csv", index=False)
    print(res.groupby(["dataset", "variant"])[["macro_f1", "macro_ap", "eff_senses", "ari"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
