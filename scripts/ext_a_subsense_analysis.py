"""Do the learned sub-senses mean anything?

1. Concentration: mixture weights of dm_k3_iso after refinement vs closed-form
   (mean largest weight, effective number of senses exp(H(w))).
2. Validity on the ISO/IEC 25010 corpus (characteristic view): every test
   requirement of characteristic j whose gold sub-characteristic is unique is
   assigned to the sub-sense with the largest Born term w_m <v_m|psi>^2.
   Agreement with the gold sub-characteristic is measured by the adjusted Rand
   index (ARI) and normalised mutual information (NMI), against
   (a) the closest ISO description itself (no training), (b) random assignment.

    python scripts/ext_a_subsense_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from ext_a_eraser import split
from quantum_re_nfr.datasets import load_dataset
from quantum_re_nfr.density_model import DensityMatrixLabelClassifier
from quantum_re_nfr.encoders import TextEncoder
from quantum_re_nfr.iso25010 import scheme_of, senses_for

ROOT = Path(__file__).resolve().parents[1]
CHAR_CODE = {"performance_efficiency": "2.1", "compatibility": "2.2", "usability": "2.3", "reliability": "2.4",
             "security": "2.5", "maintainability": "2.6", "portability": "2.7"}


def entropy_eff(w):
    w = np.clip(w, 1e-12, 1)
    return float(np.exp(-(w * np.log(w)).sum()))


def main():
    rows, valid = [], []
    for ds, encs in (("nice", ["mean:Qwen/Qwen3-Embedding-0.6B"]), ("iso25010_char", ["st:sentence-transformers/all-mpnet-base-v2"])):
        data = load_dataset(ds)
        for spec in encs:
            enc = TextEncoder(spec, device="cpu")
            X = enc.encode(data.texts)
            scheme = scheme_of(data.name)
            iso = [enc.encode(list(senses_for(lab, scheme).values())) for lab in data.labels]
            for seed in (0, 1, 2):
                tr, te = split(data.y, seed)
                for variant, epochs in (("refined", 200), ("closedform", 0)):
                    m = DensityMatrixLabelClassifier(k=3, init="iso", refine_epochs=epochs, random_state=seed).fit(X[tr], data.y[tr], iso_senses=iso)
                    for j, lab in enumerate(data.labels):
                        rows.append({"dataset": ds, "seed": seed, "variant": variant, "label": lab,
                                     "max_weight": m.weights_[j].max(), "eff_senses": entropy_eff(m.weights_[j])})
                    if ds != "iso25010_char":
                        continue
                    psi = m.states(X[te])
                    rng = np.random.default_rng(seed)
                    for j, lab in enumerate(data.labels):
                        code = CHAR_CODE[lab]
                        idx, gold = [], []
                        for i in te:
                            if data.y[i, j] != 1:
                                continue
                            leaves = [c for c in data.leaf_codes[i] if c.startswith(code + ".")]
                            if len(leaves) == 1:
                                idx.append(np.where(te == i)[0][0])
                                gold.append(leaves[0])
                        if len(set(gold)) < 2 or len(gold) < 10:
                            continue
                        amp = psi[idx] @ m.vectors_[j].T  # (n, k)
                        assign = np.argmax(m.weights_[j][None] * amp**2, axis=1)
                        seeds = iso[j] - m.mu_
                        seeds /= np.linalg.norm(seeds, axis=1, keepdims=True)
                        z = X[te][idx] - m.mu_
                        nearest = np.argmax(z @ seeds.T, axis=1)
                        rand = rng.integers(0, 3, len(gold))
                        for method, a in (("dm_subsense", assign), ("nearest_iso_description", nearest), ("random_k3", rand)):
                            valid.append({"seed": seed, "variant": variant, "label": lab, "method": method, "n": len(gold),
                                          "n_gold": len(set(gold)), "ari": adjusted_rand_score(gold, a), "nmi": normalized_mutual_info_score(gold, a)})
    out = ROOT / "reports" / "ext_a" / "rerun"
    conc = pd.DataFrame(rows)
    val = pd.DataFrame(valid)
    conc.to_csv(out / "subsense_concentration.csv", index=False)
    val.to_csv(out / "subsense_validity.csv", index=False)
    print(conc.groupby(["dataset", "variant"])[["max_weight", "eff_senses"]].mean().round(3).to_string())
    print()
    v = val[(val.method != "dm_subsense") | True]
    print(v.groupby(["variant", "method"])[["ari", "nmi"]].mean().round(3).to_string())
    print()
    print(val[val.variant == "refined"].pivot_table(index="label", columns="method", values="ari").round(3).to_string())


if __name__ == "__main__":
    main()
