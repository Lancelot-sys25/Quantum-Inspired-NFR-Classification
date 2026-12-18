"""Figure: per-sub-sense token contributions of the density-matrix model.

dm_k3_iso is trained on an 80/20 split of NICE (Qwen-mean, as in the ERASER
run, seed 0). For test requirements with a gold label, the Born score of that
label is split exactly over tokens *and* sub-senses:

    s_j = sum_m w_m a_m^2,  a_m = sum_t g_tm + bias_m,
    phi_tm = w_m a_m g_tm   (sum over t and m, plus anchor terms, equals s_j).

Each learned sub-sense is named after the closest ISO/IEC 25010 description
(cosine in the centred space), which is reported with the figure.

    python scripts/ext_a_subsense_figure.py --label security --n 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ext_a_eraser import split
from quantum_re_nfr.datasets import load_dataset
from quantum_re_nfr.density_model import DensityMatrixLabelClassifier
from quantum_re_nfr.encoders import TextEncoder
from quantum_re_nfr.iso25010 import senses_for

ROOT = Path(__file__).resolve().parents[1]


def per_sense(model, H, j):
    T = len(H)
    parts = (H - model.mu_) / T
    z = parts.sum(0)
    n = np.linalg.norm(z)
    c = np.sqrt(1 + model.anchor**2)
    V, w = model.vectors_[j], model.weights_[j]
    d = H.shape[1]
    g = parts @ V[:, :d].T / (n * c)  # (T, k)
    bias = V[:, d] * model.anchor / c
    amp = g.sum(0) + bias
    phi = g * (w * amp)[None]  # (T, k)
    return phi, float((w * amp**2).sum()), float((w * amp * bias).sum())


def clean(tok: str) -> str:
    return tok.replace("Ġ", " ").replace("▁", " ").strip() or "␣"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="mean:Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--label", default="security")
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--l2", type=float, default=0.1)
    p.add_argument("--freeze-weights", action="store_true")
    p.add_argument("--out", default=str(ROOT / "paper" / "journal" / "fig_subsense"))
    args = p.parse_args()

    data = load_dataset("nice")
    enc = TextEncoder(args.encoder, device="cpu")
    X = enc.encode(data.texts)
    names = [list(senses_for(lab, "nice").keys()) for lab in data.labels]
    iso = [enc.encode(list(senses_for(lab, "nice").values())) for lab in data.labels]
    tr, te = split(data.y, args.seed)
    model = DensityMatrixLabelClassifier(k=3, init="iso", l2_to_init=args.l2, freeze_weights=args.freeze_weights, random_state=args.seed).fit(X[tr], data.y[tr], iso_senses=iso)
    j = data.labels.index(args.label)

    # name every learned sub-sense after the closest ISO description
    seeds = iso[j] - model.mu_
    seeds /= np.linalg.norm(seeds, axis=1, keepdims=True)
    V = model.vectors_[j][:, :-1]
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    sim = V @ seeds.T
    sense_names = [f"{names[j][int(np.argmax(s))]} ({s.max():.2f})" for s in sim]
    print("sub-senses:", sense_names, "weights:", np.round(model.weights_[j], 3))

    proba = model.predict_proba(X[te])[:, j]
    cand = [i for i in np.argsort(-proba) if data.y[te[i], j] == 1 and len(data.texts[te[i]].split()) <= 22][: args.n]
    texts = [data.texts[te[i]] for i in cand]
    toks, states = enc.token_states(texts)

    fig, axes = plt.subplots(len(texts), 1, figsize=(11, 1.9 * len(texts) + 0.6))
    axes = np.atleast_1d(axes)
    for ax, text, tk, H in zip(axes, texts, toks, states):
        phi, score, anchor = per_sense(model, H.astype(np.float64), j)
        check = model.born_scores_from_states(model.states(H.mean(0, keepdims=True)))[0, j]
        assert abs(score - check) < 1e-8 and abs(phi.sum() + anchor - score) < 1e-8, (score, check)
        keep = [t for t, s in enumerate(enc.special_mask(enc.token_ids([text])[0])) if not s][: len(tk)]
        M = phi[keep].T
        lim = np.abs(M).max()
        ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_yticks(range(len(sense_names)), [s.split(" (")[0] for s in sense_names], fontsize=8)
        ax.set_xticks(range(len(keep)), [clean(tk[t]) for t in keep], rotation=60, ha="right", fontsize=8)
        ax.set_title(f"s = {score:.3f}  (anchor term {anchor:+.3f})", fontsize=9, loc="left")
        print(f"\n{text}\n  score {score:.4f}, per-sense totals {np.round(phi.sum(0), 4)}")
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=160)
    print("saved", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
