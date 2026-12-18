"""Faithfulness of LLM self-explanations vs. the intrinsic Born explanations.

Word-level ERASER at a 20 % budget on NICE (test part of the 80/20 split,
seed 0; every (requirement, gold label) pair). Each explanation is evaluated
on the model that produced it, and against random words for that same model,
so the comparison is "gain over random" (Madsen et al. style):

  LLM (Ollama, temperature 0): P(yes) = normalised probability of the first
      answer token (logprobs). Self-explanation = the words the LLM lists as
      showing the label (prompted separately, before any edit).
  dm_k3_iso_projector (Qwen3-Embedding-0.6B, mean pooling): exact Born token
      contributions summed per word; edited texts are re-encoded.

comprehensiveness = p(full) - p(text without the words)   (higher = better)
sufficiency       = p(full) - p(only the words)           (lower = better)

    python scripts/ext_c_selfexplain.py --llm qwen2.5:3b
"""

from __future__ import annotations

import argparse
import json
import math
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ext_a_eraser import split
from quantum_re_nfr.datasets import load_dataset
from quantum_re_nfr.density_model import DensityMatrixLabelClassifier
from quantum_re_nfr.encoders import TextEncoder
from quantum_re_nfr.iso25010 import senses_for

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ("You are an experienced requirements engineer. You will read one software requirement "
          "and answer questions about which quality attributes (non-functional requirement types) it concerns.")
WORD = re.compile(r"\S+")


def norm(w: str) -> str:
    return re.sub(r"[^\w]", "", w.lower())


def label_name(label: str) -> str:
    return label.replace("_", " ")


def chat(host, model, messages, num_predict, logprobs=False):
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": num_predict}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=10)
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def p_yes(host, model, text, label):
    q = f"Requirement: {text}\n\nDoes this requirement concern {label_name(label)}? Answer with exactly one word: Yes or No."
    out = chat(host, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], 1, logprobs=True)
    yes = no = 0.0
    for t in out["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        if w == "yes":
            yes += math.exp(t["logprob"])
        elif w == "no":
            no += math.exp(t["logprob"])
    if yes + no == 0:
        return 1.0 if out["message"]["content"].strip().lower().startswith("yes") else 0.0
    return yes / (yes + no)


def self_explanation(host, model, text, label, budget):
    q = (f"Requirement: {text}\n\nWhich words of this requirement show that it concerns {label_name(label)}? "
         f"List at most {budget} words, copied exactly from the requirement, separated by commas, and nothing else.")
    out = chat(host, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], 60)
    return [norm(w) for w in re.split(r"[,\n;]", out["message"]["content"]) for w in w.split() if norm(w)]


def pick(words, listed, budget):
    """Positions of the listed words in the text (first occurrences, listed order)."""
    chosen = []
    for target in listed:
        for pos, w in enumerate(words):
            if norm(w) == target and pos not in chosen:
                chosen.append(pos)
                break
        if len(chosen) == budget:
            break
    return chosen


def edit(words, positions, keep):
    s = set(positions)
    return " ".join(w for i, w in enumerate(words) if (i in s) == keep) or "."


def dm_word_scores(enc, model, text, j):
    tok = enc._tokenizer(text, truncation=True, max_length=enc.max_length, return_offsets_mapping=True)
    _, H = enc.encode_ids([tok["input_ids"]], return_tokens=True)
    contrib = model.explain_tokens([], H[0], j).contributions
    spans = [(m.start(), m.end()) for m in WORD.finditer(text)]
    scores = np.zeros(len(spans))
    for c, (a, b) in zip(contrib, tok["offset_mapping"]):
        if b <= a:
            continue
        for w, (s, e) in enumerate(spans):
            if a < e and b > s:
                scores[w] += c
                break
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default="qwen2.5:3b")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--encoder", default="mean:Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--fraction", type=float, default=0.2)
    p.add_argument("--random-trials", type=int, default=3)
    p.add_argument("--limit", type=int, help="max (requirement, label) pairs")
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_c" / "selfexplain"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load_dataset("nice")
    enc = TextEncoder(args.encoder, device="cpu")
    X = enc.encode(data.texts)
    iso = [enc.encode(list(senses_for(lab).values())) for lab in data.labels]
    tr, te = split(data.y, 0)
    dm = DensityMatrixLabelClassifier(k=3, init="iso", operator="projector", random_state=0).fit(X[tr], data.y[tr], iso_senses=iso)

    def dm_p(texts, j):
        ids = enc.token_ids(texts)
        return dm.predict_proba(enc.encode_ids(ids))[:, j]

    pairs = [(i, j) for i in te for j in np.flatnonzero(data.y[i])]
    if args.limit:
        pairs = pairs[: args.limit]
    detail_path = out / f"detail_{args.llm.replace(':', '_')}.csv"
    done = set()
    if detail_path.exists():
        prev = pd.read_csv(detail_path)
        done = set(zip(prev["sample"], prev["label"]))
    rng = np.random.default_rng(0)
    for n, (i, j) in enumerate(pairs):
        text, label = data.texts[i], data.labels[j]
        rnd_states = [rng.permutation(10**6) for _ in range(args.random_trials)]  # keep rng stream identical on resume
        if (int(i), label) in done:
            continue
        words = WORD.findall(text)
        if len(words) < 3:
            continue
        budget = max(1, round(args.fraction * len(words)))
        rows = []
        # ---- LLM self-explanation
        full = p_yes(args.host, args.llm, text, label)
        listed = self_explanation(args.host, args.llm, text, label, budget)
        sel = pick(words, listed, budget)
        k = len(sel)
        methods = {"self": sel} if k else {}
        for r in range(args.random_trials):
            if k:
                methods[f"random{r}"] = [int(x) for x in np.argsort(rnd_states[r][: len(words)])[:k]]
        for mname, pos in methods.items():
            comp = full - p_yes(args.host, args.llm, edit(words, pos, keep=False), label)
            suff = full - p_yes(args.host, args.llm, edit(words, pos, keep=True), label)
            rows.append({"model": "llm", "method": "random" if mname.startswith("random") else "self", "k": k})
            rows[-1].update(full=full, comprehensiveness=comp, sufficiency=suff)
        # ---- dm projector, intrinsic Born explanation, budget words
        dfull = float(dm_p([text], j)[0])
        scores = dm_word_scores(enc, dm, text, j)
        dm_methods = {"intrinsic": [int(x) for x in np.argsort(-scores)[:budget]]}
        for r in range(args.random_trials):
            dm_methods[f"random{r}"] = [int(x) for x in np.argsort(rnd_states[r][: len(words)])[:budget]]
        edits = []
        for pos in dm_methods.values():
            edits += [edit(words, pos, keep=False), edit(words, pos, keep=True)]
        probs = dm_p(edits, j)
        for m, mname in enumerate(dm_methods):
            rows.append({"model": "dm_projector", "method": "random" if mname.startswith("random") else "intrinsic", "k": budget,
                         "full": dfull, "comprehensiveness": dfull - probs[2 * m], "sufficiency": dfull - probs[2 * m + 1]})
        for r in rows:
            r.update(sample=int(i), label=label, n_words=len(words), budget=budget, listed=" ".join(listed))
        pd.DataFrame(rows).to_csv(detail_path, mode="a", header=not detail_path.exists(), index=False)
        print(f"{n + 1}/{len(pairs)} {label}: llm p={full:.2f} k={k}/{budget}, dm p={dfull:.2f}", flush=True)

    df = pd.read_csv(detail_path)
    inst = df.groupby(["sample", "label", "model", "method"])[["comprehensiveness", "sufficiency", "full", "k"]].mean().reset_index()
    summ = inst.groupby(["model", "method"]).agg(comprehensiveness=("comprehensiveness", "mean"), sufficiency=("sufficiency", "mean"),
                                                 mean_full=("full", "mean"), mean_k=("k", "mean"), n=("sample", "size")).round(4)
    summ.to_csv(out / f"summary_{args.llm.replace(':', '_')}.csv")
    print(summ.to_string())
    # ERASER explains a *positive* decision: restrict to pairs the model itself accepts (p >= 0.5)
    pos = inst[inst["full"] >= 0.5]
    summ_pos = pos.groupby(["model", "method"]).agg(comprehensiveness=("comprehensiveness", "mean"), sufficiency=("sufficiency", "mean"),
                                                    mean_full=("full", "mean"), mean_k=("k", "mean"), n=("sample", "size")).round(4)
    summ_pos.to_csv(out / f"summary_accepted_{args.llm.replace(':', '_')}.csv")
    print("\naccepted pairs only (p_full >= 0.5):\n" + summ_pos.to_string())


if __name__ == "__main__":
    main()
