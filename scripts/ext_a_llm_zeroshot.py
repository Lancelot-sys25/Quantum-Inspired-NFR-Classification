"""Direction A, review addition: zero-shot LLM baseline on NICE.

A local instruction-tuned LLM (Ollama) receives every requirement together
with the eleven NICE labels and their one-sentence definitions (the same
ISO/IEC 25010-based definitions that initialise the density-matrix model) and
lists the labels that apply. No labelled example is used, so the result is
directly comparable with the few-shot protocol: it is scored on exactly the
test set of each few-shot repeat (same seeds as ext_a_run.py) and on all 381
requirements. Temperature 0; the "at least one label" rule is applied by
falling back to the first label named, or to `usability` if none is parseable
(the count of such cases is reported).

    python scripts/ext_a_llm_zeroshot.py --model qwen2.5:3b
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ext_a_run import fewshot_split
from quantum_re_nfr.datasets import load_dataset
from quantum_re_nfr.iso25010 import label_definition

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"availability": "Availability", "fault_tolerance": "Fault tolerance", "legal": "Legal",
         "look_and_feel": "Look and feel", "maintainability": "Maintainability", "operability": "Operability",
         "performance": "Performance", "portability": "Portability", "scalability": "Scalability",
         "security": "Security", "usability": "Usability"}


def prompt(text: str, labels: list[str]) -> str:
    defs = "\n".join(f"- {NAMES[l]}: {label_definition(l)}" for l in labels)
    return ("Classify the software requirement below into one or more non-functional requirement types.\n"
            f"Types and definitions:\n{defs}\n\n"
            f'Requirement: "{text}"\n\n'
            "Answer with the names of ALL types that apply, separated by commas, and nothing else.")


def ask(host, model, content):
    body = json.dumps({"model": model, "stream": False, "messages": [{"role": "user", "content": content}],
                       "options": {"temperature": 0, "seed": 0, "num_predict": 48, "num_thread": 2}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())["message"]["content"]


def parse(raw: str, labels: list[str]):
    t = raw.lower()
    hits = [(t.find(NAMES[l].lower()), l) for l in labels if NAMES[l].lower() in t]
    return [l for _, l in sorted(hits)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5:3b")
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_a" / "rerun"))
    args = p.parse_args()
    data = load_dataset("nice")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"nice_llm_zeroshot_{args.model.replace(':', '-')}_raw.csv"
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["idx", "raw"])
    have = set(done.idx)
    for i, text in enumerate(data.texts):
        if i in have:
            continue
        raw = ask(args.host, args.model, prompt(text, data.labels))
        pd.DataFrame([{"idx": i, "raw": raw}]).to_csv(cache, mode="a", header=not cache.exists(), index=False)
        print(i, repr(raw[:80]), flush=True)
    raw = pd.read_csv(cache).sort_values("idx")
    pred = np.zeros_like(data.y)
    fallback = 0
    for i, r in zip(raw.idx, raw.raw):
        got = parse(str(r), data.labels)
        if not got:
            got, fallback = ["usability"], fallback + 1
        pred[i, [data.labels.index(l) for l in got]] = 1

    def mf1(idx):
        y, pr = data.y[idx], pred[idx]
        present = y.sum(0) > 0
        return f1_score(y[:, present], pr[:, present], average="macro", zero_division=0)

    rows = [{"scope": "all_381", "shots": None, "repeat": None, "macro_f1": mf1(np.arange(len(data))),
             "micro_f1": f1_score(data.y, pred, average="micro", zero_division=0)}]
    for shots in (2, 5, 10):
        for r in range(args.repeats):
            _, te = fewshot_split(data.y, shots, args.seed + r)
            rows.append({"scope": "fewshot_test", "shots": shots, "repeat": r, "macro_f1": mf1(te),
                         "micro_f1": f1_score(data.y[te], pred[te], average="micro", zero_division=0)})
    res = pd.DataFrame(rows)
    res.to_csv(out / f"nice_llm_zeroshot_{args.model.replace(':', '-')}_scores.csv", index=False)
    print(res.groupby(["scope", "shots"], dropna=False)[["macro_f1", "micro_f1"]].mean().round(4))
    print(f"unparseable -> fallback: {fallback}; mean labels predicted {pred.sum(1).mean():.2f} (gold {data.y.sum(1).mean():.2f})")


if __name__ == "__main__":
    main()
