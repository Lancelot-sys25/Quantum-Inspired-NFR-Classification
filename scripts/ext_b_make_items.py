"""Direction B, step 1: choose ~120 requirements and build counterbalanced forms.

Design (Wang & Busemeyer, 2013 style)
------------------------------------
* 5 label pairs that annotators often confuse (PAIRS below), 24 items each:
  8 carry both labels, 6 only A, 6 only B, 4 neither (taken from NICE).
* 3 conditions per item:
    AB   - "Is it A? (yes/no)" then "Is it B? (yes/no)"
    BA   - the same two questions in reverse order
    CONJ - probability ratings 0-100 for A, B and "both A and B"
           (presented in random order)
* 3 forms (Latin square): item i is in condition (i + form) mod 3, so each
  participant sees every item once and every condition equally often.
  With 24-30 students, each form gets 8-10 people.

Outputs in experiments/direction_b/:
    items.csv            item_id, pair, text, gold labels
    form_{1,2,3}.csv     presentation order of every question per form
    llm_items.csv        same items for the LLM survey (all conditions)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quantum_re_nfr.datasets import load_nice

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [
    ("security", "usability"),
    ("performance", "scalability"),
    ("availability", "fault_tolerance"),
    ("usability", "look_and_feel"),
    ("operability", "maintainability"),
]
QUOTA = {"both": 8, "a_only": 6, "b_only": 6, "neither": 4}
CONDITIONS = ["AB", "BA", "CONJ"]
LABEL_TEXT = {
    "security": "Security",
    "usability": "Usability",
    "performance": "Performance",
    "scalability": "Scalability",
    "availability": "Availability",
    "fault_tolerance": "Fault tolerance",
    "look_and_feel": "Look and feel",
    "operability": "Operability",
    "maintainability": "Maintainability",
}


def select_items(seed: int) -> pd.DataFrame:
    data = load_nice(ROOT / "data/raw/PROMISE-relabeled-NICE.csv")
    rng = np.random.default_rng(seed)
    used: set[int] = set()
    rows = []
    for a, b in PAIRS:
        ia, ib = data.labels.index(a), data.labels.index(b)
        ya, yb = data.y[:, ia], data.y[:, ib]
        groups = {
            "both": np.flatnonzero((ya == 1) & (yb == 1)),
            "a_only": np.flatnonzero((ya == 1) & (yb == 0)),
            "b_only": np.flatnonzero((ya == 0) & (yb == 1)),
            "neither": np.flatnonzero((ya == 0) & (yb == 0)),
        }
        pools = {g: [int(i) for i in rng.permutation(idx) if int(i) not in used] for g, idx in groups.items()}
        picks = {g: pools[g][: QUOTA[g]] for g in QUOTA}
        # if a group is too small, top up the pair from the other groups (round robin)
        missing = sum(QUOTA.values()) - sum(len(v) for v in picks.values())
        while missing > 0:
            progressed = False
            for g in ["a_only", "b_only", "neither", "both"]:
                spare = [i for i in pools[g] if i not in picks[g]]
                if missing > 0 and spare:
                    picks[g].append(spare[0])
                    missing -= 1
                    progressed = True
            if not progressed:
                break
        for group, take in picks.items():
            for i in take:
                used.add(int(i))
                rows.append({"pair": f"{a}|{b}", "label_a": a, "label_b": b, "group": group, "nice_index": int(i),
                             "text": data.texts[i], "gold_a": int(ya[i]), "gold_b": int(yb[i]),
                             "gold_labels": ";".join(l for l, v in zip(data.labels, data.y[i]) if v)})
    items = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    items.insert(0, "item_id", [f"B{i + 1:03d}" for i in range(len(items))])
    return items


def question(label: str) -> str:
    return f"Does this requirement concern {LABEL_TEXT[label]}?"


def build_forms(items: pd.DataFrame, seed: int) -> dict[int, pd.DataFrame]:
    forms = {}
    for form in range(3):
        rng = np.random.default_rng(seed + form)
        rows = []
        for pos, (idx, item) in enumerate(items.iloc[rng.permutation(len(items))].iterrows()):
            cond = CONDITIONS[(idx + form) % 3]
            a, b = item.label_a, item.label_b
            base = {"form": form + 1, "position": pos + 1, "item_id": item.item_id, "condition": cond, "text": item.text}
            if cond in ("AB", "BA"):
                first, second = (a, b) if cond == "AB" else (b, a)
                rows.append({**base, "step": 1, "asks": first, "question": question(first), "response": "yes/no"})
                rows.append({**base, "step": 2, "asks": second, "question": question(second), "response": "yes/no"})
            else:
                trio = [(a, question(a).replace("Does this requirement concern", "How likely is it that this requirement concerns")),
                        (b, question(b).replace("Does this requirement concern", "How likely is it that this requirement concerns")),
                        (f"{a}&{b}", f"How likely is it that this requirement concerns BOTH {LABEL_TEXT[a]} AND {LABEL_TEXT[b]}?")]
                for step, k in enumerate(rng.permutation(3)):
                    rows.append({**base, "step": step + 1, "asks": trio[k][0], "question": trio[k][1], "response": "0-100"})
        forms[form + 1] = pd.DataFrame(rows)
    return forms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=str(ROOT / "experiments" / "direction_b"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = select_items(args.seed)
    items.to_csv(out / "items.csv", index=False, encoding="utf-8-sig")
    for form, frame in build_forms(items, args.seed).items():
        frame.to_csv(out / f"form_{form}.csv", index=False, encoding="utf-8-sig")
    print(items.groupby(["pair", "group"]).size().unstack(fill_value=0))
    print(f"{len(items)} items written to {out}")


if __name__ == "__main__":
    main()
