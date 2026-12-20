"""Direction B, step 2b: re-run the dialogues that contained an unparseable answer.

In the original survey (ext_b_llm_survey.py) every answer was limited to
num_predict=8 tokens. mistral:7b and phi4-mini often began with a sentence
("The likelihood that this requirement ...") instead of the requested number or
Yes/No, so the answer was cut before it reached the number: 568 answers in 357
dialogues could not be parsed. Here every such dialogue is run again from its
first question with

* the same model, system prompt, questions, temperature (0.7) and per-step seed,
* the same question order as in the original dialogue (taken from the CSV),
* a larger budget (num_predict, default 128),
* a stricter rating parser: a number at the start of the answer, otherwise the
  last integer 0-100 in the answer that is followed by %, /100, "out of 100" or
  the end of a sentence; the matching rule is stored in `parse_rule`.

The whole dialogue is replaced (not only the failed step), because the failed
answer was part of the context of the later questions. Output:
experiments/direction_b/llm_responses_rerun.csv (same columns + parse_rule +
num_predict), and experiments/direction_b/llm_responses_merged.csv in which the
re-run dialogues replace the original ones.

    python scripts/ext_b_rerun_failed.py --num-predict 128
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

from ext_b_llm_survey import RATING, SYSTEM, YESNO, parse_yes_no
from ext_b_make_items import LABEL_TEXT, question

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "experiments" / "direction_b"


def chat(host, model, messages, temperature, seed, num_predict):
    body = json.dumps({"model": model, "messages": messages, "stream": False,
                       "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict, "num_thread": 2}}).encode()
    req = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read())["message"]["content"].strip()


NUM = r"(100|[1-9]?\d)(?:\.\d+)?"


def parse_rating_strict(text: str):
    t = text.strip()
    m = re.match(rf"^\**\s*{NUM}\b", t)
    if m:
        return float(m.group(1)), "leading_number"
    cands = list(re.finditer(rf"\b{NUM}\s*(%|/\s*100|out of 100|\.(?:\s|$)|$)", t))
    if cands:
        return float(cands[-1].group(1)), "last_marked_number"
    return None, "none"


def question_text(asks: str, condition: str, label_a: str, label_b: str) -> str:
    if condition in ("AB", "BA"):
        return question(asks) + YESNO
    if "&" in asks:
        return f"How likely is it that this requirement concerns BOTH {LABEL_TEXT[label_a]} AND {LABEL_TEXT[label_b]}?" + RATING
    return f"How likely is it that this requirement concerns {LABEL_TEXT[asks]}?" + RATING


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--num-predict", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    resp = pd.read_csv(DIR / "llm_responses.csv")
    items = pd.read_csv(DIR / "items.csv").set_index("item_id")
    failed = resp[resp.value.isna()][["participant", "item_id", "condition"]].drop_duplicates()
    if args.limit:
        failed = failed.head(args.limit)
    out_path = DIR / "llm_responses_rerun.csv"
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=["participant", "item_id", "condition"])
    seen = set(zip(done.participant, done.item_id, done.condition))
    print(f"{len(failed)} dialogues to re-run, {len(seen)} already done")

    for k, row in enumerate(failed.itertuples(index=False)):
        key = (row.participant, row.item_id, row.condition)
        if key in seen:
            continue
        orig = resp[(resp.participant == row.participant) & (resp.item_id == row.item_id) & (resp.condition == row.condition)].sort_values("step")
        model, sample = row.participant.split("#")
        item = items.loc[row.item_id]
        messages = [{"role": "system", "content": SYSTEM}]
        rows = []
        for step, asks in zip(orig.step, orig.asks):
            content = (f'Requirement: "{item.text}"\n\n' if step == 1 else "") + question_text(asks, row.condition, item.label_a, item.label_b)
            messages.append({"role": "user", "content": content})
            raw = chat(args.host, model, messages, args.temperature, int(sample) * 1009 + int(step), args.num_predict)
            messages.append({"role": "assistant", "content": raw})
            if row.condition in ("AB", "BA"):
                value, rule = parse_yes_no(raw), "yes_no"
            else:
                value, rule = parse_rating_strict(raw)
            rows.append({"participant": row.participant, "source": "llm", "model": model, "item_id": row.item_id,
                         "pair": orig.pair.iloc[0], "condition": row.condition, "step": int(step), "asks": asks,
                         "raw": raw, "value": value, "parse_rule": rule, "num_predict": args.num_predict})
        pd.DataFrame(rows).to_csv(out_path, mode="a", header=not out_path.exists(), index=False, encoding="utf-8")
        print(f"[{k + 1}/{len(failed)}] {key} -> {[r['value'] for r in rows]}", flush=True)

    rerun = pd.read_csv(out_path)
    keys = set(zip(rerun.participant, rerun.item_id, rerun.condition))
    keep = resp[[k not in keys for k in zip(resp.participant, resp.item_id, resp.condition)]]
    merged = pd.concat([keep, rerun.drop(columns=["parse_rule", "num_predict"])], ignore_index=True)
    merged.to_csv(DIR / "llm_responses_merged.csv", index=False, encoding="utf-8")
    print(f"merged: {len(merged)} rows, unparseable {merged.value.isna().sum()}; re-run unparseable {rerun.value.isna().sum()}")
    print(rerun.parse_rule.value_counts().to_string())


if __name__ == "__main__":
    main()
