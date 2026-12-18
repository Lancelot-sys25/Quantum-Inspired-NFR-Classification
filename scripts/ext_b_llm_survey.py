"""Direction B, step 2: run the same questionnaire on local LLMs (Ollama).

Every item is presented to every model in all three conditions (AB, BA, CONJ),
each repeated --samples times with temperature sampling, as a multi-turn chat
so that the first answer is in the context of the second question (the analogue
of a human answering questions one after another).

Output: experiments/direction_b/llm_responses.csv in the same long format as
the human data (participant = "<model>#<sample>").

    python scripts/ext_b_llm_survey.py --models qwen2.5:3b llama3.2:3b --samples 10
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ext_b_make_items import LABEL_TEXT, question

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    "You are an experienced requirements engineer. You will read one software requirement "
    "and answer questions about which quality attributes (non-functional requirement types) it concerns."
)
YESNO = " Answer with exactly one word: Yes or No."
RATING = " Answer with a single integer from 0 to 100 and nothing else."


def chat(host: str, model: str, messages: list[dict], temperature: float, seed: int) -> str:
    body = json.dumps({
        "model": model, "messages": messages, "stream": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": 8},
    }).encode()
    req = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["message"]["content"].strip()


def parse_yes_no(text: str):
    t = text.strip().lower()
    if t.startswith("yes"):
        return 1
    if t.startswith("no"):
        return 0
    m = re.search(r"\b(yes|no)\b", t)
    return None if not m else int(m.group(1) == "yes")


def parse_rating(text: str):
    m = re.search(r"\d+(\.\d+)?", text)
    return None if not m else float(np.clip(float(m.group()), 0, 100))


def run_item(host, model, item, condition, sample, temperature, rng):
    a, b = item.label_a, item.label_b
    intro = f'Requirement: "{item.text}"\n\n'
    messages = [{"role": "system", "content": SYSTEM}]
    rows = []
    if condition in ("AB", "BA"):
        order = [a, b] if condition == "AB" else [b, a]
        for step, label in enumerate(order, start=1):
            content = (intro if step == 1 else "") + question(label) + YESNO
            messages.append({"role": "user", "content": content})
            raw = chat(host, model, messages, temperature, seed=sample * 1009 + step)
            messages.append({"role": "assistant", "content": raw})
            rows.append({"step": step, "asks": label, "raw": raw, "value": parse_yes_no(raw)})
    else:
        trio = [
            (a, f"How likely is it that this requirement concerns {LABEL_TEXT[a]}?"),
            (b, f"How likely is it that this requirement concerns {LABEL_TEXT[b]}?"),
            (f"{a}&{b}", f"How likely is it that this requirement concerns BOTH {LABEL_TEXT[a]} AND {LABEL_TEXT[b]}?"),
        ]
        for step, k in enumerate(rng.permutation(3), start=1):
            content = (intro if step == 1 else "") + trio[k][1] + RATING
            messages.append({"role": "user", "content": content})
            raw = chat(host, model, messages, temperature, seed=sample * 1009 + step)
            messages.append({"role": "assistant", "content": raw})
            rows.append({"step": step, "asks": trio[k][0], "raw": raw, "value": parse_rating(raw)})
    return [{"participant": f"{model}#{sample}", "source": "llm", "model": model, "item_id": item.item_id,
             "pair": item.pair, "condition": condition, **r} for r in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--limit", type=int, help="only the first N items (pilot)")
    p.add_argument("--out", default=str(ROOT / "experiments" / "direction_b" / "llm_responses.csv"))
    args = p.parse_args()

    items = pd.read_csv(ROOT / "experiments" / "direction_b" / "items.csv")
    if args.limit:
        items = items.head(args.limit)
    out = Path(args.out)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    seen = set(zip(done.get("participant", []), done.get("item_id", []), done.get("condition", [])))
    for model in args.models:
        for sample in range(args.samples):
            rng = np.random.default_rng(sample)
            batch = []
            for item in items.itertuples():
                for condition in ("AB", "BA", "CONJ"):
                    if (f"{model}#{sample}", item.item_id, condition) in seen:
                        continue
                    batch.extend(run_item(args.host, model, item, condition, sample, args.temperature, rng))
            if batch:
                frame = pd.DataFrame(batch)
                frame.to_csv(out, mode="a", header=not out.exists(), index=False, encoding="utf-8")
            print(f"{model} sample {sample}: {len(batch)} answers")


if __name__ == "__main__":
    main()
