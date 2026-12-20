"""Direction C: LoRA fine-tuning of a small LLM with a Born-rule output layer.

Compares, with identical backbone, LoRA settings, folds and seeds:
  born    - BornHead (disjoint label subspaces, Born probabilities)
  linear  - standard linear head (logits = V h)

Reported per fold: Macro/Micro-F1, LRAP, Macro-AP, ECE (expected calibration
error, 10 bins, averaged over labels), concept erasure (drop of the erased
label's probability and mean |change| of all *other* labels), and ERASER
comprehensiveness / sufficiency of each head's exact token attributions at 20 %
(edited inputs are re-encoded).

    python scripts/ext_c_train.py --model Qwen/Qwen2.5-0.5B --folds 5 --epochs 8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ext_a_run import best_threshold, metrics
from quantum_re_nfr.born_head import BornHead, BornLogitHead, CosineHead, LinearHead
from quantum_re_nfr.datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]


class Classifier(nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base, self.head = base, head

    def token_states(self, ids, mask):
        return self.base(input_ids=ids, attention_mask=mask).last_hidden_state.float()

    def pooled(self, ids, mask):
        h = self.token_states(ids, mask)
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1)

    def forward(self, ids, mask):
        return self.head(self.pooled(ids, mask))


def build(args, n_labels, head_kind, device):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    # use_kernels=False: hub kernels (liger) need triton, which has no Windows build
    base = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32, use_kernels=False)
    base.use_kernels = False
    base = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    hidden = base.config.hidden_size
    if head_kind == "born":
        head = BornHead(hidden, n_labels, rank=args.rank)
    elif head_kind == "born_logit":
        head = BornLogitHead(hidden, n_labels, rank=args.rank)
    elif head_kind == "cosine":
        head = CosineHead(hidden, n_labels)
    else:
        head = LinearHead(hidden, n_labels)
    return Classifier(base, head).to(device)


def batches(tok, texts, idx, size, device, shuffle=False, rng=None):
    idx = np.array(idx)
    if shuffle:
        idx = rng.permutation(idx)
    for s in range(0, len(idx), size):
        part = idx[s : s + size]
        enc = tok([texts[i] for i in part], padding=True, truncation=True, max_length=96, return_tensors="pt")
        yield part, enc["input_ids"].to(device), enc["attention_mask"].to(device)


def train(model, tok, texts, y, tr, args, device, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    pos = y[tr].sum(0).clip(min=1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / pos, dtype=torch.float32, device=device).clamp(max=20))
    model.train()
    for _ in range(args.epochs):
        for part, ids, mask in batches(tok, texts, tr, args.batch, device, shuffle=True, rng=rng):
            loss = loss_fn(model(ids, mask), torch.tensor(y[part], dtype=torch.float32, device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    model.eval()


@torch.no_grad()
def predict(model, tok, texts, idx, device, batch=16):
    out = []
    for _, ids, mask in batches(tok, texts, idx, batch, device):
        out.append(torch.sigmoid(model(ids, mask)).cpu().numpy())
    return np.vstack(out)


def ece(y, p, bins=10):
    vals = []
    for j in range(y.shape[1]):
        edges = np.linspace(0, 1, bins + 1)
        which = np.clip(np.digitize(p[:, j], edges) - 1, 0, bins - 1)
        e = 0.0
        for b in range(bins):
            m = which == b
            if m.any():
                e += m.mean() * abs(p[m, j].mean() - y[m, j].mean())
        vals.append(e)
    return float(np.mean(vals))


def platt(y_val, p_val, p_test):
    """Per-label post-hoc Platt scaling fitted on validation probabilities, so
    that both heads are compared after the same recalibration."""
    from sklearn.linear_model import LogisticRegression

    out = p_test.copy()
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))  # noqa: E731
    for j in range(y_val.shape[1]):
        if y_val[:, j].min() == y_val[:, j].max():
            continue
        lr = LogisticRegression(C=1.0).fit(logit(p_val[:, [j]]), y_val[:, j])
        out[:, j] = lr.predict_proba(logit(p_test[:, [j]]))[:, 1]
    return out


@torch.no_grad()
def erasure(model, tok, texts, y, idx, device, n_labels, hidden_level=False):
    """Mean |change| of the erased label and of all other labels, plus, on the
    requirements that carry the erased label, its probability before and after
    erasure (an effective erasure drives the latter to ~0)."""
    target, side, before_pos, after_pos = [], [], [], []
    for pos, ids, mask in batches(tok, texts, idx, 16, device):
        h = model.pooled(ids, mask)
        base = torch.sigmoid(model.head(h))
        yb = torch.tensor(y[pos], device=base.device, dtype=torch.bool)
        for j in range(n_labels):
            after = torch.sigmoid(model.head.erase_hidden(h, j) if hidden_level else model.head.erase(h, j))
            diff = (after - base).abs()
            target.append(diff[:, j].mean().item())
            others = torch.cat([diff[:, :j], diff[:, j + 1 :]], dim=1)
            side.append(others.mean().item())
            sel = yb[:, j]
            before_pos.extend(base[sel, j].tolist())
            after_pos.extend(after[sel, j].tolist())
    return float(np.mean(target)), float(np.mean(side)), float(np.mean(before_pos)), float(np.mean(after_pos))


@torch.no_grad()
def eraser(model, tok, texts, y, idx, device, q=0.2):
    comp, suff = [], []
    special = set(tok.all_special_ids)
    for i in idx:
        enc = tok(texts[i], truncation=True, max_length=96, return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        cand = [t for t, v in enumerate(ids) if v not in special]
        if len(cand) < 2:
            continue
        t_ids = torch.tensor([ids], device=device)
        H = model.token_states(t_ids, torch.ones_like(t_ids))[0]
        k = max(1, int(round(q * len(cand))))
        for j in np.flatnonzero(y[i]):
            contrib = model.head.token_contributions(H, int(j)).cpu().numpy()
            top = set([t for t in np.argsort(-contrib) if t in cand][:k])
            variants = [ids, [v for t, v in enumerate(ids) if t not in top], [v for t, v in enumerate(ids) if t in top or v in special]]
            p = []
            for v in variants:
                t = torch.tensor([v], device=device)
                p.append(torch.sigmoid(model(t, torch.ones_like(t)))[0, j].item())
            comp.append(p[0] - p[1])
            suff.append(p[0] - p[2])
    return float(np.mean(comp)), float(np.mean(suff))


def main():
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nice")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--heads", nargs="+", default=["born", "linear"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, help="stop after this many folds (smoke test)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--rank", type=int, default=4, help="subspace size per label (Born head)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(ROOT / "reports" / "ext_c"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_dataset(args.dataset)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    texts, y = data.texts, data.y
    rows = []
    splitter = MultilabelStratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for f, (tr, te) in enumerate(splitter.split(np.zeros(len(y)), y)):
        if args.max_folds is not None and f >= args.max_folds:
            break
        rng = np.random.default_rng(args.seed + f)
        perm = rng.permutation(tr)
        itr, iva = perm[: int(0.85 * len(perm))], perm[int(0.85 * len(perm)) :]
        for head in args.heads:
            t0 = time.time()
            torch.manual_seed(args.seed + f)
            model = build(args, y.shape[1], head, device)
            train(model, tok, texts, y, itr, args, device, args.seed + f)
            val_proba = predict(model, tok, texts, iva, device)
            thr = best_threshold(y[iva], val_proba)
            proba = predict(model, tok, texts, te, device)
            m = metrics(y[te], proba, thr)
            cal = platt(y[iva], val_proba, proba)
            e_target, e_side, p_before, p_after = erasure(model, tok, texts, y, te, device, y.shape[1])
            h_target, h_side, _, h_after = erasure(model, tok, texts, y, te, device, y.shape[1], hidden_level=True)
            comp, suff = eraser(model, tok, texts, y, te, device)
            rows.append({"seed": args.seed, "fold": f, "head": head, **m, "ece": ece(y[te], proba), "ece_platt": ece(y[te], cal),
                         "erase_target_change": e_target,
                         "erase_other_change": e_side, "p_pos_before_erase": p_before, "p_pos_after_erase": p_after,
                         "erase_hidden_target_change": h_target, "erase_hidden_other_change": h_side, "p_pos_after_erase_hidden": h_after,
                         "eraser_comp": comp, "eraser_suff": suff, "seconds": time.time() - t0})
            pred_dir = Path(args.out) / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pred_dir / f"{data.name}_{args.model.split('/')[-1]}_s{args.seed}_f{f}_{head}.npz",
                                test_idx=te, proba=proba, proba_platt=cal, threshold=thr)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            del model
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{data.name}_{args.model.split('/')[-1]}_s{args.seed}"
    res = pd.DataFrame(rows)
    res.to_csv(out / f"{tag}_folds.csv", index=False)
    summary = res.drop(columns=["fold", "seed"]).groupby("head").agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(out / f"{tag}_summary.csv")
    (out / f"{tag}_metadata.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
