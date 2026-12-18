"""Sentence / token encoders with an on-disk cache (Direction A).

Two families are supported:

* ``st:<model>``   - a sentence-transformers model, using its own pooling.
* ``mean:<model>`` - any Hugging Face encoder or decoder LLM; the sentence
  state is the attention-masked *mean* of the last hidden layer. Mean pooling
  is linear in the token vectors, which is what makes the token-level
  explanation of the density-matrix model exact.

Embeddings are cached as ``.npy`` files under ``$NFR_CACHE`` (default
``D:/nckh/.cache/embeddings`` or ``<repo>/.cache/embeddings``).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np


def cache_dir() -> Path:
    default = Path(__file__).resolve().parents[3] / ".cache" / "embeddings"
    path = Path(os.environ.get("NFR_CACHE", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _key(spec: str, texts: list[str], suffix: str) -> Path:
    digest = hashlib.sha256(("\n".join(texts) + "|" + spec).encode("utf-8")).hexdigest()[:16]
    safe = spec.replace("/", "__").replace(":", "_")
    return cache_dir() / f"{safe}_{digest}_{suffix}.npy"


class TextEncoder:
    def __init__(self, spec: str, device: str | None = None, batch_size: int = 16, max_length: int = 128):
        if ":" not in spec:
            spec = "st:" + spec
        self.spec = spec
        self.kind, self.model_name = spec.split(":", 1)
        self.batch_size = batch_size
        self.max_length = max_length
        self._device = device
        self._model = None
        self._tokenizer = None

    # ------------------------------------------------------------------ utils
    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    def _load(self):
        if self._model is not None:
            return
        if self.kind == "st":
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        elif self.kind == "mean":
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._model = AutoModel.from_pretrained(self.model_name, torch_dtype=dtype).to(self.device).eval()
        else:
            raise ValueError(f"Unknown encoder kind: {self.kind}")

    # -------------------------------------------------------------- sentences
    def encode(self, texts: list[str], use_cache: bool = True) -> np.ndarray:
        texts = list(texts)
        path = _key(self.spec, texts, "sent")
        if use_cache and path.exists():
            return np.load(path)
        self._load()
        if self.kind == "st":
            emb = self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)
        else:
            emb = np.vstack([tok.mean(axis=0) for tok in self.token_states(texts)[1]])
        emb = emb.astype(np.float32)
        if use_cache:
            np.save(path, emb)
        return emb

    # ------------------------------------------------- re-encoding (ERASER)
    def token_ids(self, texts: list[str]) -> list[list[int]]:
        """Token ids exactly as used by ``token_states`` (``mean:`` encoders)."""
        self._load()
        return [self._tokenizer(t, truncation=True, max_length=self.max_length)["input_ids"] for t in texts]

    def special_mask(self, ids: list[int]) -> list[bool]:
        special = set(self._tokenizer.all_special_ids)
        return [i in special for i in ids]

    def encode_ids(self, id_lists: list[list[int]], return_tokens: bool = False):
        """Mean-pooled sentence states for already tokenised (possibly edited) inputs.
        The edited sequence is re-run through the encoder, so deleted tokens also
        disappear from the context of the remaining ones (ERASER protocol)."""
        import torch

        self._load()
        out, tokens = [], []
        pad = self._tokenizer.pad_token_id
        for start in range(0, len(id_lists), self.batch_size):
            batch = id_lists[start : start + self.batch_size]
            width = max(len(b) for b in batch)
            ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for r, seq in enumerate(batch):
                ids[r, : len(seq)] = torch.tensor(seq)
                mask[r, : len(seq)] = 1
            with torch.no_grad():
                hidden = self._model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state.float()
            m = mask.to(self.device).unsqueeze(-1).float()
            out.append(((hidden * m).sum(1) / m.sum(1)).cpu().numpy())
            if return_tokens:
                h = hidden.cpu().numpy()
                tokens.extend(h[r, : len(seq)] for r, seq in enumerate(batch))
        emb = np.vstack(out)
        return (emb, tokens) if return_tokens else emb

    # ----------------------------------------------------------------- tokens
    def token_states(self, texts: list[str]) -> tuple[list[list[str]], list[np.ndarray]]:
        """Token strings and token vectors whose mean is the sentence state.

        Only exact for ``mean:`` encoders (and ``st:`` models with mean pooling
        and no extra dense layer); used for intrinsic explanations.
        """
        import torch

        self._load()
        if self.kind == "st":
            outputs = self._model.encode(list(texts), output_value="token_embeddings", show_progress_bar=False)
            tokenizer = self._model.tokenizer
            tokens = []
            for text, out in zip(texts, outputs):
                ids = tokenizer(text, truncation=True, max_length=self._model.max_seq_length)["input_ids"]
                tokens.append(tokenizer.convert_ids_to_tokens(ids)[: len(out)])
            return tokens, [o.detach().float().cpu().numpy() for o in outputs]

        all_tokens, all_states = [], []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            enc = self._tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                hidden = self._model(**enc).last_hidden_state.float().cpu().numpy()
            mask = enc["attention_mask"].cpu().numpy().astype(bool)
            for row in range(len(batch)):
                ids = enc["input_ids"][row][mask[row]].tolist()
                all_tokens.append(self._tokenizer.convert_ids_to_tokens(ids))
                all_states.append(hidden[row][mask[row]])
        return all_tokens, all_states
