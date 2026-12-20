"""Uniform loaders for the datasets used in the journal extension."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NICE_LABEL_COLUMNS = {
    "Availability (A)": "availability",
    "Fault Tolerance (FT)": "fault_tolerance",
    "Legal (L)": "legal",
    "Look & Feel (LF)": "look_and_feel",
    "Maintainability (MN)": "maintainability",
    "Operability (O)": "operability",
    "Performance (PE)": "performance",
    "Portability (PO)": "portability",
    "Scalability (SC)": "scalability",
    "Security (SE)": "security",
    "Usability (US)": "usability",
    "Other (OT)": "other",
}

PROMISE_CLASSES = {
    "A": "availability",
    "FT": "fault_tolerance",
    "L": "legal",
    "LF": "look_and_feel",
    "MN": "maintainability",
    "O": "operability",
    "PE": "performance",
    "PO": "portability",
    "SC": "scalability",
    "SE": "security",
    "US": "usability",
}


@dataclass(frozen=True)
class NFRDataset:
    name: str
    texts: list[str]
    y: np.ndarray  # (n, L) binary
    labels: list[str]
    multilabel: bool

    def __len__(self) -> int:
        return len(self.texts)


def _clean(text: str) -> str:
    text = str(text).strip()
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        text = text[1:-1]
    for old, new in {"\\92": "'", "\\93": '"', "\\94": '"'}.items():
        text = text.replace(old, new)
    return " ".join(text.split())


def load_nice(path: str | Path = "data/raw/PROMISE-relabeled-NICE.csv") -> NFRDataset:
    """NICE multi-label NFR dataset (same filtering as the FISAT paper)."""
    data = pd.read_csv(path).rename(columns=NICE_LABEL_COLUMNS)
    labels = list(NICE_LABEL_COLUMNS.values())
    data[labels] = data[labels].fillna(0).astype(int)
    data = data[data[labels].sum(axis=1) > 0].reset_index(drop=True)
    labels = [label for label in labels if data[label].sum() > 0]
    texts = data["RequirementText"].map(_clean).tolist()
    return NFRDataset("nice", texts, data[labels].to_numpy(dtype=int), labels, True)


def load_promise_exp(path: str | Path = "data/raw/PROMISE_exp.arff") -> NFRDataset:
    """PROMISE_exp: NFR rows only, single label encoded as one-hot."""
    rows = []
    in_data = False
    pattern = re.compile(r"^\s*(\d+)\s*,\s*'(.*)'\s*,\s*([A-Z]+)\s*$")
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        if line.lower() == "@data":
            in_data = True
            continue
        if not in_data:
            continue
        match = pattern.match(line)
        if match and match.group(3) in PROMISE_CLASSES:
            rows.append((_clean(match.group(2)), PROMISE_CLASSES[match.group(3)]))
    labels = sorted({label for _, label in rows}, key=list(PROMISE_CLASSES.values()).index)
    y = np.zeros((len(rows), len(labels)), dtype=int)
    for i, (_, label) in enumerate(rows):
        y[i, labels.index(label)] = 1
    return NFRDataset("promise_exp", [t for t, _ in rows], y, labels, False)


ISO_CHARACTERISTICS = {
    "2.1": "performance_efficiency",
    "2.2": "compatibility",
    "2.3": "usability",
    "2.4": "reliability",
    "2.5": "security",
    "2.6": "maintainability",
    "2.7": "portability",
}


def load_iso25010(view: str = "characteristic", min_count: int = 20, dedup: bool = True,
                  path: str | Path = "data/raw/ISO25010_hierarchical_processed_requirements.xlsx",
                  taxonomy: str | Path = "data/raw/ISO25010_taxonomy_nodes.csv") -> NFRDataset:
    """Hierarchical ISO/IEC 25010 dataset (Mendeley Data 10.17632/2k7fkxxwbt.1, CC BY 4.0).

    Only requirements with at least one NFR (2.x) label are kept; the PROMISE
    source and any text that also occurs in NICE are removed so that the two
    datasets are disjoint.
      view="characteristic"    -> 7 ISO characteristics (2.1 ... 2.7)
      view="subcharacteristic" -> leaf sub-characteristics with >= min_count rows
    The leaf codes of every row are kept in ``leaf_codes`` (used to check
    whether the learned sub-senses match the ISO sub-characteristics).
    """
    import ast

    frame = pd.read_excel(path)
    frame["codes"] = frame["valid_labels"].map(ast.literal_eval)
    frame["nfr"] = frame["codes"].map(lambda c: sorted({x for x in c if x.startswith("2.")}))
    frame = frame[(frame["nfr"].map(len) > 0) & (frame["source"] != "PROMISE")]
    norm = lambda t: re.sub(r"[^a-z0-9]", "", str(t).lower())  # noqa: E731
    nice_texts = {norm(t) for t in load_nice().texts}
    frame = frame[~frame["requirement_text"].map(lambda t: norm(t) in nice_texts)].reset_index(drop=True)
    if dedup:
        # 22 texts occur more than once (45 rows; 4 with differing labels). Keep one row per
        # normalised text with the union of its NFR codes, so that no text can be in both
        # the training and the test part of a split.
        frame["_key"] = frame["requirement_text"].map(norm)
        frame = (frame.groupby("_key", sort=False)
                 .agg({"requirement_text": "first", "source": "first",
                       "nfr": lambda rows: sorted({c for r in rows for c in r})})
                 .reset_index(drop=True))
    texts = frame["requirement_text"].map(_clean).tolist()

    if view == "characteristic":
        codes = list(ISO_CHARACTERISTICS)
        labels = [ISO_CHARACTERISTICS[c] for c in codes]
        y = np.array([[int(any(x == c or x.startswith(c + ".") for x in row)) for c in codes] for row in frame["nfr"]])
    else:
        names = pd.read_csv(taxonomy, dtype={"node_id": str}).set_index("node_id")["name"]
        counts = pd.Series([x for row in frame["nfr"] for x in row if x.count(".") == 2]).value_counts()
        codes = sorted(counts[counts >= min_count].index, key=lambda c: [int(p) for p in c.split(".")])
        labels = [re.sub(r"[^a-z0-9]+", "_", names[c].lower()).strip("_") for c in codes]
        y = np.array([[int(c in row) for c in codes] for row in frame["nfr"]])
        keep = y.sum(1) > 0
        y, texts = y[keep], [t for t, k in zip(texts, keep) if k]
        frame = frame[keep].reset_index(drop=True)
    data = NFRDataset(f"iso25010_{view[:4]}", texts, y, labels, True)
    object.__setattr__(data, "leaf_codes", frame["nfr"].tolist())
    return data


LOADERS = {
    "nice": load_nice,
    "promise_exp": load_promise_exp,
    "iso25010_char": lambda: load_iso25010("characteristic"),
    "iso25010_sub": lambda: load_iso25010("subcharacteristic"),
}


def load_dataset(name: str) -> NFRDataset:
    return LOADERS[name]()
