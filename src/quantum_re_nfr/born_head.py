"""Born-rule output layer for an LLM classifier (Direction C).

The pooled hidden state h of the LLM is mapped to a unit state

    psi = normalize([W h, beta])  in R^(L*r + 1)

and every label j owns a *fixed, disjoint* r-dimensional block B_j of the
coordinates. The Born probability of label j is

    s_j = || P_j psi ||^2 = sum_{i in B_j} psi_i^2,    sum_j s_j <= 1,

turned into a decision with a monotone calibration p_j = sigmoid(a_j s_j + b_j).
The last coordinate is the anchor / "none" direction.

Concept erasure. Because the blocks are orthogonal, removing label j
(psi -> (I - P_j) psi, no renormalisation) changes s_j to 0 and leaves every
other s_i *exactly* unchanged. The usual linear head (logits = V h) has no such
guarantee: erasing the direction of label j from h moves the logits of every
label whose weight vector is not orthogonal to it. ``erase`` implements both.
"""

from __future__ import annotations

import torch
from torch import nn


class BornHead(nn.Module):
    def __init__(self, hidden: int, n_labels: int, rank: int = 4, anchor: float = 1.0):
        super().__init__()
        self.n_labels, self.rank, self.anchor = n_labels, rank, anchor
        self.proj = nn.Linear(hidden, n_labels * rank, bias=True)
        self.a = nn.Parameter(torch.full((n_labels,), 8.0))
        self.b = nn.Parameter(torch.full((n_labels,), -2.0))

    def state(self, h: torch.Tensor) -> torch.Tensor:
        z = self.proj(h)
        extra = torch.full((len(z), 1), self.anchor, device=z.device, dtype=z.dtype)
        return nn.functional.normalize(torch.cat([z, extra], dim=-1), dim=-1)

    def born(self, psi: torch.Tensor) -> torch.Tensor:
        blocks = psi[:, : self.n_labels * self.rank].reshape(len(psi), self.n_labels, self.rank)
        return (blocks**2).sum(-1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Returns logits a*s + b (use BCEWithLogits)."""
        return self.a * self.born(self.state(h)) + self.b

    def erase(self, h: torch.Tensor, label: int) -> torch.Tensor:
        psi = self.state(h).clone()
        psi[:, label * self.rank : (label + 1) * self.rank] = 0.0
        return self.a * self.born(psi) + self.b

    def erase_hidden(self, h: torch.Tensor, label: int) -> torch.Tensor:
        """Representation-level erasure, the analogue of LinearHead.erase: remove from h the
        r-dimensional row space of the label's block of W, then apply the full head."""
        Wj = self.proj.weight[label * self.rank : (label + 1) * self.rank]  # (r, H)
        Q, _ = torch.linalg.qr(Wj.T)                                        # (H, r)
        return self.forward(h - (h @ Q) @ Q.T)

    def token_contributions(self, tokens_h: torch.Tensor, label: int) -> torch.Tensor:
        """Exact split of s_label over tokens when h is the mean of tokens_h (T, H):
        psi_block = sum_t W h_t / (T * norm) (+ bias share), s = sum_t <psi_block, part_t>."""
        T = len(tokens_h)
        W, bias = self.proj.weight, self.proj.bias
        z = (tokens_h @ W.T + bias) / T  # (T, L*r), sums to proj(mean h)
        full = torch.cat([z.sum(0), torch.tensor([self.anchor], device=z.device, dtype=z.dtype)])
        norm = full.norm()
        sl = slice(label * self.rank, (label + 1) * self.rank)
        block = full[sl] / norm
        return (z[:, sl] / norm) @ block  # (T,), sums to s_label


class LinearHead(nn.Module):
    def __init__(self, hidden: int, n_labels: int):
        super().__init__()
        self.lin = nn.Linear(hidden, n_labels)

    def forward(self, h):
        return self.lin(h)

    def erase(self, h, label: int):
        """Remove the label's weight direction from h (rank-1 linear erasure)."""
        w = nn.functional.normalize(self.lin.weight[label], dim=0)
        h = h - (h @ w)[:, None] * w[None]
        return self.lin(h)

    erase_hidden = erase

    def token_contributions(self, tokens_h, label: int):
        return tokens_h @ self.lin.weight[label] / len(tokens_h)


class CosineHead(nn.Module):
    """Classical control for the normalised Born state: logit_j = softplus(g_j) * cos(h, w_j) + b_j.
    Like the Born head it only sees the direction of h, but it has no squared amplitudes,
    no disjoint subspaces and no anchor."""

    def __init__(self, hidden: int, n_labels: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_labels, hidden) * hidden ** -0.5)
        self.g = nn.Parameter(torch.full((n_labels,), 2.3))  # softplus(2.3) ~ 2.4
        self.b = nn.Parameter(torch.zeros(n_labels))

    def forward(self, h):
        cos = nn.functional.normalize(h, dim=-1) @ nn.functional.normalize(self.w, dim=-1).T
        return nn.functional.softplus(self.g) * 10 * cos + self.b

    def erase(self, h, label: int):
        w = nn.functional.normalize(self.w[label], dim=0)
        return self.forward(h - (h @ w)[:, None] * w[None])

    erase_hidden = erase

    def token_contributions(self, tokens_h, label: int):
        h = tokens_h.mean(0)
        w = nn.functional.normalize(self.w[label], dim=0)
        return nn.functional.softplus(self.g[label]) * 10 * (tokens_h @ w) / (len(tokens_h) * h.norm())


class BornLogitHead(BornHead):
    """Born head whose calibration acts on the log-odds of the Born probability,

        p_j = sigmoid(a_j * logit(s_j) + b_j),   a_j > 0,

    so s_j -> 0 forces p_j -> 0. With the plain BornHead an erased label keeps
    p_j = sigmoid(b_j) (its learned base rate); here erasure removes the label.
    The Born scores, disjoint subspaces and exact token split are unchanged.
    """

    eps = 1e-6

    def __init__(self, hidden: int, n_labels: int, rank: int = 4, anchor: float = 1.0):
        super().__init__(hidden, n_labels, rank, anchor)
        self.a = nn.Parameter(torch.zeros(n_labels))  # softplus(0.5413) ~ 1
        nn.init.constant_(self.a, 0.5413)
        self.b = nn.Parameter(torch.zeros(n_labels))

    def _logits(self, s: torch.Tensor) -> torch.Tensor:
        s = s.clamp(self.eps, 1 - self.eps)
        return nn.functional.softplus(self.a) * torch.log(s / (1 - s)) + self.b

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self._logits(self.born(self.state(h)))

    def erase(self, h: torch.Tensor, label: int) -> torch.Tensor:
        psi = self.state(h).clone()
        psi[:, label * self.rank : (label + 1) * self.rank] = 0.0
        return self._logits(self.born(psi))
