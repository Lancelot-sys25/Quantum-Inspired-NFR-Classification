"""Density-matrix label model over LLM embeddings (Direction A).

A requirement is a pure state |psi> (unit vector) and every NFR label j is a
low-rank density matrix

    rho_j = sum_m w_jm |v_jm><v_jm|,   w_jm >= 0,  sum_m w_jm = 1,

whose k components ("sub-senses") are seeded from ISO/IEC 25010
sub-characteristic descriptions. The Born score of label j is

    s_j(psi) = <psi| rho_j |psi> = sum_m w_jm <v_jm|psi>^2  in [0, 1],

and a per-label monotone calibration p_j = sigmoid(a_j s_j + b_j) turns it into
a probability. Special cases:

* k = 1, ``center=False``, ``anchor=0``, no refinement: s_j is the squared
  cosine to the positive centroid, i.e. exactly the FISAT projection model
  (``QuantumInspiredNFRClassifier`` before interference) on the new features.
* ``operator="projector"``: rho_j is replaced by the rank-k projector
  P_j = Q_j Q_j^T (Q_j orthonormal), which allows sequential measurements
  ||P_b P_a psi||^2 used for the question-order analysis (Direction B).

States are mean-centred (removes the anisotropy of LLM embeddings) and lifted
with a constant "anchor" coordinate, psi = [z/||z||, beta] / sqrt(1 + beta^2).
Without the anchor the Born rule is sign-blind (a state opposite to a label
would score as high as one aligned with it); the anchor breaks this symmetry
while keeping the model a pure projection.

Because mean pooling is linear in the token vectors, every amplitude splits
exactly into token terms, so ``explain_tokens`` returns contributions that sum
to s_j (plus one anchor term) with no approximation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


def _unit(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    norm[norm == 0] = 1.0
    return x / norm


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


@dataclass
class TokenExplanation:
    tokens: list[str]
    contributions: np.ndarray  # one value per token, sums (with anchor) to score
    anchor: float
    score: float


class DensityMatrixLabelClassifier:
    def __init__(
        self,
        k: int = 3,
        init: str = "iso",
        iso_weight: float = 0.3,
        center: bool = True,
        anchor: float = 1.0,
        operator: str = "density",
        kmeans_iters: int = 10,
        refine_epochs: int = 200,
        learning_rate: float = 0.01,
        l2_to_init: float = 0.1,
        freeze_weights: bool = False,
        random_state: int = 42,
        device: str = "cpu",
    ):
        self.k = k
        self.init = init
        self.iso_weight = iso_weight
        self.center = center
        self.anchor = anchor
        self.operator = operator
        self.kmeans_iters = kmeans_iters
        self.refine_epochs = refine_epochs
        self.learning_rate = learning_rate
        self.l2_to_init = l2_to_init
        self.freeze_weights = freeze_weights
        self.random_state = random_state
        self.device = device

    # ------------------------------------------------------------------ states
    def _body(self, x: np.ndarray) -> np.ndarray:
        z = x - self.mu_ if self.center else x
        return _unit(z)

    def states(self, x: np.ndarray) -> np.ndarray:
        body = self._body(np.atleast_2d(x))
        if not self.anchor:
            return body
        extra = np.full((len(body), 1), self.anchor)
        return np.hstack([body, extra]) / np.sqrt(1.0 + self.anchor**2)

    def _lift(self, directions: np.ndarray) -> np.ndarray:
        """Lift a d-dim sense direction into the anchored space."""
        if not self.anchor:
            return _unit(directions)
        extra = np.ones((*directions.shape[:-1], 1))
        return _unit(np.concatenate([_unit(directions), extra], axis=-1))

    # --------------------------------------------------------------- fitting
    def fit(self, x: np.ndarray, y: np.ndarray, iso_senses: list[np.ndarray] | None = None):
        """x: (n, d) embeddings; y: (n, L); iso_senses[j]: (m_j, d) embeddings."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.random_state)
        self.mu_ = x.mean(axis=0) if self.center else np.zeros(x.shape[1])
        body = self._body(x)
        n_labels = y.shape[1]

        vectors = np.zeros((n_labels, self.k, x.shape[1]))
        weights = np.zeros((n_labels, self.k))
        for j in range(n_labels):
            pos = body[y[:, j] == 1]
            seeds = None
            if self.init == "iso" and iso_senses is not None and len(iso_senses[j]):
                seeds = self._body(np.asarray(iso_senses[j], dtype=np.float64))
            vectors[j], weights[j] = self._init_senses(pos, seeds, rng)

        self.vectors_ = self._lift(vectors)  # (L, k, D)
        self.weights_ = weights / weights.sum(axis=1, keepdims=True)
        self.init_vectors_ = self.vectors_.copy()

        psi = self.states(x)
        if self.refine_epochs > 0:
            self._refine(psi, y)
        else:
            self._calibrate(psi, y)
        return self

    def _init_senses(self, pos: np.ndarray, seeds: np.ndarray | None, rng) -> tuple[np.ndarray, np.ndarray]:
        k = self.k
        if len(pos) == 0:
            base = seeds if seeds is not None else rng.normal(size=(k, self.mu_.shape[0]))
            reps = np.resize(np.arange(len(base)), k)
            return _unit(base[reps]), np.ones(k)

        if k == 1:
            centroid = pos.mean(axis=0)
            if seeds is not None and self.iso_weight > 0:
                centroid = (1 - self.iso_weight) * _unit(centroid) + self.iso_weight * _unit(seeds.mean(axis=0))
            return _unit(centroid)[None, :], np.ones(1)

        # choose k seeds: ISO senses ranked by how many positives they attract,
        # completed with k-means++ draws from the positives.
        chosen = []
        if seeds is not None:
            votes = np.bincount(np.argmax(pos @ seeds.T, axis=1), minlength=len(seeds))
            order = np.argsort(-votes, kind="stable")
            chosen = [seeds[i] for i in order[:k]]
        while len(chosen) < k:
            if not chosen:
                chosen.append(pos[rng.integers(len(pos))])
                continue
            dist = 1 - np.max(pos @ np.array(chosen).T, axis=1)
            prob = np.clip(dist, 1e-12, None)
            chosen.append(pos[rng.choice(len(pos), p=prob / prob.sum())])
        anchors = _unit(np.array(chosen))
        centers = anchors.copy()

        # spherical k-means pulled towards the (ISO) anchors.
        alpha = self.iso_weight if seeds is not None else 0.0
        counts = np.zeros(k)
        for _ in range(self.kmeans_iters):
            assign = np.argmax(pos @ centers.T, axis=1)
            counts = np.bincount(assign, minlength=k).astype(float)
            for m in range(k):
                if counts[m] == 0:
                    continue
                mean = _unit(pos[assign == m].mean(axis=0))
                centers[m] = _unit((1 - alpha) * mean + alpha * anchors[m])
        return centers, counts + 1.0

    def _calibrate(self, psi: np.ndarray, y: np.ndarray) -> None:
        scores = self.born_scores_from_states(psi)
        self.a_ = np.ones(y.shape[1])
        self.b_ = np.zeros(y.shape[1])
        for j in range(y.shape[1]):
            if y[:, j].min() == y[:, j].max():
                self.a_[j], self.b_[j] = 0.0, (10.0 if y[0, j] else -10.0)
                continue
            lr = LogisticRegression(class_weight="balanced", C=100.0)
            lr.fit(scores[:, [j]], y[:, j])
            self.a_[j], self.b_[j] = float(lr.coef_[0, 0]), float(lr.intercept_[0])

    def _refine(self, psi: np.ndarray, y: np.ndarray) -> None:
        import torch

        torch.manual_seed(self.random_state)
        self._calibrate(psi, y)
        dev = torch.device(self.device)
        P = torch.tensor(psi, dtype=torch.float32, device=dev)
        Y = torch.tensor(y, dtype=torch.float32, device=dev)
        V0 = torch.tensor(self.init_vectors_, dtype=torch.float32, device=dev)
        V = torch.nn.Parameter(V0.clone())
        W = torch.nn.Parameter(torch.log(torch.tensor(self.weights_, dtype=torch.float32, device=dev)))
        A = torch.nn.Parameter(torch.tensor(self.a_, dtype=torch.float32, device=dev))
        B = torch.nn.Parameter(torch.tensor(self.b_, dtype=torch.float32, device=dev))
        pos = Y.sum(0).clamp(min=1)
        pos_weight = ((len(Y) - pos) / pos).clamp(max=50)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam([V, A, B] if self.freeze_weights else [V, W, A, B], lr=self.learning_rate)
        for _ in range(self.refine_epochs):
            opt.zero_grad()
            score = self._torch_scores(P, V, W)
            loss = loss_fn(A * score + B, Y)
            loss = loss + self.l2_to_init * ((torch.nn.functional.normalize(V, dim=-1) - V0) ** 2).sum(-1).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.vectors_ = torch.nn.functional.normalize(V, dim=-1).cpu().double().numpy()
            self.weights_ = torch.softmax(W, dim=1).cpu().double().numpy()
            self.a_ = A.cpu().double().numpy()
            self.b_ = B.cpu().double().numpy()

    def _torch_scores(self, P, V, W):
        import torch

        Vn = torch.nn.functional.normalize(V, dim=-1)
        if self.operator == "projector":
            Q, _ = torch.linalg.qr(Vn.transpose(1, 2))  # (L, D, k)
            amp = torch.einsum("nd,ldk->nlk", P, Q)
            return (amp**2).sum(-1)
        amp = torch.einsum("nd,lkd->nlk", P, Vn)
        return (torch.softmax(W, dim=1)[None] * amp**2).sum(-1)

    # ------------------------------------------------------------ inference
    def born_scores_from_states(self, psi: np.ndarray) -> np.ndarray:
        if self.operator == "projector":
            amp = np.einsum("nd,ldk->nlk", psi, self.projector_bases())
            return (amp**2).sum(-1)
        amp = np.einsum("nd,lkd->nlk", psi, self.vectors_)
        return (self.weights_[None] * amp**2).sum(-1)

    def born_scores(self, x: np.ndarray) -> np.ndarray:
        return self.born_scores_from_states(self.states(x))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a_ * self.born_scores(x) + self.b_)

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(int)

    # ------------------------------------------------------------ geometry
    def projector_bases(self) -> np.ndarray:
        """Orthonormal bases Q_j (L, D, k) spanning each label's senses."""
        return np.stack([np.linalg.qr(v.T)[0] for v in self.vectors_])

    def density_matrices(self) -> np.ndarray:
        return np.einsum("lk,lkd,lke->lde", self.weights_, self.vectors_, self.vectors_)

    def interference_matrix(self) -> np.ndarray:
        """Normalised Hilbert-Schmidt overlap Tr(rho_i rho_j)/sqrt(Tr rho_i^2 Tr rho_j^2).

        Computed in the k x k Gram space, never forming D x D matrices."""
        V, w = self.vectors_, self.weights_
        gram = np.einsum("ikd,jld->ijkl", V, V) ** 2
        overlap = np.einsum("ik,jl,ijkl->ij", w, w, gram)
        purity = np.sqrt(np.diag(overlap))
        return overlap / np.outer(purity, purity)

    def sequential_probability(self, x: np.ndarray, first: int, second: int) -> np.ndarray:
        """Born probability of answering 'yes' to label `first` and then to `second`:
        || P_second P_first psi ||^2 (Lüders rule). Non-commuting projectors
        give order effects: seq(a, b) != seq(b, a)."""
        Q = self.projector_bases()
        psi = self.states(x)
        after_first = (psi @ Q[first]) @ Q[first].T
        return ((after_first @ Q[second]) ** 2).sum(-1)

    # ------------------------------------------------------------ explanation
    def explain_tokens(
        self,
        tokens: list[str],
        token_vectors: np.ndarray,
        label: int,
        input_scale: float | None = None,
    ) -> TokenExplanation:
        """Exact decomposition of s_label into token terms (density operator).

        The sentence embedding used in ``fit`` must equal
        ``input_scale * token_vectors.mean(0)``; pass ``input_scale=None`` for
        un-normalised mean pooling and ``"unit"`` semantics are obtained by
        passing ``1/||mean||``.
        """
        H = np.asarray(token_vectors, dtype=np.float64)
        T = len(H)
        scale = 1.0 if input_scale is None else float(input_scale)
        parts = (scale * H - (self.mu_ if self.center else 0.0)) / T  # sum = z
        z = parts.sum(axis=0)
        n = np.linalg.norm(z) or 1.0
        c = np.sqrt(1.0 + self.anchor**2) if self.anchor else 1.0
        if self.operator == "projector":
            # s = ||Q^T psi||^2 = sum_m <q_m|psi>^2 with orthonormal q_m, unit weights
            V = self.projector_bases()[label].T
            w = np.ones(len(V))
        else:
            V = self.vectors_[label]
            w = self.weights_[label]
        d = H.shape[1]
        g = (parts @ V[:, :d].T) / (n * c)  # (T, k)
        bias = V[:, d] * self.anchor / c if self.anchor else np.zeros(len(V))
        amp = g.sum(axis=0) + bias
        token_contrib = g @ (w * amp)
        anchor_contrib = float(bias @ (w * amp))
        score = float((w * amp**2).sum())
        return TokenExplanation(list(tokens), token_contrib, anchor_contrib, score)
