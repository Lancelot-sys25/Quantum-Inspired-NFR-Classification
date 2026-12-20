import torch

from quantum_re_nfr.born_head import BornHead, BornLogitHead, CosineHead, LinearHead


def _heads():
    torch.manual_seed(0)
    return [BornHead(16, 5, rank=3), BornLogitHead(16, 5, rank=3), LinearHead(16, 5), CosineHead(16, 5)]


def test_born_output_erasure_is_exact():
    torch.manual_seed(1)
    h = torch.randn(7, 16)
    for head in _heads()[:2]:
        base = head.born(head.state(h))
        for j in range(5):
            psi = head.state(h).clone()
            psi[:, j * 3 : (j + 1) * 3] = 0
            after = head.born(psi)
            assert torch.allclose(after[:, j], torch.zeros(7))
            others = [i for i in range(5) if i != j]
            assert torch.allclose(after[:, others], base[:, others])


def test_logit_head_erasure_drives_probability_to_floor():
    torch.manual_seed(2)
    head = BornLogitHead(16, 5, rank=3)
    p = torch.sigmoid(head.erase(torch.randn(4, 16), 2))[:, 2]
    # logit(1e-6) = -13.8; with a = softplus(0.5413) ~ 1 and b = 0 the probability is ~1e-6
    assert (p < 1e-5).all()


def test_hidden_level_erasure_removes_subspace():
    torch.manual_seed(3)
    h = torch.randn(6, 16)
    head = BornHead(16, 5, rank=3)
    Wj = head.proj.weight[3:6]
    Q, _ = torch.linalg.qr(Wj.T)
    h2 = h - (h @ Q) @ Q.T
    assert torch.allclose(h2 @ Wj.T, torch.zeros(6, 3), atol=1e-5)
    assert torch.allclose(head.erase_hidden(h, 1), head(h2))


def test_token_contributions_sum_to_score():
    torch.manual_seed(4)
    tokens = torch.randn(9, 16)
    h = tokens.mean(0, keepdim=True)
    for head in _heads():
        for j in range(5):
            c = head.token_contributions(tokens, j)
            if isinstance(head, (BornHead,)):
                target = head.born(head.state(h))[0, j]
                # the Born split covers the label block; the bias share is part of the token terms
                assert torch.allclose(c.sum(), target, atol=1e-5)
            elif isinstance(head, LinearHead):
                assert torch.allclose(c.sum(), (h @ head.lin.weight[j])[0], atol=1e-5)
            else:
                cos_term = head(h)[0, j] - head.b[j]
                assert torch.allclose(c.sum(), cos_term, atol=1e-4)
