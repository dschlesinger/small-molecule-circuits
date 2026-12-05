"""TopK / BatchTopK activation tests."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from molcircuits.transcoder.topk import (  # noqa: E402
    BatchTopK,
    TopK,
    batch_topk_activation,
    topk_activation,
    topk_mask,
)


def test_topk_mask_selects_largest():
    x = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
    mask = topk_mask(x, 2)
    assert mask.tolist() == [[False, True, True, False]]


def test_topk_mask_k_zero_and_k_too_large():
    x = torch.randn(3, 7)
    assert topk_mask(x, 0).sum() == 0
    assert topk_mask(x, 100).all()


def test_topk_activation_is_sparse_and_nonnegative():
    L, N, F, k = 3, 16, 64, 5
    preacts = torch.randn(L, N, F)
    acts = topk_activation(preacts, k)
    assert acts.shape == preacts.shape
    assert (acts >= 0).all(), "TopK output must be post-ReLU"
    nnz = (acts != 0).sum(dim=-1)
    assert (nnz <= k).all(), "no token may exceed k active latents"


def test_topk_keeps_the_right_values():
    preacts = torch.tensor([[[-1.0, 4.0, 0.5, 9.0, -3.0]]])
    acts = topk_activation(preacts, 2)
    assert acts.squeeze().tolist() == [0.0, 4.0, 0.0, 9.0, 0.0]


def test_topk_all_negative_gives_zeros():
    """ReLU-then-TopK: a token whose pre-activations are all negative is silent."""
    preacts = -torch.rand(2, 4, 10) - 0.1
    acts = topk_activation(preacts, 3)
    assert acts.abs().sum() == 0


def test_topk_module_matches_function():
    preacts = torch.randn(2, 8, 32)
    assert torch.equal(TopK(4)(preacts), topk_activation(preacts, 4))


def test_topk_gradient_flows_only_through_selected():
    preacts = torch.randn(1, 1, 8, requires_grad=True)
    acts = topk_activation(preacts, 3)
    acts.sum().backward()
    grad_nnz = int((preacts.grad != 0).sum())
    act_nnz = int((acts != 0).sum())
    assert grad_nnz == act_nnz <= 3


def test_batch_topk_total_budget_per_layer():
    L, N, F, k = 2, 10, 20, 3
    preacts = torch.rand(L, N, F) + 0.01  # all positive so nothing is ReLU'd away
    acts, thr = batch_topk_activation(preacts, k)
    assert acts.shape == preacts.shape
    assert thr.shape == (L,)
    for l in range(L):
        assert int((acts[l] != 0).sum()) == k * N


def test_batch_topk_may_be_uneven_across_tokens():
    """A token with uniformly large pre-activations should grab more than k."""
    L, N, F, k = 1, 4, 8, 2
    preacts = torch.full((L, N, F), 0.01)
    preacts[0, 0] = 10.0  # token 0 dominates
    acts, _ = batch_topk_activation(preacts, k)
    per_token = (acts[0] != 0).sum(dim=-1)
    assert int(per_token[0]) > k
    assert int(acts.count_nonzero()) == k * N


def test_batch_topk_threshold_path_is_deterministic():
    preacts = torch.rand(2, 6, 12)
    thr = torch.tensor([0.5, 0.5])
    acts, _ = batch_topk_activation(preacts, 3, threshold=thr)
    expected = torch.relu(preacts) * (torch.relu(preacts) >= 0.5)
    assert torch.allclose(acts, expected)


def test_batch_topk_module_learns_a_threshold():
    mod = BatchTopK(k=2, n_layers=2)
    mod.train()
    preacts = torch.rand(2, 16, 10) + 0.1
    mod(preacts)
    assert bool(mod.initialised.item())
    assert (mod.threshold > 0).all()
    mod.eval()
    out = mod(preacts)
    assert out.shape == preacts.shape


def test_batch_topk_2d_input_round_trips():
    preacts = torch.rand(5, 9)
    acts, thr = batch_topk_activation(preacts, 2)
    assert acts.shape == preacts.shape
    assert thr.shape == (1,)
