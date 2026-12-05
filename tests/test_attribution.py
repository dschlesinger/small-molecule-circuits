"""Attribution correctness tests.

The load-bearing one is
:func:`test_grad_x_act_equals_the_true_ablation_effect_for_a_linear_readout`.
For a linear readout on mean-pooled latents the grad-x-activation score is not
an approximation of the ablation effect -- it *is* the ablation effect,
analytically::

    yhat = sum_{l,i} w[l,i] * mean_t a[l,m,t,i] + c
    d yhat / d a[l,m,t,i] = w[l,i] / T_m
    sum_t a * dyhat/da = w[l,i] * mean_t a[l,m,t,i] = yhat - yhat|_{a[l,:,i]=0}

so any discrepancy beyond float noise means the pooling, the gradient or the
readout wiring is wrong. The other tests cover shapes, the zero-latent case, and
the frozen-LayerNorm / frozen-attention machinery that the propagated path needs.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from molcircuits.eval.attribution import (  # noqa: E402
    AttributionResult,
    FrozenGraph,
    LatentReplacementRunner,
    LinearLatentReadout,
    attribute,
    live_latent_mask,
    pool_latents,
    verify_attribution,
)
from molcircuits.models.chemberta import TinyChemBERTaModel  # noqa: E402
from molcircuits.transcoder.clt import CrossLayerTranscoder  # noqa: E402

SMILES = [
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "c1ccccc1N",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CCCCCCCO",
    "C1CCNCC1",
]

N_LAYERS, D_MODEL, D_LATENT, K = 3, 32, 48, 5


@pytest.fixture(scope="module")
def model() -> TinyChemBERTaModel:
    m = TinyChemBERTaModel(
        n_layers=N_LAYERS, d_model=D_MODEL, n_heads=2, intermediate_size=64, seed=0
    )
    return m.eval()


@pytest.fixture(scope="module")
def clt() -> CrossLayerTranscoder:
    c = CrossLayerTranscoder(
        n_layers=N_LAYERS, d_model=D_MODEL, d_latent=D_LATENT, k=K, k_aux=4, seed=0
    )
    return c.eval()


@pytest.fixture(scope="module")
def readout() -> LinearLatentReadout:
    g = torch.Generator().manual_seed(0)
    n = N_LAYERS * D_LATENT
    return LinearLatentReadout(
        coef=torch.randn(n, generator=g).numpy(), intercept=0.3, n_features=n
    )


# ------------------------------------------------------------------ shapes
def test_pool_latents_shape_and_pad_handling():
    acts = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
    pooled = pool_latents(acts, mask)
    assert pooled.shape == (3, 2 * 5)
    # molecule 2 keeps only token 0, so its layer-0 block is acts[0, 2, 0]
    assert torch.allclose(pooled[2, :5], acts[0, 2, 0])
    # pad tokens must not leak in
    assert torch.allclose(pooled[0, :5], acts[0, 0, :2].mean(dim=0))


def test_attribution_shapes(model, clt, readout):
    res = attribute(model, clt, SMILES, readout, batch_size=3)
    assert isinstance(res, AttributionResult)
    assert res.mean_abs.shape == (N_LAYERS, D_LATENT)
    assert res.mean_signed.shape == (N_LAYERS, D_LATENT)
    assert res.n_molecules == len(SMILES)
    assert torch.all(res.mean_abs >= 0)
    assert torch.all(res.mean_abs + 1e-6 >= res.mean_signed.abs())
    top = res.top(5)
    assert len(top) == 5
    assert [t[2] for t in top] == sorted((t[2] for t in top), reverse=True)


def test_dead_latents_get_exactly_zero_attribution(model, clt, readout):
    """A latent that never fires on this corpus contributes nothing, by construction."""
    res = attribute(model, clt, SMILES, readout, batch_size=3)
    alive = live_latent_mask(model, clt, SMILES, batch_size=3)
    assert not bool(alive.all()), "this fixture should leave some latents dead"
    assert torch.all(res.mean_abs[~alive] == 0.0)
    assert torch.all(res.mean_signed[~alive] == 0.0)


def test_an_all_zero_latent_gets_zero_attribution(model, clt, readout):
    """Force a latent off by annihilating its encoder row; its score must vanish."""
    import copy

    victim_layer, victim = 1, 7
    c2 = copy.deepcopy(clt)
    with torch.no_grad():
        c2.W_enc[victim_layer, :, victim] = 0.0
        c2.b_enc[victim_layer, victim] = -1e4  # never survives ReLU, never in the top-k
    res = attribute(model, c2, SMILES, readout, batch_size=3)
    assert float(res.mean_abs[victim_layer, victim]) == 0.0
    assert float(res.mean_signed[victim_layer, victim]) == 0.0
    assert float(res.mean_abs.sum()) > 0.0, "the other latents must still score"


# ------------------------------------------------- the analytic identity
def test_grad_x_act_equals_the_true_ablation_effect_for_a_linear_readout(model, clt, readout):
    """grad x activation == yhat(clean) - yhat(latent zeroed), exactly."""
    acc_attr = torch.zeros(N_LAYERS, D_LATENT, dtype=torch.float64)
    acc_abl = torch.zeros(N_LAYERS, D_LATENT, dtype=torch.float64)
    n = 0
    for chunk in (SMILES[:3], SMILES[3:]):
        io = model.mlp_io(chunk, keep_special_tokens=False)
        L, B, T, d = io.inputs.shape
        with torch.no_grad():
            acts, _ = clt.encode(io.inputs.reshape(L, B * T, d))
        acts = acts.reshape(L, B, T, -1).detach().requires_grad_(True)
        pooled = pool_latents(acts, io.mask)
        yhat = readout(pooled)
        (grad,) = torch.autograd.grad(yhat.sum(), acts)
        acc_attr += (acts.detach() * grad).sum(dim=2).sum(dim=1).double()

        # Brute force: zero one latent at a time and re-predict.
        with torch.no_grad():
            base = readout(pooled)
            for l in range(L):
                for i in range(D_LATENT):
                    p2 = pooled.clone()
                    p2[:, l * D_LATENT + i] = 0.0
                    acc_abl[l, i] += float((base - readout(p2)).sum())
        n += B

    assert n == len(SMILES)
    assert torch.allclose(acc_attr, acc_abl, atol=1e-4, rtol=1e-4), (
        "grad x activation does not reproduce the true ablation effect for a LINEAR "
        "readout; the attribution is wired up wrong"
    )


def test_verify_attribution_direct_mode_is_exact(model, clt, readout):
    res = attribute(model, clt, SMILES, readout, batch_size=3)
    alive = live_latent_mask(model, clt, SMILES, batch_size=3)
    v = verify_attribution(
        model, clt, SMILES, readout, res, top_n=12, mode="direct", batch_size=3, restrict=alive
    )
    assert v.n_latents == 12
    # mean|attr| vs mean|delta| must agree to float precision for a linear readout
    assert np.allclose(v.attribution, v.measured, atol=1e-5, rtol=1e-4)
    assert v.pearson == pytest.approx(1.0, abs=1e-6)
    assert v.spearman == pytest.approx(1.0, abs=1e-6)
    assert v.trustworthy


# ------------------------------------------------------- frozen graph
def test_frozen_graph_is_a_no_op_on_the_clean_pass(model):
    kwargs = model.tokenize(SMILES)
    with torch.no_grad():
        clean = model.mlm_logits(**kwargs)
    g = FrozenGraph(model).capture(kwargs)
    with g.frozen():
        with torch.no_grad():
            frozen = model.mlm_logits(**kwargs)
    assert torch.allclose(clean, frozen, atol=1e-5), (
        "freezing sigma and the attention pattern at their own clean values must "
        "reproduce the clean forward pass exactly"
    )
    # and the patch must be undone
    with torch.no_grad():
        after = model.mlm_logits(**kwargs)
    assert torch.allclose(clean, after, atol=1e-6)


def test_freezing_makes_ablations_compose_additively(model, clt):
    """The point of freezing: effects of separate ablations add up.

    With live LayerNorm denominators they do not. Two *disjoint halves* of the
    firing layer-0 latents are ablated, because a single-latent ablation is such
    a small perturbation that the LayerNorm nonlinearity is second-order and the
    comparison just measures float noise.

    Measured on the replacement model's layer-2 pre-pooling latents. The only
    nonlinearity left after freezing is the CLT's own TopK gate, so we do not
    require exact additivity -- only that freezing is strictly better.
    """
    kwargs = model.tokenize(SMILES)
    graph = FrozenGraph(model).capture(kwargs)
    runner = LatentReplacementRunner(model, clt)

    a0 = runner.run(kwargs, graph=graph)
    fired = (a0[0] != 0).any(dim=0).any(dim=0).nonzero().reshape(-1).tolist()
    assert len(fired) >= 4, "need enough live layer-0 latents to split into two groups"
    group_a = [(0, i) for i in fired[0::2]]
    group_b = [(0, i) for i in fired[1::2]]

    def readout_vec(acts: torch.Tensor) -> torch.Tensor:
        return acts[-1].reshape(-1)  # all layer-2 latents, all tokens

    def residual(freeze: bool) -> float:
        r = LatentReplacementRunner(model, clt, freeze=freeze)
        g = graph if freeze else None
        base = readout_vec(r.run(kwargs, graph=g))
        da = readout_vec(r.run(kwargs, graph=g, ablate=group_a)) - base
        db = readout_vec(r.run(kwargs, graph=g, ablate=group_b)) - base
        dab = readout_vec(r.run(kwargs, graph=g, ablate=group_a + group_b)) - base
        return float((dab - (da + db)).norm()) / (float(dab.norm()) + 1e-9)

    frozen_err = residual(True)
    live_err = residual(False)
    assert frozen_err <= live_err + 1e-6, (
        f"freezing LayerNorm/attention made composition WORSE "
        f"(frozen={frozen_err:.4g} vs live={live_err:.4g}); the freeze is misapplied"
    )


def test_replacement_runner_latents_match_a_plain_encode_when_nothing_is_ablated(model, clt):
    """Layer 0 sees the unmodified stream, so its latents must match clt.encode()."""
    kwargs = model.tokenize(SMILES)
    graph = FrozenGraph(model).capture(kwargs)
    acts = LatentReplacementRunner(model, clt).run(kwargs, graph=graph)
    io = model.mlp_io(kwargs)
    L, B, T, d = io.inputs.shape
    with torch.no_grad():
        ref, _ = clt.encode(io.inputs.reshape(L, B * T, d))
    ref = ref.reshape(L, B, T, -1)
    assert acts.shape == ref.shape
    assert torch.allclose(acts[0], ref[0], atol=1e-5), (
        "layer-0 replacement latents differ from a direct encode of the clean stream"
    )


def test_ablating_a_latent_in_the_runner_actually_zeroes_it(model, clt):
    kwargs = model.tokenize(SMILES)
    graph = FrozenGraph(model).capture(kwargs)
    runner = LatentReplacementRunner(model, clt)
    a0 = runner.run(kwargs, graph=graph)
    fired = (a0[0] != 0).any(dim=0).any(dim=0).nonzero().reshape(-1).tolist()
    i = fired[0]
    a1 = runner.run(kwargs, graph=graph, ablate=[(0, i)])
    assert float(a1[0, :, :, i].abs().max()) == 0.0
    assert float(a0[0, :, :, i].abs().max()) > 0.0


def test_propagated_verification_runs_and_reports_a_correlation(model, clt, readout):
    res = attribute(model, clt, SMILES, readout, batch_size=6)
    alive = live_latent_mask(model, clt, SMILES, batch_size=6)
    v = verify_attribution(
        model,
        clt,
        SMILES,
        readout,
        res,
        top_n=6,
        mode="propagated",
        batch_size=6,
        restrict=alive,
    )
    assert v.mode == "propagated"
    assert v.n_latents == 6
    assert len(v.measured) == 6
    assert all(m >= 0 for m in v.measured)
    assert np.isfinite(v.pearson) or np.isnan(v.pearson)


def test_linear_readout_column_subset_matches_a_dense_readout():
    g = torch.Generator().manual_seed(1)
    n = 20
    cols = np.array([3, 7, 11, 19])
    coef = torch.randn(len(cols), generator=g).numpy()
    sub = LinearLatentReadout(coef=coef, intercept=-0.5, cols=cols, n_features=n)
    dense_coef = np.zeros(n)
    dense_coef[cols] = coef
    dense = LinearLatentReadout(coef=dense_coef, intercept=-0.5, n_features=n)
    x = torch.randn(5, n, generator=g)
    assert torch.allclose(sub(x), dense(x), atol=1e-6)
    assert torch.allclose(sub.effective_weight, torch.as_tensor(dense_coef, dtype=torch.float32))
