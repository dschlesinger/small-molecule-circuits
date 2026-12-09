"""Shape, wiring and loss tests for the cross-layer transcoder."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from molcircuits.config import CLTConfig  # noqa: E402
from molcircuits.transcoder.clt import CrossLayerTranscoder, iter_decoder_pairs  # noqa: E402
from molcircuits.transcoder.losses import (  # noqa: E402
    aux_dead_latent_loss,
    clt_loss,
    per_layer_normalized_mse,
)

L, D, F, K, N = 4, 16, 48, 3, 32


def make(cross_layer: bool = True, **kw) -> CrossLayerTranscoder:
    opts = dict(
        n_layers=L, d_model=D, d_latent=F, k=K, k_aux=4, cross_layer=cross_layer, seed=0
    )
    opts.update(kw)
    return CrossLayerTranscoder(**opts)


# ---------------------------------------------------------------- architecture
def test_parameter_shapes():
    clt = make()
    assert clt.W_enc.shape == (L, D, F)
    assert clt.b_enc.shape == (L, F)
    assert clt.b_dec.shape == (L, D)
    for tgt in range(L):
        assert clt.W_dec[tgt].shape == (tgt + 1, F, D)


def test_plt_has_only_diagonal_decoders():
    plt = make(cross_layer=False)
    for tgt in range(L):
        assert plt.W_dec[tgt].shape == (1, F, D)
    assert plt.n_decoder_matrices == L
    pairs = list(iter_decoder_pairs(plt))
    assert all(src == tgt for src, tgt, _ in pairs)


def test_clt_has_triangular_decoder_count():
    clt = make()
    assert clt.n_decoder_matrices == L * (L + 1) // 2
    pairs = [(s, t) for s, t, _ in iter_decoder_pairs(clt)]
    assert set(pairs) == {(s, t) for t in range(L) for s in range(t + 1)}
    assert all(s <= t for s, t in pairs), "a latent may only write to its own layer or later"


def test_clt_has_more_parameters_than_plt():
    assert make(True).num_parameters() > make(False).num_parameters()


def test_cross_layer_flag_is_the_only_difference_in_encoders():
    a, b = make(True), make(False)
    assert torch.equal(a.W_enc, b.W_enc)
    assert a.k == b.k and a.d_latent == b.d_latent and a.k_aux == b.k_aux


# ----------------------------------------------------------------- forward
def test_forward_shapes():
    clt = make()
    x = torch.randn(L, N, D)
    out = clt(x)
    assert out.yhat.shape == (L, N, D)
    assert out.acts.shape == (L, N, F)
    assert out.preacts.shape == (L, N, F)


def test_topk_sparsity_is_respected():
    clt = make()
    out = clt(torch.randn(L, N, D))
    assert ((out.acts != 0).sum(dim=-1) <= K).all()
    assert (out.l0 <= K).all()


def test_wrong_input_shape_raises():
    clt = make()
    with pytest.raises(ValueError):
        clt(torch.randn(L, N, D + 1))
    with pytest.raises(ValueError):
        clt(torch.randn(N, D))
    with pytest.raises(ValueError):
        clt(torch.randn(L + 1, N, D))


def test_decode_matches_explicit_sum_over_source_layers():
    """The batched decode must equal the literal formula in the paper."""
    clt = make()
    acts = torch.relu(torch.randn(L, N, F))
    got = clt.decode(acts)
    for tgt in range(L):
        want = clt.b_dec[tgt].clone().expand(N, D).clone()
        for j, src in enumerate(clt.source_layers(tgt)):
            want = want + acts[src] @ clt.W_dec[tgt][j]
        assert torch.allclose(got[tgt], want, atol=1e-5)


def test_plt_decode_ignores_other_layers():
    """Perturbing layer 0's latents must not move a PLT's layer-1 prediction."""
    plt = make(cross_layer=False)
    acts = torch.relu(torch.randn(L, N, F))
    base = plt.decode(acts)
    acts2 = acts.clone()
    acts2[0] += 5.0
    moved = plt.decode(acts2)
    assert not torch.allclose(moved[0], base[0])
    for tgt in range(1, L):
        assert torch.allclose(moved[tgt], base[tgt])


def test_clt_layer0_latents_reach_later_layers():
    """The defining property of a CLT: layer 0 writes into every later layer."""
    clt = make(cross_layer=True)
    acts = torch.relu(torch.randn(L, N, F))
    base = clt.decode(acts)
    acts2 = acts.clone()
    acts2[0] += 5.0
    moved = clt.decode(acts2)
    for tgt in range(L):
        assert not torch.allclose(moved[tgt], base[tgt]), f"layer 0 does not reach layer {tgt}"


def test_later_latents_never_reach_earlier_layers():
    clt = make(cross_layer=True)
    acts = torch.relu(torch.randn(L, N, F))
    base = clt.decode(acts)
    acts2 = acts.clone()
    acts2[L - 1] += 5.0
    moved = clt.decode(acts2)
    for tgt in range(L - 1):
        assert torch.allclose(moved[tgt], base[tgt]), "causality violated: future -> past"


# ----------------------------------------------------------------- init
def test_decoder_columns_are_unit_norm_at_init():
    clt = make(normalize_decoder_init=True)
    for w in clt.W_dec:
        norms = w.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_tied_init_uses_the_encoder_transpose_direction():
    clt = make(tied_init=True, normalize_decoder_init=True)
    for src, tgt, w in iter_decoder_pairs(clt):
        enc_dir = torch.nn.functional.normalize(clt.W_enc[src].T, dim=-1)
        assert torch.allclose(w, enc_dir, atol=1e-5), f"W_dec[{src}->{tgt}] is not tied"


def test_untied_init_is_not_the_encoder_transpose():
    clt = make(tied_init=False)
    assert not torch.allclose(clt.W_dec[0][0], clt.W_enc[0].T, atol=1e-3)


# ----------------------------------------------------------------- dead latents
def test_dead_tracking_counts_tokens_since_fired():
    clt = make(dead_threshold_tokens=10)
    acts = torch.zeros(L, N, F)
    acts[:, :, 0] = 1.0  # only latent 0 ever fires
    clt.update_dead_tracking(acts)
    assert float(clt.tokens_seen) == N
    assert float(clt.tokens_since_fired[0, 0]) == 0.0
    assert float(clt.tokens_since_fired[0, 1]) == N
    clt.update_dead_tracking(acts)
    assert float(clt.tokens_since_fired[0, 1]) == 2 * N
    assert bool(clt.dead_mask()[0, 1]) and not bool(clt.dead_mask()[0, 0])


def test_dead_fraction_shape_and_range():
    clt = make(dead_threshold_tokens=0)
    clt.update_dead_tracking(torch.zeros(L, N, F))
    frac = clt.dead_fraction()
    assert frac.shape == (L,)
    assert torch.allclose(frac, torch.ones(L))


def test_aux_acts_only_use_dead_latents_and_respect_k_aux():
    clt = make()
    preacts = torch.randn(L, N, F)
    dead = torch.zeros(L, F, dtype=torch.bool)
    dead[:, :10] = True
    aux = clt.aux_acts(preacts, dead, k_aux=4)
    assert aux.shape == preacts.shape
    assert (aux[:, :, 10:] == 0).all(), "aux loss must not touch live latents"
    assert ((aux != 0).sum(dim=-1) <= 4).all()


def test_aux_acts_empty_when_nothing_is_dead():
    clt = make()
    preacts = torch.randn(L, N, F)
    dead = torch.zeros(L, F, dtype=torch.bool)
    assert clt.aux_acts(preacts, dead).abs().sum() == 0


# ----------------------------------------------------------------- losses
def test_normalized_mse_is_scale_invariant():
    """Doubling a layer's outputs must not change its normalized MSE."""
    y = torch.randn(L, N, D)
    yhat = y + 0.1 * torch.randn(L, N, D)
    a = per_layer_normalized_mse(yhat, y)
    b = per_layer_normalized_mse(2 * yhat, 2 * y)
    assert torch.allclose(a, b, atol=1e-6)
    assert a.shape == (L,)


def test_normalized_mse_is_zero_for_perfect_reconstruction():
    y = torch.randn(L, N, D)
    assert float(per_layer_normalized_mse(y, y).sum()) == pytest.approx(0.0, abs=1e-8)


def test_normalized_mse_is_one_for_zero_prediction():
    y = torch.randn(L, N, D)
    out = per_layer_normalized_mse(torch.zeros_like(y), y)
    assert torch.allclose(out, torch.ones(L), atol=1e-4)


def test_normalized_mse_equalises_layers_with_different_scales():
    y = torch.randn(L, N, D)
    y[0] *= 1000.0  # layer 0 is loud
    yhat = torch.zeros_like(y)
    out = per_layer_normalized_mse(yhat, y)
    assert torch.allclose(out, torch.ones(L), atol=1e-4), "a loud layer must not dominate"


def test_clt_loss_runs_and_backprops():
    clt = make()
    x = torch.randn(L, N, D)
    y = torch.randn(L, N, D)
    out = clt(x)
    loss = clt_loss(clt, y=y, yhat=out.yhat, preacts=out.preacts, acts=out.acts, alpha=1 / 32)
    assert loss.total.ndim == 0
    assert loss.per_layer_nmse.shape == (L,)
    loss.total.backward()
    assert clt.W_enc.grad is not None
    assert torch.isfinite(clt.W_enc.grad).all()


def test_aux_loss_is_zero_without_dead_latents_and_positive_with_them():
    clt = make()
    x = torch.randn(L, N, D)
    y = torch.randn(L, N, D)
    out = clt(x)

    no_dead = torch.zeros(L, F, dtype=torch.bool)
    err = (y - out.yhat).detach()
    y_scale = y.pow(2).sum(dim=-1).mean(dim=-1)
    assert float(aux_dead_latent_loss(clt, out.preacts, err, no_dead, y_scale)) == 0.0

    some_dead = torch.zeros(L, F, dtype=torch.bool)
    some_dead[:, :8] = True
    val = aux_dead_latent_loss(clt, out.preacts, err, some_dead, y_scale, k_aux=4)
    assert float(val.detach()) > 0.0


def test_aux_loss_reaches_dead_latents_with_negative_preacts():
    """The aux loss must produce gradient on latents whose preacts are all <= 0.

    That is the entire point of it: a latent is dead *because* its
    pre-activation never clears zero. An implementation that ReLUs the
    pre-activations before the top-k selection zeroes exactly those latents,
    yielding ehat == 0, a constant loss, and no gradient -- a silent no-op that
    still *looks* like a working aux term in the logs.
    """
    clt = make()
    with torch.no_grad():
        clt.b_enc[:, :8] = -50.0  # force the first 8 latents firmly dead
    x = torch.randn(L, N, D)
    y = torch.randn(L, N, D)
    out = clt(x)

    dead = torch.zeros(L, F, dtype=torch.bool)
    dead[:, :8] = True

    aux_acts = clt.aux_acts(out.preacts, dead, k_aux=4)
    assert float(aux_acts.detach().min()) < 0.0, "raw negative preacts must survive selection"
    assert not bool(((aux_acts != 0) & ~dead.unsqueeze(1)).any()), "live latents leaked in"
    assert int((aux_acts != 0).sum(-1).max()) <= 4, "selected more than k_aux"

    err = (y - out.yhat).detach()
    y_scale = y.pow(2).sum(dim=-1).mean(dim=-1)
    clt.zero_grad()
    aux_dead_latent_loss(clt, out.preacts, err, dead, y_scale, k_aux=4).backward()
    g = clt.b_enc.grad
    assert float(g[:, :8].abs().max()) > 0.0, "no gradient reached the dead latents"
    assert float(g[:, 8:].abs().max()) == 0.0, "aux gradient leaked onto live latents"
    assert float((clt.W_enc.grad[:, :, 8:]).abs().max()) == 0.0


def test_aux_acts_handles_fewer_dead_latents_than_k_aux():
    """A layer with n_dead < k_aux contributes n_dead latents, not k_aux."""
    clt = make()
    x = torch.randn(L, N, D)
    dead = torch.zeros(L, F, dtype=torch.bool)
    dead[0, :2] = True   # layer 0: 2 dead
    dead[1, :6] = True   # layer 1: 6 dead
    # layer 2: none dead
    preacts = clt(x).preacts
    aux_acts = clt.aux_acts(preacts, dead, k_aux=4)
    per_layer = (aux_acts != 0).sum(-1)  # [L, N]
    assert int(per_layer[0].max()) <= 2
    assert int(per_layer[1].max()) <= 4
    assert int(per_layer[2].max()) == 0
    assert torch.isfinite(aux_acts).all(), "sentinel fill leaked into the output"


def test_aux_loss_contributes_to_the_total_with_alpha():
    clt = make(dead_threshold_tokens=0)
    x = torch.randn(L, N, D)
    y = torch.randn(L, N, D)
    clt.update_dead_tracking(torch.zeros(L, N, F))  # mark everything dead
    out = clt(x)
    with_aux = clt_loss(
        clt, y=y, yhat=out.yhat, preacts=out.preacts, acts=None, alpha=1 / 32, use_aux=True
    )
    without = clt_loss(
        clt, y=y, yhat=out.yhat, preacts=out.preacts, acts=None, alpha=1 / 32, use_aux=False
    )
    assert with_aux.n_dead == L * F
    total_with = float(with_aux.total.detach())
    assert total_with != float(without.total.detach())
    assert total_with == pytest.approx(
        float(without.recon.detach()) + float(with_aux.aux.detach()) / 32, rel=1e-5
    )


# ----------------------------------------------------------------- config path
def test_from_config_resolves_paper_defaults():
    cfg = CLTConfig(expansion_factor=10, k=16)
    clt = CrossLayerTranscoder.from_config(cfg, d_model=64, n_layers=3)
    assert clt.d_latent == 640, "d_latent must default to 10 * d_model"
    assert clt.k_aux == 32, "k_aux must default to d_model // 2"
    assert clt.k == 16 and clt.cross_layer


def test_from_config_plt_flag():
    cfg = CLTConfig(expansion_factor=2, k=4, cross_layer=False)
    clt = CrossLayerTranscoder.from_config(cfg, d_model=8, n_layers=3)
    assert not clt.cross_layer and clt.n_decoder_matrices == 3


def test_state_dict_round_trip():
    a = make()
    b = make()
    b.load_state_dict(a.state_dict())
    x = torch.randn(L, N, D)
    assert torch.allclose(a(x).yhat, b(x).yhat)


def test_batchtopk_variant_builds_and_runs():
    clt = make(activation="batchtopk")
    out = clt(torch.randn(L, N, D))
    assert out.yhat.shape == (L, N, D)


def test_decoder_norms_shape():
    clt = make()
    norms = clt.decoder_norms()
    assert norms.shape == (L, F)
    assert (norms > 0).all()


# --------------------------------------------------------------------------------------
# injected per-molecule features
# --------------------------------------------------------------------------------------
def test_inject_features_shapes_and_zero_init():
    clt = CrossLayerTranscoder(
        n_layers=L, d_model=D, d_latent=F, k=K, k_aux=4, seed=0,
        inject_features=["mw", "len", "log_len", "inv_len"],
    )
    assert clt.n_inject == 4
    assert clt.W_inject.shape == (L, 4, D)
    # zero init: an injected model starts exactly where a plain one does
    assert float(clt.W_inject.detach().abs().max()) == 0.0
    assert float(clt.injected_norms().abs().max()) == 0.0

    x = torch.randn(L, N, D)
    u = torch.randn(N, 4)
    out = clt(x, inject=u)
    assert out.yhat.shape == (L, N, D)
    assert out.acts.shape == (L, N, F)          # latent width is untouched
    assert torch.allclose(out.yhat, clt(x).yhat)  # zero W_inject -> no effect yet

    with torch.no_grad():
        clt.W_inject.normal_()
    assert not torch.allclose(clt(x, inject=u).yhat, clt(x).yhat)


def test_inject_features_rejects_wrong_shape():
    clt = CrossLayerTranscoder(
        n_layers=L, d_model=D, d_latent=F, k=K, k_aux=4, seed=0, inject_features=["mw"]
    )
    x = torch.randn(L, N, D)
    with pytest.raises(ValueError):
        clt(x, inject=torch.randn(N, 3))
    with pytest.raises(ValueError):
        clt(x, inject=torch.randn(N + 1, 1))
    plain = CrossLayerTranscoder(n_layers=L, d_model=D, d_latent=F, k=K, k_aux=4, seed=0)
    with pytest.raises(ValueError):
        plain(x, inject=torch.randn(N, 1))


def test_molecule_features_values():
    from molcircuits.data.features import (
        DEFAULT_INJECT,
        molecule_features,
        resolve_feature_names,
        token_feature_grid,
        token_features,
    )

    assert DEFAULT_INJECT == ["mw", "len", "log_len", "inv_len"]
    assert resolve_feature_names(["MW", "mw", "len"]) == ["mw", "len"]
    assert resolve_feature_names(None) == [] and resolve_feature_names(["none"]) == []
    with pytest.raises(ValueError):
        resolve_feature_names(["not_a_feature"])

    smiles = ["CCO", "c1ccccc1"]
    f = molecule_features(smiles, ["len", "log_len", "inv_len"], n_tokens=[5, 8])
    assert f.shape == (2, 3)
    assert f[0, 0] == pytest.approx(5 / 32)
    assert f[1, 1] == pytest.approx(math.log1p(8) / 4)
    assert f[1, 2] == pytest.approx(32 / 8)

    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    tf = token_features(smiles, ["len"], mask)
    assert tf.shape == (7, 1)
    assert tf[:3].eq(3 / 32).all() and tf[3:].eq(4 / 32).all()
    grid = token_feature_grid(smiles, ["len"], mask)
    assert grid.shape == (2, 4, 1)
    # pads carry the molecule's value; the length itself still ignores them
    assert grid[0].eq(3 / 32).all()
