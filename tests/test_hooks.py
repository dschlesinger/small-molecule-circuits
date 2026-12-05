"""Hook-correctness tests -- the ones that must fail loudly.

Everything downstream is meaningless if the tensors we capture are not actually
the MLP sublayer's input and output. These tests re-derive the captured values
from the module's own submodules and from the layer's overall behaviour, so a
transformers refactor (or a wrong module path for a new model) breaks the build
instead of quietly training a transcoder on the wrong activations.

Checks:
  1. ``mlp_io.inputs[l]``  == the output of layer l's attention LayerNorm.
  2. ``mlp_io.outputs[l]`` == ``layer.output.dense(layer.intermediate(x_l))``.
  3. ``LayerNorm(y_l + x_l)`` == the layer's actual hidden-state output
     (i.e. we really did capture pre-residual, pre-LayerNorm).
  4. Pad tokens are excluded from the flattened token stream.
  5. Substituting an MLP output through the hook changes the model's logits
     (so the replacement model is really replacing something).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from molcircuits.models.chemberta import TinyChemBERTaModel  # noqa: E402

SMILES = [
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "c1ccccc1N",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
]


@pytest.fixture(scope="module")
def model() -> TinyChemBERTaModel:
    m = TinyChemBERTaModel(n_layers=3, d_model=32, n_heads=2, intermediate_size=64)
    m.eval()
    return m


def test_model_surface(model):
    assert model.n_layers == 3
    assert model.d_model == 32
    assert len(model._layer_modules()) == 3
    assert model.active_layers == [0, 1, 2]


def test_mlp_io_shapes_and_mask(model):
    io = model.mlp_io(SMILES)
    L, B, T, d = io.inputs.shape
    assert (L, B, d) == (3, len(SMILES), 32)
    assert io.outputs.shape == io.inputs.shape
    assert io.mask.shape == (B, T)
    assert io.mask.dtype == torch.bool
    assert io.mask.any(), "mask cannot be empty"


def test_captured_mlp_output_reproduces_the_modules_own_computation(model):
    """y_l must equal output.dense(intermediate(x_l)) -- exactly."""
    io = model.mlp_io(SMILES)
    for i, layer in enumerate(model.layers):
        x = io.inputs[i]
        with torch.no_grad():
            recomputed = layer.output.dense(layer.intermediate(x))
        assert torch.allclose(io.outputs[i], recomputed, atol=1e-5), (
            f"layer {i}: captured MLP output does not match "
            "output.dense(intermediate(mlp_input)); the hook points are wrong"
        )


def test_captured_mlp_input_is_the_attention_layernorm_output(model):
    """x_l must be what the attention sublayer hands to the MLP."""
    kwargs = model.tokenize(SMILES)
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(model.layers):
        handles.append(
            layer.attention.output.LayerNorm.register_forward_hook(
                lambda m, a, out, i=i: captured.__setitem__(i, out.detach())
            )
        )
    try:
        io = model.mlp_io(kwargs)
    finally:
        for h in handles:
            h.remove()
    assert len(captured) == model.n_layers
    for i in range(model.n_layers):
        assert torch.allclose(io.inputs[i], captured[i], atol=1e-6), (
            f"layer {i}: the captured MLP input is not the attention LayerNorm output"
        )


def test_captured_output_is_pre_residual_and_pre_layernorm(model):
    """LayerNorm(y_l + x_l) must reproduce the layer's real hidden-state output."""
    kwargs = model.tokenize(SMILES)
    layer_out: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(model.layers):
        handles.append(
            layer.register_forward_hook(
                lambda m, a, out, i=i: layer_out.__setitem__(
                    i, (out[0] if isinstance(out, tuple) else out).detach()
                )
            )
        )
    try:
        io = model.mlp_io(kwargs)
    finally:
        for h in handles:
            h.remove()

    for i, layer in enumerate(model.layers):
        with torch.no_grad():
            rebuilt = layer.output.LayerNorm(io.outputs[i] + io.inputs[i])
        assert torch.allclose(rebuilt, layer_out[i], atol=1e-5), (
            f"layer {i}: LayerNorm(mlp_out + mlp_in) != the layer's output, so the "
            "captured MLP output is not pre-residual/pre-LayerNorm"
        )


def test_hook_capture_does_not_change_the_forward_pass(model):
    kwargs = model.tokenize(SMILES)
    with torch.no_grad():
        clean = model.mlm_logits(**kwargs)
    model.mlp_io(kwargs)
    with torch.no_grad():
        after = model.mlm_logits(**kwargs)
    assert torch.allclose(clean, after, atol=1e-6), "hooks must be removed after capture"


def test_pad_tokens_are_dropped_from_the_token_stream(model):
    """Short + long SMILES in one batch: only non-pad tokens may reach the buffer."""
    batch = ["C", "CC(=O)Oc1ccccc1C(=O)ONCCCCCO"]
    io = model.mlp_io(batch)
    L, B, T, d = io.inputs.shape
    assert int(io.mask.sum()) < B * T, "this batch should contain padding"
    x, y = io.flat_tokens()
    assert x.shape == (L, int(io.mask.sum()), d)
    assert y.shape == x.shape

    # Every kept token must appear somewhere in the unmasked positions.
    flat = io.inputs.reshape(L, B * T, d)[:, io.mask.reshape(-1)]
    assert torch.equal(x, flat)


def test_special_token_filtering(model):
    keep_all = model.mlp_io(SMILES, keep_special_tokens=True)
    drop = model.mlp_io(SMILES, keep_special_tokens=False)
    assert int(drop.mask.sum()) < int(keep_all.mask.sum())


def test_substitution_hook_actually_replaces_the_mlp_output(model):
    """The replacement model's substitution path must change the logits."""
    kwargs = model.tokenize(SMILES)
    with torch.no_grad():
        clean = model.mlm_logits(**kwargs)

    store_in, store_out = {}, {}
    with model._capture(store_in, store_out):
        with torch.no_grad():
            model.mlm_logits(**kwargs)
    zeros = {i: torch.zeros_like(v) for i, v in store_out.items()}

    store_in2, store_out2 = {}, {}
    with model._capture(store_in2, store_out2, substitute=zeros):
        with torch.no_grad():
            ablated = model.mlm_logits(**kwargs)
    assert not torch.allclose(clean, ablated), "zero-ablating every MLP changed nothing"

    # Substituting the *true* values back in must be a no-op.
    store_in3, store_out3 = {}, {}
    with model._capture(store_in3, store_out3, substitute=store_out):
        with torch.no_grad():
            identity = model.mlm_logits(**kwargs)
    assert torch.allclose(clean, identity, atol=1e-5)


def test_missing_hook_fires_a_clear_error(model):
    """A wrong module path must raise, not silently produce garbage."""

    class Broken(TinyChemBERTaModel):
        def _layer_modules(self):
            import torch.nn as nn

            return [(nn.Identity(), nn.Identity()) for _ in range(3)]

    broken = Broken(n_layers=3, d_model=32, n_heads=2, intermediate_size=64)
    with pytest.raises(RuntimeError, match="hooks did not fire"):
        broken.mlp_io(SMILES)


def test_layer_subset_restricts_capture(model):
    m = TinyChemBERTaModel(n_layers=3, d_model=32, n_heads=2, intermediate_size=64)
    m.set_layer_subset([0, 2])
    assert m.n_layers == 2
    io = m.mlp_io(SMILES)
    assert io.inputs.shape[0] == 2
    with pytest.raises(ValueError):
        m.set_layer_subset([0, 99])


# ------------------------------------------------------------------ integration
def test_clt_trains_one_step_against_real_hooks(model):
    """End-to-end smoke: hooks -> buffer -> CLT -> loss -> optimiser step."""
    from molcircuits.data.activations import ActivationBuffer
    from molcircuits.transcoder.clt import CrossLayerTranscoder
    from molcircuits.transcoder.losses import clt_loss

    def endless():
        while True:
            yield from SMILES

    buf = ActivationBuffer(
        model,
        endless(),
        buffer_tokens=256,
        token_batch_size=32,
        batch_size=4,
        dtype="float16",
        out_dtype="float32",
    )
    x, y = buf.next_batch()
    assert x.shape == (model.n_layers, 32, model.d_model)
    assert y.shape == x.shape

    clt = CrossLayerTranscoder(
        n_layers=model.n_layers, d_model=model.d_model, d_latent=64, k=4, k_aux=4
    )
    opt = torch.optim.Adam(clt.parameters(), lr=1e-3)
    out = clt(x)
    loss = clt_loss(clt, y=y, yhat=out.yhat, preacts=out.preacts, acts=out.acts)
    loss.total.backward()
    torch.nn.utils.clip_grad_norm_(clt.parameters(), 1.0)
    opt.step()
    assert torch.isfinite(loss.total)


def test_replacement_model_recovers_loss_perfectly_with_an_oracle(model):
    """If the "transcoder" is replaced by ground truth, recovery must be ~1.0."""
    from molcircuits.eval.replacement import ReplacementModel

    class Oracle:
        """Stands in for a CLT that reconstructs the MLP outputs exactly."""

        def __init__(self, m):
            self.m = m
            self.n_layers = m.n_layers
            self.d_model = m.d_model

        def eval(self):
            return self

        def parameters(self):
            return iter([torch.zeros(1)])

        def __call__(self, x):
            from molcircuits.transcoder.clt import CLTOutput

            L, N, d = x.shape
            ys = []
            for i, layer in enumerate(self.m.layers):
                with torch.no_grad():
                    ys.append(layer.output.dense(layer.intermediate(x[i])))
            yhat = torch.stack(ys, dim=0)
            acts = torch.zeros(L, N, 1)
            return CLTOutput(yhat=yhat, acts=acts, preacts=acts)

    rm = ReplacementModel(model, Oracle(model))
    res = rm.run_batch(SMILES)
    assert res.replaced_loss == pytest.approx(res.clean_loss, abs=1e-4)
    assert res.fraction_recovered == pytest.approx(1.0, abs=1e-3)
    assert max(res.per_layer_fvu) < 1e-8
