"""Attribution of a scalar readout onto CLT latents.

What this module answers
------------------------
Given a frozen model, a trained CLT and a *readout* -- a trained head that maps
pooled latents to one number per molecule (here: predicted PXR pEC50) -- which
latents does that number actually depend on?

The score is **gradient x activation**, summed over tokens, per molecule::

    attr[m, l, i] = sum_t  a[l, m, t, i] * d yhat_m / d a[l, m, t, i]

aggregated over molecules as the **mean absolute** value (how much the latent
matters at all) and the **mean signed** value (which way it pushes: positive =
raises predicted activation, negative = lowers it).

Why mean-abs *and* mean-signed: a latent that fires on a chemotype which is
sometimes agonist-promoting and sometimes agonist-suppressing has a large
mean-abs and a near-zero mean-signed. The two together say more than either.

Linearity, LayerNorm and attention
----------------------------------
grad-x-activation is only a faithful stand-in for "what happens if I delete this
latent" when the readout is (locally) linear in the latents.

* **Direct path.** When the readout is a linear probe on pooled latents (the
  :class:`LinearLatentReadout` used by ``scripts/find_circuits.py``) there is no
  transformer between the latents and the number, and the identity

      attr[m, l, i]  ==  yhat_m(clean) - yhat_m(a[l, :, i] := 0)

  holds *exactly*, to floating point. ``tests/test_attribution.py`` asserts it.
  Nothing needs freezing on this path, and this module deliberately does not
  pretend otherwise.

* **Propagated path.** Zeroing a latent also changes the MLP output the CLT
  writes into the residual stream, which changes the *inputs* of later layers'
  MLPs, hence later latents, hence the pooled features. That indirect effect
  does travel through the transformer, and RoBERTa is post-LN: a LayerNorm sits
  between every sublayer and the next. Its ``1/sigma`` is a nonlinear function
  of the perturbed stream, and so are the attention softmaxes. Left live, they
  make contributions fail to compose: ablating {i} and {j} separately no longer
  sums to ablating {i, j}, and attribution scores silently stop predicting
  ablations.

  :class:`FrozenGraph` fixes ``sigma`` and the attention patterns to their clean
  values, which is the standard "frozen attention + frozen LayerNorm" local
  replacement model (Ameisen et al. 2025). Mean subtraction inside LayerNorm is
  linear and stays live; only the denominator is pinned.

  Honest caveat: even with both frozen, a TopK CLT is *not* globally linear,
  because the top-k selection at a later layer can change which latents are on.
  Freezing removes every nonlinearity except that gate. The propagated mode of
  :func:`verify_attribution` measures how much slack is left.

``eval/replacement.py`` does **not** freeze either one -- its docstring claims
attention is "pinned to ground truth", but it runs a second full forward pass
with substituted MLP outputs, so layer l+1's attention does see the perturbed
stream. It is fine for its own purpose (whole-model loss recovery) but must not
be reused for attribution. The freezing machinery lives here instead.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..data.smiles import batched
from ..models.base import HookedFoundationModel
from ..transcoder.clt import CrossLayerTranscoder

__all__ = [
    "pool_latents",
    "LinearLatentReadout",
    "FrozenGraph",
    "LatentReplacementRunner",
    "AttributionResult",
    "encode_latents",
    "live_latent_mask",
    "attribute",
    "verify_attribution",
    "VerificationResult",
    "pearson",
    "spearman",
]


# ======================================================================================
# pooling + readout
# ======================================================================================
def pool_latents(acts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool ``acts [L, B, T, F]`` over non-pad tokens -> ``[B, L*F]``.

    Flat feature index is ``l * F + i``. This matches
    :func:`molcircuits.eval.probes._pool` with ``pooling='mean'`` exactly, so a
    probe trained through ``extract_features`` can be used as a readout here.
    """
    m = mask.unsqueeze(0).unsqueeze(-1).to(acts.dtype)  # [1, B, T, 1]
    pooled = (acts * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)  # [L, B, F]
    L, B, F = pooled.shape
    return pooled.permute(1, 0, 2).reshape(B, L * F)


class LinearLatentReadout:
    """A fitted linear probe ``pooled latents -> scalar``, as a torch callable.

    Built from a scikit-learn ``Ridge``/``LinearRegression`` plus the
    ``StandardScaler`` it was fitted behind::

        yhat = ((pooled - mean) / scale)[:, cols] @ coef + intercept

    ``cols`` lets a circuit-restricted probe (fitted on a subset of latents) be
    applied to the full pooled vector, so every readout in this module speaks the
    same ``[B, L*F]`` interface.
    """

    def __init__(
        self,
        coef: np.ndarray | torch.Tensor,
        intercept: float = 0.0,
        mean: np.ndarray | torch.Tensor | None = None,
        scale: np.ndarray | torch.Tensor | None = None,
        cols: np.ndarray | torch.Tensor | None = None,
        n_features: int | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        def _t(v: Any) -> torch.Tensor | None:
            if v is None:
                return None
            return torch.as_tensor(np.asarray(v), dtype=dtype)

        self.coef = _t(coef)
        assert self.coef is not None
        self.coef = self.coef.reshape(-1)
        self.intercept = float(intercept)
        self.mean = _t(mean)
        self.scale = _t(scale)
        self.cols = None if cols is None else torch.as_tensor(np.asarray(cols), dtype=torch.long)
        self.n_features = int(
            n_features
            if n_features is not None
            else (self.coef.numel() if self.cols is None else int(self.cols.max()) + 1)
        )
        n_sel = self.coef.numel()
        for name, v in (("mean", self.mean), ("scale", self.scale)):
            if v is not None and v.numel() != n_sel:
                raise ValueError(
                    f"{name} has {v.numel()} entries but coef has {n_sel}; the scaler "
                    "must have been fitted on the same columns as the probe"
                )

    @classmethod
    def from_sklearn(
        cls,
        model: Any,
        scaler: Any | None = None,
        cols: np.ndarray | None = None,
        n_features: int | None = None,
    ) -> "LinearLatentReadout":
        return cls(
            coef=np.asarray(model.coef_).reshape(-1),
            intercept=float(np.asarray(model.intercept_).reshape(-1)[0]),
            mean=None if scaler is None else scaler.mean_,
            scale=None if scaler is None else scaler.scale_,
            cols=cols,
            n_features=n_features,
        )

    def __call__(self, pooled: torch.Tensor) -> torch.Tensor:
        """``pooled: [B, n_features]`` -> ``[B]``."""
        z = pooled if self.cols is None else pooled.index_select(1, self.cols.to(pooled.device))
        if self.mean is not None:
            z = z - self.mean.to(pooled.device, pooled.dtype)
        if self.scale is not None:
            z = z / self.scale.to(pooled.device, pooled.dtype).clamp_min(1e-12)
        return z @ self.coef.to(pooled.device, pooled.dtype) + self.intercept

    # --- introspection, used by the exactness test ---------------------------------
    @property
    def effective_weight(self) -> torch.Tensor:
        """``d yhat / d pooled`` as a dense ``[n_features]`` vector."""
        w = self.coef
        if self.scale is not None:
            w = w / self.scale.clamp_min(1e-12)
        if self.cols is None:
            return w
        out = torch.zeros(self.n_features, dtype=w.dtype)
        out[self.cols] = w
        return out


# ======================================================================================
# frozen LayerNorm + frozen attention
# ======================================================================================
def _iter_layernorms(module: nn.Module) -> Iterator[tuple[str, nn.LayerNorm]]:
    for name, m in module.named_modules():
        if isinstance(m, nn.LayerNorm):
            yield name, m


def _self_attention_modules(model: HookedFoundationModel) -> list[nn.Module]:
    """The per-layer self-attention modules of a BERT/RoBERTa-style encoder."""
    layers = getattr(model, "layers", None)
    if layers is None:
        return []
    out: list[nn.Module] = []
    for layer in layers:
        att = getattr(layer, "attention", None)
        sa = getattr(att, "self", None) if att is not None else None
        if sa is None or not all(hasattr(sa, p) for p in ("query", "key", "value")):
            return []
        out.append(sa)
    return out


class FrozenGraph:
    """Pin LayerNorm denominators and attention patterns to a clean forward pass.

    Usage::

        g = FrozenGraph(model)
        g.capture(model_kwargs)          # one clean pass, no_grad
        with g.frozen():
            ...                           # perturbed passes, same token batch

    Only valid for the exact ``(batch, seq_len)`` the capture ran on: the cached
    tensors are indexed positionally.
    """

    def __init__(
        self,
        model: HookedFoundationModel,
        freeze_layernorm: bool = True,
        freeze_attention: bool = True,
    ) -> None:
        self.model = model
        self.do_ln = bool(freeze_layernorm)
        self.do_attn = bool(freeze_attention)
        self._rstd: dict[str, torch.Tensor] = {}
        self._probs: dict[int, torch.Tensor] = {}
        self._captured = False

    # ---- capture ------------------------------------------------------------------
    @torch.no_grad()
    def capture(self, model_kwargs: dict[str, Any]) -> "FrozenGraph":
        self._rstd.clear()
        self._probs.clear()
        handles: list[Any] = []

        if self.do_ln:
            for name, ln in _iter_layernorms(self.model.hf_model):

                def pre(mod, args, name=name):  # noqa: ANN001
                    x = args[0]
                    var = x.float().var(dim=-1, keepdim=True, unbiased=False)
                    self._rstd[name] = torch.rsqrt(var + mod.eps).to(x.dtype)
                    return None

                handles.append(ln.register_forward_pre_hook(pre))

        sa_mods = _self_attention_modules(self.model) if self.do_attn else []
        clean_hs: dict[int, tuple[torch.Tensor, Any]] = {}
        for j, sa in enumerate(sa_mods):

            def pre_attn(mod, args, kwargs, j=j):  # noqa: ANN001
                hs = args[0] if args else kwargs.get("hidden_states")
                am = kwargs.get("attention_mask")
                if am is None and len(args) > 1:
                    am = args[1]
                clean_hs[j] = (hs.detach(), am)
                return None

            handles.append(sa.register_forward_pre_hook(pre_attn, with_kwargs=True))

        try:
            self.model.forward_model(**model_kwargs)
        finally:
            for h in handles:
                h.remove()

        for j, (hs, am) in clean_hs.items():
            self._probs[j] = _attention_probs(sa_mods[j], hs, am)

        if self.do_attn and sa_mods and not self._probs:
            raise RuntimeError(
                "attention freezing was requested but no self-attention module fired; "
                "FrozenGraph only knows BERT/RoBERTa-style .attention.self layers"
            )
        self._captured = True
        return self

    # ---- apply --------------------------------------------------------------------
    @contextlib.contextmanager
    def frozen(self) -> Iterator[None]:
        if not self._captured:
            raise RuntimeError("call FrozenGraph.capture() before .frozen()")
        patched: list[tuple[nn.Module, str]] = []
        try:
            if self.do_ln:
                for name, ln in _iter_layernorms(self.model.hf_model):
                    rstd = self._rstd.get(name)
                    if rstd is None:
                        continue
                    ln.forward = _make_frozen_ln(ln, rstd)  # type: ignore[method-assign]
                    patched.append((ln, "forward"))
            if self.do_attn:
                for j, sa in enumerate(_self_attention_modules(self.model)):
                    probs = self._probs.get(j)
                    if probs is None:
                        continue
                    sa.forward = _make_frozen_attention(sa, probs)  # type: ignore[method-assign]
                    patched.append((sa, "forward"))
            yield
        finally:
            for mod, attr in patched:
                # Drop the instance attribute so the class method is live again.
                object.__delattr__(mod, attr)


def _make_frozen_ln(ln: nn.LayerNorm, rstd: torch.Tensor) -> Callable[..., torch.Tensor]:
    """LayerNorm with ``1/sigma`` pinned. Mean subtraction stays live (it is linear)."""
    w, b = ln.weight, ln.bias

    def forward(x: torch.Tensor) -> torch.Tensor:
        if x.shape[:-1] != rstd.shape[:-1]:
            raise RuntimeError(
                f"frozen LayerNorm cached shape {tuple(rstd.shape)} does not match input "
                f"{tuple(x.shape)}; re-capture FrozenGraph for this token batch"
            )
        y = (x - x.mean(dim=-1, keepdim=True)) * rstd.to(x.dtype)
        if w is not None:
            y = y * w
        if b is not None:
            y = y + b
        return y

    return forward


@torch.no_grad()
def _attention_probs(sa: nn.Module, hidden: torch.Tensor, attn_mask: Any) -> torch.Tensor:
    """Softmax attention probabilities ``[B, H, T, T]`` from clean hidden states."""
    B, T, _ = hidden.shape
    H = int(sa.num_attention_heads)
    hd = int(sa.attention_head_size)
    q = sa.query(hidden).view(B, T, H, hd).transpose(1, 2)
    k = sa.key(hidden).view(B, T, H, hd).transpose(1, 2)
    scores = (q @ k.transpose(-1, -2)) * float(getattr(sa, "scaling", hd**-0.5))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            # HF sdpa convention: True == attend.
            scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + attn_mask.to(scores.dtype)
    return scores.softmax(dim=-1)


def _make_frozen_attention(sa: nn.Module, probs: torch.Tensor) -> Callable[..., Any]:
    """Self-attention with the pattern pinned; only the value path stays live.

    The result is exactly linear in ``hidden_states``, which is the whole point.
    """
    H = int(sa.num_attention_heads)
    hd = int(sa.attention_head_size)

    def forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        B, T, _ = hidden_states.shape
        if probs.shape[-1] != T or probs.shape[0] != B:
            raise RuntimeError(
                f"frozen attention cached shape {tuple(probs.shape)} does not match a "
                f"[{B}, ?, {T}, {T}] batch; re-capture FrozenGraph"
            )
        v = sa.value(hidden_states).view(B, T, H, hd).transpose(1, 2)
        out = (probs.to(v.dtype) @ v).transpose(1, 2).reshape(B, T, H * hd)
        return out, probs

    return forward


# ======================================================================================
# encoding latents
# ======================================================================================
@torch.no_grad()
def encode_latents(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    batch_size: int = 32,
    keep_special_tokens: bool = False,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, list[str]]]:
    """Yield ``(acts [L, B, T, F], mask [B, T], chunk)`` batch by batch."""
    dev = next(clt.parameters()).device
    for chunk in batched(iter(smiles), batch_size):
        io = model.mlp_io(chunk, keep_special_tokens=keep_special_tokens)
        L, B, T, d = io.inputs.shape
        acts, _ = clt.encode(io.inputs.reshape(L, B * T, d).to(dev, torch.float32))
        yield acts.reshape(L, B, T, -1), io.mask.to(dev), list(chunk)


@torch.no_grad()
def live_latent_mask(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    batch_size: int = 32,
    keep_special_tokens: bool = False,
) -> torch.Tensor:
    """Boolean ``[L, F]``: latents that fire on at least one token of this corpus.

    Determined empirically from forward passes, *not* from
    ``clt.tokens_since_fired`` -- in a checkpoint trained with weight decay the
    counter and the weights can disagree, and what matters downstream is whether
    a latent can ever be nonzero on *these* molecules.
    """
    alive: torch.Tensor | None = None
    for acts, _, _ in encode_latents(
        model, clt, smiles, batch_size=batch_size, keep_special_tokens=keep_special_tokens
    ):
        fired = (acts != 0).any(dim=2).any(dim=1)  # [L, F]
        alive = fired if alive is None else (alive | fired)
    if alive is None:
        raise ValueError("no molecules given")
    return alive


# ======================================================================================
# attribution
# ======================================================================================
@dataclass
class AttributionResult:
    """Per-latent attribution of a scalar readout, aggregated over molecules."""

    mean_abs: torch.Tensor  # [L, F]
    mean_signed: torch.Tensor  # [L, F]
    n_molecules: int
    pred_mean: float = float("nan")
    pred_std: float = float("nan")
    live: torch.Tensor | None = None  # [L, F] bool, if a mask was applied

    @property
    def n_layers(self) -> int:
        return int(self.mean_abs.shape[0])

    def top(self, n: int, restrict: torch.Tensor | None = None) -> list[tuple[int, int, float, float]]:
        """``[(layer, latent, mean_abs, mean_signed), ...]`` best-first."""
        score = self.mean_abs.clone()
        mask = restrict if restrict is not None else self.live
        if mask is not None:
            score = score.masked_fill(~mask.to(score.device), float("-inf"))
        L, F = score.shape
        n = int(min(n, int(torch.isfinite(score).sum())))
        if n <= 0:
            return []
        flat = score.reshape(-1).topk(n).indices
        out = []
        for idx in flat.tolist():
            l, i = divmod(idx, F)
            out.append((l, i, float(self.mean_abs[l, i]), float(self.mean_signed[l, i])))
        return out

    def flat_scores(self) -> np.ndarray:
        """``mean_abs`` flattened to ``[L*F]`` with index ``l*F + i``."""
        return self.mean_abs.reshape(-1).cpu().numpy()


def attribute(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    readout: Callable[[torch.Tensor], torch.Tensor],
    batch_size: int = 32,
    keep_special_tokens: bool = False,
    live: torch.Tensor | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> AttributionResult:
    """Gradient-x-activation attribution of ``readout`` onto every CLT latent.

    One backward pass per batch: ``yhat`` for molecule ``m`` depends only on
    ``acts[:, m]``, so ``d(sum_m yhat_m)/d acts`` gives every molecule's gradient
    at once with no cross-talk.
    """
    dev = next(clt.parameters()).device
    L, F = clt.n_layers, clt.d_latent
    acc_abs = torch.zeros(L, F, dtype=torch.float64, device=dev)
    acc_sgn = torch.zeros(L, F, dtype=torch.float64, device=dev)
    preds: list[torch.Tensor] = []
    n = 0
    total = len(smiles)

    for chunk in batched(iter(smiles), batch_size):
        with torch.no_grad():
            io = model.mlp_io(chunk, keep_special_tokens=keep_special_tokens)
            Ld, B, T, d = io.inputs.shape
            acts, _ = clt.encode(io.inputs.reshape(Ld, B * T, d).to(dev, torch.float32))
            acts = acts.reshape(Ld, B, T, -1)
        acts = acts.detach().requires_grad_(True)
        mask = io.mask.to(dev)

        pooled = pool_latents(acts, mask)  # [B, L*F]
        yhat = readout(pooled).reshape(-1)  # [B]
        (grad,) = torch.autograd.grad(yhat.sum(), acts)

        contrib = (acts.detach() * grad).sum(dim=2)  # [L, B, F]
        acc_abs += contrib.abs().sum(dim=1).double()
        acc_sgn += contrib.sum(dim=1).double()
        preds.append(yhat.detach().cpu())
        n += B
        if progress is not None:
            progress(n, total)

    if n == 0:
        raise ValueError("no molecules given")
    p = torch.cat(preds)
    res = AttributionResult(
        mean_abs=(acc_abs / n).float().cpu(),
        mean_signed=(acc_sgn / n).float().cpu(),
        n_molecules=n,
        pred_mean=float(p.mean()),
        pred_std=float(p.std()),
        live=None if live is None else live.cpu(),
    )
    return res


# ======================================================================================
# propagated ablation: the replacement model, one latent at a time
# ======================================================================================
class LatentReplacementRunner:
    """Run the frozen model with every MLP output replaced by the CLT's decode.

    Unlike :class:`molcircuits.eval.replacement.ReplacementModel` this is a
    **single sequential pass**: layer ``l``'s latents are encoded from whatever
    residual stream the *substituted* earlier layers produced, so ablating a
    layer-0 latent really does change the layer-2 latents. That is the effect we
    want to compare attribution against.

    LayerNorm denominators and attention patterns are pinned by
    :class:`FrozenGraph`, so everything except the CLT's own TopK gate is linear
    in the latents.
    """

    def __init__(
        self,
        model: HookedFoundationModel,
        clt: CrossLayerTranscoder,
        freeze: bool = True,
    ) -> None:
        if clt.n_layers != model.n_layers:
            raise ValueError(f"CLT has {clt.n_layers} layers, model exposes {model.n_layers}")
        if clt.use_pre_bias:
            raise NotImplementedError(
                "the sequential replacement runner encodes layer by layer and does not "
                "apply the pre-decoder bias subtraction; retrain without use_pre_bias or "
                "extend _encode_layer()"
            )
        if clt.activation_name != "topk":
            raise NotImplementedError(
                f"activation {clt.activation_name!r} selects latents across the whole "
                "token batch per layer; the sequential runner only matches per-token TopK"
            )
        self.model = model
        self.clt = clt.eval()
        self.freeze = bool(freeze)

    @torch.no_grad()
    def run(
        self,
        model_kwargs: dict[str, Any],
        graph: "FrozenGraph | None" = None,
        ablate: Sequence[tuple[int, int]] = (),
        smiles: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Return the replacement model's latents, ``[L, B, T, F]``.

        ``ablate`` is a list of ``(layer, latent)`` pairs zeroed immediately
        after the TopK, before they are decoded or pooled.

        ``smiles`` is required when the CLT was trained with injected features:
        they are part of its decode, so leaving them out silently feeds the
        frozen model a degraded reconstruction.
        """
        clt, model = self.clt, self.model
        layers = model.active_layers
        dev = next(clt.parameters()).device
        u = self._inject_grid(model_kwargs, smiles, dev)
        kill: dict[int, list[int]] = {}
        n_real = len(model.active_layers)
        for l, i in ablate:
            if int(l) == n_real:
                # Pseudo-layer: an injected channel. It has no encoder and never
                # passes TopK, so there is no activation to zero -- what gets
                # ablated is the channel's value in the decode, which removes
                # ``u_i W_inject^l`` from every layer at once.
                if u is None:
                    raise ValueError(
                        f"ablate asked for injected channel {i} but this CLT has "
                        "no injected features"
                    )
                if not 0 <= int(i) < u.shape[1]:
                    raise ValueError(
                        f"injected channel {i} out of range (n_inject={u.shape[1]})"
                    )
                u = u.clone()
                u[:, int(i)] = 0.0
                continue
            kill.setdefault(int(l), []).append(int(i))

        store: dict[int, torch.Tensor] = {}  # j -> acts [B*T, F]
        shape: dict[str, Any] = {}
        mods = model._layer_modules()
        handles: list[Any] = []

        def make_pre(j: int):
            def pre(mod, args):  # noqa: ANN001
                x = args[0]
                B, T, d = x.shape
                shape["BT"] = (B, T)
                pre_j = x.reshape(B * T, d).to(dev, torch.float32) @ clt.W_enc[j] + clt.b_enc[j]
                a = clt.activation(pre_j.unsqueeze(0)).squeeze(0)  # [B*T, F]
                if j in kill:
                    a = a.clone()
                    a[:, kill[j]] = 0.0
                store[j] = a
                return None

            return pre

        def make_post(j: int):
            def post(mod, args, output):  # noqa: ANN001
                srcs = clt.source_layers(j)
                w = clt.W_dec[j]  # [n_src, F, d]
                y = sum(store[s] @ w[n] for n, s in enumerate(srcs)) + clt.b_dec[j]
                if u is not None:
                    y = y + u @ clt.W_inject[j]
                B, T = shape["BT"]
                return y.reshape(B, T, clt.d_model).to(output.dtype).to(output.device)

            return post

        try:
            for j, li in enumerate(layers):
                in_mod, out_mod = mods[li]
                handles.append(in_mod.register_forward_pre_hook(make_pre(j)))
                handles.append(out_mod.register_forward_hook(make_post(j)))
            ctx = graph.frozen() if (graph is not None and self.freeze) else contextlib.nullcontext()
            with ctx:
                model.forward_model(**model_kwargs)
        finally:
            for h in handles:
                h.remove()

        B, T = shape["BT"]
        return torch.stack([store[j].reshape(B, T, -1) for j in range(len(layers))], dim=0)

    def _inject_grid(
        self,
        model_kwargs: dict[str, Any],
        smiles: Sequence[str] | None,
        dev: torch.device,
    ) -> torch.Tensor | None:
        """``[B*T, n_inject]`` feature values, or ``None`` for a plain CLT."""
        if not getattr(self.clt, "n_inject", 0):
            return None
        if smiles is None:
            raise ValueError(
                "this CLT decodes injected features "
                f"({', '.join(self.clt.inject_features)}); pass smiles= so they can "
                "be recomputed for this batch"
            )
        from ..data.features import token_feature_grid

        mask = self.model.token_mask(model_kwargs).cpu()
        grid = token_feature_grid(smiles, self.clt.inject_features, mask)
        return grid.reshape(-1, self.clt.n_inject).to(dev, torch.float32)


# ======================================================================================
# verification
# ======================================================================================
@dataclass
class VerificationResult:
    mode: str
    n_latents: int
    n_molecules: int
    pearson: float
    spearman: float
    attribution: list[float] = field(default_factory=list)
    measured: list[float] = field(default_factory=list)
    latents: list[tuple[int, int]] = field(default_factory=list)
    max_abs_error: float = float("nan")
    note: str = ""

    @property
    def trustworthy(self) -> bool:
        return bool(np.isfinite(self.spearman) and self.spearman >= 0.7)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "n_latents": self.n_latents,
            "n_molecules": self.n_molecules,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "max_abs_error": self.max_abs_error,
            "trustworthy": self.trustworthy,
            "note": self.note,
            "latents": [[int(l), int(i)] for l, i in self.latents],
            "attribution": [float(v) for v in self.attribution],
            "measured": [float(v) for v in self.measured],
        }

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        verdict = "OK" if self.trustworthy else "WEAK -- attributions do not predict ablations"
        return (
            f"verify[{self.mode}] n={self.n_latents} latents / {self.n_molecules} mols: "
            f"pearson={self.pearson:.4f} spearman={self.spearman:.4f}  -> {verdict}"
        )


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r, NaN when either side is constant or there are <3 points."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _rank(v: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared (the scipy convention)."""
    order = v.argsort(kind="stable")
    r = np.empty(len(v), dtype=np.float64)
    r[order] = np.arange(len(v), dtype=np.float64)
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, r)
    return (sums / counts)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho. Pure numpy -- no SciPy import, ties averaged."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3:
        return float("nan")
    return pearson(_rank(a), _rank(b))


_pearson, _spearman = pearson, spearman


def verify_attribution(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    readout: Callable[[torch.Tensor], torch.Tensor],
    result: AttributionResult,
    top_n: int = 32,
    mode: str = "direct",
    batch_size: int = 32,
    keep_special_tokens: bool = False,
    restrict: torch.Tensor | None = None,
) -> VerificationResult:
    """Do the attribution scores predict what ablation actually does?

    For the ``top_n`` latents by ``mean_abs``, zero the latent and measure the
    mean absolute change in the readout across ``smiles``. Report Pearson and
    Spearman against the attribution score.

    ``mode='direct'``
        Zero the latent in the pooled feature vector only. For a linear readout
        this is an identity check -- it must come out at 1.0 to machine
        precision, and anything else means the implementation is broken.
    ``mode='propagated'``
        Zero the latent inside a full replacement-model pass (frozen LayerNorm
        and attention), so the ablation also propagates through later layers'
        encoders. This is the *honest* test: it is the one that can fail.
    """
    picks = result.top(top_n, restrict=restrict)
    if not picks:
        raise ValueError("attribution result has no finite scores to verify")
    latents = [(l, i) for l, i, _, _ in picks]
    attr = np.array([a for _, _, a, _ in picks], dtype=np.float64)
    F = int(clt.d_latent)
    flat_idx = torch.tensor([l * F + i for l, i in latents], dtype=torch.long)

    if mode == "direct":
        delta_sum = np.zeros(len(latents))
        n = 0
        for acts, mask, _ in encode_latents(
            model, clt, smiles, batch_size=batch_size, keep_special_tokens=keep_special_tokens
        ):
            pooled = pool_latents(acts, mask)
            with torch.no_grad():
                base = readout(pooled).reshape(-1)
                for j, fi in enumerate(flat_idx.tolist()):
                    p2 = pooled.clone()
                    p2[:, fi] = 0.0
                    delta_sum[j] += float((readout(p2).reshape(-1) - base).abs().sum())
            n += pooled.shape[0]
        measured = delta_sum / max(n, 1)
        note = (
            "direct mode: linear readout, so measured == attribution analytically; "
            "a correlation below 1.0 is an implementation bug, not a finding"
        )
    elif mode == "propagated":
        runner = LatentReplacementRunner(model, clt)
        delta_sum = np.zeros(len(latents))
        n = 0
        for chunk in batched(iter(smiles), batch_size):
            kwargs = model.tokenize(chunk)
            graph = FrozenGraph(model).capture(kwargs)
            mask = model.token_mask(kwargs, keep_special_tokens=keep_special_tokens)
            dev = next(clt.parameters()).device
            with torch.no_grad():
                a0 = runner.run(kwargs, graph=graph, smiles=chunk)
                base = readout(pool_latents(a0, mask.to(dev))).reshape(-1)
                for j, (l, i) in enumerate(latents):
                    aj = runner.run(kwargs, graph=graph, ablate=[(l, i)], smiles=chunk)
                    pj = readout(pool_latents(aj, mask.to(dev))).reshape(-1)
                    delta_sum[j] += float((pj - base).abs().sum())
            n += len(chunk)
        measured = delta_sum / max(n, 1)
        note = (
            "propagated mode: full replacement-model pass with frozen LayerNorm and "
            "frozen attention; residual nonlinearity is the CLT's TopK gate"
        )
    else:
        raise ValueError(f"unknown mode {mode!r}; use 'direct' or 'propagated'")

    return VerificationResult(
        mode=mode,
        n_latents=len(latents),
        n_molecules=n,
        pearson=_pearson(attr, measured),
        spearman=_spearman(attr, measured),
        attribution=attr.tolist(),
        measured=measured.tolist(),
        latents=latents,
        max_abs_error=float(np.max(np.abs(attr - measured))) if len(attr) else float("nan"),
        note=note,
    )
