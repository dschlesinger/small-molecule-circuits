"""Cross-layer transcoder (CLT) and its per-layer (PLT) special case.

Definition (ProtoMech, arXiv 2602.12026; originally Ameisen et al. 2025)
-----------------------------------------------------------------------
For each layer ``l`` of a frozen transformer let ``x_l`` be the MLP sublayer's
input (the post-LayerNorm residual stream entering the MLP) and ``y_l`` its
output (pre-residual-add, pre-LayerNorm). The transcoder is

    a_l    = TopK_k( ReLU( W_enc^l x_l + b_enc^l ) )            in R^{d_latent}
    yhat_l = sum_{l' <= l} W_dec^{l'->l} a_{l'} + b_dec^l        in R^{d_model}

With ``inject_features`` the decode gains one always-on term per feature,
``+ W_inject^l u``, where ``u`` holds per-molecule scalars (molecular weight,
token length, ...) that the transcoder would otherwise have to spend TopK
latents re-deriving. See :mod:`molcircuits.data.features`.

so layer ``l``'s latents write into *every* later layer's MLP output, which is
what makes the decoders "cross-layer". Setting ``cross_layer=False`` keeps only
``W_dec^{l->l}``, giving the per-layer transcoder (PLT) baseline with identical
hyperparameters -- a one-flag change.

Parameter layout
----------------
``W_enc``  : ``[L, d_model, d_latent]``
``b_enc``  : ``[L, d_latent]``
``b_dec``  : ``[L, d_model]``
``W_dec``  : a ``ParameterList`` with one entry per *target* layer ``l``, shaped
``[n_src(l), d_latent, d_model]`` where ``n_src(l) = l+1`` (CLT) or ``1`` (PLT).
Grouping by target layer turns the decode into one batched matmul per layer.

Memory warning: a CLT holds ``L(L+1)/2`` decoder matrices. At ``L=3``,
``d_model=768``, expansion 10 that is 6 x 7680 x 768 ~ 35M decoder parameters
(fine). At ``L=33`` it is ~3.3e9 -- trace a subset of layers instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn as nn

from ..config import CLTConfig
from .topk import BatchTopK, TopK

__all__ = ["CLTOutput", "CrossLayerTranscoder"]


@dataclass
class CLTOutput:
    """What a CLT forward pass returns."""

    yhat: torch.Tensor  # [L, N, d] predicted MLP outputs
    acts: torch.Tensor  # [L, N, F] sparse latent activations
    preacts: torch.Tensor  # [L, N, F] pre-activation (pre-ReLU) values
    inject: torch.Tensor | None = None  # [N, n_inject] injected feature values

    @property
    def l0(self) -> torch.Tensor:
        """Mean number of nonzero latents per token, per layer -> ``[L]``."""
        return (self.acts != 0).float().sum(dim=-1).mean(dim=-1)


class CrossLayerTranscoder(nn.Module):
    """Sparse cross-layer transcoder bank over a frozen transformer's MLPs.

    Parameters
    ----------
    n_layers, d_model, d_latent, k
        Architecture. ``d_latent`` defaults to ``expansion_factor * d_model``.
    cross_layer
        ``True`` -> CLT, ``False`` -> PLT baseline.
    activation
        ``"topk"`` (per-token) or ``"batchtopk"``.
    inject_features
        Names of per-molecule scalar features (``mw``, ``len``, ``log_len``,
        ...) given to the decoder for free as always-on, un-gated channels. See
        :mod:`molcircuits.data.features`. Empty (the default) is the plain CLT.
    """

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_latent: int | None = None,
        expansion_factor: int = 10,
        k: int = 16,
        k_aux: int | None = None,
        cross_layer: bool = True,
        activation: str = "topk",
        inject_features: Iterable[str] | None = None,
        tied_init: bool = True,
        normalize_decoder_init: bool = True,
        use_pre_bias: bool = False,
        dead_threshold_tokens: int = 10_000_000,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.d_latent = int(d_latent if d_latent is not None else expansion_factor * d_model)
        self.k = int(k)
        self.k_aux = int(k_aux if k_aux is not None else d_model // 2)
        self.cross_layer = bool(cross_layer)
        self.activation_name = str(activation).lower()
        self.inject_features = list(inject_features or [])
        self.n_inject = len(self.inject_features)
        self.use_pre_bias = bool(use_pre_bias)
        self.dead_threshold_tokens = int(dead_threshold_tokens)

        gen = None
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))

        L, d, F = self.n_layers, self.d_model, self.d_latent

        # ---- encoder ---------------------------------------------------------
        w_enc = torch.empty(L, d, F, dtype=torch.float32)
        _init_normal_(w_enc, std=1.0 / math.sqrt(d), generator=gen)
        self.W_enc = nn.Parameter(w_enc.to(dtype))
        self.b_enc = nn.Parameter(torch.zeros(L, F, dtype=dtype))

        # ---- decoders, grouped by target layer -------------------------------
        self.W_dec = nn.ParameterList()
        for tgt in range(L):
            n_src = (tgt + 1) if self.cross_layer else 1
            w = torch.empty(n_src, F, d, dtype=torch.float32)
            if tied_init:
                for j, src in enumerate(self.source_layers(tgt)):
                    # W_dec^{src->tgt} initialised as (W_enc^src)^T  -> [F, d]
                    w[j] = w_enc[src].T.clone()
            else:
                _init_normal_(w, std=1.0 / math.sqrt(F), generator=gen)
            self.W_dec.append(nn.Parameter(w.to(dtype)))
        self.b_dec = nn.Parameter(torch.zeros(L, d, dtype=dtype))

        # ---- injected-feature decoders --------------------------------------
        # One always-on channel per feature (molecular weight, token length,
        # ...), ungated by TopK, with its own decoder vector into every layer.
        # Zero-initialised so an injected run starts exactly where a plain run
        # would and only moves off zero if the feature actually helps.
        if self.n_inject:
            self.W_inject = nn.Parameter(torch.zeros(L, self.n_inject, d, dtype=dtype))
        else:
            self.register_parameter("W_inject", None)

        if normalize_decoder_init:
            # Unit-norm each latent's decoder vector. Done at init ONLY: TopK SAEs
            # do not need the "remove the gradient component parallel to the
            # decoder direction" trick that L1 SAEs use, so no renormalisation
            # is applied during training.
            self.normalize_decoder_(eps=1e-8)

        # ---- activation ------------------------------------------------------
        if self.activation_name == "topk":
            self.activation = TopK(self.k)
        elif self.activation_name == "batchtopk":
            self.activation = BatchTopK(self.k, n_layers=L)
        else:
            raise ValueError(f"unknown activation {activation!r}; use 'topk' or 'batchtopk'")

        # ---- dead-latent bookkeeping ----------------------------------------
        self.register_buffer("tokens_since_fired", torch.zeros(L, F, dtype=torch.float64))
        self.register_buffer("tokens_seen", torch.zeros((), dtype=torch.float64))

        self.to(device)

    # ------------------------------------------------------------------ config
    @classmethod
    def from_config(
        cls,
        cfg: CLTConfig,
        d_model: int | None = None,
        n_layers: int | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "CrossLayerTranscoder":
        if d_model is not None or n_layers is not None:
            cfg = cfg.resolve(
                d_model if d_model is not None else cfg.d_model,
                n_layers if n_layers is not None else cfg.n_layers,
            )
        if cfg.d_model is None or cfg.n_layers is None:
            raise ValueError("CLTConfig.resolve() must be called before from_config()")
        if cfg.d_latent is None:
            cfg.d_latent = cfg.expansion_factor * cfg.d_model
        if cfg.k_aux is None:
            cfg.k_aux = cfg.d_model // 2
        return cls(
            n_layers=cfg.n_layers,
            d_model=cfg.d_model,
            d_latent=cfg.d_latent,
            expansion_factor=cfg.expansion_factor,
            k=cfg.k,
            k_aux=cfg.k_aux,
            cross_layer=cfg.cross_layer,
            activation=cfg.activation,
            inject_features=cfg.inject_features,
            tied_init=cfg.tied_init,
            normalize_decoder_init=cfg.normalize_decoder_init,
            use_pre_bias=cfg.use_pre_bias,
            dead_threshold_tokens=cfg.dead_threshold_tokens,
            dtype=dtype,
            device=device,
            seed=cfg.seed,
        )

    # ------------------------------------------------------------------ layout
    def source_layers(self, target: int) -> list[int]:
        """Source layers whose latents write into ``target``'s MLP output."""
        return list(range(target + 1)) if self.cross_layer else [target]

    @property
    def n_decoder_matrices(self) -> int:
        L = self.n_layers
        return L * (L + 1) // 2 if self.cross_layer else L

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------ encode
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x: [L, N, d]`` -> ``(acts [L, N, F], preacts [L, N, F])``."""
        self._check_x(x)
        if self.use_pre_bias:
            x = x - self.b_dec.unsqueeze(1).to(x.dtype)
        w = self.W_enc.to(x.dtype)
        preacts = torch.einsum("lnd,ldf->lnf", x, w) + self.b_enc.to(x.dtype).unsqueeze(1)
        acts = self.activation(preacts)
        return acts, preacts

    # ------------------------------------------------------------------ decode
    def decode(
        self,
        acts: torch.Tensor,
        add_bias: bool = True,
        inject: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``acts: [L, N, F]`` -> predicted MLP outputs ``[L, N, d]``.

        ``inject`` is the optional ``[N, n_inject]`` matrix of per-token feature
        values (see :mod:`molcircuits.data.features`). It is added through
        ``W_inject`` at every layer. Omitting it on an injected model is the
        same as feeding all-zero features, which is *not* the training-time
        condition -- pass the features in, or expect degraded reconstruction.
        """
        if acts.dim() != 3 or acts.shape[0] != self.n_layers:
            raise ValueError(
                f"expected acts of shape [{self.n_layers}, N, {self.d_latent}], "
                f"got {tuple(acts.shape)}"
            )
        inject = self._check_inject(inject, n_tokens=acts.shape[1])
        outs = []
        for tgt in range(self.n_layers):
            srcs = self.source_layers(tgt)
            a = acts[srcs[0] : srcs[-1] + 1] if self.cross_layer else acts[tgt : tgt + 1]
            w = self.W_dec[tgt].to(acts.dtype)  # [n_src, F, d]
            # sum over source layers and latents
            y = torch.einsum("snf,sfd->nd", a, w)
            if inject is not None:
                y = y + inject.to(acts.dtype) @ self.W_inject[tgt].to(acts.dtype)
            if add_bias:
                y = y + self.b_dec[tgt].to(acts.dtype)
            outs.append(y)
        return torch.stack(outs, dim=0)

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, inject: torch.Tensor | None = None) -> CLTOutput:
        acts, preacts = self.encode(x)
        yhat = self.decode(acts, inject=inject)
        return CLTOutput(yhat=yhat, acts=acts, preacts=preacts, inject=inject)

    def _check_inject(
        self, inject: torch.Tensor | None, n_tokens: int
    ) -> torch.Tensor | None:
        if self.n_inject == 0:
            if inject is not None and inject.numel():
                raise ValueError(
                    "this transcoder was built without injected features, but "
                    f"inject of shape {tuple(inject.shape)} was passed"
                )
            return None
        if inject is None:
            return None
        if inject.dim() != 2 or inject.shape != (n_tokens, self.n_inject):
            raise ValueError(
                f"expected inject of shape [{n_tokens}, {self.n_inject}] "
                f"({', '.join(self.inject_features)}), got {tuple(inject.shape)}"
            )
        return inject

    # ------------------------------------------------------------ dead latents
    @torch.no_grad()
    def update_dead_tracking(self, acts: torch.Tensor) -> None:
        """Advance per-latent "tokens since last fired" counters.

        ``acts`` is ``[L, N, F]``; a latent counts as fired if it is nonzero for
        at least one token in the batch.
        """
        n_tokens = float(acts.shape[1])
        fired = (acts != 0).any(dim=1)  # [L, F]
        self.tokens_since_fired.add_(n_tokens)
        self.tokens_since_fired.masked_fill_(fired, 0.0)
        self.tokens_seen.add_(n_tokens)

    @torch.no_grad()
    def dead_mask(self, threshold_tokens: int | None = None) -> torch.Tensor:
        """Boolean ``[L, F]``: latents that have not fired for too long."""
        thr = float(
            threshold_tokens if threshold_tokens is not None else self.dead_threshold_tokens
        )
        return self.tokens_since_fired > thr

    @torch.no_grad()
    def dead_fraction(self, threshold_tokens: int | None = None) -> torch.Tensor:
        """Fraction of dead latents per layer -> ``[L]``."""
        return self.dead_mask(threshold_tokens).float().mean(dim=-1)

    def aux_acts(
        self,
        preacts: torch.Tensor,
        dead: torch.Tensor,
        k_aux: int | None = None,
    ) -> torch.Tensor:
        """Top-``k_aux`` *dead* latents per token, per layer (zeros elsewhere).

        This is the activation tensor fed to the Gao et al. auxiliary loss.

        The returned values are **raw pre-activations**, not ReLU'd ones. That
        is deliberate and it is the whole point of the auxiliary loss. A latent
        is dead precisely because ``relu(W_enc . x + b_enc)`` is zero for it on
        every token, i.e. its pre-activation is <= 0. Applying ReLU here would
        therefore zero exactly the latents this loss exists to revive, giving
        ``ehat == 0``, a constant loss of 1.0 per layer, and *no gradient at
        all* -- a silent no-op. Keeping the raw (negative) pre-activations lets
        gradient flow back into ``W_enc``/``b_enc`` and push the useful dead
        latents back above zero.

        Live latents are excluded by filling them with ``-inf`` before the
        top-k, not with ``0``: with ``0`` the top-k would happily rank live
        latents above dead ones whose pre-activations are negative. Entries
        selected only because a layer has fewer than ``k_aux`` dead latents
        come back as ``-inf`` and are zeroed, so each layer contributes
        ``min(k_aux, n_dead_l)`` nonzero latents without needing a per-layer k.

        Matches ``EleutherAI/sparsify`` ``sparse_coder.py`` (``auxk_latents =
        torch.where(dead_mask[None], pre_acts, -inf)``).
        """
        k_aux = int(k_aux if k_aux is not None else self.k_aux)
        if k_aux <= 0 or not bool(dead.any()):
            return torch.zeros_like(preacts)
        neg_inf = torch.finfo(preacts.dtype).min
        masked = torch.where(dead.unsqueeze(1), preacts, preacts.new_full((), neg_inf))
        k_eff = min(k_aux, masked.shape[-1])
        vals, idx = masked.topk(k_eff, dim=-1, sorted=False)
        # Layers with fewer than k_eff dead latents pad the top-k with the
        # sentinel; drop those so they contribute nothing.
        vals = vals.masked_fill(vals <= neg_inf, 0.0)
        return torch.zeros_like(preacts).scatter_(-1, idx, vals)

    # ------------------------------------------------------------- decoder norm
    @torch.no_grad()
    def normalize_decoder_(self, eps: float = 1e-8) -> None:
        """Scale every latent's decoder vector to unit L2 norm (init-time use)."""
        for w in self.W_dec:
            norms = w.norm(dim=-1, keepdim=True).clamp_min(eps)
            w.div_(norms)

    @torch.no_grad()
    def decoder_norms(self) -> torch.Tensor:
        """L2 norm of each latent's decoder vector, summed in quadrature across
        target layers -> ``[L, F]`` (how loudly each latent writes overall)."""
        out = torch.zeros(self.n_layers, self.d_latent, device=self.b_dec.device)
        for tgt in range(self.n_layers):
            w = self.W_dec[tgt]  # [n_src, F, d]
            sq = w.pow(2).sum(dim=-1)  # [n_src, F]
            for j, src in enumerate(self.source_layers(tgt)):
                out[src] += sq[j].to(out.dtype)
        return out.sqrt()

    @torch.no_grad()
    def injected_norms(self) -> torch.Tensor:
        """L2 norm of each injected feature's decoder vector -> ``[L, n_inject]``.

        Zero at init, so this is the direct read on whether the transcoder
        actually used an injected feature and where it used it.
        """
        if self.n_inject == 0:
            return torch.zeros(self.n_layers, 0, device=self.b_dec.device)
        return self.W_inject.detach().norm(dim=-1)

    # ------------------------------------------------------------------ helpers
    def _check_x(self, x: torch.Tensor) -> None:
        if x.dim() != 3:
            raise ValueError(f"expected x of shape [L, N, d], got {tuple(x.shape)}")
        if x.shape[0] != self.n_layers or x.shape[2] != self.d_model:
            raise ValueError(
                f"expected x of shape [{self.n_layers}, N, {self.d_model}], "
                f"got {tuple(x.shape)}"
            )

    def config_dict(self) -> dict[str, Any]:
        return {
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "d_latent": self.d_latent,
            "k": self.k,
            "k_aux": self.k_aux,
            "cross_layer": self.cross_layer,
            "activation": self.activation_name,
            "inject_features": list(self.inject_features),
            "use_pre_bias": self.use_pre_bias,
            "dead_threshold_tokens": self.dead_threshold_tokens,
        }

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        kind = "CLT" if self.cross_layer else "PLT"
        inj = f", inject={'+'.join(self.inject_features)}" if self.n_inject else ""
        return (
            f"{kind}: L={self.n_layers}, d_model={self.d_model}, d_latent={self.d_latent}, "
            f"k={self.k}, decoders={self.n_decoder_matrices}{inj}"
        )


def _init_normal_(
    t: torch.Tensor, std: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    if generator is not None:
        t.normal_(mean=0.0, std=std, generator=generator)
    else:
        t.normal_(mean=0.0, std=std)
    return t


def iter_decoder_pairs(clt: CrossLayerTranscoder) -> Iterable[tuple[int, int, torch.Tensor]]:
    """Yield ``(src_layer, tgt_layer, W_dec[src->tgt] of shape [F, d])``."""
    for tgt in range(clt.n_layers):
        for j, src in enumerate(clt.source_layers(tgt)):
            yield src, tgt, clt.W_dec[tgt][j]
