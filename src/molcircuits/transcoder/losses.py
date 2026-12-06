"""CLT training objective: normalized per-layer MSE + dead-latent auxiliary loss.

Total loss
----------
::

    L = sum_l  ||yhat_l - y_l||^2 / E_t[ ||y_l||^2 ]     (reconstruction)
      + alpha * sum_l s_l * ||ehat_l - e_l||^2 / E_t[ ||y_l||^2 ]  (auxiliary, Gao et al.)

where ``e_l = y_l - yhat_l`` is the reconstruction residual and
``s_l = min(n_dead_l / k_aux, 1)`` damps layers with few dead latents. Both
terms share the ``E_t[||y_l||^2]`` denominator so they stay on one scale.

The per-layer normalisation (dividing by the mean squared norm of that layer's
true MLP output) is what lets layers with very different output scales
contribute comparably -- without it, whichever layer happens to have the largest
activations dominates the gradient.

The auxiliary term is the "top-k auxiliary loss" of Gao et al. (2025): collect
latents that have not fired in ``dead_threshold`` tokens, take the top ``k_aux``
of them by pre-activation, decode them, and regress that onto the *residual
error* of the main reconstruction. Weight ``alpha = 1/32``.

Note that the aux term decodes **raw pre-activations** of the dead latents, not
ReLU'd ones -- dead latents have pre-activations <= 0 by definition, so a ReLU
there would zero them and kill the gradient. See
:meth:`CrossLayerTranscoder.aux_acts`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # pragma: no cover
    from .clt import CrossLayerTranscoder

__all__ = [
    "LossOutput",
    "per_layer_normalized_mse",
    "reconstruction_loss",
    "aux_dead_latent_loss",
    "clt_loss",
]

_EPS = 1e-8


@dataclass
class LossOutput:
    """Scalar loss plus the pieces worth logging."""

    total: torch.Tensor
    recon: torch.Tensor
    aux: torch.Tensor
    per_layer_nmse: torch.Tensor  # [L] normalized MSE per layer (== FVU-ish)
    n_dead: int = 0
    extras: dict = field(default_factory=dict)

    def item_dict(self) -> dict[str, float]:
        d = {
            "loss": float(self.total.detach()),
            "loss_recon": float(self.recon.detach()),
            "loss_aux": float(self.aux.detach()),
            "n_dead": float(self.n_dead),
        }
        for i, v in enumerate(self.per_layer_nmse.detach().tolist()):
            d[f"nmse/layer{i}"] = float(v)
        return d


def per_layer_normalized_mse(
    yhat: torch.Tensor, y: torch.Tensor, eps: float = _EPS
) -> torch.Tensor:
    """Per-layer MSE divided by that layer's mean squared output norm -> ``[L]``.

    ``yhat``/``y`` are ``[L, N, d]``. Both numerator and denominator sum over the
    model dimension and average over tokens, so the result equals the fraction of
    variance unexplained about the origin (FVU with a zero baseline).
    """
    if yhat.shape != y.shape:
        raise ValueError(f"shape mismatch: yhat {tuple(yhat.shape)} vs y {tuple(y.shape)}")
    if yhat.dim() != 3:
        raise ValueError(f"expected [L, N, d] tensors, got {tuple(yhat.shape)}")
    err = (yhat - y).pow(2).sum(dim=-1).mean(dim=-1)  # [L]
    scale = y.pow(2).sum(dim=-1).mean(dim=-1)  # [L] mean squared norm
    return err / (scale + eps)


def reconstruction_loss(
    yhat: torch.Tensor, y: torch.Tensor, eps: float = _EPS
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(scalar summed over layers, per-layer vector)``."""
    per_layer = per_layer_normalized_mse(yhat, y, eps=eps)
    return per_layer.sum(), per_layer


def aux_dead_latent_loss(
    clt: "CrossLayerTranscoder",
    preacts: torch.Tensor,
    error: torch.Tensor,
    dead: torch.Tensor,
    y_scale: torch.Tensor,
    k_aux: int | None = None,
    eps: float = _EPS,
) -> torch.Tensor:
    """Gao et al. top-k auxiliary loss on dead latents.

    Parameters
    ----------
    preacts
        ``[L, N, F]`` pre-activations from the main forward pass.
    error
        ``[L, N, d]`` residual ``y - yhat`` of the main reconstruction (detached
        by the caller or not -- gradients only reach the aux decoders either way,
        but detaching is the standard choice and what :func:`clt_loss` does).
    dead
        ``[L, F]`` boolean mask of dead latents.
    y_scale
        ``[L]`` mean squared norm of the *target* ``y`` per layer -- the same
        denominator :func:`per_layer_normalized_mse` uses. Normalising by this
        rather than by ``E||e||^2`` is what keeps the aux term on the same scale
        as the reconstruction term. Dividing by the residual instead would make
        the aux loss *grow* as reconstruction improves and the residual shrinks,
        which is backwards; measured on a trained checkpoint that put aux at
        98% of the total loss.
    """
    if not bool(dead.any()):
        return error.new_zeros(())
    aux_acts = clt.aux_acts(preacts, dead, k_aux=k_aux)
    if not bool((aux_acts != 0).any()):
        return error.new_zeros(())
    # No decoder bias: the bias is already accounted for by the main prediction.
    ehat = clt.decode(aux_acts, add_bias=False)
    num = (ehat - error).pow(2).sum(dim=-1).mean(dim=-1)  # [L]
    den = y_scale.to(num.dtype) + eps  # [L]
    # Damp the loss on layers that only have a handful of dead latents: with
    # n_dead << k_aux there are too few latents to explain the residual, so the
    # term would otherwise sit near its 1.0 ceiling and add constant pressure
    # for no reason. Same heuristic as EleutherAI/sparsify.
    k_eff = int(k_aux if k_aux is not None else clt.k_aux)
    n_dead_per_layer = dead.sum(dim=-1).to(num.dtype)  # [L]
    scale = (n_dead_per_layer / max(k_eff, 1)).clamp(max=1.0)  # [L]
    return (scale * num / den).sum()


def clt_loss(
    clt: "CrossLayerTranscoder",
    y: torch.Tensor,
    yhat: torch.Tensor,
    preacts: torch.Tensor,
    acts: torch.Tensor | None = None,
    alpha: float | None = None,
    k_aux: int | None = None,
    dead_threshold_tokens: int | None = None,
    use_aux: bool = True,
    eps: float = _EPS,
) -> LossOutput:
    """Full CLT objective.

    ``acts`` is only used to advance the dead-latent counters; pass ``None`` if
    the caller already did that.
    """
    alpha = float(alpha if alpha is not None else 1.0 / 32.0)
    recon, per_layer = reconstruction_loss(yhat, y, eps=eps)

    if acts is not None:
        clt.update_dead_tracking(acts.detach())

    aux = yhat.new_zeros(())
    n_dead = 0
    if use_aux and alpha > 0:
        dead = clt.dead_mask(dead_threshold_tokens)
        n_dead = int(dead.sum().item())
        if n_dead > 0:
            error = (y - yhat).detach()
            y_scale = y.detach().pow(2).sum(dim=-1).mean(dim=-1)  # [L]
            aux = aux_dead_latent_loss(
                clt, preacts, error, dead, y_scale, k_aux=k_aux, eps=eps
            )

    total = recon + alpha * aux
    return LossOutput(
        total=total,
        recon=recon,
        aux=aux,
        per_layer_nmse=per_layer.detach(),
        n_dead=n_dead,
    )
