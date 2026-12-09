"""Evaluation metrics for cross-layer transcoders.

* **FVU / explained variance** per layer -- how much of the true MLP output the
  transcoder reconstructs. Reported both about the origin (matching the training
  loss) and about the mean (the usual "explained variance").
* **L0** -- mean nonzero latents per token per layer. Should sit at or just below
  ``k``.
* **Dead fraction** -- latents that have not fired within the dead threshold.
* **MLM loss recovered** -- the downstream metric that actually matters; see
  :mod:`molcircuits.eval.replacement`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # pragma: no cover
    from ..transcoder.clt import CrossLayerTranscoder

__all__ = [
    "fvu",
    "explained_variance",
    "l0",
    "dead_latent_stats",
    "injected_feature_stats",
    "reconstruction_metrics",
    "loss_recovered",
    "cosine_similarity_per_layer",
]

_EPS = 1e-8


def fvu(yhat: torch.Tensor, y: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """Fraction of variance unexplained about the origin, per layer -> ``[L]``."""
    num = (yhat - y).pow(2).sum(dim=-1).mean(dim=-1)
    den = y.pow(2).sum(dim=-1).mean(dim=-1)
    return num / (den + eps)


def explained_variance(yhat: torch.Tensor, y: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """1 - Var(y - yhat)/Var(y), per layer -> ``[L]`` (mean-centred)."""
    resid = y - yhat
    num = resid.var(dim=(1, 2), unbiased=False)
    den = y.var(dim=(1, 2), unbiased=False)
    return 1.0 - num / (den + eps)


def cosine_similarity_per_layer(
    yhat: torch.Tensor, y: torch.Tensor, eps: float = _EPS
) -> torch.Tensor:
    """Mean per-token cosine similarity between prediction and truth -> ``[L]``."""
    num = (yhat * y).sum(dim=-1)
    den = yhat.norm(dim=-1) * y.norm(dim=-1) + eps
    return (num / den).mean(dim=-1)


def l0(acts: torch.Tensor) -> torch.Tensor:
    """Mean nonzero latents per token, per layer -> ``[L]``."""
    return (acts != 0).float().sum(dim=-1).mean(dim=-1)


def dead_latent_stats(
    clt: "CrossLayerTranscoder", threshold_tokens: int | None = None
) -> dict[str, float]:
    frac = clt.dead_fraction(threshold_tokens)
    out = {"dead/fraction_mean": float(frac.mean())}
    for i, v in enumerate(frac.tolist()):
        out[f"dead/layer{i}"] = float(v)
    out["dead/tokens_seen"] = float(clt.tokens_seen)
    return out


@torch.no_grad()
def reconstruction_metrics(
    yhat: torch.Tensor,
    y: torch.Tensor,
    acts: torch.Tensor | None = None,
    prefix: str = "",
) -> dict[str, float]:
    """Per-layer FVU / explained variance / cosine / L0, flattened for logging."""
    out: dict[str, float] = {}
    f = fvu(yhat, y)
    ev = explained_variance(yhat, y)
    cos = cosine_similarity_per_layer(yhat, y)
    out[f"{prefix}fvu_mean"] = float(f.mean())
    out[f"{prefix}ev_mean"] = float(ev.mean())
    out[f"{prefix}cos_mean"] = float(cos.mean())
    for i in range(y.shape[0]):
        out[f"{prefix}fvu/layer{i}"] = float(f[i])
        out[f"{prefix}ev/layer{i}"] = float(ev[i])
        out[f"{prefix}cos/layer{i}"] = float(cos[i])
    if acts is not None:
        a = l0(acts)
        out[f"{prefix}l0_mean"] = float(a.mean())
        for i in range(a.shape[0]):
            out[f"{prefix}l0/layer{i}"] = float(a[i])
    return out


def loss_recovered(
    clean_loss: float, replaced_loss: float, ablated_loss: float, eps: float = _EPS
) -> float:
    """Standard "fraction of loss recovered" score.

    ``1.0`` means the replacement model matches the original; ``0.0`` means it is
    no better than zero-ablating every MLP.

    ::

        recovered = (ablated - replaced) / (ablated - clean)
    """
    denom = (ablated_loss - clean_loss)
    if abs(denom) < eps:
        return float("nan")
    return float((ablated_loss - replaced_loss) / denom)


def injected_feature_stats(clt: "CrossLayerTranscoder") -> dict[str, float]:
    """Decoder norm of each injected feature, per layer and summed.

    Every ``W_inject`` vector starts at exactly zero, so a norm that stays near
    zero means the transcoder found the feature useless, and a growing norm
    means it is leaning on it instead of spending latents on it.
    """
    n_inject = int(getattr(clt, "n_inject", 0))
    if n_inject == 0:
        return {}
    norms = clt.injected_norms()  # [L, n_inject]
    out: dict[str, float] = {}
    for f, name in enumerate(clt.inject_features):
        col = norms[:, f]
        out[f"inject/{name}"] = float(col.norm())
        for l in range(norms.shape[0]):
            out[f"inject/{name}/layer{l}"] = float(col[l])
    return out
