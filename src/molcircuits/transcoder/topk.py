"""TopK and BatchTopK sparse activations.

Both operate on a pre-activation tensor shaped ``[L, N, F]`` (layers, tokens,
latents) or ``[N, F]``, and return a tensor of the same shape that is zero
everywhere except at the selected entries.

* **TopK** (Gao et al. 2024, "Scaling and evaluating sparse autoencoders"):
  exactly ``k`` latents per *token*, per layer.
* **BatchTopK** (Bussmann et al. 2024): ``k * N`` latents per *layer* chosen
  across the whole token batch, so individual tokens may use more or fewer than
  ``k``. At inference time this needs a global threshold, which we estimate as a
  running mean of the per-batch minimum selected pre-activation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["topk_mask", "topk_activation", "batch_topk_activation", "TopK", "BatchTopK"]


def topk_mask(x: torch.Tensor, k: int, dim: int = -1) -> torch.Tensor:
    """Boolean mask selecting the ``k`` largest entries of ``x`` along ``dim``."""
    k = int(min(max(k, 0), x.shape[dim]))
    mask = torch.zeros_like(x, dtype=torch.bool)
    if k == 0:
        return mask
    idx = x.topk(k, dim=dim, sorted=False).indices
    mask.scatter_(dim, idx, True)
    return mask


def topk_activation(preacts: torch.Tensor, k: int) -> torch.Tensor:
    """``TopK_k(ReLU(preacts))`` over the last (latent) dimension.

    ReLU first, then TopK, exactly as written in the paper. Because ReLU is
    monotone this picks the same indices as TopK-then-ReLU, but any selected
    negative pre-activation is clamped to zero, so a token can end up with fewer
    than ``k`` *nonzero* latents -- which is the intended behaviour.
    """
    acts = torch.relu(preacts)
    mask = topk_mask(acts, k, dim=-1)
    return acts * mask


def batch_topk_activation(
    preacts: torch.Tensor, k: int, threshold: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """BatchTopK: ``k * n_tokens`` latents per layer, chosen across the batch.

    Returns ``(acts, per_layer_threshold)`` where the threshold is the smallest
    selected activation per layer (useful for inference-time thresholding).

    ``preacts`` must be ``[L, N, F]`` or ``[N, F]``.
    """
    squeeze = preacts.dim() == 2
    x = preacts.unsqueeze(0) if squeeze else preacts
    L, N, F = x.shape
    acts = torch.relu(x)

    if threshold is not None:
        thr = threshold.to(acts.device, acts.dtype).view(L, 1, 1)
        out = acts * (acts >= thr)
        return (out.squeeze(0) if squeeze else out), threshold

    total = int(min(max(k * N, 0), N * F))
    flat = acts.reshape(L, N * F)
    if total == 0:
        out = torch.zeros_like(acts)
        thr = torch.zeros(L, device=acts.device, dtype=acts.dtype)
        return (out.squeeze(0) if squeeze else out), thr
    vals, idx = flat.topk(total, dim=-1, sorted=False)
    keep = torch.zeros_like(flat, dtype=torch.bool)
    keep.scatter_(-1, idx, True)
    out = (flat * keep).reshape(L, N, F)
    thr = vals.min(dim=-1).values.detach()
    return (out.squeeze(0) if squeeze else out), thr


class TopK(nn.Module):
    """Stateless per-token TopK activation."""

    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = int(k)

    def forward(self, preacts: torch.Tensor) -> torch.Tensor:
        return topk_activation(preacts, self.k)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"k={self.k}"


class BatchTopK(nn.Module):
    """BatchTopK with a running inference threshold, one per layer."""

    def __init__(self, k: int, n_layers: int, momentum: float = 0.99) -> None:
        super().__init__()
        self.k = int(k)
        self.momentum = float(momentum)
        self.register_buffer("threshold", torch.zeros(n_layers))
        self.register_buffer("initialised", torch.zeros(1, dtype=torch.bool))

    def forward(self, preacts: torch.Tensor) -> torch.Tensor:
        if self.training:
            acts, thr = batch_topk_activation(preacts, self.k, threshold=None)
            with torch.no_grad():
                if bool(self.initialised.item()):
                    self.threshold.mul_(self.momentum).add_(
                        thr.to(self.threshold.dtype) * (1.0 - self.momentum)
                    )
                else:
                    self.threshold.copy_(thr.to(self.threshold.dtype))
                    self.initialised.fill_(True)
            return acts
        if not bool(self.initialised.item()):
            # No threshold learnt yet; fall back to per-token TopK.
            return topk_activation(preacts, self.k)
        acts, _ = batch_topk_activation(preacts, self.k, threshold=self.threshold)
        return acts

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"k={self.k}, momentum={self.momentum}"
