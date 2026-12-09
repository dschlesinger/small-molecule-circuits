"""Replacement model: swap every MLP output for the transcoder's prediction.

Procedure (two passes)
----------------------
1. **Clean pass.** Run the frozen model with capture hooks; record the MLP input
   ``x_l`` and output ``y_l`` of every layer, plus the clean MLM loss.
2. **Predict.** Feed the ground-truth ``x_l`` to the CLT to get ``yhat_l``.
3. **Replacement pass.** Run the model again, but have each layer's
   ``output.dense`` forward hook return ``yhat_l`` instead of its own output.
   Computing the predictions from *clean* inputs stops the CLT's own errors from
   compounding layer to layer, but it does **not** freeze anything downstream:
   substituting ``yhat_l`` perturbs the residual stream, so layer ``l+1``'s
   attention softmaxes and every LayerNorm ``1/sigma`` after layer ``l`` are
   computed on the perturbed stream, not the clean one.
4. **Ablation baseline.** Same, but substitute zeros, to get the denominator of
   the "fraction of loss recovered" score.

Do not reuse this for attribution
---------------------------------
Letting the downstream graph react is the right thing *here*: "fraction of MLM
loss recovered" is meant to measure the real end-to-end effect of swapping the
MLPs out. But it means contributions do not compose -- ablating ``{i}`` and
``{j}`` separately will not sum to ablating ``{i, j}`` -- so attribution scores
computed on top of this would silently stop predicting ablations. For that,
use :class:`molcircuits.eval.attribution.FrozenGraph`, which pins the attention
patterns and the LayerNorm denominators to their clean values.

Reported: clean / replaced / zero-ablated MLM loss, fraction recovered, and
per-layer FVU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as Fn

from ..models.base import HookedFoundationModel
from ..train.metrics import fvu, l0, loss_recovered
from ..transcoder.clt import CrossLayerTranscoder

__all__ = ["ReplacementResult", "ReplacementModel", "evaluate_replacement"]


@dataclass
class ReplacementResult:
    clean_loss: float = float("nan")
    replaced_loss: float = float("nan")
    ablated_loss: float = float("nan")
    fraction_recovered: float = float("nan")
    per_layer_fvu: list[float] = field(default_factory=list)
    per_layer_l0: list[float] = field(default_factory=list)
    n_tokens: int = 0
    n_sequences: int = 0

    def to_dict(self) -> dict[str, float]:
        d = {
            "replacement/clean_loss": self.clean_loss,
            "replacement/replaced_loss": self.replaced_loss,
            "replacement/ablated_loss": self.ablated_loss,
            "replacement/fraction_recovered": self.fraction_recovered,
            "replacement/n_tokens": float(self.n_tokens),
            "replacement/n_sequences": float(self.n_sequences),
        }
        for i, v in enumerate(self.per_layer_fvu):
            d[f"replacement/fvu/layer{i}"] = float(v)
        for i, v in enumerate(self.per_layer_l0):
            d[f"replacement/l0/layer{i}"] = float(v)
        return d

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"clean={self.clean_loss:.4f}  replaced={self.replaced_loss:.4f}  "
            f"ablated={self.ablated_loss:.4f}  recovered={self.fraction_recovered:.1%}  "
            f"FVU={[round(v, 4) for v in self.per_layer_fvu]}"
        )


class ReplacementModel:
    """Frozen model + CLT, able to run with MLP outputs substituted."""

    def __init__(
        self,
        model: HookedFoundationModel,
        clt: CrossLayerTranscoder,
        mask_prob: float = 0.15,
        seed: int = 0,
    ) -> None:
        if clt.n_layers != model.n_layers:
            raise ValueError(
                f"CLT has {clt.n_layers} layers but the model exposes {model.n_layers}"
            )
        if clt.d_model != model.d_model:
            raise ValueError(f"d_model mismatch: CLT {clt.d_model} vs model {model.d_model}")
        self.model = model
        self.clt = clt.eval()
        self.mask_prob = float(mask_prob)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))

    # ---- masking ----------------------------------------------------------------
    def mask_inputs(self, model_kwargs: dict[str, Any]) -> tuple[dict[str, Any], torch.Tensor]:
        """Replace a fraction of real tokens with [MASK]; return (kwargs, labels).

        Labels are ``-100`` everywhere except the masked positions.
        """
        ids = model_kwargs["input_ids"]
        mask_id = self.model.mask_token_id
        if mask_id is None:
            raise RuntimeError(f"{self.model.hf_id} has no mask token; cannot run an MLM eval")
        valid = self.model.token_mask(model_kwargs, keep_special_tokens=False)
        probs = torch.rand(ids.shape, generator=self.generator).to(ids.device)
        selected = valid & (probs < self.mask_prob)
        if not bool(selected.any()):
            # guarantee at least one supervised position per batch
            flat = valid.reshape(-1).nonzero(as_tuple=False)
            if flat.numel() == 0:
                raise RuntimeError("no maskable tokens in this batch")
            selected = torch.zeros_like(valid).reshape(-1)
            selected[flat[0, 0]] = True
            selected = selected.reshape(valid.shape)
        labels = torch.full_like(ids, -100)
        labels[selected] = ids[selected]
        masked_ids = ids.clone()
        masked_ids[selected] = mask_id
        new_kwargs = dict(model_kwargs)
        new_kwargs["input_ids"] = masked_ids
        return new_kwargs, labels

    # ---- passes -----------------------------------------------------------------
    @torch.no_grad()
    def _loss_with_substitution(
        self,
        model_kwargs: dict[str, Any],
        labels: torch.Tensor,
        substitute: dict[int, torch.Tensor] | None,
    ) -> float:
        store_in: dict[int, torch.Tensor] = {}
        store_out: dict[int, torch.Tensor] = {}
        with self.model._capture(store_in, store_out, substitute=substitute):
            logits = self.model.mlm_logits(**model_kwargs)
        return float(
            Fn.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
        )

    @torch.no_grad()
    def run_batch(self, smiles: Sequence[str]) -> ReplacementResult:
        model, clt = self.model, self.clt
        kwargs = model.tokenize(smiles)
        kwargs, labels = self.mask_inputs(kwargs)

        # ---- 1. clean pass, capturing ground-truth MLP IO ------------------------
        store_in: dict[int, torch.Tensor] = {}
        store_out: dict[int, torch.Tensor] = {}
        with model._capture(store_in, store_out):
            logits = model.mlm_logits(**kwargs)
        clean = float(
            Fn.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
        )
        layers = model.active_layers
        x = torch.stack([store_in[i] for i in layers], dim=0)  # [L, B, T, d]
        y = torch.stack([store_out[i] for i in layers], dim=0)
        L, B, T, d = x.shape

        # ---- 2. transcoder prediction from clean MLP inputs ----------------------
        clt_device = next(clt.parameters()).device
        xf = x.reshape(L, B * T, d).to(device=clt_device, dtype=torch.float32)
        if getattr(clt, "n_inject", 0):
            from ..data.features import token_feature_grid

            grid = token_feature_grid(
                smiles, clt.inject_features, model.token_mask(kwargs).cpu()
            )
            u = grid.reshape(B * T, clt.n_inject).to(clt_device, torch.float32)
        else:
            u = None
        out = clt(xf, inject=u) if u is not None else clt(xf)
        yhat = out.yhat.reshape(L, B, T, d).to(device=x.device, dtype=x.dtype)

        # ---- 3. replacement + ablation passes ------------------------------------
        sub = {layer: yhat[j] for j, layer in enumerate(layers)}
        replaced = self._loss_with_substitution(kwargs, labels, sub)
        zero = {layer: torch.zeros_like(y[j]) for j, layer in enumerate(layers)}
        ablated = self._loss_with_substitution(kwargs, labels, zero)

        # ---- 4. metrics on real tokens only --------------------------------------
        keep = model.token_mask(kwargs).reshape(-1)
        yf = y.reshape(L, B * T, d).to(torch.float32)[:, keep]
        yhf = yhat.reshape(L, B * T, d).to(torch.float32)[:, keep]
        per_layer_fvu = fvu(yhf, yf).tolist()
        per_layer_l0 = l0(out.acts.reshape(L, B * T, -1)[:, keep.to(clt_device)]).tolist()

        return ReplacementResult(
            clean_loss=clean,
            replaced_loss=replaced,
            ablated_loss=ablated,
            fraction_recovered=loss_recovered(clean, replaced, ablated),
            per_layer_fvu=[float(v) for v in per_layer_fvu],
            per_layer_l0=[float(v) for v in per_layer_l0],
            n_tokens=int(keep.sum()),
            n_sequences=len(smiles),
        )


@torch.no_grad()
def evaluate_replacement(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Iterable[str],
    batch_size: int = 16,
    max_sequences: int | None = None,
    mask_prob: float = 0.15,
    seed: int = 0,
) -> ReplacementResult:
    """Average :class:`ReplacementResult` over many batches (token-weighted)."""
    from ..data.smiles import batched

    rm = ReplacementModel(model, clt, mask_prob=mask_prob, seed=seed)
    acc: list[ReplacementResult] = []
    seen = 0
    for chunk in batched(iter(smiles), batch_size):
        if max_sequences is not None and seen >= max_sequences:
            break
        acc.append(rm.run_batch(chunk))
        seen += len(chunk)
    if not acc:
        raise ValueError("no SMILES given to evaluate_replacement")

    total_tokens = sum(r.n_tokens for r in acc) or 1

    def wavg(get) -> float:  # noqa: ANN001
        return sum(get(r) * r.n_tokens for r in acc) / total_tokens

    n_layers = len(acc[0].per_layer_fvu)
    clean = wavg(lambda r: r.clean_loss)
    replaced = wavg(lambda r: r.replaced_loss)
    ablated = wavg(lambda r: r.ablated_loss)
    return ReplacementResult(
        clean_loss=clean,
        replaced_loss=replaced,
        ablated_loss=ablated,
        fraction_recovered=loss_recovered(clean, replaced, ablated),
        per_layer_fvu=[wavg(lambda r, i=i: r.per_layer_fvu[i]) for i in range(n_layers)],
        per_layer_l0=[wavg(lambda r, i=i: r.per_layer_l0[i]) for i in range(n_layers)],
        n_tokens=total_tokens,
        n_sequences=sum(r.n_sequences for r in acc),
    )
