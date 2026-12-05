"""MoLFormer-XL wrapper (``ibm/MoLFormer-XL-both-10pct``).

MoLFormer ships as *remote code* on the Hub, so ``trust_remote_code=True`` is
required (and is forced on here). Its encoder follows the BERT layout -- each
layer has ``.intermediate`` and ``.output.dense`` -- so the generic
:class:`~molcircuits.models.chemberta.BertStyleHookedModel` hooks apply
unchanged. The structural assumption is re-checked at construction time and
raises a clear error if the remote code changes.

MoLFormer uses linear (rotary) attention; that only affects the attention
sublayer, which the transcoder never touches.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from .chemberta import BertStyleHookedModel


class MoLFormerModel(BertStyleHookedModel):
    """MoLFormer-XL, hooked at the MLP sublayer."""

    DEFAULT_HF_ID = "ibm/MoLFormer-XL-both-10pct"
    BACKBONE_ATTRS = ("molformer", "model", "bert", "encoder")

    def __init__(
        self,
        hf_id: str | None = None,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> None:
        # MoLFormer cannot be loaded without its remote modelling code.
        super().__init__(
            hf_id=hf_id or self.DEFAULT_HF_ID,
            trust_remote_code=True if trust_remote_code is None else bool(trust_remote_code),
            **kwargs,
        )
        self._validate_structure()

    def _validate_structure(self) -> None:
        pairs = self._layer_modules()
        if not pairs:
            raise RuntimeError("MoLFormer: no transformer layers discovered")
        in_mod, out_mod = pairs[0]
        if not isinstance(out_mod, nn.Linear):
            raise RuntimeError(
                "MoLFormer: expected layer.output.dense to be nn.Linear, got "
                f"{type(out_mod).__name__}. The remote modelling code has changed; "
                "update MoLFormerModel._layer_modules()."
            )
        if out_mod.out_features != self.d_model:
            raise RuntimeError(
                f"MoLFormer: layer.output.dense emits {out_mod.out_features} dims but "
                f"d_model is {self.d_model}; the hooked module is not the MLP output "
                "projection."
            )
        del in_mod

    def tokenize(self, batch: Sequence[str], max_length: int | None = None) -> dict[str, Any]:
        enc = self.tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=int(max_length or self.max_length),
            return_tensors="pt",
        )
        # MoLFormer's tokenizer sometimes emits token_type_ids its forward rejects.
        allowed = {"input_ids", "attention_mask"}
        return {k: v.to(self.device_str) for k, v in enc.items() if k in allowed}

    def mlm_logits(self, **model_kwargs: Any) -> torch.Tensor:
        out = self.hf_model(**model_kwargs)
        logits = getattr(out, "logits", None)
        if logits is None:
            raise NotImplementedError(
                f"{self.hf_id} was loaded without an MLM head; load it with "
                "AutoModelForMaskedLM to run the replacement-model eval."
            )
        return logits


__all__ = ["MoLFormerModel"]
