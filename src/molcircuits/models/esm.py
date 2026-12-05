"""ESM-2 wrapper, for reproducing the ProtoMech paper's protein numbers.

HF ``EsmLayer.feed_forward_chunk`` is pre-LayerNorm::

    attention_output_ln  = self.LayerNorm(attention_output)
    intermediate_output  = self.intermediate(attention_output_ln)   # dense + GELU
    layer_output         = self.output(intermediate_output, attention_output)

and ``EsmOutput.forward`` is ``dense -> dropout -> + input_tensor``. So the same
two hook points used for ChemBERTa are correct here too:

* MLP input  = first positional arg of ``layer[i].intermediate`` (post-LayerNorm).
* MLP output = output of ``layer[i].output.dense`` (pre-residual; ESM has no
  post-MLP LayerNorm).

Note on cost: a cross-layer transcoder over an L-layer model holds L(L+1)/2
decoder matrices. ESM2-t33 (L=33) at expansion 10 is ~3e9 decoder parameters --
use ``model.layers`` to trace a slice of layers, or a smaller expansion factor.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from .chemberta import BertStyleHookedModel


class ESM2Model(BertStyleHookedModel):
    """ESM-2 protein language model, hooked at the MLP sublayer."""

    DEFAULT_HF_ID = "facebook/esm2_t6_8M_UR50D"
    BACKBONE_ATTRS = ("esm", "model", "bert")

    def __init__(self, hf_id: str | None = None, max_length: int = 1022, **kwargs: Any) -> None:
        # The paper truncates proteins at 1022 residues (+ CLS/EOS = 1024).
        super().__init__(hf_id=hf_id or self.DEFAULT_HF_ID, max_length=max_length, **kwargs)

    def tokenize(self, batch: Sequence[str], max_length: int | None = None) -> dict[str, Any]:
        enc = self.tokenizer(
            [s.upper().replace(" ", "") for s in batch],
            padding=True,
            truncation=True,
            max_length=int(max_length or self.max_length),
            return_tensors="pt",
        )
        allowed = {"input_ids", "attention_mask"}
        return {k: v.to(self.device_str) for k, v in enc.items() if k in allowed}

    def mlm_logits(self, **model_kwargs: Any) -> torch.Tensor:
        out = self.hf_model(**model_kwargs)
        logits = getattr(out, "logits", None)
        if logits is None:
            raise NotImplementedError(f"{self.hf_id} has no MLM head")
        return logits


__all__ = ["ESM2Model"]
