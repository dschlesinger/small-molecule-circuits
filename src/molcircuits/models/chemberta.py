"""ChemBERTa (RoBERTa-style SMILES MLM) wrapper.

Default model: ``DeepChem/ChemBERTa-77M-MLM`` -- 3 layers, d_model 768, SMILES BPE.

Where the MLP sublayer lives in HF RoBERTa
------------------------------------------
``RobertaLayer.feed_forward_chunk`` is::

    intermediate_output = self.intermediate(attention_output)        # dense + GELU
    layer_output        = self.output(intermediate_output, attention_output)

and ``RobertaOutput.forward`` is::

    hidden = self.dense(hidden)          # <-- MLP OUTPUT (pre-residual, pre-LN)
    hidden = self.dropout(hidden)
    hidden = self.LayerNorm(hidden + input_tensor)

so:

* **MLP input**  = the first positional argument of ``layer[i].intermediate``,
  which is the output of the attention sublayer's LayerNorm.
* **MLP output** = the output of ``layer[i].output.dense``, i.e. *before* dropout,
  *before* the residual add and *before* the post-MLP LayerNorm.

``tests/test_hooks.py`` asserts both of those identities against a manual forward
pass, so a transformers refactor fails loudly instead of silently training on the
wrong tensors.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from .base import HookedFoundationModel, resolve_device, resolve_dtype


class BertStyleHookedModel(HookedFoundationModel):
    """Shared implementation for encoders laid out like HF BERT/RoBERTa/ESM.

    Any model whose layers are a ``nn.ModuleList`` where each element has an
    ``intermediate`` submodule and an ``output.dense`` submodule works here.
    """

    #: attribute names searched, in order, for the encoder backbone
    BACKBONE_ATTRS: tuple[str, ...] = ("roberta", "bert", "esm", "molformer", "model", "encoder")

    def __init__(
        self,
        hf_id: str = "DeepChem/ChemBERTa-77M-MLM",
        device: str = "auto",
        dtype: str = "float32",
        max_length: int = 256,
        revision: str | None = None,
        trust_remote_code: bool = False,
        cache_dir: str | None = None,
        layers: list[int] | None = None,
        hf_model: nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__(hf_id=hf_id, device=device, dtype=dtype)
        self.max_length = int(max_length)

        if hf_model is None or tokenizer is None:
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            kw: dict[str, Any] = {"trust_remote_code": trust_remote_code}
            if revision:
                kw["revision"] = revision
            if cache_dir:
                kw["cache_dir"] = cache_dir
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(hf_id, **kw)
            hf_model = hf_model or AutoModelForMaskedLM.from_pretrained(hf_id, **kw)

        self.tokenizer = tokenizer
        self.hf_model = hf_model
        self.hf_model.to(device=self.device_str, dtype=self.torch_dtype)
        self.freeze()

        # Wrapped in a plain list so nn.Module does not re-register the layers
        # (they already live under self.hf_model).
        self._layers_holder: list[nn.ModuleList] = [self._find_layers(self.hf_model)]
        self._cached_pairs: list[tuple[nn.Module, nn.Module]] | None = None
        self.set_layer_subset(layers)

    @property
    def layers(self) -> nn.ModuleList:
        """The underlying transformer layer list."""
        return self._layers_holder[0]

    # ---- structure discovery ----------------------------------------------------
    @classmethod
    def _find_layers(cls, model: nn.Module) -> nn.ModuleList:
        """Locate the ``nn.ModuleList`` of transformer layers."""
        # Fast path: the usual <backbone>.encoder.layer
        for attr in cls.BACKBONE_ATTRS:
            backbone = getattr(model, attr, None)
            if backbone is None:
                continue
            enc = getattr(backbone, "encoder", backbone)
            layers = getattr(enc, "layer", None) or getattr(enc, "layers", None)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                if cls._looks_like_layer(layers[0]):
                    return layers
        # Slow path: any ModuleList whose elements expose intermediate + output.dense
        for _, module in model.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 0:
                if cls._looks_like_layer(module[0]):
                    return module
        raise RuntimeError(
            "could not locate the transformer layer list; override _find_layers() "
            f"for {type(model).__name__}"
        )

    @staticmethod
    def _looks_like_layer(layer: nn.Module) -> bool:
        inter = getattr(layer, "intermediate", None)
        out = getattr(layer, "output", None)
        return inter is not None and out is not None and hasattr(out, "dense")

    def _layer_modules(self) -> list[tuple[nn.Module, nn.Module]]:
        if self._cached_pairs is None:
            pairs: list[tuple[nn.Module, nn.Module]] = []
            for layer in self.layers:
                if not self._looks_like_layer(layer):
                    raise RuntimeError(
                        f"layer {type(layer).__name__} has no .intermediate / .output.dense; "
                        "this model needs a custom _layer_modules()"
                    )
                pairs.append((layer.intermediate, layer.output.dense))
            self._cached_pairs = pairs
        return self._cached_pairs

    # ---- required surface -------------------------------------------------------
    @property
    def n_layers(self) -> int:
        return len(self.active_layers)

    @property
    def d_model(self) -> int:
        cfg = self.hf_model.config
        for attr in ("hidden_size", "d_model", "n_embd", "dim"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int):
                return v
        # last resort: read it off the first MLP output projection
        _, out_dense = self._layer_modules()[0]
        return int(out_dense.out_features)

    def tokenize(self, batch: Sequence[str], max_length: int | None = None) -> dict[str, Any]:
        enc = self.tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=int(max_length or self.max_length),
            return_tensors="pt",
        )
        return {k: v.to(self.device_str) for k, v in enc.items()}

    # ---- MLM head ---------------------------------------------------------------
    def mlm_logits(self, **model_kwargs: Any) -> torch.Tensor:
        out = self.hf_model(**model_kwargs)
        logits = getattr(out, "logits", None)
        if logits is None:
            raise NotImplementedError(f"{self.hf_id} has no MLM head")
        return logits


class ChemBERTaModel(BertStyleHookedModel):
    """``DeepChem/ChemBERTa-77M-MLM`` and siblings (``-10M-``, ``-MTR``, ChemBERTa-2)."""

    DEFAULT_HF_ID = "DeepChem/ChemBERTa-77M-MLM"
    BACKBONE_ATTRS = ("roberta", "bert", "model")

    def __init__(self, hf_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(hf_id=hf_id or self.DEFAULT_HF_ID, **kwargs)


class _ByteTokenizer:
    """Minimal byte-level tokenizer so tests never touch the network."""

    def __init__(self, vocab_size: int = 64, max_len: int = 64) -> None:
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.pad_token_id = 1
        self.bos_token_id = 0
        self.eos_token_id = 2
        self.cls_token_id = 0
        self.sep_token_id = 2
        self.mask_token_id = 3
        self.all_special_ids = [0, 1, 2, 3]
        self._offset = 4

    def _encode_one(self, s: str, max_length: int) -> list[int]:
        body = [
            self._offset + (b % (self.vocab_size - self._offset)) for b in s.encode("utf-8")
        ]
        body = body[: max(0, max_length - 2)]
        return [self.bos_token_id, *body, self.eos_token_id]

    def __call__(
        self,
        texts: Sequence[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        max_length = int(max_length or self.max_len)
        seqs = [self._encode_one(t, max_length) for t in texts]
        width = max(len(s) for s in seqs) if seqs else 2
        ids = torch.full((len(seqs), width), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": attn}


class TinyChemBERTaModel(BertStyleHookedModel):
    """Randomly-initialised tiny RoBERTa + byte tokenizer, for CPU smoke tests.

    Registered as ``tiny_chemberta``. It touches no network and no real weights,
    but satisfies the full :class:`HookedFoundationModel` contract, so
    ``configs/smoke_cpu.yaml`` exercises every code path in the training loop.
    """

    BACKBONE_ATTRS = ("roberta", "bert", "model")

    def __init__(
        self,
        hf_id: str = "tiny-chemberta",
        device: str = "cpu",
        dtype: str = "float32",
        max_length: int = 32,
        revision: str | None = None,  # ignored
        trust_remote_code: bool = False,  # ignored
        cache_dir: str | None = None,  # ignored
        layers: list[int] | None = None,
        n_layers: int = 2,
        d_model: int = 64,
        n_heads: int = 2,
        intermediate_size: int = 128,
        vocab_size: int = 64,
        max_position_embeddings: int = 128,
        seed: int = 0,
    ) -> None:
        from transformers import RobertaConfig, RobertaForMaskedLM

        torch.manual_seed(seed)
        hf_cfg = RobertaConfig(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            type_vocab_size=1,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )
        model = RobertaForMaskedLM(hf_cfg)
        model.eval()
        super().__init__(
            hf_id=hf_id,
            device=device,
            dtype=dtype,
            max_length=min(int(max_length), max_position_embeddings - 4),
            layers=layers,
            hf_model=model,
            tokenizer=_ByteTokenizer(vocab_size=vocab_size, max_len=max_position_embeddings),
        )


def build_tiny_chemberta(**kwargs: Any) -> TinyChemBERTaModel:
    """Convenience wrapper around :class:`TinyChemBERTaModel` for tests."""
    return TinyChemBERTaModel(**kwargs)


__all__ = [
    "BertStyleHookedModel",
    "ChemBERTaModel",
    "TinyChemBERTaModel",
    "build_tiny_chemberta",
    "resolve_device",
    "resolve_dtype",
]
