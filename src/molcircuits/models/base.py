"""Abstract interface every traced foundation model must implement.

A :class:`HookedFoundationModel` wraps a *frozen* transformer and exposes exactly
what a cross-layer transcoder needs: for every layer ``l``, the tensor that enters
the MLP sublayer and the tensor the MLP sublayer emits (pre-residual-add,
pre-LayerNorm), plus a padding mask.

To add a model: subclass this, implement the four abstract members, and register
the class in :mod:`molcircuits.models.registry`.
"""

from __future__ import annotations

import abc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn


@dataclass
class MLPIO:
    """Captured MLP input/output activations for a batch.

    Attributes
    ----------
    inputs : torch.Tensor
        ``[L, B, T, d]`` -- what enters each layer's MLP sublayer.
    outputs : torch.Tensor
        ``[L, B, T, d]`` -- what each layer's MLP sublayer emits, before the
        residual add and before the post-MLP LayerNorm.
    mask : torch.Tensor
        ``[B, T]`` boolean; True for real (non-pad) tokens.
    input_ids : torch.Tensor | None
        ``[B, T]`` token ids, kept for latent labelling / debugging.
    """

    inputs: torch.Tensor
    outputs: torch.Tensor
    mask: torch.Tensor
    input_ids: torch.Tensor | None = None

    @property
    def n_layers(self) -> int:
        return self.inputs.shape[0]

    @property
    def d_model(self) -> int:
        return self.inputs.shape[-1]

    def flat_tokens(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop pad tokens and flatten to ``([L, N, d], [L, N, d])``."""
        L, B, T, d = self.inputs.shape
        flat_mask = self.mask.reshape(-1)  # [B*T]
        x = self.inputs.reshape(L, B * T, d)[:, flat_mask, :]
        y = self.outputs.reshape(L, B * T, d)[:, flat_mask, :]
        return x, y

    def to(self, device: Any = None, dtype: Any = None) -> "MLPIO":
        return MLPIO(
            inputs=self.inputs.to(device=device, dtype=dtype),
            outputs=self.outputs.to(device=device, dtype=dtype),
            mask=self.mask.to(device=device) if device is not None else self.mask,
            input_ids=(
                self.input_ids.to(device=device)
                if (self.input_ids is not None and device is not None)
                else self.input_ids
            ),
        )


class HookedFoundationModel(abc.ABC, nn.Module):
    """Frozen transformer + MLP-sublayer hooks.

    Subclasses must define :attr:`n_layers`, :attr:`d_model`, :meth:`tokenize`,
    and :meth:`_layer_modules`. The generic hook plumbing in :meth:`mlp_io` then
    works for any architecture whose MLP sublayer is ``in_module -> ... -> out_module``.
    """

    def __init__(self, hf_id: str, device: str = "auto", dtype: str = "float32") -> None:
        super().__init__()
        self.hf_id = hf_id
        self.device_str = resolve_device(device)
        self.torch_dtype = resolve_dtype(dtype)
        self._layer_subset: list[int] | None = None

    # ---- required surface -------------------------------------------------------
    @property
    @abc.abstractmethod
    def n_layers(self) -> int:
        """Number of transformer layers whose MLPs are modelled."""

    @property
    @abc.abstractmethod
    def d_model(self) -> int:
        """Residual-stream width."""

    @abc.abstractmethod
    def tokenize(self, batch: Sequence[str], max_length: int | None = None) -> dict[str, Any]:
        """Tokenize raw strings into a dict of model kwargs on the right device."""

    @abc.abstractmethod
    def _layer_modules(self) -> list[tuple[nn.Module, nn.Module]]:
        """Return ``[(mlp_in_module, mlp_out_module), ...]`` in layer order.

        ``mlp_in_module`` is hooked with ``register_forward_pre_hook``; its first
        positional input is the MLP input. ``mlp_out_module`` is hooked with
        ``register_forward_hook``; its output is the MLP output (pre-residual,
        pre-LayerNorm).
        """

    # ---- optional surface -------------------------------------------------------
    @property
    def mask_token_id(self) -> int | None:
        tok = getattr(self, "tokenizer", None)
        return getattr(tok, "mask_token_id", None) if tok is not None else None

    @property
    def pad_token_id(self) -> int | None:
        tok = getattr(self, "tokenizer", None)
        return getattr(tok, "pad_token_id", None) if tok is not None else None

    def set_layer_subset(self, layers: list[int] | None) -> None:
        """Restrict modelling to a subset of layers (``None`` = all)."""
        if layers is not None:
            bad = [l for l in layers if not (0 <= l < self.total_layers)]
            if bad:
                raise ValueError(f"layer indices out of range: {bad}")
        self._layer_subset = list(layers) if layers is not None else None

    @property
    def total_layers(self) -> int:
        """Number of layers in the underlying model, ignoring any subset."""
        return len(self._layer_modules())

    @property
    def active_layers(self) -> list[int]:
        return (
            list(self._layer_subset)
            if self._layer_subset is not None
            else list(range(self.total_layers))
        )

    def mlm_logits(self, **model_kwargs: Any) -> torch.Tensor:
        """Masked-LM logits, used by the replacement-model eval. Optional."""
        raise NotImplementedError(f"{type(self).__name__} does not expose MLM logits")

    # ---- hook plumbing ----------------------------------------------------------
    @contextmanager
    def _capture(
        self,
        store_in: dict[int, torch.Tensor],
        store_out: dict[int, torch.Tensor],
        layers: Sequence[int] | None = None,
        substitute: dict[int, torch.Tensor] | None = None,
    ) -> Iterator[None]:
        """Attach capture (and optionally substitution) hooks for the duration."""
        mods = self._layer_modules()
        idxs = list(layers) if layers is not None else self.active_layers
        handles = []

        def make_pre(i: int):
            def pre_hook(module, args, kwargs=None):  # noqa: ANN001
                if args:
                    store_in[i] = args[0].detach()
                return None

            return pre_hook

        def make_post(i: int):
            def post_hook(module, args, output):  # noqa: ANN001
                store_out[i] = output.detach()
                if substitute is not None and i in substitute:
                    return substitute[i].to(dtype=output.dtype, device=output.device)
                return None

            return post_hook

        try:
            for i in idxs:
                in_mod, out_mod = mods[i]
                handles.append(in_mod.register_forward_pre_hook(make_pre(i)))
                handles.append(out_mod.register_forward_hook(make_post(i)))
            yield
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def mlp_io(
        self,
        batch: Sequence[str] | dict[str, Any],
        max_length: int | None = None,
        keep_special_tokens: bool = True,
    ) -> MLPIO:
        """Run the frozen model and return per-layer MLP inputs/outputs.

        Parameters
        ----------
        batch
            Either a list of SMILES/sequences, or a pre-tokenized kwargs dict.
        keep_special_tokens
            When False, CLS/SEP/BOS/EOS positions are masked out too.
        """
        model_kwargs = (
            self.tokenize(batch, max_length=max_length) if not isinstance(batch, dict) else batch
        )
        store_in: dict[int, torch.Tensor] = {}
        store_out: dict[int, torch.Tensor] = {}
        idxs = self.active_layers
        with self._capture(store_in, store_out, layers=idxs):
            self.forward_model(**model_kwargs)

        missing = [i for i in idxs if i not in store_in or i not in store_out]
        if missing:
            raise RuntimeError(
                f"MLP hooks did not fire for layers {missing}. The module paths in "
                f"{type(self).__name__}._layer_modules() are probably wrong for this "
                f"transformers version."
            )

        inputs = torch.stack([store_in[i] for i in idxs], dim=0)
        outputs = torch.stack([store_out[i] for i in idxs], dim=0)
        mask = self.token_mask(model_kwargs, keep_special_tokens=keep_special_tokens)
        return MLPIO(
            inputs=inputs,
            outputs=outputs,
            mask=mask,
            input_ids=model_kwargs.get("input_ids"),
        )

    def token_mask(
        self, model_kwargs: dict[str, Any], keep_special_tokens: bool = True
    ) -> torch.Tensor:
        """Boolean ``[B, T]`` mask: True where a token should be trained on."""
        attn = model_kwargs.get("attention_mask")
        ids = model_kwargs.get("input_ids")
        if attn is not None:
            mask = attn.bool()
        elif ids is not None:
            pad = self.pad_token_id
            mask = (
                torch.ones_like(ids, dtype=torch.bool) if pad is None else ids.ne(pad)
            )
        else:
            raise ValueError("cannot build a token mask without attention_mask or input_ids")
        if not keep_special_tokens and ids is not None:
            tok = getattr(self, "tokenizer", None)
            special = getattr(tok, "all_special_ids", []) if tok is not None else []
            for sid in special:
                if sid == self.pad_token_id:
                    continue
                mask = mask & ids.ne(sid)
        return mask

    def forward_model(self, **model_kwargs: Any) -> Any:
        """Run the wrapped HF model. Subclasses may override for odd signatures."""
        return self.hf_model(**model_kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - passthrough
        return self.forward_model(*args, **kwargs)

    # ---- misc -------------------------------------------------------------------
    def freeze(self) -> "HookedFoundationModel":
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        return self

    def describe(self) -> str:
        return (
            f"{type(self).__name__}(hf_id={self.hf_id!r}, n_layers={self.n_layers}, "
            f"d_model={self.d_model}, device={self.device_str}, dtype={self.torch_dtype})"
        )


# --------------------------------------------------------------------------------------
# small shared utilities
# --------------------------------------------------------------------------------------
_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
}


def resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).lower()
    if key in ("none", "null", ""):
        return torch.float32
    if key not in _DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}; choose from {sorted(_DTYPES)}")
    return _DTYPES[key]


def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
