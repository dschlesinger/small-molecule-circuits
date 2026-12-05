"""String -> model-class registry, so YAML configs can name a model.

Add a model in three lines::

    from molcircuits.models.registry import register

    @register("mymodel", default_hf_id="org/my-smiles-mlm")
    class MyModel(HookedFoundationModel):
        ...

Classes are imported lazily so that, e.g., MoLFormer's remote code is only
touched when someone actually asks for it.
"""

from __future__ import annotations

from typing import Any, Callable, Type

from ..config import ModelConfig
from .base import HookedFoundationModel

#: name -> (module path, class name, default hf id)
_LAZY: dict[str, tuple[str, str, str]] = {
    "chemberta": ("molcircuits.models.chemberta", "ChemBERTaModel", "DeepChem/ChemBERTa-77M-MLM"),
    "chemberta2": (
        "molcircuits.models.chemberta",
        "ChemBERTaModel",
        "DeepChem/ChemBERTa-77M-MTR",
    ),
    "roberta": ("molcircuits.models.chemberta", "ChemBERTaModel", "roberta-base"),
    # Randomly-initialised toy model for CPU smoke tests; no network access.
    "tiny_chemberta": (
        "molcircuits.models.chemberta",
        "TinyChemBERTaModel",
        "tiny-chemberta",
    ),
    "molformer": (
        "molcircuits.models.molformer",
        "MoLFormerModel",
        "ibm/MoLFormer-XL-both-10pct",
    ),
    "esm2": ("molcircuits.models.esm", "ESM2Model", "facebook/esm2_t6_8M_UR50D"),
    "esm2_650m": ("molcircuits.models.esm", "ESM2Model", "facebook/esm2_t33_650M_UR50D"),
}

#: name -> eagerly registered class (from @register)
_EAGER: dict[str, tuple[Type[HookedFoundationModel], str | None]] = {}


def register(
    name: str, default_hf_id: str | None = None
) -> Callable[[Type[HookedFoundationModel]], Type[HookedFoundationModel]]:
    """Class decorator registering a :class:`HookedFoundationModel` subclass."""

    def deco(cls: Type[HookedFoundationModel]) -> Type[HookedFoundationModel]:
        key = name.lower()
        if key in _EAGER or key in _LAZY:
            raise KeyError(f"model name {name!r} is already registered")
        _EAGER[key] = (cls, default_hf_id)
        return cls

    return deco


def available() -> list[str]:
    return sorted(set(_LAZY) | set(_EAGER))


def get_class(name: str) -> tuple[Type[HookedFoundationModel], str | None]:
    """Resolve a registry name to ``(class, default_hf_id)``."""
    key = name.lower()
    if key in _EAGER:
        return _EAGER[key]
    if key not in _LAZY:
        raise KeyError(f"unknown model {name!r}; available: {available()}")
    import importlib

    mod_path, cls_name, default_hf_id = _LAZY[key]
    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name), default_hf_id


def build_model(cfg: ModelConfig, **extra: Any) -> HookedFoundationModel:
    """Instantiate the model described by a :class:`ModelConfig`."""
    cls, default_hf_id = get_class(cfg.name)
    kwargs: dict[str, Any] = dict(
        hf_id=cfg.hf_id or default_hf_id,
        device=cfg.device,
        dtype=cfg.dtype,
        max_length=cfg.max_length,
        revision=cfg.revision,
        trust_remote_code=cfg.trust_remote_code,
        cache_dir=cfg.cache_dir,
        layers=cfg.layers,
    )
    kwargs.update(extra)
    model = cls(**kwargs)
    model.freeze()
    return model


__all__ = ["register", "available", "get_class", "build_model"]
