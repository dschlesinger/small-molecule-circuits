"""molcircuits -- cross-layer transcoders for small-molecule foundation models.

A reimplementation of the CLT training methodology of *Protein Circuit Tracing
via Cross-layer Transcoders* (ProtoMech, arXiv 2602.12026), retargeted from
protein language models to SMILES models such as ChemBERTa and MoLFormer-XL.

Quick start::

    from molcircuits import load_config, build_everything
    cfg = load_config("configs/chemberta_clt.yaml")
    build_everything(cfg).train()

Submodules are imported lazily so that ``import molcircuits`` stays cheap and
does not require torch to be present for, e.g., config manipulation.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

from .config import (  # noqa: F401  (cheap, dependency-free)
    CLTConfig,
    Config,
    DataConfig,
    EvalConfig,
    ModelConfig,
    TrainConfig,
    load_config,
    save_config,
)

_LAZY_ATTRS = {
    "CrossLayerTranscoder": ("molcircuits.transcoder.clt", "CrossLayerTranscoder"),
    "clt_loss": ("molcircuits.transcoder.losses", "clt_loss"),
    "HookedFoundationModel": ("molcircuits.models.base", "HookedFoundationModel"),
    "build_model": ("molcircuits.models.registry", "build_model"),
    "ActivationBuffer": ("molcircuits.data.activations", "ActivationBuffer"),
    "SmilesStream": ("molcircuits.data.smiles", "SmilesStream"),
    "Trainer": ("molcircuits.train.trainer", "Trainer"),
    "build_everything": ("molcircuits.train.trainer", "build_everything"),
    "load_clt_from_checkpoint": ("molcircuits.train.trainer", "load_clt_from_checkpoint"),
    "evaluate_replacement": ("molcircuits.eval.replacement", "evaluate_replacement"),
}

__all__ = [
    "__version__",
    "Config",
    "ModelConfig",
    "DataConfig",
    "CLTConfig",
    "TrainConfig",
    "EvalConfig",
    "load_config",
    "save_config",
    *_LAZY_ATTRS,
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTRS:
        mod_path, attr = _LAZY_ATTRS[name]
        return getattr(importlib.import_module(mod_path), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
