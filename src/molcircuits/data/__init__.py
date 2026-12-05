"""SMILES sources and the token-level activation buffer."""

from __future__ import annotations

from .activations import ActivationBatch, ActivationBuffer, ShardedActivationSource
from .smiles import (
    RDKIT_AVAILABLE,
    SmilesStream,
    batched,
    build_smiles_stream,
    canonical_smiles,
    randomize_smiles,
    read_smiles_list,
    write_smiles_list,
)

__all__ = [
    "ActivationBatch",
    "ActivationBuffer",
    "ShardedActivationSource",
    "SmilesStream",
    "build_smiles_stream",
    "batched",
    "canonical_smiles",
    "randomize_smiles",
    "read_smiles_list",
    "write_smiles_list",
    "RDKIT_AVAILABLE",
]
