"""Evaluations: replacement model, probes, and automatic latent labelling."""

from __future__ import annotations

from .latent_labels import (
    FUNCTIONAL_GROUPS,
    LatentLabel,
    canonical_invariance,
    functional_group_labels,
    label_latents,
    molecule_latent_activations,
    murcko_scaffold,
)
from .probes import (
    ProbeResult,
    build_task_labels,
    compare_latents_vs_hidden,
    extract_features,
    run_probe,
)
from .replacement import ReplacementModel, ReplacementResult, evaluate_replacement

__all__ = [
    "ReplacementModel",
    "ReplacementResult",
    "evaluate_replacement",
    "ProbeResult",
    "extract_features",
    "run_probe",
    "compare_latents_vs_hidden",
    "build_task_labels",
    "LatentLabel",
    "label_latents",
    "canonical_invariance",
    "molecule_latent_activations",
    "functional_group_labels",
    "murcko_scaffold",
    "FUNCTIONAL_GROUPS",
]
