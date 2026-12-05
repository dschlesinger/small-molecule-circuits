"""Automatic latent labelling: what chemistry does each CLT latent fire on?

For every latent we collect its top-N maximally activating molecules, then test
each RDKit SMARTS functional group for enrichment in that set against the
background frequency, using a one-sided Fisher exact test (hypergeometric tail,
computed exactly with :func:`math.comb` -- no SciPy dependency).

Also here: the **canonical-SMILES invariance check**. A latent that tracks real
chemistry should fire on the same *atoms* whether the molecule is written
canonically or in a randomized atom order. Latents whose pooled activation
changes a lot under re-writing are tracking tokenization artefacts, not
structure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import torch

from ..data.smiles import RDKIT_AVAILABLE, batched, canonical_smiles, randomize_smiles
from ..models.base import HookedFoundationModel
from ..transcoder.clt import CrossLayerTranscoder

__all__ = [
    "FUNCTIONAL_GROUPS",
    "functional_group_labels",
    "murcko_scaffold",
    "fisher_exact_greater",
    "LatentLabel",
    "top_activating_molecules",
    "label_latents",
    "canonical_invariance",
]

if RDKIT_AVAILABLE:  # pragma: no cover - environment dependent
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
else:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    MurckoScaffold = None  # type: ignore[assignment]


#: SMARTS patterns for common functional groups / substructures.
FUNCTIONAL_GROUPS: dict[str, str] = {
    "alcohol": "[CX4;!$(C([OX2H])[O,S,#7,#15])][OX2H]",
    "phenol": "[OX2H][c]",
    "ether": "[OD2]([#6])[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "ester": "[CX3](=O)[OX2H0][#6]",
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "primary_amine": "[NX3;H2;!$(NC=O)][#6]",
    "secondary_amine": "[NX3;H1;!$(NC=O)]([#6])[#6]",
    "tertiary_amine": "[NX3;H0;!$(NC=O)]([#6])([#6])[#6]",
    "aromatic_amine": "[NX3][c]",
    "nitrile": "[NX1]#[CX2]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])([NX3])",
    "sulfone": "[SX4](=[OX1])(=[OX1])([#6])[#6]",
    "thiol": "[SX2H]",
    "thioether": "[SX2]([#6])[#6]",
    "halide_F": "[F]",
    "halide_Cl": "[Cl]",
    "halide_Br": "[Br]",
    "halide_I": "[I]",
    "trifluoromethyl": "[CX4](F)(F)F",
    "benzene": "c1ccccc1",
    "pyridine": "n1ccccc1",
    "pyrrole": "[nH]1cccc1",
    "imidazole": "c1cnc[nH]1",
    "furan": "o1cccc1",
    "thiophene": "s1cccc1",
    "piperidine": "C1CCNCC1",
    "piperazine": "C1CNCCN1",
    "morpholine": "C1COCCN1",
    "aromatic_ring": "a1aaaaa1",
    "aliphatic_ring": "[R;!a]",
    "phosphate": "[PX4](=O)([OX2])([OX2])[OX2]",
    "guanidine": "[NX3][CX3](=[NX2])[NX3]",
    "urea": "[NX3][CX3](=[OX1])[NX3]",
    "alkene": "[CX3]=[CX3]",
    "alkyne": "[CX2]#[CX2]",
    "quaternary_carbon": "[CX4]([#6])([#6])([#6])[#6]",
}

_COMPILED: dict[str, Any] = {}


def _patterns() -> dict[str, Any]:
    if not RDKIT_AVAILABLE:
        return {}
    if not _COMPILED:
        for name, smarts in FUNCTIONAL_GROUPS.items():
            patt = Chem.MolFromSmarts(smarts)
            if patt is not None:
                _COMPILED[name] = patt
    return _COMPILED


def functional_group_labels(smiles: str) -> dict[str, bool]:
    """Which functional groups does this molecule contain?"""
    if not RDKIT_AVAILABLE:
        return {}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {name: mol.HasSubstructMatch(p) for name, p in _patterns().items()}


def murcko_scaffold(smiles: str) -> str | None:
    """Bemis--Murcko scaffold as canonical SMILES, or ``None``."""
    if not RDKIT_AVAILABLE:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:  # pragma: no cover - RDKit edge cases
        return None


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p-value for enrichment, table ``[[a, b], [c, d]]``.

    ``a`` = hits inside the top set, ``b`` = non-hits inside,
    ``c`` = hits outside, ``d`` = non-hits outside.
    Returns P(X >= a) under the hypergeometric null.
    """
    n1, n2 = a + b, c + d
    k = a + c
    total = n1 + n2
    if n1 == 0 or n2 == 0 or k == 0 or k == total:
        return 1.0
    denom = math.comb(total, k)
    lo = max(0, k - n2)
    hi = min(n1, k)
    p = 0.0
    for x in range(a, hi + 1):
        if x < lo:
            continue
        p += math.comb(n1, x) * math.comb(n2, k - x) / denom
    return float(min(max(p, 0.0), 1.0))


# --------------------------------------------------------------------------------------
# labelling
# --------------------------------------------------------------------------------------
@dataclass
class LatentLabel:
    layer: int
    latent: int
    max_activation: float
    n_active_molecules: int
    top_smiles: list[str] = field(default_factory=list)
    enrichments: list[dict[str, Any]] = field(default_factory=list)

    @property
    def best_label(self) -> str | None:
        return self.enrichments[0]["group"] if self.enrichments else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "latent": self.latent,
            "max_activation": self.max_activation,
            "n_active_molecules": self.n_active_molecules,
            "label": self.best_label,
            "top_smiles": self.top_smiles,
            "enrichments": self.enrichments,
        }


@torch.no_grad()
def molecule_latent_activations(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    batch_size: int = 32,
    pooling: str = "max",
) -> torch.Tensor:
    """Per-molecule latent activations -> ``[n_molecules, L, F]`` (CPU float32)."""
    rows = []
    for chunk in batched(iter(smiles), batch_size):
        io = model.mlp_io(chunk, keep_special_tokens=False)
        L, B, T, d = io.inputs.shape
        dev = next(clt.parameters()).device
        acts, _ = clt.encode(io.inputs.reshape(L, B * T, d).to(dev, torch.float32))
        acts = acts.reshape(L, B, T, -1)
        m = io.mask.to(acts.device).unsqueeze(0).unsqueeze(-1)
        if pooling == "max":
            pooled = acts.masked_fill(m == 0, 0.0).max(dim=2).values  # [L, B, F]
        else:
            pooled = (acts * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)
        rows.append(pooled.permute(1, 0, 2).cpu().float())
    if not rows:
        raise ValueError("no molecules given")
    return torch.cat(rows, dim=0)


def top_activating_molecules(
    activations: torch.Tensor, smiles: Sequence[str], layer: int, latent: int, top_n: int = 32
) -> tuple[list[str], float, int]:
    """``([smiles], max_activation, n_active)`` for one latent."""
    col = activations[:, layer, latent]
    n_active = int((col > 0).sum())
    k = min(top_n, col.numel())
    idx = col.topk(k).indices.tolist()
    idx = [i for i in idx if col[i] > 0]
    return [smiles[i] for i in idx], float(col.max()) if col.numel() else 0.0, n_active


def label_latents(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    layers: Iterable[int] | None = None,
    latents: Iterable[int] | None = None,
    top_n: int = 32,
    min_enrichment: float = 2.0,
    max_pvalue: float = 1e-3,
    batch_size: int = 32,
    activations: torch.Tensor | None = None,
) -> list[LatentLabel]:
    """Label latents by functional-group enrichment among top-activating molecules.

    Returns one :class:`LatentLabel` per (layer, latent) that has at least one
    group passing both ``min_enrichment`` and ``max_pvalue``, sorted by the
    strength of the best enrichment.
    """
    if not RDKIT_AVAILABLE:
        raise RuntimeError("latent labelling needs RDKit (pip install rdkit)")

    acts = (
        activations
        if activations is not None
        else molecule_latent_activations(model, clt, smiles, batch_size=batch_size)
    )
    n_mol = acts.shape[0]

    # Background presence per group, computed once.
    group_names = list(_patterns())
    presence = torch.zeros(n_mol, len(group_names), dtype=torch.bool)
    for i, s in enumerate(smiles[:n_mol]):
        labels = functional_group_labels(s)
        for j, g in enumerate(group_names):
            presence[i, j] = bool(labels.get(g, False))
    background = presence.sum(dim=0)

    layer_ids = list(layers) if layers is not None else list(range(acts.shape[1]))
    latent_ids = list(latents) if latents is not None else list(range(acts.shape[2]))

    out: list[LatentLabel] = []
    for layer in layer_ids:
        for latent in latent_ids:
            top, max_act, n_active = top_activating_molecules(
                acts, smiles, layer, latent, top_n=top_n
            )
            if len(top) < 2:
                continue
            col = acts[:, layer, latent]
            top_idx = col.topk(min(top_n, col.numel())).indices
            top_idx = torch.tensor([int(i) for i in top_idx.tolist() if col[i] > 0])
            n_top = int(top_idx.numel())
            if n_top < 2:
                continue
            hits = presence[top_idx].sum(dim=0)

            enrich: list[dict[str, Any]] = []
            for j, g in enumerate(group_names):
                a = int(hits[j])
                if a == 0:
                    continue
                total_hits = int(background[j])
                freq_top = a / n_top
                freq_bg = total_hits / n_mol
                if freq_bg <= 0:
                    continue
                ratio = freq_top / freq_bg
                if ratio < min_enrichment:
                    continue
                p = fisher_exact_greater(
                    a, n_top - a, total_hits - a, (n_mol - n_top) - (total_hits - a)
                )
                if p > max_pvalue:
                    continue
                enrich.append(
                    {
                        "group": g,
                        "enrichment": float(ratio),
                        "p_value": float(p),
                        "freq_top": float(freq_top),
                        "freq_background": float(freq_bg),
                        "n_hits": a,
                    }
                )
            if not enrich:
                continue
            enrich.sort(key=lambda e: (e["p_value"], -e["enrichment"]))
            out.append(
                LatentLabel(
                    layer=layer,
                    latent=latent,
                    max_activation=max_act,
                    n_active_molecules=n_active,
                    top_smiles=top,
                    enrichments=enrich,
                )
            )
    out.sort(key=lambda lab: (lab.enrichments[0]["p_value"], -lab.enrichments[0]["enrichment"]))
    return out


# --------------------------------------------------------------------------------------
# invariance
# --------------------------------------------------------------------------------------
@torch.no_grad()
def canonical_invariance(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    n_randomizations: int = 4,
    batch_size: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """How stable are latent activations under re-writing the same molecule?

    For each molecule we pool latent activations over tokens for the canonical
    SMILES and for ``n_randomizations`` randomized SMILES, then report the mean
    cosine similarity (per layer and overall) and the Jaccard overlap of the
    active latent sets. Values near 1 mean the latent fires on the molecule, not
    on the string.
    """
    import random as _random

    if not RDKIT_AVAILABLE:
        raise RuntimeError("the invariance check needs RDKit (pip install rdkit)")
    rng = _random.Random(seed)

    canon = [canonical_smiles(s) for s in smiles]
    pairs = [(c, s) for c, s in zip(canon, smiles) if c]
    if not pairs:
        raise ValueError("no parseable molecules")
    canon = [c for c, _ in pairs]

    base = molecule_latent_activations(model, clt, canon, batch_size=batch_size)
    cos_per_layer: list[torch.Tensor] = []
    jaccards: list[float] = []
    for _ in range(max(1, n_randomizations)):
        rand = [randomize_smiles(c, rng) for c in canon]
        other = molecule_latent_activations(model, clt, rand, batch_size=batch_size)
        num = (base * other).sum(dim=-1)
        den = base.norm(dim=-1) * other.norm(dim=-1) + 1e-8
        cos_per_layer.append((num / den).mean(dim=0))  # [L]
        a, b = base > 0, other > 0
        inter = (a & b).sum(dim=-1).float()
        union = (a | b).sum(dim=-1).float().clamp_min(1.0)
        jaccards.append(float((inter / union).mean()))

    cos = torch.stack(cos_per_layer).mean(dim=0)
    return {
        "n_molecules": len(canon),
        "n_randomizations": int(max(1, n_randomizations)),
        "cosine_mean": float(cos.mean()),
        "cosine_per_layer": [float(v) for v in cos.tolist()],
        "jaccard_mean": float(sum(jaccards) / len(jaccards)),
    }
