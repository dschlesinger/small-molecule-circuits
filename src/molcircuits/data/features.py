"""Per-molecule scalar features injected into the transcoder's decode path.

Motivation
----------
A large share of a SMILES transcoder's latents appear to encode *how long the
string is* -- position/length bookkeeping that the frozen model must carry but
that is chemically uninteresting. Those latents are paid for out of the TopK
budget (``k`` per token per layer), so every latent spent on length is a latent
not spent on chemistry.

Injection gives the transcoder that information for free. Each selected feature
becomes one always-on "latent" whose activation is a fixed function of the
molecule (not learned, not gated by TopK), with its own learned decoder vector
into every layer's MLP output:

    yhat_l = sum_{l' <= l} W_dec^{l'->l} a_{l'} + W_inj^l u + b_dec^l

where ``u`` is the feature vector for the token's molecule. If the hypothesis is
right, the length-coding latents become redundant and the learned budget moves
to chemistry; if it is wrong, the injected channels are simply ignored
(``W_inj`` goes to zero) and nothing is lost.

Features are per *molecule*, broadcast to every token of that molecule, and are
scaled to roughly unit size so the decoder does not have to learn across orders
of magnitude.

Registry
--------
``len``        number of tokens in the tokenized molecule, / 32
``log_len``    ``log(1 + n_tokens)`` / 4
``inv_len``    ``1 / n_tokens``, * 32 -- the shape a per-token mean takes
``mw``         RDKit molecular weight, / 300
``log_mw``     ``log(1 + MW)`` / 6
``n_chars``    SMILES string length, / 48
``heavy``      heavy-atom count, / 24
``logp``       RDKit Crippen cLogP, / 4
``tpsa``       RDKit topological polar surface area, / 80
``rings``      ring count, / 4

``mw``/``log_mw``/``heavy``/``logp``/``tpsa``/``rings`` need RDKit. When RDKit
is missing or the SMILES does not parse, they fall back to a crude estimate from
the string length (documented per feature) rather than failing a training run.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import torch

__all__ = [
    "FEATURE_NAMES",
    "DEFAULT_INJECT",
    "resolve_feature_names",
    "molecule_features",
    "token_features",
    "token_feature_grid",
]

try:  # pragma: no cover - environment dependent
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

    _RDKIT = True
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    _RDKIT = False


DEFAULT_INJECT = ["mw", "len", "log_len", "inv_len"]

# A SMILES character is worth roughly this many daltons on average over
# drug-like space; used only as the no-RDKit fallback for mass-like features.
_DA_PER_CHAR = 7.0


def _mw(smiles: str, mol) -> float:  # noqa: ANN001
    if mol is not None:
        return float(Descriptors.MolWt(mol))
    return _DA_PER_CHAR * len(smiles)


def _heavy(smiles: str, mol) -> float:  # noqa: ANN001
    if mol is not None:
        return float(mol.GetNumHeavyAtoms())
    return 0.55 * len(smiles)


_MOL_FEATURES: dict[str, tuple[Callable[[str, object], float], float]] = {
    # name: (raw value from (smiles, mol_or_None), scale divisor)
    "mw": (_mw, 300.0),
    "log_mw": (lambda s, m: math.log1p(_mw(s, m)), 6.0),
    "n_chars": (lambda s, m: float(len(s)), 48.0),
    "heavy": (_heavy, 24.0),
    "logp": (
        lambda s, m: float(Crippen.MolLogP(m)) if m is not None else 0.0,
        4.0,
    ),
    "tpsa": (
        lambda s, m: float(rdMolDescriptors.CalcTPSA(m)) if m is not None else 0.0,
        80.0,
    ),
    "rings": (
        lambda s, m: float(rdMolDescriptors.CalcNumRings(m)) if m is not None else 0.0,
        4.0,
    ),
}

# Features computed from the token count instead of the molecule.
_LEN_FEATURES: dict[str, tuple[Callable[[float], float], float]] = {
    "len": (lambda n: n, 32.0),
    "log_len": (lambda n: math.log1p(n), 4.0),
    # 1/length is what a quantity averaged over the molecule is scaled by, so
    # it is the natural companion to len rather than a redundant copy of it.
    "inv_len": (lambda n: 1.0 / max(n, 1.0), 1.0 / 32.0),
}

FEATURE_NAMES = sorted(set(_MOL_FEATURES) | set(_LEN_FEATURES))


def resolve_feature_names(names: Sequence[str] | None) -> list[str]:
    """Validate and normalise a feature list. ``None``/``["none"]`` -> ``[]``."""
    if names is None:
        return []
    out = [str(n).strip().lower() for n in names if str(n).strip()]
    if out in ([], ["none"], ["off"]):
        return []
    bad = [n for n in out if n not in FEATURE_NAMES]
    if bad:
        raise ValueError(
            f"unknown inject feature(s) {bad}; available: {', '.join(FEATURE_NAMES)}"
        )
    seen: list[str] = []
    for n in out:  # keep order, drop duplicates
        if n not in seen:
            seen.append(n)
    return seen


def molecule_features(
    smiles: Sequence[str],
    names: Sequence[str],
    n_tokens: Sequence[int] | torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Scaled feature matrix ``[B, n_feat]`` for a batch of molecules.

    ``n_tokens[i]`` is the number of real (non-pad) tokens molecule ``i``
    occupies; it is required when any length feature is requested.
    """
    names = list(names)
    if not names:
        return torch.zeros(len(smiles), 0, dtype=dtype)
    need_len = any(n in _LEN_FEATURES for n in names)
    if need_len and n_tokens is None:
        raise ValueError("length features requested but n_tokens was not given")
    if n_tokens is not None and len(n_tokens) != len(smiles):
        raise ValueError(
            f"n_tokens has {len(n_tokens)} entries for {len(smiles)} molecules"
        )
    need_mol = any(n in _MOL_FEATURES for n in names)

    rows = []
    for i, s in enumerate(smiles):
        mol = None
        if need_mol and _RDKIT:
            try:
                mol = Chem.MolFromSmiles(s)
            except Exception:  # pragma: no cover - RDKit parse crash
                mol = None
        vals = []
        for name in names:
            if name in _LEN_FEATURES:
                fn, scale = _LEN_FEATURES[name]
                vals.append(fn(float(n_tokens[i])) / scale)
            else:
                fn, scale = _MOL_FEATURES[name]
                vals.append(fn(s, mol) / scale)
        rows.append(vals)
    return torch.tensor(rows, dtype=dtype)


def token_features(
    smiles: Sequence[str],
    names: Sequence[str],
    mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-token feature matrix for the *kept* tokens -> ``[N, n_feat]``.

    ``mask`` is the ``[B, T]`` boolean token mask; each molecule's feature row is
    repeated across its kept tokens, in the same flattened order that
    :meth:`molcircuits.models.base.MLPIO.flat_tokens` produces.
    """
    names = list(names)
    counts = mask.sum(dim=1).tolist()
    if not names:
        return torch.zeros(int(sum(counts)), 0, dtype=dtype)
    feats = molecule_features(smiles, names, n_tokens=counts, dtype=dtype)
    reps = torch.tensor([int(c) for c in counts], dtype=torch.long)
    return feats.repeat_interleave(reps, dim=0)


def token_feature_grid(
    smiles: Sequence[str],
    names: Sequence[str],
    mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-position feature matrix on the full padded grid -> ``[B, T, n_feat]``.

    Lengths still come from ``mask`` (pads never count towards a molecule's
    token length), but the row is broadcast to every position including pads,
    so this lines up with an un-masked ``[B, T, d]`` reshape. Use
    :func:`token_features` when pads have already been dropped.
    """
    names = list(names)
    B, T = mask.shape
    if not names:
        return torch.zeros(B, T, 0, dtype=dtype)
    counts = mask.sum(dim=1).tolist()
    feats = molecule_features(smiles, names, n_tokens=counts, dtype=dtype)
    return feats.unsqueeze(1).expand(B, T, len(names)).contiguous()
