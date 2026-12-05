"""Streaming SMILES sources.

Supported ``DataConfig.source`` values:

``"file"``
    A ``.txt``/``.smi`` file (one SMILES per line, optional whitespace-separated
    name column) or a ``.csv``/``.tsv`` with a SMILES column.
``"hf"``
    Any HuggingFace dataset, streamed by default (e.g. ``sagawa/ZINC-canonicalized``,
    ``katielink/moses``, ``scikit-fingerprints/MoleculeNet_*``). See
    scripts/download_smiles.py for verified names, columns and row counts.
``"inline"``
    A literal list in the YAML -- used by the CPU smoke config.

RDKit is optional: canonicalization, validity filtering and randomized-SMILES
augmentation are only applied when it imports successfully, and the module falls
back to passing strings through untouched otherwise.
"""

from __future__ import annotations

import csv
import io
import itertools
import os
import random
from typing import Any, Iterable, Iterator, Sequence

from ..config import DataConfig

__all__ = [
    "RDKIT_AVAILABLE",
    "canonical_smiles",
    "randomize_smiles",
    "SmilesStream",
    "build_smiles_stream",
    "batched",
]

try:  # pragma: no cover - environment dependent
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    RDKIT_AVAILABLE = False


# --------------------------------------------------------------------------------------
# RDKit helpers
# --------------------------------------------------------------------------------------
def canonical_smiles(smiles: str) -> str | None:
    """RDKit canonical SMILES, or ``None`` when the string does not parse."""
    if not RDKIT_AVAILABLE:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def randomize_smiles(smiles: str, rng: random.Random | None = None) -> str:
    """A random but valid SMILES writing of the same molecule (atom-order shuffle).

    Returns the input unchanged if RDKit is unavailable or the string fails to
    parse. Useful as augmentation and as the basis of the canonical-SMILES
    invariance check in :mod:`molcircuits.eval.latent_labels`.
    """
    if not RDKIT_AVAILABLE:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    rng = rng or random
    idx = list(range(mol.GetNumAtoms()))
    if not idx:
        return smiles
    rng.shuffle(idx)
    try:
        renum = Chem.RenumberAtoms(mol, idx)
        return Chem.MolToSmiles(renum, canonical=False)
    except Exception:  # pragma: no cover - RDKit edge cases
        return smiles


# --------------------------------------------------------------------------------------
# Raw readers
# --------------------------------------------------------------------------------------
def _iter_text_file(path: str, smiles_column: str = "smiles") -> Iterator[str]:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        with open(path, "r", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            cols = reader.fieldnames or []
            col = _pick_column(cols, smiles_column, path)
            for row in reader:
                value = (row.get(col) or "").strip()
                if value:
                    yield value
    else:
        with open(path, "r") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # ".smi" files are often "<SMILES>\t<name>"
                yield line.split()[0]


def _pick_column(cols: Sequence[str], wanted: str, where: str) -> str:
    lowered = {c.lower(): c for c in cols}
    for cand in (wanted, wanted.lower(), "smiles", "canonical_smiles", "SMILES", "smi"):
        if cand in cols:
            return cand
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise KeyError(f"no SMILES column in {where}; columns are {list(cols)}")


def _iter_hf(cfg: DataConfig) -> Iterator[str]:
    from datasets import load_dataset

    name = cfg.hf_name or cfg.path
    if not name:
        raise ValueError("data.source='hf' requires data.hf_name")
    ds = load_dataset(
        name,
        cfg.hf_config,
        split=cfg.hf_split,
        streaming=cfg.hf_streaming,
    )
    col = cfg.smiles_column
    for row in ds:
        if col not in row:
            col = _pick_column(list(row.keys()), cfg.smiles_column, name)
        value = row[col]
        if isinstance(value, str) and value.strip():
            yield value.strip()


def _raw_iter(cfg: DataConfig) -> Iterator[str]:
    src = cfg.source.lower()
    if src == "inline":
        if not cfg.inline_smiles:
            raise ValueError("data.source='inline' but data.inline_smiles is empty")
        yield from cfg.inline_smiles
    elif src == "file":
        if not cfg.path:
            raise ValueError("data.source='file' requires data.path")
        if not os.path.exists(cfg.path):
            raise FileNotFoundError(f"SMILES file not found: {cfg.path}")
        yield from _iter_text_file(cfg.path, cfg.smiles_column)
    elif src == "hf":
        yield from _iter_hf(cfg)
    else:
        raise ValueError(f"unknown data.source {cfg.source!r}; use file|hf|inline")


# --------------------------------------------------------------------------------------
# Stream
# --------------------------------------------------------------------------------------
class SmilesStream:
    """An (optionally endless, optionally shuffled) iterator of SMILES strings.

    The shuffle is a reservoir-style buffer, so it works on streaming HF datasets
    and on files far larger than memory.
    """

    def __init__(self, cfg: DataConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.n_yielded = 0
        self.n_rejected = 0

    # -- single pass over the raw source, with preprocessing ---------------------
    def _one_pass(self) -> Iterator[str]:
        cfg = self.cfg
        for smiles in _raw_iter(cfg):
            if cfg.max_smiles_chars and len(smiles) > cfg.max_smiles_chars:
                self.n_rejected += 1
                continue
            if cfg.canonicalize or (cfg.drop_invalid and RDKIT_AVAILABLE):
                canon = canonical_smiles(smiles)
                if canon is None:
                    self.n_rejected += 1
                    continue
                if cfg.canonicalize:
                    smiles = canon
            if cfg.randomize and self.rng.random() < cfg.randomize_prob:
                smiles = randomize_smiles(smiles, self.rng)
            yield smiles

    def _repeated(self) -> Iterator[str]:
        if not self.cfg.repeat:
            yield from self._one_pass()
            return
        while True:
            empty = True
            for s in self._one_pass():
                empty = False
                yield s
            if empty:
                raise RuntimeError("SMILES source yielded nothing; cannot repeat forever")

    def _shuffled(self) -> Iterator[str]:
        buf_size = max(1, int(self.cfg.shuffle_buffer))
        if buf_size <= 1:
            yield from self._repeated()
            return
        buf: list[str] = []
        for item in self._repeated():
            if len(buf) < buf_size:
                buf.append(item)
                continue
            j = self.rng.randrange(buf_size)
            yield buf[j]
            buf[j] = item
        self.rng.shuffle(buf)
        yield from buf

    def __iter__(self) -> Iterator[str]:
        it = self._shuffled()
        if self.cfg.limit:
            it = itertools.islice(it, int(self.cfg.limit))
        for s in it:
            self.n_yielded += 1
            yield s

    def batches(self, batch_size: int) -> Iterator[list[str]]:
        """Yield lists of ``batch_size`` SMILES (the last batch may be short)."""
        yield from batched(iter(self), batch_size)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SmilesStream(source={self.cfg.source!r}, path={self.cfg.path!r}, "
            f"canonicalize={self.cfg.canonicalize}, randomize={self.cfg.randomize})"
        )


def batched(it: Iterable[Any], n: int) -> Iterator[list[Any]]:
    """Group an iterable into lists of length ``n``."""
    if n < 1:
        raise ValueError("batch size must be >= 1")
    buf: list[Any] = []
    for item in it:
        buf.append(item)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def build_smiles_stream(cfg: DataConfig) -> SmilesStream:
    return SmilesStream(cfg)


def read_smiles_list(path: str, smiles_column: str = "smiles", limit: int | None = None) -> list[str]:
    """Eagerly read a SMILES file into a list (for evals and probes)."""
    out = list(_iter_text_file(path, smiles_column))
    return out[:limit] if limit else out


def write_smiles_list(path: str, smiles: Iterable[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with io.open(path, "w") as fh:
        for s in smiles:
            fh.write(f"{s}\n")
