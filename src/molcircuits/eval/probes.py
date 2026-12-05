"""Probing: do CLT latents carry more usable chemistry than raw hidden states?

Two feature sets are compared on the same task and the same split:

``latents``
    CLT activations, pooled over tokens (mean / max / CLS). Optionally a single
    layer (``eval.probe_layer``) or all layers concatenated (``probe_layer=-1``).
``hidden``
    The frozen model's raw MLP inputs (the residual stream entering each MLP),
    pooled identically. This is the baseline the paper compares against.

Tasks
-----
``functional_group``
    Multi-label presence/absence of RDKit SMARTS groups; one binary
    logistic probe per group, scored by ROC-AUC and F1.
``scaffold``
    Multi-class Bemis--Murcko scaffold identity over the most common scaffolds.
``regression``
    A continuous MoleculeNet-style endpoint from a CSV column (ESOL, FreeSolv,
    Lipophilicity, ...), scored by R^2 and RMSE.

scikit-learn does the fitting; nothing here needs a GPU past feature extraction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import torch

from ..data.smiles import batched
from ..models.base import HookedFoundationModel
from ..transcoder.clt import CrossLayerTranscoder
from .latent_labels import FUNCTIONAL_GROUPS, functional_group_labels, murcko_scaffold

__all__ = [
    "ProbeResult",
    "extract_features",
    "run_probe",
    "compare_latents_vs_hidden",
    "build_task_labels",
]

Pooling = Literal["mean", "max", "cls"]


@dataclass
class ProbeResult:
    feature_set: str
    task: str
    n_train: int
    n_test: int
    n_features: int
    scores: dict[str, float] = field(default_factory=dict)
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_set": self.feature_set,
            "task": self.task,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_features": self.n_features,
            **{f"score/{k}": v for k, v in self.scores.items()},
            "per_class": self.per_class,
        }

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        body = "  ".join(f"{k}={v:.4f}" for k, v in self.scores.items())
        return f"[{self.feature_set:>7}] {self.task}: {body}  (d={self.n_features})"


# --------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------
def _pool(t: torch.Tensor, mask: torch.Tensor, how: Pooling) -> torch.Tensor:
    """``t: [L, B, T, F]``, ``mask: [B, T]`` -> ``[B, L*F]``."""
    m = mask.unsqueeze(0).unsqueeze(-1).to(t.dtype)  # [1, B, T, 1]
    if how == "mean":
        pooled = (t * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)
    elif how == "max":
        pooled = (t.masked_fill(m == 0, float("-inf"))).max(dim=2).values
        pooled = torch.nan_to_num(pooled, neginf=0.0)
    elif how == "cls":
        pooled = t[:, :, 0, :]
    else:
        raise ValueError(f"unknown pooling {how!r}")
    L, B, F = pooled.shape
    return pooled.permute(1, 0, 2).reshape(B, L * F)


@torch.no_grad()
def extract_features(
    model: HookedFoundationModel,
    smiles: Sequence[str],
    clt: CrossLayerTranscoder | None = None,
    feature_set: str = "latents",
    pooling: Pooling = "mean",
    layer: int = -1,
    batch_size: int = 32,
    keep_special_tokens: bool = False,
) -> np.ndarray:
    """Return a ``[n_molecules, n_features]`` float32 matrix.

    ``feature_set='latents'`` requires ``clt``; ``'hidden'`` uses the raw MLP
    inputs. ``layer=-1`` concatenates all layers.
    """
    if feature_set == "latents" and clt is None:
        raise ValueError("feature_set='latents' needs a trained CLT")
    rows: list[np.ndarray] = []
    for chunk in batched(iter(smiles), batch_size):
        io = model.mlp_io(chunk, keep_special_tokens=keep_special_tokens)
        x = io.inputs  # [L, B, T, d]
        if feature_set == "latents":
            assert clt is not None
            L, B, T, d = x.shape
            dev = next(clt.parameters()).device
            acts, _ = clt.encode(x.reshape(L, B * T, d).to(dev, torch.float32))
            feats = acts.reshape(L, B, T, -1)
        elif feature_set == "hidden":
            feats = x.to(torch.float32)
        else:
            raise ValueError(f"unknown feature_set {feature_set!r}; use latents|hidden")
        if layer >= 0:
            feats = feats[layer : layer + 1]
        pooled = _pool(feats, io.mask.to(feats.device), pooling)
        rows.append(pooled.detach().cpu().numpy().astype(np.float32))
    if not rows:
        raise ValueError("no molecules given")
    return np.concatenate(rows, axis=0)


# --------------------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------------------
def build_task_labels(
    smiles: Sequence[str],
    task: str = "functional_group",
    values: Sequence[float] | None = None,
    min_count: int = 20,
    max_classes: int = 20,
) -> tuple[np.ndarray, list[str]]:
    """Return ``(labels, names)``.

    * ``functional_group`` -> ``[n, n_groups]`` binary matrix.
    * ``scaffold``         -> ``[n]`` int class ids (``-1`` = rare scaffold, dropped
      by :func:`run_probe`).
    * ``regression``       -> ``[n]`` floats taken from ``values``.
    """
    if task == "functional_group":
        names = list(FUNCTIONAL_GROUPS)
        mat = np.zeros((len(smiles), len(names)), dtype=np.int8)
        for i, s in enumerate(smiles):
            present = functional_group_labels(s)
            for j, g in enumerate(names):
                mat[i, j] = int(present.get(g, False))
        keep = [j for j in range(len(names)) if min_count <= mat[:, j].sum() <= len(smiles) - min_count]
        if not keep:
            raise ValueError(
                "no functional group is present in enough molecules; lower min_count "
                "or use a bigger/more diverse molecule set"
            )
        return mat[:, keep], [names[j] for j in keep]

    if task == "scaffold":
        scaffolds = [murcko_scaffold(s) or "" for s in smiles]
        counts: dict[str, int] = {}
        for sc in scaffolds:
            counts[sc] = counts.get(sc, 0) + 1
        common = [
            sc
            for sc, c in sorted(counts.items(), key=lambda kv: -kv[1])
            if sc and c >= min_count
        ][:max_classes]
        index = {sc: i for i, sc in enumerate(common)}
        y = np.array([index.get(sc, -1) for sc in scaffolds], dtype=np.int64)
        if len(common) < 2:
            raise ValueError(
                f"only {len(common)} scaffold class(es) with >= {min_count} molecules"
            )
        return y, common

    if task == "regression":
        if values is None:
            raise ValueError("task='regression' needs a values column")
        return np.asarray(values, dtype=np.float64), ["target"]

    raise ValueError(f"unknown probe task {task!r}")


# --------------------------------------------------------------------------------------
# probes
# --------------------------------------------------------------------------------------
def run_probe(
    features: np.ndarray,
    labels: np.ndarray,
    names: Sequence[str],
    task: str = "functional_group",
    probe_type: str = "logistic",
    feature_set: str = "latents",
    test_frac: float = 0.2,
    seed: int = 0,
    max_iter: int = 2000,
    C: float = 1.0,
    standardize: bool = True,
) -> ProbeResult:
    """Fit and score a probe. Returns macro scores plus per-class detail."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        f1_score,
        mean_squared_error,
        r2_score,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.preprocessing import StandardScaler

    if task == "scaffold":
        keep = labels >= 0
        features, labels = features[keep], labels[keep]

    strat = labels if (task == "scaffold" and len(np.unique(labels)) > 1) else None
    idx = np.arange(len(features))
    tr, te = train_test_split(idx, test_size=test_frac, random_state=seed, stratify=strat)
    Xtr, Xte = features[tr], features[te]
    if standardize:
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    res = ProbeResult(
        feature_set=feature_set,
        task=task,
        n_train=len(tr),
        n_test=len(te),
        n_features=features.shape[1],
    )

    if task == "regression":
        ytr, yte = labels[tr], labels[te]
        model = (
            MLPRegressor(hidden_layer_sizes=(256,), max_iter=max_iter, random_state=seed)
            if probe_type == "mlp"
            else Ridge(alpha=1.0 / max(C, 1e-8), random_state=seed)
        )
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        res.scores = {
            "r2": float(r2_score(yte, pred)),
            "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
        }
        return res

    def _make_clf():
        if probe_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(256,), max_iter=max_iter, random_state=seed
            )
        return LogisticRegression(max_iter=max_iter, C=C, random_state=seed)

    if task == "scaffold":
        ytr, yte = labels[tr], labels[te]
        clf = _make_clf()
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        res.scores = {
            "accuracy": float((pred == yte).mean()),
            "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
        }
        return res

    # multi-label functional groups: one binary probe per group
    aucs, f1s = [], []
    for j, name in enumerate(names):
        ytr, yte = labels[tr, j], labels[te, j]
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue
        clf = _make_clf()
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.5).astype(int)
        auc = float(roc_auc_score(yte, prob))
        f1 = float(f1_score(yte, pred, zero_division=0))
        aucs.append(auc)
        f1s.append(f1)
        res.per_class[name] = {"auc": auc, "f1": f1, "n_pos": int(ytr.sum() + yte.sum())}
    if not aucs:
        raise ValueError("no functional group had both classes in train and test")
    res.scores = {"mean_auc": float(np.mean(aucs)), "mean_f1": float(np.mean(f1s))}
    return res


def compare_latents_vs_hidden(
    model: HookedFoundationModel,
    clt: CrossLayerTranscoder,
    smiles: Sequence[str],
    task: str = "functional_group",
    values: Sequence[float] | None = None,
    pooling: Pooling = "mean",
    layer: int = -1,
    probe_type: str = "logistic",
    test_frac: float = 0.2,
    seed: int = 0,
    max_iter: int = 2000,
    C: float = 1.0,
    batch_size: int = 32,
    min_count: int = 20,
) -> dict[str, ProbeResult]:
    """Run the same probe on CLT latents and on raw hidden states."""
    labels, names = build_task_labels(smiles, task=task, values=values, min_count=min_count)
    out: dict[str, ProbeResult] = {}
    for fs in ("latents", "hidden"):
        feats = extract_features(
            model,
            smiles,
            clt=clt if fs == "latents" else None,
            feature_set=fs,
            pooling=pooling,
            layer=layer,
            batch_size=batch_size,
        )
        out[fs] = run_probe(
            feats,
            labels,
            names,
            task=task,
            probe_type=probe_type,
            feature_set=fs,
            test_frac=test_frac,
            seed=seed,
            max_iter=max_iter,
            C=C,
        )
    return out
