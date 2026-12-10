#!/usr/bin/env python
"""Find the CLT circuit behind a molecular property prediction.

    # PXR activation potency (continuous), the original task
    python scripts/find_circuits.py --dataset pxr \
        --ckpt clt_chemberta/ckpt_35000.pt --out out/pxr_circuits

    # one Tox21 assay (binary) -- run scripts/download_tox21.py first
    python scripts/find_circuits.py --dataset tox21 --target-column SR-MMP \
        --ckpt clt_aux_x10/ckpt_150000.pt --out out/tox21_srmmp

    # the 3079 molecules with all 12 Tox21 assays, for cross-assay comparison
    python scripts/find_circuits.py --dataset tox21-complete \
        --target-column NR-AhR --ckpt clt_aux_x10/ckpt_150000.pt \
        --out out/tox21c_nrahr

``--dataset`` only fills in defaults for ``--csv``/``--smiles-column``/
``--target-column``/``--objective``; any flag you pass explicitly wins.

What it does, in order
----------------------
1.  Load the trained CLT + its frozen ChemBERTa.
2.  Read the target CSV and split it by **Bemis-Murcko scaffold** (never at
    random: these sets are full of congeneric series, and a random split lets
    near-duplicates straddle it, which inflates every number downstream into
    meaninglessness). Three ways: train / select / test.
3.  Mean-pool CLT latents over non-pad tokens -> ``[N, L*F]``.
4.  Fit a linear probe latents -> target, and the *same* probe on raw ChemBERTa
    hidden states as a sanity baseline. If the latents cannot match the hidden
    states, the transcoder threw the information away and no circuit found
    below means anything.
5.  Rank the **live** latents (empirically: fire on at least one corpus token)
    by gradient-x-activation attribution of the probe's output, then sweep
    circuit size, refitting the probe on each prefix, until the **select** score
    reaches ``--threshold`` of the full-latent score.
6.  Check the attribution against real ablations (``verify_attribution``), both
    the analytic direct path and the propagated replacement-model path.
7.  Label the circuit latents by RDKit functional-group enrichment among their
    top-activating molecules.
8.  Write ``circuit.json`` and ``report.md``.

Regression vs classification
----------------------------
``--objective regression`` (PXR) fits RidgeCV and scores Spearman.
``--objective classification`` (Tox21) fits a class-balanced logistic
regression and scores ROC AUC. Both probes are linear in the pooled latents, so
attribution is unchanged -- for the logistic it runs on the **logit**, not the
probability, whose gradient vanishes on confident examples.

The one place the objective changes the *logic* rather than the metric is the
circuit-size threshold. ``0.70 x spearman`` is a fraction of the achievement
because 0 is chance; ``0.70 x auc`` is not, because 0.5 is. See
:func:`size_target`.

Target note for PXR: pEC50 is an EC50 from a dose-response curve, i.e. PXR
*activation* potency, not binding affinity.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from molcircuits.data.smiles import batched  # noqa: E402
from molcircuits.eval.attribution import (  # noqa: E402
    LinearLatentReadout,
    attribute,
    pearson,
    spearman,
    verify_attribution,
)
from molcircuits.data.features import molecule_features
from molcircuits.eval.latent_labels import label_latents, murcko_scaffold  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402

TASK = "pxr_activation"

#: Dataset presets. ``--dataset`` only fills in defaults for the flags below;
#: any explicitly-passed flag always wins, so ``--dataset tox21 --csv other.csv``
#: does what it looks like.
#:
#: ``objective`` matters more than the paths. PXR's pEC50 is continuous, so the
#: probe is a ridge scored by Spearman. Tox21 is 12 binary assays, so the probe
#: has to be a logistic regression scored by ROC AUC -- and, less obviously, the
#: circuit-size threshold has to change shape too (see ``size_target``).
DATASETS: dict[str, dict] = {
    "pxr": {
        "csv": "data/pxr/pxr-challenge_TRAIN.csv",
        "smiles_column": "SMILES",
        "target_column": "pEC50",
        "objective": "regression",
        "task": "pxr_activation",
        "note": "pEC50 = PXR activation (agonism) potency from a dose-response curve, "
                "not binding affinity",
    },
    "tox21": {
        "csv": "data/tox21/tox21.csv",
        "smiles_column": "smiles",
        "target_column": "SR-MMP",
        "objective": "classification",
        "task": "tox21",
        "note": "Tox21 assay call, 1 = active. The matrix is 82.9% dense, so this "
                "assay runs on only the molecules it actually measured; actives are "
                "2.9%-16.2% depending on assay, so check the base rate before reading "
                "any circuit",
    },
    "tox21-complete": {
        "csv": "data/tox21/tox21_complete.csv",
        "smiles_column": "smiles",
        "target_column": "SR-MMP",
        "objective": "classification",
        "task": "tox21_complete",
        "note": "Tox21 complete-case subset: the 3079 molecules with all 12 assays "
                "measured. Smaller than the full file, but every assay shares one "
                "molecule set, which is what comparing circuits across assays needs",
    },
}


# ======================================================================================
# CLI
# ======================================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", default="clt_chemberta/ckpt_35000.pt", help="trained CLT checkpoint")
    p.add_argument("--dataset", default="pxr", choices=sorted(DATASETS),
                   help="preset for --csv/--smiles-column/--target-column/--objective. "
                        "Explicit flags override it.")
    p.add_argument("--csv", default=None)
    p.add_argument("--smiles-column", default=None)
    p.add_argument("--target-column", default=None)
    p.add_argument("--objective", default=None,
                   choices=("regression", "classification"),
                   help="probe type. Defaults to the dataset preset. 'classification' "
                        "switches ridge/Spearman for logistic/ROC AUC everywhere, "
                        "including the circuit-size threshold.")
    p.add_argument("--out", default="out/pxr_circuits", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-frac", type=float, default=0.2,
                   help="held-out test fraction; scored once, after k is fixed")
    p.add_argument("--select-frac", type=float, default=0.17,
                   help="fraction used to choose the circuit size k. Kept separate "
                        "from test so the reported score is not a maximum over "
                        "candidates. Set to 0 for the old two-way behaviour, which "
                        "reports an optimistically biased circuit score.")
    p.add_argument(
        "--threshold",
        type=float,
        default=0.70,
        help="fraction of the full-latent val Spearman the circuit must reach",
    )
    p.add_argument("--verify-top-n", type=int, default=32)
    p.add_argument(
        "--verify-molecules",
        type=int,
        default=256,
        help="molecules used for the propagated ablation check (it is O(top_n) passes)",
    )
    p.add_argument(
        "--no-inject-features",
        action="store_true",
        help="for a CLT trained with injected features (mw/len/...), leave them "
             "OUT of the circuit search. By default they compete for circuit "
             "slots like any latent, because they are part of the reconstruction "
             "the transcoder actually performs.",
    )
    p.add_argument("--label-top", type=int, default=40, help="circuit latents to label")
    p.add_argument("--label-top-n-mols", type=int, default=32)
    p.add_argument("--max-molecules", type=int, default=None, help="subsample, for a quick run")
    args = p.parse_args(argv)
    preset = DATASETS[args.dataset]
    for key in ("csv", "smiles_column", "target_column", "objective"):
        if getattr(args, key) is None:
            setattr(args, key, preset[key])
    args.task = preset["task"]
    args.note = preset["note"]
    return args


# ======================================================================================
# objective: what "score" means, and what a size threshold means
# ======================================================================================
def metric_name(objective: str) -> str:
    return "ROC AUC" if objective == "classification" else "Spearman"


def chance_level(objective: str) -> float:
    """The score a useless probe gets. 0.5 for AUC, 0 for a rank correlation."""
    return 0.5 if objective == "classification" else 0.0


def min_usable(objective: str) -> float:
    """Below this the full probe is too weak for a 'fraction of full' threshold."""
    return 0.55 if objective == "classification" else 0.10


def size_target(full_score: float, fraction: float, objective: str) -> float:
    """The circuit's target score, as a fraction of what the full probe achieves.

    For a rank correlation this is just ``fraction * full``: 0 is chance, so a
    fraction of the score is a fraction of the achievement.

    For ROC AUC it is **not**. Chance is 0.5, so ``0.70 * 0.80 = 0.56`` would be
    a circuit barely above coin-flipping while claiming to retain 70% of the
    probe. The quantity that behaves like Spearman is the lift over chance, so
    the target is ``0.5 + fraction * (full - 0.5)``: for full=0.80 that gives
    0.71, which actually means "keeps 70% of what the probe learned".
    """
    base = chance_level(objective)
    return base + fraction * (full_score - base)


# ======================================================================================
# data
# ======================================================================================
def read_pxr_csv(path: str, smiles_col: str, target_col: str) -> tuple[list[str], np.ndarray]:
    smiles: list[str] = []
    values: list[float] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row")
        for col in (smiles_col, target_col):
            if col not in reader.fieldnames:
                raise ValueError(f"{path} has no column {col!r}; found {reader.fieldnames}")
        for row in reader:
            s, v = (row[smiles_col] or "").strip(), (row[target_col] or "").strip()
            if not s or not v:
                continue
            try:
                values.append(float(v))
            except ValueError:
                continue
            smiles.append(s)
    if not smiles:
        raise ValueError(f"no usable rows in {path}")
    return smiles, np.asarray(values, dtype=np.float64)


def scaffold_split(
    smiles: list[str],
    select_frac: float = 0.17,
    test_frac: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Bemis-Murcko scaffold split into train / select / test.

    No scaffold appears in more than one of the three parts. Scaffold *groups*
    are shuffled with ``seed`` and poured into test, then select, then train,
    so the split is random over scaffolds but never over molecules. Molecules
    RDKit cannot parse, and acyclic molecules (empty scaffold), are each
    treated as their own singleton group.

    Three parts, not two, because the circuit size ``k`` is *chosen* by
    searching for the smallest prefix that clears a score threshold. Scoring
    those candidates on the same set the final number is reported on is
    selection on the validation set, and it biases that number upward by an
    amount nobody can estimate after the fact. So: fit the probe on ``train``,
    choose ``k`` on ``select``, and report on ``test``, which nothing touches
    until the circuit is already fixed.
    """
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    n_unparsed = 0
    for i, s in enumerate(smiles):
        sc = murcko_scaffold(s)
        if sc is None:
            n_unparsed += 1
            key = f"__unparsed_{i}"
        elif sc == "":
            key = f"__acyclic_{i}"
        else:
            key = sc
        groups.setdefault(key, []).append(i)

    keys = sorted(groups)
    rng.shuffle(keys)
    n_test_target = int(round(test_frac * len(smiles)))
    n_select_target = int(round(select_frac * len(smiles)))
    test_idx: list[int] = []
    select_idx: list[int] = []
    train_idx: list[int] = []
    for key in keys:
        if len(test_idx) < n_test_target:
            test_idx.extend(groups[key])
        elif len(select_idx) < n_select_target:
            select_idx.extend(groups[key])
        else:
            train_idx.extend(groups[key])
    stats = {
        "n_scaffold_groups": len(groups),
        "n_unparsed": n_unparsed,
        "largest_group": max(len(v) for v in groups.values()),
    }
    return (
        np.array(sorted(train_idx)),
        np.array(sorted(select_idx)),
        np.array(sorted(test_idx)),
        stats,
    )


# ======================================================================================
# feature extraction (one pass over the model per feature family)
# ======================================================================================
@torch.no_grad()
def extract_latent_features(model, clt, smiles, batch_size=32, inject_names=None):
    """Return ``(mean_pooled [N, Le*F], max_pooled [N, L, F], live [Le, F])``.

    ``inject_names`` makes the CLT's injected channels candidate circuit
    features. They are not TopK latents -- they enter only the decode path, as
    ``+ W_inject^l u`` -- so they have no encoder and cannot be found by
    ``clt.encode``. They are appended as a **pseudo-layer** ``L``: column
    ``L*F + j`` holds feature ``j``'s per-molecule value, and ``live[L, j]`` is
    True for ``j < n_inject`` and False for the padding. Keeping them in their
    own ``F``-wide block means every ``u // F`` / ``u % F`` index calculation
    downstream keeps working untouched.

    The values must match what the transcoder actually received. Training
    (``MLPActivationSource``), ``replacement.py`` and ``attribution.py`` all
    build the grid from ``model.token_mask(kwargs)`` with special tokens KEPT,
    so the length features count CLS/SEP. The pooling mask below does not --
    pooling drops specials -- so the two masks are computed separately here on
    purpose. Using the pooling mask would silently shift every length feature
    by two tokens.

    One pass. ``mean_pooled`` feeds the probe, ``max_pooled`` feeds the latent
    labeller, ``live`` is the empirical set of latents that ever fire on this
    corpus -- the only candidate set worth attributing over, since this
    checkpoint was trained with weight decay and ~61% of its latents have had
    their encoder rows annihilated.
    """
    L, F = clt.n_layers, clt.d_latent
    inject_names = list(inject_names or [])
    n_inj = len(inject_names)
    Le = L + 1 if n_inj else L
    if n_inj > F:
        raise ValueError(f"{n_inj} injected features do not fit in an F={F} block")
    n = len(smiles)
    mean_pooled = np.zeros((n, Le * F), dtype=np.float32)
    max_pooled = torch.zeros(n, L, F, dtype=torch.float32)
    live = torch.zeros(Le, F, dtype=torch.bool)
    if n_inj:
        live[L, :n_inj] = True
    dev = next(clt.parameters()).device
    off = 0
    t0 = time.time()
    for chunk in batched(iter(smiles), batch_size):
        kwargs = model.tokenize(chunk)
        io = model.mlp_io(kwargs, keep_special_tokens=False)
        Ld, B, T, d = io.inputs.shape
        acts, _ = clt.encode(io.inputs.reshape(Ld, B * T, d).to(dev, torch.float32))
        acts = acts.reshape(Ld, B, T, -1)
        m = io.mask.to(dev).unsqueeze(0).unsqueeze(-1).to(acts.dtype)
        mp = (acts * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)  # [L, B, F]
        xp = acts.masked_fill(m == 0, 0.0).max(dim=2).values  # [L, B, F]
        mean_pooled[off : off + B, : L * F] = (
            mp.permute(1, 0, 2).reshape(B, L * F).cpu().numpy()
        )
        if n_inj:
            # Special tokens kept, to match how the CLT was fed during training.
            n_tok_full = model.token_mask(kwargs).sum(dim=1).cpu()
            u = molecule_features(list(chunk), inject_names, n_tokens=n_tok_full)
            mean_pooled[off : off + B, L * F : L * F + n_inj] = u.cpu().numpy()
        max_pooled[off : off + B] = xp.permute(1, 0, 2).cpu()
        live[:L] |= (acts != 0).any(dim=2).any(dim=1).cpu()
        off += B
        if off % (batch_size * 20) == 0:
            print(f"    latents {off}/{n}  ({time.time() - t0:.0f}s)", flush=True)
    return mean_pooled, max_pooled, live


@torch.no_grad()
def extract_hidden_features(model, smiles, batch_size=32):
    """Raw-model baselines: ``(final_hidden [N, d], mlp_inputs [N, L*d])``.

    ``final_hidden`` is the encoder's last hidden state, mean-pooled over
    non-special tokens -- the plain "just use ChemBERTa" baseline.
    ``mlp_inputs`` is the per-layer residual stream entering each MLP, which is
    the exact tensor the CLT reads, so it is the apples-to-apples comparison.
    """
    rows_f: list[np.ndarray] = []
    rows_m: list[np.ndarray] = []
    for chunk in batched(iter(smiles), batch_size):
        kwargs = model.tokenize(chunk)
        io = model.mlp_io(kwargs, keep_special_tokens=False)
        mask = io.mask.to(torch.float32).unsqueeze(-1)  # [B, T, 1]
        denom = mask.sum(dim=1).clamp_min(1.0)
        out = model.hf_model(**kwargs, output_hidden_states=True)
        last = out.hidden_states[-1].to(torch.float32)  # [B, T, d]
        rows_f.append(((last * mask).sum(dim=1) / denom).cpu().numpy())
        x = io.inputs.to(torch.float32)  # [L, B, T, d]
        m4 = mask.unsqueeze(0)
        pooled = (x * m4).sum(dim=2) / m4.sum(dim=2).clamp_min(1.0)  # [L, B, d]
        Lx, B, d = pooled.shape
        rows_m.append(pooled.permute(1, 0, 2).reshape(B, Lx * d).cpu().numpy())
    return (
        np.concatenate(rows_f).astype(np.float32),
        np.concatenate(rows_m).astype(np.float32),
    )


# ======================================================================================
# probes
# ======================================================================================
ALPHAS = np.logspace(-1, 6, 15)


#: Inverse-regularisation grid for the logistic probe, mirroring ALPHAS.
CS = np.logspace(-4, 2, 13)


def fit_probe(Xtr, ytr, Xte, yte, objective="regression", return_parts=False):
    """Standardize + linear probe. Returns a score dict (and the fitted parts).

    Both branches produce a probe that is **linear in the pooled latents**, which
    is what the attribution machinery needs: for the ridge the readout is the
    prediction, for the logistic it is the logit. ``LinearLatentReadout`` wraps
    either one unchanged, so a classification circuit is attributed on the logit
    rather than the probability -- the right choice, since the probability is a
    squashed version of the same ranking and its gradient vanishes on confident
    examples.

    Every score dict carries a ``primary`` key: the number the circuit search
    and the headline both use. Spearman for regression, ROC AUC for
    classification.
    """
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)

    if objective == "classification":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score

        ytr_b = (np.asarray(ytr) > 0.5).astype(int)
        yte_b = (np.asarray(yte) > 0.5).astype(int)
        # class_weight balanced: Tox21 actives run 2.9%-16.2%, and an unweighted
        # fit on a 3% positive rate mostly learns to say "inactive".
        model = LogisticRegression(
            C=0.1, max_iter=5000, class_weight="balanced", solver="lbfgs"
        ).fit(Ztr, ytr_b)
        margin = model.decision_function(Zte)
        single_class = len(np.unique(yte_b)) < 2
        auc = float("nan") if single_class else float(roc_auc_score(yte_b, margin))
        ap = float("nan") if single_class else float(average_precision_score(yte_b, margin))
        tr_margin = model.decision_function(Ztr)
        scores = {
            "primary": auc,
            "roc_auc": auc,
            "avg_precision": ap,
            "base_rate": float(yte_b.mean()),
            # Spearman of the margin against the binary label is reported too: it
            # is a monotone transform of AUC, and keeps the key present so that
            # anything consuming the old schema still finds a number.
            "spearman": spearman(yte_b.astype(float), margin),
            "pearson": pearson(yte_b.astype(float), margin),
            "r2": float("nan"),
            "rmse": float("nan"),
            "alpha": float(1.0 / model.C),
            "n_features": int(Xtr.shape[1]),
            "n_positive": int(yte_b.sum()),
            "primary_train": (
                float("nan") if len(np.unique(ytr_b)) < 2
                else float(roc_auc_score(ytr_b, tr_margin))
            ),
        }
        scores["spearman_train"] = spearman(ytr_b.astype(float), tr_margin)
        return (scores, model, scaler) if return_parts else scores

    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import mean_squared_error, r2_score

    model = RidgeCV(alphas=ALPHAS).fit(Ztr, ytr)
    pred = model.predict(Zte)
    rho = spearman(yte, pred)
    scores = {
        "primary": rho,
        "spearman": rho,
        "pearson": pearson(yte, pred),
        "r2": float(r2_score(yte, pred)),
        "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
        "alpha": float(model.alpha_),
        "n_features": int(Xtr.shape[1]),
        "spearman_train": spearman(ytr, model.predict(Ztr)),
        "primary_train": spearman(ytr, model.predict(Ztr)),
    }
    return (scores, model, scaler) if return_parts else scores


def fit_ridge(Xtr, ytr, Xte, yte, return_parts=False):
    """Backwards-compatible alias: the regression branch of :func:`fit_probe`."""
    return fit_probe(Xtr, ytr, Xte, yte, objective="regression", return_parts=return_parts)


# ======================================================================================
# main
# ======================================================================================
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_start = time.time()

    metric = metric_name(args.objective)
    print("=" * 78)
    print(f"{args.task} circuit discovery   ckpt={args.ckpt}")
    print(f"  dataset={args.dataset}  target={args.target_column}  "
          f"objective={args.objective}  metric={metric}")
    print("=" * 78)

    # ---- 1. model + transcoder --------------------------------------------------
    clt, cfg = load_clt_from_checkpoint(args.ckpt, device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    L, F = clt.n_layers, clt.d_latent
    inject_names = [] if args.no_inject_features else list(
        getattr(clt, "inject_features", []) or []
    )
    n_inj = len(inject_names)
    Le = L + 1 if n_inj else L           # pseudo-layer L holds injected channels
    print(f"model  : {model.describe()}")
    print(f"clt    : L={L} d_model={clt.d_model} d_latent={F} k={clt.k} "
          f"cross_layer={clt.cross_layer}")
    if getattr(clt, "n_inject", 0):
        if n_inj:
            print(f"inject : {n_inj} injected channels ({'+'.join(inject_names)}) "
                  f"enter the search as pseudo-layer L{L}. They are part of the "
                  f"decode, not the TopK budget, so they have no encoder and "
                  f"cannot be ablated by the replacement model.")
        else:
            print(f"inject : CLT has {clt.n_inject} injected channels "
                  f"({'+'.join(clt.inject_features)}) but --no-inject-features "
                  f"was passed; they stay in the reconstruction and out of the search.")

    # ---- 2. data + scaffold split -----------------------------------------------
    smiles, y = read_pxr_csv(args.csv, args.smiles_column, args.target_column)
    if args.max_molecules:
        smiles, y = smiles[: args.max_molecules], y[: args.max_molecules]
    if args.objective == "classification":
        uniq = np.unique(y)
        if not np.all(np.isin(uniq, (0.0, 1.0))):
            raise ValueError(
                f"--objective classification needs a 0/1 column, but "
                f"{args.target_column!r} holds {uniq[:8]}{' ...' if uniq.size > 8 else ''}. "
                "Pass --objective regression, or pick a binary column."
            )
        if uniq.size < 2:
            raise ValueError(
                f"{args.target_column!r} has only one class after dropping blanks; "
                "there is nothing to predict."
            )
    tr, se, te, split_stats = scaffold_split(
        smiles, select_frac=args.select_frac, test_frac=args.test_frac, seed=args.seed
    )
    if args.objective == "classification":
        pos = int(y.sum())
        print(f"data   : {len(smiles)} molecules measured for {args.target_column}, "
              f"{pos} active ({pos / len(y):.1%}), {len(y) - pos} inactive")
        for nm, idx in (("train", tr), ("select", se), ("test", te)):
            if len(idx):
                p = int(y[idx].sum())
                print(f"         {nm:<7} n={len(idx):<6} active={p:<5} ({p / len(idx):.1%})")
        if min(int(y[i].sum()) for i in (tr, te) if len(i)) < 10:
            print("         !! fewer than 10 actives in a split. Scaffold splitting "
                  "can strand a rare class entirely; treat every number below as "
                  "noise-dominated.")
    else:
        print(f"data   : {len(smiles)} molecules, target {args.target_column} "
              f"[{y.min():.2f}, {y.max():.2f}] mean={y.mean():.2f} sd={y.std():.2f}")
    print(f"split  : scaffold, {len(tr)} train / {len(se)} select / {len(te)} test, "
          f"{split_stats['n_scaffold_groups']} scaffold groups "
          f"(largest {split_stats['largest_group']} molecules)")
    two_way = len(se) == 0
    if two_way:
        # --select-frac 0, or a dataset too small to spare a third part.
        se = te
        print("         !! select set is EMPTY, falling back to two-way: k will be "
              "chosen on the same molecules the circuit is scored on. The reported "
              "circuit score is then a maximum over ~10 candidates and is "
              "optimistically biased. Use --select-frac > 0 for a clean number.")
    else:
        print("         k is chosen on select; test is untouched until the circuit is fixed")

    # ---- 3. features --------------------------------------------------------------
    print("features: encoding latents ...", flush=True)
    Xlat, max_pooled, live = extract_latent_features(
        model, clt, smiles, args.batch_size, inject_names=inject_names
    )
    live_latent = live[:L]                       # real latents only
    n_live = int(live_latent.sum())
    per_layer_live = live_latent.sum(dim=1).tolist()
    print(f"  live latents: {n_live}/{L * F} ({n_live / (L * F):.1%}) "
          f"per layer {per_layer_live}")
    if n_inj:
        print(f"  + {n_inj} injected channels as pseudo-layer L{L}: "
              f"{', '.join(inject_names)}")
    print("features: encoding raw hidden states ...", flush=True)
    Xfinal, Xmlp = extract_hidden_features(model, smiles, args.batch_size)

    # ---- 4. probes ------------------------------------------------------------------
    print("probes : fitting ...", flush=True)
    # Two readings of every probe: on `select` (which the k-search consumes, so
    # anything derived from it is optimistic) and on `test` (untouched). The
    # target for the search has to come from `select`, because the search runs
    # against `select`; the headline numbers are the `test` ones.
    def fit(Xa, ya, Xb, yb, **kw):
        return fit_probe(Xa, ya, Xb, yb, objective=args.objective, **kw)

    full_scores, full_model, full_scaler = fit(
        Xlat[tr], y[tr], Xlat[te], y[te], return_parts=True
    )
    full_scores_sel = fit(Xlat[tr], y[tr], Xlat[se], y[se])
    base_final = fit(Xfinal[tr], y[tr], Xfinal[te], y[te])
    base_mlp = fit(Xmlp[tr], y[tr], Xmlp[te], y[te])
    # Latents restricted to the live set -- the honest denominator for "fraction
    # of the latent space the circuit uses".
    live_cols = np.flatnonzero(live.reshape(-1).numpy())
    live_scores = fit(Xlat[:, live_cols][tr], y[tr], Xlat[:, live_cols][te], y[te])

    print(f"  latents (all {Le * F})     test {metric}={full_scores['primary']:.4f} "
          f"r2={full_scores['r2']:.4f}   (select {full_scores_sel['primary']:.4f})")
    print(f"  latents (live {n_live})   test {metric}={live_scores['primary']:.4f}")
    print(f"  hidden: final layer      test {metric}={base_final['primary']:.4f} "
          f"r2={base_final['r2']:.4f}")
    print(f"  hidden: all MLP inputs   test {metric}={base_mlp['primary']:.4f} "
          f"r2={base_mlp['r2']:.4f}")

    # ---- 5. attribution --------------------------------------------------------------
    readout = LinearLatentReadout.from_sklearn(
        full_model, scaler=full_scaler, n_features=Le * F
    )
    # The gradient pass can only see real latents, so it gets a readout
    # truncated to them. Dropping the injected terms changes nothing about
    # d(yhat)/d(acts): they are constants with respect to the latents.
    readout_latent = (
        readout
        if not n_inj
        else LinearLatentReadout(
            coef=np.asarray(full_model.coef_).ravel()[: L * F],
            intercept=float(np.ravel(full_model.intercept_)[0]),
            mean=np.asarray(full_scaler.mean_).ravel()[: L * F],
            scale=np.asarray(full_scaler.scale_).ravel()[: L * F],
            n_features=L * F,
        )
    )
    print("attrib : gradient x activation over the train split ...", flush=True)
    train_smiles = [smiles[i] for i in tr]
    attr_latent = attribute(
        model, clt, train_smiles, readout_latent,
        batch_size=args.batch_size, live=live_latent,
    )
    attr = attr_latent
    if n_inj:
        # `attribute` computes sum_t acts * d(yhat)/d(acts) = coef * pooled / scale
        # -- grad x activation, uncentred. An injected channel is constant over
        # tokens, so the same quantity is closed-form and needs no pass.
        import dataclasses

        cj = np.asarray(full_model.coef_).ravel()[L * F : L * F + n_inj]
        sj = np.asarray(full_scaler.scale_).ravel()[L * F : L * F + n_inj]
        u_tr = Xlat[tr][:, L * F : L * F + n_inj].astype(np.float64)
        contrib = u_tr * (cj / np.maximum(sj, 1e-12))[None, :]
        pad_abs = torch.zeros(Le, F)
        pad_sgn = torch.zeros(Le, F)
        pad_abs[:L] = attr_latent.mean_abs
        pad_sgn[:L] = attr_latent.mean_signed
        pad_abs[L, :n_inj] = torch.as_tensor(np.abs(contrib).mean(0), dtype=torch.float32)
        pad_sgn[L, :n_inj] = torch.as_tensor(contrib.mean(0), dtype=torch.float32)
        attr = dataclasses.replace(
            attr_latent, mean_abs=pad_abs, mean_signed=pad_sgn, live=live
        )
        print(f"  injected-channel attribution: " + ", ".join(
            f"{nm}={float(pad_abs[L, j]):.5f}" for j, nm in enumerate(inject_names)))
    print(f"  mean|attr| over live latents: {float(attr.mean_abs[live].mean()):.5f}  "
          f"max {float(attr.mean_abs.max()):.5f}")
    dead_mass = float(attr.mean_abs[~live].sum())
    print(f"  attribution mass on non-firing latents: {dead_mass:.3e} (must be 0)")

    # ---- 6. greedy circuit search ------------------------------------------------------
    order = np.argsort(-attr.mean_abs.reshape(-1).numpy()[live_cols])
    ranked = live_cols[order]  # flat indices, best first
    # Target and search both live on `select`, never on `test`.
    full_sel_primary = full_scores_sel["primary"]
    target = size_target(full_sel_primary, args.threshold, args.objective)
    # A "fraction of the full score" threshold is only meaningful if the full
    # score is meaningful. With a score at or below chance the target is at or
    # below chance too, and literally any single latent clears it, which would
    # manufacture a 1-latent "circuit" out of a broken probe.
    MIN_USABLE_SPEARMAN = min_usable(args.objective)
    probe_usable = bool(
        np.isfinite(full_sel_primary) and full_sel_primary >= MIN_USABLE_SPEARMAN
    )
    if not probe_usable:
        print(f"  !! full-latent select {metric} is {full_sel_primary:.4f} "
              f"(< {MIN_USABLE_SPEARMAN}). The probe does not predict "
              f"{args.target_column} on this scaffold split, so a "
              f"'{args.threshold:.0%} of full' circuit threshold is meaningless. "
              "Running the size sweep anyway, for the curve, but NOT reporting a circuit.")
    base = chance_level(args.objective)
    if base:
        print(f"circuit: target SELECT {metric} >= {base:.1f} + {args.threshold:.0%} x "
              f"({full_sel_primary:.4f} - {base:.1f}) = {target:.4f}   "
              f"(fraction of lift over chance, not of the raw score)")
    else:
        print(f"circuit: target SELECT {metric} >= {args.threshold:.0%} x "
              f"{full_sel_primary:.4f} = {target:.4f}")

    curve: list[dict] = []
    cache: dict[int, float] = {}

    def score_at(k: int) -> float:
        k = int(max(1, min(k, len(ranked))))
        if k in cache:
            return cache[k]
        cols = ranked[:k]
        # Scored on `select`. This function is called ~10 times by the search,
        # so its output is a maximum over candidates and must not touch `test`.
        s = fit(Xlat[:, cols][tr], y[tr], Xlat[:, cols][se], y[se])
        cache[k] = s["primary"]
        keep = ("primary", "spearman", "pearson", "r2", "rmse", "alpha",
                "avg_precision", "base_rate")
        curve.append({"k": k, "on": "select",
                      **{m: s[m] for m in keep if m in s}})
        extra = (f" ap={s['avg_precision']:.4f}" if args.objective == "classification"
                 else f" r2={s['r2']:+.4f}")
        print(f"    k={k:<6} select {metric}={s['primary']:.4f}{extra}", flush=True)
        return s["primary"]

    grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    grid = [g for g in grid if g < len(ranked)] + [len(ranked)]
    hit: int | None = None
    prev = 0
    for k in grid:
        reached = score_at(k) >= target
        if reached and probe_usable:
            hit = k
            break
        prev = k
    if hit is not None and hit > 1:
        lo, hi = prev, hit  # score_at(lo) < target <= score_at(hi)
        while hi - lo > max(1, hi // 20):
            mid = (lo + hi) // 2
            if score_at(mid) >= target:
                hi = mid
            else:
                lo = mid
        hit = hi
    curve.sort(key=lambda d: d["k"])

    if hit is None and not probe_usable:
        print("  !! no circuit reported: the full-latent probe is not usable (see above).")
    elif hit is None:
        print("  !! NO circuit prefix reached the threshold, even using every live latent.")
    else:
        print(f"  circuit size = {hit} latents "
              f"({hit / n_live:.2%} of live, {hit / (Le * F):.2%} of all)")

    circuit_cols = ranked[: (hit or len(ranked))]
    circuit_latents = [(int(c // F), int(c % F)) for c in circuit_cols]
    # The circuit is now fixed. Only here does `test` get used, exactly once.
    circuit_scores = fit(Xlat[:, circuit_cols][tr], y[tr], Xlat[:, circuit_cols][te], y[te])
    circuit_scores_sel = fit(Xlat[:, circuit_cols][tr], y[tr], Xlat[:, circuit_cols][se], y[se])
    layer_hist = [sum(1 for l, _ in circuit_latents if l == li) for li in range(Le)]
    print(f"  per-layer circuit latents: {layer_hist[:L]} "
          f"(live per layer {per_layer_live})")
    if n_inj:
        picked = [inject_names[i] for l, i in circuit_latents if l == L and i < n_inj]
        print(f"  injected channels in the circuit: "
              f"{', '.join(picked) if picked else 'none'}")
    sel_s, test_s = circuit_scores_sel["primary"], circuit_scores["primary"]
    print(f"  circuit {metric}: select={sel_s:.4f} (search picked k here) "
          f"-> TEST={test_s:.4f}")
    print(f"  selection optimism: {sel_s - test_s:+.4f} "
          f"({'select was optimistic' if sel_s > test_s else 'test held up'}); "
          f"report the test number")
    # Same comparison for the full-latent probe, so the circuit's drop can be
    # read against the drop you get with no selection at all.
    fs_sel, fs_test = full_scores_sel["primary"], full_scores["primary"]
    print(f"  (full-latent probe for reference: select={fs_sel:.4f} "
          f"test={fs_test:.4f}, gap {fs_sel - fs_test:+.4f} with no k-selection)")

    # ---- 7. verification ----------------------------------------------------------------
    print("verify : attribution vs real ablation ...", flush=True)
    # Verification ablates latents inside the replacement model, which has no
    # slot for an injected channel -- they are decoder-side and always on. So
    # both checks run against the real latents only.
    v_direct = verify_attribution(
        model, clt, train_smiles, readout_latent, attr_latent,
        top_n=args.verify_top_n, mode="direct", batch_size=args.batch_size,
        restrict=live_latent,
    )
    print(f"  {v_direct}")
    sub = train_smiles[: args.verify_molecules]
    v_prop = verify_attribution(
        model, clt, sub, readout_latent, attr_latent,
        top_n=args.verify_top_n, mode="propagated", batch_size=args.batch_size,
        restrict=live_latent,
    )
    print(f"  {v_prop}")
    if not v_prop.trustworthy:
        print("  !! propagated ablation does NOT track the attribution scores. "
              "Treat the circuit ranking as unvalidated.")

    # ---- 8. labelling ------------------------------------------------------------------
    print("labels : functional-group enrichment for circuit latents ...", flush=True)
    to_label = circuit_latents[: args.label_top]
    labels_by_key: dict[tuple[int, int], dict] = {}
    try:
        for li in range(L):
            lat = [i for l, i in to_label if l == li]
            if not lat:
                continue
            for lab in label_latents(
                model, clt, smiles, layers=[li], latents=lat,
                top_n=args.label_top_n_mols, min_enrichment=1.5, max_pvalue=0.05,
                activations=max_pooled,
            ):
                labels_by_key[(lab.layer, lab.latent)] = lab.to_dict()
    except RuntimeError as exc:  # RDKit missing
        print(f"  skipped: {exc}")

    rows = []
    rank_of = {c: r for r, c in enumerate(circuit_cols)}
    for l, i in to_label:
        lab = labels_by_key.get((l, i))
        best = (lab or {}).get("enrichments") or [{}]
        if n_inj and l == L:
            # An injected channel's identity is known exactly; there is nothing
            # to infer and no enrichment test to run.
            rows.append({
                "rank": rank_of[l * F + i],
                "layer": l, "latent": i,
                "attribution": float(attr.mean_abs[l, i]),
                "signed": float(attr.mean_signed[l, i]),
                "sign": ("raises" if float(attr.mean_signed[l, i]) > 0 else "lowers"),
                "injected": inject_names[i] if i < n_inj else None,
                "group": f"injected:{inject_names[i]}" if i < n_inj else None,
                "enrichment": None, "p_value": None,
                "n_active_molecules": None, "top_smiles": [],
            })
            continue
        rows.append(
            {
                "rank": rank_of[l * F + i],
                "layer": l,
                "latent": i,
                "attribution": float(attr.mean_abs[l, i]),
                "signed": float(attr.mean_signed[l, i]),
                "sign": (
                    ("agonist+" if float(attr.mean_signed[l, i]) > 0 else "agonist-")
                    if args.dataset == "pxr"
                    else ("raises" if float(attr.mean_signed[l, i]) > 0 else "lowers")
                ),
                "group": best[0].get("group"),
                "enrichment": best[0].get("enrichment"),
                "p_value": best[0].get("p_value"),
                "n_active_molecules": (lab or {}).get("n_active_molecules"),
                "top_smiles": ((lab or {}).get("top_smiles") or [])[:3],
            }
        )
    n_labeled = sum(1 for r in rows if r["group"])
    print(f"  {n_labeled}/{len(rows)} circuit latents got a significant group label")

    # ---- 9. write ----------------------------------------------------------------------
    payload = {
        "task": args.task,
        "dataset": args.dataset,
        "objective": args.objective,
        "metric": metric,
        "chance_level": chance_level(args.objective),
        "target_column": args.target_column,
        "note": args.note,
        "checkpoint": str(args.ckpt),
        "csv": str(args.csv),
        "seed": args.seed,
        "split": {"kind": "scaffold_murcko", "test_frac": args.test_frac,
                  "select_frac": args.select_frac, "two_way_fallback": two_way,
                  "n_train": int(len(tr)), "n_select": int(len(se)),
                  "n_test": int(len(te)), **split_stats},
        "clt": {"n_layers": L, "d_model": clt.d_model, "d_latent": F, "k": clt.k,
                "cross_layer": clt.cross_layer,
                "inject_features": list(getattr(clt, "inject_features", []) or []),
                "inject_in_search": inject_names,
                "inject_pseudo_layer": L if n_inj else None},
        "live_latents": {"n": n_live, "total": L * F, "fraction": n_live / (L * F),
                         "per_layer": per_layer_live,
                         "n_injected": n_inj},
        "probes": {
            "scored_on": "test" if not two_way else "test (== select, two-way fallback)",
            "latents_all": full_scores,
            "latents_all_on_select": full_scores_sel,
            "latents_live": live_scores,
            "hidden_final_layer": base_final,
            "hidden_mlp_inputs_all_layers": base_mlp,
        },
        "circuit": {
            "threshold_fraction": args.threshold,
            "target_spearman": target,
            "target_primary": target,
            "probe_usable": probe_usable,
            "min_usable_spearman": MIN_USABLE_SPEARMAN,
            "reached": hit is not None,
            "size": int(len(circuit_cols)),
            "fraction_of_live": len(circuit_cols) / n_live,
            "fraction_of_all": len(circuit_cols) / (L * F),
            "per_layer": layer_hist,
            "scores": circuit_scores,
            "scores_on_select": circuit_scores_sel,
            "selection_optimism_spearman":
                circuit_scores_sel["primary"] - circuit_scores["primary"],
            "full_probe_select_minus_test_spearman":
                full_scores_sel["primary"] - full_scores["primary"],
            "target_measured_on": "select",
            "scores_measured_on": "test",
            "latents": [[l, i] for l, i in circuit_latents],
            "size_curve": curve,
        },
        "verification": {"direct": v_direct.to_dict(), "propagated": v_prop.to_dict()},
        "labels": rows,
        "attribution_summary": {
            "n_molecules": attr.n_molecules,
            "mean_abs_live": float(attr.mean_abs[live].mean()),
            "max": float(attr.mean_abs.max()),
            "mass_on_non_firing": dead_mass,
        },
        "runtime_seconds": time.time() - t_start,
    }
    (out_dir / "circuit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(payload), encoding="utf-8")
    print(f"\nwrote   : {out_dir / 'circuit.json'}")
    print(f"wrote   : {out_dir / 'report.md'}")
    print(f"total   : {time.time() - t_start:.0f}s")
    return 0


# ======================================================================================
# report
# ======================================================================================
def render_report(d: dict) -> str:
    def f(x, n=4):
        return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"

    p, c, v = d["probes"], d["circuit"], d["verification"]

    def prim(s: dict) -> float:
        return s.get("primary", s.get("spearman"))

    metric = d.get("metric", "Spearman")
    chance = d.get("chance_level", 0.0)
    full = prim(p["latents_all"])
    full_sel = prim(p.get("latents_all_on_select") or p["latents_all"])
    lines: list[str] = []
    A = lines.append

    A(f"# {d.get('task', 'pxr_activation')}: CLT circuit discovery")
    A("")
    A(f"Target: `{d['target_column']}` -- {d['note']}.")
    if d.get("objective") == "classification":
        s = p["latents_all"]
        A("")
        A(f"Binary assay: {s.get('n_positive', '?')} actives in the test split "
          f"(base rate {s.get('base_rate', float('nan')):.1%}). The probe is a "
          "class-balanced logistic regression; every score below is ROC AUC, where "
          "**0.5 is chance**, not 0.")
    A(f"Checkpoint `{d['checkpoint']}`, data `{d['csv']}`, seed {d['seed']}.")
    A("")
    A("## Split")
    A("")
    A(f"Bemis-Murcko **scaffold** split (not random): {d['split']['n_train']} train / "
      f"{d['split']['n_select']} select / {d['split']['n_test']} test across "
      f"{d['split']['n_scaffold_groups']} scaffold groups; "
      f"largest group {d['split']['largest_group']} molecules.")
    A("")
    if d['split'].get('two_way_fallback'):
        A("> **Two-way fallback in effect.** The select set was empty, so the circuit "
          "size `k` was chosen on the same molecules the circuit is scored on. Every "
          "circuit number below is a maximum over ~10 candidates and is optimistically "
          "biased. Rerun with `--select-frac > 0`.")
    else:
        A("Three parts, not two: the probe is fit on **train**, the circuit size `k` is "
          "chosen on **select**, and **test** is scored once, after the circuit is "
          "fixed. The search evaluates ~10 candidate values of `k`, so scoring them on "
          "the set the result is reported against would make that result a maximum "
          "over candidates rather than an estimate.")
    A("")
    A(f"## Probes (test {metric}, scaffold split)")
    A("")
    clf = d.get("objective") == "classification"
    if clf:
        A(f"| feature set | dims | {metric} | avg precision | base rate |")
        A("|---|---:|---:|---:|---:|")
    else:
        A(f"| feature set | dims | {metric} | Pearson | R2 | RMSE |")
        A("|---|---:|---:|---:|---:|---:|")
    for key, name in [
        ("latents_all", "CLT latents (all)"),
        ("latents_live", "CLT latents (live only)"),
        ("hidden_final_layer", "ChemBERTa final hidden (mean-pooled)"),
        ("hidden_mlp_inputs_all_layers", "ChemBERTa MLP inputs, all layers"),
    ]:
        s = p[key]
        if clf:
            A(f"| {name} | {s['n_features']} | {f(prim(s))} | "
              f"{f(s.get('avg_precision'))} | {f(s.get('base_rate'), 3)} |")
        else:
            A(f"| {name} | {s['n_features']} | {f(prim(s))} | {f(s['pearson'])} | "
              f"{f(s['r2'])} | {f(s['rmse'], 3)} |")
    A("")
    lat, hid = prim(p["latents_all"]), prim(p["hidden_final_layer"])
    if not np.isfinite(lat) or lat <= chance + 0.1:
        A("> **The probe is essentially uninformative.** Nothing downstream of this "
          "should be read as a circuit; it is a ranking of noise.")
    elif (lat - chance) < 0.8 * max(hid - chance, 1e-9):
        A(f"> **The latents lose information**: {f(lat)} vs {f(hid)} for raw hidden states. "
          "The transcoder is a lossy bottleneck for this task.")
    elif lat >= hid:
        A(f"> Latents match or beat raw hidden states ({f(lat)} vs {f(hid)}), so the "
          "transcoder preserves the task-relevant information.")
    else:
        A(f"> Latents trail raw hidden states ({f(lat)} vs {f(hid)}) but keep more "
          f"than 80% of their lift over chance, so the transcoder is a mild "
          "bottleneck rather than a lossy one.")
    A("")
    lv = d["live_latents"]
    A(f"Live latents (fire on >=1 corpus token): **{lv['n']}/{lv['total']} "
      f"({lv['fraction']:.1%})**, per layer {lv['per_layer']}. "
      "The rest were annihilated by weight decay during CLT training and can never fire, "
      "so attribution is restricted to the live set.")
    A("")
    A("## Circuit")
    A("")
    if not c.get("probe_usable", True):
        A(f"**No circuit is reported.** The full-latent probe only reaches Spearman "
          f"{f(full)} on the scaffold split, below the {c['min_usable_spearman']} floor "
          "at which a \"fraction of the full score\" threshold means anything: with a "
          "near-zero or negative full score, a single arbitrary latent clears "
          f"{c['threshold_fraction']:.0%} of it. The size sweep below is reported as a "
          "diagnostic curve only, and the latent table is the top of the attribution "
          "ranking, not a validated circuit.")
    elif not c["reached"]:
        A(f"**No prefix of the attribution ranking reached {c['threshold_fraction']:.0%} of "
          f"the full-latent select {metric} ({f(c['target_spearman'])}), even using all "
          f"{c['size']} live latents.** Reported below is the full live set.")
    else:
        A(f"Circuit size at the {c['threshold_fraction']:.0%} threshold "
          f"(target {metric} {f(c['target_spearman'])}, "
          f"{c['threshold_fraction']:.0%} of the full-latent {f(full_sel)} on "
          f"**select**, which is where the search runs): "
          f"**{c['size']} latents** = {c['fraction_of_live']:.2%} of the live latent space, "
          f"{c['fraction_of_all']:.2%} of all {lv['total']}.")
    A("")
    if clf:
        A(f"Circuit probe on **test**: {metric} {f(prim(c['scores']))}, "
          f"average precision {f(c['scores'].get('avg_precision'))} "
          f"against a base rate of {f(c['scores'].get('base_rate'), 3)}.")
    else:
        A(f"Circuit probe on **test**: {metric} {f(prim(c['scores']))}, "
          f"R2 {f(c['scores']['r2'])}.")
    A("")
    opt = c.get('selection_optimism_spearman')
    if opt is not None:
        A(f"On **select** (where `k` was chosen) it scores "
          f"{f(prim(c['scores_on_select']))}, so selecting `k` bought "
          f"{f(opt)} of {metric} that does not generalise. For reference the "
          f"full-latent probe, which involves no selection at all, moves "
          f"{f(c['full_probe_select_minus_test_spearman'])} between the same two sets "
          "-- the difference between those two gaps is the part attributable to "
          "choosing `k`, rather than to the two sets simply being different molecules.")
    A("")
    A(f"Per layer: {c['per_layer']} (live per layer {lv['per_layer']}).")
    A("")
    A("### Size sweep")
    A("")
    A("The probe is **refitted** on each prefix, so column k is both "
      "\"keep the top k\" and \"prune the bottom (n_live - k)\".")
    A("")
    A(f"| k | select {metric} | {'avg precision' if clf else 'R2'} |")
    A("|---:|---:|---:|")
    for row in c["size_curve"]:
        second = row.get("avg_precision") if clf else row.get("r2")
        A(f"| {row['k']} | {f(row.get('primary', row.get('spearman')))} | {f(second)} |")
    A("")
    A("## Does attribution predict ablation?")
    A("")
    A("| mode | n latents | n molecules | Pearson | Spearman |")
    A("|---|---:|---:|---:|---:|")
    for key in ("direct", "propagated"):
        r = v[key]
        A(f"| {key} | {r['n_latents']} | {r['n_molecules']} | {f(r['pearson'])} | "
          f"{f(r['spearman'])} |")
    A("")
    A(f"- *direct*: {v['direct']['note']}")
    A(f"- *propagated*: {v['propagated']['note']}")
    A("")
    if not v["propagated"]["trustworthy"]:
        A("> **The propagated check is weak.** Zeroing a high-attribution latent inside the "
          "replacement model does not reliably move the prediction more than zeroing a "
          "low-attribution one. The ranking is therefore not validated causally -- read the "
          "circuit as a correlational feature-selection result, not a mechanism.")
    else:
        A("> Attribution tracks the measured causal effect through the full replacement "
          "model, so the ranking is causally meaningful, not just a probe-weight readout.")
    A("")
    A("## Circuit latents")
    A("")
    A(f"`sign` is the mean *signed* attribution: it says whether the latent pushes the "
      f"predicted `{d['target_column']}` up or down. `group`/`enrichment`/`p` come from "
      "RDKit SMARTS enrichment among the latent's top-activating molecules vs the whole "
      "corpus -- note that enrichment is computed over each latent's top-32 molecules "
      "only, so it says nothing about how selectively the latent fires.")
    A("")
    A("| rank | layer | latent | attribution | sign | top group | enrichment | p |")
    A("|---:|---:|---:|---:|---|---|---:|---:|")
    for r in d["labels"]:
        enr = "-" if r["enrichment"] is None else f(r["enrichment"], 2)
        pv = "-" if r["p_value"] is None else f"{r['p_value']:.2e}"
        A(f"| {r['rank']} | {r['layer']} | {r['latent']} | {f(r['attribution'], 5)} | "
          f"{r['sign']} | {r['group'] or '-'} | {enr} | {pv} |")
    A("")
    A(f"Generated in {d['runtime_seconds']:.0f}s.")
    A("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
