#!/usr/bin/env python
"""Find the CLT circuit behind PXR *activation* (agonism) prediction.

    python scripts/find_circuits.py \
        --ckpt clt_chemberta/ckpt_35000.pt \
        --csv data/pxr/pxr-challenge_TRAIN.csv \
        --out out/pxr_circuits

What it does, in order
----------------------
1.  Load the trained CLT + its frozen ChemBERTa.
2.  Read the OpenADMET PXR challenge train split and split it 80/20 by
    **Bemis-Murcko scaffold** (never at random: the challenge set is full of
    congeneric series, and a random split lets near-duplicates straddle it,
    which inflates every number downstream into meaninglessness).
3.  Mean-pool CLT latents over non-pad tokens -> ``[N, L*F]``.
4.  Fit a ridge probe latents -> pEC50; score val Spearman. Fit the *same* probe
    on raw ChemBERTa hidden states as a sanity baseline. If the latents cannot
    match the hidden states, the transcoder threw the information away and no
    circuit found below means anything.
5.  Rank the **live** latents (empirically: fire on at least one PXR token) by
    gradient-x-activation attribution of the probe's output, then sweep circuit
    size, refitting the probe on each prefix, until val Spearman reaches
    ``--threshold`` x the full-latent Spearman.
6.  Check the attribution against real ablations (``verify_attribution``), both
    the analytic direct path and the propagated replacement-model path.
7.  Label the circuit latents by RDKit functional-group enrichment among their
    top-activating molecules.
8.  Write ``circuit.json`` and ``report.md``.

Target note: pEC50 here is an EC50 from a dose-response curve, i.e. PXR
*activation* potency, not binding affinity. Everything is named
``pxr_activation`` to keep that straight.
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
from molcircuits.eval.latent_labels import label_latents, murcko_scaffold  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402

TASK = "pxr_activation"


# ======================================================================================
# CLI
# ======================================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", default="clt_chemberta/ckpt_35000.pt", help="trained CLT checkpoint")
    p.add_argument("--csv", default="data/pxr/pxr-challenge_TRAIN.csv")
    p.add_argument("--smiles-column", default="SMILES")
    p.add_argument("--target-column", default="pEC50")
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
    p.add_argument("--label-top", type=int, default=40, help="circuit latents to label")
    p.add_argument("--label-top-n-mols", type=int, default=32)
    p.add_argument("--max-molecules", type=int, default=None, help="subsample, for a quick run")
    return p.parse_args(argv)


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
def extract_latent_features(model, clt, smiles, batch_size=32):
    """Return ``(mean_pooled [N, L*F], max_pooled [N, L, F], live [L, F])``.

    One pass. ``mean_pooled`` feeds the probe, ``max_pooled`` feeds the latent
    labeller, ``live`` is the empirical set of latents that ever fire on this
    corpus -- the only candidate set worth attributing over, since this
    checkpoint was trained with weight decay and ~61% of its latents have had
    their encoder rows annihilated.
    """
    L, F = clt.n_layers, clt.d_latent
    n = len(smiles)
    mean_pooled = np.zeros((n, L * F), dtype=np.float32)
    max_pooled = torch.zeros(n, L, F, dtype=torch.float32)
    live = torch.zeros(L, F, dtype=torch.bool)
    dev = next(clt.parameters()).device
    off = 0
    t0 = time.time()
    for chunk in batched(iter(smiles), batch_size):
        io = model.mlp_io(chunk, keep_special_tokens=False)
        Ld, B, T, d = io.inputs.shape
        acts, _ = clt.encode(io.inputs.reshape(Ld, B * T, d).to(dev, torch.float32))
        acts = acts.reshape(Ld, B, T, -1)
        m = io.mask.to(dev).unsqueeze(0).unsqueeze(-1).to(acts.dtype)
        mp = (acts * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)  # [L, B, F]
        xp = acts.masked_fill(m == 0, 0.0).max(dim=2).values  # [L, B, F]
        mean_pooled[off : off + B] = mp.permute(1, 0, 2).reshape(B, L * F).cpu().numpy()
        max_pooled[off : off + B] = xp.permute(1, 0, 2).cpu()
        live |= (acts != 0).any(dim=2).any(dim=1).cpu()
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


def fit_ridge(Xtr, ytr, Xte, yte, return_parts=False):
    """Standardize + RidgeCV. Returns a score dict (and the fitted parts)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
    model = RidgeCV(alphas=ALPHAS).fit(Ztr, ytr)
    pred = model.predict(Zte)
    scores = {
        "spearman": spearman(yte, pred),
        "pearson": pearson(yte, pred),
        "r2": float(r2_score(yte, pred)),
        "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
        "alpha": float(model.alpha_),
        "n_features": int(Xtr.shape[1]),
        "spearman_train": spearman(ytr, model.predict(Ztr)),
    }
    return (scores, model, scaler) if return_parts else scores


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

    print("=" * 78)
    print(f"PXR activation circuit discovery   ckpt={args.ckpt}")
    print("=" * 78)

    # ---- 1. model + transcoder --------------------------------------------------
    clt, cfg = load_clt_from_checkpoint(args.ckpt, device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    L, F = clt.n_layers, clt.d_latent
    print(f"model  : {model.describe()}")
    print(f"clt    : L={L} d_model={clt.d_model} d_latent={F} k={clt.k} "
          f"cross_layer={clt.cross_layer}")

    # ---- 2. data + scaffold split -----------------------------------------------
    smiles, y = read_pxr_csv(args.csv, args.smiles_column, args.target_column)
    if args.max_molecules:
        smiles, y = smiles[: args.max_molecules], y[: args.max_molecules]
    tr, se, te, split_stats = scaffold_split(
        smiles, select_frac=args.select_frac, test_frac=args.test_frac, seed=args.seed
    )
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
    Xlat, max_pooled, live = extract_latent_features(model, clt, smiles, args.batch_size)
    n_live = int(live.sum())
    per_layer_live = live.sum(dim=1).tolist()
    print(f"  live latents: {n_live}/{L * F} ({n_live / (L * F):.1%}) "
          f"per layer {per_layer_live}")
    print("features: encoding raw hidden states ...", flush=True)
    Xfinal, Xmlp = extract_hidden_features(model, smiles, args.batch_size)

    # ---- 4. probes ------------------------------------------------------------------
    print("probes : fitting ...", flush=True)
    # Two readings of every probe: on `select` (which the k-search consumes, so
    # anything derived from it is optimistic) and on `test` (untouched). The
    # target for the search has to come from `select`, because the search runs
    # against `select`; the headline numbers are the `test` ones.
    full_scores, full_model, full_scaler = fit_ridge(
        Xlat[tr], y[tr], Xlat[te], y[te], return_parts=True
    )
    full_scores_sel = fit_ridge(Xlat[tr], y[tr], Xlat[se], y[se])
    base_final = fit_ridge(Xfinal[tr], y[tr], Xfinal[te], y[te])
    base_mlp = fit_ridge(Xmlp[tr], y[tr], Xmlp[te], y[te])
    # Latents restricted to the live set -- the honest denominator for "fraction
    # of the latent space the circuit uses".
    live_cols = np.flatnonzero(live.reshape(-1).numpy())
    live_scores = fit_ridge(Xlat[:, live_cols][tr], y[tr], Xlat[:, live_cols][te], y[te])

    print(f"  latents (all {L * F})     test spearman={full_scores['spearman']:.4f} "
          f"r2={full_scores['r2']:.4f}   (select {full_scores_sel['spearman']:.4f})")
    print(f"  latents (live {n_live})   test spearman={live_scores['spearman']:.4f}")
    print(f"  hidden: final layer      test spearman={base_final['spearman']:.4f} "
          f"r2={base_final['r2']:.4f}")
    print(f"  hidden: all MLP inputs   test spearman={base_mlp['spearman']:.4f} "
          f"r2={base_mlp['r2']:.4f}")

    # ---- 5. attribution --------------------------------------------------------------
    readout = LinearLatentReadout.from_sklearn(
        full_model, scaler=full_scaler, n_features=L * F
    )
    print("attrib : gradient x activation over the train split ...", flush=True)
    train_smiles = [smiles[i] for i in tr]
    attr = attribute(
        model, clt, train_smiles, readout, batch_size=args.batch_size, live=live
    )
    print(f"  mean|attr| over live latents: {float(attr.mean_abs[live].mean()):.5f}  "
          f"max {float(attr.mean_abs.max()):.5f}")
    dead_mass = float(attr.mean_abs[~live].sum())
    print(f"  attribution mass on non-firing latents: {dead_mass:.3e} (must be 0)")

    # ---- 6. greedy circuit search ------------------------------------------------------
    order = np.argsort(-attr.mean_abs.reshape(-1).numpy()[live_cols])
    ranked = live_cols[order]  # flat indices, best first
    # Target and search both live on `select`, never on `test`.
    target = args.threshold * full_scores_sel["spearman"]
    # A "fraction of the full score" threshold is only meaningful if the full
    # score is meaningful. With Spearman <= 0 the target is <= 0 and literally
    # any single latent clears it, which would manufacture a 1-latent "circuit"
    # out of a broken probe.
    MIN_USABLE_SPEARMAN = 0.10
    probe_usable = bool(
        np.isfinite(full_scores_sel["spearman"])
        and full_scores_sel["spearman"] >= MIN_USABLE_SPEARMAN
    )
    if not probe_usable:
        print(f"  !! full-latent select Spearman is {full_scores_sel['spearman']:.4f} "
              f"(< {MIN_USABLE_SPEARMAN}). The probe does not predict pEC50 on this "
              "scaffold split, so a '70% of full' circuit threshold is meaningless. "
              "Running the size sweep anyway, for the curve, but NOT reporting a circuit.")
    print(f"circuit: target SELECT spearman >= {args.threshold:.0%} x "
          f"{full_scores_sel['spearman']:.4f} = {target:.4f}")

    curve: list[dict] = []
    cache: dict[int, float] = {}

    def score_at(k: int) -> float:
        k = int(max(1, min(k, len(ranked))))
        if k in cache:
            return cache[k]
        cols = ranked[:k]
        # Scored on `select`. This function is called ~10 times by the search,
        # so its output is a maximum over candidates and must not touch `test`.
        s = fit_ridge(Xlat[:, cols][tr], y[tr], Xlat[:, cols][se], y[se])
        cache[k] = s["spearman"]
        curve.append({"k": k, "on": "select",
                      **{m: s[m] for m in ("spearman", "pearson", "r2", "rmse", "alpha")}})
        print(f"    k={k:<6} select spearman={s['spearman']:.4f} r2={s['r2']:+.4f}", flush=True)
        return s["spearman"]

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
              f"({hit / n_live:.2%} of live, {hit / (L * F):.2%} of all)")

    circuit_cols = ranked[: (hit or len(ranked))]
    circuit_latents = [(int(c // F), int(c % F)) for c in circuit_cols]
    # The circuit is now fixed. Only here does `test` get used, exactly once.
    circuit_scores = fit_ridge(
        Xlat[:, circuit_cols][tr], y[tr], Xlat[:, circuit_cols][te], y[te]
    )
    circuit_scores_sel = fit_ridge(
        Xlat[:, circuit_cols][tr], y[tr], Xlat[:, circuit_cols][se], y[se]
    )
    layer_hist = [sum(1 for l, _ in circuit_latents if l == li) for li in range(L)]
    print(f"  per-layer circuit latents: {layer_hist} "
          f"(live per layer {per_layer_live})")
    sel_s, test_s = circuit_scores_sel["spearman"], circuit_scores["spearman"]
    print(f"  circuit spearman: select={sel_s:.4f} (search picked k here) "
          f"-> TEST={test_s:.4f}")
    print(f"  selection optimism: {sel_s - test_s:+.4f} "
          f"({'select was optimistic' if sel_s > test_s else 'test held up'}); "
          f"report the test number")
    # Same comparison for the full-latent probe, so the circuit's drop can be
    # read against the drop you get with no selection at all.
    fs_sel, fs_test = full_scores_sel["spearman"], full_scores["spearman"]
    print(f"  (full-latent probe for reference: select={fs_sel:.4f} "
          f"test={fs_test:.4f}, gap {fs_sel - fs_test:+.4f} with no k-selection)")

    # ---- 7. verification ----------------------------------------------------------------
    print("verify : attribution vs real ablation ...", flush=True)
    v_direct = verify_attribution(
        model, clt, train_smiles, readout, attr,
        top_n=args.verify_top_n, mode="direct", batch_size=args.batch_size, restrict=live,
    )
    print(f"  {v_direct}")
    sub = train_smiles[: args.verify_molecules]
    v_prop = verify_attribution(
        model, clt, sub, readout, attr,
        top_n=args.verify_top_n, mode="propagated", batch_size=args.batch_size, restrict=live,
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
        rows.append(
            {
                "rank": rank_of[l * F + i],
                "layer": l,
                "latent": i,
                "attribution": float(attr.mean_abs[l, i]),
                "signed": float(attr.mean_signed[l, i]),
                "sign": "agonist+" if float(attr.mean_signed[l, i]) > 0 else "agonist-",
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
        "task": TASK,
        "target_column": args.target_column,
        "note": "pEC50 = PXR activation (agonism) potency from a dose-response curve, "
                "not binding affinity",
        "checkpoint": str(args.ckpt),
        "csv": str(args.csv),
        "seed": args.seed,
        "split": {"kind": "scaffold_murcko", "test_frac": args.test_frac,
                  "select_frac": args.select_frac, "two_way_fallback": two_way,
                  "n_train": int(len(tr)), "n_select": int(len(se)),
                  "n_test": int(len(te)), **split_stats},
        "clt": {"n_layers": L, "d_model": clt.d_model, "d_latent": F, "k": clt.k,
                "cross_layer": clt.cross_layer},
        "live_latents": {"n": n_live, "total": L * F, "fraction": n_live / (L * F),
                         "per_layer": per_layer_live},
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
                circuit_scores_sel["spearman"] - circuit_scores["spearman"],
            "full_probe_select_minus_test_spearman":
                full_scores_sel["spearman"] - full_scores["spearman"],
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
    full = p["latents_all"]["spearman"]
    lines: list[str] = []
    A = lines.append

    A("# PXR activation: CLT circuit discovery")
    A("")
    A(f"Target: `{d['target_column']}` -- {d['note']}.")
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
    A("## Probes (test Spearman, scaffold split)")
    A("")
    A("| feature set | dims | Spearman | Pearson | R2 | RMSE |")
    A("|---|---:|---:|---:|---:|---:|")
    for key, name in [
        ("latents_all", "CLT latents (all)"),
        ("latents_live", "CLT latents (live only)"),
        ("hidden_final_layer", "ChemBERTa final hidden (mean-pooled)"),
        ("hidden_mlp_inputs_all_layers", "ChemBERTa MLP inputs, all layers"),
    ]:
        s = p[key]
        A(f"| {name} | {s['n_features']} | {f(s['spearman'])} | {f(s['pearson'])} | "
          f"{f(s['r2'])} | {f(s['rmse'], 3)} |")
    A("")
    lat, hid = p["latents_all"]["spearman"], p["hidden_final_layer"]["spearman"]
    if not np.isfinite(lat) or lat < 0.1:
        A("> **The probe is essentially uninformative.** Nothing downstream of this "
          "should be read as a circuit; it is a ranking of noise.")
    elif lat < 0.8 * max(hid, 1e-9):
        A(f"> **The latents lose information**: {f(lat)} vs {f(hid)} for raw hidden states. "
          "The transcoder is a lossy bottleneck for this task.")
    else:
        A(f"> Latents match or beat raw hidden states ({f(lat)} vs {f(hid)}), so the "
          "transcoder preserves the task-relevant information.")
    A("")
    lv = d["live_latents"]
    A(f"Live latents (fire on >=1 PXR token): **{lv['n']}/{lv['total']} "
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
          f"the full-latent Spearman ({f(c['target_spearman'])}), even using all "
          f"{c['size']} live latents.** Reported below is the full live set.")
    else:
        A(f"Circuit size at the {c['threshold_fraction']:.0%} threshold "
          f"(target Spearman {f(c['target_spearman'])} of {f(full)}): "
          f"**{c['size']} latents** = {c['fraction_of_live']:.2%} of the live latent space, "
          f"{c['fraction_of_all']:.2%} of all {lv['total']}.")
    A("")
    A(f"Circuit probe on **test**: Spearman {f(c['scores']['spearman'])}, "
      f"R2 {f(c['scores']['r2'])}.")
    A("")
    opt = c.get('selection_optimism_spearman')
    if opt is not None:
        A(f"On **select** (where `k` was chosen) it scores "
          f"{f(c['scores_on_select']['spearman'])}, so selecting `k` bought "
          f"{f(opt)} of Spearman that does not generalise. For reference the "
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
    A("| k | select Spearman | R2 |")
    A("|---:|---:|---:|")
    for row in c["size_curve"]:
        A(f"| {row['k']} | {f(row['spearman'])} | {f(row['r2'])} |")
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
    A("`sign` is the mean *signed* attribution: `agonist+` means the latent pushes predicted "
      "pEC50 up, `agonist-` pushes it down. `group`/`enrichment`/`p` come from RDKit SMARTS "
      "enrichment among the latent's top-activating molecules vs the whole corpus.")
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
