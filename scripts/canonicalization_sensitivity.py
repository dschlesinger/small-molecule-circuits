#!/usr/bin/env python
"""Does the circuit survive rewriting the same molecule a different way?

    python scripts/canonicalization_sensitivity.py --run aux_x4 --n-variants 8

Why
---
``sagawa/ZINC-canonicalized`` is RDKit-canonical, and the CLT config has
``data.canonicalize: false`` and ``data.randomize: false``. So neither ChemBERTa
nor the transcoder has ever seen a non-canonical SMILES. If a latent has learned
chemistry, re-writing a molecule's SMILES with a shuffled atom order -- same
molecule, same graph, same pEC50 -- should barely move it. If it has learned
where things sit in the canonical string, it should move a lot.

That makes randomized SMILES a *paired* control: every pair is the same molecule,
so any change in the prediction is attributable to notation alone, with no
confound from chemistry, assay, or split.

What is measured
----------------
1. **Probe degradation.** The shipped probe is applied unchanged (its ``coef``,
   ``mean``, ``scale`` and ``intercept`` are frozen; nothing is refit). Spearman,
   Pearson, RMSE and MAE on canonical vs randomized SMILES, plus the per-molecule
   spread of the prediction across variants -- how much the answer wobbles when
   only the spelling changes.

2. **Per-latent instability**, three ways:
   ``corr``   Pearson r between canonical and randomized pooled activation,
              across molecules -- does the latent still rank molecules the same?
   ``cv``     within-molecule coefficient of variation across the variants --
              how much one molecule's value moves on re-spelling.
   ``bias``   mean signed shift, which says whether the latent systematically
              fires more or less on non-canonical input.

3. **Attribution of the damage.** Mean pooling is linear and the probe is linear
   over it, so the prediction decomposes *exactly*:
       contribution_j = coef_j * (act_j - mean_j) / scale_j
   and therefore the change in prediction decomposes exactly too:
       delta_pred = sum_j coef_j * (act_j^rand - act_j^canon) / scale_j
   No attribution heuristic is involved. Every latent is charged exactly its
   share of the degradation, and the shares sum to the total.

4. **The length control.** Tokenised SMILES length correlates with pEC50 at
   rho = 0.2589 on this test set, so length is a known shortcut. Randomizing
   atom order keeps the atom count fixed but can change the number of ring-
   closure digits and parentheses, so token count can shift by a token or two.
   The report gives the delta-length distribution and the correlation between a
   molecule's delta-length and its delta-prediction. If the damage tracks length,
   the finding is about the length shortcut; if it does not, it is about notation.

5. **Where the instability starts.** The same statistics are computed for the
   pooled MLP *inputs* -- the residual stream the CLT reads. If ChemBERTa's own
   representation already moves this much, the CLT is only inheriting it; if the
   residual stream is stable and the latents are not, the CLT built the
   notation-dependence itself.

Splits
------
Default ``--split test`` (code 2). Split 3 is UNBLINDED and this script refuses
to load it: there is an assertion, not just a filter.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from molcircuits.data.smiles import batched, canonical_smiles, randomize_smiles  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402

CKPT = {
    "aux_x10": "clt_aux_x10/clt_aux_x10/ckpt_150000.pt",
    "aux_x4": "clt_aux_x4/ckpt_150000.pt",
}

SPLITS = {"train": 0, "select": 1, "test": 2}
UNBLINDED = 3


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", default="aux_x4", choices=sorted(CKPT))
    p.add_argument("--seed-key", default=None,
                   help="probe seed in the viz export; default: every seed")
    p.add_argument("--split", default="test", choices=sorted(SPLITS),
                   help="which split to perturb; 'unblinded' is not offered")
    p.add_argument("--n-variants", type=int, default=8,
                   help="randomized SMILES per molecule")
    p.add_argument("--variant", default="random", choices=["random", "kekule", "both"],
                   help="random = shuffled atom order; kekule = aromatic rings written "
                        "out as alternating bonds, a notation change with no atom "
                        "reordering at all")
    p.add_argument("--all-latents", action="store_true",
                   help="report instability for every live latent, not just circuit ones")
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="cap molecules, for a smoke test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--viz-dir", default="viz/data")
    p.add_argument("--out", default="out/canonicalization")
    return p.parse_args(argv)


# ======================================================================================
# variants
# ======================================================================================
def make_variants(smiles: str, n: int, kind: str, rng: random.Random) -> list[str]:
    """``n`` re-spellings of the same molecule. Duplicates of the canonical form
    are kept rather than resampled: a molecule with few valid orderings genuinely
    has a stable spelling, and dropping those would bias the result toward the
    molecules that happen to be easy to perturb."""
    from rdkit import Chem

    out: list[str] = []
    if kind in ("random", "both"):
        for _ in range(n):
            out.append(randomize_smiles(smiles, rng))
    if kind in ("kekule", "both"):
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            try:
                Chem.Kekulize(m, clearAromaticFlags=True)
                out.append(Chem.MolToSmiles(m, kekuleSmiles=True))
            except Exception:
                pass
    return out


def same_molecule(a: str, b: str) -> bool:
    ca, cb = canonical_smiles(a), canonical_smiles(b)
    return ca is not None and ca == cb


# ======================================================================================
# extraction
# ======================================================================================
@torch.no_grad()
def pooled(model, clt, smiles, batch_size, device):
    """``(latents [N, L*F], mlp_inputs [N, L*d], n_tokens [N])``, mean-pooled over
    real tokens -- exactly the pooling the probe was fit on."""
    L, F = int(clt.n_layers), int(clt.d_latent)
    rows_a, rows_h, lens = [], [], []
    for chunk in batched(iter(smiles), batch_size):
        io = model.mlp_io(chunk, keep_special_tokens=False)
        Ld, B, T, d = io.inputs.shape
        m = io.mask.to(device).unsqueeze(0).unsqueeze(-1).to(torch.float32)
        x = io.inputs.reshape(Ld, B * T, d).to(device, torch.float32)
        a, _ = clt.encode(x)
        a = a.reshape(Ld, B, T, -1)
        denom = m.sum(dim=2).clamp_min(1.0)
        mp = (a * m).sum(dim=2) / denom
        rows_a.append(mp.permute(1, 0, 2).reshape(B, L * F).cpu().numpy())
        xi = io.inputs.to(device, torch.float32)
        hp = (xi * m).sum(dim=2) / denom
        rows_h.append(hp.permute(1, 0, 2).reshape(B, Ld * d).cpu().numpy())
        lens.append(io.mask.sum(dim=1).cpu().numpy())
    return (np.concatenate(rows_a).astype(np.float32),
            np.concatenate(rows_h).astype(np.float32),
            np.concatenate(lens).astype(np.int32))


def predict(acts, nodes, intercept):
    """``intercept + sum_j coef_j (act_j - mean_j) / scale_j`` -- the probe, exactly."""
    u = np.array([nd["u"] for nd in nodes], dtype=np.int64)
    coef = np.array([nd["coef"] for nd in nodes], dtype=np.float64)
    mean = np.array([nd["mean"] for nd in nodes], dtype=np.float64)
    scale = np.array([nd["scale"] or 1e-12 for nd in nodes], dtype=np.float64)
    contrib = coef[None, :] * (acts[:, u].astype(np.float64) - mean[None, :]) / scale[None, :]
    return intercept + contrib.sum(axis=1), contrib


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


# ======================================================================================
def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.rng_seed)

    D = json.load(open(os.path.join(args.viz_dir, f"{args.run}.json")))
    seeds = [args.seed_key] if args.seed_key else sorted(D["seeds"])
    want = SPLITS[args.split]

    # molecule selection, shared across seeds: a molecule is used only if it sits
    # in the requested split for EVERY seed considered, and never if any seed
    # calls it unblinded.
    n_mol = len(D["molecules"])
    assert want != UNBLINDED, "this script will not run on the unblinded split"
    ok = np.ones(n_mol, dtype=bool)
    for k in seeds:
        ok &= np.array(D["seeds"][k]["split"]) == want
    # a molecule is dropped if ANY seed in the export calls it unblinded, not
    # merely the seeds being reported -- the filter above would already exclude
    # them, so this is the independent check that it did.
    for k in D["seeds"]:
        ok &= np.array(D["seeds"][k]["split"]) != UNBLINDED
    for k in D["seeds"]:
        sp = np.array(D["seeds"][k]["split"])
        assert not (sp[ok] == UNBLINDED).any(), "split 3 (unblinded) must never be loaded"
    idx = np.nonzero(ok)[0]
    if args.limit:
        idx = idx[: args.limit]
    assert len(idx), f"no molecules in split '{args.split}' common to seeds {seeds}"
    smiles = [D["molecules"][i]["s"] for i in idx]
    y = np.array([D["molecules"][i]["y"] for i in idx], dtype=np.float64)
    print(f"{len(idx)} molecules in split '{args.split}' (code {want}); "
          f"unblinded excluded by assertion")

    clt, cfg = load_clt_from_checkpoint(CKPT[args.run], device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)

    t0 = time.time()
    canon_a, canon_h, canon_len = pooled(model, clt, smiles, args.batch_size, args.device)
    print(f"[canonical] {len(smiles)} molecules in {time.time() - t0:.0f}s")

    # ---- variants ---------------------------------------------------------------
    var_a, var_h, var_len, var_of = [], [], [], []
    n_identical = n_bad = 0
    flat, owner = [], []
    for i, s in enumerate(smiles):
        vs = make_variants(s, args.n_variants, args.variant, rng)
        for v in vs:
            if not same_molecule(s, v):
                n_bad += 1
                continue
            if v == s:
                n_identical += 1
            flat.append(v)
            owner.append(i)
    owner = np.array(owner)
    print(f"[variants] {len(flat)} re-spellings "
          f"({n_identical} identical to canonical, {n_bad} rejected as a different molecule)")

    t0 = time.time()
    va, vh, vlen = pooled(model, clt, flat, args.batch_size, args.device)
    print(f"[variants] encoded in {time.time() - t0:.0f}s")

    # mean over the variants of each molecule
    def mean_by_owner(x):
        out = np.zeros((len(smiles),) + x.shape[1:], dtype=np.float64)
        cnt = np.zeros(len(smiles))
        np.add.at(out, owner, x.astype(np.float64))
        np.add.at(cnt, owner, 1.0)
        return out / np.maximum(cnt.reshape((-1,) + (1,) * (x.ndim - 1)), 1)

    mean_a = mean_by_owner(va)
    mean_h = mean_by_owner(vh)
    mean_len = mean_by_owner(vlen.reshape(-1, 1)).ravel()

    report = {"args": vars(args), "n_molecules": int(len(idx)),
              "n_variants_used": int(len(flat)),
              "n_identical_to_canonical": int(n_identical),
              "n_rejected": int(n_bad),
              "length": {
                  "canonical_mean": float(canon_len.mean()),
                  "variant_mean": float(mean_len.mean()),
                  "delta_mean": float((mean_len - canon_len).mean()),
                  "delta_abs_mean": float(np.abs(mean_len - canon_len).mean()),
                  "frac_length_changed": float((np.abs(mean_len - canon_len) > 1e-9).mean()),
              },
              "seeds": {}}

    # ---- per seed ---------------------------------------------------------------
    for k in seeds:
        s = D["seeds"][k]
        nodes, b0 = s["nodes"], s["intercept"]
        p_can, c_can = predict(canon_a, nodes, b0)
        p_var_all, _ = predict(va, nodes, b0)
        p_var = np.zeros(len(smiles))
        np.add.at(p_var, owner, p_var_all)
        cnt = np.zeros(len(smiles))
        np.add.at(cnt, owner, 1.0)
        p_var /= np.maximum(cnt, 1)
        # spread of the prediction across re-spellings of one molecule
        sq = np.zeros(len(smiles))
        np.add.at(sq, owner, p_var_all ** 2)
        var_within = np.maximum(sq / np.maximum(cnt, 1) - p_var ** 2, 0.0)

        _, c_var = predict(mean_a, nodes, b0)
        dcontrib = (c_var - c_can).mean(axis=0)          # mean signed shift per latent
        dabs = np.abs(c_var - c_can).mean(axis=0)        # mean magnitude per latent
        order = np.argsort(-dabs)

        dpred = p_var - p_can
        dlen = mean_len - canon_len

        seed_rep = {
            "canonical": {
                "spearman": spearman(p_can, y), "pearson": pearson(p_can, y),
                "rmse": float(np.sqrt(((p_can - y) ** 2).mean())),
                "mae": float(np.abs(p_can - y).mean()),
            },
            "randomized": {
                "spearman": spearman(p_var, y), "pearson": pearson(p_var, y),
                "rmse": float(np.sqrt(((p_var - y) ** 2).mean())),
                "mae": float(np.abs(p_var - y).mean()),
            },
            "agreement": {
                "spearman_canon_vs_rand": spearman(p_can, p_var),
                "mean_abs_delta_pred": float(np.abs(dpred).mean()),
                "mean_within_molecule_sd": float(np.sqrt(var_within).mean()),
                "max_abs_delta_pred": float(np.abs(dpred).max()),
            },
            "length_control": {
                "pearson_dlen_dpred": pearson(dlen, dpred) if dlen.std() > 0 else None,
                "spearman_dlen_abs_dpred": (spearman(np.abs(dlen), np.abs(dpred))
                                            if dlen.std() > 0 else None),
            },
            "worst_latents": [],
        }
        for j in order[:25]:
            nd = nodes[int(j)]
            u = nd["u"]
            ca = canon_a[:, u].astype(np.float64)
            vaa = mean_a[:, u]
            within = np.zeros(len(smiles))
            np.add.at(within, owner, va[:, u].astype(np.float64) ** 2)
            within = np.maximum(within / np.maximum(cnt, 1) - vaa ** 2, 0.0)
            seed_rep["worst_latents"].append({
                "layer": nd["layer"], "latent": nd["latent"], "u": int(u),
                "label": nd.get("group"),
                "mean_abs_contribution_shift": float(dabs[int(j)]),
                "mean_signed_contribution_shift": float(dcontrib[int(j)]),
                "corr_canonical_vs_randomized": pearson(ca, vaa),
                "within_molecule_cv": float(
                    (np.sqrt(within) / np.maximum(np.abs(vaa), 1e-9)).mean()),
                "canonical_mean_act": float(ca.mean()),
            })
        report["seeds"][k] = seed_rep

        print(f"\n=== seed {k} ===")
        print(f"  canonical   rho {seed_rep['canonical']['spearman']:.4f}  "
              f"RMSE {seed_rep['canonical']['rmse']:.3f}")
        print(f"  randomized  rho {seed_rep['randomized']['spearman']:.4f}  "
              f"RMSE {seed_rep['randomized']['rmse']:.3f}")
        print(f"  prediction moves {seed_rep['agreement']['mean_abs_delta_pred']:.3f} "
              f"pEC50 on average (within-molecule sd "
              f"{seed_rep['agreement']['mean_within_molecule_sd']:.3f})")
        lc = seed_rep["length_control"]["pearson_dlen_dpred"]
        print(f"  length control: r(delta length, delta prediction) = "
              f"{'n/a' if lc is None else f'{lc:.3f}'}")
        print("  latents taking the most of the damage:")
        for r in seed_rep["worst_latents"][:10]:
            print(f"    L{r['layer']} #{r['latent']:<5} "
                  f"shift {r['mean_abs_contribution_shift']:+.3f}  "
                  f"corr {r['corr_canonical_vs_randomized']:.3f}  "
                  f"cv {r['within_molecule_cv']:.2f}   {r['label'] or '-'}")

    # ---- residual-stream control -------------------------------------------------
    hcorr = np.array([pearson(canon_h[:, c].astype(np.float64), mean_h[:, c])
                      for c in range(canon_h.shape[1])])
    report["residual_stream"] = {
        "median_corr": float(np.nanmedian(hcorr)),
        "frac_below_0.9": float(np.nanmean(hcorr < 0.9)),
    }
    print(f"\nresidual stream the CLT reads: median canonical-vs-randomized "
          f"correlation {report['residual_stream']['median_corr']:.3f}, "
          f"{100 * report['residual_stream']['frac_below_0.9']:.1f}% of dims below 0.9")

    # ---- every live latent, optional ---------------------------------------------
    if args.all_latents:
        live = (canon_a != 0).any(axis=0) | (mean_a != 0).any(axis=0)
        cols = np.nonzero(live)[0]
        corr = np.array([pearson(canon_a[:, c].astype(np.float64), mean_a[:, c])
                         for c in cols])
        F = int(clt.d_latent)
        rows = [{"layer": int(c) // F, "latent": int(c) % F, "u": int(c),
                 "corr": float(x)} for c, x in zip(cols, corr)]
        rows.sort(key=lambda r: r["corr"])
        report["all_latents"] = {
            "n_live": int(len(cols)),
            "median_corr": float(np.nanmedian(corr)),
            "frac_below_0.5": float(np.nanmean(corr < 0.5)),
            "least_invariant": rows[:100],
        }
        print(f"all {len(cols)} live latents: median corr "
              f"{report['all_latents']['median_corr']:.3f}, "
              f"{100 * report['all_latents']['frac_below_0.5']:.1f}% below 0.5")

    path = os.path.join(args.out, f"{args.run}_{args.split}_{args.variant}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
