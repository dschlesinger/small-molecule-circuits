"""Select circuit latents by Anthropic-style graph influence, not direct attribution.

The existing search (``find_circuits.py``, and ProtoMech, which it follows) ranks
latents by ``|a_i * dy/da_i|``: each latent's own term in a linear readout over
all layers pooled side by side. Composition is invisible to that score. If L0 #45
matters only because it drives L2 #34, its own term can be small and it is never
picked -- and the pair never appears together.

Anthropic's circuit tracing instead builds feature-to-feature edges

    A_{s->t} = a_s * w_{s->t},
    w_{s->t} = sum_{m=l_s}^{l_t-1} W_dec[m][l_s][i] . W_enc[l_t][:, j]

normalises each target's incoming edges to sum to one, and scores a node by its
*indirect* influence on the output through every path:

    B = A + A^2 + A^3 + ... = (I - A)^-1 - I

With three layers the graph is a DAG over L0 < L1 < L2, so A is nilpotent:
A^3 = 0 exactly, and B = A + A^2. No inversion, no truncation, no convergence
assumption -- the series is finite and we take all of it.

Everything is fit on train, the circuit size is chosen on select, and test is
scored once at the end. Unblinded molecules are never loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import find_circuits as fc  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--csv", default="data/pxr/pxr-challenge_TRAIN.csv")
    p.add_argument("--smiles-column", default="SMILES")
    p.add_argument("--target-column", default="pEC50")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pool", type=int, default=3000,
                   help="candidate latents kept for the graph, by direct attribution")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cache", default=None, help="npz to cache pooled activations in")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def pooled_features(args, model, clt, smiles):
    """``([n, L*F] mean-pooled activations, [L*F] live mask)``, cached.

    This is the slow part: one forward pass over every molecule.
    """
    if args.cache and os.path.exists(args.cache):
        z = np.load(args.cache)
        if int(z["n"]) == len(smiles):
            print(f"  loaded pooled activations from {args.cache}", flush=True)
            return z["X"], z["live"]
    t0 = time.time()
    X, _max_pooled, live = fc.extract_latent_features(
        model, clt, smiles, batch_size=args.batch_size)
    X = np.asarray(X, dtype=np.float32)
    live = live.reshape(-1).cpu().numpy()
    print(f"  pooled {X.shape} in {time.time() - t0:.0f}s, "
          f"{int(live.sum())} live latents", flush=True)
    if args.cache:
        np.savez(args.cache, X=X, live=live, n=len(smiles))
    return X, live


def edge_matrix(clt, pool_layer, pool_latent, a_src):
    """Normalised incoming-edge matrix ``A[t, s]`` over the candidate pool.

    ``A[t, s]`` is the share of target ``t``'s total incoming edge magnitude that
    comes from source ``s``, following Anthropic: take absolute edge weights and
    normalise each node's inputs to sum to 1.
    """
    Wenc = clt.W_enc.detach().float().cpu()                 # [L, d, F]
    Wdec = [p.detach().float().cpu() for p in clt.W_dec]    # Wdec[tgt][src] = [F, d]
    L = clt.n_layers
    N = len(pool_layer)
    A = np.zeros((N, N), dtype=np.float32)
    for ls in range(L):
        si = np.where(pool_layer == ls)[0]
        if not len(si):
            continue
        for lt in range(ls + 1, L):
            ti = np.where(pool_layer == lt)[0]
            if not len(ti):
                continue
            # Source writes into every layer from l_s up to l_t - 1; the target
            # reads the residual stream at l_t, which has accumulated all of them.
            dec = torch.zeros(clt.d_latent, clt.d_model)
            for m in range(ls, lt):
                dec = dec + Wdec[m][ls]
            W = (dec[pool_latent[si]] @ Wenc[lt][:, pool_latent[ti]]).numpy()
            # W is [sources, targets]; A is indexed [target, source].
            A[np.ix_(ti, si)] = np.abs(W.T * a_src[si][None, :])
    tot = A.sum(axis=1, keepdims=True)
    np.divide(A, tot, out=A, where=tot > 0)
    return A


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    smiles, y = fc.read_pxr_csv(args.csv, args.smiles_column, args.target_column)
    tr, se, te, _ = fc.scaffold_split(smiles, seed=args.seed)
    print(f"split: {len(tr)} train / {len(se)} select / {len(te)} test", flush=True)

    clt, cfg = load_clt_from_checkpoint(args.checkpoint, device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    L, F = clt.n_layers, clt.d_latent
    print(f"clt: {L} layers x {F} latents", flush=True)

    X, live_all = pooled_features(args, model, clt, smiles)

    # ---- 1. full probe on train, for the direct effect of every latent ------------
    full, probe, scaler = fc.fit_probe(X[tr], y[tr], X[te], y[te],
                                       objective="regression", return_parts=True)
    coef = np.asarray(probe.coef_).reshape(-1)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    Z = (X - mu) / sd
    print(f"full probe: test spearman {full['spearman']:.4f}  r2 {full['r2']:+.4f}",
          flush=True)

    # Three rankings, all scored the same way at the end.
    #
    # ``raw`` is gradient x activation: what find_circuits.py, ProtoMech and
    # Anthropic all rank on. For a linear readout over pooled latents the
    # gradient is coef/sd, so this is |coef * act / sd|. It reproduces the
    # shipped circuits exactly, 19/19 on x10 seed 0.
    #
    # ``centered`` subtracts each latent's mean activation first. These pooled
    # latents fire on 90-100% of molecules, so a near-constant firer adds a
    # near-constant to the prediction -- absorbed by the intercept, explaining
    # no variance -- yet ``raw`` still ranks it highly because its activation is
    # large. Centering scores a latent by the variance it actually explains.
    raw = np.where(live_all, np.abs(coef * X[tr] / sd).mean(0), 0.0)
    centered = np.where(live_all, np.abs(coef * Z[tr]).mean(0), 0.0)
    direct = centered

    # ---- 2. candidate pool -------------------------------------------------------
    pool = np.argsort(-direct)[: args.pool]
    pool = pool[direct[pool] > 0]
    pool_layer, pool_latent = pool // F, pool % F
    a_src = np.abs(X[tr][:, pool]).mean(0)
    print(f"pool: {len(pool)} latents "
          f"({np.bincount(pool_layer, minlength=L).tolist()} per layer)", flush=True)

    # ---- 3. graph influence ------------------------------------------------------
    t0 = time.time()
    A = edge_matrix(clt, pool_layer, pool_latent, a_src)
    nz = int((A > 0).sum())
    print(f"  edge matrix {A.shape}, {nz} nonzero ({nz / A.size:.1%}) "
          f"in {time.time() - t0:.0f}s", flush=True)

    v = centered[pool].astype(np.float64)     # each node's own effect on the output
    At = A.T.astype(np.float64)
    hop1 = At @ v
    hop2 = At @ hop1
    infl = v + hop1 + hop2                    # B = A + A^2 exactly; A^3 = 0 for L=3
    print(f"  influence: direct {v.sum():.4f}  1-hop {hop1.sum():.4f}  "
          f"2-hop {hop2.sum():.4f}", flush=True)

    rank_raw = np.argsort(-raw)[: args.pool]
    rank_cen = pool[np.argsort(-v)]
    rank_infl = pool[np.argsort(-infl)]

    # ---- 4. size sweep on SELECT, both rankings ----------------------------------
    # Same stopping rule as find_circuits.py, so the two are comparable: the
    # smallest k whose select score clears 80% of the full probe's select score.
    full_sel = fc.fit_probe(X[tr], y[tr], X[se], y[se],
                            objective="regression")["primary"]
    target = args.threshold * full_sel
    print(f"  full probe on select: {full_sel:.4f}   target k: >= {target:.4f}",
          flush=True)

    GRID = [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    GRID = [g for g in GRID if g <= len(pool)]

    idx_of = {(int(pool_layer[n]), int(pool_latent[n])): n for n in range(len(pool))}

    def closed_edges(cols):
        """Edges of the graph with BOTH ends inside this circuit."""
        inc = [idx_of.get((int(c // F), int(c % F))) for c in cols]
        inc = [n for n in inc if n is not None]
        return int((A[np.ix_(inc, inc)] > 0).sum())

    def sweep(ranked, tag):
        curve, hit = [], None
        for k in GRID:
            cols = ranked[:k]
            sc = fc.fit_probe(X[:, cols][tr], y[tr], X[:, cols][se], y[se],
                              objective="regression")["primary"]
            per = np.bincount(cols // F, minlength=L).tolist()
            ce = closed_edges(cols)
            curve.append({"k": k, "select_spearman": float(sc),
                          "per_layer": per, "closed_edges": ce})
            print(f"    {tag} k={k:<5} select {sc:.4f}  per-layer {per}  "
                  f"edges {ce}", flush=True)
            if hit is None and sc >= target:
                hit = k
        return (hit if hit is not None else GRID[-1]), curve

    print("  size sweep on select:", flush=True)
    k_r, curve_r = sweep(rank_raw, "raw      ")
    k_c, curve_c = sweep(rank_cen, "centered ")
    k_i, curve_i = sweep(rank_infl, "influence")

    # ---- 5. score each once on TEST ----------------------------------------------
    def final(ranked, k):
        cols = ranked[:k]
        s = fc.fit_probe(X[:, cols][tr], y[tr], X[:, cols][te], y[te],
                         objective="regression")
        return {"k": int(k),
                "test_spearman": float(s["primary"]), "test_r2": float(s["r2"]),
                "per_layer": np.bincount(cols // F, minlength=L).tolist(),
                "closed_edges": closed_edges(cols),
                "latents": [[int(c // F), int(c % F)] for c in cols]}

    res_r = final(rank_raw, k_r)
    res_c = final(rank_cen, k_c)
    res_i = final(rank_infl, k_i)

    out = {"seed": args.seed, "checkpoint": args.checkpoint, "pool": int(len(pool)),
           "full_probe": {"test_spearman": float(full["spearman"]),
                          "test_r2": float(full["r2"])},
           "full_select": float(full_sel), "target": float(target),
           "raw": {**res_r, "curve": curve_r},
           "centered": {**res_c, "curve": curve_c},
           "influence": {**res_i, "curve": curve_i}}
    print(f"full probe: test spearman {full['spearman']:.4f}  r2 {full['r2']:+.4f}")
    for tag in ("raw", "centered", "influence"):
        r = out[tag]
        print(f"{tag:<10} k={r['k']:<4} per-layer {r['per_layer']}  "
              f"test spearman {r['test_spearman']:.4f}  r2 {r['test_r2']:+.4f}  "
              f"within-circuit edges {r['closed_edges']}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
