"""Anthropic-style attribution graphs over the circuits we already have.

This does NOT re-select latents. It takes each shipped circuit exactly as it is
and asks what the existing search never asks: how much of a latent's effect on
the prediction is direct, and how much is mediated by other latents in the same
circuit?

The CLT replacement model makes this cheap and exact. Transcoder features bridge
over the MLP nonlinearity, so with attention patterns and normalisation
denominators frozen, the feature-to-feature effect is a plain weight product:

    w_{s->t} = sum_{m=l_s}^{l_t-1} W_dec[m][l_s][i] . W_enc[l_t][:, j]
    A_{s->t} = a_s * w_{s->t}

Following Anthropic, absolute edge weights are normalised so each target's
incoming edges sum to one, and a node's influence on the output is its effect
through every path:

    B = A + A^2 + A^3 + ...

Three layers means the graph is a DAG over L0 < L1 < L2, so A is nilpotent:
A^3 = 0 and B = A + A^2 exactly. No inversion, no truncation.

Everything here is read from the exported viz data and the CLT weights. No
forward pass, no refit, no model. Unblinded molecules (split 3) are excluded:
their activations are never read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402

CKPT = {
    "aux_x10": "clt_aux_x10/clt_aux_x10/ckpt_150000.pt",
    "aux_x4": "clt_aux_x4/ckpt_150000.pt",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--viz-dir", default="viz/data")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def weight_matrix(clt, layers, latents):
    """``w[s, t]``: the direct residual-path weight from circuit node s to node t."""
    Wenc = clt.W_enc.detach().float().cpu()                 # [L, d, F]
    Wdec = [q.detach().float().cpu() for q in clt.W_dec]    # Wdec[tgt][src] = [F, d]
    n = len(layers)
    w = np.zeros((n, n), dtype=np.float64)
    for ls in range(clt.n_layers):
        si = np.where(layers == ls)[0]
        if not len(si):
            continue
        for lt in range(ls + 1, clt.n_layers):
            ti = np.where(layers == lt)[0]
            if not len(ti):
                continue
            # The source writes into every layer from l_s to l_t - 1; the target
            # reads the residual stream at l_t, which has accumulated them all.
            dec = torch.zeros(clt.d_latent, clt.d_model)
            for m in range(ls, lt):
                dec = dec + Wdec[m][ls]
            blk = (dec[latents[si]] @ Wenc[lt][:, latents[ti]]).numpy()
            w[np.ix_(si, ti)] = blk
    return w


def main(argv=None):
    args = parse_args(argv)
    report = {}
    print(f"{'run':<8}{'seed':<6}{'nodes':<7}{'edges':<7}"
          f"{'mediated share':>16}{'top mediated latent':>34}")
    print("-" * 80)

    for run, ckpt in CKPT.items():
        D = json.load(open(os.path.join(args.viz_dir, f"{run}.json")))
        acts = np.asarray(D["acts"], dtype=np.float64)       # [n_mol, n_union]
        clt, _cfg = load_clt_from_checkpoint(ckpt, device=args.device)

        for sk in sorted(D["seeds"]):
            s = D["seeds"][sk]
            split = np.asarray(s["split"])
            keep = split != 3                                 # never read unblinded
            nodes = s["nodes"]
            layers = np.array([n["layer"] for n in nodes])
            latents = np.array([n["latent"] for n in nodes])
            us = np.array([n["u"] for n in nodes])

            # a_s: mean activation of each circuit latent, Anthropic's raw a_s.
            a = np.abs(acts[np.ix_(keep, us)]).mean(0)

            # Each node's direct effect on the prediction. Mean-pooling is linear,
            # so this is exact rather than attributed.
            coef = np.array([n["coef"] for n in nodes])
            scale = np.array([n["scale"] or 1e-12 for n in nodes])
            mean = np.array([n["mean"] for n in nodes])
            z = (acts[np.ix_(keep, us)] - mean) / scale
            v = np.abs(coef * z).mean(0)

            w = weight_matrix(clt, layers, latents)
            A = np.abs(w.T * a[None, :])                      # A[t, s] = |a_s w_st|
            tot = A.sum(axis=1, keepdims=True)
            np.divide(A, tot, out=A, where=tot > 0)

            At = A.T
            hop1 = At @ v
            hop2 = At @ hop1                                  # A^3 = 0 for L = 3
            infl = v + hop1 + hop2
            mediated = hop1 + hop2

            n_edges = int((A > 0).sum())
            share = float(mediated.sum() / infl.sum()) if infl.sum() else 0.0
            if n_edges:
                b = int(np.argmax(mediated))
                top = (f"L{layers[b]} #{latents[b]} "
                       f"{mediated[b] / infl[b]:.0%} of its influence")
            else:
                top = "-- no multi-layer latents --"
            print(f"{run:<8}{sk:<6}{len(nodes):<7}{n_edges:<7}{share:>15.1%}{top:>34}")

            report[f"{run}_seed{sk}"] = {
                "n_nodes": len(nodes), "n_edges": n_edges,
                "per_layer": np.bincount(layers, minlength=clt.n_layers).tolist(),
                "mediated_share": share,
                "nodes": [
                    {"layer": int(layers[i]), "latent": int(latents[i]),
                     "u": int(us[i]), "label": nodes[i].get("mlabel"),
                     "direct": float(v[i]), "via_1hop": float(hop1[i]),
                     "via_2hop": float(hop2[i]), "influence": float(infl[i]),
                     "mediated_frac": float(mediated[i] / infl[i]) if infl[i] else 0.0}
                    for i in range(len(nodes))],
                "edges": [
                    {"src": [int(layers[i]), int(latents[i])],
                     "dst": [int(layers[j]), int(latents[j])],
                     "weight": float(w[i, j]), "normalised": float(A[j, i])}
                    for i in range(len(nodes)) for j in range(len(nodes))
                    if A[j, i] > 0],
            }

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
