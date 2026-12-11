"""Per-molecule circuit edges, measured under the frozen graph.

Anthropic's edge between two features is the derivative of the target's
preactivation with respect to the source's activation, with attention patterns
and normalization denominators frozen at their clean values. The earlier
weights-only edge in ``export_circuit_viz.py`` keeps only the direct residual
path: it drops the attention OV circuit, so any composition routed between
token positions is invisible to it.

This repo already has the frozen machinery -- ``FrozenGraph`` pins the attention
patterns and LayerNorm denominators, and ``LatentReplacementRunner`` runs a
single sequential replacement pass on top of it, so ablating a layer-0 latent
really does change the layer-2 latents. We measure the edge causally on that
graph rather than re-deriving a Jacobian by hand:

    edge(s -> t) on molecule m = act_t(m) - act_t(m | source s ablated)

With attention and LayerNorm frozen the only remaining nonlinearity is the CLT's
own TopK gate, which is exactly the "feature preactivation" nonlinearity
Anthropic is left with too.

Unblinded molecules (split 3) are never run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from molcircuits.data.smiles import batched  # noqa: E402
from molcircuits.eval.attribution import FrozenGraph, LatentReplacementRunner  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402

CKPT = {
    "aux_x10": "clt_aux_x10/clt_aux_x10/ckpt_150000.pt",
    "aux_x4": "clt_aux_x4/ckpt_150000.pt",
    "inject_x1": "out/clt_inject_x1",
    "inject_x10": "out/clt_inject_x10/ckpt_150000.pt",
    "plain_x1": "out/clt_x1",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="aux_x4", choices=sorted(CKPT))
    p.add_argument("--seed", default=None, help="seed key; default: every seed")
    p.add_argument("--limit", type=int, default=0, help="cap molecules, for a smoke test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--viz-dir", default="viz/data")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    D = json.load(open(os.path.join(args.viz_dir, f"{args.run}.json")))
    clt, cfg = load_clt_from_checkpoint(CKPT[args.run], device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    runner = LatentReplacementRunner(model, clt)
    F = int(clt.d_latent)

    seeds = [args.seed] if args.seed else sorted(D["seeds"])
    out = {}
    for sk in seeds:
        s = D["seeds"][sk]
        nodes = s["nodes"]
        split = np.asarray(s["split"])
        layers = np.array([n["layer"] for n in nodes])
        latents = np.array([n["latent"] for n in nodes])
        # Sources are latents with something above them; targets are the rest.
        src = [i for i in range(len(nodes)) if layers[i] < layers.max()]
        tgt = [i for i in range(len(nodes)) if layers[i] > layers.min()]
        if not src or not tgt:
            print(f"{args.run} seed {sk}: only layer-{layers[0]} latents, no edges "
                  f"possible", flush=True)
            out[sk] = {"n_nodes": len(nodes), "edges": [], "note": "single-layer circuit"}
            continue

        keep = [i for i in range(len(D["molecules"])) if split[i] != 3]
        if args.limit:
            keep = keep[: args.limit]
        smiles = [D["molecules"][i]["s"] for i in keep]

        # edge[s, t] accumulated over molecules, and how often it is live
        acc = np.zeros((len(nodes), len(nodes)))
        livecnt = np.zeros((len(nodes), len(nodes)))
        per_mol = {}
        done = 0
        for chunk_ix, chunk in zip(batched(iter(range(len(smiles))), args.batch_size),
                                   batched(iter(smiles), args.batch_size)):
            kwargs = model.tokenize(list(chunk))
            graph = FrozenGraph(model).capture(kwargs)
            mask = model.token_mask(kwargs, keep_special_tokens=False)
            dev = next(clt.parameters()).device
            m = mask.to(dev)
            with torch.no_grad():
                a0 = runner.run(kwargs, graph=graph, smiles=list(chunk))  # [L,B,T,F]
                base = {}
                for t in tgt:
                    v = a0[layers[t], :, :, latents[t]] * m
                    base[t] = v.sum(dim=1)                                 # [B]
                for si in src:
                    aj = runner.run(kwargs, graph=graph,
                                    ablate=[(int(layers[si]), int(latents[si]))],
                                    smiles=list(chunk))
                    for t in tgt:
                        if layers[t] <= layers[si]:
                            continue
                        v = (aj[layers[t], :, :, latents[t]] * m).sum(dim=1)
                        d = (base[t] - v).cpu().numpy()                    # [B]
                        acc[si, t] += np.abs(d).sum()
                        livecnt[si, t] += int((np.abs(d) > 1e-6).sum())
                        for b, gi in enumerate(chunk_ix):
                            if abs(d[b]) > 1e-6:
                                per_mol.setdefault(keep[gi], []).append(
                                    [si, t, round(float(d[b]), 5)])
            done += len(chunk)
            if done % (args.batch_size * 20) == 0:
                print(f"    {done}/{len(smiles)}", flush=True)

        n = max(len(smiles), 1)
        edges = [{"src": [int(layers[i]), int(latents[i])],
                  "dst": [int(layers[j]), int(latents[j])],
                  "mean_abs_delta": float(acc[i, j] / n),
                  "live_frac": float(livecnt[i, j] / n)}
                 for i in src for j in tgt if acc[i, j] > 0]
        edges.sort(key=lambda e: -e["mean_abs_delta"])
        print(f"{args.run} seed {sk}: {len(edges)} causal edges over {n} molecules")
        for e in edges[:6]:
            print(f"    L{e['src'][0]} #{e['src'][1]:<5} -> L{e['dst'][0]} #{e['dst'][1]:<5} "
                  f"mean |delta act| {e['mean_abs_delta']:.4f}  live on "
                  f"{e['live_frac']:.0%} of molecules")
        out[sk] = {"n_nodes": len(nodes), "n_molecules": n, "edges": edges,
                   "per_molecule": {str(k): v for k, v in per_mol.items()}}

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
