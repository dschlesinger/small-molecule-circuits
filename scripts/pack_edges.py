"""Pack per-molecule frozen-graph edges into the viz binary.

Edges are measured as in ``frozen_edges.py``: attention patterns and LayerNorm
denominators pinned by ``FrozenGraph``, the source latent ablated inside a
``LatentReplacementRunner`` pass, and the target latent's change in activation
read off. That is the edge Anthropic defines, with the OV circuit in the path.

Unblinded molecules
-------------------
Edges ARE computed for unblinded molecules, because the UI exists so the held
out set can be judged by eye and a blank graph there would defeat it. This is
the same treatment their activations already get. Nothing is *measured* from
them: every aggregate written here -- mean strength, live fraction -- is
computed on train, select and test only, and the UI says so.

Writes ``edge_val`` per seed as float32 ``[n_molecules * n_edges]``, appended to
the existing binary; the JSON gains ``seeds[k].edges`` describing the pairs.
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
    "inject_x2": "out/clt_inject_x2",
    "inject_x4": "out/clt_inject_x4/ckpt_150000.pt",
    "plain_x1": "out/clt_x1",
    "plain_x2": "out/clt_x2",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, choices=sorted(CKPT))
    p.add_argument("--viz-dir", default="viz/data")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    jpath = os.path.join(args.viz_dir, f"{args.run}.json")
    bpath = os.path.join(args.viz_dir, f"{args.run}.bin")
    D = json.load(open(jpath))
    buf = bytearray(open(bpath, "rb").read())
    n_mol = len(D["molecules"])

    clt, cfg = load_clt_from_checkpoint(CKPT[args.run], device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    runner = LatentReplacementRunner(model, clt)
    dev = next(clt.parameters()).device
    L_REAL = int(clt.n_layers)
    inj_names = list(getattr(clt, "inject_features", []) or [])
    if inj_names:
        print(f"  injected channels at pseudo-layer L{L_REAL}: "
              f"{', '.join(inj_names)} (sources only)", flush=True)

    smiles = [m["s"] for m in D["molecules"]]

    for sk in sorted(D["seeds"]):
        s = D["seeds"][sk]
        nodes = s["nodes"]
        layers = np.array([n["layer"] for n in nodes])
        latents = np.array([n["latent"] for n in nodes])
        # Nodes at pseudo-layer L_REAL are injected channels, not latents. They
        # are always-on decoder terms, so they can be SOURCES (ablate the channel
        # and every layer's reconstruction changes) but never TARGETS -- they
        # have no encoder, so nothing upstream can move them. A plain
        # ``layers[i] < layers[j]`` would get this exactly backwards and make
        # them targets of everything.
        is_inj = layers == L_REAL
        pairs = [(i, j) for i in range(len(nodes)) for j in range(len(nodes))
                 if not is_inj[j] and (is_inj[i] or layers[i] < layers[j])]
        if not pairs:
            s["edges"] = []
            print(f"  seed {sk}: single-layer circuit, no edges", flush=True)
            continue

        vals = np.zeros((n_mol, len(pairs)), dtype=np.float32)
        pair_ix = {p: k for k, p in enumerate(pairs)}
        srcs = sorted({i for i, _ in pairs})
        done = 0
        for ix_chunk, sm_chunk in zip(batched(iter(range(n_mol)), args.batch_size),
                                      batched(iter(smiles), args.batch_size)):
            ix_chunk, sm_chunk = list(ix_chunk), list(sm_chunk)
            kwargs = model.tokenize(sm_chunk)
            graph = FrozenGraph(model).capture(kwargs)
            m = model.token_mask(kwargs, keep_special_tokens=False).to(dev)
            with torch.no_grad():
                a0 = runner.run(kwargs, graph=graph, smiles=sm_chunk)
                base = {j: (a0[layers[j], :, :, latents[j]] * m).sum(dim=1)
                        for j in range(len(nodes)) if not is_inj[j]}
                for i in srcs:
                    aj = runner.run(kwargs, graph=graph,
                                    ablate=[(int(layers[i]), int(latents[i]))],
                                    smiles=sm_chunk)
                    for j in base:
                        if (i, j) not in pair_ix:
                            continue
                        v = (aj[layers[j], :, :, latents[j]] * m).sum(dim=1)
                        d = (base[j] - v).cpu().numpy()
                        vals[ix_chunk, pair_ix[(i, j)]] = d
            done += len(sm_chunk)
            if done % (args.batch_size * 20) == 0:
                print(f"    seed {sk}: {done}/{n_mol}", flush=True)

        # Aggregates are computed WITHOUT the unblinded split.
        split = np.asarray(s["split"])
        ok = split != 3
        mean_abs = np.abs(vals[ok]).mean(0)
        live = (np.abs(vals[ok]) > 1e-6).mean(0)

        off = len(buf)
        buf.extend(vals.reshape(-1).tobytes())
        D["binary"][f"edge_{sk}"] = {"offset": off, "count": int(vals.size),
                                     "type": "f4"}
        s["edges"] = [{"s": int(i), "t": int(j),
                       "mean": round(float(mean_abs[k]), 5),
                       "live": round(float(live[k]), 4)}
                      for k, (i, j) in enumerate(pairs)]
        print(f"  seed {sk}: {len(pairs)} edges, {vals.size * 4 / 1e6:.1f} MB, "
              f"strongest {mean_abs.max():.3f}", flush=True)

    D["edge_note"] = ("Edges are measured under FrozenGraph: attention patterns and "
                      "LayerNorm denominators pinned to the clean pass, the source "
                      "latent ablated, the target's change in activation read off. "
                      "Shown per molecule for every split; mean and live fraction "
                      "exclude the unblinded set.")
    with open(bpath, "wb") as fh:
        fh.write(bytes(buf))
    with open(jpath, "w") as fh:
        json.dump(D, fh, separators=(",", ":"))
    print(f"wrote {bpath} ({len(buf) / 1e6:.1f} MB) and {jpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
