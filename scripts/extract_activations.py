#!/usr/bin/env python
"""Optional: pre-cache MLP activations to disk as .npy shards.

Training reads activations straight from the frozen model by default, which is
usually fine (the model is small relative to the transcoder). Pre-caching pays
off when you sweep many transcoder hyperparameters over the same corpus, or when
the GPU node and the data node are different machines.

    python scripts/extract_activations.py --config configs/chemberta_clt.yaml \
        --out activations/chemberta --tokens 50000000 --shard-tokens 2000000

Each shard is a float16 array of shape ``[2, L, n_tokens, d]`` -- index 0 holds
MLP inputs, index 1 holds MLP outputs -- readable with
:class:`molcircuits.data.activations.ShardedActivationSource`.

Disk cost: ``2 * L * n_tokens * d * 2 bytes``. For ChemBERTa (L=3, d=768) that is
about 9.2 KB per token, i.e. ~9.2 GB per million tokens. Budget accordingly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from molcircuits.config import load_config  # noqa: E402
from molcircuits.data.smiles import build_smiles_stream  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", required=True, help="output directory for shards")
    ap.add_argument("--tokens", type=int, default=10_000_000, help="total tokens to extract")
    ap.add_argument("--shard-tokens", type=int, default=2_000_000, help="tokens per shard")
    ap.add_argument("--batch-size", type=int, default=None, help="sequences per forward pass")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, args.override)
    os.makedirs(args.out, exist_ok=True)

    model = build_model(cfg.model)
    stream = build_smiles_stream(cfg.data)
    it = iter(stream)
    batch_size = int(args.batch_size or cfg.train.batch_size)
    np_dtype = np.float16 if args.dtype == "float16" else np.float32

    L, d = model.n_layers, model.d_model
    print(
        f"[extract] {model.describe()}\n"
        f"[extract] target {args.tokens:,} tokens in shards of {args.shard_tokens:,} "
        f"-> {args.out}",
        flush=True,
    )

    total = 0
    shard_idx = 0
    manifest: list[dict] = []
    buf_x: list[np.ndarray] = []
    buf_y: list[np.ndarray] = []
    buf_n = 0

    def flush() -> None:
        nonlocal shard_idx, buf_x, buf_y, buf_n
        if buf_n == 0:
            return
        x = np.concatenate(buf_x, axis=1)
        y = np.concatenate(buf_y, axis=1)
        arr = np.stack([x, y], axis=0)  # [2, L, n, d]
        path = os.path.join(args.out, f"shard_{shard_idx:05d}.npy")
        np.save(path, arr)
        manifest.append({"path": os.path.basename(path), "tokens": int(arr.shape[2])})
        print(f"[extract] wrote {path}  tokens={arr.shape[2]:,}", flush=True)
        shard_idx += 1
        buf_x, buf_y, buf_n = [], [], 0

    with torch.no_grad():
        while total < args.tokens:
            seqs = []
            for s in it:
                seqs.append(s)
                if len(seqs) >= batch_size:
                    break
            if not seqs:
                print("[extract] SMILES source exhausted", flush=True)
                break
            io = model.mlp_io(seqs, max_length=cfg.model.max_length)
            x, y = io.flat_tokens()
            if x.shape[1] == 0:
                continue
            buf_x.append(x.to(torch.float32).cpu().numpy().astype(np_dtype))
            buf_y.append(y.to(torch.float32).cpu().numpy().astype(np_dtype))
            buf_n += x.shape[1]
            total += x.shape[1]
            if buf_n >= args.shard_tokens:
                flush()
            if total % (batch_size * 100) < batch_size:
                print(f"[extract] {total:,} / {args.tokens:,} tokens", flush=True)
    flush()

    meta = {
        "model": cfg.model.hf_id,
        "model_name": cfg.model.name,
        "n_layers": L,
        "d_model": d,
        "dtype": args.dtype,
        "total_tokens": total,
        "layout": "[2, L, n_tokens, d]; index 0 = MLP inputs, 1 = MLP outputs",
        "shards": manifest,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[done] {total:,} tokens across {shard_idx} shard(s) in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
