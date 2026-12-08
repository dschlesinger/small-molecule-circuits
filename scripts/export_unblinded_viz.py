#!/usr/bin/env python
"""Export a held-out molecule set for *inspection only* in the circuit explorer.

    python scripts/export_unblinded_viz.py \
        --base viz/data/aux_x10.json \
        --csv /path/to/test_unblinded.csv \
        --name unblind_x10 --tag unblinded

Why this is a separate script from ``export_circuit_viz.py``
------------------------------------------------------------
That script re-runs the scaffold split and **refits the probe** on whatever
molecules it is handed. Pointing it at a held-out set would therefore fit on
the held-out set, which is the one thing this export exists to avoid.

Here nothing is fitted and nothing is measured. The CLT, the union of circuit
latents, and every probe coefficient (``coef``, ``mean``, ``scale``,
``intercept``) are copied verbatim from ``--base``, which was fitted on the
training molecules. The only new numbers are the latent activations
themselves, which is what a human needs to look at in order to judge a label
by eye.

No summary statistic over these molecules is computed, printed, or stored.
"""
from __future__ import annotations

import argparse
import csv as _csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path,
                   help="an existing <name>.json from export_circuit_viz.py")
    p.add_argument("--csv", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="viz/data", type=Path)
    p.add_argument("--tag", default="unblinded")
    p.add_argument("--smiles-column", default="SMILES")
    p.add_argument("--name-column", default="Molecule_Name")
    p.add_argument("--target-column", default="pEC50")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--round", type=int, default=4)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_circuit_viz import extract_per_token, write_binary

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    rows = list(_csv.DictReader(open(args.csv, newline="", encoding="utf-8")))
    smiles = [r[args.smiles_column].strip() for r in rows]
    names = [r.get(args.name_column, "") for r in rows]
    y = [float(r[args.target_column]) for r in rows]
    print(f"[unblind] {len(smiles)} molecules from {args.csv}")

    from molcircuits.models.registry import build_model
    from molcircuits.train.trainer import load_clt_from_checkpoint

    ckpt = base["checkpoint"]
    clt, cfg = load_clt_from_checkpoint(ckpt, device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    F = clt.d_latent
    union = [(int(l), int(i)) for l, i in base["latents"]]
    union_cols = [l * F + i for l, i in union]
    print(f"[unblind] {len(union)} circuit latents, checkpoint {ckpt}")

    acts_mean, token_ids, entries = extract_per_token(
        model, clt, smiles, union_cols, args.batch_size
    )
    print(f"[unblind] {len(entries[0])} non-zero (token, latent) pairs")

    vocab = model.tokenizer.convert_ids_to_tokens(range(model.tokenizer.vocab_size))
    out = dict(base)
    out["name"] = args.name
    out["csv"] = args.csv
    out["note"] = (
        f"Held-out molecules tagged '{args.tag}', for inspection only. The circuit, "
        "the probe and every coefficient are copied from the training export; "
        "nothing here was fitted or scored on these molecules."
    )
    out["molecules"] = [
        {"s": s, "y": round(v, 4), "n": n} for s, v, n in zip(smiles, y, names)
    ]
    out["acts"] = np.round(acts_mean, args.round).tolist()
    out["vocab"] = vocab
    # every molecule carries the tag; there is no train/select/test split here
    tag_ix = 3
    for sk in out["seeds"]:
        out["seeds"][sk] = dict(out["seeds"][sk])
        out["seeds"][sk]["split"] = [tag_ix] * len(smiles)
        out["seeds"][sk].pop("scores", None)
        out["seeds"][sk].pop("verification", None)
        out["seeds"][sk].pop("refit_check", None)
    out["split_tag"] = args.tag

    args.out.mkdir(parents=True, exist_ok=True)
    out["binary"] = write_binary(args.out / f"{args.name}.bin", token_ids,
                                 entries, len(smiles))
    (args.out / f"{args.name}.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"[unblind] wrote {args.out/args.name}.json and .bin")
    print("[unblind] no statistic over these molecules was computed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
