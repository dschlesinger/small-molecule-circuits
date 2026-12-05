#!/usr/bin/env python
"""Probe CLT latents against raw hidden states.

    # functional-group probes on molecules from a file
    python scripts/train_probe.py --config configs/chemberta_clt.yaml \
        --ckpt out/clt_chemberta/latest.pt --smiles data/eval.smi \
        --task functional_group --out out/clt_chemberta/probe_fg.json

    # MoleculeNet-style regression from a CSV (smiles + target columns)
    python scripts/train_probe.py --config configs/chemberta_clt.yaml \
        --ckpt out/clt_chemberta/latest.pt --smiles data/delaney.csv \
        --task regression --target-column measured_log_solubility

Prints a side-by-side comparison of `latents` vs `hidden` features and writes
the full result (including per-functional-group AUCs) as JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from molcircuits.config import load_config  # noqa: E402
from molcircuits.data.smiles import read_smiles_list  # noqa: E402
from molcircuits.eval.probes import compare_latents_vs_hidden  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--ckpt", required=True, help="trained CLT checkpoint (.pt)")
    ap.add_argument("--smiles", required=True, help=".smi/.txt/.csv of molecules to probe")
    ap.add_argument("--smiles-column", default="smiles")
    ap.add_argument("--target-column", default=None, help="numeric column for --task regression")
    ap.add_argument(
        "--task",
        default=None,
        choices=["functional_group", "scaffold", "regression"],
        help="defaults to eval.probe_task from the config",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--layer", type=int, default=None, help="-1 = all layers concatenated")
    ap.add_argument("--pooling", default=None, choices=["mean", "max", "cls"])
    ap.add_argument("--probe-type", default=None, choices=["logistic", "ridge", "mlp"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--min-count",
        type=int,
        default=20,
        help="minimum molecules per class (functional_group / scaffold tasks)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write results here as JSON")
    return ap.parse_args(argv)


def _read_csv_column(path: str, smiles_col: str, target_col: str) -> tuple[list[str], list[float]]:
    smiles, values = [], []
    delim = "\t" if path.lower().endswith(".tsv") else ","
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter=delim):
            s = (row.get(smiles_col) or "").strip()
            raw = (row.get(target_col) or "").strip()
            if not s or not raw:
                continue
            try:
                values.append(float(raw))
            except ValueError:
                continue
            smiles.append(s)
    if not smiles:
        raise ValueError(f"no usable rows in {path} (columns {smiles_col!r}/{target_col!r})")
    return smiles, values


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, args.override)
    task = args.task or cfg.eval.probe_task

    values = None
    if task == "regression":
        if not args.target_column:
            raise SystemExit("--task regression requires --target-column")
        smiles, values = _read_csv_column(args.smiles, args.smiles_column, args.target_column)
    else:
        smiles = read_smiles_list(args.smiles, args.smiles_column)
    if args.limit:
        smiles = smiles[: args.limit]
        values = values[: args.limit] if values is not None else None
    print(f"[probe] {len(smiles)} molecules, task={task}")

    model = build_model(cfg.model)
    clt, _ = load_clt_from_checkpoint(args.ckpt, device=model.device_str)

    results = compare_latents_vs_hidden(
        model,
        clt,
        smiles,
        task=task,
        values=values,
        pooling=args.pooling or cfg.eval.probe_pooling,
        layer=cfg.eval.probe_layer if args.layer is None else args.layer,
        probe_type=args.probe_type or cfg.eval.probe_type,
        test_frac=cfg.eval.probe_test_frac,
        seed=args.seed,
        max_iter=cfg.eval.probe_max_iter,
        C=cfg.eval.probe_C,
        batch_size=args.batch_size,
        min_count=args.min_count,
    )

    print()
    for name, res in results.items():
        print(res)
    payload = {k: v.to_dict() for k, v in results.items()}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\n[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
