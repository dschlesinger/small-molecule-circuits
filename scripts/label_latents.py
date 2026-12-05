#!/usr/bin/env python
"""Label CLT latents by functional-group enrichment, and check SMILES invariance.

    python scripts/label_latents.py --config configs/chemberta_clt.yaml \
        --ckpt out/clt_chemberta/latest.pt --smiles data/eval.smi \
        --out out/clt_chemberta/latent_labels.json

For every latent this finds the top-N maximally activating molecules and tests
each RDKit SMARTS functional group for enrichment against the background
frequency (one-sided Fisher exact). It also runs the canonical-SMILES invariance
check: latents that track chemistry rather than string formatting should give
nearly the same activations for randomized re-writings of the same molecule.

Add ``--replacement`` to also score the replacement model (MLM loss recovered).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from molcircuits.config import load_config  # noqa: E402
from molcircuits.data.smiles import read_smiles_list  # noqa: E402
from molcircuits.eval.latent_labels import (  # noqa: E402
    canonical_invariance,
    label_latents,
    molecule_latent_activations,
)
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--smiles-column", default="smiles")
    ap.add_argument("--limit", type=int, default=None, help="molecules to scan")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--max-latents", type=int, default=None, help="scan only the first N latents")
    ap.add_argument("--top-n", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-invariance", action="store_true")
    ap.add_argument("--invariance-molecules", type=int, default=256)
    ap.add_argument("--replacement", action="store_true", help="also score the replacement model")
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, args.override)

    smiles = read_smiles_list(args.smiles, args.smiles_column)
    limit = args.limit or cfg.eval.n_label_molecules
    if limit:
        smiles = smiles[:limit]
    print(f"[label] {len(smiles)} molecules")

    model = build_model(cfg.model)
    clt, _ = load_clt_from_checkpoint(args.ckpt, device=model.device_str)

    acts = molecule_latent_activations(model, clt, smiles, batch_size=args.batch_size)
    latents = range(min(args.max_latents, clt.d_latent)) if args.max_latents else None

    labels = label_latents(
        model,
        clt,
        smiles,
        layers=args.layers,
        latents=latents,
        top_n=args.top_n or cfg.eval.top_n_molecules,
        min_enrichment=cfg.eval.min_enrichment,
        max_pvalue=cfg.eval.max_pvalue,
        activations=acts,
    )
    total_scanned = (len(args.layers) if args.layers else clt.n_layers) * (
        min(args.max_latents, clt.d_latent) if args.max_latents else clt.d_latent
    )
    print(
        f"[label] {len(labels)} / {total_scanned} latents got a functional-group label "
        f"(enrichment >= {cfg.eval.min_enrichment}, p <= {cfg.eval.max_pvalue})"
    )
    for lab in labels[:20]:
        e = lab.enrichments[0]
        print(
            f"  L{lab.layer} #{lab.latent:<6} {e['group']:<18} "
            f"enrich={e['enrichment']:.1f}x  p={e['p_value']:.2e}  "
            f"top={lab.top_smiles[0] if lab.top_smiles else '-'}"
        )

    payload: dict = {
        "n_molecules": len(smiles),
        "n_labelled": len(labels),
        "n_scanned": total_scanned,
        "labels": [lab.to_dict() for lab in labels],
    }

    if not args.no_invariance:
        inv = canonical_invariance(
            model, clt, smiles[: args.invariance_molecules], batch_size=args.batch_size
        )
        payload["invariance"] = inv
        print(
            f"[label] canonical-SMILES invariance: cosine={inv['cosine_mean']:.3f}  "
            f"jaccard={inv['jaccard_mean']:.3f}  (1.0 = perfectly invariant)"
        )

    if args.replacement:
        from molcircuits.eval.replacement import evaluate_replacement

        res = evaluate_replacement(
            model,
            clt,
            smiles,
            batch_size=cfg.train.batch_size,
            max_sequences=cfg.eval.n_eval_sequences,
            mask_prob=cfg.eval.mlm_mask_prob,
        )
        payload["replacement"] = res.to_dict()
        print(f"[label] replacement model: {res}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"[label] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
