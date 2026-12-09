#!/usr/bin/env python
"""Train a cross-layer transcoder (or the PLT baseline) on a frozen SMILES model.

    python scripts/train_clt.py --config configs/chemberta_clt.yaml
    python scripts/train_clt.py --config configs/chemberta_plt.yaml
    python scripts/train_clt.py --config configs/smoke_cpu.yaml            # CPU, ~20s
    python scripts/train_clt.py --config configs/chemberta_clt.yaml \
        --override train.steps=1000 --override clt.k=32 --resume out/clt_chemberta/latest.pt
    python scripts/train_clt.py --config configs/chemberta_clt.yaml --latent-inject

``--latent-inject`` (default feature set: mw len log_len inv_len) hands the decoder those
per-molecule scalars directly, so latents are not spent re-deriving length or
mass; see molcircuits.data.features.

Any config field can be set with ``--override dotted.path=value``; values are
parsed with YAML rules, so ``null``, ``true``, ``3``, ``1e-4`` and ``[0,1]`` all
work. Unknown paths fail loudly rather than being silently ignored.
"""

from __future__ import annotations

import argparse
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from molcircuits.config import load_config  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True, help="path to a YAML config")
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted-path config override, repeatable (e.g. train.steps=1000)",
    )
    ap.add_argument(
        "--resume",
        default=None,
        help="checkpoint to resume from; 'auto' picks out_dir/latest.pt if present",
    )
    ap.add_argument(
        "--latent-inject",
        nargs="*",
        default=None,
        metavar="FEATURE",
        help=(
            "give the decoder these per-molecule scalars for free, as always-on "
            "channels outside the TopK budget (shorthand for clt.inject_features). "
            "Bare --latent-inject means 'mw len log_len inv_len'; --latent-inject "
            "none turns injection off. Available: mw, log_mw, len, log_len, "
            "inv_len, n_chars, heavy, logp, tpsa, rings."
        ),
    )
    ap.add_argument("--print-config", action="store_true", help="print the config and exit")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, args.override)

    if args.latent_inject is not None:
        from molcircuits.data.features import DEFAULT_INJECT, resolve_feature_names

        names = args.latent_inject or DEFAULT_INJECT
        cfg.clt.inject_features = resolve_feature_names(names)

    if args.print_config:
        print(cfg)
        return 0

    from molcircuits.train.trainer import build_everything

    trainer = build_everything(cfg)

    resume = args.resume
    if resume == "auto":
        candidate = os.path.join(cfg.train.out_dir, "latest.pt")
        resume = candidate if os.path.exists(candidate) else None
    if resume:
        trainer.load_checkpoint(resume)

    trainer.train()
    print(f"[done] checkpoints and metrics in {cfg.train.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
