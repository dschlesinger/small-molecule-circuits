#!/usr/bin/env python
"""Predicted vs actual pEC50 on the held-out test split, one panel per circuit.

    uv run --with matplotlib python scripts/plot_calibration.py

Reads the exported viz data, so it needs no checkpoint and no GPU: the probe
coefficients and the mean-pooled activations are already in ``viz/data/*.json``.

What the figure is for
----------------------
A single Spearman number says the ranking is roughly right and nothing about
whether the predicted values are near the true ones. Plotting prediction
against truth with the x = y line drawn shows the calibration directly, and
for these circuits it is the most informative diagnostic available: the fits
come out around slope 0.32 rather than 1.0, so predictions collapse toward the
training mean, overshooting weak binders and undershooting strong ones. Mean
residual is ~0, which is why the skew is invisible in any summary statistic
that is not conditioned on potency.

Only ``split == 2`` (test) is plotted. The unblinded molecules are excluded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PT = "#8a9099"      # a molecule
FIT = "#3b6ea5"     # the linear fit
IDENT = "#b9bec6"   # x = y
INK = "#1f2328"
FAINT = "#6b7280"


def panel_data(run: str, data_dir: Path):
    """Per seed: actual and predicted pEC50 over that seed's test split."""
    D = json.loads((data_dir / f"{run}.json").read_text())
    acts = np.asarray(D["acts"], dtype=np.float64)
    y = np.asarray([m["y"] for m in D["molecules"]], dtype=np.float64)
    out = []
    for sk in sorted(D["seeds"]):
        s = D["seeds"][sk]
        te = np.where(np.asarray(s["split"]) == 2)[0]
        yhat = np.full(len(y), s["intercept"])
        for nd in s["nodes"]:
            z = (acts[:, nd["u"]] - nd["mean"]) / (nd["scale"] or 1e-12)
            yhat = yhat + nd["coef"] * z
        out.append({"run": run, "seed": sk, "k": len(s["nodes"]),
                    "y": y[te], "p": yhat[te]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", default=["aux_x10", "aux_x4"])
    ap.add_argument("--data", default="viz/data", type=Path)
    ap.add_argument("--out", default="plots/pred_vs_true_test.png", type=Path)
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    panels = [p for r in args.runs for p in panel_data(r, args.data)]
    ncol = len(panels) // len(args.runs)
    nrow = len(args.runs)
    lo = min(min(p["y"].min(), p["p"].min()) for p in panels) - 0.3
    hi = max(max(p["y"].max(), p["p"].max()) for p in panels) + 0.3

    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.8 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")
    short = {"aux_x10": "x10", "aux_x4": "x4"}
    for ax, v in zip(axes.flat, panels):
        y, p = v["y"], v["p"]
        sl, ic, _, _, _ = stats.linregress(y, p)
        r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rho = stats.spearmanr(p, y).statistic
        ax.set_facecolor("white")
        ax.set_aspect("equal", adjustable="box")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#d7dbe0")
        ax.tick_params(colors=FAINT, labelsize=8.5, length=3)
        ax.plot([lo, hi], [lo, hi], color=IDENT, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.scatter(y, p, s=9, c=PT, alpha=0.30, linewidths=0, zorder=2)
        xs = np.linspace(y.min(), y.max(), 50)
        ax.plot(xs, sl * xs + ic, color=FIT, lw=2, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{short.get(v['run'], v['run'])}  seed {v['seed']}   k={v['k']}",
                     fontsize=10, color=INK, pad=7, loc="left")
        ax.text(0.04, 0.955, f"slope {sl:.2f}\nr² {r2:.2f}\nρ {rho:.2f}",
                transform=ax.transAxes, fontsize=8.5, color=FAINT,
                va="top", family="monospace")
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted pEC50", fontsize=9.5, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("actual pEC50", fontsize=9.5, color=INK)

    handles = [
        plt.Line2D([], [], marker="o", ls="", color=PT, alpha=0.5, ms=5,
                   label="molecule (test split)"),
        plt.Line2D([], [], color=FIT, lw=2, label="linear fit"),
        plt.Line2D([], [], color=IDENT, lw=1.5, ls=(0, (4, 3)), label="x = y"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 1.035),
               ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"Predicted vs actual on the held-out test split "
                 f"— all {len(panels)} circuits",
                 x=0.006, ha="left", y=1.025, fontsize=13.5, color=INK)
    fig.text(0.006, 0.978,
             "Every fit is far flatter than x = y (slope ≈ 0.32): predictions "
             "collapse toward the mean, overshooting weak binders and "
             "undershooting strong ones.",
             ha="left", fontsize=9.8, color=FAINT)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"[plot] wrote {args.out}")

    print(f"\n{'run':<6}{'seed':>5}{'k':>4}{'slope':>8}{'r2':>7}{'rho':>7}"
          f"{'bias':>8}{'rmse':>7}{'pred sd':>9}{'act sd':>8}")
    for v in panels:
        y, p = v["y"], v["p"]
        sl, _, _, _, _ = stats.linregress(y, p)
        r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"{short.get(v['run'], v['run']):<6}{v['seed']:>5}{v['k']:>4}{sl:>8.3f}"
              f"{r2:>7.3f}{stats.spearmanr(p, y).statistic:>7.3f}"
              f"{(p - y).mean():>+8.3f}{np.sqrt(((p - y) ** 2).mean()):>7.3f}"
              f"{p.std():>9.3f}{y.std():>8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
