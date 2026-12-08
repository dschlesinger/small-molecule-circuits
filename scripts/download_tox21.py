#!/usr/bin/env python
"""Download the MoleculeNet Tox21 panel and report how sparse it actually is.

    python scripts/download_tox21.py --out data/tox21

Writes three things into ``--out``:

* ``tox21.csv``           -- the raw MoleculeNet file, 7831 molecules x 12 assays.
* ``tox21_complete.csv``  -- only molecules with all 12 assays measured.
* ``tox21_sparsity.json`` -- the coverage/imbalance numbers printed below.

Why the complete-case file exists
---------------------------------
The full matrix is **82.9% dense**: every assay is missing between 7% and 26%
of molecules, and only 39% of molecules have the whole panel. That is fine for
single-task work -- ``find_circuits.py`` drops rows with a blank target, so each
assay just runs on the molecules it has -- but it is *not* fine for comparing
circuits across assays, because each assay would then be fitted on a different
molecule set and any difference between circuits could just be the split.

``tox21_complete.csv`` is the subset where all 12 assays share identical
molecules, which is what the cross-assay comparison needs.

The real catch is class imbalance, not sparsity
-----------------------------------------------
Actives run 2.9%--16.2% depending on the assay; ``NR-PPAR-gamma`` has 186
positives in 6450 measured molecules. A probe fitted there is chasing a
handful of compounds, so read its circuit with far more suspicion than a
regression circuit of the same nominal size. The per-assay active counts are
printed and stored so this is impossible to forget.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
import urllib.request
from collections import Counter
from pathlib import Path

#: MoleculeNet's Tox21. The old ``deepchem.s3-us-west-1`` bucket is gone (it
#: now returns a NoSuchBucket XML body with HTTP 200-ish framing, which silently
#: becomes a corrupt .gz), so this points at the current ``deepchemdata`` bucket.
URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/tox21.csv.gz"

SMILES_COL = "smiles"
ID_COL = "mol_id"

#: The 12 assays, in MoleculeNet's column order. NR- = nuclear receptor panel,
#: SR- = stress response panel.
TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", default="data/tox21", type=Path)
    p.add_argument("--url", default=URL)
    p.add_argument("--force", action="store_true", help="re-download even if present")
    p.add_argument("--no-complete", action="store_true",
                   help="skip writing the complete-case subset")
    return p.parse_args(argv)


def download(url: str, dest: Path) -> None:
    print(f"[tox21] GET {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "molcircuits-dataset-fetch"})
    with urllib.request.urlopen(req, timeout=120) as fh:
        raw = fh.read()
    print(f"[tox21] {len(raw)} bytes")
    # The dead bucket returns an XML error page with a 200, which gunzips into
    # garbage several steps later. Fail here instead, with the server's words.
    if raw[:2] != b"\x1f\x8b":
        head = raw[:200].decode("utf-8", "replace")
        raise RuntimeError(
            f"{url} did not return gzip data. First bytes:\n{head}\n"
            "The MoleculeNet mirror has moved before; pass a working one with --url."
        )
    text = gzip.decompress(raw).decode("utf-8")
    dest.write_text(text, encoding="utf-8")
    print(f"[tox21] wrote {dest}")


def summarize(rows: list[dict], tasks: list[str]) -> dict:
    n, t = len(rows), len(tasks)
    cells = n * t
    per_task: dict[str, dict] = {}
    per_mol = Counter()
    filled = 0
    for task in tasks:
        measured = actives = 0
        for i, row in enumerate(rows):
            v = (row.get(task) or "").strip()
            if not v:
                continue
            measured += 1
            filled += 1
            per_mol[i] += 1
            try:
                if float(v) == 1.0:
                    actives += 1
            except ValueError:
                pass
        per_task[task] = {
            "measured": measured,
            "coverage": measured / n if n else 0.0,
            "actives": actives,
            "active_rate": actives / measured if measured else 0.0,
        }
    hist = Counter(per_mol[i] for i in range(n))
    return {
        "n_molecules": n,
        "n_tasks": t,
        "cells": cells,
        "measurements": filled,
        "density": filled / cells if cells else 0.0,
        "per_task": per_task,
        "tasks_per_molecule": {str(k): hist[k] for k in sorted(hist)},
        "n_complete_cases": hist.get(t, 0),
    }


def print_summary(s: dict) -> None:
    print()
    print(f"molecules {s['n_molecules']}   tasks {s['n_tasks']}   "
          f"matrix cells {s['cells']}")
    print(f"measurements present {s['measurements']}  "
          f"({s['density']:.1%} dense, {1 - s['density']:.1%} missing)")
    print()
    print(f"{'task':<16}{'measured':>9}{'coverage':>10}{'actives':>9}{'% active':>10}")
    for task, d in s["per_task"].items():
        print(f"{task:<16}{d['measured']:>9}{d['coverage']:>9.1%}"
              f"{d['actives']:>9}{d['active_rate']:>9.1%}")
    print()
    print("tasks measured per molecule:")
    for k, v in s["tasks_per_molecule"].items():
        print(f"  {k:>2}: {v:>5} molecules ({v / s['n_molecules']:.1%})")
    print()
    print(f"complete cases (all {s['n_tasks']} assays): {s['n_complete_cases']} "
          f"({s['n_complete_cases'] / s['n_molecules']:.1%})")
    rarest = min(s["per_task"].items(), key=lambda kv: kv[1]["actives"])
    print(f"\nrarest positive class: {rarest[0]} with {rarest[1]['actives']} actives "
          f"({rarest[1]['active_rate']:.1%}). Circuits from that assay rest on "
          "very few molecules.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_csv = out / "tox21.csv"

    if raw_csv.exists() and not args.force:
        print(f"[tox21] {raw_csv} exists; use --force to re-download")
    else:
        download(args.url, raw_csv)

    with open(raw_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"{raw_csv} is empty")
    header = list(rows[0])
    tasks = [c for c in header if c not in (SMILES_COL, ID_COL)]
    missing = [t for t in TASKS if t not in tasks]
    if missing:
        print(f"[tox21] warning: expected assays absent from the file: {missing}")
    if SMILES_COL not in header:
        raise RuntimeError(f"{raw_csv} has no {SMILES_COL!r} column; found {header}")

    summary = summarize(rows, tasks)
    print_summary(summary)

    if not args.no_complete:
        complete = [r for r in rows
                    if all((r.get(t) or "").strip() for t in tasks)]
        dest = out / "tox21_complete.csv"
        with open(dest, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            w.writerows(complete)
        print(f"\n[tox21] wrote {dest}  ({len(complete)} molecules, all {len(tasks)} assays)")
        summary["complete_case_file"] = str(dest)

    summary["source_url"] = args.url
    summary["tasks"] = tasks
    (out / "tox21_sparsity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[tox21] wrote {out / 'tox21_sparsity.json'}")

    print("\nnext:")
    print(f"  python scripts/find_circuits.py --dataset tox21 --target-column SR-MMP \\")
    print(f"      --ckpt clt_aux_x10/clt_aux_x10/ckpt_150000.pt --out out/tox21_srmmp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
