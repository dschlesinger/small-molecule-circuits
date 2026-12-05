#!/usr/bin/env python
"""Download a SMILES corpus to a plain one-per-line text file.

The CLT trainer can stream straight from the Hub (``data.source: hf``), but a
local file is usually better on a cluster: compute nodes may have no outbound
network, and streaming the same shards on every resume wastes the login node's
bandwidth. Download once to /projectnb, train many times.

Datasets below were checked against the HuggingFace datasets-server on
2026-12-05: the names, configs and column names are real, not guessed.

Examples
--------
    # 5M ZINC molecules, the scale the paper used for proteins
    python scripts/download_smiles.py --dataset zinc -n 5000000 -o data/smiles.txt

    # small set to get moving
    python scripts/download_smiles.py --dataset moses -n 100000 -o data/smiles_small.txt

    # validate + canonicalise with RDKit and drop duplicates (slower)
    python scripts/download_smiles.py --dataset zinc -n 1000000 --canonicalize --dedup

    # a MoleculeNet probe task, written as a CSV with its labels
    python scripts/download_smiles.py --dataset bbbp -o data/bbbp.csv

    # the OpenADMET PXR activation challenge: three CSVs copied into data/pxr/
    python scripts/download_smiles.py --dataset pxr
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    """A known-good HuggingFace SMILES source.

    Two shapes of source are supported:

    * the default -- a dataset the ``datasets`` library can stream, described by
      ``hf_name`` / ``config`` / ``split`` and filtered row by row;
    * ``files`` -- a dataset published as plain CSVs in a Hub repo with no
      loading script. Those are copied verbatim into a directory (``--out`` is
      read as a directory, not a file) because the point is to keep every column
      of the original challenge file, not to distil a SMILES list out of it.
    """

    hf_name: str
    column: str
    split: str = "train"
    config: str | None = None
    approx_rows: int | None = None
    label_column: str | None = None
    note: str = ""
    # Columns to carry through when writing CSV output.
    extra_columns: tuple[str, ...] = field(default_factory=tuple)
    # Direct-CSV sources: filenames inside the Hub repo, copied as-is.
    files: tuple[str, ...] = field(default_factory=tuple)
    revision: str = "main"

    @property
    def is_labeled(self) -> bool:
        return self.label_column is not None

    @property
    def is_direct_csv(self) -> bool:
        return bool(self.files)

    def file_url(self, name: str) -> str:
        return (
            f"https://huggingface.co/datasets/{self.hf_name}/resolve/"
            f"{self.revision}/{name}"
        )


# Verified via https://datasets-server.huggingface.co/first-rows on 2026-12-05.
DATASETS: dict[str, DatasetSpec] = {
    # ---- pretraining corpora (unlabeled) --------------------------------
    "zinc": DatasetSpec(
        hf_name="sagawa/ZINC-canonicalized",
        column="smiles",
        approx_rows=22_992_522,
        note="ZINC, already RDKit-canonical. Default: biggest and cleanest.",
    ),
    "moses": DatasetSpec(
        hf_name="katielink/moses",
        column="SMILES",
        approx_rows=1_936_962,
        extra_columns=("SPLIT",),
        note="MOSES benchmark set, drug-like and heavily filtered.",
    ),
    "guacamol": DatasetSpec(
        hf_name="jxie/guacamol",
        column="text",
        approx_rows=1_591_378,
        note="GuacaMol, derived from ChEMBL. More scaffold diversity than MOSES.",
    ),
    # ---- MoleculeNet probe tasks (labeled) ------------------------------
    "bbbp": DatasetSpec(
        hf_name="scikit-fingerprints/MoleculeNet_BBBP",
        column="SMILES",
        label_column="label",
        note="Blood-brain-barrier penetration, binary.",
    ),
    "esol": DatasetSpec(
        hf_name="scikit-fingerprints/MoleculeNet_ESOL",
        column="SMILES",
        label_column="label",
        note="Aqueous solubility, regression (log mol/L).",
    ),
    "lipo": DatasetSpec(
        hf_name="scikit-fingerprints/MoleculeNet_Lipophilicity",
        column="SMILES",
        label_column="label",
        note="Octanol/water logD at pH 7.4, regression.",
    ),
    "hiv": DatasetSpec(
        hf_name="scikit-fingerprints/MoleculeNet_HIV",
        column="SMILES",
        label_column="label",
        note="HIV replication inhibition, binary and very imbalanced.",
    ),
    # ---- circuit-discovery target (direct CSV, -> a directory) -----------
    "pxr": DatasetSpec(
        hf_name="openadmet/pxr-challenge-train-test",
        column="SMILES",
        label_column="pEC50",
        approx_rows=4_139,
        files=(
            "pxr-challenge_TRAIN.csv",
            "pxr-challenge_TEST_PHASE_1_UNBLINDED.csv",
            "pxr-challenge_TEST_PHASE_2_UNBLINDED.csv",
        ),
        note=(
            "OpenADMET PXR *activation* (agonism) challenge. Target pEC50 from a "
            "dose-response curve -- NOT binding affinity. Copied verbatim to a dir."
        ),
    ),
}

PRETRAIN = [k for k, v in DATASETS.items() if not v.is_labeled]
LABELED = [k for k, v in DATASETS.items() if v.is_labeled and not v.is_direct_csv]
DIRECT = [k for k, v in DATASETS.items() if v.is_direct_csv]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        "-d",
        default="zinc",
        choices=sorted(DATASETS),
        help="which corpus to pull (default: zinc)",
    )
    p.add_argument(
        "--out",
        "-o",
        type=Path,
        default=None,
        help="output path; default data/<dataset>.txt, or .csv for labeled sets",
    )
    p.add_argument(
        "-n",
        "--limit",
        type=int,
        default=None,
        help="stop after this many molecules (default: the whole split)",
    )
    p.add_argument(
        "--split", default=None, help="override the split (default: the spec's split)"
    )
    p.add_argument(
        "--canonicalize",
        action="store_true",
        help="parse with RDKit and write the canonical SMILES (slow, ~10k/s)",
    )
    p.add_argument(
        "--drop-invalid",
        action="store_true",
        help="parse with RDKit and skip anything that fails (implied by --canonicalize)",
    )
    p.add_argument("--dedup", action="store_true", help="drop duplicate strings (holds a set in RAM)")
    p.add_argument(
        "--max-chars",
        type=int,
        default=400,
        help="skip SMILES longer than this many characters (default: 400, 0 disables)",
    )
    p.add_argument(
        "--min-chars",
        type=int,
        default=4,
        help="skip SMILES shorter than this (default: 4, drops salts and fragments)",
    )
    p.add_argument(
        "--no-streaming",
        action="store_true",
        help="download the full dataset to the HF cache first instead of streaming",
    )
    p.add_argument("--seed", type=int, default=0, help="shuffle seed when --shuffle is set")
    p.add_argument(
        "--shuffle",
        action="store_true",
        help="shuffle the stream before taking --limit (needs a buffer, uses more RAM)",
    )
    p.add_argument(
        "--shuffle-buffer", type=int, default=100_000, help="buffer size for --shuffle"
    )
    p.add_argument("--overwrite", action="store_true", help="overwrite an existing output file")
    p.add_argument("--list", action="store_true", help="print the dataset table and exit")
    return p


def print_table() -> None:
    def rows(keys: list[str], heading: str) -> None:
        print(f"\n{heading}")
        for key in keys:
            s = DATASETS[key]
            n = f"{s.approx_rows:,}" if s.approx_rows else "-"
            print(f"  {key:<10} {s.hf_name:<46} {n:>12}  {s.note}")

    rows(PRETRAIN, "Pretraining corpora (unlabeled, -> .txt):")
    rows(LABELED, "Probe tasks (labeled, -> .csv):")
    rows(DIRECT, "Direct-CSV challenge sets (-> a directory of CSVs):")
    print()


def default_out(spec: DatasetSpec, key: str) -> Path:
    if spec.is_direct_csv:
        return Path("data") / key
    return Path("data") / (f"{key}.csv" if spec.is_labeled else f"{key}.txt")


def download_direct_csv(spec: DatasetSpec, out_dir: Path, overwrite: bool) -> int:
    """Copy a Hub repo's plain CSV files into ``out_dir``, byte for byte.

    No ``datasets`` round trip: these repos have no loading script, and parsing
    then re-serialising the challenge file would silently drop columns (the
    standard-error and confidence-interval ones) and reformat the floats.
    """
    from urllib.error import HTTPError, URLError
    from urllib.request import urlopen

    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for name in spec.files:
        dest = out_dir / name
        if dest.exists() and not overwrite:
            print(f"  skip   {name}  (already there; --overwrite to replace)")
            continue
        url = spec.file_url(name)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        try:
            with urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
        except (HTTPError, URLError) as exc:
            tmp.unlink(missing_ok=True)
            sys.exit(f"failed to download {url}: {exc}")
        os.replace(tmp, dest)
        n_rows = sum(1 for _ in open(dest, encoding="utf-8")) - 1
        print(f"  wrote  {name}  ({dest.stat().st_size / 1e6:.2f} MB, {n_rows:,} rows)")
        written += 1
    return written


def load_stream(spec: DatasetSpec, split: str, streaming: bool):
    try:
        from datasets import load_dataset
    except ImportError:  # pragma: no cover
        sys.exit(
            "`datasets` is not installed.\n"
            "  pip install datasets        (or: pip install -e '.[dev]')"
        )
    kwargs = {"split": split, "streaming": streaming}
    if spec.config:
        kwargs["name"] = spec.config
    return load_dataset(spec.hf_name, **kwargs)


def get_canonicalizer(canonicalize: bool, drop_invalid: bool):
    """Return a function str -> str | None, or None if RDKit is not needed."""
    if not (canonicalize or drop_invalid):
        return None
    try:
        from rdkit import Chem, RDLogger
    except ImportError:  # pragma: no cover
        sys.exit("--canonicalize/--drop-invalid need RDKit:  pip install rdkit")
    RDLogger.DisableLog("rdApp.*")

    def fn(smi: str) -> str | None:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol) if canonicalize else smi

    return fn


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list:
        print_table()
        return 0

    spec = DATASETS[args.dataset]
    split = args.split or spec.split
    out = args.out or default_out(spec, args.dataset)

    if spec.is_direct_csv:
        print(f"dataset   : {spec.hf_name} ({len(spec.files)} CSV files, copied verbatim)")
        print(f"output    : {out}/")
        print(f"note      : {spec.note}")
        print()
        download_direct_csv(spec, out, overwrite=args.overwrite)
        print()
        print("Next:")
        print("  python scripts/find_circuits.py \\")
        print("      --ckpt clt_chemberta/ckpt_35000.pt \\")
        print(f"      --csv {out}/{spec.files[0]} --target-column {spec.label_column}")
        return 0

    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists. Pass --overwrite to replace it.")
    out.parent.mkdir(parents=True, exist_ok=True)

    want_csv = spec.is_labeled or out.suffix.lower() == ".csv"
    canon = get_canonicalizer(args.canonicalize, args.drop_invalid)

    total = args.limit or spec.approx_rows
    print(f"dataset   : {spec.hf_name} (split={split})")
    print(f"column    : {spec.column}" + (f", label={spec.label_column}" if spec.is_labeled else ""))
    print(f"target    : {total:,} molecules" if total else "target    : whole split")
    print(f"output    : {out}  ({'csv' if want_csv else 'one SMILES per line'})")
    print(f"rdkit     : {'canonicalize' if args.canonicalize else ('validate' if args.drop_invalid else 'off')}")
    print()

    ds = load_stream(spec, split, streaming=not args.no_streaming)
    if args.shuffle:
        ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    seen: set[str] = set()
    kept = skipped_len = skipped_invalid = skipped_dup = 0
    start = time.time()
    tmp = out.with_suffix(out.suffix + ".partial")

    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            writer = None
            if want_csv:
                cols = ["smiles"]
                if spec.label_column:
                    cols.append("label")
                cols.extend(c.lower() for c in spec.extra_columns)
                writer = csv.writer(fh)
                writer.writerow(cols)

            for rec in ds:
                smi = rec.get(spec.column)
                if not smi:
                    continue
                smi = smi.strip()
                if not smi:
                    continue

                if len(smi) < args.min_chars or (args.max_chars and len(smi) > args.max_chars):
                    skipped_len += 1
                    continue

                if canon is not None:
                    result = canon(smi)
                    if result is None:
                        skipped_invalid += 1
                        continue
                    smi = result

                if args.dedup:
                    if smi in seen:
                        skipped_dup += 1
                        continue
                    seen.add(smi)

                if writer is not None:
                    row = [smi]
                    if spec.label_column:
                        row.append(rec.get(spec.label_column))
                    row.extend(rec.get(c) for c in spec.extra_columns)
                    writer.writerow(row)
                else:
                    fh.write(smi + "\n")

                kept += 1
                if kept % 100_000 == 0:
                    rate = kept / max(time.time() - start, 1e-9)
                    pct = f" ({100 * kept / total:.1f}%)" if total else ""
                    print(f"  {kept:,}{pct}  {rate:,.0f}/s", flush=True)

                if args.limit and kept >= args.limit:
                    break
    except KeyboardInterrupt:
        print("\ninterrupted; keeping what was written so far", file=sys.stderr)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    os.replace(tmp, out)

    elapsed = time.time() - start
    size_mb = out.stat().st_size / 1e6
    print()
    print(f"wrote     : {kept:,} molecules to {out}  ({size_mb:,.1f} MB, {elapsed:,.0f}s)")
    if skipped_len:
        print(f"skipped   : {skipped_len:,} outside [{args.min_chars}, {args.max_chars}] chars")
    if skipped_invalid:
        print(f"skipped   : {skipped_invalid:,} unparseable by RDKit")
    if skipped_dup:
        print(f"skipped   : {skipped_dup:,} duplicates")
    if args.limit and kept < args.limit:
        print(f"note      : split ran out before reaching --limit {args.limit:,}")

    if not spec.is_labeled:
        print()
        print("Next:")
        print(f"  python scripts/train_clt.py --config configs/chemberta_clt.yaml \\")
        print(f"      --override data.path={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
