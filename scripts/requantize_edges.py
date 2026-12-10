#!/usr/bin/env python
"""Rewrite a viz export's per-molecule edge blocks from float32 to scaled int16.

    uv run python scripts/requantize_edges.py inject_x4 inject_x2 plain_x2

Why
---
The per-molecule edge block is ``n_molecules * n_edges`` values per seed, which
for the injected runs is larger than everything else in the file put together:
``inject_x2.bin`` went from 15.0 MB to 26.2 MB when edges were packed. Base64 is
4/3 of that, and artifact hosting refuses a raw ``.bin`` and caps a single file
at 32 MiB, so the two injected runs could not be published at all.

Nothing is lost that is read. An edge value is a change in a latent's summed
activation; the UI rounds it to four decimals in the tooltip and uses only
``|v| / max|v|`` for stroke width. Storing it as int16 against a per-block scale
gives a resolution of ``max|v| / 32767`` -- for the largest block measured here
(max 8.08) that is 2.5e-4, two orders finer than anything displayed.

The float32 original stays in ``out/`` if you want it; this rewrites the copy
under ``viz/data`` in place, after a backup.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np

DT = {"i4": "<i4", "u2": "<u2", "f4": "<f4", "i2": "<i2"}
ITEMSIZE = {"i4": 4, "u2": 2, "f4": 4, "i2": 2}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--data", type=Path, default=Path("viz/data"))
    p.add_argument("--backup", type=Path, default=Path("out/viz_f32_backup"))
    p.add_argument("--no-b64", action="store_true", help="skip the base64 sidecar")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.backup.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        jp, bp = args.data / f"{run}.json", args.data / f"{run}.bin"
        D = json.loads(jp.read_text())
        raw = bp.read_bytes()
        edge_keys = [k for k in D["binary"] if k.startswith("edge_")]
        if not edge_keys:
            print(f"{run}: no edge blocks, skipped")
            continue
        if all(D["binary"][k].get("type") == "i2" for k in edge_keys):
            print(f"{run}: already int16, skipped")
            continue
        shutil.copy2(jp, args.backup / jp.name)
        shutil.copy2(bp, args.backup / bp.name)

        # Re-emit every block in its original order so offsets stay monotone.
        order = sorted(D["binary"], key=lambda k: D["binary"][k]["offset"])
        out = bytearray()
        newspec = {}
        for k in order:
            s = D["binary"][k]
            a = np.frombuffer(raw, dtype=DT[s["type"]], count=s["count"],
                              offset=s["offset"])
            if k in edge_keys:
                m = float(np.abs(a).max())
                scale = (m / 32767.0) if m > 0 else 1.0
                q = np.clip(np.rint(a / scale), -32767, 32767).astype("<i2")
                payload, typ, extra = q.tobytes(), "i2", {"scale": scale}
            else:
                payload, typ, extra = a.tobytes(), s["type"], {}
            while len(out) % 4:                       # keep 4-byte alignment
                out.append(0)
            newspec[k] = {"offset": len(out), "count": int(a.size), "type": typ, **extra}
            out.extend(payload)

        D["binary"] = newspec
        bp.write_bytes(bytes(out))
        jp.write_text(json.dumps(D, separators=(",", ":")))
        before, after = len(raw), len(out)
        print(f"{run}: {before/1e6:.1f} MB -> {after/1e6:.1f} MB "
              f"({len(edge_keys)} edge blocks quantised)")

        if not args.no_b64:
            txt = base64.b64encode(bytes(out)).decode("ascii")
            (args.data / f"{run}.b64.txt").write_text(txt)
            print(f"  b64 {len(txt)/1048576:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
