#!/usr/bin/env python
"""Export a circuit run to JSON + binary for the circuit explorer UI (``viz/``).

    python scripts/export_circuit_viz.py \
        --runs out/pxr_aux_x10_seed0 out/pxr_aux_x10_seed1 ... \
        --name aux_x10 --out viz/data

All ``--runs`` must share one checkpoint: latent activations are computed once
and reused across seeds, and latent index 2257 means a different thing in a
different dictionary. The script refuses a mismatch rather than mixing them.

Two files come out
------------------
``<name>.json``  metadata, the molecule list, the mean-pooled activation matrix,
                 each seed's fitted probe, the latent-to-latent edge weights.
``<name>.bin``   per-token data, which is far too big for JSON: the tokenisation
                 of every molecule, and every (token, latent) activation.

Why per-token at all
--------------------
The probe eats *mean-pooled* latents, so pooling is where the position
information goes to die. But the model is reading a tokenised SMILES, and a
latent labelled "ketone" is only interesting if it fires **on the ketone**. The
graph view needs (latent, token position) nodes, which means per-token
activations, which means ~4139 x 64 x 34 numbers. Stored densely in JSON that
is hundreds of megabytes of ASCII; stored sparsely in binary it is a few MB,
because TopK with k=16 over 3840 latents leaves most cells empty.

Edges
-----
``edges`` holds the direct residual path between circuit latents::

    w(src=(ls,i) -> tgt=(lt,j)) = sum_{m=ls}^{lt-1} W_dec[m][ls][i] . W_enc[lt][:,j]

i.e. how much latent *i* writing into the residual stream moves latent *j*'s
pre-activation. This is weights only. It ignores attention mixing across token
positions and ignores LayerNorm, so it is the linearised graph, not a measured
causal one -- the same caveat that makes the propagated-ablation check in
``find_circuits.py`` worth reading before trusting any of it.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)


def _load_find_circuits():
    import importlib.util

    path = os.path.join(_SCRIPTS, "find_circuits.py")
    spec = importlib.util.spec_from_file_location("_fc_for_export", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    p.add_argument("--name", required=True, help="output basename, e.g. aux_x10")
    p.add_argument("--out", default="viz/data", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--round", type=int, default=4)
    p.add_argument("--name-column", default="Molecule Name")
    p.add_argument(
        "--csv",
        default=None,
        help="score a different molecule set than the runs were fitted on, e.g. a "
        "held-out challenge set. The circuit, the probe and the latent indices all "
        "come from --runs unchanged; only the molecules differ.",
    )
    p.add_argument("--smiles-column", default=None)
    p.add_argument(
        "--extra-csv",
        default=None,
        help="append a held-out molecule set to the molecule list, tagged with "
        "--extra-tag. These molecules take no part in the scaffold split and no "
        "part in fitting the probe; their latent activations are computed so "
        "they can be inspected, and nothing else about them is measured.",
    )
    p.add_argument("--extra-tag", default="unblinded")
    p.add_argument("--extra-smiles-column", default="SMILES")
    p.add_argument("--extra-name-column", default="Molecule_Name")
    p.add_argument(
        "--split-tag",
        default=None,
        help="mark every molecule with this split name instead of the per-seed "
        "train/select/test split, for a set that has no such split.",
    )
    p.add_argument("--no-tokens", action="store_true",
                   help="skip the per-token binary (JSON only, much faster)")
    return p.parse_args(argv)


def read_names(csv_path: str, smiles_col: str, name_col: str) -> dict[str, str]:
    import csv as _csv

    out: dict[str, str] = {}
    try:
        with open(csv_path, newline="", encoding="utf-8") as fh:
            reader = _csv.DictReader(fh)
            if reader.fieldnames is None or name_col not in reader.fieldnames:
                return out
            for row in reader:
                s = (row.get(smiles_col) or "").strip()
                n = (row.get(name_col) or "").strip()
                if s and n:
                    out.setdefault(s, n)
    except OSError:
        pass
    return out


def extract_per_token(model, clt, smiles, union_cols, batch_size, log=print,
                      inject_names=None):
    """Mean-pooled matrix plus sparse per-token activations for the union latents.

    Returns ``(mean_pooled[N, U], token_ids[list], entries[list])`` where each
    entry is ``(molecule, token_pos, u, value)`` for every non-zero activation
    of a union latent. ``token_ids`` excludes special tokens, matching the
    activations, so position *t* in both refers to the same atom.

    Injected channels
    -----------------
    A column whose layer index is ``L`` (one past the last real layer) is an
    injected channel, not a latent. It has no encoder and never passes through
    TopK: the decode adds ``W_inject^l u`` at **every** token, so its per-token
    activation is its per-molecule value repeated across the sequence. That is
    what gets written here, which makes the mean-pooled column reproduce the
    value exactly and makes the channel show up in the graph as the always-on
    row it actually is.
    """
    import torch

    from molcircuits.data.smiles import batched

    L, F = clt.n_layers, clt.d_latent
    inject_names = list(inject_names or [])
    n_inj = len(inject_names)
    n, U = len(smiles), len(union_cols)
    layer_of = np.asarray([c // F for c in union_cols])
    idx_of = np.asarray([c % F for c in union_cols])
    is_inj = layer_of == L
    lat_pos = np.flatnonzero(~is_inj)
    inj_pos = np.flatnonzero(is_inj)
    if inj_pos.size and not n_inj:
        raise ValueError("union contains pseudo-layer columns but no inject_names given")
    lat_layer, lat_idx = layer_of[lat_pos], idx_of[lat_pos]
    inj_feat = idx_of[inj_pos]

    mean_pooled = np.zeros((n, U), dtype=np.float32)
    token_ids: list[list[int]] = []
    ent_mol: list[int] = []
    ent_tok: list[int] = []
    ent_u: list[int] = []
    ent_val: list[float] = []

    dev = next(clt.parameters()).device
    off = 0
    t0 = time.time()
    for chunk in batched(iter(smiles), batch_size):
        kwargs = model.tokenize(chunk)
        io = model.mlp_io(kwargs, keep_special_tokens=False)
        Ld, B, T, d = io.inputs.shape
        with torch.no_grad():
            acts, _ = clt.encode(io.inputs.reshape(Ld, B * T, d).to(dev, torch.float32))
        acts = acts.reshape(Ld, B, T, -1)
        mask = io.mask.to(dev)  # [B, T]
        m = mask.unsqueeze(0).unsqueeze(-1).to(acts.dtype)
        mp = (acts * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)  # [L, B, F]
        flat = mp.permute(1, 0, 2).reshape(B, L * F).cpu().numpy()
        u_vals = None
        if inj_pos.size:
            # Special tokens kept, matching how the CLT was fed in training.
            from molcircuits.data.features import molecule_features

            n_tok_full = model.token_mask(kwargs).sum(dim=1).cpu()
            u_vals = molecule_features(
                list(chunk), inject_names, n_tokens=n_tok_full
            ).to(dev, acts.dtype)  # [B, n_inj]
        for k, c in enumerate(union_cols):
            if is_inj[k]:
                mean_pooled[off : off + B, k] = u_vals[:, idx_of[k]].cpu().numpy()
            else:
                mean_pooled[off : off + B, k] = flat[:, c]

        # [B, T, U] -- only the union latents, zeroed outside the real tokens
        sel = torch.zeros(U, B, T, dtype=acts.dtype, device=acts.device)
        if lat_pos.size:
            sel[lat_pos] = acts[lat_layer, :, :, lat_idx]
        if inj_pos.size:
            # constant along T: injection is added at every token
            sel[inj_pos] = u_vals[:, inj_feat].T[:, :, None].expand(len(inj_pos), B, T)
        sel = sel.permute(1, 2, 0)  # [B, T, U]
        sel = sel.masked_fill(~mask.unsqueeze(-1), 0.0)
        nz = torch.nonzero(sel > 0, as_tuple=False).cpu().numpy()
        vals = sel[sel > 0].detach().cpu().numpy()
        # ``t`` indexes the *padded* sequence, but ``token_ids`` below is
        # compacted by ``mask``. Those two coordinate systems differ by the
        # number of masked positions before ``t`` -- one for the leading [CLS]
        # on every molecule here, which silently shifted every activation one
        # token to the right in the viewer and in every label derived from it.
        # Map padded -> compacted explicitly so position t means the same atom
        # in both arrays.
        compact_ix = (mask.int().cumsum(dim=1) - 1).cpu().numpy()  # [B, T]
        for (b, t, u), v in zip(nz, vals):
            ent_mol.append(off + int(b))
            ent_tok.append(int(compact_ix[b, t]))
            ent_u.append(int(u))
            ent_val.append(float(v))

        ids = io.input_ids
        for b in range(B):
            keep = mask[b].cpu().numpy().astype(bool)
            row = ids[b].cpu().numpy() if ids is not None else np.zeros(T, dtype=np.int64)
            token_ids.append([int(x) for x in row[keep]])

        off += B
        if off % (batch_size * 20) == 0:
            log(f"    per-token {off}/{n}  ({time.time() - t0:.0f}s, "
                f"{len(ent_mol)} nonzero so far)")
    return mean_pooled, token_ids, (ent_mol, ent_tok, ent_u, ent_val)


def write_binary(dest: Path, token_ids, entries, n_mol: int) -> dict:
    """Pack tokens and sparse activations into one little-endian binary blob.

    Layout, in order, each section 4-byte aligned:
      tok_off   Int32   [n_mol + 1]   start of each molecule's token run
      tok_ids   Uint16  [total]       vocabulary ids, specials already dropped
      act_off   Int32   [n_mol + 1]   start of each molecule's entry run
      act_tok   Uint16  [n_entries]   token position within the molecule
      act_u     Uint16  [n_entries]   index into `latents`
      act_val   Float32 [n_entries]   the activation
    """
    ent_mol, ent_tok, ent_u, ent_val = entries
    order = np.argsort(np.asarray(ent_mol, dtype=np.int64), kind="stable")
    a_mol = np.asarray(ent_mol, dtype=np.int64)[order]
    a_tok = np.asarray(ent_tok, dtype=np.uint16)[order]
    a_u = np.asarray(ent_u, dtype=np.uint16)[order]
    a_val = np.asarray(ent_val, dtype=np.float32)[order]

    tok_off = np.zeros(n_mol + 1, dtype=np.int32)
    for i, row in enumerate(token_ids):
        tok_off[i + 1] = tok_off[i] + len(row)
    tok_flat = np.concatenate(
        [np.asarray(r, dtype=np.uint16) for r in token_ids]
    ) if token_ids else np.zeros(0, dtype=np.uint16)

    act_off = np.zeros(n_mol + 1, dtype=np.int32)
    counts = np.bincount(a_mol, minlength=n_mol)
    act_off[1:] = np.cumsum(counts)

    with open(dest, "wb") as fh:
        fh.write(tok_off.astype("<i4").tobytes())
        fh.write(tok_flat.astype("<u2").tobytes())
        if tok_flat.nbytes % 4:
            fh.write(b"\x00" * (4 - tok_flat.nbytes % 4))
        fh.write(act_off.astype("<i4").tobytes())
        fh.write(a_tok.astype("<u2").tobytes())
        fh.write(a_u.astype("<u2").tobytes())
        fh.write(a_val.astype("<f4").tobytes())

    pad = (4 - tok_flat.nbytes % 4) % 4
    base = 0
    layout = {}
    layout["tok_off"] = {"offset": base, "count": n_mol + 1, "type": "i4"}
    base += (n_mol + 1) * 4
    layout["tok_ids"] = {"offset": base, "count": int(tok_flat.size), "type": "u2"}
    base += tok_flat.nbytes + pad
    layout["act_off"] = {"offset": base, "count": n_mol + 1, "type": "i4"}
    base += (n_mol + 1) * 4
    layout["act_tok"] = {"offset": base, "count": int(a_tok.size), "type": "u2"}
    base += a_tok.nbytes
    layout["act_u"] = {"offset": base, "count": int(a_u.size), "type": "u2"}
    base += a_u.nbytes
    layout["act_val"] = {"offset": base, "count": int(a_val.size), "type": "f4"}
    return layout


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fc = _load_find_circuits()
    import torch

    runs = []
    for d in args.runs:
        path = Path(d) / "circuit.json"
        if not path.exists():
            raise SystemExit(f"no circuit.json in {d}")
        runs.append((Path(d).name, json.loads(path.read_text(encoding="utf-8"))))

    ckpts = {r["checkpoint"] for _, r in runs}
    if len(ckpts) != 1:
        raise SystemExit(
            "every --runs entry must share one checkpoint, because a latent index "
            f"only means something within one dictionary. Got: {sorted(ckpts)}"
        )
    ckpt = ckpts.pop()
    csvs = {r["csv"] for _, r in runs}
    if len(csvs) != 1:
        raise SystemExit(f"runs disagree on the source CSV: {sorted(csvs)}")
    csv_path = csvs.pop()
    if args.csv:
        print(f"[viz] overriding molecule set: {args.csv} (circuit still from --runs)")
        csv_path = args.csv
    first = runs[0][1]
    target_col = first["target_column"]
    objective = first.get("objective", "regression")
    smiles_col = args.smiles_column or ("SMILES" if "pxr" in csv_path else "smiles")

    print(f"[viz] {len(runs)} runs, checkpoint {ckpt}")

    from molcircuits.models.registry import build_model
    from molcircuits.train.trainer import load_clt_from_checkpoint

    clt, cfg = load_clt_from_checkpoint(ckpt, device=args.device)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    L, F = clt.n_layers, clt.d_latent

    smiles, y = fc.read_pxr_csv(csv_path, smiles_col, target_col)
    n_fit = len(smiles)
    print(f"[viz] {n_fit} molecules")

    # Held-out molecules are appended *after* the fitted ones so that every
    # index below n_fit keeps its meaning: the scaffold split, the probe fit and
    # every score are computed over smiles[:n_fit] only. The extra molecules
    # exist in this export so a human can look at the circuit firing on data it
    # has never seen; nothing is fitted or scored on them.
    extra_names: list[str] = []
    if args.extra_csv:
        import csv as _csv2

        with open(args.extra_csv, newline="", encoding="utf-8") as fh:
            xrows = list(_csv2.DictReader(fh))
        xs = [r[args.extra_smiles_column].strip() for r in xrows]
        xy = [float(r[target_col]) for r in xrows]
        extra_names = [r.get(args.extra_name_column, "") for r in xrows]
        dup = set(xs) & set(smiles)
        if dup:
            raise SystemExit(
                f"--extra-csv shares {len(dup)} SMILES with the fitted set; it is "
                "meant to be disjoint held-out data"
            )
        smiles = list(smiles) + xs
        y = np.concatenate([np.asarray(y), np.asarray(xy)])
        print(f"[viz] + {len(xs)} held-out molecules tagged '{args.extra_tag}' "
              f"(excluded from the split and the probe fit)")

    # Injected channels live at pseudo-layer L. Every run must agree on them,
    # for the same reason every run must share a checkpoint: column L*F + j
    # means a different feature otherwise.
    inject_sets = {tuple(r.get("clt", {}).get("inject_in_search") or []) for _, r in runs}
    if len(inject_sets) > 1:
        raise SystemExit(f"runs disagree on injected features: {inject_sets}")
    inject_names = list(inject_sets.pop()) if inject_sets else []
    if inject_names:
        print(f"[viz] injected channels as pseudo-layer L{L}: {', '.join(inject_names)}")

    union: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for _, r in runs:
        for l, i in r["circuit"]["latents"]:
            key = (int(l), int(i))
            if key not in seen:
                seen.add(key)
                union.append(key)
    union_cols = [l * F + i for l, i in union]
    col_of = {k: n for n, k in enumerate(union)}
    print(f"[viz] union of circuit latents: {len(union)}")

    print("[viz] encoding latents (with per-token detail) ...", flush=True)
    acts_mean, token_ids, entries = extract_per_token(
        model, clt, smiles, union_cols, args.batch_size, inject_names=inject_names
    )
    acts = acts_mean.astype(np.float64)
    print(f"[viz] {len(entries[0])} non-zero (token, latent) pairs")

    # ---- latent -> latent edges, direct residual path ---------------------------
    Wenc = clt.W_enc.detach().float().cpu()          # [L, d, F]
    Wdec = [p.detach().float().cpu() for p in clt.W_dec]  # Wdec[tgt][src] = [F, d]
    Winj = (clt.W_inject.detach().float().cpu()
            if getattr(clt, "n_inject", 0) else None)   # [L, n_inject, d]
    edges = []
    for si, (ls, i) in enumerate(union):
        for ti, (lt, j) in enumerate(union):
            if lt >= L:
                continue           # an injected channel has no encoder: never a target
            if ls == L:
                # Injected source. It is added to EVERY layer's decode, not only
                # the layers at or above its own, so the path into layer `lt`
                # sums over all m < lt.
                if Winj is None:
                    continue
                v = torch.zeros(clt.d_model)
                for m in range(0, lt):
                    v = v + Winj[m][i]
            else:
                if lt <= ls:
                    continue
                v = torch.zeros(clt.d_model)
                for m in range(ls, lt):
                    v = v + Wdec[m][ls][i]
            w = float(v @ Wenc[lt][:, j])
            if abs(w) > 1e-6:
                edges.append([si, ti, round(w, 5)])
    print(f"[viz] {len(edges)} latent->latent edges among circuit latents")

    tok = getattr(model, "tokenizer", None)
    vocab = None
    if tok is not None:
        try:
            size = int(getattr(tok, "vocab_size", 0)) or 0
            vocab = tok.convert_ids_to_tokens(list(range(size)))
        except Exception:
            vocab = None

    names = read_names(csv_path, smiles_col, args.name_column)
    if extra_names:
        for sm, nm in zip(smiles[n_fit:], extra_names):
            names.setdefault(sm, nm)

    seeds: dict[str, dict] = {}
    for run_name, r in runs:
        seed = int(r["seed"])
        lat = [(int(l), int(i)) for l, i in r["circuit"]["latents"]]
        idx = np.asarray([col_of[k] for k in lat], dtype=np.int64)
        tr, se, te, _ = fc.scaffold_split(
            smiles[:n_fit],
            select_frac=r["split"].get("select_frac", 0.17),
            test_frac=r["split"].get("test_frac", 0.2),
            seed=seed,
        )
        if len(se) == 0:
            se = te
        scores, probe, scaler = fc.fit_probe(
            acts[:, idx][tr], y[tr], acts[:, idx][te], y[te],
            objective=objective, return_parts=True,
        )
        coef = np.asarray(probe.coef_).reshape(-1)
        intercept = float(np.asarray(probe.intercept_).reshape(-1)[0])
        split = np.zeros(len(smiles), dtype=np.int8)
        split[se] = 1
        split[te] = 2
        split[n_fit:] = 3  # held-out, never fitted and never scored

        labels = {(int(x["layer"]), int(x["latent"])): x for x in r["labels"]}
        nodes = []
        for rank, key in enumerate(lat):
            lab = labels.get(key, {})
            a = acts[:, col_of[key]]
            nodes.append({
                "u": int(col_of[key]), "layer": key[0], "latent": key[1], "rank": rank,
                "attribution": lab.get("attribution"), "signed": lab.get("signed"),
                "group": lab.get("group"), "enrichment": lab.get("enrichment"),
                "p_value": lab.get("p_value"),
                "fires_frac": float((a > 0).mean()),
                "coef": float(coef[rank]),
                "mean": float(scaler.mean_[rank]),
                "scale": float(scaler.scale_[rank]),
            })

        seeds[str(seed)] = {
            "run": run_name, "intercept": intercept, "nodes": nodes,
            "split": split.tolist(), "per_layer": r["circuit"]["per_layer"],
            "scores": {
                "circuit_test": r["circuit"]["scores"].get(
                    "primary", r["circuit"]["scores"].get("spearman")),
                "circuit_select": r["circuit"]["scores_on_select"].get(
                    "primary", r["circuit"]["scores_on_select"].get("spearman")),
                "full_test": r["probes"]["latents_all"].get(
                    "primary", r["probes"]["latents_all"].get("spearman")),
                # Spearman alone says only that the ranking is roughly right.
                # r2 and rmse say how far off the predicted pEC50 actually is,
                # and they are a good deal less flattering, so carry them too.
                "circuit_r2": r["circuit"]["scores"].get("r2"),
                "circuit_rmse": r["circuit"]["scores"].get("rmse"),
                "circuit_pearson": r["circuit"]["scores"].get("pearson"),
                "full_r2": r["probes"]["latents_all"].get("r2"),
                "full_rmse": r["probes"]["latents_all"].get("rmse"),
                "hidden_test": r["probes"]["hidden_final_layer"].get("spearman"),
                "hidden_r2": r["probes"]["hidden_final_layer"].get("r2"),
            },
            "verification": {
                "propagated_spearman": r["verification"]["propagated"]["spearman"],
                "trustworthy": r["verification"]["propagated"]["trustworthy"],
            },
            "refit_check": scores.get("primary"),
        }
        print(f"  seed {seed}: k={len(lat)} per_layer={r['circuit']['per_layer']} "
              f"test={seeds[str(seed)]['scores']['circuit_test']:.4f} "
              f"(refit {scores.get('primary'):.4f})")

    appears = [0] * len(union)
    for s in seeds.values():
        for node in s["nodes"]:
            appears[node["u"]] += 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = None
    if not args.no_tokens:
        binpath = out_dir / f"{args.name}.bin"
        layout = write_binary(binpath, token_ids, entries, len(smiles))
        print(f"[viz] wrote {binpath}  ({binpath.stat().st_size / 1e6:.2f} MB)")
        # Artifact hosting serves a fixed set of extensions and .bin is not one
        # of them, so ship a base64 sidecar as well. The page prefers the raw
        # binary and falls back to this; locally you never pay for it.
        import base64

        b64 = out_dir / f"{args.name}.b64.txt"
        b64.write_text(base64.b64encode(binpath.read_bytes()).decode("ascii"),
                       encoding="ascii")
        print(f"[viz] wrote {b64}  ({b64.stat().st_size / 1e6:.2f} MB, for artifact hosting)")

    payload = {
        "name": args.name, "checkpoint": ckpt, "csv": csv_path,
        "target": target_col, "objective": objective,
        "metric": first.get("metric", "Spearman"), "note": first.get("note", ""),
        "n_layers": L, "d_latent": F, "n_seeds": len(seeds),
        "inject_features": inject_names,
        "inject_pseudo_layer": L if inject_names else None,
        "latents": [list(k) for k in union],
        "latent_seed_count": appears,
        "edges": edges,
        "vocab": vocab,
        "binary": layout,
        "n_fit": n_fit,
        "split_names": ["train", "select", "test"]
        + ([args.extra_tag] if args.extra_csv else []),
        "molecules": [
            {"s": s, "y": round(float(v), 4), "n": names.get(s, "")}
            for s, v in zip(smiles, y)
        ],
        "acts": [[round(float(v), args.round) for v in row] for row in acts],
        "seeds": seeds,
    }
    dest = out_dir / f"{args.name}.json"
    dest.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[viz] wrote {dest}  ({dest.stat().st_size / 1e6:.2f} MB)")
    core = sum(1 for c in appears if c == len(seeds))
    print(f"[viz] {core}/{len(union)} latents appear in all {len(seeds)} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
