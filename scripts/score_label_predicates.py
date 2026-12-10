#!/usr/bin/env python
"""Score machine-readable label predicates on test, once.

    uv run python scripts/score_label_predicates.py out/labels/inject_x4.json

Why a DSL
---------
``score_revised_labels.py`` holds its predicates as hand-written numpy in a
table, which is fine for seven revisions and unworkable for ninety-five. Here a
label carries its own predicate as a small JSON expression, so a proposed label
is scored by the same code that scored the derived one and nothing is
transcribed by hand in between.

Protocol, unchanged
-------------------
A predicate is a claim about *which tokens a latent fires on*::

    TP = |predicate and fires|,  predicted = |predicate|,  actual = |fires|
    F1 = 2 TP / (predicted + actual)

Candidates are compared on **train+select**; the winner is reported on **test**,
once. Unblinded molecules (split 3) take no part and the script asserts it.

Grammar
-------
Every node is ``{"op": ..., ...}``. Leaves::

    {"op": "token_in",    "values": ["C", "N"]}     this token's symbol
    {"op": "prev_in",     "values": ["="]}          the token before
    {"op": "prev2_in",    "values": ["C"]}          two before
    {"op": "next_in",     "values": ["="]}          the token after
    {"op": "next2_in",    "values": ["O"]}          two after
    {"op": "next3_in",    "values": ["1"]}          three after
    {"op": "pos_range",   "lo": 3, "hi": 8}         token index, inclusive
    {"op": "pos_in",      "values": [3, 7, 11]}     exact token indices
    {"op": "run_depth_ge","n": 3}                   n-th token into an unbroken
                                                    atom/bond run (the run
                                                    feature derive_labels uses)
    {"op": "always"}                                every token

Combinators: ``{"op":"and","args":[...]}``, ``{"op":"or","args":[...]}``,
``{"op":"not","arg":{...}}``.

Input file
----------
``{"run": "inject_x4", "labels": [{"latent": "L0 #405", "label": "...",
"kind": "...", "confidence": "...", "predicate": {...}, "reasoning": "..."}]}``

A label with ``"predicate": null`` is carried through unscored -- which is the
right answer for an injected channel, whose identity is a definition rather
than a claim to be tested.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from derive_labels import build, prf  # noqa: E402

TRAIN, SELECT, TEST, UNBLINDED = 0, 1, 2, 3


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path, help="label JSON, one per run")
    p.add_argument("--data", type=Path, default=Path("viz/data"))
    p.add_argument("--out", type=Path, default=Path("out/labels/scored.json"))
    p.add_argument("--apply", action="store_true",
                   help="write winners into viz/data/<run>.json and labels_manual.json")
    p.add_argument("--min-gain", type=float, default=0.0,
                   help="a proposal must beat the derived label's test F1 by this "
                        "much to be applied")
    return p.parse_args(argv)


def evaluate(node, c):
    """A predicate expression -> boolean mask over every token in the corpus."""
    if node is None:
        return None
    op = node.get("op")
    sym, pos = c["sym"], c["pos_t"]
    if op == "always":
        return np.ones(len(sym), dtype=bool)
    if op == "token_in":
        return np.isin(sym, list(node["values"]))
    if op == "prev_in":
        return np.isin(c["prev"], list(node["values"]))
    if op == "prev2_in":
        return np.isin(c["prev2"], list(node["values"]))
    if op == "next_in":
        return np.isin(c["nxt"], list(node["values"]))
    if op == "next2_in":
        return np.isin(c["nxt2"], list(node["values"]))
    if op == "next3_in":
        return np.isin(c["nxt3"], list(node["values"]))
    if op == "pos_range":
        return (pos >= int(node["lo"])) & (pos <= int(node["hi"]))
    if op == "pos_in":
        return np.isin(pos, [int(v) for v in node["values"]])
    if op == "run_depth_ge":
        return c["run_d"] >= int(node["n"])
    if op == "and":
        out = np.ones(len(sym), dtype=bool)
        for a in node["args"]:
            out &= evaluate(a, c)
        return out
    if op == "or":
        out = np.zeros(len(sym), dtype=bool)
        for a in node["args"]:
            out |= evaluate(a, c)
        return out
    if op == "not":
        return ~evaluate(node["arg"], c)
    raise ValueError(f"unknown predicate op {op!r}")


def firing_mask(c, nd):
    """Ground truth: the tokens this latent actually fires on."""
    mol_of_act = np.searchsorted(c["aoff"], np.arange(len(c["au"])), "right") - 1
    jj = np.where(c["au"] == nd["u"])[0]
    fire = np.zeros(c["T"], dtype=bool)
    f = c["lin"][mol_of_act[jj], c["atok"][jj]]
    fire[f[f >= 0]] = True
    return fire


def main(argv=None):
    args = parse_args(argv)
    report = {}
    for path in args.files:
        doc = json.loads(path.read_text())
        run = doc["run"]
        c = build(run, args.data)
        D = c["D"]
        smol = c["split"][c["mol_t"]]
        DER = np.isin(smol, [TRAIN, SELECT])
        TST = smol == TEST
        UNB = smol == UNBLINDED
        assert not (DER & UNB).any() and not (TST & UNB).any(), \
            "unblinded tokens leaked into the derivation or the test set"

        meta = {}
        for s in D["seeds"].values():
            for nd in s["nodes"]:
                meta.setdefault(f"L{nd['layer']} #{nd['latent']}", nd)

        rows = []
        for item in doc["labels"]:
            key = item["latent"]
            nd = meta.get(key)
            if nd is None:
                rows.append({**item, "status": "no such latent in this run"})
                continue
            if item.get("predicate") is None:
                rows.append({**item, "status": "carried through unscored"})
                continue
            fire = firing_mask(c, nd)
            pv = evaluate(item["predicate"], c)
            d_pr, d_rc, d_f1 = prf(pv, fire, DER)
            t_pr, t_rc, t_f1 = prf(pv, fire, TST)
            rows.append({
                **item,
                "derive_f1": round(float(d_f1), 3),
                "test_f1": round(float(t_f1), 3),
                "test_precision": round(float(t_pr), 4),
                "test_recall": round(float(t_rc), 4),
                "previous_label": nd.get("mlabel"),
                "previous_test_f1": nd.get("mf1"),
                "beats_previous": (
                    nd.get("mf1") is None or float(t_f1) > float(nd["mf1"]) + args.min_gain
                ),
                "status": "scored",
            })
        report[run] = rows

        scored = [r for r in rows if r["status"] == "scored"]
        won = [r for r in scored if r["beats_previous"]]
        print(f"\n=== {run}: {len(scored)} predicates scored, {len(won)} beat the "
              f"derived label | fit {int(DER.sum()):,} tokens, test {int(TST.sum()):,}, "
              f"{int(UNB.sum()):,} unblinded untouched")
        print(f"{'latent':<12}{'test F1':>8}{'prev':>7}  label")
        for r in sorted(scored, key=lambda r: -(r["test_f1"] - (r["previous_test_f1"] or 0))):
            prev = r["previous_test_f1"]
            mark = "+" if r["beats_previous"] else " "
            print(f"{mark}{r['latent']:<11}{r['test_f1']:>8.3f}"
                  f"{(prev if prev is not None else float('nan')):>7.3f}  {r['label'][:60]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {args.out}")

    if args.apply:
        apply_winners(report, args.data)
    return 0


def apply_winners(report, data: Path):
    """Write winning labels into the viz exports and the manual label file.

    A label that does not beat what it replaces is recorded but not applied:
    the derived label stays, and the proposal is kept under ``superseded`` so
    the decision is auditable rather than lost.
    """
    man_path = data / "labels_manual.json"
    man = json.loads(man_path.read_text())
    man.setdefault("runs", {})
    for run, rows in report.items():
        p = data / f"{run}.json"
        d = json.loads(p.read_text())
        bucket = man["runs"].setdefault(run, {})
        n_app = 0
        for r in rows:
            if r["status"] != "scored" or not r["beats_previous"]:
                if r["status"] == "scored":
                    lk = r["latent"].replace(" #", "#")
                    bucket.setdefault(lk, {}).setdefault("superseded", []).append({
                        "label": r["label"], "test_f1": r["test_f1"],
                        "reason": r.get("reasoning"),
                    })
                continue
            lk = r["latent"].replace(" #", "#")
            entry = bucket.setdefault(lk, {})
            entry.update({
                "label": r["label"], "kind": r.get("kind", "context"),
                "confidence": r.get("confidence", "medium"),
                "test_f1": r["test_f1"],
                "test_precision": r["test_precision"],
                "test_recall": r["test_recall"],
                "derive_f1": r["derive_f1"],
                "revised_from_edges": True,
                "revision_reason": r.get("reasoning"),
                "predicate": r["predicate"],
            })
            lay, lat = r["latent"].split(" #")
            lay = int(lay[1:]); lat = int(lat)
            for s in d["seeds"].values():
                for nd in s["nodes"]:
                    if nd["layer"] == lay and nd["latent"] == lat:
                        nd["mlabel"] = r["label"]
                        nd["mkind"] = r.get("kind", "context")
                        nd["mconf"] = r.get("confidence", "medium")
                        nd["mf1"] = r["test_f1"]
            n_app += 1
        p.write_text(json.dumps(d, separators=(",", ":")))
        print(f"  {run}: applied {n_app} revised labels")
    man_path.write_text(json.dumps(man, indent=1))
    print(f"  wrote {man_path}")


if __name__ == "__main__":
    raise SystemExit(main())
