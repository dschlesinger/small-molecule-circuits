#!/usr/bin/env python
"""Does a latent labelled "ketone" actually fire **on the ketone**?

    python scripts/token_selectivity.py --data viz/data/aux_x10.json

The functional-group labels in ``circuit.json`` come from the *molecule* level:
take a latent's top-32 activating molecules, test which SMARTS groups are
over-represented in that set. That test cannot distinguish "this latent detects
ketones" from "this latent happens to fire hardest on big natural products,
which contain ketones". Both give the same enrichment.

The per-token export settles it. Each token of the SMILES maps to an atom, and
RDKit says which atoms match the label's SMARTS. So for every labelled circuit
latent we can ask the sharper question: of the tokens this latent fires on,
what fraction are atoms of the group it was labelled with -- and how does that
compare to the background rate of those atoms?

Reported per latent:

``precision``  P(token is a labelled-group atom | latent fires on it)
``background`` P(token is a labelled-group atom), over the same molecules
``lift``       precision / background. 1.0 means the latent is no more likely
               to fire on its group than on any other atom, which is what a
               mislabelled or size-tracking latent looks like.
``top_lift``   same, restricted to each molecule's single strongest token for
               that latent -- the most generous reading.

Token-to-atom mapping
---------------------
ChemBERTa's tokenizer is character-level over SMILES, so the *n*-th atom token
is atom *n* in RDKit's indexing (``MolFromSmiles`` numbers atoms in input
order). Non-atom tokens -- ring digits, bonds, parentheses -- map to no atom
and are excluded from both numerator and denominator, since asking whether
``(`` is a ketone is not a question.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from molcircuits.eval.latent_labels import FUNCTIONAL_GROUPS  # noqa: E402

#: SMILES tokens that denote an atom. Everything else is punctuation.
_ATOM_RE = re.compile(r"^(\[[^\]]*\]|Br|Cl|[BCNOPSFIbcnops])$")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data", required=True, type=Path, help="viz/data/<name>.json")
    p.add_argument("--bin", default=None, type=Path, help="defaults to <data>.bin")
    p.add_argument("--min-tokens", type=int, default=200,
                   help="skip a latent firing on fewer tokens than this")
    p.add_argument("--out", default=None, type=Path)
    return p.parse_args(argv)


def read_binary(path: Path, layout: dict) -> dict:
    buf = path.read_bytes()
    dt = {"i4": "<i4", "u2": "<u2", "f4": "<f4"}
    out = {}
    for key, spec in layout.items():
        out[key] = np.frombuffer(
            buf, dtype=dt[spec["type"]], count=spec["count"], offset=spec["offset"]
        )
    return out


def atom_index_per_token(tokens: list[str]) -> list[int]:
    """Token position -> RDKit atom index, or -1 for punctuation."""
    out, n = [], 0
    for t in tokens:
        if _ATOM_RE.match(t):
            out.append(n)
            n += 1
        else:
            out.append(-1)
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    d = json.loads(args.data.read_text(encoding="utf-8"))
    if not d.get("binary"):
        raise SystemExit(f"{args.data} has no per-token section; re-run "
                         "scripts/export_circuit_viz.py without --no-tokens")
    binpath = args.bin or args.data.with_suffix(".bin")
    B = read_binary(Path(binpath), d["binary"])
    vocab = d["vocab"]
    mols = d["molecules"]
    n_mol = len(mols)

    # label per latent index, taking the first seed that labelled it
    label_of: dict[int, str] = {}
    meta: dict[int, dict] = {}
    for s in d["seeds"].values():
        for nd in s["nodes"]:
            if nd["group"] and nd["u"] not in label_of:
                label_of[nd["u"]] = nd["group"]
                meta[nd["u"]] = nd
    if not label_of:
        raise SystemExit("no labelled latents in this export")

    patt = {g: Chem.MolFromSmarts(s) for g, s in FUNCTIONAL_GROUPS.items()}
    groups_needed = sorted(set(label_of.values()))

    # hit[u] = tokens where u fires and the atom is in u's labelled group
    hit = defaultdict(int)
    tot = defaultdict(int)
    top_hit = defaultdict(int)
    top_tot = defaultdict(int)
    bg_hit = {g: 0 for g in groups_needed}
    bg_tot = 0
    skipped = 0

    for i in range(n_mol):
        a, b = int(B["tok_off"][i]), int(B["tok_off"][i + 1])
        tokens = [vocab[int(x)] for x in B["tok_ids"][a:b]]
        atom_of = atom_index_per_token(tokens)
        mol = Chem.MolFromSmiles(mols[i]["s"])
        if mol is None:
            skipped += 1
            continue
        n_atoms = mol.GetNumAtoms()
        # atoms matching each needed group, as a set of atom indices
        in_group = {}
        for g in groups_needed:
            s = set()
            for match in mol.GetSubstructMatches(patt[g]):
                s.update(match)
            in_group[g] = s
        real = [t for t, ai in enumerate(atom_of) if 0 <= ai < n_atoms]
        if not real:
            skipped += 1
            continue
        bg_tot += len(real)
        for g in groups_needed:
            bg_hit[g] += sum(1 for t in real if atom_of[t] in in_group[g])

        ca, cb = int(B["act_off"][i]), int(B["act_off"][i + 1])
        best: dict[int, tuple[float, int]] = {}
        for k in range(ca, cb):
            t, u, v = int(B["act_tok"][k]), int(B["act_u"][k]), float(B["act_val"][k])
            if u not in label_of:
                continue
            ai = atom_of[t] if t < len(atom_of) else -1
            if not (0 <= ai < n_atoms):
                continue
            tot[u] += 1
            if ai in in_group[label_of[u]]:
                hit[u] += 1
            if u not in best or v > best[u][0]:
                best[u] = (v, ai)
        for u, (_, ai) in best.items():
            top_tot[u] += 1
            if ai in in_group[label_of[u]]:
                top_hit[u] += 1

    rows = []
    for u, g in sorted(label_of.items(), key=lambda kv: kv[0]):
        if tot[u] < args.min_tokens:
            continue
        bg = bg_hit[g] / bg_tot if bg_tot else 0.0
        prec = hit[u] / tot[u] if tot[u] else 0.0
        tprec = top_hit[u] / top_tot[u] if top_tot[u] else 0.0
        nd = meta[u]
        rows.append({
            "layer": nd["layer"], "latent": nd["latent"], "group": g,
            "mol_enrichment": nd.get("enrichment"),
            "n_tokens": tot[u], "precision": prec, "background": bg,
            "lift": prec / bg if bg > 0 else float("nan"),
            "top_precision": tprec,
            "top_lift": tprec / bg if bg > 0 else float("nan"),
        })

    rows.sort(key=lambda r: -(r["lift"] if np.isfinite(r["lift"]) else -1))
    print(f"\n{len(rows)} labelled latents with >= {args.min_tokens} firing tokens"
          f"  ({skipped} molecules skipped)\n")
    print(f"{'latent':<12}{'label':<18}{'mol enr':>8}{'tokens':>8}"
          f"{'precis':>8}{'backgr':>8}{'LIFT':>7}{'top lift':>9}")
    for r in rows:
        me = f"{r['mol_enrichment']:.1f}x" if r["mol_enrichment"] else "-"
        print(f"L{r['layer']} #{r['latent']:<8}{r['group']:<18}{me:>8}{r['n_tokens']:>8}"
              f"{r['precision']:>8.3f}{r['background']:>8.3f}"
              f"{r['lift']:>7.2f}{r['top_lift']:>9.2f}")

    if rows:
        lifts = np.array([r["lift"] for r in rows if np.isfinite(r["lift"])])
        tops = np.array([r["top_lift"] for r in rows if np.isfinite(r["top_lift"])])
        print(f"\nlift      median {np.median(lifts):.2f}   "
              f"above 2x: {(lifts > 2).sum()}/{len(lifts)}   "
              f"below 1.2x: {(lifts < 1.2).sum()}/{len(lifts)}")
        print(f"top lift  median {np.median(tops):.2f}   "
              f"above 2x: {(tops > 2).sum()}/{len(tops)}")
        print("\nlift 1.0 = the latent is no likelier to fire on its labelled group "
              "than on any\nother atom, i.e. the molecule-level label does not survive "
              "at the token level.")

    # ---- second pass: token *types*, not just atoms --------------------------
    # The atom test above skips punctuation, which would hide a latent that
    # detects double bonds through the "=" character rather than through the
    # atoms either side of it. So check the full token-type mix too.
    def kind(t):
        if _ATOM_RE.match(t):
            return t
        if t in "=#-/\\":
            return "BOND:" + t
        if t.isdigit():
            return "RING"
        if t in "()":
            return "BRANCH"
        return "OTHER"

    per = defaultdict(Counter)
    bg_kind = Counter()
    for i in range(n_mol):
        a, b = int(B["tok_off"][i]), int(B["tok_off"][i + 1])
        toks = [vocab[int(x)] for x in B["tok_ids"][a:b]]
        for t in toks:
            bg_kind[kind(t)] += 1
        ca, cb = int(B["act_off"][i]), int(B["act_off"][i + 1])
        for k in range(ca, cb):
            u, t = int(B["act_u"][k]), int(B["act_tok"][k])
            if u in label_of and t < len(toks):
                per[u][kind(toks[t])] += 1

    bgN = sum(bg_kind.values()) or 1
    print("\n\ntoken-type mix per latent (share, and lift against the corpus mix)\n")
    print(f"{'latent':<12}{'label':<18}{'n':>8}  top three token types")
    for u, g in sorted(label_of.items(), key=lambda kv: -sum(per[kv[0]].values())):
        c = per[u]
        n = sum(c.values())
        if n < args.min_tokens:
            continue
        nd = meta[u]
        top = []
        for tt, cnt in c.most_common(3):
            share = cnt / n
            lift = share / (bg_kind[tt] / bgN) if bg_kind[tt] else float("nan")
            top.append(f"{tt} {share:.0%} ({lift:.1f}x)")
        print(f"L{nd['layer']} #{nd['latent']:<8}{g:<18}{n:>8}  " + "  ".join(top))
    print("\ncorpus token mix: " +
          ", ".join(f"{k} {v / bgN:.1%}" for k, v in bg_kind.most_common(6)))
    print("\nA latent whose mix matches the corpus fires on token types at random, "
          "which is\nwhat the 99% molecule-level firing rates look like from up close.")

    if args.out:
        args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
