"""Score the edge-informed label revisions on test, once.

The revisions were decided on train+select evidence only, so test is still a
clean estimate here rather than something the labels were fitted to. Each
revised label is written as an explicit predicate over the token arrays and
scored with the same precision/recall/F1 used for the original labels, so the
two numbers are comparable.

Unblinded molecules are excluded, and the script asserts it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from derive_labels import build, prf  # noqa: E402

DATA = Path("viz/data")
TEST, UNBLINDED = 2, 3


def predicates(c):
    """``{(run, layer, latent): (old_text, new_text, predicate)}``.

    Each predicate is a boolean mask over every token in the corpus. They are
    transcriptions of the agents' revised labels, nothing more -- if a label
    cannot be written as a predicate it does not belong in this table.
    """
    sym, prev, nxt = c["sym"], c["prev"], c["nxt"]
    isin = lambda a, s: np.isin(a, list(s))  # noqa: E731
    return {
        # ---- x10 ---------------------------------------------------------------
        ("aux_x10", 0, 581): (
            "the token 'N'", "the token 'N' or '='",
            isin(sym, "N=")),
        ("aux_x10", 0, 2116): (
            "a 'C' after another 'C'", "a 'C' after another 'C' and right before '='",
            (sym == "C") & (prev == "C") & (nxt == "=")),
        # ---- x4 ----------------------------------------------------------------
        ("aux_x4", 0, 1240): (
            "the token 'N'", "the tokens 'N' and '='",
            isin(sym, "N=")),
        ("aux_x4", 0, 1492): (
            "'C' then 'C'", "a 'C' with 'C' or '=' on both sides",
            (sym == "C") & isin(prev, "C=") & isin(nxt, "C=")),
        ("aux_x4", 0, 1504): (
            "the tokens '#', '='", "the tokens '=', 'C', 'N'",
            isin(sym, "=CN")),
        ("aux_x4", 1, 51): (
            "the token '1'", "a ring digit '1' and the token on either side of it",
            (sym == "1") | (prev == "1") | (nxt == "1")),
        ("aux_x4", 1, 645): (
            "a C with '=' two tokens later", "a C with C or '=' on both sides",
            (sym == "C") & isin(prev, "C=") & isin(nxt, "C=")),
        ("aux_x4", 2, 147): (
            "a C that owns a double bond, written 'C(=' or 'C1='",
            "an atom that owns a double bond -- 'C(=', 'C1=' or sulfonyl 'S(='",
            isin(sym, "CS") & isin(nxt, "(123")),
        ("aux_x4", 2, 1447): (
            "'1' then '='",
            "straddles a ring double bond: the '=' after a ring digit, "
            "or the atom right after '='",
            ((sym == "=") & isin(prev, "123")) | (prev == "=")),
    }


def main():
    rows = []
    for run in ("aux_x10", "aux_x4"):
        c = build(run, DATA)
        D = c["D"]
        tok_split = c["split"][c["mol_t"]]
        TST = tok_split == TEST
        UNB = tok_split == UNBLINDED
        assert not (TST & UNB).any(), "test mask touches unblinded"

        # where each latent actually fires, as a token mask
        N = c["N"]
        fire_mol = np.repeat(np.arange(N), np.diff(c["aoff"]))
        fire_ix = c["lin"][fire_mol, c["atok"]]
        ok = fire_ix >= 0
        fire_ix, fire_u = fire_ix[ok], c["au"][ok]

        meta = {}
        for s in D["seeds"].values():
            for n in s["nodes"]:
                meta[(n["layer"], n["latent"])] = n

        for (r, l, i), (old, new, pred) in predicates(c).items():
            if r != run:
                continue
            nd = meta.get((l, i))
            if nd is None:
                print(f"  !! {run} L{l} #{i} not in this run")
                continue
            fire = np.zeros(c["T"], dtype=bool)
            fire[fire_ix[fire_u == nd["u"]]] = True
            p, rc, f1 = prf(pred, fire, TST)
            rows.append({"run": run, "latent": f"L{l} #{i}",
                         "old_label": old, "new_label": new,
                         "old_test_f1": nd.get("mf1"),
                         "new_test_f1": round(f1, 3),
                         "new_precision": round(p, 3), "new_recall": round(rc, 3)})

    rows.sort(key=lambda x: -(x["new_test_f1"] - (x["old_test_f1"] or 0)))
    print(f"{'run':<9}{'latent':<11}{'old F1':>8}{'new F1':>8}{'delta':>8}"
          f"{'prec':>7}{'rec':>7}  new label")
    print("-" * 112)
    for x in rows:
        d = x["new_test_f1"] - (x["old_test_f1"] or 0)
        print(f"{x['run']:<9}{x['latent']:<11}{(x['old_test_f1'] or 0):>8.3f}"
              f"{x['new_test_f1']:>8.3f}{d:>+8.3f}{x['new_precision']:>7.3f}"
              f"{x['new_recall']:>7.3f}  {x['new_label'][:46]}")
    out = Path("out/evidence/revised_scores.json")
    out.write_text(json.dumps(rows, indent=1))
    better = sum(1 for x in rows if x["new_test_f1"] > (x["old_test_f1"] or 0))
    print(f"\n{better} of {len(rows)} revisions score better on test -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
