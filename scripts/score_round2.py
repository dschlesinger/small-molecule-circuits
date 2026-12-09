import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/dsch/Downloads/small-molecule-circuts/scripts")
from derive_labels import build, prf

DATA = Path("/home/dsch/Downloads/small-molecule-circuts/viz/data")
rows = []

for run, cases in (
    ("aux_x4", [
        (0, 1504,
         "the tokens '#', '='", "the tokens '#', '=', 'N'",
         lambda c: np.isin(c["sym"], ["#", "="]),
         lambda c: np.isin(c["sym"], ["#", "=", "N"])),
        (2, 147,
         "a C that owns a double bond, written 'C(=' or 'C1='",
         "a C that owns a double bond, written 'C(=' or 'C1=', or any S",
         # the agent's C-clause, used for BOTH so the comparison isolates the S
         lambda c: ((c["sym"] == "C")
                    & (((c["nxt"] == "(") & (c["nxt2"] == "="))
                       | (np.char.isdigit(c["nxt"].astype(str)) & (c["nxt2"] == "=")))),
         lambda c: (((c["sym"] == "C")
                     & (((c["nxt"] == "(") & (c["nxt2"] == "="))
                        | (np.char.isdigit(c["nxt"].astype(str)) & (c["nxt2"] == "="))))
                    | (c["sym"] == "S"))),
    ]),
):
    c = build(run, DATA)
    D = c["D"]
    tok_split = c["split"][c["mol_t"]]
    TST, UNB = tok_split == 2, tok_split == 3
    assert not (TST & UNB).any()

    N = c["N"]
    fm = np.repeat(np.arange(N), np.diff(c["aoff"]))
    fi = c["lin"][fm, c["atok"]]
    ok = fi >= 0
    fi, fu = fi[ok], c["au"][ok]
    meta = {(n["layer"], n["latent"]): n for s in D["seeds"].values() for n in s["nodes"]}

    for layer, idx, old_txt, new_txt, old_pred, new_pred in cases:
        nd = meta[(layer, idx)]
        fire = np.zeros(c["T"], dtype=bool)
        fire[fi[fu == nd["u"]]] = True
        po, ro, fo = prf(old_pred(c), fire, TST)
        pn, rn, fn = prf(new_pred(c), fire, TST)
        rows.append({"run": run, "latent": f"L{layer} #{idx}",
                     "stored_old_f1": nd.get("mf1"),
                     "old_f1_same_form": round(fo, 3),
                     "new_f1": round(fn, 3),
                     "old_pr": [round(po, 3), round(ro, 3)],
                     "new_pr": [round(pn, 3), round(rn, 3)],
                     "new_label": new_txt})

print(f"{'latent':<11}{'stored':>8}{'old(same form)':>16}{'new':>8}{'delta':>8}"
      f"   old P/R        new P/R")
print("-" * 92)
for r in rows:
    d = r["new_f1"] - r["old_f1_same_form"]
    print(f"{r['latent']:<11}{(r['stored_old_f1'] or 0):>8.3f}"
          f"{r['old_f1_same_form']:>16.3f}{r['new_f1']:>8.3f}{d:>+8.3f}"
          f"   {r['old_pr']}   {r['new_pr']}")
Path("/home/dsch/Downloads/small-molecule-circuts/out/evidence/round2_scores.json"
     ).write_text(json.dumps(rows, indent=1))
print("\nwrote out/evidence/round2_scores.json")
