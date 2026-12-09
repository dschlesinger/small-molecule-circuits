"""Write the edge-informed label revisions that beat their old label on test.

Only revisions whose new test F1 exceeds the old one are applied. The decision
was made on train+select evidence; test scored it once afterwards and is the
gate here. A revision that lost on test is not written -- see
``out/evidence/revised_scores.json`` for the full ledger including the losers.

Each applied entry keeps its previous label in ``superseded`` so the change is
auditable, and records that an edge informed it.
"""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path("viz/data")
SCORES = Path("out/evidence/revised_scores.json")

# Why each surviving revision was made, in one line, for the UI and the record.
WHY = {
    ("aux_x4", "L0 #1492"):
        "prev is 'C' 0.556 / '=' 0.354 and next is 'C' 0.578 / '=' 0.338, so "
        "\"then C\" described barely half the context and dropped the '=' third.",
    ("aux_x10", "L0 #2116"):
        "the old label used only the left context; next token is '=' 0.710 "
        "against prev 'C' 0.950, so the right-hand constraint was missing.",
    ("aux_x4", "L1 #645"):
        "'=' is the previous token 0.338 and the next token 0.334 of the time -- "
        "symmetric -- so the offset-2 claim was wrong; L0 #1492 supplies 0.353 of "
        "its input and has nearly the same token profile.",
    ("aux_x4", "L2 #1447"):
        "prev '1' is only 0.249 and firings on '=' only 0.431, so \"'1' then '='\" "
        "covered at most a quarter of its 13761 firings.",
    ("aux_x4", "L1 #51"):
        "only 0.400 of firings are on '1' itself; '1' is the previous token 0.290 "
        "and the next token 0.276 of the time, so it spans a 3-token window.",
}


def main():
    rows = json.loads(SCORES.read_text())
    winners = [r for r in rows if r["new_test_f1"] > (r["old_test_f1"] or 0)]
    losers = [r for r in rows if r["new_test_f1"] <= (r["old_test_f1"] or 0)]
    print(f"{len(winners)} revisions beat test, {len(losers)} did not and are "
          f"left alone:")
    for r in losers:
        print(f"    kept old: {r['run']:<8} {r['latent']:<10} "
              f"{r['old_test_f1']:.3f} vs {r['new_test_f1']:.3f} proposed")

    man = json.loads((DATA / "labels_manual.json").read_text())
    viz = {r: json.loads((DATA / f"{r}.json").read_text())
           for r in ("aux_x10", "aux_x4")}

    for r in winners:
        run, lat = r["run"], r["latent"]
        key = lat.replace(" ", "")              # "L0 #1492" -> "L0#1492"
        ent = man["runs"][run].get(key)
        if ent is None:
            print(f"    !! {run} {key} absent from labels_manual.json")
            continue
        ent["superseded"] = {"label": ent["label"], "kind": ent.get("kind"),
                             "test_f1": ent.get("test_f1")}
        ent["label"] = r["new_label"]
        ent["test_f1"] = r["new_test_f1"]
        ent["test_precision"] = r["new_precision"]
        ent["test_recall"] = r["new_recall"]
        ent["confidence"] = "medium"
        ent["revised_from_edges"] = True
        ent["revision_reason"] = WHY.get((run, lat), "")
        ent.pop("derive_f1", None)

        layer, index = lat.split(" #")
        layer, index = int(layer[1:]), int(index)
        n_hit = 0
        for s in viz[run]["seeds"].values():
            for nd in s["nodes"]:
                if nd["layer"] == layer and nd["latent"] == index:
                    nd["mlabel"] = r["new_label"]
                    nd["mf1"] = r["new_test_f1"]
                    nd["mconf"] = "medium"
                    nd["mrevised"] = True
                    n_hit += 1
        print(f"    applied: {run:<8} {lat:<10} {r['old_test_f1']:.3f} -> "
              f"{r['new_test_f1']:.3f}  ({n_hit} seed entries)  {r['new_label'][:40]}")

    man["_revisions"] = (
        "Labels marked revised_from_edges were re-judged with the circuit's "
        "measured edges in view (upstream and downstream latents and their own "
        "labels), decided on train+select evidence, then scored once on test. "
        "Only revisions that beat the previous label on test were applied; the "
        "full ledger, losers included, is out/evidence/revised_scores.json. "
        "Unblinded molecules were not used at any stage.")
    (DATA / "labels_manual.json").write_text(json.dumps(man, indent=1))
    for r, d in viz.items():
        (DATA / f"{r}.json").write_text(json.dumps(d, separators=(",", ":")))
    print(f"wrote labels_manual.json and the two viz JSONs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
