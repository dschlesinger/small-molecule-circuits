import json
from pathlib import Path

DATA = Path("/home/dsch/Downloads/small-molecule-circuts/viz/data")
R2 = Path("/home/dsch/Downloads/small-molecule-circuts/out/evidence/round2_scores.json")

WHY = {
    ("aux_x4", "L0 #1504"):
        "'N' fires 0.351 of all N tokens, above the 0.225 break-even set by the "
        "old F1 of 0.450, so adding it lifts recall 0.399 -> 0.522 at similar "
        "precision. 'C' stays out: it carries 28% of firings but hits only 0.135.",
    ("aux_x4", "L2 #147"):
        "'S' fires 0.520 of all S tokens, above the 0.395 break-even set by the "
        "old F1 of 0.789. Chemically the sulfonyl 'S(=O)(=O)' is the same "
        "owns-a-double-bond motif; the thioether S that do not fire are the rest.",
}

rows = json.loads(R2.read_text())
man = json.loads((DATA / "labels_manual.json").read_text())
viz = {r: json.loads((DATA / f"{r}.json").read_text())
       for r in ("aux_x10", "aux_x4")}

for r in rows:
    if r["new_f1"] <= r["old_f1_same_form"]:
        print(f"    skipped (no gain): {r['latent']}")
        continue
    run, lat = r["run"], r["latent"]
    key = lat.replace(" ", "")
    ent = man["runs"][run][key]
    if ent.get("label") == r["new_label"]:
        print(f"    already applied: {lat}")
        continue
    ent["superseded"] = {"label": ent["label"], "kind": ent.get("kind"),
                         "test_f1": ent.get("test_f1")}
    ent["label"] = r["new_label"]
    ent["test_f1"] = r["new_f1"]
    ent["test_precision"], ent["test_recall"] = r["new_pr"]
    ent["confidence"] = "medium"
    ent["revised_from_edges"] = True
    ent["revision_reason"] = WHY[(run, lat)]
    ent.pop("derive_f1", None)

    layer, index = lat.split(" #")
    layer, index = int(layer[1:]), int(index)
    hits = 0
    for s in viz[run]["seeds"].values():
        for nd in s["nodes"]:
            if nd["layer"] == layer and nd["latent"] == index:
                nd["mlabel"] = r["new_label"]
                nd["mf1"] = r["new_f1"]
                nd["mconf"] = "medium"
                nd["mrevised"] = True
                hits += 1
    print(f"    applied: {run:<8} {lat:<10} {r['old_f1_same_form']:.3f} -> "
          f"{r['new_f1']:.3f}  ({hits} seed entries)")

(DATA / "labels_manual.json").write_text(json.dumps(man, indent=1))
for r_, d in viz.items():
    (DATA / f"{r_}.json").write_text(json.dumps(d, separators=(",", ":")))
print("wrote labels_manual.json and the two viz JSONs")
