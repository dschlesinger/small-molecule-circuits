"""Leave-one-seed-out consensus circuit: membership from 4 seeds, scored on the 5th's test set."""
import json, sys, collections, statistics as st
sys.path.insert(0, "scripts")
import numpy as np, torch
from molcircuits.models.registry import build_model
from molcircuits.train.trainer import load_clt_from_checkpoint
from find_circuits import (read_pxr_csv, scaffold_split, extract_latent_features, fit_ridge)

clt, cfg = load_clt_from_checkpoint("out/clt_wd0_x10/ckpt_250000.pt", device="cpu")
cfg.model.device = "cpu"; model = build_model(cfg.model)
F = clt.d_latent
smiles, y = read_pxr_csv("data/pxr/pxr-challenge_TRAIN.csv", "SMILES", "pEC50")
Xlat, _, live = extract_latent_features(model, clt, smiles, 32)
print(f"features done: {Xlat.shape}", flush=True)

sel = {}
for s, p in [(0,"out/pxr_circuits_3way/circuit.json")]+[(i,f"out/pxr_seed{i}/circuit.json") for i in (1,2,3,4)]:
    sel[s] = {tuple(x) for x in json.load(open(p))["circuit"]["latents"]}

rows=[]
for held in range(5):
    others=[sel[s] for s in range(5) if s!=held]
    cnt=collections.Counter(); [cnt.update(o) for o in others]
    core=sorted(l for l,c in cnt.items() if c>=3)            # >=3 of the 4 other seeds
    cols=np.array([l*F+i for l,i in core])
    tr,se,te,_=scaffold_split(smiles, select_frac=0.17, test_frac=0.2, seed=held)
    cons=fit_ridge(Xlat[:,cols][tr], y[tr], Xlat[:,cols][te], y[te])
    full=fit_ridge(Xlat[tr], y[tr], Xlat[te], y[te])
    own=json.load(open("out/pxr_circuits_3way/circuit.json" if held==0 else f"out/pxr_seed{held}/circuit.json"))["circuit"]
    rows.append(dict(held=held,n=len(core),cons=cons["spearman"],full=full["spearman"],
                     frac=cons["spearman"]/full["spearman"], own=own["scores"]["spearman"],
                     ownfrac=own["scores"]["spearman"]/full["spearman"]))
    print(f"hold seed{held}: core={len(core):>2}  consensus={cons['spearman']:.4f} "
          f"({rows[-1]['frac']:.1%} of full {full['spearman']:.4f})  | "
          f"own-split circuit {own['scores']['spearman']:.4f} ({rows[-1]['ownfrac']:.1%})", flush=True)

def ms(k): v=[r[k] for r in rows]; return f"{st.mean(v):.4f} +- {st.stdev(v):.4f}"
print(f"\nconsensus circuit : {ms('cons')}   as % of full: "
      f"{st.mean([r['frac'] for r in rows]):.1%} +- {st.stdev([r['frac'] for r in rows]):.1%}")
print(f"per-split circuit : {ms('own')}   as % of full: "
      f"{st.mean([r['ownfrac'] for r in rows]):.1%} +- {st.stdev([r['ownfrac'] for r in rows]):.1%}")
print(f"core sizes: {[r['n'] for r in rows]}")
