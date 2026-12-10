"""Assemble the per-latent evidence pack used to re-judge labels against the edges.

One pack per distinct ``(run, layer, latent)``. The question each pack has to
answer is not "what is this latent?" from scratch, but "does the existing label
still hold once we know what this latent feeds and what feeds it?"

Split discipline
----------------
Everything used to *decide* is computed on train and select. Test contributes
only example molecules and the existing F1, carried as a read-only summary so a
revised label can be scored on test afterwards rather than fitted to it.
Unblinded molecules contribute nothing at all: no statistic, no example, no
edge. They are the user's eyeball holdout and this file never reads them.

A latent appears in several seeds with different splits and different edges.
Seed 0's split is canonical, as elsewhere in this repo; edges are pooled over
the seeds the latent appears in, weighted by how often it appears.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from derive_labels import build  # noqa: E402

TRAIN, SELECT, TEST, UNBLINDED = 0, 1, 2, 3


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True,
                   help="viz export basename, e.g. aux_x4 or inject_x4")
    p.add_argument("--data", type=Path, default=Path("viz/data"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--examples", type=int, default=4)
    return p.parse_args(argv)


def top_counts(vals, k=6):
    u, c = np.unique(vals, return_counts=True)
    o = np.argsort(-c)[:k]
    tot = c.sum() or 1
    return [[str(u[i]), int(c[i]), round(float(c[i] / tot), 3)] for i in o]


def hit_rates(sym_all, fire_mask, avail, k=8):
    """What fraction of each token type actually fires this latent.

    ``top_tokens`` gives the composition of a latent's firings, which is the
    wrong statistic to write a label from: a token that is merely common will
    take a large share of firings without the latent preferring it at all.
    L0 #581 fires on 99.2% of every 'N' but only 16.0% of every '=', yet because
    '=' is twice as common in SMILES those '=' firings are 26% of its activity.
    Reading that 26% as evidence yields a label with recall 0.98 and precision
    0.42. The hit rate is the denominator that prevents it.
    """
    out = []
    for t in np.unique(sym_all[avail]):
        m = (sym_all == t) & avail
        n = int(m.sum())
        if n < 50:
            continue
        out.append([str(t), round(float(fire_mask[m].mean()), 3), n])
    out.sort(key=lambda r: -r[1])
    return out[:k]


def main(argv=None):
    args = parse_args(argv)
    ctx = build(args.run, args.data)
    D = ctx["D"]
    split, mol_t = ctx["split"], ctx["mol_t"]
    aoff, atok, au = ctx["aoff"], ctx["atok"], ctx["au"]
    lin, sym = ctx["lin"], ctx["sym"]

    # token-level membership of each split, via the molecule each token sits in
    tok_split = split[mol_t]
    DER = np.isin(tok_split, [TRAIN, SELECT])      # decide here
    TST = tok_split == TEST                        # examples + scoring only
    UNB = tok_split == UNBLINDED
    assert not (DER & UNB).any() and not (TST & UNB).any()

    # ---- flatten every firing once -------------------------------------------
    N = ctx["N"]
    fire_mol = np.repeat(np.arange(N), np.diff(aoff))
    fire_tokix = lin[fire_mol, atok]               # index into the token arrays
    ok = fire_tokix >= 0
    fire_mol, fire_tokix, fire_u = fire_mol[ok], fire_tokix[ok], au[ok]

    # ---- node metadata and edges, pooled across seeds -------------------------
    # Injected channels sit at pseudo-layer L and are not latents: no encoder,
    # no TopK, always on. They can be edge sources but never targets, and their
    # identity is known rather than inferred, so they are named by feature.
    L_REAL = int(D["n_layers"])
    INJ = list(D.get("inject_features") or [])

    def nice(key):
        if INJ and key[0] == L_REAL:
            return f"INJECTED:{INJ[key[1]]}" if key[1] < len(INJ) else f"INJECTED:#{key[1]}"
        return f"L{key[0]} #{key[1]}"

    meta: dict[tuple, dict] = {}
    seen: dict[tuple, int] = defaultdict(int)
    out_edges = defaultdict(list)   # source key -> [(target key, share, mean)]
    in_edges = defaultdict(list)    # target key -> [(source key, share, mean)]
    conc: dict[tuple, list] = defaultdict(list)

    for sk, s in D["seeds"].items():
        nodes = s["nodes"]
        key = lambda n: (n["layer"], n["latent"])  # noqa: E731
        for n in nodes:
            seen[key(n)] += 1
            meta.setdefault(key(n), n)
        es = s.get("edges") or []
        by_t = defaultdict(list)
        for e in es:
            by_t[e["t"]].append(e)
        for t, lst in by_t.items():
            tot = sum(x["mean"] for x in lst) or 1.0
            p = np.array([x["mean"] / tot for x in lst])
            ent = (float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
                   if len(p) > 1 else 0.0)
            conc[key(nodes[t])].append([float(p.max()), ent, len(lst)])
            for e, share in zip(lst, p):
                sk_, tk_ = key(nodes[e["s"]]), key(nodes[t])
                out_edges[sk_].append((tk_, float(share), e["mean"], e["live"]))
                in_edges[tk_].append((sk_, float(share), e["mean"], e["live"]))

    def pool(pairs, k=5):
        """Average an edge's share over the seeds it appears in, strongest first."""
        agg = defaultdict(list)
        for other, share, mean, live in pairs:
            agg[other].append((share, mean, live))
        rows = []
        for other, vs in agg.items():
            rows.append({
                "latent": nice(other),
                "label": (
                    f"injected feature {INJ[other[1]]}"
                    if (INJ and other[0] == L_REAL and other[1] < len(INJ))
                    else (meta.get(other) or {}).get("mlabel") or "(unlabelled)"
                ),
                "share_of_target_input": round(float(np.mean([v[0] for v in vs])), 3),
                "mean_abs_delta": round(float(np.mean([v[1] for v in vs])), 4),
                "live_frac": round(float(np.mean([v[2] for v in vs])), 3),
                "in_seeds": len(vs),
            })
        rows.sort(key=lambda r: -r["share_of_target_input"])
        return [r for r in rows if r["share_of_target_input"] >= 0.05][:k]

    packs = []
    for key_, n in sorted(meta.items()):
        u = n["u"]
        f = fire_u == u
        fire_tok = np.zeros(ctx["T"], dtype=bool)
        fire_tok[fire_tokix[f]] = True
        fd, ft = f & DER[fire_tokix], f & TST[fire_tokix]
        if not fd.any():
            continue
        ix = fire_tokix[fd]

        ups, downs = pool(in_edges.get(key_, [])), pool(out_edges.get(key_, []))
        cz = conc.get(key_) or []
        is_inj = bool(INJ) and key_[0] == L_REAL
        pack = {
            "run": args.run,
            "latent": nice(key_),
            "layer": key_[0], "index": key_[1],
            "is_injected_channel": is_inj,
            "injected_feature": (INJ[key_[1]] if is_inj and key_[1] < len(INJ) else None),
            "in_n_seeds": seen[key_],
            "current_label": n.get("mlabel"),
            "current_kind": n.get("mkind"),
            "current_confidence": n.get("mconf"),
            "rdkit_label": n.get("group"),
            "existing_test_f1": n.get("mf1"),
            "evidence_from": "train+select",
            "fires_on_tokens": int(fd.sum()),
            "fires_on_frac_of_molecules": round(float(n.get("fires_frac") or 0), 3),
            "top_tokens_share_of_firings": top_counts(sym[ix]),
            "hit_rate_per_token": hit_rates(sym, fire_tok, DER),
            "top_prev_token": top_counts(ctx["prev"][ix], 4),
            "top_next_token": top_counts(ctx["nxt"][ix], 4),
            "median_position": int(np.median(ctx["pos_t"][ix])),
            "position_iqr": [int(np.percentile(ctx["pos_t"][ix], 25)),
                             int(np.percentile(ctx["pos_t"][ix], 75))],
            "upstream": ups,
            "downstream": downs,
            "upstream_concentration": (
                {"top1_share": round(float(np.mean([c[0] for c in cz])), 3),
                 "entropy_ratio": round(float(np.mean([c[1] for c in cz])), 2),
                 "n_sources": int(np.mean([c[2] for c in cz]))}
                if cz else None),
        }

        if is_inj:
            # Constant across every token of a molecule, so "which tokens does
            # it fire on" has no content: it fires on all of them, by
            # construction. Drop those fields rather than ship a uniform
            # distribution that reads like a finding.
            for k in ("top_tokens_share_of_firings", "hit_rate_per_token",
                      "top_prev_token", "top_next_token", "median_position",
                      "position_iqr", "fires_on_tokens"):
                pack.pop(k, None)
            pack["note"] = (
                "Injected channel: a fixed per-molecule scalar added to every "
                "layer's decode (+W_inject^l u) outside the TopK budget. Its "
                "identity is known, not inferred. What is worth judging is what "
                "it feeds downstream."
            )

        # a few test molecules, for the eye only
        ex = []
        for m in np.unique(fire_mol[ft])[: args.examples]:
            toks_here = fire_tokix[ft & (fire_mol == m)]
            ex.append({"smiles": D["molecules"][int(m)]["s"],
                       "y": D["molecules"][int(m)]["y"],
                       "fired_on": [str(x) for x in sym[toks_here][:10]],
                       "at_positions": [int(x) for x in ctx["pos_t"][toks_here][:10]]})
        pack["test_examples"] = ex
        packs.append(pack)

    out = args.out or Path(f"out/evidence/{args.run}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(packs, indent=1))
    nu = sum(1 for p in packs if p["upstream"])
    nd = sum(1 for p in packs if p["downstream"])
    print(f"{args.run}: {len(packs)} evidence packs  "
          f"({nu} with upstream, {nd} with downstream)  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
