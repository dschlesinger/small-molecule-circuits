#!/usr/bin/env python
"""Derive a one-line label for every circuit latent, and score it honestly.

    uv run python scripts/derive_labels.py aux_x10 aux_x4

Protocol
--------
Candidate predicates are fitted on **train+select** and the single winner is
scored once on **test**. The held-out unblinded molecules (split 3) take no
part in either and are never read.

Scoring convention
------------------
A latent's firing set is ground truth. ``precision`` is the share of predicted
sites that actually fire; ``recall`` is the share of firings the predicate
accounts for. An earlier version of this search had those two inverted, which
left every reported pair backwards (F1 was unaffected, being symmetric).

Candidate families cover position (single index, contiguous window, learned
index set), token identity, and context in **both** directions. The backward-
only version of this search mislabelled x4 L2 #147 -- a carbon that owns a
double bond, "C(=O" or "C1=C" -- as merely "the token 'C'", because the motif
that identifies it lies ahead of the firing token, not behind it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RINGD = list("123456789")


def load(run: str, data: Path):
    D = json.loads((data / f"{run}.json").read_text())
    lay = D["binary"]
    buf = (data / f"{run}.bin").read_bytes()

    def arr(k):
        s = lay[k]
        dt = {"i4": "<i4", "u2": "<u2", "f4": "<f4"}[s["type"]]
        return np.frombuffer(buf, dtype=dt, count=s["count"], offset=s["offset"])

    return D, arr


def build(run: str, data: Path):
    D, arr = load(run, data)
    toff, tids = arr("tok_off"), arr("tok_ids")
    aoff, atok, au = arr("act_off"), arr("act_tok"), arr("act_u")
    V = np.array(D["vocab"], dtype=object)
    N = len(D["molecules"])
    split = np.array(D["seeds"]["0"]["split"])
    mol_t = np.repeat(np.arange(N), np.diff(toff))
    pos_t = np.concatenate([np.arange(toff[i + 1] - toff[i]) for i in range(N)])
    sym = V[tids.astype(np.int32)]
    ln = np.diff(toff)[mol_t]
    prev = np.where(pos_t > 0, np.roll(sym, 1), "^")
    prev2 = np.where(pos_t > 1, np.roll(sym, 2), "^")
    nxt = np.where(pos_t < ln - 1, np.roll(sym, -1), "$")
    nxt2 = np.where(pos_t < ln - 2, np.roll(sym, -2), "$")
    nxt3 = np.where(pos_t < ln - 3, np.roll(sym, -3), "$")
    runset = set("CNOSP=#")
    inrun = np.array([s in runset for s in sym])
    run_d = np.zeros(len(sym), dtype=np.int32)
    c = 0
    for k in range(len(sym)):
        c = c + 1 if (inrun[k] and pos_t[k] > 0) else (1 if inrun[k] else 0)
        run_d[k] = c
    T = len(sym)
    lin = np.full((N, int(pos_t.max()) + 1), -1, dtype=np.int64)
    lin[mol_t, pos_t] = np.arange(T)
    ctx = dict(D=D, aoff=aoff, atok=atok, au=au, N=N, T=T, lin=lin,
               pos_t=pos_t, mol_t=mol_t, sym=sym, prev=prev, prev2=prev2,
               nxt=nxt, nxt2=nxt2, nxt3=nxt3, run_d=run_d, split=split)
    return ctx


def candidates(c):
    pos_t, sym = c["pos_t"], c["sym"]
    prev, prev2, nxt, nxt2, nxt3 = c["prev"], c["prev2"], c["nxt"], c["nxt2"], c["nxt3"]
    run_d = c["run_d"]
    out = []
    for a in range(60):
        out.append((f"token index {a}", pos_t == a))
    for a in range(55):
        for w in (2, 3, 4, 6, 8, 10):
            out.append((f"every token at index {a}-{a+w-1}", (pos_t >= a) & (pos_t < a + w)))
    nring = np.isin(nxt, RINGD)
    for ch in ["C", "N", "O", "S", "=", "(", ")", "1", "2", "3", "#", "F"]:
        out.append((f"the token '{ch}'", sym == ch))
        out.append((f"the token right after '{ch}'", prev == ch))
        out.append((f"the token right before '{ch}'", nxt == ch))
        out.append((f"two tokens before '{ch}'", nxt2 == ch))
        for c2 in ["C", "N", "O", "=", "(", ")", "1"]:
            out.append((f"'{c2}' then '{ch}'", (prev == c2) & (sym == ch)))
    for c2 in ["C", "N", "O", "=", "1", "("]:
        out.append((f"two tokens after '{c2}'", prev2 == c2))
    for a in ["C", "N", "O", "S"]:
        at = sym == a
        out.append((f"a {a} with '=' two tokens later", at & (nxt2 == "=")))
        out.append((f"a {a} that owns a double bond, written '{a}(=' or '{a}1='",
                    at & ((nxt == "(") | nring) & (nxt2 == "=")))
        out.append((f"a {a} opening a branch", at & (nxt == "(")))
        out.append((f"a {a} carrying a ring-bond digit", at & nring))
    out.append(("the carbon of a carbonyl, 'C(=O'",
                (sym == "C") & (nxt == "(") & (nxt2 == "=") & (nxt3 == "O")))
    out.append(("a C or S that owns a double bond",
                np.isin(sym, ["C", "S"]) & ((nxt == "=") |
                                            (((nxt == "(") | nring) & (nxt2 == "=")))))
    out.append(("the atom right before a '='", nxt == "="))
    out.append(("nitrogen", sym == "N"))
    out.append(("nitrogen or oxygen", (sym == "N") | (sym == "O")))
    out.append(("an atom double-bonded to the previous one (the X in '=X')",
                (prev == "=") & np.isin(sym, ["C", "N", "O", "S"])))
    for lo in (2, 3, 4, 5):
        out.append((f"token {lo}+ into an unbroken atom/bond run", run_d >= lo))
    out.append(("token 4-7 of an unbroken atom/bond run", (run_d >= 4) & (run_d <= 7)))
    return out


def prf(pred, fire, mask):
    """precision = of predicted sites, how many fire; recall = of firings, how many predicted."""
    p, f = pred & mask, fire & mask
    tp = int((p & f).sum())
    prec = tp / max(int(p.sum()), 1)
    rec = tp / max(int(f.sum()), 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)


def main(argv):
    runs = argv or ["aux_x10", "aux_x4"]
    data = Path("viz/data")
    doc = {}
    for run in runs:
        c = build(run, data)
        D = c["D"]
        DER = np.isin(c["split"][c["mol_t"]], [0, 1])
        TST = c["split"][c["mol_t"]] == 2
        UNB = c["split"][c["mol_t"]] == 3
        assert not (DER & UNB).any() and not (TST & UNB).any()
        base = candidates(c)
        meta = {}
        for s in D["seeds"].values():
            for nd in s["nodes"]:
                meta.setdefault((nd["layer"], nd["latent"]), nd)
        mol_of_act = np.searchsorted(c["aoff"], np.arange(len(c["au"])), "right") - 1
        npos = int(c["pos_t"].max()) + 1
        out, res = {}, []
        L_REAL = int(D["n_layers"])
        INJ = list(D.get("inject_features") or [])
        for (l, i), nd in sorted(meta.items(), key=lambda kv: -(kv[1].get("attribution") or 0)):
            if INJ and l == L_REAL:
                # An injected channel is a known per-molecule scalar added to
                # every layer's decode, outside the TopK budget. It is "on" at
                # every token by construction, so the predicate search would
                # fit it "every token" at F1 1.0 and call that a finding. Its
                # label is its definition.
                nm = INJ[i] if i < len(INJ) else f"#{i}"
                ss = "".join(sk for sk in sorted(D["seeds"])
                             if any(x["latent"] == i and x["layer"] == l
                                    for x in D["seeds"][sk]["nodes"]))
                out[f"L{l}#{i}"] = dict(
                    label=f"injected feature '{nm}' (always on, not a latent)",
                    kind="injected", seeds=ss, confidence="exact",
                    test_f1=None, derive_f1=None,
                    test_precision=None, test_recall=None)
                continue
            jj = np.where(c["au"] == nd["u"])[0]
            fire = np.zeros(c["T"], dtype=bool)
            f = c["lin"][mol_of_act[jj], c["atok"][jj]]
            fire[f[f >= 0]] = True
            cands = list(base)
            fr = np.array([(fire & DER & (c["pos_t"] == a)).sum()
                           / max((DER & (c["pos_t"] == a)).sum(), 1) for a in range(npos)])
            hot = np.where(fr >= 0.80)[0]
            if 0 < len(hot) <= 12:
                cands.append((f"token indices {','.join(map(str, hot))}",
                              np.isin(c["pos_t"], hot)))
            toks = sorted(set(c["sym"][fire & DER]))
            good = [t for t in toks
                    if (fire & DER & (c["sym"] == t)).sum()
                    / max((DER & (c["sym"] == t)).sum(), 1) >= 0.5]
            if 0 < len(good) <= 4:
                out_lbl = ", ".join(repr(g) for g in good)
                cands.append((f"the token{'s' if len(good) > 1 else ''} {out_lbl}",
                              np.isin(c["sym"], good)))
            best = max(((n, p) + prf(p, fire, DER) for n, p in cands), key=lambda r: r[4])
            name, pv = best[0], best[1]
            pr, rc, f1 = prf(pv, fire, TST)
            ss = "".join(sk for sk in sorted(D["seeds"])
                         if any(x["latent"] == i and x["layer"] == l
                                for x in D["seeds"][sk]["nodes"]))
            kind = ("positional" if name.startswith(("token index", "every token", "token indices"))
                    else "structural" if "unbroken atom/bond run" in name else "context")
            out[f"L{l}#{i}"] = dict(label=name, kind=kind, seeds=ss,
                                    confidence="high" if f1 >= 0.90 else
                                    ("medium" if f1 >= 0.60 else "low"),
                                    test_f1=round(f1, 3), derive_f1=round(best[4], 3),
                                    test_precision=round(pr, 4), test_recall=round(rc, 4))
            res.append((f1, l, i, ss, name, pr, rc))
        doc[run] = out
        print(f"\n=== {run}: {len(res)} latents | fit on {int(DER.sum()):,} tokens "
              f"(train+select), scored on {int(TST.sum()):,} (test) | "
              f"{int(UNB.sum()):,} unblinded untouched")
        print(f"{'latent':<11}{'seeds':<7}{'label':<50}{'TESTF1':>7}{'prec':>7}{'rec':>7}")
        ninj = sum(1 for v in out.values() if v["kind"] == "injected")
        if ninj:
            print(f"  ({ninj} injected channels named, not fitted)")
        for f1, l, i, ss, name, pr, rc in sorted(res, reverse=True):
            print(f"L{l} #{i:<6}{ss:<7}{name[:48]:<50}{f1:>7.2f}{pr:>7.1%}{rc:>7.1%}")
    return doc


if __name__ == "__main__":
    doc = main(sys.argv[1:])
    import pathlib
    man = json.loads(pathlib.Path("viz/data/labels_manual.json").read_text())
    man["runs"].update(doc)
    man["_scoring"] = ("precision = share of predicted sites that fire; recall = share "
                       "of firings the predicate accounts for. An earlier version of the "
                       "search reported these two the wrong way round.")
    pathlib.Path("viz/data/labels_manual.json").write_text(json.dumps(man, indent=1))
    for run, lab in doc.items():
        p = pathlib.Path(f"viz/data/{run}.json")
        d = json.loads(p.read_text())
        for s in d["seeds"].values():
            for nd in s["nodes"]:
                m = lab.get(f"L{nd['layer']}#{nd['latent']}")
                if m:
                    nd["mlabel"] = m["label"]; nd["mkind"] = m["kind"]
                    nd["mconf"] = m["confidence"]; nd["mf1"] = m["test_f1"]
        p.write_text(json.dumps(d, separators=(",", ":")))
    print("\nlabels written")
