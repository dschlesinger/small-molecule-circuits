#!/usr/bin/env python
"""How much of a latent's best F1 is just the best of many guesses?

    python scripts/null_calibration.py --scores out/zinc_families/family_scores.json \
        --out out/zinc_families

Why
---
``zinc_family_scoring.py`` fits each latent the *best* predicate of three kinds
and reports its F1. "Best" is the catch: the family fit maximises over 54 SMARTS
groups, the token fit over a greedy union drawn from a 591-token vocabulary, and
the position fit over every window of width <= 16 in 64 bins (~900 windows). A
latent whose firing has nothing to do with chemistry still scores above zero on
all three, and the more predicates a kind offers, the higher that floor sits. The
three kinds are therefore *not* comparable at face value, and "F1 = 0.3" means
nothing until we know what 0.3 would have been by chance.

So this script measures the floor. The null hypothesis is:

    the latent fires on `A` tokens chosen at random, independently of chemistry,
    token identity and position, where `A` is its observed firing count

and the null statistic is the *same* fitting procedure applied to that random
firing set -- the maximum over the same search space, using the same greedy union
and window code imported from ``zinc_family_scoring``. Simulating the fit, rather
than a single predicate's F1, is what captures the selection effect.

Because F1 under this null depends only on `A` and on the corpus marginals (how
many tokens each family, token id and position bin covers), the simulation runs
on a grid of `A` and is interpolated per latent.

Passes
------
1. **tokens** -- rebuild the scored pass's per-token predicate table on CPU:
   tokenizer + RDKit only, no model, no GPU, same corpus, same ``--score-seed``,
   same keep/drop rules. Cached as an npz, and checked against the family counts
   recorded in the report so a mismatch is visible rather than silent.
2. **null** -- for each `A` on the grid, draw `--reps` random firing sets and fit
   all three kinds. Sampling is done over *cells* (unique family-bitmask x token
   id x position bin), which is exact: a multivariate hypergeometric over cells
   gives the same law as drawing `A` tokens without replacement.
3. **apply** -- per latent, compare the observed F1 to its null: an excess over
   the null's 95th percentile, an empirical p-value, and a Benjamini-Hochberg
   q-value over all latents of that kind. A kind only counts as explaining a
   latent if it clears q and the null's 99th percentile; the corrected winner is
   the surviving kind with the largest excess, else ``unexplained``.

Caveat
------
The family null maximises over the 54 single families but does not grow the
greedy chain of unions (which would need a per-rep joint over bitmasks). Chains
were measured to add a median 0.002 F1 in the real fit, so the family floor here
is understated by about that much -- the one place this correction is slightly
generous rather than conservative.

The null also assumes firings are placed independently across tokens. Real
latents fire in clusters within a molecule, which this does not reproduce; for
the position kind in particular, a clustered null would sit somewhat higher.
Treat the position numbers as the least conservative of the three.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import zinc_family_scoring as z  # noqa: E402

KINDS = ("family", "token", "position")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scores", default="out/zinc_families/family_scores.json",
                   help="report written by zinc_family_scoring.py")
    p.add_argument("--out", default="out/zinc_families")
    p.add_argument("--tokens-cache", default=None,
                   help="npz of the per-token table (default: OUT/null_tokens.npz)")
    p.add_argument("--n-score", type=int, default=None,
                   help="molecules to rebuild (default: the report's own --n-score)")
    p.add_argument("--reps", type=int, default=200, help="null draws per grid point")
    p.add_argument("--grid", type=int, default=24, help="grid points in log(A)")
    p.add_argument("--fdr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rebuild", action="store_true", help="ignore the token cache")
    return p.parse_args(argv)


# ======================================================================================
# pass 1 -- per-token predicate table, CPU only
# ======================================================================================
def build_tokens(args, report):
    """Replay the scored pass's bookkeeping without the model.

    Returns ``(bits, tok, pos)`` over kept atom tokens: the family bitmask, the
    token id and the clamped position bin. Identical keep/drop rules to
    ``zinc_family_scoring.score_pass``, so the marginals match that pass.
    """
    from rdkit import Chem, RDLogger
    from transformers import AutoTokenizer

    RDLogger.DisableLog("rdApp.*")
    ra = report["args"]
    families = z.FAMILY_SETS[ra["families"]]()
    fam_names = sorted(families)
    patt = {g: Chem.MolFromSmarts(families[g]) for g in fam_names}
    n_pos = ra["n_pos_bins"]
    n = args.n_score or ra["n_score"]

    tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    stream_args = argparse.Namespace(
        smiles_file=ra["smiles_file"], smiles_column=ra["smiles_column"],
        hf_name=ra["hf_name"],
    )
    stream = z.iter_smiles(stream_args, n, ra["score_seed"])

    bits_all, tok_all, pos_all = [], [], []
    kept = dropped = 0
    for batch in stream.batches(256):
        enc = tokenizer(list(batch), add_special_tokens=False,
                        truncation=True, max_length=256)
        for smi, ids in zip(batch, enc["input_ids"]):
            toks = tokenizer.convert_ids_to_tokens(ids)
            atom_of, clean = z.atom_index_per_token(toks)
            m = Chem.MolFromSmiles(smi)
            if m is None:
                dropped += 1
                continue
            n_atom_tok = sum(1 for x in atom_of if x >= 0)
            if not clean or n_atom_tok != m.GetNumAtoms():
                dropped += 1
                continue
            in_g = []
            for g in fam_names:
                s: set[int] = set()
                for match in m.GetSubstructMatches(patt[g]):
                    s.update(match)
                in_g.append(s)
            for t_local, ai in enumerate(atom_of):
                if ai < 0:
                    continue
                b = 0
                for gi, s in enumerate(in_g):
                    if ai in s:
                        b |= 1 << gi
                bits_all.append(b)
                tok_all.append(ids[t_local])
                pos_all.append(min(t_local, n_pos - 1))
            kept += 1
        if kept and kept % 5000 < 256:
            print(f"[tokens] {kept:,}/{n:,} molecules, {len(tok_all):,} tokens", flush=True)

    print(f"[tokens] kept {kept:,} molecules, dropped {dropped:,}, "
          f"{len(tok_all):,} atom tokens")
    return (np.array(bits_all, dtype=np.int64),
            np.array(tok_all, dtype=np.int32),
            np.array(pos_all, dtype=np.int16),
            fam_names)


def load_tokens(args, report):
    path = args.tokens_cache or os.path.join(args.out, "null_tokens.npz")
    if os.path.exists(path) and not args.rebuild:
        d = np.load(path, allow_pickle=True)
        print(f"[tokens] reused {path} ({len(d['tok']):,} tokens)")
        return d["bits"], d["tok"], d["pos"], list(d["fam_names"])
    bits, tok, pos, fam_names = build_tokens(args, report)
    np.savez_compressed(path, bits=bits, tok=tok, pos=pos, fam_names=np.array(fam_names))
    print(f"[tokens] cached to {path}")
    return bits, tok, pos, fam_names


def check_marginals(report, bits, fam_names):
    """The rebuilt table must reproduce the report's family counts."""
    want = report["family_token_counts"]
    got = {g: int(((bits >> gi) & 1).sum()) for gi, g in enumerate(fam_names)}
    # compare as fractions of the table: a partial rebuild (--n-score) is still
    # faithful if every family keeps its share of the tokens
    wtot = max(1, sum(want.values()))
    gtot = max(1, sum(got.values()))
    bad = {g: (want[g], got[g]) for g in fam_names
           if want[g] and abs(got[g] / gtot - want[g] / wtot) > 0.02 * (want[g] / wtot) + 1e-5}
    if bad:
        print("\n!! rebuilt family counts differ from the report (want, got):")
        for g, (w, o) in sorted(bad.items(), key=lambda kv: -kv[1][0])[:12]:
            print(f"     {g:<22} {w:>8,} {o:>8,}")
        print("   the null is only as good as these marginals -- check the seed\n")
    else:
        print("[check] rebuilt family counts match the report")
    return got


# ======================================================================================
# pass 2 -- null simulation
# ======================================================================================
def cells_of(bits, tok, pos, n_pos, vocab):
    """Collapse tokens to unique (bitmask, token id, position bin) cells.

    Drawing A tokens without replacement is exactly a multivariate hypergeometric
    over these cells, which is what makes the simulation cheap and exact.
    """
    key = np.stack([bits, tok.astype(np.int64), pos.astype(np.int64)], axis=1)
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    print(f"[null] {len(uniq):,} distinct cells over {len(bits):,} tokens")
    return uniq, cnt.astype(np.int64)


def null_grid(args, uniq, cnt, fam_names, n_pos, vocab, a_min, a_max):
    rng = np.random.default_rng(args.seed)
    G = len(fam_names)
    N = int(cnt.sum())

    cell_bits = uniq[:, 0]
    cell_tok = uniq[:, 1].astype(np.int64)
    cell_pos = uniq[:, 2].astype(np.int64)
    # [cells, G] membership, float32 for the matmul
    member = np.zeros((len(uniq), G), dtype=np.float32)
    for gi in range(G):
        member[:, gi] = ((cell_bits >> gi) & 1).astype(np.float32)
    pos_oh = np.zeros((len(uniq), n_pos), dtype=np.float32)
    pos_oh[np.arange(len(uniq)), cell_pos] = 1.0

    fam_count = (member * cnt[:, None]).sum(axis=0).astype(np.float64)
    pos_count = (pos_oh * cnt[:, None]).sum(axis=0).astype(np.float64)
    tok_count = np.bincount(cell_tok, weights=cnt, minlength=vocab).astype(np.float64)

    cap = int(0.9 * N)
    if a_max > cap:
        print(f"[null] clipping the grid at {cap:,} firings (90% of {N:,} tokens); "
              f"latents above that are scored at the cap")
        a_max = cap
    grid = np.unique(np.round(np.geomspace(a_min, min(a_max, cap), args.grid)).astype(np.int64))
    out = {k: {"mean": [], "p95": [], "p99": [], "draws": []} for k in KINDS}
    for ai, A in enumerate(grid):
        R = args.reps
        sel = rng.multivariate_hypergeometric(cnt, int(A), size=R,
                                              method="marginals").astype(np.float32)
        actual = np.full(R, float(A))
        fam_hist = sel @ member                      # [R, G]
        pos_hist = sel @ pos_oh                      # [R, n_pos]
        tok_hist = np.zeros((R, vocab), dtype=np.float64)
        for r in range(R):
            tok_hist[r] = np.bincount(cell_tok, weights=sel[r], minlength=vocab)

        fam_f1 = z.f1(fam_hist.astype(np.float64), fam_count[None, :], actual[:, None])
        draws = {
            "family": fam_f1.max(axis=1),
            "token": z.best_disjoint_union(tok_hist, tok_count, actual)[0],
            "position": z.best_window(pos_hist.astype(np.float64), pos_count,
                                      actual, 16)[0],
        }
        for k in KINDS:
            d = draws[k]
            out[k]["mean"].append(float(d.mean()))
            out[k]["p95"].append(float(np.quantile(d, 0.95)))
            out[k]["p99"].append(float(np.quantile(d, 0.99)))
            out[k]["draws"].append(d)
        print(f"[null] A={A:>8,}  " + "  ".join(
            f"{k} mean {out[k]['mean'][-1]:.3f} p99 {out[k]['p99'][-1]:.3f}"
            for k in KINDS), flush=True)
    return grid, out, {"family": fam_count, "position": pos_count, "token": tok_count}, N


# ======================================================================================
# pass 3 -- apply to the observed latents
# ======================================================================================
def bh_qvalues(p):
    """Benjamini-Hochberg over a 1-D array of p-values."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def apply_null(rows, grid, null, fdr):
    A = np.array([r["firings_scored"] for r in rows], dtype=np.float64)
    gi = np.clip(np.searchsorted(grid, A), 0, len(grid) - 1)  # nearest grid point in log A
    lo = np.clip(gi - 1, 0, len(grid) - 1)
    pick = np.where(np.abs(np.log(grid[gi] / A)) <= np.abs(np.log(grid[lo] / A)), gi, lo)

    stats = {}
    for k in KINDS:
        obs = np.array([r[k + "_f1"] for r in rows])
        mean = np.array(null[k]["mean"])[pick]
        p95 = np.array(null[k]["p95"])[pick]
        p99 = np.array(null[k]["p99"])[pick]
        pv = np.empty(len(rows))
        for i, (o, g) in enumerate(zip(obs, pick)):
            d = null[k]["draws"][g]
            pv[i] = (1.0 + float((d >= o).sum())) / (1.0 + len(d))
        q = bh_qvalues(pv)
        stats[k] = {"obs": obs, "null_mean": mean, "null_p95": p95, "null_p99": p99,
                    "excess": obs - p95, "p": pv, "q": q,
                    "pass": (q < fdr) & (obs > p99)}
    return stats


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    report = json.load(open(args.scores))
    n_pos = report["args"]["n_pos_bins"]

    bits, tok, pos, fam_names = load_tokens(args, report)
    check_marginals(report, bits, fam_names)
    vocab = int(max(591, tok.max() + 1))
    uniq, cnt = cells_of(bits, tok, pos, n_pos, vocab)

    all_A = [r["firings_scored"] for rows in report["latents"].values() for r in rows]
    grid, null, marg, N = null_grid(args, uniq, cnt, fam_names, n_pos, vocab,
                                    max(10, min(all_A)), max(all_A))

    summary = {"n_tokens": int(N), "grid": grid.tolist(), "fdr": args.fdr,
               "reps": args.reps, "null": {}, "runs": {}}
    for k in KINDS:
        summary["null"][k] = {q: null[k][q] for q in ("mean", "p95", "p99")}

    for name, rows in report["latents"].items():
        st = apply_null(rows, grid, null, args.fdr)
        corrected = []
        for i, r in enumerate(rows):
            surv = [k for k in KINDS if st[k]["pass"][i]]
            win = max(surv, key=lambda k: st[k]["excess"][i]) if surv else "unexplained"
            rec = dict(r)
            rec["corrected_winner"] = win
            for k in KINDS:
                rec[k + "_null_p95"] = float(st[k]["null_p95"][i])
                rec[k + "_excess"] = float(st[k]["excess"][i])
                rec[k + "_q"] = float(st[k]["q"][i])
            corrected.append(rec)
        summary["runs"][name] = corrected
        report_run(name, rows, st, corrected, args.fdr)

    path = os.path.join(args.out, "null_corrected.json")
    with open(path, "w") as f:
        json.dump(summary, f)
    print(f"\nwrote {path}")
    return 0


def report_run(name, rows, st, corrected, fdr):
    from collections import Counter

    n = len(rows)
    print(f"\n=== {name}: {n} latents ===")
    print(f"  {'kind':<9} {'median obs':>10} {'median null':>11} "
          f"{'median excess':>13} {'q<' + str(fdr):>8} {'+p99':>8}")
    for k in KINDS:
        s = st[k]
        print(f"  {k:<9} {np.median(s['obs']):>10.3f} {np.median(s['null_p95']):>11.3f} "
              f"{np.median(s['excess']):>13.3f} {int((s['q'] < fdr).sum()):>8} "
              f"{int(s['pass'].sum()):>8}")
    raw = Counter(r["winner"] for r in rows)
    cor = Counter(r["corrected_winner"] for r in corrected)
    print(f"  raw winners       : " + "  ".join(f"{k} {raw[k]}" for k in KINDS))
    print(f"  corrected winners : " + "  ".join(
        f"{k} {cor[k]}" for k in KINDS) + f"  unexplained {cor['unexplained']}")
    expl = [r for r in corrected if r["corrected_winner"] != "unexplained"]
    print(f"  explained: {len(expl)}/{n} ({100 * len(expl) / max(1, n):.1f}%)")
    by_layer = Counter((r["layer"], r["corrected_winner"]) for r in expl)
    for L in sorted({r["layer"] for r in corrected}):
        tot = sum(by_layer[(L, k)] for k in KINDS)
        if not tot:
            continue
        print(f"    L{L}: " + "  ".join(
            f"{k} {by_layer[(L, k)] / tot:.2f}" for k in KINDS) + f"   (n={tot})")
    for k in KINDS:
        top = sorted([r for r in expl if r["corrected_winner"] == k],
                     key=lambda r: -r[k + "_excess"])[:8]
        if not top:
            continue
        print(f"  strongest {k}:")
        for r in top:
            extra = (",".join(r["family_terms"][:2]) if k == "family" else
                     ",".join(r["token_terms"][:3]) if k == "token" else
                     str(r["position_window"]))
            print(f"    L{r['layer']} #{r['latent']:<5} obs {r[k + '_f1']:.3f} "
                  f"null95 {r[k + '_null_p95']:.3f} excess {r[k + '_excess']:+.3f} "
                  f"fires {r['firings_scored']:>7,}  {extra}")


if __name__ == "__main__":
    import traceback

    try:
        code = main() or 0
    except SystemExit as e:
        code = e.code if not isinstance(e.code, str) else (print(e.code, file=sys.stderr) or 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
