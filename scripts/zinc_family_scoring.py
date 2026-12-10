#!/usr/bin/env python
"""Is a latent a chemical-family detector, a token detector, or a position check?

    python scripts/zinc_family_scoring.py --runs aux_x10,aux_x4 \
        --n-stream 5000000 --n-score 50000 --out out/zinc_families

Why
---
Many circuit latents in this repo look like *token-index checks*: they fire at a
fixed offset into the SMILES string rather than on a chemical motif. The working
hypothesis is that these are artifacts of pretraining on ZINC -- the corpus the
CLT was fit to -- and not properties of the PXR set where we happened to notice
them. If so, the same latents should look positional on ZINC too, and no family
label should beat the positional one.

That is only a real test if all three explanations are scored the same way, on
the same tokens, with the same metric. So for every latent in both dictionaries
we fit the best predicate of each of three kinds and report the F1 of each:

``family``     the token's atom is in functional group *g* (RDKit SMARTS), or in
               any of a small union of groups
``token``      the token's identity is *t*, or one of a union of token ids
``position``   the token's index into the molecule falls in a window [a, b)

The predicate predicts *whether the latent fires on that token*:

    TP = |P and fires|,  predicted = |P|,  actual = |fires|
    F1 = 2 TP / (predicted + actual)

which is the same scoring the manual labels in ``viz/data/labels_manual.json``
are held to, so the numbers are comparable to the ones already in the UI.

Unions are grown greedily under the break-even rule: adding a disjunct with hit
rate ``h`` raises F1 exactly when ``h > F1 / 2``. (Immediate from
``F1 = 2 TP / (predicted + actual)``.) Token ids and position bins are disjoint,
so their unions are exact in one pass. Functional groups *overlap* -- an atom can
be in both ``ketone`` and ``alkene`` -- so a union of them cannot be scored from
marginal counts. Those get a second pass over the scored subset that measures the
joint exactly (``--chain``); set ``--chain 1`` to skip it and keep single
families only.

Passes
------
1. **stream** (``--n-stream``, default 5M): no RDKit. Per-latent firing counts,
   activation moments, position histogram, token-identity histogram. This is the
   pass that needs the full corpus -- it establishes which latents are alive on
   ZINC at all and what their positional profile looks like at scale.
2. **score** (``--n-score``, default 50k): RDKit parses each molecule, SMARTS
   match per family, token -> atom mapping. All three predicate families are
   re-accumulated here, restricted to these tokens, so the F1 comparison is on
   identical data. 50k molecules is ~2M tokens; a latent at the TopK rate fires
   ~8k times (x10) or ~21k times (x4), and a family covering 1% of atoms has
   ~20k positives. Rare families (phosphate, iodide) will be thin -- the report
   flags any family with fewer than ``--min-family-tokens`` positives rather
   than quietly scoring them.
3. **chain** (optional): exact joint TP for each latent's candidate family union.

Cross-dictionary linking
------------------------
Latent indices do not correspond between x4 and x10. With ``--link`` the scored
pass also accumulates a co-firing matrix over the top ``--link-top`` latents of
each dictionary (by firing count), giving a Jaccard over tokens. Two latents that
fire on the same tokens are the same feature found twice, whatever their indices
and whatever label each was given.

Writes nothing to the viz data and reads no PXR data at all.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from molcircuits.config import DataConfig  # noqa: E402
from molcircuits.data.smiles import build_smiles_stream  # noqa: E402
from molcircuits.eval.latent_labels import FUNCTIONAL_GROUPS  # noqa: E402
from molcircuits.models.registry import build_model  # noqa: E402
from molcircuits.train.trainer import load_clt_from_checkpoint  # noqa: E402

#: Where training writes them (``train.out_dir`` in each run's config). A local
#: copy laid out differently is pointed at with ``--ckpt NAME=PATH``.
CKPT = {
    "aux_x10": "out/clt_aux_x10/ckpt_150000.pt",
    "aux_x4": "out/clt_aux_x4/ckpt_150000.pt",
}

#: Families beyond the functional groups: coarse atom-identity and topology
#: predicates. A latent that is "really" an aromatic-carbon detector should be
#: allowed to say so rather than being forced to pick a functional group.
EXTRA_FAMILIES: dict[str, str] = {
    "atom_C_aliphatic": "[C]",
    "atom_C_aromatic": "[c]",
    "atom_N_any": "[#7]",
    "atom_O_any": "[#8]",
    "atom_S_any": "[#16]",
    "atom_halogen": "[F,Cl,Br,I]",
    "in_ring": "[R]",
    "ring_fusion": "[R2]",
    "aromatic_any": "[a]",
    "sp3_carbon": "[CX4]",
    "sp2_carbon": "[CX3]",
    "hetero_in_ring": "[R;!#6]",
    "h_donor": "[!$([#6,H0,-,-2,-3])]",
    "h_acceptor": "[$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),$([nH0,o,s;+0])]",
}

FAMILY_SETS = {
    "groups": lambda: dict(FUNCTIONAL_GROUPS),
    "extra": lambda: dict(EXTRA_FAMILIES),
    "all": lambda: {**FUNCTIONAL_GROUPS, **EXTRA_FAMILIES},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--runs", default="aux_x10,aux_x4",
                   help="comma-separated dictionaries to score in one model pass")
    p.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH",
                   help="override a run's checkpoint path (repeatable)")
    p.add_argument("--n-stream", type=int, default=5_000_000,
                   help="molecules for the no-RDKit statistics pass (0 to skip)")
    p.add_argument("--n-score", type=int, default=50_000,
                   help="molecules for the RDKit family-scoring pass")
    p.add_argument("--families", default="all", choices=sorted(FAMILY_SETS))
    p.add_argument("--hf-name", default="sagawa/ZINC-canonicalized",
                   help="HF dataset; the corpus the CLT was trained on")
    p.add_argument("--smiles-file", default=None,
                   help="use a local .txt/.smi instead of the HF stream")
    p.add_argument("--smiles-column", default="smiles")
    p.add_argument("--stream-seed", type=int, default=0)
    p.add_argument("--score-seed", type=int, default=1,
                   help="different seed so the scored subset is not the stream head")
    p.add_argument("--n-pos-bins", type=int, default=64,
                   help="absolute token-index bins; the last one is the overflow bin")
    p.add_argument("--max-window", type=int, default=16,
                   help="widest position window considered, in bins")
    p.add_argument("--chain", type=int, default=5,
                   help="max families in a union; 1 disables the exact second pass")
    p.add_argument("--min-firings", type=int, default=200,
                   help="skip a latent firing on fewer tokens than this in the scored pass")
    p.add_argument("--min-family-tokens", type=int, default=500,
                   help="flag a family with fewer positive tokens than this as under-powered")
    p.add_argument("--link", action="store_true",
                   help="accumulate the cross-dictionary co-firing matrix")
    p.add_argument("--link-top", type=int, default=512,
                   help="latents per dictionary in the co-firing matrix")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="out/zinc_families")
    p.add_argument("--progress-every", type=int, default=50_000)
    return p.parse_args(argv)


# ======================================================================================
# token -> atom mapping
# ======================================================================================
import re  # noqa: E402

_ATOM_RE = re.compile(r"^(\[[^\]]*\]|Br|Cl|[BCNOPSFIbcnops])$")


def atom_index_per_token(tokens: list[str]) -> tuple[list[int], bool]:
    """``(token position -> atom index or -1, every token was recognised)``.

    The second element is False when a token is neither an atom nor known SMILES
    punctuation, which is how a BPE merge would show up. Those molecules are
    dropped rather than silently mis-mapped.
    """
    out: list[int] = []
    n = 0
    clean = True
    for t in tokens:
        if _ATOM_RE.match(t):
            out.append(n)
            n += 1
        else:
            out.append(-1)
            if len(t) > 1 or t not in "()[]=#-+/\\@%.:~$0123456789":
                clean = False
    return out, clean


# ======================================================================================
# accumulators
# ======================================================================================
class RunAccum:
    """Per-dictionary counters. Shapes are ``[L, F, ...]``."""

    def __init__(self, name, clt, n_pos, vocab_size, n_fam, device):
        self.name = name
        self.clt = clt
        L, F = int(clt.n_layers), int(clt.d_latent)
        self.L, self.F = L, F
        z = lambda *s: torch.zeros(*s, dtype=torch.int64, device=device)  # noqa: E731
        # stream pass
        self.s_fires = z(L, F)
        self.s_pos = z(L, F, n_pos)
        self.s_tok = z(L, F, vocab_size)
        self.s_act_sum = torch.zeros(L, F, dtype=torch.float64, device=device)
        self.s_act_max = torch.zeros(L, F, dtype=torch.float32, device=device)
        # scored pass (same tokens for all three predicate kinds)
        self.c_fires = z(L, F)
        self.c_pos = z(L, F, n_pos)
        self.c_tok = z(L, F, vocab_size)
        self.c_fam = z(L, F, n_fam)
        # exact chain pass, filled later
        self.chain_tp = None
        self.chain_fams = None


def topk_indices(acts: torch.Tensor) -> torch.Tensor:
    """``[L, N]`` -> nonzero latent indices as a dense ``[L, N, k]`` is not safe
    (TopK can emit fewer than k when ties hit zero), so return a flat COO form:
    ``(layer, token, latent)`` triples."""
    return acts.nonzero(as_tuple=False)


@torch.no_grad()
def encode_batch(model, clts, smiles, device):
    """One model pass, every dictionary encoded off it.

    Returns ``(acts_per_run, ids, pos, keep)`` where ``acts_per_run[r]`` is
    ``[L, N, F]`` over the ``N`` real tokens of the batch, ``ids[N]`` are token
    ids, ``pos[N]`` the index of each token within its own molecule, and
    ``keep`` maps each real token back to ``(molecule, position)``.
    """
    io = model.mlp_io(smiles, keep_special_tokens=False)
    L, B, T, d = io.inputs.shape
    mask = io.mask.to(device)  # [B, T]
    flat = io.inputs.reshape(L, B * T, d).to(device, torch.float32)
    sel = mask.reshape(-1)
    out = []
    for clt in clts:
        a, _ = clt.encode(flat)  # [L, B*T, F]
        out.append(a[:, sel, :])
    ids = io.input_ids.to(device).reshape(-1)[sel]
    # index of each real token within its molecule
    pos_full = (mask.cumsum(dim=1) - 1).reshape(-1)[sel]
    mol_full = torch.arange(B, device=device).unsqueeze(1).expand(B, T).reshape(-1)[sel]
    return out, ids, pos_full, mol_full


def iter_smiles(args, n, seed):
    cfg = DataConfig(
        source="file" if args.smiles_file else "hf",
        path=args.smiles_file,
        smiles_column=args.smiles_column,
        hf_name=None if args.smiles_file else args.hf_name,
        hf_streaming=True,
        canonicalize=False,
        drop_invalid=True,
        randomize=False,
        max_smiles_chars=400,
        shuffle_buffer=10_000,
        seed=seed,
        limit=n,
        repeat=False,
    )
    return build_smiles_stream(cfg)


# ======================================================================================
# pass 1 -- statistics at corpus scale, no RDKit
# ======================================================================================
@torch.no_grad()
def stream_pass(args, model, runs, n_pos):
    zero_pos = torch.zeros(n_pos, dtype=torch.int64, device=args.device)
    zero_tok = torch.zeros(runs[0].s_tok.shape[-1], dtype=torch.int64, device=args.device)
    if args.n_stream <= 0:
        print("[stream] skipped -- stream columns in the report will read 0")
        return 0, zero_pos, zero_tok
    stream = iter_smiles(args, args.n_stream, args.stream_seed)
    seen = 0
    t0 = time.time()
    pos_count, tok_count = zero_pos, zero_tok
    for batch in stream.batches(args.batch_size):
        acts, ids, pos, _ = encode_batch(model, [r.clt for r in runs], batch, args.device)
        pb = pos.clamp(max=n_pos - 1)
        pos_count.index_add_(0, pb, torch.ones_like(pb))
        tok_count.index_add_(0, ids, torch.ones_like(ids))
        for r, a in zip(runs, acts):
            nz = a.nonzero(as_tuple=False)  # [M, 3] = (layer, token, latent)
            l, t, u = nz[:, 0], nz[:, 1], nz[:, 2]
            lin = l * r.F + u
            one = torch.ones_like(lin)
            r.s_fires.view(-1).index_add_(0, lin, one)
            r.s_pos.view(-1).index_add_(0, lin * n_pos + pb[t], one)
            r.s_tok.view(-1).index_add_(0, lin * tok_count.numel() + ids[t], one)
            v = a[l, t, u]
            r.s_act_sum.view(-1).index_add_(0, lin, v.to(torch.float64))
            r.s_act_max.view(-1).scatter_reduce_(0, lin, v, reduce="amax")
        seen += len(batch)
        if seen % args.progress_every < args.batch_size:
            rate = seen / max(1e-9, time.time() - t0)
            print(f"[stream] {seen:,}/{args.n_stream:,}  {rate:,.0f} mol/s", flush=True)
    print(f"[stream] done {seen:,} molecules in {time.time() - t0:.0f}s")
    return seen, pos_count, tok_count


_STREAM_FIELDS = ("s_fires", "s_pos", "s_tok", "s_act_sum", "s_act_max")


def cached_stream_pass(args, model, runs, n_pos, names):
    """The stream pass is the long one (~30 min for 5M on an L40S) and depends on
    nothing the later passes change, so keep its counters and reuse them when the
    same checkpoints, corpus, sample and binning are asked for again."""
    key = {
        "ckpt": {n: os.path.abspath(CKPT[n]) for n in names},
        "ckpt_bytes": {n: os.path.getsize(CKPT[n]) for n in names},
        "n_stream": args.n_stream, "stream_seed": args.stream_seed,
        "hf_name": args.hf_name, "smiles_file": args.smiles_file,
        "smiles_column": args.smiles_column, "n_pos": n_pos,
    }
    path = os.path.join(args.out, "stream_cache.pt")
    if args.n_stream > 0 and os.path.exists(path):
        blob = torch.load(path, map_location=args.device, weights_only=False)
        if blob.get("key") == key:
            for r in runs:
                for f in _STREAM_FIELDS:
                    getattr(r, f).copy_(blob["runs"][r.name][f])
            print(f"[stream] reused {path} ({blob['seen']:,} molecules)")
            return blob["seen"], blob["pos_count"], blob["tok_count"]
        print(f"[stream] {path} is for different inputs -- recomputing")
    seen, pos_count, tok_count = stream_pass(args, model, runs, n_pos)
    if seen > 0:
        torch.save({
            "key": key, "seen": seen, "pos_count": pos_count, "tok_count": tok_count,
            "runs": {r.name: {f: getattr(r, f) for f in _STREAM_FIELDS} for r in runs},
        }, path)
        print(f"[stream] cached counters to {path}")
    return seen, pos_count, tok_count


# ======================================================================================
# pass 2 -- family scoring with RDKit
# ======================================================================================
@torch.no_grad()
def score_pass(args, model, runs, families, n_pos, tokenizer):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    patt = {g: Chem.MolFromSmarts(s) for g, s in families.items()}
    bad = [g for g, p in patt.items() if p is None]
    if bad:
        raise SystemExit(f"SMARTS failed to compile: {bad}")
    fam_names = sorted(families)
    G = len(fam_names)
    dev = args.device

    fam_count = torch.zeros(G, dtype=torch.int64, device=dev)
    pos_count = torch.zeros(n_pos, dtype=torch.int64, device=dev)
    tok_count = torch.zeros(runs[0].c_tok.shape[-1], dtype=torch.int64, device=dev)
    maskhist: Counter = Counter()
    link = None
    if args.link:
        link = {
            "pair": torch.zeros(args.link_top, args.link_top, dtype=torch.int64, device=dev),
            "sel": None,
        }

    stream = iter_smiles(args, args.n_score, args.score_seed)
    kept = dropped_parse = dropped_map = 0
    smiles_kept: list[str] = []
    t0 = time.time()

    for batch in stream.batches(args.batch_size):
        acts, ids, pos, mol = encode_batch(model, [r.clt for r in runs], batch, dev)
        ids_cpu = ids.cpu().numpy()
        mol_cpu = mol.cpu().numpy()
        tok_strs = tokenizer.convert_ids_to_tokens(ids_cpu.tolist())

        # per-token family bit vector, built molecule by molecule
        n_tok = len(ids_cpu)
        fam_bits = np.zeros(n_tok, dtype=np.int64)   # bitmask over families
        fam_mat = np.zeros((n_tok, G), dtype=np.int64)  # index_add_ into int64 c_fam
        good = np.zeros(n_tok, dtype=bool)

        starts = np.searchsorted(mol_cpu, np.arange(len(batch)), side="left")
        ends = np.searchsorted(mol_cpu, np.arange(len(batch)), side="right")
        for bi, smi in enumerate(batch):
            a, b = int(starts[bi]), int(ends[bi])
            if b <= a:
                continue
            toks = tok_strs[a:b]
            atom_of, clean = atom_index_per_token(toks)
            m = Chem.MolFromSmiles(smi)
            if m is None:
                dropped_parse += 1
                continue
            n_atoms = m.GetNumAtoms()
            n_atom_tok = sum(1 for x in atom_of if x >= 0)
            if not clean or n_atom_tok != n_atoms:
                # a BPE merge, or truncation at max_length: the atom mapping
                # would be wrong, so this molecule is not scored at all.
                dropped_map += 1
                continue
            in_g = {}
            for gi, g in enumerate(fam_names):
                s: set[int] = set()
                for match in m.GetSubstructMatches(patt[g]):
                    s.update(match)
                in_g[gi] = s
            for t_local, ai in enumerate(atom_of):
                if ai < 0:
                    continue
                t = a + t_local
                good[t] = True
                bits = 0
                for gi in range(G):
                    if ai in in_g[gi]:
                        fam_mat[t, gi] = 1
                        bits |= 1 << gi
                fam_bits[t] = bits
            kept += 1
            smiles_kept.append(smi)

        if not good.any():
            continue
        keep_t = torch.from_numpy(good).to(dev)
        fam_t = torch.from_numpy(fam_mat).to(dev)[keep_t]
        ids_k = ids[keep_t]
        pb = pos[keep_t].clamp(max=n_pos - 1)
        maskhist.update(fam_bits[good].tolist())

        fam_count += fam_t.sum(dim=0)
        pos_count.index_add_(0, pb, torch.ones_like(pb))
        tok_count.index_add_(0, ids_k, torch.ones_like(ids_k))

        for r, a_all in zip(runs, acts):
            a_k = a_all[:, keep_t, :]
            nz = a_k.nonzero(as_tuple=False)
            l, t, u = nz[:, 0], nz[:, 1], nz[:, 2]
            lin = l * r.F + u
            one = torch.ones_like(lin)
            r.c_fires.view(-1).index_add_(0, lin, one)
            r.c_pos.view(-1).index_add_(0, lin * n_pos + pb[t], one)
            r.c_tok.view(-1).index_add_(0, lin * tok_count.numel() + ids_k[t], one)
            r.c_fam.view(-1, G).index_add_(0, lin, fam_t[t])

        if args.link and len(runs) == 2:
            _accum_link(link, runs, acts, keep_t, args.link_top)

        if kept % args.progress_every < args.batch_size and kept:
            print(f"[score] {kept:,} kept  ({time.time() - t0:.0f}s)", flush=True)

    print(f"[score] kept {kept:,}  dropped {dropped_parse:,} unparseable, "
          f"{dropped_map:,} unmappable  ({time.time() - t0:.0f}s)")
    return {
        "fam_names": fam_names,
        "fam_count": fam_count,
        "pos_count": pos_count,
        "tok_count": tok_count,
        "maskhist": maskhist,
        "n_kept": kept,
        "dropped_parse": dropped_parse,
        "dropped_map": dropped_map,
        "link": link,
        "smiles_kept": smiles_kept,
    }


def _accum_link(link, runs, acts, keep_t, top):
    """Co-firing counts between the two dictionaries' candidate latents.

    ``link['sel'][r]`` is the ``[top]`` global latent index (layer * F + latent)
    chosen for dictionary ``r``; it is fixed on the first batch from the stream
    pass's firing counts, so the matrix is over a stable candidate set.
    """
    if link["sel"] is None:
        link["sel"] = []
        for r in runs:
            counts = r.s_fires if r.s_fires.sum() > 0 else r.c_fires
            idx = torch.argsort(counts.view(-1), descending=True)[:top]
            link["sel"].append(idx)
    membership = []
    for r, a_all, sel in zip(runs, acts, link["sel"]):
        a_k = a_all[:, keep_t, :]
        L, N, F = a_k.shape
        flat = (a_k != 0).permute(1, 0, 2).reshape(N, L * F)
        membership.append(flat[:, sel].to(torch.float32))  # [N, top]
    link["pair"] += (membership[0].T @ membership[1]).to(torch.int64)


# ======================================================================================
# pass 3 -- exact joint TP for candidate family unions
# ======================================================================================
@torch.no_grad()
def chain_pass(args, model, runs, scored, tokenizer, families):
    """Re-stream the scored subset and measure each latent's family *union*
    exactly, as a bitmask intersection, for every prefix of its candidate chain.

    ``predicted`` for a union needs no pass: it is the number of tokens whose own
    family bitmask intersects the union, which the mask histogram already has.
    Only ``TP`` -- which depends jointly on firing and family -- needs the data.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    fam_names = scored["fam_names"]
    patt = {g: Chem.MolFromSmarts(families[g]) for g in fam_names}
    G, C, dev = len(fam_names), args.chain, args.device

    # chain_fams[r] : [L*F, C] family index, -1 where the chain is shorter
    for r in runs:
        hit = r.c_fam.view(-1, G).to(torch.float64)
        denom = scored["fam_count"].to(torch.float64).clamp_min(1.0)
        rate = hit / denom  # hit rate of each family for each latent
        order = torch.argsort(rate, dim=1, descending=True)[:, :C]
        r.chain_fams = order
        r.chain_mask = torch.zeros(order.shape[0], C, dtype=torch.int64, device=dev)
        acc = torch.zeros(order.shape[0], dtype=torch.int64, device=dev)
        for c in range(C):
            acc = acc | (torch.ones_like(acc) << order[:, c])
            r.chain_mask[:, c] = acc
        r.chain_tp = torch.zeros(order.shape[0], C, dtype=torch.int64, device=dev)

    stream = iter_smiles(args, args.n_score, args.score_seed)
    t0 = time.time()
    seen = 0
    for batch in stream.batches(args.batch_size):
        acts, ids, pos, mol = encode_batch(model, [r.clt for r in runs], batch, dev)
        ids_cpu = ids.cpu().numpy()
        mol_cpu = mol.cpu().numpy()
        tok_strs = tokenizer.convert_ids_to_tokens(ids_cpu.tolist())
        n_tok = len(ids_cpu)
        fam_bits = np.zeros(n_tok, dtype=np.int64)
        good = np.zeros(n_tok, dtype=bool)
        starts = np.searchsorted(mol_cpu, np.arange(len(batch)), side="left")
        ends = np.searchsorted(mol_cpu, np.arange(len(batch)), side="right")
        for bi, smi in enumerate(batch):
            a, b = int(starts[bi]), int(ends[bi])
            if b <= a:
                continue
            atom_of, clean = atom_index_per_token(tok_strs[a:b])
            m = Chem.MolFromSmiles(smi)
            if m is None or not clean:
                continue
            if sum(1 for x in atom_of if x >= 0) != m.GetNumAtoms():
                continue
            in_g = {}
            for gi, g in enumerate(fam_names):
                s: set[int] = set()
                for match in m.GetSubstructMatches(patt[g]):
                    s.update(match)
                in_g[gi] = s
            for t_local, ai in enumerate(atom_of):
                if ai < 0:
                    continue
                t = a + t_local
                good[t] = True
                bits = 0
                for gi in range(G):
                    if ai in in_g[gi]:
                        bits |= 1 << gi
                fam_bits[t] = bits
        if not good.any():
            continue
        keep_t = torch.from_numpy(good).to(dev)
        bits_t = torch.from_numpy(fam_bits[good]).to(dev)
        for r, a_all in zip(runs, acts):
            a_k = a_all[:, keep_t, :]
            nz = a_k.nonzero(as_tuple=False)
            l, t, u = nz[:, 0], nz[:, 1], nz[:, 2]
            lin = l * r.F + u
            hitmask = (r.chain_mask[lin] & bits_t[t].unsqueeze(1)) != 0  # [M, C]
            r.chain_tp.index_add_(0, lin, hitmask.to(torch.int64))
        seen += len(batch)
    print(f"[chain] done in {time.time() - t0:.0f}s")

    # predicted count per union, from the mask histogram -- no data pass needed
    masks = np.array(list(scored["maskhist"].keys()), dtype=np.int64)
    counts = np.array(list(scored["maskhist"].values()), dtype=np.int64)
    for r in runs:
        cm = r.chain_mask.cpu().numpy()
        pred = np.zeros(cm.shape, dtype=np.int64)
        for c in range(C):
            inter = (cm[:, c][:, None] & masks[None, :]) != 0
            pred[:, c] = (inter * counts[None, :]).sum(axis=1)
        r.chain_pred = torch.from_numpy(pred).to(dev)


# ======================================================================================
# predicate fitting
# ======================================================================================
def f1(tp, predicted, actual):
    d = predicted + actual
    return np.where(d > 0, 2.0 * tp / np.maximum(d, 1), 0.0)


def best_window(pos_hist, pos_count, actual, max_window):
    """Best contiguous token-index window per latent. ``pos_hist`` is [U, P]."""
    U, P = pos_hist.shape
    ctp = np.concatenate([np.zeros((U, 1)), np.cumsum(pos_hist, axis=1)], axis=1)
    cpr = np.concatenate([[0], np.cumsum(pos_count)])
    best = np.zeros(U)
    ba = np.zeros(U, dtype=int)
    bb = np.zeros(U, dtype=int)
    for a in range(P):
        hi = min(P, a + max_window)
        tp = ctp[:, a + 1 : hi + 1] - ctp[:, a : a + 1]
        pr = (cpr[a + 1 : hi + 1] - cpr[a])[None, :]
        s = f1(tp, pr, actual[:, None])
        j = np.argmax(s, axis=1)
        v = s[np.arange(U), j]
        take = v > best
        best = np.where(take, v, best)
        ba = np.where(take, a, ba)
        bb = np.where(take, a + j + 1, bb)
    return best, ba, bb


def best_disjoint_union(hist, count, actual, max_terms=8):
    """Greedy union over *disjoint* bins (token ids), exact.

    Adds the next-highest-hit-rate bin while ``h > F1 / 2``.
    """
    U, V = hist.shape
    rate = hist / np.maximum(count[None, :], 1)
    order = np.argsort(-rate, axis=1)[:, :max_terms]
    tp = np.zeros(U)
    pr = np.zeros(U)
    cur = np.zeros(U)
    chosen = [[] for _ in range(U)]
    alive = np.ones(U, dtype=bool)
    for c in range(max_terms):
        idx = order[:, c]
        h = rate[np.arange(U), idx]
        add = alive & (h > cur / 2.0)
        ntp = tp + np.where(add, hist[np.arange(U), idx], 0)
        npr = pr + np.where(add, count[idx], 0)
        nf1 = f1(ntp, npr, actual)
        keep = add & (nf1 >= cur)
        tp = np.where(keep, ntp, tp)
        pr = np.where(keep, npr, pr)
        cur = np.where(keep, nf1, cur)
        for u in np.nonzero(keep)[0]:
            chosen[u].append(int(idx[u]))
        alive &= keep
    return cur, chosen


def fit(args, runs, scored, stream_counts, tokenizer):
    fam_names = scored["fam_names"]
    fam_count = scored["fam_count"].cpu().numpy()
    pos_count = scored["pos_count"].cpu().numpy()
    tok_count = scored["tok_count"].cpu().numpy()
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tok_count))))
    results = {}

    for r in runs:
        U = r.L * r.F
        actual = r.c_fires.view(-1).cpu().numpy().astype(np.float64)
        fam = r.c_fam.view(U, -1).cpu().numpy().astype(np.float64)
        pos = r.c_pos.view(U, -1).cpu().numpy().astype(np.float64)
        tok = r.c_tok.view(U, -1).cpu().numpy().astype(np.float64)

        fam_f1 = f1(fam, fam_count[None, :].astype(np.float64), actual[:, None])
        fam_best = fam_f1.max(axis=1)
        fam_arg = fam_f1.argmax(axis=1)

        if args.chain > 1 and r.chain_tp is not None:
            ctp = r.chain_tp.cpu().numpy().astype(np.float64)
            cpr = r.chain_pred.cpu().numpy().astype(np.float64)
            cf1 = f1(ctp, cpr, actual[:, None])
            chain_best = cf1.max(axis=1)
            chain_len = cf1.argmax(axis=1) + 1
            chain_fams = r.chain_fams.cpu().numpy()
        else:
            chain_best, chain_len, chain_fams = fam_best, np.ones(U, int), None

        tok_f1, tok_sets = best_disjoint_union(tok, tok_count.astype(np.float64), actual)
        pos_f1, pa, pb = best_window(pos, pos_count.astype(np.float64), actual, args.max_window)

        rows = []
        for u in range(U):
            if actual[u] < args.min_firings:
                continue
            layer, latent = divmod(u, r.F)
            fams = []
            if chain_fams is not None:
                fams = [fam_names[int(g)] for g in chain_fams[u, : int(chain_len[u])]]
            else:
                fams = [fam_names[int(fam_arg[u])]]
            scores = {
                "family": float(chain_best[u]),
                "token": float(tok_f1[u]),
                "position": float(pos_f1[u]),
            }
            winner = max(scores, key=scores.get)
            rows.append({
                "layer": int(layer), "latent": int(latent),
                "firings_scored": int(actual[u]),
                "firings_stream": int(r.s_fires.view(-1)[u].item()),
                "act_mean": float(r.s_act_sum.view(-1)[u].item()
                                  / max(1, r.s_fires.view(-1)[u].item())),
                "act_max": float(r.s_act_max.view(-1)[u].item()),
                "family_f1": scores["family"],
                "family_best_single": float(fam_best[u]),
                "family_terms": fams,
                "token_f1": scores["token"],
                "token_terms": [vocab[t] for t in tok_sets[u]],
                "position_f1": scores["position"],
                "position_window": [int(pa[u]), int(pb[u])],
                "winner": winner,
                "margin": float(scores[winner] - sorted(scores.values())[-2]),
            })
        results[r.name] = rows
    return results, fam_count, fam_names


# ======================================================================================
def main(argv=None):
    args = parse_args(argv)
    for spec in args.ckpt:
        name, sep, path = spec.partition("=")
        if not sep or name not in CKPT:
            raise SystemExit(f"--ckpt wants NAME=PATH with NAME in {sorted(CKPT)}: {spec!r}")
        CKPT[name] = path
    os.makedirs(args.out, exist_ok=True)
    names = [s.strip() for s in args.runs.split(",") if s.strip()]
    unknown = [n for n in names if n not in CKPT]
    if unknown:
        raise SystemExit(f"unknown run(s) {unknown}; choose from {sorted(CKPT)}")

    clts, cfg = [], None
    for n in names:
        clt, cfg = load_clt_from_checkpoint(CKPT[n], device=args.device)
        clts.append(clt)
    cfg.model.device = args.device
    model = build_model(cfg.model)
    tokenizer = model.tokenizer
    V = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    families = FAMILY_SETS[args.families]()
    n_pos = args.n_pos_bins

    runs = [RunAccum(n, c, n_pos, V, len(families), args.device)
            for n, c in zip(names, clts)]
    print(f"scoring {names} against {len(families)} families, "
          f"vocab {V}, {n_pos} position bins")

    stream_counts = cached_stream_pass(args, model, runs, n_pos, names)
    scored = score_pass(args, model, runs, families, n_pos, tokenizer)
    if args.chain > 1:
        chain_pass(args, model, runs, scored, tokenizer, families)

    results, fam_count, fam_names = fit(args, runs, scored, stream_counts, tokenizer)

    thin = [fam_names[i] for i, c in enumerate(fam_count)
            if c < args.min_family_tokens]
    if thin:
        print(f"\nUNDER-POWERED families (<{args.min_family_tokens} positive tokens): {thin}")

    for name, rows in results.items():
        w = Counter(r["winner"] for r in rows)
        n = max(1, len(rows))
        print(f"\n=== {name}: {len(rows)} latents over {args.min_firings} firings ===")
        for k in ("family", "token", "position"):
            print(f"  {k:<9} wins {w[k]:>5}  ({100 * w[k] / n:4.1f}%)   "
                  f"median F1 {np.median([r[k + '_f1'] for r in rows]):.3f}")
        by_layer = Counter((r["layer"], r["winner"]) for r in rows)
        for L in sorted({r["layer"] for r in rows}):
            tot = sum(by_layer[(L, k)] for k in ("family", "token", "position"))
            frac = {k: by_layer[(L, k)] / max(1, tot) for k in ("family", "token", "position")}
            print(f"    L{L}: family {frac['family']:.2f}  token {frac['token']:.2f}  "
                  f"position {frac['position']:.2f}   (n={tot})")
        top = sorted(rows, key=lambda r: -r["position_f1"])[:15]
        print("  strongest positional latents:")
        for r in top:
            print(f"    L{r['layer']} #{r['latent']:<5} pos F1 {r['position_f1']:.3f} "
                  f"window {r['position_window']}  (family {r['family_f1']:.3f} "
                  f"{','.join(r['family_terms'][:2])}; token {r['token_f1']:.3f} "
                  f"{','.join(r['token_terms'][:3])})")

    payload = {
        "args": vars(args),
        "families": families,
        "family_token_counts": {g: int(c) for g, c in
                                zip(fam_names, fam_count)},
        "under_powered_families": thin,
        "n_molecules_scored": scored["n_kept"],
        "dropped_parse": scored["dropped_parse"],
        "dropped_unmappable": scored["dropped_map"],
        "latents": results,
    }
    path = os.path.join(args.out, "family_scores.json")
    with open(path, "w") as f:
        json.dump(payload, f)
    print(f"\nwrote {path}")

    if args.link and scored["link"] and scored["link"]["sel"] is not None:
        _write_link(args, runs, scored)
    return 0


def _write_link(args, runs, scored):
    link = scored["link"]
    pair = link["pair"].cpu().numpy().astype(np.float64)
    sel = [s.cpu().numpy() for s in link["sel"]]
    cnt = [r.c_fires.view(-1).cpu().numpy()[s] for r, s in zip(runs, sel)]
    union = cnt[0][:, None] + cnt[1][None, :] - pair
    jac = pair / np.maximum(union, 1)
    i, j = np.unravel_index(np.argsort(-jac, axis=None)[:200], jac.shape)
    out = []
    for a, b in zip(i, j):
        la, ua = divmod(int(sel[0][a]), runs[0].F)
        lb, ub = divmod(int(sel[1][b]), runs[1].F)
        out.append({
            runs[0].name: {"layer": la, "latent": ua},
            runs[1].name: {"layer": lb, "latent": ub},
            "jaccard": float(jac[a, b]),
            "co_firings": int(pair[a, b]),
        })
    path = os.path.join(args.out, "cross_dictionary_links.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}  (top jaccard {out[0]['jaccard']:.3f})")


if __name__ == "__main__":
    # Exit hard: the HF streaming reader leaves non-daemon threads behind, and an
    # ordinary interpreter shutdown after an exception can hang on them (or abort
    # in PyGILState_Release), which on the SCC holds the GPU until h_rt.
    import traceback

    try:
        code = main() or 0
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            code = 1
        else:
            code = e.code or 0
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
