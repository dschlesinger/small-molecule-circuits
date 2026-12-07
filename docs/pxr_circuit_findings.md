# PXR circuit findings — what survives a clean evaluation

Checkpoint `clt_wd0_x10/ckpt_250000.pt` (10x expansion, `weight_decay=0`, 250k steps,
32.4% dead latents during training, 6275/11520 firing on the PXR corpus).
Data: OpenADMET PXR challenge, 4139 molecules, target `pEC50`.
Five scaffold-split seeds throughout; every number below is mean ± sd over those five.

## Headline

**~65% of full-probe performance from ~16 latents (0.26% of live).** It does not
reach 70% under any evaluation we ran. The earlier "70% of performance from 0.9%
of latents" claim does not survive a clean split.

| quantity | value |
|---|---|
| full-latent probe (test) | 0.6676 ± 0.0244 |
| per-split circuit (test) | 0.4515 ± 0.0359 → 67.6% ± 5.1% of full |
| consensus circuit, leave-one-seed-out | 0.4337 ± 0.0409 → **65.0% ± 5.8%** of full |
| circuit size | 15–22 latents |
| propagated ablation vs attribution | pearson 0.543 ± 0.107 |

Baselines on the same test splits: ChemBERTa final hidden 0.6409, all MLP inputs
0.6617. The latents edge both in every seed, so the transcoder is not losing
task-relevant information.

## Two findings that pull in opposite directions

**Circuit membership is highly reproducible.** Across the five seeds the selected
latent sets overlap with mean pairwise Jaccard **0.660**, against a null of
**0.00148** for random sets of the same size drawn from the 6275 live latents —
**445x the null**. Eleven latents are selected by all five seeds, fifteen by at
least four. Fourteen of those fifteen are layer 0; the exception is `(2, 2655)`.

**Circuit performance is not.** The same five seeds give 59.3% to 72.3% of the
full probe. Since membership is stable, this spread is *not* methodological — it
is test-set sampling. 828 test molecules per split is not enough to pin the ratio
down, and no change of procedure fixes that.

This is the main practical result: **report circuit membership, treat the ratio
as an estimate with a ±5-6 point band, and never quote a single split's number.**

## Selection bias, and why the two estimates agree

`k` is *chosen* by searching the attribution ranking for the smallest prefix
clearing a score threshold — about ten `fit_ridge` calls. Scoring those candidates
on the set the result is reported against makes that result a maximum over
candidates, not an estimate.

Splitting train/select/test (2607/704/828, scaffold-disjoint) and measuring:

- circuit on select 0.4898, on test 0.3947 (seed 0) — but part of any such gap is
  just two different molecule sets, so the run also reports the same comparison
  for the full-latent probe, which involves **no** selection: that moves 0.0330.
- Over five seeds the difference between those two gaps — the part attributable to
  choosing `k` — is **+0.0275 ± 0.0268**, range [0.0005, 0.0621].

Two independent routes to the same honest number:

```
per-split 67.6%  −  selection bias 2.8 pts  =  64.8%
consensus circuit, no selection leak at all =  65.0%
```

The bias estimate predicts the clean number. That agreement is the strongest
evidence either figure is right.

`--select-frac 0` restores two-way behaviour for comparison but prints a warning
and sets `split.two_way_fallback` in the JSON, so a biased number cannot be
mistaken for a clean one.

## What was wrong before, and why

Two earlier results — 40 latents at 0.486, then 21 at 0.503 — were both scored on
the set that selected them, and both were single splits. Seed 0 in particular was
an extreme draw on three axes at once: worst %-of-full (59.3%), largest selection
bias (+0.0621), and best propagated verification (0.717, against a five-seed mean
of 0.543). Every one of those was reported as a finding before the other four
seeds existed.

## Open

- **Selectivity is unresolved and is not a dead-latent artifact.** All 20 labelled
  circuit latents fire on >90% of molecules (median 4118/4139). Doubling the live
  pool by fixing `weight_decay` changed nothing here. The signal is in activation
  magnitude, not in an on/off gate, so "latent = functional-group detector" is
  overclaiming. The defensible statement is "this group is over-represented among
  the molecules that drive this latent hardest."
- **Bonferroni:** 8/21 labels survive `n x 20` correction, 6 distinct groups.
  Identical enrichment/p-values across latents are top-32 discretisation against a
  fixed base rate, not duplicate latents — `top_smiles` differ in every case checked.
- **The aux-loss fix is untested.** This checkpoint trained with the broken version
  throughout. The 0.23 → 0.62 propagated-verification jump came from
  `weight_decay` 1e-5 → 0 (dead 66% → 32%), a separate change.
- **No PLT baseline has ever been run.** Every number here is a CLT with
  `cross_layer=True`; nothing tests whether the cross-layer decoders earn their
  ~50% parameter premium. Given the seed variance above, that comparison needs
  multiple seeds or it cannot resolve a difference.

## Reproducing

```bash
python scripts/find_circuits.py --ckpt out/clt_wd0_x10/ckpt_250000.pt \
    --out out/pxr_circuits --device cpu --seed 0        # ~145 s on CPU
```

Vary `--seed` for the split. Five seeds is about 12 minutes; run them
sequentially, not in parallel — four at once exhausted memory on a 15 GB machine.
