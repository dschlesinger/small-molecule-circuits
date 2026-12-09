# molcircuits

Cross-layer transcoders (CLTs) for **circuit tracing in small-molecule foundation
models**.

This is a reimplementation of the CLT training methodology from *Protein Circuit
Tracing via Cross-layer Transcoders* ([arXiv 2602.12026][paper], method name
**ProtoMech**, code at [github.com/amirgroup-codes/ProtoMech][protomech]),
retargeted from protein language models to SMILES models. The first target is
[`DeepChem/ChemBERTa-77M-MLM`][chemberta] (RoBERTa encoder, 3 layers,
`d_model=768`, SMILES BPE tokenizer); MoLFormer-XL, ESM-2 (for reproducing the
paper's protein numbers) and custom SMILES MLMs are one config line away.

[paper]: https://arxiv.org/abs/2602.12026
[protomech]: https://github.com/amirgroup-codes/ProtoMech
[chemberta]: https://huggingface.co/DeepChem/ChemBERTa-77M-MLM

---

## What a CLT is

A per-layer bank of sparse transcoders that approximates a frozen transformer's
MLP sublayers, where **decoders are cross-layer**. For each layer `l`, with `x_l`
the MLP input (the post-LayerNorm residual stream entering the MLP) and `y_l` the
MLP output (pre-residual-add, pre-LayerNorm):

```
a_l    = TopK_k( ReLU( W_enc^l x_l + b_enc^l ) )          # k = 16 active latents
yhat_l = sum_{l' <= l} W_dec^{l'->l} a_{l'} + b_dec^l     # every earlier layer writes here
```

**Loss** = per-layer MSE, each layer normalized by the mean squared norm of its
own true MLP output so that loud layers do not dominate, summed over layers,
plus the Gao et al. (2025) top-k **auxiliary dead-latent loss** at weight
`alpha = 1/32`.

**PLT baseline.** `clt.cross_layer: false` keeps only `W_dec^{l->l}`, giving the
per-layer transcoder baseline with identical hyperparameters. That is the only
difference between `configs/chemberta_clt.yaml` and `configs/chemberta_plt.yaml`.

**Decoder norms.** Decoders are initialised as the transpose of the encoder and
scaled to unit norm *at init only*. TopK transcoders do not need the "project out
the gradient component parallel to the decoder direction" trick that L1 sparse
autoencoders use, so it is deliberately absent.

### Paper hyperparameter defaults

| Setting | Value |
|---|---|
| `d_latent` | `10 * d_model` (expansion factor 10) |
| `k` (TopK, per layer per token) | 16 |
| `k_aux` | `d_model // 2` |
| `alpha` (aux loss weight) | 1/32 |
| dead-latent threshold | 10,000,000 tokens |
| sequence batch size | 16 |
| token batch size | 4096 |
| optimiser | Adam, lr 2e-4, weight decay 1e-5 |
| steps | 250,000 |
| grad clip | 1.0 |
| max sequence length | **256 for SMILES** (the paper used 1022 for proteins) |

---

## Install

```bash
git clone <this repo> && cd small-molecule-circuts
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # add ".[dev]" for pytest, ".[logging]" for wandb
```

Dependencies: torch, transformers, datasets, rdkit, numpy, scikit-learn, pyyaml,
tqdm, einops. RDKit is only needed for canonicalization, probes and latent
labelling; training works without it.

---

## Quickstart

**1. Smoke-test on CPU** (no network, no data file, ~20 seconds):

```bash
python scripts/train_clt.py --config configs/smoke_cpu.yaml
```

This builds a randomly-initialised 2-layer RoBERTa with a byte-level tokenizer
and runs 50 real training steps through every code path — hooks, activation
buffer, TopK, cross-layer decode, auxiliary loss, checkpointing. The numbers mean
nothing; it only proves the pipeline runs.

**2. Get data.**

```bash
python scripts/download_smiles.py --list          # verified corpora + probe tasks
python scripts/download_smiles.py --dataset zinc -n 5000000 -o data/smiles.txt
```

| key | dataset | rows | kind |
|-----|---------|------|------|
| `zinc` | `sagawa/ZINC-canonicalized` | 23.0M | pretraining, already canonical |
| `moses` | `katielink/moses` | 1.9M | pretraining, drug-like, filtered |
| `guacamol` | `jxie/guacamol` | 1.6M | pretraining, ChEMBL-derived |
| `bbbp` / `esol` / `lipo` / `hiv` | `scikit-fingerprints/MoleculeNet_*` | 1–41k | labeled probe tasks |

5M ZINC molecules is the scale the paper used for proteins; expect ~350 MB and
roughly 20 minutes over a good connection. Add `--canonicalize --dedup` to parse
everything through RDKit first (~10k molecules/s, so only worth it for the
smaller corpora or an overnight run). The trainer can also stream straight from
the Hub with `data.source: hf`, but a local file is better on a cluster where
compute nodes have no outbound network.

**3. Train for real.**

```bash
python scripts/train_clt.py --config configs/chemberta_clt.yaml
python scripts/train_clt.py --config configs/chemberta_plt.yaml   # baseline
```

**4. Override anything** from the command line (dotted paths, YAML-parsed
values, unknown keys fail loudly):

```bash
python scripts/train_clt.py --config configs/chemberta_clt.yaml \
    --override train.steps=1000 \
    --override clt.k=32 \
    --override train.wandb.enabled=true
```

**5. Resume:**

```bash
python scripts/train_clt.py --config configs/chemberta_clt.yaml --resume auto
```

**6. Evaluate:**

```bash
# latent labels + canonical-SMILES invariance + replacement model
python scripts/label_latents.py --config configs/chemberta_clt.yaml \
    --ckpt out/clt_chemberta/latest.pt --smiles data/eval.smi --replacement \
    --out out/clt_chemberta/latent_labels.json

# probes: CLT latents vs raw hidden states, same task, same split
python scripts/train_probe.py --config configs/chemberta_clt.yaml \
    --ckpt out/clt_chemberta/latest.pt --smiles data/eval.smi \
    --task functional_group --out out/clt_chemberta/probe_fg.json
```

**Optional: pre-cache activations** (only worth it when sweeping many transcoder
settings over one corpus — ~9.2 GB per million tokens for ChemBERTa):

```bash
python scripts/extract_activations.py --config configs/chemberta_clt.yaml \
    --out activations/chemberta --tokens 20000000 --shard-tokens 2000000
```

### Injected molecule features (`--latent-inject`)

A TopK transcoder pays for everything it encodes out of a budget of `k` latents
per token per layer. Inspecting the x4 and x10 runs, a large share of the
latents look like they track **how long the SMILES string is** rather than what
the molecule *is* — length bookkeeping the frozen model has to carry, bought
with latents that could have gone to chemistry.

`--latent-inject` tests that directly. Each named per-molecule scalar becomes
one always-on channel, *outside* the TopK gate, with its own learned decoder
vector into every layer:

```
yhat_l = sum_{l' <= l} W_dec^{l'->l} a_{l'}  +  W_inject^l u  +  b_dec^l
```

where `u` holds the scaled features of the token's molecule. Nothing about the
encoder, the latent width or the TopK changes, so an injected run is directly
comparable to a plain one latent-for-latent.

```bash
python scripts/train_clt.py --config configs/chemberta_clt.yaml --latent-inject
python scripts/train_clt.py --config configs/chemberta_clt.yaml \
    --latent-inject mw len            # pick your own set
python scripts/train_clt.py --config configs/chemberta_clt.yaml \
    --latent-inject none              # off (the default when the flag is absent)
```

Bare `--latent-inject` means `mw len log_len inv_len`. The full registry, in
`src/molcircuits/data/features.py`:

| feature | value (scaled to ~1) | needs RDKit |
|---|---|---|
| `len` | token count / 32 | no |
| `log_len` | `log(1 + n_tokens)` / 4 | no |
| `inv_len` | `32 / n_tokens` — the scaling a per-molecule mean carries | no |
| `n_chars` | SMILES string length / 48 | no |
| `mw` | molecular weight / 300 | yes |
| `log_mw` | `log(1 + MW)` / 6 | yes |
| `heavy` | heavy-atom count / 24 | yes |
| `logp` | Crippen cLogP / 4 | yes |
| `tpsa` | topological polar surface area / 80 | yes |
| `rings` | ring count / 4 | yes |

`W_inject` is **zero-initialised**, so an injected run starts exactly where a
plain run does and only moves off zero if the feature earns its place. That
makes the logged `inject/<feature>` decoder norms a direct read on whether the
transcoder used the gift. Equivalently in a config:

```yaml
clt:
  inject_features: [mw, len, log_len, inv_len]
```

Three paired configs ship with this:

| config | expansion | injected |
|---|---|---|
| `chemberta_clt_inject_x4.yaml` | 4 | `mw len log_len inv_len` |
| `chemberta_clt_x2.yaml` | 2 | none (control) |
| `chemberta_clt_inject_x2.yaml` | 2 | `mw len log_len inv_len` |

The x4 injected run is compared against the existing `out/clt_aux_x4`; the x2
pair is self-contained, differing only in `clt.inject_features`. x2 halves the
latent budget on purpose: the tighter the bank, the more a latent spent on
length costs, so that is where injection should show up most clearly.

The features are recomputed at eval time from SMILES, so `ReplacementModel` and
the sequential `LatentReplacementRunner` need the molecules passed in
(`runner.run(kwargs, smiles=chunk)`); they raise rather than silently decoding
an injected model with zero features.

### Outputs

```
out/clt_chemberta/
  config.yaml          # the fully-resolved config this run used
  metrics.jsonl        # one JSON record per logged step
  ckpt_{step}.pt       # {step, model_state, optimizer_state, config}
  latest.pt            # symlink to the newest checkpoint
```

Logged every `train.log_every` steps: total/reconstruction/auxiliary loss,
per-layer normalized MSE, per-layer FVU and explained variance, L0, dead-latent
fraction, learning rate, gradient norm, tokens seen, seconds per step, and —
when `--latent-inject` is on — `inject/<feature>` decoder norms per layer.

---

## Circuit discovery

`scripts/find_circuits.py` asks the question the transcoder exists to answer:
*which latents does a chemical endpoint actually depend on?* The worked example
is the [OpenADMET PXR challenge](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test);
[Tox21](#tox21-12-binary-assays) is wired in as a second, multi-endpoint target.

Pick a target with `--dataset`, which fills in defaults for `--csv`,
`--smiles-column`, `--target-column` and `--objective`. Any flag passed
explicitly wins over the preset.

| `--dataset` | target | objective | metric | n |
|---|---|---|---|---:|
| `pxr` | `pEC50` | regression | Spearman | 4,139 |
| `tox21` | one of 12 assays | classification | ROC AUC | 5,810–7,265 per assay |
| `tox21-complete` | one of 12 assays | classification | ROC AUC | 3,079, shared across all 12 |

**The endpoint is PXR *activation* (agonism), not binding.** The target column
`pEC50` is an EC50 read off a dose–response curve, so a high value means the
molecule *turns PXR on* potently — it says nothing about whether a molecule that
binds does anything. Everything in the code is named `pxr_activation` to keep
that from drifting.

```bash
python scripts/download_smiles.py --dataset pxr       # -> data/pxr/*.csv, copied verbatim
python scripts/find_circuits.py --dataset pxr --ckpt clt_chemberta/ckpt_35000.pt
```

The pipeline:

1. **Scaffold split**, Bemis–Murcko, 80/20. Never random: the challenge set is
   full of congeneric series and a random split puts near-duplicates on both
   sides, which inflates every number downstream.
2. **Ridge probe** on mean-pooled latents → `pEC50`, scored by val Spearman, run
   alongside the same probe on raw ChemBERTa hidden states. If the latents
   cannot match the hidden states the transcoder is a lossy bottleneck for this
   task and nothing after step 2 is worth reading.
3. **Attribution**, gradient × activation of the probe output onto every latent
   (`src/molcircuits/eval/attribution.py`), restricted to the latents that
   *empirically fire* on PXR molecules.
4. **Greedy circuit search**: refit the probe on the top-k latents, growing k
   until val Spearman reaches 70 % of the full-latent score.
5. **Verification**: ablate the top latents for real and correlate the measured
   effect against the attribution score, both directly and through a full
   replacement-model pass.
6. **Labelling**: RDKit SMARTS functional-group enrichment among each circuit
   latent's top-activating molecules.

Results land in `out/pxr_circuits/circuit.json` and `report.md`.

### Tox21: 12 binary assays

PXR is one continuous endpoint on 4,139 molecules — about as many molecules as
there are live layer-0 latents, so the full-latent probe is barely determined.
Tox21 adds twelve endpoints measured on one molecule set, which is what the
question *"is this circuit specific to the endpoint, or is it the same latents
every time?"* actually requires.

```bash
python scripts/download_tox21.py --out data/tox21
python scripts/find_circuits.py --dataset tox21 --target-column SR-MMP \
    --ckpt clt_aux_x10/ckpt_150000.pt --out out/tox21_srmmp
```

The download script prints and stores the coverage numbers, because two of them
change how the results should be read:

- **The matrix is 82.9 % dense**, not full: 77,946 measurements in 7,831 × 12
  cells. Each assay is missing 7–26 % of molecules, and only **3,079 molecules
  (39.3 %) have all twelve**. Single-assay runs just drop the blanks, so each
  assay sees a different molecule set — fine on its own, useless for comparing
  circuits across assays. `--dataset tox21-complete` uses the complete-case
  subset instead, where all twelve share identical molecules.
- **Actives run 2.9 %–16.2 %.** `NR-PPAR-gamma` has 186 positives. The probe is
  class-balanced and scored by ROC AUC and average precision rather than
  accuracy, but a circuit built on 186 molecules deserves far more suspicion
  than a regression circuit of the same nominal size. The run warns if a split
  holds fewer than 10 actives.

`--objective classification` changes three things beyond the metric:

1. **Probe**: class-balanced `LogisticRegression` instead of `RidgeCV`.
2. **Attribution**: unchanged in form — the logistic probe is still linear in
   the pooled latents — but it runs on the **logit**, not the probability. The
   probability is a squashed version of the same ranking and its gradient
   vanishes on confident examples.
3. **Circuit-size threshold**, which is the one that silently goes wrong.
   `--threshold 0.70` against a Spearman of 0.68 means `0.70 × 0.68 = 0.476`,
   because 0 is chance. Against an AUC of 0.80 the same arithmetic gives 0.56 —
   a circuit barely better than a coin flip, reported as "70 % of the full
   probe". The target is a fraction of the **lift over chance** instead:

   ```python
   target = chance + fraction * (full_score - chance)   # chance = 0.5 for AUC
   # full = 0.80, fraction = 0.70  ->  0.71, not 0.56
   ```

   `min_usable` moves from 0.10 Spearman to 0.55 AUC for the same reason.

### Attribution, and why LayerNorm matters

Gradient × activation is only a faithful stand-in for ablation when the readout
is linear in the latents. On the **direct** path — a linear probe on pooled
latents — it is exactly equal to the ablation effect, and
`tests/test_attribution.py` asserts that identity to float precision.

On the **propagated** path it is not free. Zeroing a latent changes the MLP
output the CLT writes into the residual stream, which changes later layers'
latents. RoBERTa is post-LN, so a LayerNorm sits between every sublayer and the
next, and its `1/sigma` — like the attention softmaxes — is a nonlinear function
of the perturbed stream. Left live, contributions stop composing and the
attribution silently stops predicting ablations. `FrozenGraph` pins `sigma` and
the attention patterns to their clean values (mean subtraction stays live; it is
already linear). What remains nonlinear is the CLT's own TopK gate, which no
amount of freezing removes — `verify_attribution(mode="propagated")` measures
how much slack that leaves.

`eval/replacement.py` does **not** freeze either one, despite what its docstring
implies: it runs a second full forward pass with substituted MLP outputs, so
layer *l+1*'s attention does see the perturbed stream. That is fine for
whole-model loss recovery, but do not reuse it for attribution.

On the SCC this is a **CPU** job — the model is three layers of `d_model=384`,
and the slow parts are BLAS-bound ridge fits:

```bash
qsub scripts/qsub_find_circuits.sh
```

---

## Running on BU's Shared Computing Cluster

The SCC runs **SGE / Open Grid Scheduler** (`qsub`), not SLURM.

One-time setup on a login node:

```bash
cd /projectnb/<PROJECT>/small-molecule-circuits
module load python3/3.11
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -e ".[dev,logging]"
```

Edit the `#$ -P <PROJECT>` line in `scripts/qsub_train_clt.sh` — that is the
only required edit. The scripts take the repo path from `$SGE_O_WORKDIR` (the
directory you ran `qsub` from) and activate `.venv` there, so submit from
inside the repo:

```bash
qsub scripts/qsub_train_clt.sh      # training, 1 GPU, 24h
qsub scripts/qsub_extract.sh        # optional activation pre-caching
qstat -u $USER                      # watch it
qdel <JOB_ID>                       # kill it
tail -f logs/clt_chemberta.<JOB_ID>.log
```

Arguments after the script name become config overrides, so a one-off
experiment needs no edit:

```bash
qsub -N clt_wd0_x10 scripts/qsub_train_clt.sh \
    --override clt.expansion_factor=10 \
    --override train.out_dir=out/clt_wd0_x10
```

Requested resources: `gpus=1`, `gpu_c=7.0` (compute capability ≥ 7.0),
`gpu_memory=32G`, `-pe omp 4`. Both scripts contain a commented array-job
variant (`#$ -t 1-6`) that sweeps `k` and the expansion factor.

> Keep the venv, HuggingFace caches and activation shards under
> `/projectnb/<PROJECT>/` — the SCC home quota is 10 GB. The qsub scripts set
> `HF_HOME` into the repo directory for you.

---

## How to add a new model

1. Subclass `HookedFoundationModel` (`src/molcircuits/models/base.py`) and
   implement `n_layers`, `d_model`, `tokenize()` and `_layer_modules()`. The last
   one returns `[(mlp_in_module, mlp_out_module), ...]`: a `forward_pre_hook` on
   the first captures the MLP input, a `forward_hook` on the second captures the
   MLP output. If the model is laid out like BERT/RoBERTa/ESM (each layer has
   `.intermediate` and `.output.dense`), just subclass `BertStyleHookedModel`
   instead and you get all of it for free.
2. Register it, either with the decorator or by adding a line to `_LAZY` in
   `src/molcircuits/models/registry.py`:

   ```python
   from molcircuits.models.registry import register

   @register("mymodel", default_hf_id="org/my-smiles-mlm")
   class MyModel(BertStyleHookedModel):
       ...
   ```
3. Point a config at it: `model: {name: mymodel, hf_id: org/my-smiles-mlm}`.
4. **Add a hook test.** Copy `tests/test_hooks.py` and re-point it. The captured
   MLP output must equal the module's own computation and
   `LayerNorm(y_l + x_l)` must reproduce the layer's real output. Getting this
   wrong silently produces a transcoder trained on the wrong tensors, which is
   why these assertions exist.

A cross-layer transcoder holds `L(L+1)/2` decoder matrices. For ChemBERTa (L=3)
that is 6; for ESM2-t33 it is 561, which at expansion 10 is ~3.3B decoder
parameters. Use `model.layers: [0, 1, 2, ...]` to trace a slice, or lower
`clt.expansion_factor`.

## How to add a new eval

Drop a module in `src/molcircuits/eval/` and export it from
`src/molcircuits/eval/__init__.py`. The three existing ones show the shapes of
the two things you will need:

- **`molcircuits.eval.replacement`** — `model.mlp_io(batch)` gives you
  `[L, B, T, d]` ground-truth MLP inputs and outputs plus a padding mask;
  `model._capture(store_in, store_out, substitute={layer: tensor})` runs a
  forward pass with MLP outputs swapped for yours.
- **`molcircuits.eval.probes`** — `extract_features(...)` turns molecules into a
  `[n, features]` matrix from either CLT latents or raw hidden states, so any new
  downstream task is a label function plus a scikit-learn call.

Then add a script in `scripts/` that loads a checkpoint with
`load_clt_from_checkpoint()` and writes JSON.

---

## Package layout

```
configs/      chemberta_clt.yaml, chemberta_plt.yaml, smoke_cpu.yaml,
              chemberta_clt_inject_x4.yaml, chemberta_clt_x2.yaml,
              chemberta_clt_inject_x2.yaml
scripts/      train_clt.py, extract_activations.py, train_probe.py,
              label_latents.py, find_circuits.py, download_smiles.py,
              qsub_train_clt.sh, qsub_extract.sh, qsub_find_circuits.sh
src/molcircuits/
  config.py              dataclasses + YAML + dotted-path overrides
  models/                base.py (HookedFoundationModel), chemberta.py,
                         molformer.py, esm.py, registry.py
  transcoder/            clt.py (CrossLayerTranscoder), topk.py, losses.py
  data/                  smiles.py (streaming source), activations.py (buffer),
                         features.py (injected per-molecule scalars)
  train/                 trainer.py, metrics.py
  eval/                  replacement.py, probes.py, latent_labels.py,
                         attribution.py (grad x act + frozen LN/attention)
tests/        test_clt_shapes.py, test_topk.py, test_hooks.py,
              test_attribution.py
```

### A note on the activation buffer

`ActivationBuffer` holds a pool of 500k tokens of all-layer activations
(float16), shuffles them, and yields token batches of 4096, refilling when the
pool is half drained. This matters far more for transcoder quality than the
sequence batch size: tokens from one molecule are highly correlated, and
training on them in order gives badly biased gradients. Pad tokens are masked
out before anything enters the pool.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/ -x -q
```

`tests/test_hooks.py` is the important one — it asserts that the activations we
capture really are the MLP sublayer's input and output, by re-deriving them from
the module's own submodules.

`tests/test_attribution.py` is the second: it checks grad × activation against a
brute-force per-latent ablation on a linear readout, where the two are equal
analytically, so a wiring error in the pooling, the gradient or the readout
fails the build instead of producing plausible-looking rankings. It also checks
that freezing LayerNorm and attention really does make ablations compose more
additively than leaving them live.

Both need `torch` and `transformers` but no network access and no GPU.

## License

MIT.
