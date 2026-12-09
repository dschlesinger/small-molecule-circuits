"""Configuration dataclasses with YAML load/save and dotted-path CLI overrides.

Everything the package does is driven by a single :class:`Config` tree::

    cfg = Config.from_yaml("configs/chemberta_clt.yaml")
    cfg = cfg.with_overrides(["train.steps=1000", "clt.k=8"])

Defaults follow the ProtoMech paper ("Protein Circuit Tracing via Cross-layer
Transcoders", arXiv 2602.12026) except where noted for SMILES.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import yaml

__all__ = [
    "ModelConfig",
    "DataConfig",
    "CLTConfig",
    "TrainConfig",
    "EvalConfig",
    "Config",
    "load_config",
    "save_config",
    "apply_overrides",
]


# --------------------------------------------------------------------------------------
# Leaf configs
# --------------------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Which frozen foundation model to trace."""

    # Key in :mod:`molcircuits.models.registry` (e.g. "chemberta", "molformer", "esm2").
    name: str = "chemberta"
    # HuggingFace repo id. Overrides the registry entry's default when set.
    hf_id: str = "DeepChem/ChemBERTa-77M-MLM"
    revision: str | None = None
    trust_remote_code: bool = False
    # "auto" | "cpu" | "cuda" | "cuda:0" | "mps"
    device: str = "auto"
    # dtype used for the frozen model's forward pass
    dtype: str = "float32"
    # Max tokens per sequence. The paper used 1022 for proteins; SMILES are far
    # shorter, so 256 is a sane small-molecule default (512 is also reasonable).
    max_length: int = 256
    # Optional subset of transformer layers to model (None = all layers).
    layers: list[int] | None = None
    # Local path override for offline / cluster use.
    cache_dir: str | None = None


@dataclass
class DataConfig:
    """Where SMILES strings come from."""

    # "file" (.txt/.smi/.csv), "hf" (datasets hub), or "inline" (list in the config).
    source: str = "file"
    path: str | None = None
    # CSV column holding SMILES (also used for HF datasets).
    smiles_column: str = "smiles"
    # HF dataset options
    hf_name: str | None = None
    hf_config: str | None = None
    hf_split: str = "train"
    hf_streaming: bool = True
    # Inline SMILES, handy for CPU smoke tests.
    inline_smiles: list[str] = field(default_factory=list)

    # Preprocessing
    canonicalize: bool = False  # RDKit canonical SMILES (drops invalid molecules)
    drop_invalid: bool = True  # only has an effect when RDKit is used
    randomize: bool = False  # randomized-SMILES augmentation (RDKit)
    randomize_prob: float = 1.0
    max_smiles_chars: int | None = None  # skip pathologically long strings

    # Iteration
    shuffle_buffer: int = 10_000
    seed: int = 0
    limit: int | None = None  # cap on number of SMILES consumed (None = unlimited)
    repeat: bool = True  # cycle the source forever (needed for long training runs)


@dataclass
class CLTConfig:
    """Cross-layer transcoder architecture.

    ``d_model``/``n_layers`` are normally filled in from the loaded model via
    :meth:`resolve`; they exist here so a checkpoint is self-describing.
    """

    d_model: int | None = None
    n_layers: int | None = None
    # d_latent = expansion_factor * d_model unless d_latent is given explicitly.
    expansion_factor: int = 4
    d_latent: int | None = None
    # TopK sparsity, per layer, per token.
    k: int = 16
    # "topk" or "batchtopk"
    activation: str = "topk"
    # Gao et al. 2025 auxiliary dead-latent loss.
    k_aux: int | None = None  # default d_model // 2
    alpha: float = 1.0 / 32.0
    # A latent is "dead" once this many tokens have passed without it firing.
    dead_threshold_tokens: int = 10_000_000
    # False -> PLT baseline (per-layer transcoder; only W_dec^{l->l} exists).
    cross_layer: bool = True
    # Per-molecule scalars handed to the decoder as free, always-on channels
    # (never gated by TopK): any of mw, log_mw, len, log_len, inv_len, n_chars,
    # heavy, logp, tpsa, rings. Empty = plain CLT. See molcircuits.data.features.
    inject_features: list[str] = field(default_factory=list)
    # Init: W_dec^{l->l'} = (W_enc^l)^T, then unit-normalise each decoder vector.
    tied_init: bool = True
    normalize_decoder_init: bool = True
    # Subtract b_dec from the encoder input (standard SAE pre-bias trick).
    use_pre_bias: bool = False
    seed: int = 0

    def resolve(self, d_model: int, n_layers: int) -> "CLTConfig":
        """Fill in model-dependent defaults. Returns ``self`` for chaining."""
        if self.d_model is None:
            self.d_model = d_model
        elif self.d_model != d_model:
            raise ValueError(
                f"clt.d_model={self.d_model} does not match the model's d_model={d_model}"
            )
        if self.n_layers is None:
            self.n_layers = n_layers
        elif self.n_layers != n_layers:
            raise ValueError(
                f"clt.n_layers={self.n_layers} does not match the model's n_layers={n_layers}"
            )
        if self.d_latent is None:
            self.d_latent = int(self.expansion_factor) * int(self.d_model)
        if self.k_aux is None:
            self.k_aux = int(self.d_model) // 2
        from .data.features import resolve_feature_names

        self.inject_features = resolve_feature_names(self.inject_features)
        return self


@dataclass
class WandbConfig:
    enabled: bool = False
    project: str = "molcircuits"
    entity: str | None = None
    run_name: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class TrainConfig:
    """Optimisation + activation-buffer settings."""

    steps: int = 150_000
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    lr_schedule: str = "cosine"  # "cosine" | "linear" | "constant"
    warmup_steps: int = 1_000
    final_lr_frac: float = 0.0

    # Sequence batch handed to the frozen model when refilling the buffer.
    batch_size: int = 16
    # Token-level batch the transcoder actually trains on.
    token_batch_size: int = 4096
    # ActivationBuffer pool size, in tokens.
    buffer_tokens: int = 500_000
    # Refill once the pool drops below this fraction.
    refill_at: float = 0.5
    # Where to keep the pool: "cpu" | "cuda" | same string as train.device.
    buffer_device: str = "cpu"
    # Pool storage dtype. float16 halves memory; the loss runs in float32.
    buffer_dtype: str = "float16"

    device: str = "auto"
    amp_dtype: str = "bfloat16"  # "bfloat16" | "float16" | "none"
    compile: bool = False
    seed: int = 0

    out_dir: str = "out/clt_chemberta"
    log_every: int = 100
    ckpt_every: int = 10_000
    eval_every: int = 5_000
    keep_last_n_ckpts: int = 0  # 0 = never prune
    metrics_file: str = "metrics.jsonl"

    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class EvalConfig:
    """Replacement-model / probe / latent-labelling settings."""

    # Replacement model
    n_eval_sequences: int = 256
    mlm_mask_prob: float = 0.15
    # Probes
    probe_type: str = "logistic"  # "logistic" | "ridge" | "mlp"
    probe_task: str = "functional_group"  # "functional_group" | "scaffold" | "regression"
    probe_pooling: str = "mean"  # "mean" | "max" | "cls"
    probe_layer: int = -1
    probe_test_frac: float = 0.2
    probe_max_iter: int = 2000
    probe_C: float = 1.0
    # Latent labelling
    top_n_molecules: int = 32
    n_label_molecules: int = 20_000
    min_enrichment: float = 2.0
    max_pvalue: float = 1e-3


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    clt: CLTConfig = field(default_factory=CLTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ---- (de)serialisation -----------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        return _from_dict(cls, d or {})

    @classmethod
    def from_yaml(cls, path: str | os.PathLike) -> "Config":
        with open(path, "r") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    def to_yaml(self, path: str | os.PathLike) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def with_overrides(self, overrides: list[str] | None) -> "Config":
        return apply_overrides(self, overrides)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return json.dumps(self.to_dict(), indent=2, default=str)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
_TYPE_TABLE: dict[str, Any] = {}


def _annotation_name(ann: Any) -> str:
    """Normalise an annotation (string or type) to its leading type name."""
    if isinstance(ann, type):
        return ann.__name__
    text = str(ann)
    # "ModelConfig", "int | None", "list[str] | None", "tuple[float, float]"
    head = text.split("|")[0].strip().strip('"').strip("'")
    return head.split("[")[0].strip()


def _resolve(ann: Any) -> Any:
    """Resolve an annotation to a dataclass type when it names one, else ``None``."""
    if not _TYPE_TABLE:
        _TYPE_TABLE.update(
            {
                "ModelConfig": ModelConfig,
                "DataConfig": DataConfig,
                "CLTConfig": CLTConfig,
                "TrainConfig": TrainConfig,
                "EvalConfig": EvalConfig,
                "WandbConfig": WandbConfig,
                "Config": Config,
            }
        )
    if is_dataclass(ann) and isinstance(ann, type):
        return ann
    return _TYPE_TABLE.get(_annotation_name(ann))


def _from_dict(cls: Any, d: dict[str, Any]) -> Any:
    """Recursively build a (possibly nested) dataclass from a plain dict."""
    if not isinstance(d, dict):
        raise TypeError(f"expected a mapping for {cls.__name__}, got {type(d).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(d) - set(known)
    if unknown:
        raise KeyError(
            f"unknown config key(s) for {cls.__name__}: {sorted(unknown)}; "
            f"valid keys: {sorted(known)}"
        )
    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        if name not in d:
            continue
        value = d[name]
        nested = _resolve(f.type)
        if nested is not None and isinstance(value, dict):
            kwargs[name] = _from_dict(nested, value)
        elif _annotation_name(f.type) == "tuple" and isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _coerce(value: str) -> Any:
    """Parse an override value with the YAML scalar rules (ints, floats, bools, null)."""
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def apply_overrides(cfg: Config, overrides: list[str] | None) -> Config:
    """Apply ``a.b.c=value`` strings in place and return the config.

    Only keys that already exist are accepted, so typos fail loudly.
    """
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like key.sub=value, got {ov!r}")
        dotted, raw = ov.split("=", 1)
        parts = [p for p in dotted.strip().split(".") if p]
        if not parts:
            raise ValueError(f"empty override key in {ov!r}")
        node: Any = cfg
        for p in parts[:-1]:
            if not hasattr(node, p):
                raise KeyError(f"no config section {p!r} while applying override {ov!r}")
            node = getattr(node, p)
        leaf = parts[-1]
        if not hasattr(node, leaf):
            raise KeyError(f"no config field {leaf!r} while applying override {ov!r}")
        current = getattr(node, leaf)
        value = _coerce(raw)
        if isinstance(current, tuple) and isinstance(value, list):
            value = tuple(value)
        setattr(node, leaf, value)
    return cfg


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> Config:
    """Load YAML then apply ``--override`` strings."""
    return Config.from_yaml(path).with_overrides(overrides)


def save_config(cfg: Config, path: str | os.PathLike) -> None:
    cfg.to_yaml(path)
