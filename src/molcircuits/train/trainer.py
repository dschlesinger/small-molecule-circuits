"""CLT/PLT training loop.

Features: bf16 autocast, gradient clipping, warmup + cosine/linear decay,
JSONL + stdout logging, optional wandb (import-guarded), checkpoint save with a
``latest.pt`` symlink, and ``--resume``.

Runs end-to-end on CPU with ``configs/smoke_cpu.yaml``.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Iterable

import torch

from ..config import Config, save_config
from ..data.activations import ActivationBuffer
from ..data.smiles import build_smiles_stream
from ..models.base import HookedFoundationModel, resolve_device, resolve_dtype
from ..models.registry import build_model
from ..transcoder.clt import CrossLayerTranscoder
from ..transcoder.losses import clt_loss
from . import metrics as M

__all__ = ["Trainer", "lr_at_step", "build_everything", "main"]


# --------------------------------------------------------------------------------------
# lr schedule
# --------------------------------------------------------------------------------------
def lr_at_step(step: int, cfg_train) -> float:  # noqa: ANN001
    """Warmup then cosine/linear decay to ``final_lr_frac * lr``."""
    base = float(cfg_train.lr)
    warm = int(cfg_train.warmup_steps)
    total = max(1, int(cfg_train.steps))
    final = float(cfg_train.final_lr_frac)

    if warm > 0 and step < warm:
        return base * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    progress = min(max(progress, 0.0), 1.0)
    sched = str(cfg_train.lr_schedule).lower()
    if sched == "constant":
        factor = 1.0
    elif sched == "linear":
        factor = 1.0 - progress
    elif sched == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"unknown lr_schedule {cfg_train.lr_schedule!r}")
    return base * (final + (1.0 - final) * factor)


# --------------------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------------------
class JSONLLogger:
    """stdout + append-only JSONL, with optional wandb behind a flag."""

    def __init__(self, out_dir: str, filename: str = "metrics.jsonl", wandb_cfg=None) -> None:  # noqa: ANN001
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, filename)
        self._fh = open(self.path, "a")
        self.wandb = None
        if wandb_cfg is not None and getattr(wandb_cfg, "enabled", False):
            try:
                import wandb  # type: ignore

                wandb.init(
                    project=wandb_cfg.project,
                    entity=wandb_cfg.entity,
                    name=wandb_cfg.run_name,
                    tags=list(wandb_cfg.tags or []),
                    dir=out_dir,
                )
                self.wandb = wandb
            except Exception as exc:  # pragma: no cover - optional dep
                print(f"[warn] wandb requested but unavailable ({exc}); continuing without it")

    def log(self, record: dict[str, Any], stdout: bool = True) -> None:
        self._fh.write(json.dumps(record, default=float) + "\n")
        self._fh.flush()
        if self.wandb is not None:
            step = record.get("step")
            self.wandb.log(record, step=int(step) if step is not None else None)
        if stdout:
            print(_format_record(record), flush=True)

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:  # pragma: no cover
            pass
        if self.wandb is not None:  # pragma: no cover - optional dep
            self.wandb.finish()


def _format_record(rec: dict[str, Any]) -> str:
    head = f"step {rec.get('step', '?'):>8}"
    keys = [
        ("loss", "loss"),
        ("loss_recon", "recon"),
        ("loss_aux", "aux"),
        ("fvu_mean", "fvu"),
        ("l0_mean", "L0"),
        ("dead/fraction_mean", "dead"),
        ("lr", "lr"),
        ("tokens", "tok"),
        ("sec_per_step", "s/it"),
    ]
    parts = []
    for k, label in keys:
        if k in rec and rec[k] is not None:
            v = rec[k]
            parts.append(f"{label}={v:.4g}" if isinstance(v, (int, float)) else f"{label}={v}")
    return head + " | " + "  ".join(parts)


# --------------------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------------------
@dataclass
class TrainState:
    step: int = 0
    tokens: int = 0
    best_fvu: float = float("inf")


class Trainer:
    def __init__(
        self,
        cfg: Config,
        clt: CrossLayerTranscoder,
        buffer: Iterable,
        model: HookedFoundationModel | None = None,
    ) -> None:
        self.cfg = cfg
        self.clt = clt
        self.buffer = buffer
        self.model = model
        self.device = torch.device(resolve_device(cfg.train.device))
        self.clt.to(self.device)

        self.opt = torch.optim.Adam(
            self.clt.parameters(),
            lr=cfg.train.lr,
            betas=tuple(cfg.train.betas),
            eps=cfg.train.eps,
            weight_decay=cfg.train.weight_decay,
        )
        self.state = TrainState()
        os.makedirs(cfg.train.out_dir, exist_ok=True)
        save_config(cfg, os.path.join(cfg.train.out_dir, "config.yaml"))
        self.logger = JSONLLogger(
            cfg.train.out_dir, cfg.train.metrics_file, wandb_cfg=cfg.train.wandb
        )

        amp = str(cfg.train.amp_dtype).lower()
        self.amp_dtype = None if amp in ("none", "null", "") else resolve_dtype(amp)
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        self._grad_scaler = (
            torch.cuda.amp.GradScaler()
            if (self.use_amp and self.amp_dtype == torch.float16)
            else None
        )

        if cfg.train.compile:
            try:
                self.clt = torch.compile(self.clt)  # type: ignore[assignment]
            except Exception as exc:  # pragma: no cover
                print(f"[warn] torch.compile failed ({exc}); continuing eagerly")

    # ------------------------------------------------------------------ steps
    def _forward_loss(self, x: torch.Tensor, y: torch.Tensor, u: torch.Tensor | None = None):
        clt = self.clt
        out = clt(x, inject=u) if u is not None else clt(x)
        return out, clt_loss(
            clt,
            y=y,
            yhat=out.yhat,
            preacts=out.preacts,
            acts=out.acts,
            alpha=self.cfg.clt.alpha,
            k_aux=self.cfg.clt.k_aux,
            dead_threshold_tokens=self.cfg.clt.dead_threshold_tokens,
        )

    def train_step(self) -> dict[str, float]:
        cfg = self.cfg
        t0 = time.time()
        batch = self.buffer.next_batch()
        x = batch.x.to(self.device, non_blocking=True)
        y = batch.y.to(self.device, non_blocking=True)
        u = getattr(batch, "inject", None)
        if u is not None:
            u = u.to(self.device, non_blocking=True)
        elif self._raw_clt().n_inject:
            raise RuntimeError(
                "the transcoder expects injected features "
                f"({', '.join(self._raw_clt().inject_features)}) but the activation "
                "source produced none; build the buffer with inject_features="
                "cfg.clt.inject_features"
            )

        lr = lr_at_step(self.state.step, cfg.train)
        for g in self.opt.param_groups:
            g["lr"] = lr

        self.opt.zero_grad(set_to_none=True)
        if self.use_amp:
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                out, loss = self._forward_loss(x, y, u)
        else:
            out, loss = self._forward_loss(x, y, u)

        if self._grad_scaler is not None:
            self._grad_scaler.scale(loss.total).backward()
            self._grad_scaler.unscale_(self.opt)
            gnorm = torch.nn.utils.clip_grad_norm_(self.clt.parameters(), cfg.train.grad_clip)
            self._grad_scaler.step(self.opt)
            self._grad_scaler.update()
        else:
            loss.total.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(self.clt.parameters(), cfg.train.grad_clip)
            self.opt.step()

        n_tokens = int(x.shape[1])
        self.state.step += 1
        self.state.tokens += n_tokens

        rec = loss.item_dict()
        rec.update(
            {
                "step": self.state.step,
                "lr": lr,
                "tokens": self.state.tokens,
                "grad_norm": float(gnorm),
                "sec_per_step": time.time() - t0,
            }
        )
        rec.update(M.reconstruction_metrics(out.yhat.detach(), y, out.acts.detach()))
        rec.update(M.dead_latent_stats(self._raw_clt(), cfg.clt.dead_threshold_tokens))
        rec.update(M.injected_feature_stats(self._raw_clt()))
        if hasattr(self.buffer, "stats"):
            rec.update(self.buffer.stats())
        return rec

    def _raw_clt(self) -> CrossLayerTranscoder:
        return getattr(self.clt, "_orig_mod", self.clt)

    def train(self) -> None:
        cfg = self.cfg
        start = self.state.step
        print(
            f"[train] {'CLT' if cfg.clt.cross_layer else 'PLT'} "
            f"L={self.clt.n_layers} d_model={self.clt.d_model} d_latent={self.clt.d_latent} "
            f"k={self.clt.k} params={self._raw_clt().num_parameters():,} device={self.device}"
            + (
                f" inject={'+'.join(self._raw_clt().inject_features)}"
                if self._raw_clt().n_inject
                else ""
            ),
            flush=True,
        )
        try:
            while self.state.step < cfg.train.steps:
                try:
                    rec = self.train_step()
                except StopIteration:
                    print("[train] data source exhausted; stopping early", flush=True)
                    break
                step = self.state.step
                if step % cfg.train.log_every == 0 or step == start + 1:
                    self.logger.log(rec)
                if cfg.train.ckpt_every and step % cfg.train.ckpt_every == 0:
                    self.save_checkpoint(step)
        except KeyboardInterrupt:  # pragma: no cover - interactive
            print("\n[train] interrupted; saving checkpoint", flush=True)
        finally:
            self.save_checkpoint(self.state.step, final=True)
            self.logger.close()

    # ------------------------------------------------------------ checkpoints
    def save_checkpoint(self, step: int, final: bool = False) -> str:
        out_dir = self.cfg.train.out_dir
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"ckpt_{step}.pt")
        payload = {
            "step": step,
            "tokens": self.state.tokens,
            "model_state": self._raw_clt().state_dict(),
            "optimizer_state": self.opt.state_dict(),
            "config": self.cfg.to_dict(),
            "clt_config": self._raw_clt().config_dict(),
        }
        torch.save(payload, path)
        link = os.path.join(out_dir, "latest.pt")
        try:
            if os.path.islink(link) or os.path.exists(link):
                os.remove(link)
            os.symlink(os.path.basename(path), link)
        except OSError:  # pragma: no cover - filesystems without symlinks
            torch.save(payload, link)
        if not final:
            self._prune_checkpoints()
        print(f"[ckpt] wrote {path}", flush=True)
        return path

    def _prune_checkpoints(self) -> None:
        keep = int(self.cfg.train.keep_last_n_ckpts)
        if keep <= 0:
            return
        out_dir = self.cfg.train.out_dir
        cks = []
        for f in os.listdir(out_dir):
            if f.startswith("ckpt_") and f.endswith(".pt"):
                try:
                    cks.append((int(f[len("ckpt_") : -len(".pt")]), f))
                except ValueError:
                    continue
        cks.sort()
        for _, f in cks[:-keep]:
            try:
                os.remove(os.path.join(out_dir, f))
            except OSError:  # pragma: no cover
                pass

    def load_checkpoint(self, path: str, load_optimizer: bool = True) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self._raw_clt().load_state_dict(ck["model_state"])
        if load_optimizer and "optimizer_state" in ck:
            self.opt.load_state_dict(ck["optimizer_state"])
        self.state.step = int(ck.get("step", 0))
        self.state.tokens = int(ck.get("tokens", 0))
        print(f"[ckpt] resumed from {path} at step {self.state.step}", flush=True)


# --------------------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------------------
def build_everything(cfg: Config, model: HookedFoundationModel | None = None):
    """Model -> SMILES stream -> activation buffer -> CLT -> Trainer."""
    torch.manual_seed(cfg.train.seed)

    if model is None:
        model = build_model(cfg.model)
    cfg.clt.resolve(d_model=model.d_model, n_layers=model.n_layers)

    device = resolve_device(cfg.train.device)
    clt = CrossLayerTranscoder.from_config(cfg.clt, device=device)

    stream = build_smiles_stream(cfg.data)
    buffer = ActivationBuffer(
        model=model,
        smiles_iter=stream,
        buffer_tokens=cfg.train.buffer_tokens,
        token_batch_size=cfg.train.token_batch_size,
        batch_size=cfg.train.batch_size,
        refill_at=cfg.train.refill_at,
        device=cfg.train.buffer_device,
        dtype=cfg.train.buffer_dtype,
        out_device=device,
        out_dtype="float32",
        max_length=cfg.model.max_length,
        inject_features=cfg.clt.inject_features,
        seed=cfg.data.seed,
    )
    trainer = Trainer(cfg, clt, buffer, model=model)
    return trainer


def load_clt_from_checkpoint(
    path: str, device: str = "cpu", map_location: str | None = None
) -> tuple[CrossLayerTranscoder, Config]:
    """Rebuild a CLT (and its Config) from a checkpoint written by :class:`Trainer`."""
    ck = torch.load(path, map_location=map_location or device, weights_only=False)
    cfg = Config.from_dict(ck["config"])
    clt = CrossLayerTranscoder.from_config(cfg.clt, device=device)
    clt.load_state_dict(ck["model_state"])
    clt.eval()
    return clt, cfg


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI shim
    """Entry point mirroring ``scripts/train_clt.py``."""
    import argparse

    from ..config import load_config

    ap = argparse.ArgumentParser(description="Train a cross-layer transcoder")
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--resume", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override)
    trainer = build_everything(cfg)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.train()
    return 0
