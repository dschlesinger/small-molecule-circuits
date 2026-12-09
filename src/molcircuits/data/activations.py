"""Activation buffer: the thing that actually sets SAE/transcoder training quality.

A transformer forward pass gives you tokens that are highly correlated (they come
from the same few molecules). Training directly on those batches gives biased
gradients. The standard fix, used here, is a large shuffled pool:

1. Run the frozen model on ``batch_size`` sequences at a time and append all
   non-pad token activations to a pool of ``buffer_tokens`` tokens.
2. Shuffle the pool.
3. Hand out token batches of ``token_batch_size`` from the pool.
4. When the pool drops below ``refill_at`` of its capacity, top it up with fresh
   sequences and reshuffle.

Activations live as ``[L, n_tokens, d]`` float16 (configurable) on
``buffer_device``; batches are cast to float32/bf16 at use time.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Sequence

import torch

from ..models.base import HookedFoundationModel, resolve_dtype
from .features import resolve_feature_names, token_features

__all__ = ["ActivationBatch", "ActivationBuffer", "ShardedActivationSource"]


class ActivationBatch(tuple):
    """``(x, y)`` token batch, each ``[L, N, d]``, plus optional ``inject``.

    ``inject`` is ``[N, n_feat]`` per-token values of the injected molecule
    features (``None`` when none are configured). It is deliberately *not* part
    of the tuple unpacking, so ``x, y = batch`` keeps working.
    """

    # NB: no __slots__ -- a tuple subclass cannot have a non-empty one.

    def __new__(
        cls, x: torch.Tensor, y: torch.Tensor, inject: torch.Tensor | None = None
    ) -> "ActivationBatch":
        obj = super().__new__(cls, (x, y))
        obj._inject = inject
        return obj

    @property
    def x(self) -> torch.Tensor:
        return self[0]

    @property
    def y(self) -> torch.Tensor:
        return self[1]

    @property
    def inject(self) -> torch.Tensor | None:
        return self._inject


class ActivationBuffer:
    """Shuffled pool of token-level MLP input/output activations.

    Parameters
    ----------
    model
        A frozen :class:`HookedFoundationModel`.
    smiles_iter
        Any iterable of strings. It must be effectively endless for long runs;
        :class:`molcircuits.data.smiles.SmilesStream` with ``repeat=True`` is.
    buffer_tokens
        Pool capacity in tokens (default 500k).
    token_batch_size
        Tokens per training step (default 4096).
    refill_at
        Refill once ``len(pool) < refill_at * buffer_tokens``.
    """

    def __init__(
        self,
        model: HookedFoundationModel,
        smiles_iter: Iterable[str],
        buffer_tokens: int = 500_000,
        token_batch_size: int = 4096,
        batch_size: int = 16,
        refill_at: float = 0.5,
        device: str | torch.device = "cpu",
        dtype: str | torch.dtype = "float16",
        out_device: str | torch.device | None = None,
        out_dtype: str | torch.dtype = "float32",
        max_length: int | None = None,
        keep_special_tokens: bool = True,
        inject_features: Sequence[str] | None = None,
        seed: int = 0,
    ) -> None:
        self.model = model
        self._iter = iter(smiles_iter)
        self.buffer_tokens = int(buffer_tokens)
        self.token_batch_size = int(token_batch_size)
        self.batch_size = int(batch_size)
        self.refill_at = float(refill_at)
        self.device = torch.device(device)
        self.dtype = resolve_dtype(dtype)
        self.out_device = torch.device(out_device) if out_device is not None else None
        self.out_dtype = resolve_dtype(out_dtype)
        self.max_length = max_length
        self.keep_special_tokens = keep_special_tokens
        self.inject_features = resolve_feature_names(inject_features)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))

        self.n_layers = model.n_layers
        self.d_model = model.d_model

        self._x: torch.Tensor | None = None  # [L, n, d]
        self._y: torch.Tensor | None = None
        self._u: torch.Tensor | None = None  # [n, n_feat] injected features
        self._pos = 0  # read cursor into the shuffled pool
        self.tokens_served = 0
        self.sequences_seen = 0
        self.exhausted = False

    # ------------------------------------------------------------------ state
    @property
    def n_available(self) -> int:
        if self._x is None:
            return 0
        return int(self._x.shape[1] - self._pos)

    def __len__(self) -> int:
        return self.n_available

    # ----------------------------------------------------------------- filling
    def _next_sequences(self, n: int) -> list[str]:
        out: list[str] = []
        for s in self._iter:
            out.append(s)
            if len(out) >= n:
                break
        if len(out) < n:
            self.exhausted = True
        return out

    @torch.no_grad()
    def _collect(
        self, target_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """Run the frozen model until ``target_tokens`` non-pad tokens are gathered."""
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        us: list[torch.Tensor] = []
        got = 0
        while got < target_tokens:
            seqs = self._next_sequences(self.batch_size)
            if not seqs:
                break
            io = self.model.mlp_io(
                seqs,
                max_length=self.max_length,
                keep_special_tokens=self.keep_special_tokens,
            )
            x, y = io.flat_tokens()  # [L, n, d] each, pads already dropped
            if x.shape[1] == 0:
                continue
            xs.append(x.to(device=self.device, dtype=self.dtype))
            ys.append(y.to(device=self.device, dtype=self.dtype))
            if self.inject_features:
                # Same flattening order as flat_tokens(), so row i of u belongs
                # to the molecule that produced token i.
                u = token_features(seqs, self.inject_features, io.mask.cpu())
                if u.shape[0] != x.shape[1]:
                    raise RuntimeError(
                        f"injected features gave {u.shape[0]} rows for "
                        f"{x.shape[1]} tokens"
                    )
                us.append(u.to(device=self.device, dtype=self.dtype))
            got += x.shape[1]
            self.sequences_seen += len(seqs)
        if not xs:
            return None
        u_cat = torch.cat(us, dim=0) if us else None
        return torch.cat(xs, dim=1), torch.cat(ys, dim=1), u_cat

    def refill(self, force: bool = False) -> None:
        """Top the pool back up to capacity and reshuffle."""
        keep_x, keep_y, keep_u = None, None, None
        if self._x is not None and self._pos < self._x.shape[1]:
            keep_x = self._x[:, self._pos :]
            keep_y = self._y[:, self._pos :]
            keep_u = self._u[self._pos :] if self._u is not None else None
        have = 0 if keep_x is None else keep_x.shape[1]
        need = max(0, self.buffer_tokens - have)
        if need == 0 and not force:
            self._x, self._y, self._u, self._pos = keep_x, keep_y, keep_u, 0
            self._shuffle()
            return

        fresh = self._collect(need) if need > 0 else None
        if fresh is None and keep_x is None:
            raise StopIteration("SMILES source exhausted and the activation pool is empty")
        if fresh is None:
            self._x, self._y, self._u = keep_x, keep_y, keep_u
        elif keep_x is None:
            self._x, self._y, self._u = fresh
        else:
            self._x = torch.cat([keep_x, fresh[0]], dim=1)
            self._y = torch.cat([keep_y, fresh[1]], dim=1)
            self._u = (
                torch.cat([keep_u, fresh[2]], dim=0)
                if (keep_u is not None and fresh[2] is not None)
                else None
            )
        self._pos = 0
        self._shuffle()

    def _shuffle(self) -> None:
        if self._x is None:
            return
        n = self._x.shape[1]
        perm = torch.randperm(n, generator=self.generator)
        perm = perm.to(self._x.device)
        self._x = self._x.index_select(1, perm)
        self._y = self._y.index_select(1, perm)
        if self._u is not None:
            self._u = self._u.index_select(0, perm)

    # ------------------------------------------------------------------ output
    def next_batch(self, n: int | None = None) -> ActivationBatch:
        """Return the next ``[L, N, d]`` token batch (x, y)."""
        n = int(n or self.token_batch_size)
        if self._x is None or self.n_available < max(
            n, int(self.refill_at * self.buffer_tokens)
        ):
            try:
                self.refill()
            except StopIteration:
                if self.n_available < n:
                    raise
        if self.n_available < n:
            if self.n_available == 0:
                raise StopIteration("activation buffer is empty")
            n = self.n_available
        sl = slice(self._pos, self._pos + n)
        x = self._x[:, sl]
        y = self._y[:, sl]
        u = self._u[sl] if self._u is not None else None
        self._pos += n
        self.tokens_served += n
        dev = self.out_device
        x = x.to(device=dev, dtype=self.out_dtype) if dev else x.to(dtype=self.out_dtype)
        y = y.to(device=dev, dtype=self.out_dtype) if dev else y.to(dtype=self.out_dtype)
        if u is not None:
            u = u.to(device=dev, dtype=self.out_dtype) if dev else u.to(dtype=self.out_dtype)
        return ActivationBatch(x, y, u)

    def __iter__(self) -> Iterator[ActivationBatch]:
        while True:
            try:
                yield self.next_batch()
            except StopIteration:
                return

    def stats(self) -> dict[str, float]:
        return {
            "buffer/available": float(self.n_available),
            "buffer/capacity": float(self.buffer_tokens),
            "buffer/tokens_served": float(self.tokens_served),
            "buffer/sequences_seen": float(self.sequences_seen),
        }


class ShardedActivationSource:
    """Serve token batches from pre-extracted ``.npy`` shards on disk.

    Produced by ``scripts/extract_activations.py``. Each shard is a memmapped
    ``[2, L, n_tokens, d]`` float16 array (index 0 = MLP inputs, 1 = outputs).
    Shards are visited in random order and shuffled within a shard, which is a
    good enough approximation of a global shuffle when shards are large.
    """

    def __init__(
        self,
        shard_paths: Sequence[str],
        token_batch_size: int = 4096,
        out_device: str | torch.device = "cpu",
        out_dtype: str | torch.dtype = "float32",
        seed: int = 0,
        loop: bool = True,
    ) -> None:
        import numpy as np

        if not shard_paths:
            raise ValueError("no activation shards given")
        self._np = np
        self.shard_paths = list(shard_paths)
        self.token_batch_size = int(token_batch_size)
        self.out_device = torch.device(out_device)
        self.out_dtype = resolve_dtype(out_dtype)
        self.loop = loop
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self._order: list[int] = []
        self._shard: torch.Tensor | None = None
        self._pos = 0
        self.tokens_served = 0

    def _load_next_shard(self) -> bool:
        if not self._order:
            if self._shard is not None and not self.loop:
                return False
            idx = torch.randperm(len(self.shard_paths), generator=self.generator).tolist()
            self._order = idx
        path = self.shard_paths[self._order.pop()]
        arr = self._np.load(path, mmap_mode="r")  # header-only until indexed
        if arr.ndim != 4 or arr.shape[0] != 2:
            raise ValueError(f"{path}: expected shape [2, L, n_tokens, d], got {arr.shape}")
        # Explicit copy: we shuffle the whole shard anyway, and torch refuses to
        # wrap a read-only memmap without warning.
        t = torch.from_numpy(self._np.array(arr))  # [2, L, n, d]
        perm = torch.randperm(t.shape[2], generator=self.generator)
        self._shard = t.index_select(2, perm)
        self._pos = 0
        return True

    def next_batch(self, n: int | None = None) -> ActivationBatch:
        n = int(n or self.token_batch_size)
        if self._shard is None or self._shard.shape[2] - self._pos < n:
            if not self._load_next_shard():
                raise StopIteration("activation shards exhausted")
        assert self._shard is not None
        sl = slice(self._pos, self._pos + n)
        x = self._shard[0, :, sl].to(device=self.out_device, dtype=self.out_dtype)
        y = self._shard[1, :, sl].to(device=self.out_device, dtype=self.out_dtype)
        self._pos += n
        self.tokens_served += n
        return ActivationBatch(x, y)

    def __iter__(self) -> Iterator[ActivationBatch]:
        while True:
            try:
                yield self.next_batch()
            except StopIteration:
                return

    def stats(self) -> dict[str, float]:
        return {"buffer/tokens_served": float(self.tokens_served)}
