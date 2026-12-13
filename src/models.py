"""Small sequence classifiers on landmark features. Both take x [B, T, D] float and mask [B, T] bool (True = valid).

(a) CNNBiGRU: linear input projection -> residual 1D convolutions (local motion patterns) -> optional temporal
    max-pooling by `pool` (T=32 -> 16 halves the cost of the recurrence on CPU) -> 2-layer BiGRU
    -> masked mean + max pooling over time -> linear head.
(b) TransformerClassifier: linear embedding of `patch` consecutive frames per token (patch=1: one token per
    frame) + CLS token + learned positional embeddings -> pre-norm Transformer encoder (key-padding mask)
    -> CLS output -> linear head.
Masked frames never influence the output: the GRU sees them as zeros, the Transformer cannot attend to them
(a pooled step / patch is valid when any of its frames is valid).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, d: int, kernel: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel, padding=kernel // 2)
        self.bn = nn.BatchNorm1d(d)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # h [B, d, T]
        return h + self.drop(self.act(self.bn(self.conv(h))))


def _pool_time(h: torch.Tensor, mask: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Max-pool h [B, C, T] and the mask [B, T] over time by k (T padded with masked steps to a multiple of k)."""
    T = h.shape[-1]
    pad = (-T) % k
    if pad:
        h = nn.functional.pad(h, (0, pad))
        mask = nn.functional.pad(mask, (0, pad), value=False)
    hm = h.masked_fill(~mask.unsqueeze(1), float("-inf"))
    hp = nn.functional.max_pool1d(hm, k)
    mp = mask.view(mask.shape[0], -1, k).any(-1)
    hp = torch.where(mp.unsqueeze(1), hp, torch.zeros_like(hp))
    return hp, mp


class CNNBiGRU(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, d: int = 128, conv_layers: int = 2, kernel: int = 5,
                 pool: int = 1, gru_hidden: int = 128, gru_layers: int = 2, dropout: float = 0.3, **_: Any):
        super().__init__()
        self.pool = int(pool)
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout))
        self.convs = nn.ModuleList([ConvBlock(d, kernel, dropout) for _ in range(conv_layers)])
        self.gru = nn.GRU(d, gru_hidden, num_layers=gru_layers, batch_first=True, bidirectional=True,
                          dropout=dropout if gru_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(4 * gru_hidden), nn.Dropout(dropout),
                                  nn.Linear(4 * gru_hidden, n_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)                       # [B, T, 1]
        h = self.inp(x) * m
        h = h.transpose(1, 2)
        for conv in self.convs:
            h = conv(h) * m.transpose(1, 2)
        if self.pool > 1:
            h, mask = _pool_time(h, mask, self.pool)
            m = mask.unsqueeze(-1).to(x.dtype)
        h, _ = self.gru(h.transpose(1, 2))                       # [B, T', 2H]
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))  # all frames masked -> 0
        return self.head(torch.cat([mean, mx], dim=-1))


class TransformerClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, T: int = 32, d: int = 128, layers: int = 4, heads: int = 4,
                 ff: int = 256, dropout: float = 0.1, patch: int = 1, **_: Any):
        super().__init__()
        self.patch = int(patch)
        self.inp = nn.Linear(in_dim * self.patch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, math.ceil(T / self.patch) + 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x * mask.unsqueeze(-1).to(x.dtype)
        B, T, D = x.shape
        if self.patch > 1:
            pad = (-T) % self.patch
            if pad:
                x = nn.functional.pad(x, (0, 0, 0, pad))
                mask = nn.functional.pad(mask, (0, pad), value=False)
            x = x.reshape(B, -1, self.patch * D)
            mask = mask.view(B, -1, self.patch).any(-1)
            T = x.shape[1]
        if T + 1 > self.pos.shape[1]:
            raise ValueError(f"{T} tokens > positional table {self.pos.shape[1] - 1}")
        h = torch.cat([self.cls.expand(B, -1, -1), self.inp(x)], dim=1) + self.pos[:, : T + 1]
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~mask], dim=1)
        h = self.enc(self.drop(h), src_key_padding_mask=pad)
        return self.head(self.norm(h[:, 0]))


MODELS = {"gru": CNNBiGRU, "transformer": TransformerClassifier}


def model_spec(model_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Config section {type, gru: {...}, transformer: {...}, ...} -> flat {type, **params of that type}."""
    kind = model_cfg["type"]
    params = model_cfg.get(kind) or {}
    return {"type": kind, **params}


def build_model(cfg: Mapping[str, Any], in_dim: int, n_classes: int, T: int) -> nn.Module:
    """cfg = {"type": "gru" | "transformer", **hyperparameters} (see model_spec)."""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind not in MODELS:
        raise ValueError(f"unknown model type {kind!r}; choose from {sorted(MODELS)}")
    return MODELS[kind](in_dim=in_dim, n_classes=n_classes, T=T, **cfg)


def transfer_weights(model: nn.Module, state: Mapping[str, torch.Tensor]) -> tuple[list[str], list[str]]:
    """Copy every tensor of `state` whose name and shape match into `model` (e.g. a pretrained encoder into a model
    with a new classification head of another size). Returns (loaded names, skipped names)."""
    own = model.state_dict()
    loaded, skipped = [], []
    for k, v in state.items():
        if k in own and tuple(own[k].shape) == tuple(v.shape):
            own[k] = v.detach().clone()
            loaded.append(k)
        else:
            skipped.append(k)
    model.load_state_dict(own)
    return loaded, skipped


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
