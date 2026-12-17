"""Lightweight temporal heads over frozen post embeddings."""
from __future__ import annotations

import math

import torch
from torch import nn

HEADS = ("gru", "transformer", "mean", "diff_transformer")


class TemporalTrendModel(nn.Module):
    """Read a sequence of post vectors and predict period-level labels.

    head="gru"               bidirectional GRU, pooled by masked mean + final states
    head="transformer"       small Transformer encoder with a [CLS] token and index position embeddings
    head="mean"              order-free masked mean/max pooling (tests whether order matters)
    head="diff_transformer"  Transformer with continuous relative-time & rank encoding plus
                             explicit early-vs-late difference and intra-window volatility pooling
    """

    def __init__(
        self,
        emb_dim: int,
        n_time: int,
        n_trend: int,
        n_state: int,
        n_post_state: int = 0,
        head: str = "gru",
        hidden: int = 128,
        layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.2,
        emb_dropout: float = 0.0,
        max_posts: int = 64,
        trend_mode: str = "flat",
        state_to_trend: bool = False,
        mood: bool = False,
        use_prev_emb: bool = False,
    ):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"unknown head {head!r}; choose from {HEADS}")
        self.head = head
        self.use_prev_emb = use_prev_emb
        self.emb_drop = nn.Dropout(emb_dropout) if emb_dropout > 0 else nn.Identity()

        if head == "diff_transformer":
            self.emb_proj = nn.Linear(emb_dim, hidden)
            # Continuous time + relative rank + harmonic phase inside the 14-day window
            self.time_proj = nn.Sequential(
                nn.Linear(n_time + 3, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
            if use_prev_emb:
                self.prev_token_proj = nn.Linear(hidden, hidden, bias=False)
                nn.init.normal_(self.prev_token_proj.weight, std=0.02)
            self.in_norm = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
            layer = nn.TransformerEncoderLayer(
                hidden, n_heads, dim_feedforward=2 * hidden, dropout=dropout, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=max(layers, 1), enable_nested_tensor=False)
            # [h_cls, h_mean, h_late - h_early, h_volatility] (+ [h_mean - h_prev, prev_meta(2)] when use_prev_emb)
            pooled_dim = 4 * hidden + ((hidden + 2) if use_prev_emb else 0)
            token_dim = hidden
            self.pool_norm = nn.LayerNorm(pooled_dim)
        else:
            self.emb_proj = nn.Linear(emb_dim, hidden) if use_prev_emb else None
            self.proj = nn.Sequential(
                nn.Linear(emb_dim + n_time, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
            )
            if head == "gru":
                self.rnn = nn.GRU(
                    hidden, hidden // 2, num_layers=layers, batch_first=True, bidirectional=True,
                    dropout=dropout if layers > 1 else 0.0,
                )
                base_pool = 2 * hidden
            elif head == "transformer":
                self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
                # Learned position embedding (index 0 = [CLS]); attention alone is order-blind.
                self.pos = nn.Embedding(max_posts + 1, hidden)
                layer = nn.TransformerEncoderLayer(
                    hidden, n_heads, dim_feedforward=2 * hidden, dropout=dropout, batch_first=True, norm_first=True
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=max(layers, 1), enable_nested_tensor=False)
                base_pool = hidden
            else:
                base_pool = 2 * hidden
            pooled_dim = base_pool + ((hidden + 2) if use_prev_emb else 0)
            token_dim = hidden
            self.pool_norm = nn.Identity()

        self.dropout = nn.Dropout(dropout)
        if trend_mode not in ("flat", "factored"):
            raise ValueError(f"unknown trend_mode {trend_mode!r}")
        self.trend_mode, self.state_to_trend = trend_mode, state_to_trend
        trend_in = pooled_dim + (n_state if state_to_trend else 0)
        self.trend_out = nn.Linear(trend_in, n_trend)
        self.state_out = nn.Linear(pooled_dim, n_state)
        self.post_out = nn.Linear(token_dim, n_post_state) if n_post_state else None
        self.mood = mood
        if mood:
            self.mood_post = nn.Linear(token_dim, 1)
            self.mood_period = nn.Linear(pooled_dim, 2)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        return (x * m).sum(1) / m.sum(1).clamp(min=1.0)

    @staticmethod
    def _half_diff_and_vol(tokens: torch.Tensor, mask: torch.Tensor, h_mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (late_half_mean - early_half_mean) and mean |token - mean| for multi-post windows (0 when L < 2)."""
        bsz, seqlen, _ = tokens.shape
        lengths = mask.sum(1)  # [B]
        half = lengths // 2    # [B], 0 when L < 2
        idx = torch.arange(seqlen, device=tokens.device).unsqueeze(0).expand(bsz, seqlen)
        early_m = mask & (half.unsqueeze(1) > 0) & (idx < half.unsqueeze(1))
        late_m = mask & (half.unsqueeze(1) > 0) & (idx >= (lengths - half).unsqueeze(1))

        ew = early_m.unsqueeze(-1).to(tokens.dtype)
        lw = late_m.unsqueeze(-1).to(tokens.dtype)
        h_early = (tokens * ew).sum(1) / ew.sum(1).clamp(min=1.0)
        h_late = (tokens * lw).sum(1) / lw.sum(1).clamp(min=1.0)
        multi = (lengths >= 2).unsqueeze(-1).to(tokens.dtype)
        h_diff = (h_late - h_early) * multi

        dev = (tokens - h_mean.unsqueeze(1)).abs()
        m = mask.unsqueeze(-1).to(tokens.dtype)
        h_vol = ((dev * m).sum(1) / m.sum(1).clamp(min=1.0)) * multi
        return h_diff, h_vol

    def forward(
        self,
        emb: torch.Tensor,
        tfeat: torch.Tensor,
        mask: torch.Tensor,
        prev_emb: torch.Tensor | None = None,
        prev_meta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """emb [B,T,D], tfeat [B,T,F], mask [B,T] (True = real post)."""
        emb_d = self.emb_drop(emb)

        if self.head == "diff_transformer":
            h_emb = self.emb_proj(emb_d)
            lengths = mask.sum(1).clamp(min=1)
            idx = torch.arange(emb.size(1), device=emb.device, dtype=emb.dtype).unsqueeze(0)
            denom = (lengths - 1).clamp(min=1).unsqueeze(1).to(emb.dtype)
            rel_rank = torch.where(lengths.unsqueeze(1) > 1, (idx / denom).clamp(0.0, 1.0), torch.full_like(idx, 0.5))
            offset = tfeat[:, :, 0]
            t_in = torch.cat(
                [
                    tfeat,
                    rel_rank.unsqueeze(-1),
                    torch.sin(math.pi * offset).unsqueeze(-1),
                    torch.cos(math.pi * offset).unsqueeze(-1),
                ],
                dim=-1,
            )
            h_in = h_emb + self.time_proj(t_in)
            h_prev = None
            has_prev = None
            if self.use_prev_emb and prev_emb is not None and prev_meta is not None:
                has_prev = prev_meta[:, :1]  # [B, 1]
                h_prev = self.emb_proj(self.emb_drop(prev_emb)) * has_prev
                h_in = h_in + self.prev_token_proj(h_emb - h_prev.unsqueeze(1)) * has_prev.unsqueeze(1)
            x = self.in_norm(h_in)
            cls = self.cls.expand(x.size(0), -1, -1)
            seq = torch.cat([cls, x], dim=1)
            pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
            out = self.encoder(seq, src_key_padding_mask=pad)
            h_cls, tokens = out[:, 0], out[:, 1:]
            h_mean = self._masked_mean(tokens, mask)
            h_diff, h_vol = self._half_diff_and_vol(tokens, mask, h_mean)
            parts = [h_cls, h_mean, h_diff, h_vol]
            if self.use_prev_emb and h_prev is not None and prev_meta is not None:
                parts.extend([(h_mean - h_prev) * has_prev, prev_meta])
            pooled = self.pool_norm(torch.cat(parts, dim=-1))
        else:
            x = self.proj(torch.cat([emb_d, tfeat], dim=-1))
            if self.head == "gru":
                lengths = mask.sum(1).clamp(min=1).cpu()
                packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
                out, h = self.rnn(packed)
                tokens, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
                last = torch.cat([h[-2], h[-1]], dim=-1)
                pooled = torch.cat([self._masked_mean(tokens, mask), last], dim=-1)
            elif self.head == "transformer":
                cls = self.cls.expand(x.size(0), -1, -1)
                seq = torch.cat([cls, x], dim=1)
                seq = seq + self.pos(torch.arange(seq.size(1), device=seq.device)).unsqueeze(0)
                pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
                out = self.encoder(seq, src_key_padding_mask=pad)
                pooled, tokens = out[:, 0], out[:, 1:]
            else:
                tokens = x
                neg = torch.finfo(x.dtype).min
                mx = x.masked_fill(~mask.unsqueeze(-1), neg).max(1).values
                pooled = torch.cat([self._masked_mean(x, mask), mx], dim=-1)
            if self.use_prev_emb and prev_emb is not None and prev_meta is not None and self.emb_proj is not None:
                has_prev = prev_meta[:, :1]
                h_prev = self.emb_proj(self.emb_drop(prev_emb)) * has_prev
                h_cur = self._masked_mean(tokens, mask)
                pooled = torch.cat([pooled, (h_cur - h_prev) * has_prev, prev_meta], dim=-1)

        pooled = self.dropout(pooled)
        state = self.state_out(pooled)
        trend_in = torch.cat([pooled, state.detach().softmax(-1)], dim=-1) if self.state_to_trend else pooled
        trend = self.trend_out(trend_in)
        if self.trend_mode == "factored":
            any_trend = trend[:, :1]
            trend = torch.cat([nn.functional.logsigmoid(-any_trend),
                               nn.functional.logsigmoid(any_trend) + trend[:, 1:].log_softmax(-1)], dim=-1)
        result = {"trend": trend, "state": state}
        if self.post_out is not None:
            result["post"] = self.post_out(tokens)
        if self.mood:
            result["mood_post"] = self.mood_post(tokens).squeeze(-1)
            result["mood_period"] = self.mood_period(pooled)
        return result
