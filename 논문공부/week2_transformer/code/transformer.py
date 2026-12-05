"""PyTorch로 논문의 encoder-decoder Transformer 핵심 구성요소를 처음부터 구현한다."""

from __future__ import annotations

import argparse
import math
import platform
import random

import torch
from torch import Tensor, nn


def make_padding_mask(tokens: Tensor, pad_idx: int = 0) -> Tensor:
    """Return an additive key mask of shape (B, 1, 1, L)."""
    mask = torch.zeros_like(tokens, dtype=torch.float32)
    mask = mask.masked_fill(tokens.eq(pad_idx), float("-inf"))
    return mask[:, None, None, :]


def make_causal_mask(length: int, *, device: torch.device | None = None) -> Tensor:
    """Return an additive mask of shape (1, 1, L, L) hiding future keys."""
    mask = torch.zeros((length, length), device=device)
    mask = mask.masked_fill(
        torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1),
        float("-inf"),
    )
    return mask[None, None, :, :]


class ScaledDotProductAttention(nn.Module):
    """Compute softmax(QK^T / sqrt(d_k) + additive_mask)V."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        scores = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
        if mask is not None:
            scores = scores + mask.to(dtype=scores.dtype, device=scores.device)
        weights = torch.softmax(scores, dim=-1)
        return self.dropout(weights) @ value, weights


class MultiHeadAttention(nn.Module):
    """Project inputs into heads, apply attention, concatenate, and project with W_O."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_head).transpose(1, 2)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))
        attended, weights = self.attention(q, k, v, mask)
        batch, _, length, _ = attended.shape
        joined = attended.transpose(1, 2).contiguous().view(batch, length, self.d_model)
        return self.w_o(joined), weights


class PositionalEncoding(nn.Module):
    """Add fixed sinusoidal position encodings to batch-first embeddings."""

    def __init__(self, d_model: int = 512, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)].to(dtype=x.dtype))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class EncoderLayer(nn.Module):
    """Post-norm encoder layer: LayerNorm(x + Sublayer(x))."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        attended, _ = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attended))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


class DecoderLayer(nn.Module):
    """Post-norm decoder layer with masked self-attention and cross-attention."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        self_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> Tensor:
        attended, _ = self.self_attention(x, x, x, self_mask)
        x = self.norm1(x + self.dropout(attended))
        attended, _ = self.cross_attention(x, memory, memory, memory_mask)
        x = self.norm2(x + self.dropout(attended))
        return self.norm3(x + self.dropout(self.feed_forward(x)))


class Encoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(
        self, x: Tensor, memory: Tensor, self_mask: Tensor | None = None, memory_mask: Tensor | None = None
    ) -> Tensor:
        for layer in self.layers:
            x = layer(x, memory, self_mask, memory_mask)
        return x


class Transformer(nn.Module):
    """Batch-first encoder-decoder Transformer with optional embedding/output weight sharing."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        *,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        pad_idx: int = 0,
        max_len: int = 5000,
        share_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if share_embeddings and src_vocab_size != tgt_vocab_size:
            raise ValueError("shared embeddings require equal source and target vocab sizes")
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.position = PositionalEncoding(d_model, max_len, dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.output = nn.Linear(d_model, tgt_vocab_size, bias=False)
        if share_embeddings:
            self.tgt_embedding.weight = self.src_embedding.weight
            self.output.weight = self.tgt_embedding.weight
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """논문의 선형/임베딩 가중치를 Xavier uniform으로 초기화한다."""
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.src_embedding.weight[self.pad_idx].zero_()
            self.tgt_embedding.weight[self.pad_idx].zero_()

    def encode(self, src: Tensor) -> tuple[Tensor, Tensor]:
        src_mask = make_padding_mask(src, self.pad_idx)
        x = self.position(self.src_embedding(src) * math.sqrt(self.d_model))
        return self.encoder(x, src_mask), src_mask

    def decode(self, tgt: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        tgt_padding = make_padding_mask(tgt, self.pad_idx)
        causal = make_causal_mask(tgt.size(1), device=tgt.device)
        self_mask = tgt_padding + causal
        x = self.position(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        return self.output(self.decoder(x, memory, self_mask, memory_mask))

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt, memory, src_mask)


def _environment(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"gpu={gpu}")
    print(f"seed={seed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Transformer 구현의 작은 shape smoke test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--share-embeddings", action="store_true")
    args = parser.parse_args()
    _environment(args.seed)
    model = Transformer(20, 20, d_model=32, n_heads=4, n_layers=2, d_ff=64, share_embeddings=args.share_embeddings)
    src = torch.tensor([[3, 4, 5, 0], [6, 7, 8, 9]])
    tgt = torch.tensor([[1, 3, 4], [1, 6, 7]])
    print(f"logits_shape={tuple(model(src, tgt).shape)}")
    print(f"parameters={sum(p.numel() for p in model.parameters())}")


if __name__ == "__main__":
    main()
