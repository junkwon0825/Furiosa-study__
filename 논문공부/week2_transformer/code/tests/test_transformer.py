"""처음부터 구현한 Transformer의 shape, mask, positional encoding을 검증한다."""

import torch

from train_toy import BOS, EOS, ToyDataset, make_example, random_batch, sequence_key
from transformer import MultiHeadAttention, PositionalEncoding, Transformer, make_causal_mask, make_padding_mask


def test_transformer_shape() -> None:
    model = Transformer(24, 24, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0)
    src = torch.tensor([[3, 4, 5, 0], [6, 7, 8, 9]])
    tgt = torch.tensor([[1, 3, 4], [1, 6, 7]])
    assert model(src, tgt).shape == (2, 3, 24)


def test_attention_weights_sum_to_one() -> None:
    attention = MultiHeadAttention(d_model=32, n_heads=4, dropout=0.0)
    x = torch.randn(2, 5, 32)
    _, weights = attention(x, x, x)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 4, 5))


def test_causal_mask_prevents_future_leakage() -> None:
    torch.manual_seed(7)
    attention = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.0).eval()
    original = torch.randn(1, 5, 16)
    changed = original.clone()
    changed[:, 3:] = torch.randn_like(changed[:, 3:]) * 100
    mask = make_causal_mask(5)
    output_a, _ = attention(original, original, original, mask)
    output_b, _ = attention(changed, changed, changed, mask)
    torch.testing.assert_close(output_a[:, :3], output_b[:, :3])


def test_padding_positions_receive_zero_attention() -> None:
    attention = MultiHeadAttention(d_model=16, n_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 4, 16)
    tokens = torch.tensor([[3, 4, 0, 0], [5, 6, 7, 0]])
    _, weights = attention(x, x, x, make_padding_mask(tokens))
    assert torch.count_nonzero(weights[0, :, :, 2:]) == 0
    assert torch.count_nonzero(weights[1, :, :, 3:]) == 0


def test_positional_encoding_range_and_first_row() -> None:
    pe = PositionalEncoding(d_model=16, max_len=40, dropout=0.0).pe[0]
    assert pe.shape == (40, 16)
    assert torch.all(pe >= -1.0) and torch.all(pe <= 1.0)
    torch.testing.assert_close(pe[0, 0::2], torch.zeros(8))
    torch.testing.assert_close(pe[0, 1::2], torch.ones(8))


def test_xavier_initialization_preserves_zero_padding_rows() -> None:
    model = Transformer(24, 24, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0)
    assert torch.count_nonzero(model.src_embedding.weight[0]) == 0
    assert torch.count_nonzero(model.tgt_embedding.weight[0]) == 0


def test_decoder_input_is_shifted_target() -> None:
    example = make_example(torch.tensor([3, 7, 11]), "reverse")
    assert example.decoder_input.tolist() == [BOS, 11, 7, 3]
    assert example.target.tolist() == [11, 7, 3, EOS]


def test_online_batch_excludes_heldout_sequences() -> None:
    heldout = ToyDataset(size=32, task="copy", seed=10042)
    heldout_keys = {sequence_key(example.src) for example in heldout.examples}
    src, _, _ = random_batch(
        batch_size=64,
        task="copy",
        generator=torch.Generator().manual_seed(42),
        excluded=heldout_keys,
    )
    batch_keys = {sequence_key(row[row.ne(0)]) for row in src}
    assert len(batch_keys) == 64
    assert batch_keys.isdisjoint(heldout_keys)
