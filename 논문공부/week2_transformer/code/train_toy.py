"""작은 Transformer를 copy/reverse 과제에 학습하고 held-out 및 greedy 성능을 측정한다."""

from __future__ import annotations

import argparse
import math
import platform
import random
from dataclasses import dataclass
from typing import Collection

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from transformer import Transformer

PAD, BOS, EOS = 0, 1, 2


@dataclass(frozen=True)
class Example:
    src: Tensor
    decoder_input: Tensor
    target: Tensor


def make_example(source: Tensor, task: str) -> Example:
    """source를 decoder 입력(<sos>+정답)과 target(정답+<eos>)으로 변환한다."""
    transformed = source if task == "copy" else source.flip(0)
    return Example(
        source,
        torch.cat((torch.tensor([BOS]), transformed)),
        torch.cat((transformed, torch.tensor([EOS]))),
    )


def sequence_key(source: Tensor) -> tuple[int, ...]:
    return tuple(int(token) for token in source.tolist())


def random_source(generator: torch.Generator, vocab_size: int = 20) -> Tensor:
    length = int(torch.randint(8, 13, (1,), generator=generator).item())
    return torch.randint(3, vocab_size, (length,), generator=generator)


class ToyDataset(Dataset[Example]):
    """별도 시드로 만든 고정·고유 held-out 데이터셋."""

    def __init__(self, size: int, task: str, seed: int, vocab_size: int = 20) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.examples: list[Example] = []
        seen: set[tuple[int, ...]] = set()
        while len(self.examples) < size:
            source = random_source(generator, vocab_size)
            key = sequence_key(source)
            if key not in seen:
                seen.add(key)
                self.examples.append(make_example(source, task))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Example:
        return self.examples[index]


def collate(examples: list[Example]) -> tuple[Tensor, Tensor, Tensor]:
    max_src = max(item.src.numel() for item in examples)
    max_tgt = max(item.target.numel() for item in examples)
    src = torch.full((len(examples), max_src), PAD, dtype=torch.long)
    decoder_input = torch.full((len(examples), max_tgt), PAD, dtype=torch.long)
    target = torch.full((len(examples), max_tgt), PAD, dtype=torch.long)
    for row, item in enumerate(examples):
        src[row, : item.src.numel()] = item.src
        decoder_input[row, : item.decoder_input.numel()] = item.decoder_input
        target[row, : item.target.numel()] = item.target
    return src, decoder_input, target


def random_batch(
    batch_size: int,
    task: str,
    generator: torch.Generator,
    excluded: Collection[tuple[int, ...]],
    vocab_size: int = 20,
) -> tuple[Tensor, Tensor, Tensor]:
    """매 step 새 시퀀스를 만들고 held-out 및 현재 배치와의 중복을 제거한다."""
    examples: list[Example] = []
    used = set(excluded)
    while len(examples) < batch_size:
        source = random_source(generator, vocab_size)
        key = sequence_key(source)
        if key not in used:
            used.add(key)
            examples.append(make_example(source, task))
    return collate(examples)


class WarmupSchedule:
    def __init__(self, optimizer: torch.optim.Optimizer, d_model: int, warmup: int) -> None:
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup = warmup
        self.step_number = 0

    def step(self) -> float:
        self.step_number += 1
        step = self.step_number
        rate = self.d_model ** -0.5 * min(step ** -0.5, step * self.warmup ** -1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.step()
        return rate


@torch.no_grad()
def teacher_forced_metrics(model: Transformer, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct = total = exact = sequences = 0
    for src, decoder_input, target in loader:
        src, decoder_input, target = src.to(device), decoder_input.to(device), target.to(device)
        prediction = model(src, decoder_input).argmax(-1)
        valid = target.ne(PAD)
        correct += int((prediction.eq(target) & valid).sum().item())
        total += int(valid.sum().item())
        exact += int(((prediction.eq(target) | ~valid).all(dim=1)).sum().item())
        sequences += target.size(0)
    return correct / total, exact / sequences


@torch.no_grad()
def greedy_decode(model: Transformer, src: Tensor, max_steps: int) -> Tensor:
    model.eval()
    memory, memory_mask = model.encode(src)
    generated = torch.full((src.size(0), 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_steps):
        next_token = model.decode(generated, memory, memory_mask)[:, -1].argmax(-1)
        next_token = torch.where(finished, torch.full_like(next_token, PAD), next_token)
        generated = torch.cat((generated, next_token[:, None]), dim=1)
        finished |= next_token.eq(EOS)
        if bool(finished.all()):
            break
    return generated[:, 1:]


@torch.no_grad()
def greedy_metrics(model: Transformer, loader: DataLoader, device: torch.device) -> tuple[float, float, list[tuple[list[int], list[int], list[int]]]]:
    correct = total = exact = sequences = 0
    samples: list[tuple[list[int], list[int], list[int]]] = []
    for src, _, target in loader:
        src, target = src.to(device), target.to(device)
        prediction = greedy_decode(model, src, target.size(1))
        if prediction.size(1) < target.size(1):
            prediction = nn.functional.pad(prediction, (0, target.size(1) - prediction.size(1)), value=PAD)
        prediction = prediction[:, : target.size(1)]
        valid = target.ne(PAD)
        correct += int((prediction.eq(target) & valid).sum().item())
        total += int(valid.sum().item())
        exact += int(((prediction.eq(target) | ~valid).all(dim=1)).sum().item())
        sequences += target.size(0)
        for index in range(min(2 - len(samples), src.size(0))):
            samples.append((src[index][src[index].ne(PAD)].tolist(), target[index][valid[index]].tolist(), prediction[index].tolist()))
    return correct / total, exact / sequences, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Transformer copy/reverse 장난감 과제 학습")
    parser.add_argument("--task", choices=("copy", "reverse"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=800)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--share-embeddings", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"gpu={gpu}")
    print(f"seed={args.seed}")
    print(f"task={args.task} steps={args.steps} val_size={args.val_size} batch_size={args.batch_size} eval_every={args.eval_every}")
    print(f"d_model=128 layers=2 heads=4 d_ff=512 dropout=0.1 warmup={args.warmup} label_smoothing={args.label_smoothing} share_embeddings={args.share_embeddings}")

    val_data = ToyDataset(args.val_size, args.task, args.seed + 10000)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    heldout_keys = {sequence_key(example.src) for example in val_data.examples}
    train_generator = torch.Generator().manual_seed(args.seed)
    print(f"data=online_random_per_step heldout_unique={len(heldout_keys)} train_heldout_overlap=0")
    model = Transformer(20, 20, d_model=128, n_heads=4, n_layers=2, d_ff=512, dropout=0.1, max_len=32, share_embeddings=args.share_embeddings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    schedule = WarmupSchedule(optimizer, 128, args.warmup)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)

    interval_loss = interval_tokens = 0.0
    for step in range(1, args.steps + 1):
        model.train()
        src, decoder_input, target = random_batch(
            args.batch_size, args.task, train_generator, heldout_keys
        )
        src, decoder_input, target = src.to(device), decoder_input.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(src, decoder_input)
        loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rate = schedule.step()
        count = int(target.ne(PAD).sum().item())
        interval_loss += loss.item() * count
        interval_tokens += count

        if step % args.eval_every == 0 or step == args.steps:
            tf_token, tf_sequence = teacher_forced_metrics(model, val_loader, device)
            greedy_token, greedy_sequence, _ = greedy_metrics(model, val_loader, device)
            print(
                f"step={step:04d} train_loss={interval_loss / interval_tokens:.4f} "
                f"tf_token_acc={tf_token:.4f} tf_sequence_acc={tf_sequence:.4f} "
                f"greedy_token_acc={greedy_token:.4f} greedy_sequence_acc={greedy_sequence:.4f} "
                f"lr={rate:.7f}"
            )
            interval_loss = interval_tokens = 0.0

    token_accuracy, sequence_accuracy, samples = greedy_metrics(model, val_loader, device)
    print(f"greedy_token_acc={token_accuracy:.4f} greedy_sequence_acc={sequence_accuracy:.4f}")
    for index, (src, target, prediction) in enumerate(samples, start=1):
        print(f"sample_{index}_src={src}")
        print(f"sample_{index}_target={target}")
        print(f"sample_{index}_prediction={prediction}")


if __name__ == "__main__":
    main()
