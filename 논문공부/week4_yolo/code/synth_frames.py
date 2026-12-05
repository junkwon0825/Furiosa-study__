"""Create small labeled synthetic flame and non-flame frame sequences."""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data_synth"


def report_environment(seed: int) -> None:
    """Print the reproducibility information required by the exercise."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"gpu={gpu}")
    print(f"seed={seed}")


def parse_size(value: str) -> tuple[int, int]:
    """Parse WIDTHxHEIGHT or a single square side length."""
    normalized = value.lower().replace("×", "x")
    try:
        if "x" in normalized:
            width, height = (int(part) for part in normalized.split("x", 1))
        else:
            width = height = int(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT or one integer") from exc
    if width < 96 or height < 96:
        raise argparse.ArgumentTypeError("each image dimension must be at least 96")
    return width, height


def factory_background(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Make a simple gray industrial-looking background."""
    vertical = np.linspace(68, 108, height, dtype=np.float32)[:, None, None]
    image = np.repeat(vertical, width, axis=1)
    image = np.repeat(image, 3, axis=2)
    noise = rng.normal(0, 5, image.shape).astype(np.float32)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    cv2.rectangle(image, (0, int(height * 0.72)), (width, height), (58, 58, 58), -1)
    for x in range(width // 8, width, width // 4):
        cv2.rectangle(image, (x, height // 5), (x + max(8, width // 30), int(height * 0.72)), (82, 86, 88), -1)
    cv2.line(image, (0, height // 5), (width, height // 5), (125, 125, 125), 3)
    return image


def draw_flame(image: np.ndarray, center: tuple[int, int], axes: tuple[int, int]) -> None:
    """Draw nested orange-to-yellow ellipses resembling a stylized flame."""
    colors = [(0, 70, 235), (0, 145, 255), (35, 220, 255)]
    scales = (1.0, 0.68, 0.34)
    for color, scale in zip(colors, scales, strict=True):
        scaled = (max(2, int(axes[0] * scale)), max(3, int(axes[1] * scale)))
        offset = int((1.0 - scale) * axes[1] * 0.45)
        cv2.ellipse(image, (center[0], center[1] + offset), scaled, 0, 0, 360, color, -1, cv2.LINE_AA)


def build_sequence(
    out_dir: Path,
    sequence: str,
    has_flame: bool,
    n: int,
    width: int,
    height: int,
    seed: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed + (1 if has_flame else 2))
    labels: list[dict[str, object]] = []
    sequence_dir = out_dir / sequence
    sequence_dir.mkdir(parents=True, exist_ok=True)
    base_x, base_y = int(width * 0.58), int(height * 0.62)
    for index in range(n):
        image = factory_background(width, height, rng)
        # A static dark-red box is intentionally present in both sequences.
        cv2.rectangle(image, (int(width * 0.12), int(height * 0.48)), (int(width * 0.25), int(height * 0.66)), (20, 30, 125), -1)
        bbox = None
        if has_flame:
            cx = base_x + int(rng.integers(-5, 6))
            cy = base_y + int(rng.integers(-4, 5))
            ax = max(10, int(width * 0.055) + int(rng.integers(-3, 4)))
            ay = max(16, int(height * 0.14) + int(rng.integers(-6, 7)))
            draw_flame(image, (cx, cy), (ax, ay))
            bbox = [cx - ax, cy - ay, cx + ax, cy + ay]
        filename = f"frame_{index:03d}.jpg"
        target = sequence_dir / filename
        if not cv2.imwrite(str(target), image):
            raise OSError(f"failed to write {target}")
        labels.append(
            {
                "path": target.relative_to(out_dir).as_posix(),
                "sequence": sequence,
                "frame_index": index,
                "flame": has_flame,
                "flame_bbox_xyxy": bbox,
            }
        )
    return labels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12, help="frames per sequence (total is 2*n, maximum 60)")
    parser.add_argument("--size", type=parse_size, default=parse_size("640x384"), help="WIDTHxHEIGHT or square side")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.n < 1 or args.n * 2 > 60:
        raise SystemExit("--n must be between 1 and 30 (two sequences are generated)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    report_environment(args.seed)
    width, height = args.size
    args.out.mkdir(parents=True, exist_ok=True)
    labels = build_sequence(args.out, "flame", True, args.n, width, height, args.seed)
    labels += build_sequence(args.out, "no_flame", False, args.n, width, height, args.seed)
    label_path = args.out / "labels.json"
    label_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"generated_frames={len(labels)}")
    print(f"flame_frames={sum(bool(item['flame']) for item in labels)}")
    print(f"no_flame_frames={sum(not bool(item['flame']) for item in labels)}")
    print(f"labels={label_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
