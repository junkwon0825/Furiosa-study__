"""Detect synthetic fire candidates using HSV color, area, and temporal flicker."""

from __future__ import annotations

import argparse
import csv
import platform
import sys
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def report_environment(seed: int) -> None:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"gpu={gpu}")
    print(f"seed={seed}")


def read_frames(source: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ordered images from a directory, one image, or a video."""
    if source.is_dir():
        files = sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise ValueError(f"no supported images in {source}")
        for path in files:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"WARNING unreadable_image={path}")
                continue
            yield path.name, frame
        return
    if source.suffix.lower() in IMAGE_SUFFIXES:
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError(f"unable to read image {source}")
        yield source.name, frame
        return
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"unable to open input {source}")
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield f"frame_{index:06d}", frame
            index += 1
    finally:
        capture.release()


def fire_mask(frame: np.ndarray) -> np.ndarray:
    """Return a cleaned orange/yellow/red HSV mask."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    warm = cv2.inRange(hsv, np.array([0, 100, 125]), np.array([38, 255, 255]))
    kernel = np.ones((5, 5), dtype=np.uint8)
    return cv2.morphologyEx(warm, cv2.MORPH_OPEN, kernel)


def flicker_score(previous: np.ndarray | None, current: np.ndarray) -> float:
    """Measure changed warm-color pixels relative to their union."""
    if previous is None:
        return 0.0
    union = cv2.bitwise_or(previous, current)
    union_area = int(cv2.countNonZero(union))
    if union_area == 0:
        return 0.0
    changed = cv2.bitwise_xor(previous, current)
    return float(cv2.countNonZero(changed) / union_area)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data_synth" / "flame", help="image folder, image, or video")
    parser.add_argument("--seed", type=int, default=42, help="fixed seed for reproducible execution")
    parser.add_argument("--min-area", type=int, default=250, help="minimum warm-color contour area")
    parser.add_argument("--min-flicker", type=float, default=0.025, help="minimum temporal mask change ratio")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs", help="CSV and annotation directory")
    parser.add_argument("--max-annotations", type=int, default=6, help="maximum annotated candidate frames to save")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report_environment(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem or "input"
    csv_path = args.output_dir / f"{stem}_detections.csv"
    rows: list[dict[str, object]] = []
    previous: np.ndarray | None = None
    annotations = 0
    for index, (name, frame) in enumerate(read_frames(args.input)):
        mask = fire_mask(frame)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [contour for contour in contours if cv2.contourArea(contour) >= args.min_area]
        area = float(sum(cv2.contourArea(contour) for contour in valid))
        flicker = flicker_score(previous, mask)
        candidate = bool(valid and flicker >= args.min_flicker)
        boxes: list[list[int]] = []
        for contour in valid:
            x, y, width, height = cv2.boundingRect(contour)
            boxes.append([x, y, x + width, y + height])
            if candidate:
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
        if candidate and annotations < args.max_annotations:
            output = args.output_dir / f"{stem}_annotated_{index:03d}.jpg"
            cv2.imwrite(str(output), frame)
            annotations += 1
        rows.append(
            {
                "frame": name,
                "candidate": int(candidate),
                "warm_area_px": f"{area:.1f}",
                "flicker_score": f"{flicker:.6f}",
                "boxes_xyxy": boxes,
            }
        )
        previous = mask
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame", "candidate", "warm_area_px", "flicker_score", "boxes_xyxy"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"input={args.input}")
    print(f"frames={len(rows)}")
    print(f"candidate_count={sum(int(row['candidate']) for row in rows)}")
    print(f"csv={csv_path}")
    print(f"annotations_saved={annotations}")
    print("Not evaluated (no labeled real dataset)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
