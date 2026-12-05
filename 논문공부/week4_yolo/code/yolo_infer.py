"""Run Ultralytics inference and log xyxy, class, and confidence values."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def report_environment(seed: int) -> None:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"gpu={gpu}")
    print(f"seed={seed}")


def load_model(weights: Path) -> YOLO:
    """Load/download weights while keeping newly downloaded files in their cache parent."""
    weights = weights.resolve()
    weights.parent.mkdir(parents=True, exist_ok=True)
    existed = weights.exists()
    print(f"weights_requested={weights}")
    print(f"weights_existed_before={existed}")
    previous_cwd = Path.cwd()
    try:
        os.chdir(weights.parent)
        model = YOLO(str(weights) if existed else weights.name)
    finally:
        os.chdir(previous_cwd)
    downloaded = weights.exists()
    print(f"weights_available_after={downloaded}")
    if not downloaded and not existed:
        raise FileNotFoundError(f"download did not create expected weight file: {weights}")
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(os.environ.get("PAPER_STUDY_CACHE", Path.home() / ".cache" / "paper-study")) / "yolo26n.pt", help="Ultralytics .pt weights path (기본: 캐시의 COCO yolo26n.pt, 없으면 자동 다운로드. fire/smoke 가중치는 직접 지정)")
    parser.add_argument("--source", type=Path, default=ROOT / "data_synth" / "flame", help="image, folder, or video source")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="inference image size")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--seed", type=int, default=42, help="fixed random seed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs" / "yolo_annotations", help="annotated image directory")
    parser.add_argument("--max-annotations", type=int, default=6, help="maximum annotated results to save")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    report_environment(args.seed)
    model = load_model(args.weights)
    names = model.names
    normalized = {str(name).lower() for name in names.values()} if isinstance(names, dict) else {str(name).lower() for name in names}
    if not {"fire", "smoke"}.issubset(normalized):
        print("WARNING: weights names do not include both fire and smoke; COCO pretrained weights have no fire class.")
    print(f"class_names={names}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_count = 0
    box_count = 0
    saved = 0
    results = model.predict(source=str(args.source), conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False, stream=True)
    for result in results:
        result_count += 1
        boxes = result.boxes
        if boxes is not None:
            for xyxy, cls, conf in zip(boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist(), strict=True):
                box_count += 1
                print(f"result={Path(result.path).name} xyxy={[round(value, 2) for value in xyxy]} cls={int(cls)} conf={conf:.6f}")
        if saved < args.max_annotations:
            target = args.output_dir / f"{Path(result.path).stem}_annotated.jpg"
            if not cv2.imwrite(str(target), result.plot()):
                raise OSError(f"failed to save annotation {target}")
            saved += 1
    print(f"processed_results={result_count}")
    print(f"detected_boxes={box_count}")
    print(f"annotations_saved={saved}")
    print("Fire detection performance not evaluated; this only verifies the inference pipeline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
