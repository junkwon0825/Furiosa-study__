"""List matching local image/video paths without opening or copying their contents."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

import torch


DEFAULT_ROOTS = [Path.home() / name for name in ("Desktop", "Documents", "Downloads", "work")]
# 이 학습 실행의 작업 폴더/캐시는 검색에서 제외 (환경변수로 변경 가능)
EXCLUDED = Path(os.environ.get("PAPER_STUDY_EXCLUDE", Path.home() / "work" / "paper-study-run")).resolve()
KEYWORDS = ("fire", "factory", "화재", "공장", "unity")
MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "logs" / "local_captures.txt"


def report_environment(seed: int) -> None:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"gpu={gpu}")
    print(f"seed={seed}")


def is_excluded(path: Path) -> bool:
    try:
        path.resolve().relative_to(EXCLUDED)
        return True
    except (ValueError, OSError):
        return False


def find_paths(roots: list[Path], max_depth: int, limit: int) -> tuple[list[Path], list[str]]:
    """Inspect directory entries only; never open media file contents."""
    matches: list[Path] = []
    warnings: list[str] = []

    def walk(directory: Path, depth: int) -> None:
        if len(matches) >= limit or depth > max_depth or is_excluded(directory):
            return
        try:
            with os.scandir(directory) as entries:
                ordered = sorted(entries, key=lambda entry: entry.name.lower())
        except (OSError, PermissionError) as exc:
            warnings.append(f"SKIP {directory}: {exc}")
            return
        for entry in ordered:
            if len(matches) >= limit:
                return
            path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    walk(path, depth + 1)
                elif entry.is_file(follow_symlinks=False):
                    lower_name = entry.name.lower()
                    if path.suffix.lower() in MEDIA_SUFFIXES and any(keyword in lower_name for keyword in KEYWORDS):
                        matches.append(path)
            except OSError as exc:
                warnings.append(f"SKIP {path}: {exc}")

    for root in roots:
        if root.exists():
            walk(root, 0)
        else:
            warnings.append(f"MISSING_ROOT {root}")
    return matches, warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="fixed seed (search itself is deterministic)")
    parser.add_argument("--max-depth", type=int, default=4, help="maximum directory depth below each root")
    parser.add_argument("--limit", type=int, default=50, help="maximum number of matching paths")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="path list output file")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report_environment(args.seed)
    if args.max_depth < 0 or not 1 <= args.limit <= 50:
        raise SystemExit("--max-depth must be nonnegative and --limit must be between 1 and 50")
    matches, warnings = find_paths(DEFAULT_ROOTS, args.max_depth, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # 홈 디렉터리 절대경로가 로그에 남지 않도록 '~'로 마스킹
    home = str(Path.home())
    lines = [str(path).replace(home, "~") for path in matches]
    args.output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    for warning in warnings:
        print(warning.replace(home, "~"))
    for line in lines:
        print(line)
    print(f"matches={len(matches)}")
    print(f"output={args.output}")
    print("Media contents were not opened or copied.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
