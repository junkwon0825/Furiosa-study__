"""Week 1 demo scripts에서 공통으로 사용하는 실행/로그 유틸리티."""

from __future__ import annotations

import random
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Callable

import numpy as np
import torch


class Tee:
    """텍스트를 터미널과 로그 파일에 동시에 기록한다."""

    def __init__(self, *streams: object) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)  # type: ignore[attr-defined]
            stream.flush()  # type: ignore[attr-defined]
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()  # type: ignore[attr-defined]


def seed_everything(seed: int) -> None:
    """Python, NumPy, PyTorch 난수 시드를 고정한다."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_logged(script_file: str, seed: int, action: Callable[[], None]) -> int:
    """환경 정보를 포함한 실행 로그를 남기고 실제 종료 코드를 반환한다."""

    script_path = Path(script_file).resolve()
    log_dir = script_path.parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = script_path.stem
    log_path = log_dir / f"{stem}.log"
    failed_path = log_dir / f"FAILED_{stem}.txt"
    exit_code = 0

    with log_path.open("w", encoding="utf-8", newline="\n") as log_file:
        tee_out = Tee(sys.stdout, log_file)
        tee_err = Tee(sys.stderr, log_file)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            seed_everything(seed)
            print(f"python={sys.version.split()[0]}")
            print(f"torch={torch.__version__}")
            print(
                "gpu="
                + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
            )
            print(f"seed={seed}")
            try:
                action()
            except Exception:
                exit_code = 1
                traceback.print_exc()
            print(f"EXIT_CODE={exit_code}")

    if exit_code:
        failed_path.write_text(
            f"{stem} 실행 실패. 상세 traceback은 {log_path.name}을 확인하세요.\n",
            encoding="utf-8",
        )
    elif failed_path.exists():
        failed_path.unlink()
    return exit_code
