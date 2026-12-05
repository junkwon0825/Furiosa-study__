"""react_lab의 안전 장치와 결정성을 검증한다."""

from __future__ import annotations

import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from react_lab import Command, react_loop, reflexion_loop  # noqa: E402


def test_disallowed_tool_is_rejected() -> None:
    result = react_loop(
        "riemann", max_steps=2, policy=lambda _step, _observations: Command("shell", "dir")
    )
    assert result.stop_reason == "TOOL_REJECTED"
    assert "허용되지 않은 도구" in "\n".join(result.trace)


def test_max_steps_stops_loop() -> None:
    commands = [Command("get_current_date"), Command("recall_knowledge", "riemann")]
    result = react_loop(
        "riemann", max_steps=2, policy=lambda step, _observations: commands[step]
    )
    assert result.stop_reason == "MAX_STEPS"
    assert result.trace[-1] == "Observation: MAX_STEPS=2 도달"


def test_repeated_command_is_detected() -> None:
    result = react_loop(
        "riemann", max_steps=3, policy=lambda _step, _observations: Command("get_current_date")
    )
    assert result.stop_reason == "REPEATED_COMMAND"
    assert "동일 명령 반복 감지" in result.trace[-1]


def test_reflexion_max_trials_stops() -> None:
    result = reflexion_loop(
        "car", max_trials=2, max_steps=5, force_failure=True
    )
    assert result.stop_reason == "MAX_TRIALS"
    assert result.trace[-1].startswith("Observation: MAX_TRIALS=2 도달")


def test_same_input_has_deterministic_output() -> None:
    first = react_loop("riemann", max_steps=8)
    second = react_loop("riemann", max_steps=8)
    assert first == second
