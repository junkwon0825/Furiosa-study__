"""CoT, ReAct, Reflexion의 제어 루프를 결정적 mock으로 비교하는 학습용 스크립트.

이 프로그램은 LLM 성능 평가가 아니라 루프의 구조를 관찰하기 위한 예제다.
외부 검색은 수행하지 않으며, Ollama는 사용자가 명시한 경우에만 로컬 서버를 확인한다.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Sequence
from urllib import error, request


DISCLAIMER = "루프 구조를 보이는 스크립트형 mock이며 LLM 추론 성능이 아님"
DEFAULT_TODAY = date(2026, 11, 25)
KNOWLEDGE_DATE = DEFAULT_TODAY - timedelta(days=1151)
MAX_MEMORY_ITEMS = 3
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"

KNOWLEDGE = {
    "riemann": (
        "리만 가설은 1859년 베른하르트 리만이 제안한 미해결 추측으로, "
        "리만 제타함수의 모든 비자명 영점의 실수부가 1/2이라는 명제다. "
        "클레이 수학연구소의 밀레니엄 문제 중 하나다."
    )
}

CAR_SCENARIO = {
    "battery_voltage": "11.9V",
    "battery_terminal": "흰 부식",
    "after_charge_voltage": "12.6V",
    "headlights_after_charge": "정상",
    "symptom": "딸깍",
}

TOOL_WHITELIST = {
    "get_current_date",
    "recall_knowledge",
    "check_freshness",
    "web_search",
    "check_vehicle",
    "Finish",
}


class ToolValidationError(ValueError):
    """허용되지 않았거나 잘못된 도구 호출을 나타낸다."""


@dataclass(frozen=True)
class Command:
    """ReAct 정책이 선택한 하나의 도구 명령."""

    tool: str
    argument: str = ""

    def render(self) -> str:
        return f"{self.tool}[{self.argument}]"


@dataclass(frozen=True)
class LoopResult:
    """루프 결과와 종료 원인을 담는다."""

    answer: str
    stop_reason: str
    trace: tuple[str, ...]


Policy = Callable[[int, Sequence[str]], Command]


def environment_lines(seed: int) -> list[str]:
    """재현 로그에 필요한 실행 환경 정보를 반환한다."""

    torch_version = "not-installed"
    gpu_name = "unavailable"
    try:
        import torch

        torch_version = torch.__version__
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError) as exc:
        gpu_name = f"unavailable ({type(exc).__name__})"
    return [
        f"python={platform.python_version()}",
        f"torch={torch_version}",
        f"gpu={gpu_name}",
        f"seed={seed}",
    ]


def parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("날짜는 YYYY-MM-DD 형식이어야 합니다.") from exc


def validate_command(command: Command) -> None:
    """도구 화이트리스트와 도구별 인자를 엄격하게 검사한다."""

    if command.tool not in TOOL_WHITELIST:
        raise ToolValidationError(f"허용되지 않은 도구: {command.tool}")

    no_argument = {"get_current_date"}
    if command.tool in no_argument and command.argument:
        raise ToolValidationError(f"{command.tool}에는 인자를 전달할 수 없습니다.")
    if command.tool == "recall_knowledge" and command.argument != "riemann":
        raise ToolValidationError("recall_knowledge 인자는 riemann만 허용됩니다.")
    if command.tool == "check_freshness":
        try:
            date.fromisoformat(command.argument)
        except ValueError as exc:
            raise ToolValidationError("check_freshness 인자는 ISO 날짜여야 합니다.") from exc
    if command.tool == "web_search" and command.argument != "riemann latest progress":
        raise ToolValidationError("web_search에는 고정 학습 질의만 허용됩니다.")
    if command.tool == "check_vehicle" and command.argument not in CAR_SCENARIO:
        raise ToolValidationError(f"알 수 없는 차량 점검 항목: {command.argument}")
    if command.tool == "Finish" and (not command.argument or len(command.argument) > 500):
        raise ToolValidationError("Finish에는 1~500자의 답변이 필요합니다.")


def execute_tool(command: Command, today: date) -> str:
    """검증된 로컬 도구를 실행한다. 네트워크는 사용하지 않는다."""

    validate_command(command)
    if command.tool == "get_current_date":
        return today.isoformat()
    if command.tool == "recall_knowledge":
        return f"기준일 {KNOWLEDGE_DATE.isoformat()}: {KNOWLEDGE['riemann']}"
    if command.tool == "check_freshness":
        knowledge_date = date.fromisoformat(command.argument)
        elapsed = (today - knowledge_date).days
        verdict = "부적합(stale)" if elapsed > 365 else "적합"
        return f"{elapsed}일 경과 → 최신성 {verdict}"
    if command.tool == "web_search":
        return "[mock-offline] 최신 기사 검색 결과 없음(스텁)"
    if command.tool == "check_vehicle":
        return CAR_SCENARIO[command.argument]
    return command.argument


def riemann_policy(step: int, _: Sequence[str]) -> Command:
    commands = (
        Command("get_current_date"),
        Command("recall_knowledge", "riemann"),
        Command("check_freshness", KNOWLEDGE_DATE.isoformat()),
        Command("web_search", "riemann latest progress"),
        Command(
            "Finish",
            KNOWLEDGE["riemann"]
            + " 최신 연구 진행은 오프라인 스텁으로 확인할 수 없어 단정하지 않는다.",
        ),
    )
    return commands[min(step, len(commands) - 1)]


def car_policy(step: int, _: Sequence[str]) -> Command:
    commands = (
        Command("check_vehicle", "battery_voltage"),
        Command("check_vehicle", "battery_terminal"),
        Command("Finish", "배터리 방전 및 단자 부식. 단자 청소 후 점프 시동"),
    )
    return commands[min(step, len(commands) - 1)]


def react_loop(
    question: str,
    *,
    max_steps: int,
    today: date = DEFAULT_TODAY,
    policy: Policy | None = None,
) -> LoopResult:
    """도구 검증, 반복 감지, 스텝 상한을 적용한 결정적 ReAct 루프."""

    if max_steps < 1:
        raise ValueError("max_steps는 1 이상이어야 합니다.")
    selected_policy = policy or (riemann_policy if question == "riemann" else car_policy)
    observations: list[str] = []
    seen: set[Command] = set()
    trace: list[str] = []

    for step in range(max_steps):
        trace.append(f"Thought: step {step + 1}에서 다음 근거를 확인한다.")
        command = selected_policy(step, tuple(observations))
        trace.append(f"Action: {command.render()}")
        try:
            validate_command(command)
        except ToolValidationError as exc:
            trace.append(f"Observation: 도구 거부 - {exc}")
            return LoopResult("", "TOOL_REJECTED", tuple(trace))
        if command in seen:
            trace.append(f"Observation: 동일 명령 반복 감지 - {command.render()}")
            return LoopResult("", "REPEATED_COMMAND", tuple(trace))
        seen.add(command)
        observation = execute_tool(command, today)
        trace.append(f"Observation: {observation}")
        observations.append(observation)
        if command.tool == "Finish":
            return LoopResult(observation, "FINISHED", tuple(trace))

    trace.append(f"Observation: MAX_STEPS={max_steps} 도달")
    return LoopResult("", "MAX_STEPS", tuple(trace))


def standard_answer(question: str) -> LoopResult:
    if question == "riemann":
        answer = KNOWLEDGE["riemann"] + " 최신 진행 상황은 현재 제공된 근거만으로 확인할 수 없다."
    else:
        answer = "딸깍 소리는 배터리나 시동 계통 문제일 수 있으므로 점검이 필요하다."
    return LoopResult(answer, "FINISHED", (f"Observation: {answer}",))


def cot_answer(question: str) -> LoopResult:
    if question == "riemann":
        lines = (
            "Thought: 알려진 정의와 최신 연구 주장을 구분한다.",
            "Observation: 최신 자료를 확인할 외부 근거가 없다.",
            f"Observation: {KNOWLEDGE['riemann']} 최신 진행은 단정하지 않는다.",
        )
    else:
        lines = (
            "Thought: 가정 - 딸깍 소리와 낮은 전압은 시동 전류 부족 가능성을 높인다.",
            "Observation: 실제 측정 전에는 확정 진단이 아니다.",
            "Observation: 배터리 전압과 단자를 먼저 점검한다.",
        )
    return LoopResult(lines[-1].removeprefix("Observation: "), "FINISHED", lines)


def reflexion_loop(
    question: str,
    *,
    max_trials: int,
    max_steps: int,
    today: date = DEFAULT_TODAY,
    force_failure: bool = False,
) -> LoopResult:
    """Actor/Evaluator/Reflection/제한된 메모리를 갖는 결정적 Reflexion 루프."""

    if max_trials < 1:
        raise ValueError("max_trials는 1 이상이어야 합니다.")
    memory: list[str] = []
    trace: list[str] = []

    for trial in range(1, max_trials + 1):
        trace.append(f"Thought: Trial {trial} Actor, Memory={memory}")
        if question == "riemann" and trial == 1:
            answer = KNOWLEDGE["riemann"]
            success = False
            evaluation = "최신성 근거 없음"
            reflection = "날짜와 지식 기준일의 차이를 확인하고 오프라인 검색 한계를 밝혀야 한다."
        elif question == "car" and trial == 1:
            answer = "배터리 방전"
            success = False
            evaluation = "충전 후에도 딸깍 소리가 나므로 진단 실패"
            reflection = "충전 후 전압과 전조등을 보고 정상이면 스타터를 점검한다."
        elif question == "riemann":
            loop = react_loop(question, max_steps=max_steps, today=today)
            trace.extend(loop.trace)
            answer = loop.answer
            success = loop.stop_reason == "FINISHED"
            evaluation = "최신성 확인 절차와 검색 한계를 포함함" if success else loop.stop_reason
            reflection = "추가 반성 없음" if success else "허용된 단계 안에 Finish해야 한다."
        else:
            trace.extend(
                (
                    "Action: check_vehicle[after_charge_voltage]",
                    f"Observation: {CAR_SCENARIO['after_charge_voltage']}",
                    "Action: check_vehicle[headlights_after_charge]",
                    f"Observation: {CAR_SCENARIO['headlights_after_charge']}",
                )
            )
            answer = "충전 후 전압과 전조등이 정상이므로 스타터 모터 점검"
            success = True
            evaluation = "시나리오의 후속 측정값을 반영함"
            reflection = "추가 반성 없음"

        if force_failure:
            success = False
            evaluation = "테스트용 강제 실패"
            reflection = "다음 trial에서 전략을 수정한다."
        trace.append(f"Observation: Actor answer={answer}")
        trace.append(f"Observation: Evaluator={evaluation}; success={success}")
        trace.append(f"Reflection: {reflection}")
        memory.append(reflection)
        memory[:] = memory[-MAX_MEMORY_ITEMS:]
        if success:
            return LoopResult(answer, "SUCCESS", tuple(trace))

    trace.append(f"Observation: MAX_TRIALS={max_trials} 도달; memory={memory}")
    return LoopResult("", "MAX_TRIALS", tuple(trace))


def save_trace(question: str, method: str, trace: Sequence[str]) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"trace_{question}_{method}.txt"
    path.write_text("\n".join(trace) + "\n", encoding="utf-8")
    return path


def check_ollama(timeout: float = 5.0) -> tuple[str | None, str]:
    """로컬 Ollama CLI와 모델을 확인한다."""

    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError:
        return None, "ollama 명령을 찾을 수 없음"
    except subprocess.TimeoutExpired:
        return None, "ollama list 시간 초과"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return None, f"ollama list 실패: {detail[0] if detail else '상세 없음'}"
    rows = [line.split() for line in result.stdout.splitlines()[1:] if line.strip()]
    if not rows or not rows[0]:
        return None, "설치된 Ollama 모델 없음"
    return rows[0][0], ""


def run_ollama(model: str, question: str, timeout: float = 30.0) -> str:
    prompt = (
        f"질문 유형: {question}. CoT/ReAct/Reflexion 학습 실습에 대한 짧은 답을 작성하라. "
        "확인하지 못한 최신 사실은 만들지 마라."
    )
    payload = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False}
    ).encode("utf-8")
    req = request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return str(data["message"]["content"])


def run_mock(args: argparse.Namespace) -> int:
    methods = ["standard", "cot", "react", "reflexion"] if args.method == "all" else [args.method]
    for method in methods:
        if method == "standard":
            result = standard_answer(args.question)
        elif method == "cot":
            result = cot_answer(args.question)
        elif method == "react":
            result = react_loop(args.question, max_steps=args.max_steps, today=args.today)
        else:
            result = reflexion_loop(
                args.question,
                max_trials=args.max_trials,
                max_steps=args.max_steps,
                today=args.today,
            )
        trace_path = save_trace(args.question, method, result.trace)
        print(f"\n[{args.question}/{method}]")
        for line in result.trace:
            print(line)
        print(f"StopReason: {result.stop_reason}")
        print(f"Answer: {result.answer}")
        print(f"Trace: {trace_path}")
    return 0


def run_ollama_backend(args: argparse.Namespace) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    not_run_path = LOG_DIR / "ollama_NOT_RUN.txt"
    model, reason = check_ollama()
    if model is None:
        not_run_path.write_text(f"Not run: {reason}\n", encoding="utf-8")
        print(f"Not run: {reason}")
        return 0
    try:
        raw_response = run_ollama(model, args.question)
    except (error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
        reason = f"로컬 Ollama API 실패: {type(exc).__name__}: {exc}"
        not_run_path.write_text(f"Not run: {reason}\n", encoding="utf-8")
        print(f"Not run: {reason}")
        return 0
    output_path = LOG_DIR / f"ollama_{args.question}_raw.txt"
    output_path.write_text(f"model={model}\nresponse_raw:\n{raw_response}\n", encoding="utf-8")
    print(f"model={model}")
    print(raw_response)
    print(f"Raw response: {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", choices=("riemann", "car"), default="riemann")
    parser.add_argument(
        "--method", choices=("standard", "cot", "react", "reflexion", "all"), default="all"
    )
    parser.add_argument("--backend", choices=("mock", "ollama"), default="mock")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-trials", type=int, default=3)
    parser.add_argument("--today", type=parse_iso_date, default=DEFAULT_TODAY)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_steps < 1 or args.max_trials < 1:
        print("error: --max-steps와 --max-trials는 1 이상이어야 합니다.", file=sys.stderr)
        return 2
    random.seed(args.seed)
    print(DISCLAIMER)
    for line in environment_lines(args.seed):
        print(line)
    print(f"today={args.today.isoformat()}")
    if args.backend == "ollama":
        return run_ollama_backend(args)
    return run_mock(args)


if __name__ == "__main__":
    raise SystemExit(main())
