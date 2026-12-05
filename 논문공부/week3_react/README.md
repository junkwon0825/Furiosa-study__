# 3주차 — CoT / ReAct / Reflexion

> **학습용 재현 코드입니다.** 기본 백엔드는 외부 API 없이 도는 **결정적 mock 정책 + 작은 로컬 지식 사전**입니다. 이것은 **루프 구조(Thought→Action→Observation, Trial→Reflection→Memory)를 보이는 스크립트형 mock이며, LLM의 추론 성능을 측정한 것이 아닙니다.**
> 출처 태그: `[출처: 슬라이드 …p.N]`의 p.N은 슬라이드에 인쇄된 쪽번호(부록은 A, B1… 표기), `[AI 보강 — 원문 확인]`은 슬라이드에 없는 내용입니다.

## 1. 논문 정보

| 논문 | 제목 | 저자 | 연도 | 링크 |
|---|---|---|---|---|
| CoT | Chain-of-Thought Prompting Elicits Reasoning in Large Language Models | Wei, Wang, Schuurmans, Bosma 외 | 2022 | [arXiv 2201.11903](https://arxiv.org/abs/2201.11903) |
| ReAct | ReAct: Synergizing Reasoning and Acting in Language Models | Yao, Zhao, Yu, Du 외 | 2022 (ICLR 2023) | [arXiv 2210.03629](https://arxiv.org/abs/2210.03629) |
| Reflexion | Reflexion: Language Agents with Verbal Reinforcement Learning | Shinn, Cassano, Berman, Gopinath 외 | 2023 | [arXiv 2303.11366](https://arxiv.org/abs/2303.11366) |

[출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.2, A(p.24)] · 제목·저자 전체 표기: [AI 보강 — 원문 확인 (arXiv 메타데이터)]

## 2. 발표 요약 (슬라이드 기준)

- **큰 틀**: 세 논문은 서로 다른 질문에 답합니다 — CoT: 어떻게 생각할까(추론을 프롬프트에 외현화), ReAct: 어떻게 세계를 확인할까(추론을 Action·Observation에 연결), Reflexion: 실패에서 무엇을 남길까(실패 피드백을 Memory로 재사용). 모델·벤치마크가 달라 성능 수치는 서열화하지 않습니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.2]
- **프롬프트 엔지니어링**: 가중치를 바꾸지 않고 지시·예시·출력 형식만으로 추론과 행동을 유도합니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.3]
- **CoT**: Few-shot 예시에 중간 추론을 삽입하고 추론을 정답보다 먼저 쓰게 합니다(`P(z,y|x) = P(z|x)·P(y|x,z)`). 정답을 먼저 쓰는 경우는 LaMDA 137B GSM8K에서 6.1%로 기본값과 비슷했습니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.4, p.6]
- **CoT 효과의 조건**: PaLM GSM8K에서 8B는 4.9→4.1%로 효과가 없고 540B는 17.9→56.9%. '100B 이상만 가능'은 법칙이 아니라 당시 관찰이며, 기호 추론은 단순화된 toy task라 현실의 장기 계획으로 일반화하면 안 됩니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.6–p.7, B1(p.25), I(p.34)]
- **ReAct**: Thought(환경을 바꾸지 않는 언어 계획) ↔ Action(search·lookup·finish) ↔ Observation(도구 결과)을 반복하는 closed loop. 행동 공간 A에 언어 공간 L을 더한 Â = A ∪ L. Action의 실행 주체는 LLM이 아니라 Agent Runtime입니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.9–p.10, J(p.35)]
- **ReAct 결과(슬라이드)**: HotpotQA EM에서 단독 ReAct 27.4%는 CoT 29.4%보다 낮고, FEVER는 60.9% > 56.3%. ALFWorld 45→71%(프롬프트 6개 중 최고), WebShop 30.1→40%. 결합(CoT-SC↔ReAct)이 가장 좋았습니다. 모델·지표·조건이 달라 직접 비교하지 않습니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.12–p.13, A(p.24)]
- **Reflexion**: Actor · Evaluator · Self-Reflection · Episodic Memory 구성, 가중치 대신 다음 Trial의 프롬프트 메모리가 바뀝니다(`sr_t = M_sr(τ_t, r_t, mem_t)`, `mem_{t+1} = Update(mem_t, sr_t)`). 구현 시 성공 또는 시도 상한에서 종료하는 조건이 필수입니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.15, p.17]
- **Reflexion 결과·한계(슬라이드)**: HumanEval Python 80.1→91.0%, MBPP Python 80.1→77.1%(테스트 false positive). 한계는 지역 최적, 제한된 메모리(bounded memory), Test Oracle 품질. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.18–p.19, K(p.36), L(p.37)]
- **안전한 ReAct 루프(실행 계약)**: 허용 도구 화이트리스트·인자 검증·MAX_STEPS 상한·동일 명령 반복 감지·근거 없는 최종 답 보류. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx D(p.28)]

## 3. 발표 실습 예시 (코드가 재현하는 대상)

1. **리만 가설 ReAct Agent**: 질문은 '리만 가설의 최신 연구 진행 상황'. 슬라이드 트레이스는 `get_current_date`(2026-11-25) → `recall_knowledge` → `check_freshness`(1151일 경과 → 최신성 부적합) → `web_search` → `Finish`입니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.21–p.22]
2. **자동차 '딸깍' 예시**: CoT(풀이 예시를 빌려 오는 형식) → ReAct(`Check[배터리 전압]`=11.9V, `Check[배터리 단자]`=흰 부식, `Finish`) → Reflexion(Trial 1 '배터리 방전' 실패 → 반성 '충전 후 전압·전조등을 보고 정상이면 스타터 점검' → Trial 2에서 충전 후 12.6V 확인 후 스타터 점검). [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.5, p.11, p.16]

## 4. 실습 코드 설명

| 파일 | 내용 | 근거 |
|---|---|---|
| `code/react_lab.py` | 같은 질문(`--question riemann|car`)에 Standard / CoT / ReAct / Reflexion(`--method`)을 결정적 mock 정책으로 실행하고 Thought·Action·Observation·Reflection 트레이스를 `logs\trace_<질문>_<방법>.txt`로 저장 | 각 방법의 구조 [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.4, p.10, p.15, p.17] |
| ReAct 루프 | 허용 도구 화이트리스트, 도구별 인자 검증, `--max-steps` 상한, 동일 명령 반복 감지. 도구: `get_current_date`·`recall_knowledge`·`check_freshness`·`web_search`·`Finish`(riemann), `check_vehicle`·`Finish`(car) | 실행 계약 [출처: 슬라이드 팀피지컬_권준_React_261125.pptx D(p.28), p.22] |
| Reflexion 루프 | Actor / Evaluator / Self-Reflection / 길이 제한 Episodic Memory(최대 3개), 성공 또는 `--max-trials`에서 종료 | [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.15, p.17] |
| `--backend ollama` | 로컬 Ollama(`localhost:11434`)가 실행 중이고 모델이 있을 때만 같은 질문을 1회 보내고 응답 원문을 `logs\ollama_riemann_raw.txt`에 저장(품질 평가 없음). 없으면 `Not run`으로 기록 | — (선택 백엔드, 구현 설계) |
| `code/tests/test_react_lab.py` | pytest 5개: 허용 외 도구 거부, MAX_STEPS 종료, 반복 감지, Reflexion MAX_TRIALS 종료, 결정적 출력 | [출처: 슬라이드 팀피지컬_권준_React_261125.pptx D(p.28), E(p.29)] |

**mock의 성격**: 정책(어떤 도구를 부를지, 평가기의 성공/실패 판정)이 코드에 미리 스크립트되어 있어 루프 구조만 보여 줍니다. LLM의 추론·검색 성능을 측정한 것이 아닙니다. 지식 사전에는 "리만 가설은 1859년 Riemann이 제안한 미해결 추측(제타함수 비자명 영점의 실수부가 모두 1/2), 밀레니엄 문제 중 하나"만 들어 있고, `web_search`는 고정 문자열을 돌려주는 **오프라인 스텁**이라 2026년 최신 연구 내용을 담지 않습니다. [AI 보강 — 원문 확인: 일반 수학 사실, 슬라이드의 실제 웹 검색 결과는 재현하지 않음]
슬라이드 값(날짜 2026-11-25, 1151일 경과, 11.9V, 흰 부식, 12.6V)은 시나리오 값으로 그대로 사용했습니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.11, p.16, p.22]

## 5. 실행 방법 (Windows, cmd)

```bat
:: 저장소 루트에서
conda create -n paper-study python=3.12 -y
conda activate paper-study
pip install -r 논문공부\requirements.txt

cd 논문공부\week3_react\code
set PYTHONUTF8=1
python react_lab.py --question riemann --method all > ..\logs\react_lab_riemann_all.log 2>&1
python react_lab.py --question car --method all > ..\logs\react_lab_car_all.log 2>&1
python -m pytest -q tests > ..\logs\test_react_lab.log 2>&1

:: 선택: 로컬 Ollama 백엔드 (ollama list 에 모델이 있을 때)
python react_lab.py --question riemann --method all --backend ollama > ..\logs\react_lab_ollama.log 2>&1
```

각 스크립트는 `--help`를 지원합니다. [출처: Reviewer 재현 — 새 venv에서 `--help` 실행 확인] (저장소의 로그는 위 명령의 출력 뒤에 `EXIT_CODE=`를 덧붙인 것입니다.)

## 6. 실행 결과 (logs 기준)

환경: Python 3.12, seed 42, `--today 2026-11-25`(기본값). [출처: logs\react_lab_riemann_all.log]

- **리만 가설 ReAct 트레이스**: `get_current_date`=2026-11-25 → `recall_knowledge`(지식 기준일 2023-10-01) → `check_freshness`=「1151일 경과 → 최신성 부적합(stale)」 → `web_search`=`[mock-offline] 최신 기사 검색 결과 없음(스텁)` → `Finish`(1859년 제안된 미해결 추측이라는 사실만 답하고 최신 진전을 단정하지 않음). 슬라이드와 같은 도구 순서입니다. [출처: logs\trace_riemann_react.txt, 슬라이드 팀피지컬_권준_React_261125.pptx p.22]
- **리만 가설 Reflexion**: Trial 1은 최신성 확인 없이 답해 평가기가 「최신성 근거 없음; success=False」, 반성 메모리 저장 후 Trial 2에서 ReAct 루프(날짜·최신성 확인)를 거쳐 success=True. [출처: logs\trace_riemann_reflexion.txt]
- **자동차 ReAct**: `check_vehicle[battery_voltage]`=11.9V, `[battery_terminal]`=흰 부식 → `Finish[배터리 방전 및 단자 부식. 단자 청소 후 점프 시동]`. [출처: logs\trace_car_react.txt, 슬라이드 팀피지컬_권준_React_261125.pptx p.11]
- **자동차 Reflexion**: Trial 1 "배터리 방전" → 충전 후에도 딸깍 → 평가 실패 → 반성 "충전 후 전압과 전조등을 보고 정상이면 스타터를 점검한다" → Trial 2에서 충전 후 12.6V, 전조등 정상 확인 후 "스타터 모터 점검", StopReason=SUCCESS. [출처: logs\trace_car_reflexion.txt, 슬라이드 팀피지컬_권준_React_261125.pptx p.16]
- **pytest**: 5 passed. [출처: logs\test_react_lab.log]
- **Ollama 백엔드**: 로컬 모델 `qwen2.5:7b`로 실행되어 응답 원문이 `logs\ollama_riemann_raw.txt`에 저장되었습니다. 그 응답은 "RIEMANN은 주로 인공지능의 감성 분석 기능을 중심으로 한 연구 프레임워크로 알려져 있습니다"로 시작해 지식 사전의 사실(1859년 제안된 미해결 추측)과 일치하지 않았습니다. 단일 응답 1회이며 모델 품질에 대한 평가가 아니라 기록입니다. [출처: logs\react_lab_ollama.log, logs\ollama_riemann_raw.txt]

## 7. 한계 / 미검증

- 모든 mock 결과는 스크립트된 정책의 출력이므로 CoT/ReAct/Reflexion의 우열이나 LLM 성능을 주장할 수 없습니다. [출처: logs\react_lab_riemann_all.log]
- 슬라이드의 `web_search` 실제 결과(최신 기사 검색)는 재현하지 않았고, 리만 가설의 2026년 진전 여부는 이 코드로 확인되지 않았습니다 → `Not verified`. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx p.22]
- 논문 벤치마크 수치(GSM8K, HotpotQA, ALFWorld 등)는 슬라이드가 인용한 원논문 값이며 여기서 재현하지 않았습니다. [출처: 슬라이드 팀피지컬_권준_React_261125.pptx A(p.24)]
- Ollama 실행은 해당 로컬 환경(`qwen2.5:7b`)에서의 1회 기록이며 다른 환경에서는 `Not run`일 수 있습니다. [출처: logs\react_lab_ollama.log]

## 8. 출처

- 발표 슬라이드: 팀피지컬_권준_React_261125.pptx (본인 최종 발표자료; 원본·슬라이드 이미지는 저장소에 올리지 않음. 첫 페이지에 발표자 목록 포함)
- arXiv: 2201.11903, 2210.03629, 2303.11366 (링크 접속 확인, HTTP 200)
- 실행 결과: `logs\` 아래 로그·트레이스 파일
