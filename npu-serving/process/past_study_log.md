# 과거 학습 기록 — Furiosa NPU를 공부·사용하며 내가 한 것 (자료 기준)

> 이 문서는 **과거 학습 기록**만 담습니다. 아래 모든 내용은 내가 만든 발표자료·내 Notion 메모·내 기존 공개 저장소에 적힌 것이며, 이번(2026-12-06) 재현 실행의 결과는 섞지 않았습니다(재현은 [reproduction_log.md](reproduction_log.md)).
> 증빙 등급: `과거 학습 기록 [출처: …]`. 슬라이드 쪽번호(p.N)는 슬라이드에 인쇄된 번호입니다. 자료에 날짜가 없는 항목은 시점을 적지 않았습니다.
> 출처 약칭: **슬라이드 A** = `권준_Furiosa_NPU_발표자료.pptx`(저장소에는 텍스트 요약본 `slides/Furiosa_NPU_발표자료_요약.md`), **슬라이드 B** = `피지컬팀_권준_그많은 NPU는 누가 다 먹었나.pptx`(저장소 미포함, Drive 본문 텍스트 읽기로 근거 확인), **슬라이드 C** = `RNGD_권준.pptx`(텍스트 요약본 `slides/RNGD_권준_발표자료_요약.md`, 사용자가 직접 만든 것으로 확인됨), **Notion NPU** = 내 Notion `NPU` 페이지, **Notion 행사** = 내 Notion `파이토치 행사 정리` 페이지(내 메모 부분), **기존 repo** = 내 공개 저장소 `edge-npu-autonomous-driving` README. **내 학습 기록** = 내 개인 지식 노트(`jun-ai-knowledge`)의 Furiosa NPU 정리와 내 기존 `docs/troubleshooting.md`.

## 1. 출발점: NPU를 받았을 때

- 처음 받았을 때 제공되는 fxb 모델 파일은 손에 꼽을 정도였고 대부분 LLM이었습니다. Hugging Face의 다른 모델(이미지 생성·비전 등)도 NPU에서 써 보고 싶었습니다. 과거 학습 기록 [출처: 슬라이드 B p.2]
- 수업에서 쓴 기본 서빙 경로는 `fxb`(컴파일)와 `furiosa-llm serve`였습니다. 내 메모에는 `furiosa-llm serve furiosa-ai/Qwen3-8b-FP8`, `furiosa-llm serve furiosa-ai/gpt-oss-20b`, `furiosa-llm serve Qwen/Qwen3-8b-FP8 --fxb ./qwen3-8b-fp8.fxb` 명령이 적혀 있습니다. 과거 학습 기록 [출처: Notion NPU]
- 컴파일 관련 명령으로 `fxb build Qwen/Qwen3-8B-FP8 qwen3-8b-fp8`, `--dry-run`, `fxb add ./qwen3-8b-fp8.fxb`, `fxb cache ls`를 메모했고, 작업환경 모니터링에는 `watch -n 1 furiosa-smi status`를 썼습니다. 과거 학습 기록 [출처: Notion NPU]

- 2026-11-09 기록: `furiosa-llm`으로 `furiosa-ai/Qwen3-4B-FP8`을 서빙하고 `/v1/models`, `/v1/chat/completions` 응답을 받은 실행 로그가 있습니다(지연시간·처리량은 미기록). 같은 시기 `ModuleNotFoundError: furiosa.llm`(환경 불일치, 2026-11-09)과 엔진 초기화 실패(`librenegade.so` 로드 실패, 2026-11-10)를 겪었고 해결 여부는 노트에 적혀 있지 않습니다. 과거 학습 기록 [출처: 내 학습 기록 furiosa-npu.md, 사용자 실행 로그 기반]

## 2. 모델 → NPU: 컴파일이 왜 필요한지 정리 (개념 학습)

- 모델은 연산 그래프이고, Operator(추상 연산)와 Kernel(특정 하드웨어에서의 실제 구현)을 구분해 이해했습니다. 그래프 캡처 → IR → lowering → kernel 선택 → tiling → 메모리 배치 → 스케줄링 → 코드 생성 → NPU 실행 파일의 흐름으로 정리했습니다. 과거 학습 기록 [출처: Notion NPU]
- "AI 가속기에서 진짜 중요한 건 연산보다 메모리"라는 관점과 operator fusion(예: conv+batchnorm+relu), DMA와 연산을 겹치는 overlap 스케줄링을 정리했습니다. 과거 학습 기록 [출처: Notion NPU]
- 발표자료로도 만들었습니다: 가중치 W를 가까운 메모리에 두고 재사용하는 최적화 원리, HBM3 48GB·온칩 SRAM 256MB 등 저장 계층, 연산 흐름(Contraction Engine → Vector Engine), DM 이중 버퍼, 컴파일러가 내리는 결정(타일 크기, DM·TRF 배치, 전송 순서, 실행 중첩, 버퍼 재사용). 과거 학습 기록 [출처: 슬라이드 A p.4–p.15]
- 하드웨어 수치(칩 구성 1 Chip = 2 Cluster = 8 PE = 512 Slice = 4,096 Lane, HBM3 48GB, SRAM 256MB 등)는 발표자료에 적힌 값이고, 발표 노트는 일부 수치(예: 코드 실행 SRAM)를 "비공식 분석 수치"로 구분해 두었습니다. 과거 학습 기록 [출처: 슬라이드 A p.7–p.9]

## 3. PyTorch에서 NPU 쓰기: Eager와 torch.compile

- 발표에 정리한 사용법: `import furiosa.torch`, `torch.device("furiosa:0")`, Eager 실행, 그리고 `torch.compile(model, backend=furiosa.torch.backend)`. Eager는 연산별 디스패치, compile은 그래프를 캡처해 묶거나 재배치할 수 있다고 설명했습니다. 과거 학습 기록 [출처: 슬라이드 A p.18–p.19]
- 내 학습 기록(개인 지식 노트)에는 다음이 "사용자 실행 보고"로 남아 있습니다: ① `Linear(16 → 8)` 단일 레이어 SimpleModel이 RNGD NPU에서 추론에 성공했고 `torch.compile`로 Furiosa backend 컴파일을 경험했습니다(SDK 버전·정확한 호출 코드·지연시간은 미기록). ② ResNet18 실습에서는 unsupported operator 문제와 라이브러리 호환성(버전 충돌) 문제가 났습니다. 이 기록은 당시 독립 재현 검증을 하지 않았다고 노트에 명시되어 있습니다. 과거 학습 기록 [출처: 내 학습 기록 furiosa-npu.md, 사용자 실행 보고]
- 내 기존 문제 해결 메모에는 ResNet18의 두 증상이 `undefined symbol`(PyTorch/torchvision/Furiosa extension의 binary 호환성 확인 필요)과 `aten::_native_batch_norm_legit_no_training` 등 NPU에서 직접 지원되지 않는 ATen 연산으로 적혀 있고, 대응 후보는 BatchNorm freeze/fold, graph decomposition, 지원 연산으로 치환이었습니다. 과거 학습 기록 [출처: 내 기존 저장소 docs/troubleshooting.md]
- 같은 오류를 내 행사 메모에서는 `aten::_native_batch_norm_legit_no_training` 미지원 문제로 적었고, 대응 아이디어를 "연산 대체 / BN Folding"으로 정리했습니다. 과거 학습 기록 [출처: Notion 행사]
- 기존 공개 저장소에는 컴파일러의 실제 메시지를 포함한 74개 compile/run 결과를 모은 "연산자 호환성 DB" 문서가 있다고 적어 두었습니다. 과거 학습 기록 [출처: 기존 repo]

## 4. 컴파일러·지원 범위의 한계 정리

- `fxb build <모델> <출력>` 형식, `--dry-run`은 실제 컴파일 없이 구성·버킷 계획만 확인한다는 점, `.fxb`에는 가중치가 포함되지 않는다는 점을 정리했습니다. 과거 학습 기록 [출처: 슬라이드 A p.20, p.22]
- NPU는 CUDA 커널(PTX, cuBLAS, cuDNN 등)을 그대로 실행하지 못하고 수학적 연산을 NPU용으로 다시 구현해야 하며, FXB는 CUDA 호환 계층이 아니라고 정리했습니다. 과거 학습 기록 [출처: 슬라이드 A p.21–p.22]
- 지원하지 않는 연산을 직접 구현하는 방법으로 TCL(계산 의미를 선언)과 vISA(메모리·스케줄을 직접 제어)를 비교했습니다. 과거 학습 기록 [출처: 슬라이드 A p.24–p.27]
- PyTorch Day Korea(2026-11-21) 참석 메모에서는 "공통 API가 있어도 모든 모델이 자동으로 NPU에서 돌지는 않는다"(미지원 ATen 연산, dynamic shape, 양자화 제약, graph capture 실패, SDK 버전 호환)를 내 NPU 경험과 연결해 적었습니다. 과거 학습 기록 [출처: Notion 행사]

## 5. 서빙과 모델 포팅 여정 (Furiosa-Hug-Anything)

발표 흐름 그대로, 불편을 하나씩 고친 과정으로 정리되어 있습니다. 과거 학습 기록 [출처: 슬라이드 B p.2–p.27]

1. **AI에게 포팅을 맡겨 봄**: Codex로 이미지 생성 모델(SDXL Turbo) 포팅, Claude Code로 YOLO26 포팅(팀원 결과, 초당 1,000프레임 이상이라고 슬라이드에 기재). 하지만 FXB 형식이 아니었고, 느렸고, 시행착오로 토큰 소모가 컸다고 적었습니다. [출처: 슬라이드 B p.3–p.4]
2. **반복 작업을 도구로**: 모델·연산 확인 → 문서 조사 → TCL 작성·컴파일 → 오류 수정 → CPU↔NPU 결과 비교 → NPU 실행 확인을 매번 처음부터 하는 비효율을 줄이려고, 노하우와 검증 코드(컴파일 성공 여부, 실제 NPU 실행, CPU 폴백 여부, 정확도, 실행시간)를 담은 도구 Furiosa-Hug-Anything(FHA)를 만들었습니다. [출처: 슬라이드 B p.5–p.6]
3. **파일 형식**: 포팅 결과를 하나의 파일로 묶는 fxbex를 만들었다가, 크기(가중치 포함, 예: 1.78GB → 45MB로 감소했다고 슬라이드에 기재)와 형식 문제로 FXB처럼 가중치를 뺀 fxbX로 바꿨습니다. FXB 형식을 맞춰도 Furiosa 표준 방식으로 실행되는 것은 아니라고 명시했습니다. [출처: 슬라이드 B p.7–p.8]
4. **TCL 작성 방식**: LLM이 TCL을 쓰는 방식의 실수 여지·토큰 소모를 줄이려고 ATen 연산마다 TCL 규칙을 미리 만들고 규칙을 기계적으로 조합(region fusion)하는 방식으로 바꿨습니다. 한 묶음은 최대 8연산·입출력 16개·중간 텐서 64MiB 등 한계가 있다고 슬라이드에 적었습니다. [출처: 슬라이드 B p.9]
5. **공유·서빙**: 포팅한 모델을 공개 저장소와 웹페이지로 공유하고, `fxbx run <모델ID>`, `fxbx serve <모델ID> --port 8000`(OpenAI 호환 API, 웹 UI에서 모델 교체·LoRA 선택)을 만들었습니다. 이 단계에는 NPU 서버가 필요하다고 적었습니다. [출처: 슬라이드 B p.10–p.17]
6. **속도의 벽**: 실행은 되지만 CPU와 큰 차이를 못 느꼈습니다. 의심 원인은 연산별 별도 실행, 중간 결과의 메모리 왕복, 컴파일러가 전체 관계를 못 보는 것이었고, 여러 TCL을 하나로 묶고 메모리가 부족하면 2~3개로 나누는 방식으로 개선했습니다. 슬라이드에 적힌 개선 결과: RF-DETR Seg Nano 73→25 ms, Julia-1 245→16.5 ms(요청당), TripoSR 290→44.5 ms(장면당). **모델마다 측정 조건이 달라 서로 비교하지 않는다**고 슬라이드가 명시합니다. [출처: 슬라이드 B p.18–p.20]
7. **검증 원칙**: "결과가 맞다 ≠ NPU에서 돌았다". CPU 폴백을 막고 NPU Task trace로 확인, CPU 기준 수치 비교, Task 수만 줄고 지연이 줄지 않으면 성능 향상이라 주장하지 않기. [출처: 슬라이드 B p.23]
8. **이해로**: NPU를 쓰는 것에서 이해하는 것으로 — vISA를 이해하려고 Rust를 학습했다고 적었습니다. [출처: 슬라이드 B p.21–p.22]

## 6. 서빙 관점의 학습 (행사 메모)

- 추론 시스템은 tok/s 하나가 아니라 latency, throughput, cost, memory, concurrency를 함께 봐야 하고, 코딩 에이전트 workload에서는 TTFT, ITL, queue time, KV cache 사용량 같은 지표가 중요하다는 점을 메모했습니다. 과거 학습 기록 [출처: Notion 행사]
- "모델 forward 벤치마크와 실제 end-to-end 서빙 지연은 다르다"는 점을 내 NPU/CARLA 프로젝트의 측정 원칙으로 연결했습니다. 과거 학습 기록 [출처: Notion 행사]

## 7. 공식 지원 목록 밖 모델을 RNGD 1장에서 서빙해 본 기록 (슬라이드 C)

- 문제 설정: "비공식 지원 모델"을 개발 문서의 supported models 표에 없거나, 있어도 RNGD 1장 구성이 없는 모델로 정의했습니다. 표의 11개 모델은 대부분 8B급 이하이고 30B 내외 모델은 없으며, FP8 30B급은 가중치가 약 30GB라 RNGD 1장(48GB)에 들어가는데도 공식 1장 지원이 없다고 정리했습니다. 과거 학습 기록 [출처: 슬라이드 C p.1–p.2]
- 두 방식을 비교했습니다. 방법 1 `fxb build` + `furiosa-llm serve --fxb`(컴파일러 furiosa-tcc, 모델 목록은 SDK에 컴파일된 파일로 있어 사용자가 추가 불가), 방법 2 `furiosa-opt`(Rust 기반 `cargo-furiosa-opt`) + vLLM + RNGD용 plugin(모델 목록 `registry.rs`가 오픈소스 저장소에 있어 직접 추가 가능). 과거 학습 기록 [출처: 슬라이드 C p.4]
- 결과(발표 시점): 방법 1로 슬라이드 표기 모델 `Qwen3.8-27B-FP8`을 RNGD 1장에서 서빙했고, 방법 2로 `Muse-Glimmer-30B-FP8-block`은 compile 진행 중이라고 적었습니다. 과거 학습 기록 [출처: 슬라이드 C p.3]
- 방법 1에서 겪은 일: 기존 kernel 생성 코드가 카드 4장 기준이라 build option(1장)과 맞지 않아 첫 kernel부터 compile이 실패했고(`NUM_CHIP = 4` 고정 → 1로 수정), 수정 후에도 절반 가까운 kernel이 실패해 코드를 더 고쳤습니다. 큰 이미지 bucket은 compile이 24시간 넘게 걸려 해당 bucket을 제외했고, `furiosa-llm` 2026.4.0 서버는 GDN 층 bucket 목록이 빈 채로 넘어가 종료되어 서버를 2026.5.0b4로 올렸으며, 오류 없이 엉뚱한 답이 나오는 문제는 GDN 상태값의 BF16↔FP32 차이였고 FP32로 다시 build해 해결했다고 적었습니다. 과거 학습 기록 [출처: 슬라이드 C p.5–p.6]
- 방법 2에서 겪은 일: 선택한 모델 구현을 새로 작성해야 했고(여러 package에 걸친 코드), 기본값으로 compile하면 NPU memory 부족으로 실패해 모델 크기에 맞는 compile 설정값을 직접 추가했으며(오류가 어느 행렬인지 알려 주지 않아 찾는 데 시간 소요), 모델 전체 compile은 다른 memory 할당 실패로 아직 막혀 원인을 조사 중이라고 정리했습니다. 과거 학습 기록 [출처: 슬라이드 C p.7–p.8]
- 실습 팁: 몇 시간씩 걸리는 compile은 tmux 안에서 돌려 SSH가 끊겨도 이어서 작업했고, OpenAI 호환 API 서버라면 오픈소스 agent 앱(deepseek-harness)을 고치지 않고 붙일 수 있다고 정리했습니다. 과거 학습 기록 [출처: 슬라이드 C p.9]
- 이번 재현과의 관계: 이번(2026-12-06) 재현은 이 항목을 **재현하지 않았습니다**(큰 모델 compile은 시간·자원 범위 밖). 공식 목록 밖의 소형 모델 dry-run 실패 2건만 관찰했습니다 → [reproduction_log.md](reproduction_log.md).

## 8. 이 문서에서 쓰지 않은 자료

- 행사 발표자 발언 기록(`세션내용`), Furiosa 내부 문서, 팀 회의록은 사용하지 않았습니다.
- 슬라이드 C의 발표 노트는 이 문서에 인용하지 않았고 본문 텍스트만 사용했습니다.
