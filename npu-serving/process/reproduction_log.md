# 재현 실행 기록 — 2026-12-06 NPU에서 실제로 실행한 것

> 이 문서는 **이번 재현 실행에서 관찰된 것만** 담습니다. 과거에 내가 겪은 일은 [past_study_log.md](past_study_log.md)에 있고 두 기록을 섞지 않았습니다.
> 증빙 등급: `재현 실행 2026-12-06 [로그: logs/…]`. 실행 시각은 한국시간 2026-12-06 01:30경(로그의 UTC 표기로는 2026-12-05T16:30Z 전후)입니다.
> 코드는 AI 지원(Claude Code가 지휘, Codex가 작성)으로 만들었고, 원격 NPU 접속과 명령 실행은 비밀키 보호를 위해 Claude Code(Head)가 직접 했습니다(Codex 샌드박스가 키 파일 읽기를 거부해 원격 실행을 할 수 없었기 때문. [로그: logs/builder_codex_sandbox_block.md]). 접속 정보(주소·포트·계정·키)는 자리표시자(`<NPU_HOST>`, `<PORT>`, `<USER>`, `<KEY_PATH>`)로만 표기합니다.

## 0. 환경 (재현 실행 2026-12-06 [로그: logs/npu_env_check.md])

| 항목 | 값 |
|---|---|
| 장치 | RNGD 2장(`npu4`, `npu5`), 장치당 메모리 47.50 GiB, 펌웨어 2026.4.0 |
| SDK | furiosa-llm 2026.4.0, furiosa-kernels 2026.4.0, furiosa-tcc 2026.4.0, furiosa-smi 2026.4.0 |
| 서버 소프트웨어 | Linux 6.8, Python 3.12.3, torch 2.10.0+cpu, transformers 5.24.1 |
| 서버 자원 | CPU 24 core, 메모리 약 1 TiB(공유 Pod), 디스크 여유 약 170 GiB |
| 접속 방식 | SSH 키 접속(키는 저장소 밖에 두고 본인만 읽도록 권한 설정). 서버 포트는 `127.0.0.1`에만 바인딩하고 로컬 PC에서는 SSH 포트포워딩(터널)으로 접근 |
| 공유 환경 | 같은 Pod의 홈에 다른 사용자의 디렉터리·프로세스가 있었고 건드리지 않았음. 내 작업은 새 디렉터리 하나에서만 수행하고 끝에 삭제 |

## 1. 항목별 결과

| 항목 | 결과 | 로그 | 한 줄 요약 |
|---|---|---|---|
| N0 환경 점검 | 성공 | logs/npu_env_check.md | 장치 2장 유휴(메모리 0%), `fxb` CLI 존재 |
| N1-a `furiosa.torch` + Linear(16→8) | **재현 불가(모듈 없음)** | logs/n1_torch_compile_linear.log | `ModuleNotFoundError: No module named 'furiosa.torch'` |
| N1-b ResNet18 BatchNorm 오류 | **재현 불가(같은 이유로 실행 전 중단)** | logs/n1_torch_resnet18.log | 같은 import 오류. BatchNorm 오류까지 가지 못해 확인 못함 |
| N2 `fxb build --dry-run` | 성공 | logs/n2_fxb_dry_run.log | Qwen3-4B-FP8 구성/bucket 출력, TCL kernel 169개 생성(8.44 s), 컴파일 생략 |
| N3 Furiosa 제공 모델 서빙 | 성공 | logs/n3_serve_server.log, logs/n3_furiosa_ai_models.log | `furiosa-llm serve furiosa-ai/Qwen3-4B-FP8`가 NPU 1장에서 기동, `/v1/models`·`/v1/chat/completions` 응답 |
| N4 요청·지연 측정 | 성공(2차 시도) | logs/n4_loadtest.log, experiments/npu_serving_latency_20261206.csv | 동시성 1/2/4/8 × 16요청 모두 오류 0 |
| N5 비공식 모델 dry-run | 2건 모두 실패(관찰) | logs/n5_unofficial_dry_run.log | 하나는 HF 401(접근 제한 모델), 하나는 `rope_scaling` TypeError |
| N6 정리 | 성공 | logs/cleanup.md | 서버·터널 종료, 원격 작업 디렉터리 삭제, 장치 메모리 0 확인 |

## 2. 겪은 일과 해결 (시간순, 모두 이번 재현에서 관찰된 것)

1. **Builder(Codex)가 원격 실행을 못 함.** Codex 파일시스템 샌드박스가 비밀키 파일 읽기를 거부(`PermissionError … <KEY_PATH>`)해 원격 명령이 한 번도 전달되지 않았습니다. 원인은 샌드박스 정책이며, 비밀을 Codex에 넘기지 않는 쪽을 택해 코드는 Codex가, 원격 실행은 Head가 맡았습니다. 해결됨(우회). [로그: logs/builder_codex_sandbox_block.md]
2. **`furiosa.torch`가 없음.** 서버의 SDK(furiosa-llm 2026.4.0 계열)와 torch 2.10.0+cpu 환경에는 `furiosa.torch` 모듈이 설치되어 있지 않았습니다(`pip list`의 furiosa 패키지는 furiosa-kernels, furiosa-llm, furiosa-llm-native, furiosa-native-llm-common, furiosa-smi, furiosa-tcc). 그래서 발표자료의 `torch.compile(..., backend=furiosa.torch.backend)` 예제(Linear, ResNet18)는 이번에 **재현하지 못했습니다**. 설치 방법은 사용법 문서에 없어 추측해서 설치하지 않았고 → 미해결. [로그: logs/npu_env_check.md, n1_*.log]
3. **서버가 한 번에 뜸.** `furiosa-llm serve furiosa-ai/Qwen3-4B-FP8 --host 127.0.0.1 --port 8000 --devices npu:4`는 Hugging Face 저장소에서 `.fxb`와 가중치(총 13개 파일)를 받아 TP=8(한 장의 PE 8개)로 로드하고, 파라미터 4.1 GiB 로드와 19,206 sample 실행 프로파일링(38.5 s)을 거쳐 약 1분 44초 만에 `Application startup complete`에 도달했습니다(다운로드 포함, 시작 시각과 로그 시각 기준 근사). 컴파일을 새로 하지 않았습니다. [로그: logs/n3_serve_server_head.txt, logs/n3_serve_server.log]
4. **첫 부하 테스트가 전부 404.** 클라이언트에 `--base-url http://127.0.0.1:18000/v1`을 줬더니 클라이언트가 `/v1/chat/completions`를 다시 붙여 모든 요청이 `HTTP Error 404`가 되었습니다(성공 0/64). 원인은 내 인자 입력 실수(base URL에서 `/v1` 중복)였고, `--base-url http://127.0.0.1:18000`으로 다시 실행해 해결했습니다. 단일 `curl` 요청은 처음부터 정상이었습니다. [로그: logs/n4_loadtest_attempt1_404.log, logs/n4_loadtest.log]
5. **응답이 `<think>`로 시작.** Qwen3 계열 모델이라 기본 설정에서 응답이 `<think> …`(추론 과정)로 시작했고 `max_tokens`(96 또는 128)에서 `finish_reason=length`로 잘렸습니다. 이번 측정은 생성 토큰 수가 `max_tokens`에 맞춰 고정되는 조건이며 응답 품질 평가가 아닙니다. 해결/조치 없음(관찰). [로그: logs/n4_loadtest.log]
6. **비공식 모델 두 건 실패.** (a) `google/gemma-3-270m-it`: Hugging Face가 `401 Unauthorized`를 반환해 6회 재시도 후 실패(접근 제한 모델이라 토큰이 필요한 것으로 보이며 토큰은 설정하지 않았음 → 미해결). (b) `HuggingFaceTB/SmolLM2-135M-Instruct`: bucket 계획(74 bucket, 96 kernel)까지는 출력되었지만 TCL kernel 생성 단계에서 `TypeError: Type mismatch for key "rope_scaling": expected dict, got NoneType`로 실패(미해결, 시도한 해결 없음). [로그: logs/n5_unofficial_dry_run.log]
7. **공유 환경에서의 주의.** `fxb check`가 다른 사용자가 만든 것으로 보이는 FXB 캐시 항목을 "unreadable"로 건너뛰며 경고했습니다. 내 서버가 공유 캐시를 쓰거나 바꾸지 않도록 `HF_HOME`과 `XDG_CACHE_HOME`을 내 작업 디렉터리로 돌렸고, 서버 로그에는 `cannot use cache dir - fs access is not permitted` 경고가 남았습니다(서버 동작에는 영향 없음). [로그: logs/n2_fxb_dry_run.log, logs/n3_serve_server.log]

## 3. 측정 결과 (재현 실행 2026-12-06 [로그: logs/n4_loadtest.log, experiments/npu_serving_latency_20261206.csv])

조건: 장치 RNGD `npu:4` 1장, furiosa-llm 2026.4.0(펌웨어 2026.4.0), 모델 `furiosa-ai/Qwen3-4B-FP8`, **같은 고정 프롬프트(38자)**, `max_tokens=128`, 요청 16개/동시성, 스트리밍. 클라이언트는 집 PC에서 SSH 터널을 거쳐 접속했으므로 **터널 왕복 시간이 포함**되며, 토큰 수는 서버가 알려 준 `usage` 값입니다.

| 동시성 | 요청 | TTFT p50 (ms) | 지연 p50 (ms) | 지연 p95 (ms) | 총 출력 토큰 | 총 tokens/s | 오류 |
|---|---|---|---|---|---|---|---|
| 1 | 16 | 48.1 | 913.3 | 947.0 | 2,048 | 138.9 | 0 |
| 2 | 16 | 36.9 | 1,015.8 | 1,045.5 | 2,048 | 250.3 | 0 |
| 4 | 16 | 62.6 | 1,072.8 | 1,106.9 | 2,048 | 474.4 | 0 |
| 8 | 16 | 116.2 | 1,164.4 | 1,194.7 | 2,048 | 874.6 | 0 |

해석 시 주의:
- 같은 프롬프트를 반복했고 서버의 prefix cache가 켜져 있어 로그의 prefix cache hit rate가 8.3% → 96.8%까지 올랐습니다. 서로 다른 프롬프트에서는 TTFT가 달라질 수 있습니다. [로그: logs/n3_serve_server.log]
- 요청이 16개뿐이고 1회 실행이라 p95는 통계적으로 얕은 값이며, 반복 실행 변동은 측정하지 않았습니다.
- GPU·다른 서빙 방식과의 비교는 하지 않았습니다(측정하지 않음).
- 동시성을 올려도 요청당 지연이 913 → 1,164 ms로 완만히 늘고 총 처리량은 138.9 → 874.6 tokens/s로 늘었습니다. 이것이 이 한 번의 측정에서 관찰된 값이며, 더 큰 동시성이나 긴 프롬프트의 거동은 확인하지 않았습니다.

## 4. 이번에 확인하지 못한 것
- `torch.compile(backend=furiosa.torch.backend)` 경로(Linear, ResNet18의 BatchNorm 미지원 오류) — 모듈 부재로 실행 불가.
- 비공식(지원 목록 밖) 모델의 실제 compile·서빙 — dry-run 단계의 오류 2건만 관찰.
- 사용자가 만든 fxbX/FuryAwesome 도구의 실행 — 이번 범위에서 다루지 않음.
