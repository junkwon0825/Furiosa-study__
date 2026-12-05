# NPU 서빙 학습·재현 기록 (Furiosa RNGD)

> **이 폴더는 학습·재현 기록입니다.** (1) 내가 과거에 만든 발표자료·Notion 메모·기존 저장소에 남은 "과거 학습 기록"과 (2) 2026-12-06에 내가 배정받은 Furiosa RNGD 서버에서 실제로 실행한 "재현 실행"을 **분리해서** 정리했습니다.
> **재현 실행의 코드는 AI 지원으로 작성되었습니다** (Claude Code가 지휘, Codex가 코드 작성, Kiro가 검토).
> 모든 문단·표 행에 증빙 등급을 붙였고, 확인하지 못한 것은 `재현 불가` / `미해결` / `미실행`으로 적었습니다. 접속 정보(주소·포트·계정·키)는 어디에도 싣지 않았고 `<NPU_HOST>` `<PORT>` `<USER>` `<KEY_PATH>` 자리표시자만 씁니다.

## 증빙 등급

| 등급 | 뜻 |
|---|---|
| `과거 학습 기록 [출처: …]` | 내가 당시 실제로 한 것. 슬라이드(쪽번호)·Notion 페이지·기존 자료가 근거 |
| `재현 실행 2026-12-06 [로그: logs/…]` | 이번에 NPU 서버에서 실제로 실행한 것. 날짜·장치·SDK 버전·모델·입력 조건을 함께 기록 |
| `이 PC 실행 검증됨` | 이 PC(Windows, RTX 3060, NPU 없음)에서 실행. **NPU 성능이 아님** |
| `코드 작성만` / `미실행` | 작성만 했거나 실행하지 않음 |

슬라이드·Notion에 없는 성능 수치는 만들지 않았습니다. 이번 재현의 수치는 실제 실행 출력만 썼고, GPU 대비 몇 배 같은 비교는 측정하지 않아 쓰지 않았습니다.

## 한눈에 보기 (타임라인)

| 시점 | 내용 | 등급 | 문서 |
|---|---|---|---|
| 과거(자료에 날짜 없는 것 포함) | NPU 구조·컴파일러 원리 학습, `fxb`·`furiosa-llm serve` 사용, Qwen3-4B-FP8 서빙(2026-11-09 기록), ResNet18 BatchNorm 문제, 모델 포팅 도구(Furiosa-Hug-Anything) 개발 여정 | 과거 학습 기록 | [process/past_study_log.md](process/past_study_log.md) |
| 2026-12-06 | RNGD 서버 환경 점검, `fxb build --dry-run`, 공식 모델 `furiosa-ai/Qwen3-4B-FP8` 서빙, 동시성 1/2/4/8 지연 측정, 비공식 모델 dry-run 실패 관찰, 정리 | 재현 실행 | [process/reproduction_log.md](process/reproduction_log.md) |
| 2026-12-06 | 같은 요청 부하 테스트 클라이언트를 만들고(`code/local/05_…`), 이 PC에서 배칭·동적 배칭 서버·op 인벤토리를 확인 | 이 PC 실행 검증됨 | [code/local](code/local), [experiments](experiments) |

## 이번 재현의 핵심 결과 (요약)

- 성공: `furiosa-llm serve furiosa-ai/Qwen3-4B-FP8`가 RNGD 1장에서 기동했고(약 1분 44초, 사전 빌드 산출물 다운로드 포함), 동시성 1/2/4/8에서 16요청씩 오류 없이 응답했습니다. 재현 실행 2026-12-06 [로그: logs/n3_serve_server.log, logs/n4_loadtest.log]
- 재현 불가: 발표자료의 `torch.compile(..., backend=furiosa.torch.backend)` 예제(Linear, ResNet18)는 서버 SDK에 `furiosa.torch` 모듈이 없어 실행하지 못했습니다. 재현 실행 2026-12-06 [로그: logs/n1_torch_compile_linear.log]
- 관찰된 오류: 비공식 모델 dry-run에서 `rope_scaling` TypeError(SmolLM2-135M)와 HF 401(접근 제한 모델). 재현 실행 2026-12-06 [로그: logs/n5_unofficial_dry_run.log]
- 측정 조건은 [process/reproduction_log.md](process/reproduction_log.md) §3 표를 보세요(고정 프롬프트, SSH 터널 경유, prefix cache 영향 가능).

## 폴더 안내

```
npu-serving/
  README.md
  process/    past_study_log.md (과거), reproduction_log.md (재현 실행)
  concepts/   compile_and_runtime.md, rngd_hardware_notes.md, serving_and_batching.md
  code/npu/   NPU 서버에서 실행한 스크립트 (AI 지원)
  code/local/ 이 PC(Windows, RTX 3060)용 학습 코드 01~06 + tests
  experiments/ 측정표(csv/md): NPU 서빙 지연, 이 PC 측정
  evidence/   index.md — 슬라이드 주장 ↔ 이번 재현 근거 매핑
  slides/     내 발표자료(pptx)
  logs/       마스킹된 실행 로그
  requirements.txt
```

## 이 PC에서 코드 실행하기 (Windows, cmd)

```bat
conda create -n npu-serving python=3.12 -y
conda activate npu-serving
pip install -r npu-serving\requirements.txt
cd npu-serving\code\local
set PYTHONUTF8=1
python 01_pytorch_inference_baseline.py --help
python -m pytest -q tests
```

이 PC 코드의 모든 측정은 **CPU/GPU 측정이며 NPU 성능이 아닙니다.** `05_client_loadtest.py`는 어떤 HTTP 엔드포인트에도 쓸 수 있게 만들었고, NPU 서버 측정에는 같은 목적의 OpenAI 스트리밍 전용 클라이언트(`code/npu/4_client_loadtest_openai.py`)를 사용했습니다. NPU 스크립트는 서버 SDK가 있는 환경에서만 의미가 있으며 이 PC에서는 실행할 수 없습니다.

## 제외·한계

- 발표 슬라이드 중 일부는 이 폴더에 넣지 않았습니다. 사유와 대상은 아래 "슬라이드"를 보세요.
- 행사 발표자 발언 기록, Furiosa 내부 문서, 팀 회의록·PoC 문서는 사용하지 않았습니다.
- 서버 모델 가중치·컴파일 산출물(`.fxb` 등)·데이터셋은 저장하지 않았고, 이번에 받은 가중치는 작업 디렉터리째 삭제했습니다.
- 반복 측정이 아닙니다(요청 16개, 1회 실행). 서로 다른 프롬프트·긴 컨텍스트·더 높은 동시성은 확인하지 않았습니다.

## 슬라이드 (`slides/`)

- 포함: `권준_Furiosa_NPU_발표자료.pptx` — 발표자 이름만 표기된 내 발표자료입니다. 발표 노트와 일부 이미지는 외부 공개 자료(제3자 사진, 공개 문서 링크)를 참고해 만든 것이니 재사용 시 확인하세요.
- 미포함: `피지컬팀_권준_그많은 NPU는 누가 다 먹었나.pptx` — 파일 크기가 10MB를 넘어 연동 도구로 내려받지 못했습니다(내용은 텍스트로 읽어 과거 학습 기록의 근거로만 사용).
- 미포함: `RNGD_권준.pptx` — 발표 노트의 화자가 다른 사람으로 적혀 있어 작성자 확인 전까지 올리지 않았고 근거로도 쓰지 않았습니다.
