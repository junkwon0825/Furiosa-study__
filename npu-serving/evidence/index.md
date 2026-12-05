# 증빙 인덱스 — 슬라이드/노트 주장 → 이번 재현에서의 근거

> "과거 학습 기록"의 주장이 이번(2026-12-06) 재현에서 확인되었는지, 아닌지를 한눈에 보는 표입니다. 두 시점을 섞지 않기 위해 열을 나눴습니다.
> 슬라이드 약칭: 슬라이드 A = `권준_Furiosa_NPU_발표자료.pptx`(저장소에는 텍스트 요약본 `slides/Furiosa_NPU_발표자료_요약.md`), 슬라이드 B = `피지컬팀_권준_그많은 NPU는 누가 다 먹었나.pptx`(저장소 미포함, 본문 텍스트로 근거 확인), 슬라이드 C = `RNGD_권준.pptx`(텍스트 요약본 `slides/RNGD_권준_발표자료_요약.md`).

| # | 과거 주장(출처) | 이번 재현 확인 | 근거(로그·코드) |
|---|---|---|---|
| 1 | `fxb build <모델> <출력>` 형식, `--dry-run`은 컴파일 없이 구성·bucket 계획만 확인 (슬라이드 A p.20) | 확인됨 | logs/n2_fxb_dry_run.log (Qwen3-4B-FP8 dry-run, TCL kernel 169개 생성 후 "skipping compilation") |
| 2 | `.fxb`에는 모델 가중치가 포함되지 않음 (슬라이드 A p.20, p.22) | 부분 확인 | logs/n3_serve_server_head.txt — 서버가 `.fxb`와 safetensors 가중치를 별도 파일로 함께 받아 로드(13개 파일 fetch). 이 로그만으로 `.fxb` 내부에 가중치가 없다고 증명하지는 못함 |
| 3 | `furiosa-llm serve furiosa-ai/Qwen3-8b-FP8` 류 명령으로 OpenAI 호환 서버를 띄움 (Notion NPU, 슬라이드 B p.14) | 확인됨(모델은 Qwen3-4B-FP8로 변경) | logs/n3_serve_server.log, logs/n4_loadtest.log |
| 4 | 2026-11-09 `furiosa-ai/Qwen3-4B-FP8` 서빙, `/v1/models`·`/v1/chat/completions` 응답 (내 학습 기록 furiosa-npu.md) | 이번에 같은 모델로 다시 확인 | logs/n3_serve_server.log, logs/n4_loadtest.log |
| 5 | 서빙 시 `ModuleNotFoundError: furiosa.llm`, `librenegade.so` 로드 실패를 겪음 (내 학습 기록) | 이번에는 발생하지 않음 | 이번 환경에서는 `furiosa-llm`이 정상 설치·실행됨(logs/npu_env_check.md). 과거 원인(환경 불일치)은 재현하지 않음 |
| 6 | `torch.compile(model, backend=furiosa.torch.backend)`로 Linear(16→8) 컴파일·추론 성공 (슬라이드 A p.18, 내 학습 기록) | **재현 불가** | logs/n1_torch_compile_linear.log — `No module named 'furiosa.torch'` |
| 7 | ResNet18에서 `aten::_native_batch_norm_legit_no_training` 등 unsupported op 오류 (내 학습 기록, Notion 행사) | **재현 불가(실행 전 중단)** | logs/n1_torch_resnet18.log — 같은 import 오류로 BatchNorm 단계까지 못 감 |
| 8 | 공식 지원 목록 밖 모델은 직접 compile해야 하는 어려움 (슬라이드 C p.2–p.8, 슬라이드 B p.2) | 일부 관찰 | logs/n5_unofficial_dry_run.log — SmolLM2-135M은 kernel 생성 단계에서 `rope_scaling` TypeError, 다른 모델은 HF 401. 실제 compile 단계는 시도하지 않음 |
| 9 | 모델 forward만이 아니라 end-to-end 서빙 지연을 봐야 한다 (Notion 행사) | 측정에 반영 | experiments/npu_serving_latency_20261206.csv — 터널 구간 포함 지연임을 명시 |
| 10 | CPU 폴백이 있어도 결과는 나오므로 "NPU에서 돌았다"를 따로 증명해야 한다 (슬라이드 B p.23) | 이번에는 확인하지 않음 | 이번 서빙은 `furiosa-smi`로 `npu4`의 메모리 점유(46.22/47.50 GiB)를 확인했으나 연산별 폴백 여부는 점검하지 않음(logs/n3_serve_server_head.txt) |
| 11 | 슬라이드 B의 모델별 속도 개선(예: 73→25 ms 등) | **이번에 재현하지 않음** | 해당 모델·도구(fxbX, FHA)를 이번에 실행하지 않았고, 슬라이드가 조건이 달라 비교하지 말라고 명시 |
| 12 | RNGD 하드웨어 구조 수치(HBM3 48GB, SRAM 256MB 등) (슬라이드 A p.7–p.9) | 일부 관찰 | `furiosa-smi`가 장치당 메모리 47.50 GiB를 표시(logs/npu_env_check.md). 나머지 구조 수치는 재확인하지 않음 |

## 이 PC(CPU/GPU) 코드 — NPU 성능이 아님
| 코드 | 확인 내용 | 로그/표 |
|---|---|---|
| code/local/01_pytorch_inference_baseline.py | ResNet18·소형 MLP CPU/GPU 추론 지연 | logs/local/01_baseline_*.log |
| code/local/02_batching_latency.py | batch 스윕 지연·처리량 | experiments/local_batching_latency.* |
| code/local/03_model_export_op_coverage.py | torch.export/ONNX 연산자 인벤토리 | logs/local/03_op_coverage*.log |
| code/local/04_simple_server_dynamic_batching.py + 05_client_loadtest.py | 동적 배칭 서버와 부하 테스트(max_wait 비교) | experiments/local_dynamic_batching.*, local_loadtest_* |
| code/local/06_llm_serving_probe.py | 로컬 Ollama TTFT/지연 | experiments/local_llm_probe.* |
