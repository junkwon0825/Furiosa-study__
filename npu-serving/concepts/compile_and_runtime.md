# 컴파일과 런타임: 모델이 NPU에서 실행되기까지

> 개념 정리 문서입니다. 자료에서 확인되는 내용만 담았고 모든 문단에 출처를 달았습니다. 이번(2026-12-06) 재현에서 직접 본 것은 `재현 실행`으로 따로 표시했습니다.

## 왜 컴파일이 필요한가
- 모델은 연산 그래프입니다. Conv·MatMul·ReLU 같은 Operator는 추상 연산이고, Kernel은 그 연산을 특정 하드웨어에서 실제로 실행하는 구현이라 CPU·GPU·NPU마다 다릅니다. PyTorch는 고수준 의미만 알지만 NPU는 SRAM 배치, tile 분할, 어느 엔진에 보낼지, DMA 시점 같은 정보가 더 필요해서 컴파일러가 이 결정을 합니다. 과거 학습 기록 [출처: Notion NPU]
- 컴파일러가 내리는 결정: 타일 크기, DM 버퍼 배치, TRF에 둘 가중치 배치, HBM↔DM 전송 순서, 현재 타일 계산과 다음 타일 전송의 중첩, 버퍼 재사용. 같은 연산도 타일·메모리 배치·스케줄에 따라 성능이 달라집니다. 과거 학습 기록 [출처: 슬라이드 A p.15]
- 흐름(내 정리): 그래프 캡처 → IR → lowering → kernel 선택 → tiling → 메모리 배치 → 스케줄링 → 코드 생성 → NPU 실행 파일 → 런타임 → 드라이버/펌웨어 → NPU. 과거 학습 기록 [출처: Notion NPU]

## 이번에 확인한 컴파일 단계 (fxb)
- `fxb build <모델> <출력> --dry-run`은 실제 컴파일 없이 구성·bucket 계획을 출력합니다. `furiosa-ai/Qwen3-4B-FP8`로 실행하니 설정(hidden_size 2560, 36 layers, fp8 등)과 prefill/decode/append bucket 목록이 나오고 TCL kernel 169개를 8.44초에 생성한 뒤 "Dry run: skipping compilation"으로 끝났습니다. 재현 실행 2026-12-06 [로그: logs/n2_fxb_dry_run.log]
- `.fxb`는 사전 컴파일된 프로그램과 manifest 묶음이며 모델 가중치는 포함하지 않는다고 정리했습니다. 과거 학습 기록 [출처: 슬라이드 A p.20, p.22] — 이번 서빙에서도 서버는 모델 저장소에서 `.fxb` 파일과 가중치(safetensors)를 함께 내려받아 사용했습니다. 재현 실행 2026-12-06 [로그: logs/n3_serve_server.log]
- 공식 지원 목록에 없는 모델에서 관찰된 오류: `HuggingFaceTB/SmolLM2-135M-Instruct`로 dry-run을 하니 TCL kernel 생성 단계에서 `TypeError: Type mismatch for key "rope_scaling": expected dict, got NoneType`로 실패했습니다. 원인은 모델 config의 `rope_scaling`이 None이라는 점으로 보이며(로그 메시지 기준), 해결은 시도하지 않았습니다 → 미해결. 재현 실행 2026-12-06 [로그: logs/n5_unofficial_dry_run.log]

## 런타임/서빙 경로 (세 가지 이름을 구분)
- `fxb build` + `furiosa-llm serve --fxb`(Furiosa 서빙 프레임워크, OpenAI 호환 서버)가 수업에서 쓴 방식입니다. 과거 학습 기록 [출처: Notion NPU]
- 이번 재현에서는 `furiosa-llm serve furiosa-ai/Qwen3-4B-FP8`만으로 Hugging Face 저장소의 사전 빌드 산출물을 받아 서버가 떴습니다. 재현 실행 2026-12-06 [로그: logs/n3_serve_server.log]
- CUDA 커널은 NPU에서 그대로 실행되지 않으며 NPU로 구현하려면 TCL/vISA 같은 별도 경로가 필요하다고 정리했습니다. 과거 학습 기록 [출처: 슬라이드 A p.21–p.27]
