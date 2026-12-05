# RNGD_권준 — 텍스트 요약본 (RNGD 1장으로 비공식 지원 모델 서빙하기)

> 슬라이드 본문 텍스트만 옮긴 요약입니다(발표 노트·이미지 제외). 사용자가 직접 만든 발표자료임을 확인받아 근거로 사용합니다.

## 슬라이드 1
- Furiosa RNGD
- RNGD 1장으로 / 비공식 지원 모델 서빙하기
- 직접 compile해 RNGD 1장에서 서빙하는 두 가지 방법
- 권준
- 비공식 지원 모델 = docs의 supported models에 없거나, 있어도 RNGD 1장 구성이 없는 모델

## 슬라이드 2
- 문제
- 공식 지원 모델이 적어, 비공식 지원 모델은 직접 compile해야 한다
- ‹#›
- 현황
- 지원 목록에 큰 모델이 없다: 11개 대부분 8B급 이하, 30B 내외 모델은 없음 / RNGD 1장(48GB)에 들어가는데도 1장에서는 공식 지원하지 않음: 8비트(FP8) 양자화 30B 내외 모델은 가중치 약 30GB
- | 개발 문서 supported models (stable)
- 30B 내외 모델은 목록에 없음
- | Furiosa forum: Qwen3.8-27B-FP8 1장 build 질문
- 답변: 카드 2장으로 서빙 권장

## 슬라이드 3
- 결과
- Qwen3.8은 RNGD 1장에서 서빙, Muse-Glimmer는 compile 진행 중
- ‹#›
- 화면: RNGD 서버가 Qwen3.8을 서빙하고, 내 컴퓨터의 deepseek-harness 앱이 그 서버에 질문을 보낸다
- 방법 1 · fxb + furiosa-llm
- Qwen3.8-27B-FP8
- 서빙 완료
- 방법 2 · furiosa-opt + vLLM
- Muse-Glimmer-30B-FP8-block
- compile 진행 중
- compile 진행 중 · 이미지 추가 예정

## 슬라이드 4
- 두 방식 비교
- 모델 목록에 새 모델을 직접 추가할 수 있는 것은 furiosa-opt 방식뿐이다
- ‹#›
- fxb 방식 · 수업에서 사용
- fxb build / compile (furiosa-tcc)
- .fxb 파일
- furiosa-llm serve --fxb / Furiosa 서빙 프레임워크
- :8000 OpenAI API / OpenAI 호환 서버
- furiosa-opt 방식 · open source
- uv pip install plugin / = compile (cargo-furiosa-opt)
- .so 파일 / Python package 안에 들어감
- vllm serve / 요청은 vLLM, 계산은 RNGD
- :8000 OpenAI API / OpenAI 호환 서버
- 항목
- fxb 방식
- furiosa-opt 방식
- compiler
- furiosa-tcc (furiosa-llm과 함께 설치)
- cargo-furiosa-opt (Rust 도구로 직접 설치)
- 서빙 프레임워크
- furiosa-llm (Furiosa)
- vLLM (open source) + RNGD용 plugin
- 모델 목록
- SDK 안에 compile된 file로 있음 (추가 불가)
- furiosa-opt-models의 registry.rs → 직접 추가 가능

## 슬라이드 5
- 방법 1 · fxb + furiosa-llm  ·  Qwen3.8-27B-FP8
- 이미 있던 4장용 kernel 코드를 1장용으로 수정해야 했다
- ‹#›
- 필요 조건
- 모델 목록에 등록되어 있어야 함 (사용자가 추가 불가) → Qwen3.8은 등록됨 / kernel 생성 코드 필요 → furiosa/kernels/qwen3_5/가 이미 있음 (같은 구조의 Qwen3.6-27B용) / 기존 code가 4장 기준이라 1장에 맞게 수정
- fxb build
- kernel 생성 code / furiosa/kernels/qwen3_5/*.py / (Python으로 쓴 TCL)
- kernel 소스 *.tc / 원본 기준 225개 / (TCL text)
- furiosa-tcc / (NPU compiler)
- EDF / (kernel마다 1개)
- .fxb 파일
- furiosa-llm serve
- 가중치
- 굵은 초록 테두리: / 파일 추가/수정이 필요한 곳
- 실행
- 용어
- kernel = 모델의 계산을 NPU에서 한 번에 실행할 크기로 나눈 조각 / kernel 생성 코드 = 이 조각을 만드는 Python 코드

## 슬라이드 6
- 방법 1 · fxb + furiosa-llm  ·  자체 빌드/서브 시 겪을 수 있는 문제
- 4장 기준 kernel 코드라 1장 compile 실패
- ‹#›
- 문제
- 원인
- 해결
- fxb build
- 전 kernel compile 실패 / 첫 kernel부터 실패
- NUM_CHIP = 4 고정 / build option은 1장, kernel은 4장 기대
- NUM_CHIP = 1 / 절반 가까운 kernel 여전히 실패 → 코드 추가 수정
- fxb build
- 큰 이미지 kernel 24시간+
- 1장이 이미지 전체 처리
- 해당 bucket 제외
- furiosa-llm serve
- 2026.4.0 server 종료
- 2026.4.0 server가 GDN 층bucket 목록을 빈 채로 넘김
- server는 2026.5.0b4
- furiosa-llm serve
- 오류 없이 엉뚱한 답
- GDN 상태값 BF16 ↔ FP32
- FP32로 재build
- 그 외 6개 생략, 전체는 문제 지도 참고

## 슬라이드 7
- 방법 2 · furiosa-opt + furiosa-opt-models + vLLM  ·  Muse-Glimmer-30B-FP8-block
- registry는 직접 등록할 수 있지만, 모델 구현은 새로 작성해야 했다
- ‹#›
- 핵심
- fxb 방식은 모델 목록에 있는 모델만 build 가능 → Muse-Glimmer는 목록에 없음 / registry가 open source 저장소 안에 있어 직접 등록 가능 / model 구현 코드 필요 → 쓸 수 있는 구현 없음, 여러 package에 걸쳐 새 코드 작성 필요
- uv pip install (= build)
- 모델 목록 registry.rs / (furiosa-opt-engine) / 직접 추가 가능
- 새 모델 code 추가 · 수정 / 여러 package에 걸침 / furiosa-opt-models, -engine, / -python, -vllm
- cargo-furiosa-opt / (NPU compiler)
- .so 파일
- .so → Python package
- vllm serve / + furiosa-opt-vllm plugin
- 가중치
- 굵은 초록 테두리: / 파일 추가/수정이 필요한 곳
- 모델 이름 → 구현

## 슬라이드 8
- 방법 2 · furiosa-opt + furiosa-opt-models + vLLM  ·  자체 빌드/서브 시 겪을 수 있는 문제
- 새 모델은 compile 설정값을 직접 넣어야 했고, 전체 compile은 진행 중
- ‹#›
- 문제
- 원인
- 해결
- compile
- NPU memory 부족으로 compile 실패 / 기본값으로 compile하면 실패
- 새 모델 크기에 맞는compile 설정값이 없음
- Muse 크기에 맞는 값 직접 추가 / 오류가 어느 행렬인지 알려 주지 않아 넣을 위치 찾기에 시간 소요
- compile (모델 전체)
- 다른 memory 할당 실패 / 모델 일부는 compile됨
- 조사 중
- 진행 중
- 이 밖에도 compile 단계에서 여러 문제를 더 겪음

## 슬라이드 9
- 실습 팁
- 긴 compile은 tmux로, 서빙한 모델은 deepseek-harness로
- ‹#›
- | tmux
- compile은 몇 시간씩 걸리기도 함 / SSH 연결이 끊겨도 작업이 계속됨 / 다시 접속해 그 session으로 돌아가 이어서 작업
- | deepseek-harness
- DeepSeek이 공개한 open source AI agent 앱 · 결과 화면에서 쓴 앱 / OpenAI 호환 API 서버라면 앱을 고치지 않고 연결 / 채팅뿐 아니라 파일을 읽고 도구를 쓰는 agent로 사용
