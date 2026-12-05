# 권준_Furiosa_NPU_발표자료 — 텍스트 요약본

> 내 발표자료의 **슬라이드 본문 텍스트만** 옮긴 요약입니다. 발표 노트, 이미지, 도식은 포함하지 않았습니다. 제3자 사진·제품 사진이 들어 있는 슬라이드 16(타사 NPU 비교)은 **제외**했습니다. 원본 pptx는 저장소에서 삭제했습니다(과거 커밋 기록에는 남아 있음). 쪽번호는 슬라이드 번호입니다.

## 슬라이드 1
- 하드웨어 · 컴파일러 · 모델 포팅
- 팀장 권준
- 1

## 슬라이드 2
- RNGD / TECHNICAL BRIEFING
- 목차
- 퓨리오사 NPU의 구조에서 커널 작성까지
- 01
- NPU의 최적화 원리
- 가중치 재사용 · 수축 연산
- 04–05
- 02
- 저장공간
- HBM3 · DM · TRF · VRF · DMA
- 06–10
- 03
- 연산
- Slice · Lane · DM 이중 버퍼
- 11–16
- 04
- 사용하기
- PyTorch · 컴파일러 · FXB
- 17–22
- 05
- 모델 지원방법
- TCL · vISA · 커널 구현
- 23–27
- 2

## 슬라이드 3
- RNGD / TECHNICAL BRIEFING
- NPU의 최적화 원리
- 3

## 슬라이드 4
- RNGD / TECHNICAL BRIEFING
- NPU의 최적화 원리
- Y = ReLU ( XW + b )
- W, b는 고정  ·  X는 매 요청마다 변경
- 반복 추론의 예
- X1
- X2
- X3
- 같은 W, b
- 수축 연산(Contraction) → Bias → ReLU
- 핵심 : 가중치를 가능한 가까운 메모리에 두고 재사용하며, 불필요한 이동을 줄인다.
- 4

## 슬라이드 5
- RNGD / TECHNICAL BRIEFING
- 연산의 흐름: XW + b
- 입력 X
- 연산 스트림으로 공급
- 가중치 W
- TRF에 적재해 여러 X에 재사용
- Contraction Engine
- Z = XW
- 편향 b
- Vector Engine
- Y = Z + b     →     ReLU(Y)
- 5

## 슬라이드 6
- RNGD / TECHNICAL BRIEFING
- 저장공간
- 6
- 연산

## 슬라이드 7
- RNGD / TECHNICAL BRIEFING
- 하드웨어의 비용 (바이트당)
- HBM3
- 48GB  ·  대용량 가중치와 입출력
- 비교적 저렴
- SRAM / DM
- 256MB 온칩 SRAM  ·  반복 사용 중간값
- 고가
- TRF / VRF
- TRF 8 KiB/Lane × 8 (논리 64 KiB/Slice) / VRF 8 KiB/Slice
- 매우 고가
- 7

## 슬라이드 8
- RNGD / TECHNICAL BRIEFING
- 하드웨어 스택: Chip에서 Lane까지
- CHIP
- RNGD 전체
- 2 Clusters
- C0
- C1
- DM 256 MiB
- CLUSTER
- 대표 Cluster
- 4 PEs
- PE0
- PE1
- PE2
- PE3
- DM 128 MiB
- PE
- 대표 Processing Element
- 64 Slices
- DM 32 MiB
- SLICE
- 대표 Slice
- 8 Lanes
- L0
- L1
- L2
- L3
- L4
- L5
- L6
- L7
- TRF 8 KiB / Lane
- DM 512 KiB
- ›
- ›
- ›
- 1 Chip = 2 Cluster = 8 PE = 512 Slice = 4,096 Lane    |    Slice별 TRF · VRF는 다음 페이지에서 구분
- 8

## 슬라이드 9
- RNGD / TECHNICAL BRIEFING
- SRAM은 어떻게 배분되어 있을까?
- ① 작업용 SRAM : DM (Data Memory)
- 칩 전체 256 MiB
- Chip   ·   512 Slice × 512 KiB = 256 MiB DM
- Cluster 0  ·  128 MiB
- Cluster 1  ·  128 MiB
- PE0
- 32MiB
- PE1
- 32MiB
- PE2
- 32MiB
- PE3
- 32MiB
- PE0
- 32MiB
- PE1
- 32MiB
- PE2
- 32MiB
- PE3
- 32MiB
- 선택한 PE0 확대
- PE마다 64 Slice × 512 KiB  (Slice DM은 독립 주소 공간)
- ② 연산·제어용 별도 영역
- TRF (Tensor Register File)
- 8 KiB × 8 Lane = 64 KiB (요약)
- 상세 물리 뱅크: 80 KiB / Slice
- VRF (Vector Register File)
- SPM · PE당 4 KiB
- 명령어 / CPU 제어 코드
- 코드 실행 SRAM ≈ 3.5 MB / PE
- 비공식 Hot Chips 분석 수치
- 전용 명령어 메모리 용량: 공식 미확인
- 9
- 8 KiB / Slice

## 슬라이드 10
- RNGD / TECHNICAL BRIEFING
- 데이터의 이동 경로 (DMA)
- Host RAM
- PCIe DMA
- HBM3  ·  48GB
- Tensor DMA
- DM / 256MB
- Fetch
- TRF / VRF
- 연산 결과는 Commit → DM → Tensor DMA → HBM3 경로로 되돌아갑니다.
- 10

## 슬라이드 11
- RNGD / TECHNICAL BRIEFING
- 연산
- 11

## 슬라이드 12
- RNGD / TECHNICAL BRIEFING
- Slice 내부: TRF와 Lane의 관계
- DM
- 512 KiB / Slice
- 입력 x · 가중치 W · 편향 b
- 입력 x · Stream
- Fetch → Collect
- 계산할 때마다 공급
- TRF · 가중치 W 저장
- 8 KiB/Lane × 8 = 64 KiB/Slice (W0~W7)
- W0
- W1
- W2
- W3
- W4
- W5
- W6
- W7
- VRF · 편향 b
- 8 KiB / Slice
- Lane별 분할과 구별
- Contraction Engine
- 병렬 연산 경로  ·  최대 8 Lane
- Lane 0
- Lane 1
- Lane 2
- Lane 3
- Lane 4
- Lane 5
- Lane 6
- Lane 7
- Vector Engine
- CE 결과 + b
- ReLU 등 후처리
- TRF의 W0~W7 저장 분할 ↔ CE의 Lane 0~7 연산 경로 (서로 대응)
- Commit → DM
- 12

## 슬라이드 13
- RNGD / TECHNICAL BRIEFING
- Slice 내부 상세 흐름
- DM (512 KiB)
- 입력 타일과 중간 결과 저장
- Fetch → Collect
- 데이터를 읽어 연산 경로로 분배
- TRF (Tensor Register File)
- 가중치 W 저장
- VRF (Vector Register File)
- 벡터 데이터 저장
- Contraction Engine
- 입력 x · 가중치 W 곱셈 / 누산
- 최대 8 Lane
- Vector Engine
- Bias 추가, ReLU 등 벡터 연산
- Commit / 결과 저장
- 연산 결과를 DM으로 기록
- 핵심: W는 TRF에 두고 재사용하고, x만 계속 올려 보내면 효율이 높아진다.
- 13

## 슬라이드 14
- RNGD / TECHNICAL BRIEFING
- DM 이중 버퍼 실행 예시
- Slice 하나에 입력 버퍼 두 개를 확보했다고 가정
- 개념적 스케줄
- 1단계
- 2단계
- 3단계
- DM 버퍼 A
- 타일 1
- 연산 중
- DM 버퍼 B
- 타일 2 준비
- DM 버퍼 B
- 타일 2
- 연산 중
- DM 버퍼 A
- 타일 3 준비
- DM 버퍼 A
- 타일 3
- 연산 중
- DM 버퍼 B
- 타일 4 준비
- 핵심: 한 버퍼에서 계산하는 동안 다른 버퍼는 다음 입력 타일을 준비한다 → DMA/적재와 계산을 겹쳐 지연을 줄인다.
- 이것을 핑퐁 버퍼(Ping-Pong Buffer) 또는 이중 버퍼링(Double Buffering)이라고 합니다.
- 14

## 슬라이드 15
- RNGD / TECHNICAL BRIEFING
- 컴파일러는 실제로 어떤 결정을 할까?
- 컴파일러는 계산을 NPU 자원에 배치하고, 데이터 이동과 실행 순서를 함께 계획합니다.
- 결정 항목
- 컴파일러가 고려하는 내용
- 타일 크기
- 연산을 얼마만큼 나눌지 정하고 병렬성과 메모리 사용량을 조절
- DM 배치
- 입력·중간값·출력을 저장할 Slice·Bank와 버퍼 공간 결정
- TRF 배치
- Lane별 가중치·피연산자의 배치와 재사용 시점 계획
- 전송 순서
- HBM↔DM 전송 및 Fetch·Commit의 순서와 의존성 결정
- 실행 중첩
- 현재 타일 계산과 다음 타일의 데이터 전송을 병행하도록 배치
- 버퍼 재사용
- 데이터의 마지막 사용 후 DM 버퍼를 안전하게 다시 할당
- 같은 연산도 타일·메모리 배치·데이터 이동·실행 스케줄에 따라 성능이 달라집니다.
- 15

## 슬라이드 16
(제3자 사진이 포함되어 제외)

## 슬라이드 17
- RNGD / TECHNICAL BRIEFING
- 사용하기
- 17

## 슬라이드 18
- RNGD / TECHNICAL BRIEFING
- Torch와 NPU
- Eager 실행과 torch.compile 그래프 컴파일을 같은 코드에서 비교합니다.
- PYTHON  /  EAGER  +  TORCH.COMPILE
- import torch / import furiosa.torch /  / # Furiosa NPU 선택 / device = torch.device("furiosa:0") / model = MyModel().to(device) / x = x.to(device) /  / # ① Eager 모드 / # 연산이 호출될 때마다 개별적으로 디스패치하여 실행 / # 모델 전체를 하나의 그래프로 미리 컴파일하지 않음 / y = model(x) /  / # ② 그래프 컴파일 모드 (torch.compile) / # 모델의 연산들을 그래프로 캡처하고 컴파일·최적화 / # 첫 실행 시 컴파일이 발생할 수 있으며 이후 결과 재사용 가능 / compiled_model = torch.compile( /     model, /     backend=furiosa.torch.backend / ) /  / # 컴파일된 그래프를 이용해 모델 실행 / y = compiled_model(x)
- 18

## 슬라이드 19
- RNGD / TECHNICAL BRIEFING
- NPU Eager와 torch.compile의 실행 방식
- NPU Eager
- 호출할 때마다 실행 요청
- NPU torch.compile
- 그래프 분석 후 최적화된 실행 계획 사용
- Linear 실행 요청
- NPU에서 Linear 계산
- ReLU 실행 요청
- NPU에서 ReLU 계산
- Add 실행 요청
- NPU에서 Add 계산
- 그래프 캡처 · 분석
- 컴파일된 실행 구간
- Linear + ReLU + Add
- NPU 실행 요청
- 핵심: Eager는 연산별 디스패치 · compile은 그래프를 분석해 묶거나 재배치할 수 있음
- 19

## 슬라이드 20
- RNGD / TECHNICAL BRIEFING
- 컴파일러
- Hugging Face 모델 ID나 로컬 모델 경로로 FXB를 빌드하고, 사전 분석도 할 수 있습니다.
- Model / / 설정·구조
- fxb build
- Compiler
- EDF
- .fxb
- ① Hugging Face 모델 ID로 빌드
- fxb build Qwen/Qwen3-8B-FP8 ./qwen3-8b.fxb
- ② 로컬 모델 설정 분석 · 실제 컴파일 없음
- fxb build ./my-model ./my-model.fxb --dry-run
- --dry-run은 구성·버킷 계획만 확인합니다.  ·  .fxb에는 모델 가중치가 포함되지 않습니다.
- 20

## 슬라이드 21
- RNGD / TECHNICAL BRIEFING
- 레니게이드의 지원 범위와 CUDA 호환성
- 수학적 연산은 NPU용으로 변환할 수 있지만, CUDA 커널을 그대로 실행하지는 못합니다.
- NPU에서 구현 가능한 연산
- MatMul · Conv  →  Contraction
- Add · ReLU  →  Vector
- Attention · Softmax  →  조건부 지원
- CUDA 직접 실행 불가 / 별도 확인
- CUDA C++ · PTX · SASS
- cuBLAS · cuDNN · CUDA Triton
- ATen · 정밀도 · Stride · Shape 제약
- 21

## 슬라이드 22
- RNGD / TECHNICAL BRIEFING
- FXB의 한계
- FXB는 “실행 가능한 커널 번들”이지 CUDA 호환 계층이 아닙니다.
- 잘하는 것
- 사전 컴파일한 EDF·메타데이터 묶기
- 호환 모델의 실행 번들 재사용
- 컴파일 비용을 배포·실행 시점과 분리
- 자동으로 해결하지 못하는 것
- CUDA / Triton 커널의 직접 실행
- 미지원 연산을 저절로 NPU로 변환
- 모든 shape·SDK·모델의 보편 호환
- 22

## 슬라이드 23
- RNGD / TECHNICAL BRIEFING
- 모델 지원방법
- 23

## 슬라이드 24
- RNGD / TECHNICAL BRIEFING
- Furiosa의 대응책
- TCL은 계산 의미를 선언하고, vISA는 메모리·스케줄을 더 직접 제어합니다.
- TCL
- Tensor Contraction Language
- • 텐서 축(axis)과 연산 관계를 기술 / • 타일링·레이아웃은 컴파일러 최적화 / • 새로운 NPU 커널 구현의 진입점
- vISA
- Virtual Instruction Set Architecture
- • Rust 기반 저수준 커널 작성 / • HBM·DM·TRF·VRF 배치 지정 / • Tensor Unit 스케줄 세밀한 제어
- 둘 다 NPU 실행 가능한 EDF로 이어지지만, 추상화 수준과 제어 범위가 다릅니다.
- 24

## 슬라이드 25
- RNGD / TECHNICAL BRIEFING
- TCL 예제
- ① 구현 함수  @tcl.tensor_operation
- ② 커널 함수  @tcl.kernel
- 구현 함수: 3×3 행렬곱 정의
- K = tcl.Axis(3) / M = tcl.Axis(3) / N = tcl.Axis(3) /  / @tcl.tensor_operation / # 3×3 행렬 x와 w를 곱해 / # 3×3 결과 행렬을 만드는 예제 /  / def matmul(x, w): /     return tcl.operation.contract( /         x, w, /         out=[M, N] /     )
- 핵심: contract()는 K축으로 곱셈·누산해 3×3 결과 행렬을 만듭니다.
- 커널 함수: 입력·출력 계약과 구현 연결
- @tcl.kernel / # 입력 x: 3×3 행렬 / # 가중치 w: 3×3 행렬 / # 출력 y: 3×3 결과 행렬 /  / def mm_kernel( /     x: tcl.bf16[M, K], /     w: tcl.bf16[K, N] / ) -> tcl.f32[M, N]: /     return matmul(x, w) /  / kernel = Kernel.from_edsl(mm_kernel)
- 핵심: kernel은 행렬 입출력 타입을 선언하고, matmul()을 호출합니다.
- 25

## 슬라이드 26
- RNGD / TECHNICAL BRIEFING
- vISA 실제 코드 — 벡터에 +1
- furiosa-opt 공식 Kernel Design의 #[device] 함수 예제
- Rust  ·  furiosa_opt_std
- use furiosa_opt_std::prelude::*;
- axes![A = 2048];
- type Chip = m![1];
- type Cluster = m![1 # 2];
- type Slice = m![A / 8 # 256];
- #[device(chip = 1)]
- pub fn constant_add_kernel(
- device: &mut Device,
- input: &HbmTensor<i32, Chip, m![A]>,
- ) -> HbmTensor<i32, Chip, m![A]> {
- // HBM -> DM: 256 Slice에 각 8개 분배
- let dm = input.to_dm::<Cluster, Slice, m![A % 8]>(
- &mut device.tdma);
- let result = device.main.begin(dm.view())
- .fetch::<m![1], m![A % 8]>()
- .collect::<m![1], m![A % 8]>()
- .vector_init()
- .vector_intra_slice_tag(TagMode::Zero)
- .vector_fxp(FxpBinaryOp::AddFxp, 1)  // +1
- .vector_final()
- .commit_trim::<m![A % 8]>()
- .commit::<m![A % 8]>();
- result.to_hbm(&mut device.tdma)  // DM -> HBM
- }
- 핵심 포인트
- HBM → DM
- 256 Slice에 8개씩 분배
- Vector Engine
- 각 원소에 +1
- DM → HBM
- Commit 후 결과 반환
- 공식 Constant Addition 커널의 실제 API · 빌드/실행에는 base-template 및 NPU용 SDK 필요
- 26

## 슬라이드 27
- RNGD / TECHNICAL BRIEFING
- TCL과 vISA를 언제 쓰는가?
- TCL: 계산 의미를 먼저 기술할 때
- vISA: 메모리·스케줄을 직접 제어할 때
- 비교 항목
- TCL
- vISA
- 언제?
- 새 연산을 비교적 높은 수준에서 / 설명하고 싶을 때
- DM·TRF·VRF 배치나 / 실행 순서를 직접 잡고 싶을 때
- 관점
- “무엇을 계산하는가?” / 축(axis)과 수학적 의미 중심
- “어떻게 실행하는가?” / 메모리·스트림·커밋 순서 중심
- 장점
- 가독성이 좋고, 타일링·매핑을 / 컴파일러 최적화에 맡기기 좋음
- 세밀한 제어가 가능하고 / 특정 병목을 직접 다루기 좋음
- 부담
- 원하는 배치가 정확히 나오지 않을 수 있어 / 추가 탐색이 필요할 수 있음
- 코드가 더 길고 복잡해지며 / 하드웨어 구조 이해가 더 많이 필요함
- 예시
- 행렬곱, bias add, activation처럼 / 연산 의미가 뚜렷한 새 커널
- 특정 DM 이중 버퍼, TRF 재사용, / Tensor Unit 스케줄 튜닝
- 한 줄 기준
- “계산을 먼저 정의하고 싶다”
- “실행 계획까지 직접 만지고 싶다”
- 27

## 슬라이드 28
- Furiosa NPU  ·  Ending
- 감사합니다.
- 다음 발표로 이어집니다.
- To be continue...
- 28
