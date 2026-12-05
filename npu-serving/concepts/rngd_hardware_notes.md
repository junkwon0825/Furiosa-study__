# RNGD 하드웨어 메모 (발표 자료 기준)

> 아래 수치는 내 발표자료에 적힌 값이며 이번 재현에서 측정한 값이 아닙니다. 일부는 발표 노트가 "비공식 분석 수치"로 구분한 것입니다.

- 칩 구성: 1 Chip = 2 Cluster = 8 PE = 512 Slice = 4,096 Lane. 과거 학습 기록 [출처: 슬라이드 A p.8]
- 메모리 계층: HBM3 48GB(대용량 가중치·입출력) → 온칩 SRAM/DM 256MB(반복 사용 중간값) → TRF/VRF(레지스터). 바이트당 비용은 HBM3가 가장 저렴하고 레지스터가 가장 비싸다는 정성 비교입니다. 과거 학습 기록 [출처: 슬라이드 A p.7]
- 데이터 이동: Host RAM → PCIe DMA → HBM3 → Tensor DMA → DM → Fetch → TRF/VRF → 연산 → Commit → DM → HBM3. 과거 학습 기록 [출처: 슬라이드 A p.10]
- 연산 구조: 가중치 W는 TRF에 두고 재사용, 입력 x는 스트림으로 공급, Contraction Engine(곱셈·누산)과 Vector Engine(bias, ReLU 등), DM 이중 버퍼링으로 전송과 계산을 겹침. 과거 학습 기록 [출처: 슬라이드 A p.4–p.5, p.12–p.14]
- 이번에 장치에서 본 것: 서버의 `furiosa-smi`가 RNGD 2장(npu4, npu5), 장치당 메모리 47.50 GiB, 펌웨어 2026.4.0으로 표시했습니다. 재현 실행 2026-12-06 [로그: logs/npu_env_check.md] — 서빙 중에는 한 장이 46.22/47.50 GiB(97.31%)를 점유했습니다(가중치 4.1 GiB 외에 KV cache 예약 등 서버 설정의 결과로 로그에 `kv_cache_budget=41463 MB`가 기록됨). 재현 실행 2026-12-06 [로그: logs/n3_serve_server.log]
