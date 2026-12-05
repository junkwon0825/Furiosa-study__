# 서빙과 배칭: 지연·처리량을 보는 법

> 이번 재현에서 NPU 서버 측정은 `재현 실행`, 이 PC(CPU/GPU) 측정은 `이 PC 실행 검증됨`으로 구분했습니다. 이 PC 측정은 NPU 성능이 아닙니다.

- 추론 서빙은 tok/s 하나가 아니라 latency, throughput, cost, memory, concurrency를 함께 봐야 하고, 코딩 에이전트처럼 컨텍스트가 커지는 workload에서는 TTFT, ITL, queue time, KV cache 사용량이 중요하다는 점을 메모했습니다. 과거 학습 기록 [출처: Notion 행사]
- 모델 forward 벤치마크와 실제 end-to-end 서빙 지연은 다릅니다(직렬화·복사·전송 포함). 과거 학습 기록 [출처: Notion 행사]
- 이번 NPU 서버 측정은 로컬 PC에서 SSH 터널을 거쳐 요청했으므로 **네트워크(터널) 구간이 TTFT와 지연에 포함됩니다**. 서버 내부 시간만 잰 값이 아닙니다. 재현 실행 2026-12-06 [로그: logs/n4_loadtest.log]
- 서버 로그가 보여 준 동작: 요청이 겹치면 한 번에 처리되는 요청 수(Running reqs)가 늘고 총 생성 처리량(tokens/s)이 증가했습니다. 또 prefix cache가 기본으로 켜져 있어 **같은 프롬프트를 반복한 이번 부하 테스트에서는 prefix cache hit rate가 최대 96.8%까지 올라** TTFT가 실제 서비스 프롬프트보다 유리하게 나왔을 수 있습니다. 재현 실행 2026-12-06 [로그: logs/n3_serve_server.log]
