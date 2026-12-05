# HTTP load-test result

> This is a local PC (CPU/GPU) measurement, not NPU performance.

| notice | measured_at | device | sdk_version | model | input | requests | successes | failures | p50_ms | p95_ms | p99_ms | ttft_p50_ms | requests_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:43:30+09:00 | local Windows PC | Python 3.12.15 | dynamic-mlp-wait1-c1 | method=POST;concurrency=1;stream=False;timeout=10.0 | 32 | 32 | 0 | 15.565600071568042 | 16.771885025082156 | 45.85713402368134 | nan | 59.05987749326545 |
