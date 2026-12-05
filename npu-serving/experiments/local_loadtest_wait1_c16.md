# HTTP load-test result

> This is a local PC (CPU/GPU) measurement, not NPU performance.

| notice | measured_at | device | sdk_version | model | input | requests | successes | failures | p50_ms | p95_ms | p99_ms | ttft_p50_ms | requests_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:43:31+09:00 | local Windows PC | Python 3.12.15 | dynamic-mlp-wait1-c16 | method=POST;concurrency=16;stream=False;timeout=10.0 | 32 | 32 | 0 | 43.23524999199435 | 68.02919501205906 | 73.13414501724765 | nan | 215.7338760791525 |
