# HTTP load-test result

> This is a local PC (CPU/GPU) measurement, not NPU performance.

| notice | measured_at | device | sdk_version | model | input | requests | successes | failures | p50_ms | p95_ms | p99_ms | ttft_p50_ms | requests_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:44:50+09:00 | local Windows PC | Python 3.12.15 | dynamic-mlp-wait20-c4 | method=POST;concurrency=4;stream=False;timeout=10.0 | 32 | 32 | 0 | 45.27669999515638 | 49.26403491990641 | 65.42342693777758 | nan | 89.85626649600793 |
