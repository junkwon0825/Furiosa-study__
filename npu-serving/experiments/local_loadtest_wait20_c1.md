# HTTP load-test result

> This is a local PC (CPU/GPU) measurement, not NPU performance.

| notice | measured_at | device | sdk_version | model | input | requests | successes | failures | p50_ms | p95_ms | p99_ms | ttft_p50_ms | requests_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:44:49+09:00 | local Windows PC | Python 3.12.15 | dynamic-mlp-wait20-c1 | method=POST;concurrency=1;stream=False;timeout=10.0 | 32 | 32 | 0 | 31.57599997939542 | 32.515779993264005 | 54.16316997259859 | nan | 30.700299743700658 |
