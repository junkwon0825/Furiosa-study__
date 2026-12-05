# HTTP load-test result

> This is a local PC (CPU/GPU) measurement, not NPU performance.

| notice | measured_at | device | sdk_version | model | input | requests | successes | failures | p50_ms | p95_ms | p99_ms | ttft_p50_ms | requests_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:43:31+09:00 | local Windows PC | Python 3.12.15 | dynamic-mlp-wait1-c4 | method=POST;concurrency=4;stream=False;timeout=10.0 | 32 | 32 | 0 | 7.859650009777397 | 18.688179942546412 | 44.111517997225796 | nan | 283.45750838484736 |
