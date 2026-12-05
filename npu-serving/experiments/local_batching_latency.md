# Local batching latency

> This is a local PC (CPU/GPU) measurement, not NPU performance.

| notice | measured_at | device | sdk_version | model | input | batch_size | mean_ms | p50_ms | p95_ms | images_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:41:06+09:00 | NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | resnet18-random | batch=1;shape=3x224x224;warmup=3;iterations=10 | 1 | 4.862 | 4.4632 | 6.2066 | 205.6775 |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:41:06+09:00 | NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | resnet18-random | batch=2;shape=3x224x224;warmup=3;iterations=10 | 2 | 4.284 | 4.0864 | 6.0114 | 466.8578 |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:41:06+09:00 | NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | resnet18-random | batch=4;shape=3x224x224;warmup=3;iterations=10 | 4 | 4.4866 | 4.6468 | 6.2505 | 891.5437 |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:41:06+09:00 | NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | resnet18-random | batch=8;shape=3x224x224;warmup=3;iterations=10 | 8 | 6.3235 | 5.7716 | 8.4484 | 1265.1262 |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:41:06+09:00 | NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | resnet18-random | batch=16;shape=3x224x224;warmup=3;iterations=10 | 16 | 11.5188 | 11.6103 | 13.5112 | 1389.0348 |
| This is a local PC (CPU/GPU) measurement, not NPU performance. | 2026-12-06T01:41:06+09:00 | NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | resnet18-random | batch=32;shape=3x224x224;warmup=3;iterations=10 | 32 | 20.7991 | 21.4401 | 22.0328 | 1538.5296 |
