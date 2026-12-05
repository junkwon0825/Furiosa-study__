# NPU 환경 점검 (재현 실행 2026-12-06, 호스트/포트/계정 마스킹)

```
date: 2026-12-05 16:29:56 UTC
Linux 6.8.0-124-generic
Python 3.12.3
--- furiosa-smi info
+------+--------+-------------------+---------+-------+--------------+
| Arch | Device | Firmware          | Temp.   | Power | PCI-BDF      |
+------+--------+-------------------+---------+-------+--------------+
| RNGD | npu4   | 2026.4.0, 93d67f3 | 33.85°C |  38 W | 0000:83:00.0 |
+------+--------+-------------------+---------+-------+--------------+
| RNGD | npu5   | 2026.4.0, 93d67f3 | 32.28°C |  38 W | 0000:84:00.0 |
+------+--------+-------------------+---------+-------+--------------+
--- furiosa-smi status
+------+--------+---------------------------+-------------+
| Arch | Device | Memory                    | Utilization |
+------+--------+---------------------------+-------------+
| RNGD | npu4   |  0.00/47.50 GiB   (0.00%) |      -      |
+------+--------+---------------------------+-------------+
| RNGD | npu5   |  0.00/47.50 GiB   (0.00%) |      -      |
+------+--------+---------------------------+-------------+
--- furiosa-llm version
furiosa-llm v2026.4.0-release (rev: b1baffa)
--- pip (furiosa/torch/openai/fastapi)
fastapi                   0.128.0
furiosa-kernels           2026.4.0
furiosa-kernels-contrib   2026.4.0
furiosa-llm               2026.4.0
furiosa-llm-native        2026.4.0
furiosa-native-llm-common 2026.4.0
furiosa-smi               2026.4.0
furiosa-tcc               2026.4.0
huggingface_hub           2.5.0
openai                    2.54.0
openai-harmony            0.0.8
torch                     2.10.0+cpu
torchvision               0.25.0+cpu
transformers              5.24.1
uvicorn                   0.30.6
--- cpu/mem/disk
24
Mem:            1007         164         608           0         240         842
/dev/rbd2       503G  334G  170G  67% /root
--- fxb
/usr/local/bin/fxb
furiosa.torch import:   File "<string>", line 1, in <module>
furiosa.torch import: ModuleNotFoundError: No module named 'furiosa.torch'
furiosa.torch import exit=0
--- mkdir work dir
created
[npu_run] exit=0
```
