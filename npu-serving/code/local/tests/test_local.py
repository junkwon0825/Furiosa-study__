"""Tests for the local serving demonstration scripts."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).parents[1]


def load_script(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_loadtest_statistics() -> None:
    loadtest = load_script("05_client_loadtest.py", "local_loadtest")
    results = [
        loadtest.RequestResult(True, 10.0, 2.0),
        loadtest.RequestResult(True, 20.0, 4.0),
        loadtest.RequestResult(False, 30.0),
    ]
    stats = loadtest.calculate_statistics(results, wall_seconds=2.0)
    assert stats["successes"] == 2
    assert stats["failures"] == 1
    assert stats["p50_ms"] == pytest.approx(20.0)
    assert stats["p95_ms"] == pytest.approx(29.0)
    assert stats["requests_per_second"] == pytest.approx(1.5)
    assert stats["ttft_p50_ms"] == pytest.approx(3.0)


def test_dynamic_batcher_honors_max_batch_and_timeout() -> None:
    server = load_script("04_simple_server_dynamic_batching.py", "local_server")

    async def scenario() -> None:
        batcher = server.DynamicBatcher(
            server.SmallMLP(), max_batch=2, max_wait_ms=5.0, device=torch.device("cpu")
        )
        await batcher.start()
        try:
            inputs = [0.0] * 16
            await asyncio.gather(*(batcher.predict(inputs) for _ in range(3)))
            assert batcher.batch_sizes == [2, 1]
            assert batcher.stats()["max_observed_batch_size"] == 2
            assert batcher.stats()["average_batch_size"] == pytest.approx(1.5)
        finally:
            await batcher.close()

    asyncio.run(scenario())
