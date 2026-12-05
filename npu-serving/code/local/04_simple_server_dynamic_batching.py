"""AI-assisted (Claude Code orchestration: Codex builder)

Run a localhost FastAPI server with queue-based dynamic batching.
This is a local PC demonstration, not NPU performance.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import random
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


NOTICE = "This is a local PC (CPU/GPU) demonstration, not NPU performance."


class SmallMLP(nn.Module):
    def __init__(self, input_dim: int = 16) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 4))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


@dataclass
class WorkItem:
    values: list[float]
    future: asyncio.Future[list[float]]


class DynamicBatcher:
    def __init__(
        self,
        model: nn.Module,
        max_batch: int,
        max_wait_ms: float,
        device: torch.device,
    ) -> None:
        if max_batch < 1 or max_wait_ms < 0:
            raise ValueError("max_batch must be positive and max_wait_ms non-negative")
        self.model = model.eval().to(device)
        self.max_batch = max_batch
        self.max_wait_seconds = max_wait_ms / 1000.0
        self.device = device
        self.queue: asyncio.Queue[WorkItem] = asyncio.Queue()
        self.batch_sizes: list[int] = []
        self._worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    async def predict(self, values: list[float]) -> list[float]:
        if self._worker is None:
            raise RuntimeError("batcher is not started")
        future: asyncio.Future[list[float]] = asyncio.get_running_loop().create_future()
        await self.queue.put(WorkItem(values, future))
        return await future

    async def collect_batch(self) -> list[WorkItem]:
        first = await self.queue.get()
        batch = [first]
        deadline = asyncio.get_running_loop().time() + self.max_wait_seconds
        while len(batch) < self.max_batch:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), timeout=remaining))
            except asyncio.TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        while True:
            batch = await self.collect_batch()
            try:
                tensor = torch.tensor([item.values for item in batch], dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    outputs = self.model(tensor).cpu().tolist()
                self.batch_sizes.append(len(batch))
                for item, output in zip(batch, outputs, strict=True):
                    if not item.future.cancelled():
                        item.future.set_result(output)
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
            finally:
                for _ in batch:
                    self.queue.task_done()

    def stats(self) -> dict[str, Any]:
        batches = len(self.batch_sizes)
        items = sum(self.batch_sizes)
        return {
            "notice": NOTICE,
            "batches": batches,
            "items": items,
            "average_batch_size": items / batches if batches else 0.0,
            "max_observed_batch_size": max(self.batch_sizes, default=0),
            "queue_size": self.queue.qsize(),
        }


def create_app(max_batch: int, max_wait_ms: float, device_name: str, seed: int):
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise RuntimeError("fastapi and pydantic are required to run the server") from exc

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device_name)
    batcher = DynamicBatcher(SmallMLP(), max_batch, max_wait_ms, device)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        print(NOTICE)
        await batcher.start()
        try:
            yield
        finally:
            await batcher.close()

    app = FastAPI(title="Local dynamic batching demo", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "notice": NOTICE}

    @app.post("/predict")
    async def predict(request: dict[str, list[float]]) -> dict[str, object]:
        inputs = request.get("inputs")
        if not isinstance(inputs, list) or len(inputs) != 16:
            raise HTTPException(status_code=422, detail="inputs must contain exactly 16 numbers")
        return {"output": await batcher.predict(inputs)}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return batcher.stats()

    app.state.batcher = batcher
    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--max-wait-ms", type=float, default=10.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.host != "127.0.0.1":
        raise SystemExit("This demonstration only permits --host 127.0.0.1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("uvicorn is required to run the server") from exc
    uvicorn.run(
        create_app(args.max_batch, args.max_wait_ms, args.device, args.seed),
        host=args.host,
        port=args.port,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
