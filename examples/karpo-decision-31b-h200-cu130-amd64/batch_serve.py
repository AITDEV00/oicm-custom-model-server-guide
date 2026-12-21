"""Run the pinned Karpo HTTP server with dynamic cross-request batching.

Adapted from karpo-accelerate's BatchRunner, which targets Karpo revision
6600011e while this image is pinned to 12e2e68, where Runner.run/Ranks.run
additionally carry a Ticket. Configure with KARPO_BATCH_REQUESTS,
KARPO_BATCH_TOKENS and KARPO_BATCH_WAIT_MS; launch through /app/startup.sh
with KARPO_SERVE_MODE=batch.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Thread
from time import perf_counter
from typing import Any

import torch

from karpo_decision.encoding import Encoded
from karpo_decision.serve import server


@dataclass(slots=True)
class Job:
    request: dict[str, Any]
    plan: list[Encoded]
    tokens: int
    received: float
    result: Future[dict[str, Any]] = field(default_factory=Future)

    @property
    def packable(self) -> bool:
        return len(self.plan) == 1 and not self.plan[0].images


ORIGINAL_RUNNER_RUN = server.Runner.run


class BatchRunner:

    def run(self, questions: dict[str, Any], plan: list[Encoded], ticket=None) -> dict[str, Any]:
        job = Job({"state": None, "questions": questions}, plan, sum(part.length for part in plan), perf_counter())
        self.pending.put(job)
        return job.result.result()

    def _work(self) -> None:
        torch.cuda.set_device(self.device)
        next_job = None
        while True:
            first = next_job if next_job is not None else self.pending.get()
            jobs, next_job = self._collect(first)
            self._run_batch(jobs)

    def _collect(self, first: Job) -> tuple[list[Job], Job | None]:
        jobs = [first]
        total = first.tokens
        if not first.packable or total >= self.max_tokens:
            return jobs, None
        deadline = first.received + self.wait_seconds
        while len(jobs) < self.max_requests and total < self.max_tokens:
            try:
                job = self.pending.get(timeout=max(0.0, deadline - perf_counter()))
            except Empty:
                break
            if not job.packable or total + job.tokens > self.max_tokens:
                return jobs, job
            jobs.append(job)
            total += job.tokens
        return jobs, None

    def _run_batch(self, jobs: list[Job]) -> None:
        if len(jobs) > 1:
            started = perf_counter()
            try:
                responses = self.decider.decide(
                    [job.request for job in jobs], plans=[job.plan for job in jobs]
                )
                if len(responses) != len(jobs):
                    raise ValueError("Karpo returned the wrong number of responses")
            except Exception as error:
                server.log(event="batch_fallback", size=len(jobs), error=type(error).__name__)
            else:
                server.log(event="batch", size=len(jobs), tokens=sum(j.tokens for j in jobs),
                           run_ms=round((perf_counter() - started) * 1000, 2))
                for job, response in zip(jobs, responses, strict=True):
                    job.result.set_result(response)
                return

        for job in jobs:
            started = perf_counter()
            try:
                response = ORIGINAL_RUNNER_RUN(self, job.request["questions"], job.plan)
            except Exception as error:
                job.result.set_exception(error)
            else:
                server.log(event="batch", size=1, tokens=job.tokens,
                           run_ms=round((perf_counter() - started) * 1000, 2))
                job.result.set_result(response)


def main() -> None:
    original_init = server.Runner.__init__

    def patched_init(self, decider, device):
        original_init(self, decider, device)
        self.max_requests = int(os.environ.get("KARPO_BATCH_REQUESTS", "8"))
        self.max_tokens = min(int(os.environ.get("KARPO_BATCH_TOKENS", "4096")), decider.token_budget)
        self.wait_seconds = float(os.environ.get("KARPO_BATCH_WAIT_MS", "3")) / 1000
        self.pending: Queue[Job] = Queue(maxsize=server.Server.request_queue_size)
        Thread(target=self._work, daemon=True, name="karpo-batch-worker").start()

    server.Runner.__init__ = patched_init
    server.Runner._work = BatchRunner._work
    server.Runner._collect = BatchRunner._collect
    server.Runner._run_batch = BatchRunner._run_batch
    server.Runner.run = BatchRunner.run

    # Preserve the original CLI and request handling; only Runner is replaced.
    server.main()


if __name__ == "__main__":
    main()
