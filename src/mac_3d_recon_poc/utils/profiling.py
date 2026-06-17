"""Small profiling helpers for stage timing and peak memory."""

from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(slots=True)
class StageProfile:
    name: str
    duration_s: float
    peak_memory_mb: float | None = None


@contextmanager
def profile_stage(name: str) -> Iterator[StageProfile]:
    """Yield a mutable profile object populated when the block exits."""

    profile = StageProfile(name=name, duration_s=0.0, peak_memory_mb=None)
    started_tracing = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tracing = True

    start = time.perf_counter()
    try:
        yield profile
    finally:
        profile.duration_s = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        profile.peak_memory_mb = peak / (1024 * 1024)
        if started_tracing:
            tracemalloc.stop()
