"""High-resolution wall-clock timing utilities using time.perf_counter_ns().

Accumulates per-module durations (``planner``, ``reflex``, ``yolo``) in a
registry and computes single-core planner+reflex CPU percentage according to::

    CPU % = (planner_s + reflex_s) / flight_s * 100.0

Physics, rendering, and YOLO are explicitly excluded from CPU %.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import ParamSpec, TypeVar

VALID_TIMING_MODULES = frozenset({"planner", "z_profile", "reflex", "yolo"})

_P = ParamSpec("_P")
_R = TypeVar("_R")


class TimingRegistry:
    """Thread-safe accumulator of nanosecond execution times per module."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals_ns: dict[str, int] = {m: 0 for m in VALID_TIMING_MODULES}
        self._counts: dict[str, int] = {m: 0 for m in VALID_TIMING_MODULES}

    @staticmethod
    def _validate_module(module: str) -> str:
        if module not in VALID_TIMING_MODULES:
            raise ValueError(
                f"Unknown timing module {module!r}; expected one of {sorted(VALID_TIMING_MODULES)}"
            )
        return module

    def record_ns(self, module: str, elapsed_ns: int) -> None:
        """Record an elapsed duration in nanoseconds for ``module``."""
        mod = self._validate_module(module)
        if elapsed_ns < 0:
            raise ValueError(f"elapsed_ns must be non-negative, got {elapsed_ns}")
        with self._lock:
            self._totals_ns[mod] += elapsed_ns
            self._counts[mod] += 1

    def total_ns(self, module: str) -> int:
        """Return total accumulated nanoseconds for ``module``."""
        mod = self._validate_module(module)
        with self._lock:
            return self._totals_ns[mod]

    def total_s(self, module: str) -> float:
        """Return total accumulated seconds for ``module``."""
        return self.total_ns(module) / 1_000_000_000.0

    def call_count(self, module: str) -> int:
        """Return number of profiled calls recorded for ``module``."""
        mod = self._validate_module(module)
        with self._lock:
            return self._counts[mod]

    def report_seconds(self) -> dict[str, float]:
        """Return a mapping of module name to accumulated CPU-seconds."""
        with self._lock:
            return {
                mod: self._totals_ns[mod] / 1_000_000_000.0
                for mod in sorted(VALID_TIMING_MODULES)
            }

    def cpu_percent(self, flight_s: float) -> float:
        """Compute single-core planner (+ optional 2.5D z_profile) + reflex CPU %.

        YOLO, physics, and rendering are excluded per benchmark specification.
        """
        if flight_s <= 0.0:
            raise ValueError(f"flight_s must be > 0, got {flight_s}")
        with self._lock:
            planner_ns = self._totals_ns["planner"]
            z_profile_ns = self._totals_ns["z_profile"]
            reflex_ns = self._totals_ns["reflex"]
        active_s = (planner_ns + z_profile_ns + reflex_ns) / 1_000_000_000.0
        return (active_s / flight_s) * 100.0

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        """Return per-module totals in seconds, nanoseconds, and call counts."""
        with self._lock:
            return {
                mod: {
                    "total_ns": self._totals_ns[mod],
                    "total_s": self._totals_ns[mod] / 1_000_000_000.0,
                    "calls": self._counts[mod],
                }
                for mod in sorted(VALID_TIMING_MODULES)
            }

    def reset(self, module: str | None = None) -> None:
        """Reset accumulated timings for one module or all modules."""
        with self._lock:
            if module is None:
                for mod in VALID_TIMING_MODULES:
                    self._totals_ns[mod] = 0
                    self._counts[mod] = 0
            else:
                mod = self._validate_module(module)
                self._totals_ns[mod] = 0
                self._counts[mod] = 0


DEFAULT_TIMING_REGISTRY = TimingRegistry()


@contextmanager
def timed(
    module: str,
    registry: TimingRegistry | None = None,
) -> Iterator[None]:
    """Context manager measuring block execution via ``time.perf_counter_ns()``.

    Args:
        module: One of ``"planner"``, ``"z_profile"``, ``"reflex"``, or ``"yolo"``.
        registry: Target ``TimingRegistry``; defaults to ``DEFAULT_TIMING_REGISTRY``.
    """
    target = registry if registry is not None else DEFAULT_TIMING_REGISTRY
    TimingRegistry._validate_module(module)
    start_ns = time.perf_counter_ns()
    try:
        yield
    finally:
        elapsed_ns = time.perf_counter_ns() - start_ns
        target.record_ns(module, elapsed_ns)


def profiled(
    module: str,
    registry: TimingRegistry | None = None,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorator wrapping a callable with ``timed(module, registry)``.

    Args:
        module: One of ``"planner"``, ``"reflex"``, or ``"yolo"``.
        registry: Target ``TimingRegistry``; defaults to ``DEFAULT_TIMING_REGISTRY``.
    """
    TimingRegistry._validate_module(module)

    def decorator(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            with timed(module, registry=registry):
                return func(*args, **kwargs)

        return wrapper

    return decorator
