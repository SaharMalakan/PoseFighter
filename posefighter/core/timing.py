"""Zeitmessung: gleitende Statistiken, FPS aus Zeitstempeln, Stage-Timer und CSV-Log."""

from __future__ import annotations

import csv
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def now_ns() -> int:
    """Monotone Zeit in Nanosekunden (gleiche Uhr wie die Capture-Zeitstempel)."""
    return time.perf_counter_ns()


class RollingStats:
    """Gleitende Statistik (Mittelwert, p95, Maximum) über die letzten ``n`` Werte."""

    def __init__(self, n: int = 120) -> None:
        self._values: deque[float] = deque(maxlen=n)

    def add(self, value: float) -> None:
        if value is not None and np.isfinite(value):
            self._values.append(float(value))

    def __len__(self) -> int:
        return len(self._values)

    @property
    def last(self) -> float:
        return self._values[-1] if self._values else float("nan")

    @property
    def mean(self) -> float:
        return float(np.mean(self._values)) if self._values else float("nan")

    @property
    def p95(self) -> float:
        return float(np.percentile(self._values, 95)) if self._values else float("nan")

    @property
    def max(self) -> float:
        return max(self._values) if self._values else float("nan")


class FpsMeter:
    """FPS aus Zeitstempeln (ns) über ein gleitendes Fenster von ``window`` Bildern."""

    def __init__(self, window: int = 60) -> None:
        self._ts: deque[int] = deque(maxlen=window)

    def tick(self, ts_ns: int) -> float:
        if not self._ts or ts_ns > self._ts[-1]:
            self._ts.append(ts_ns)
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._ts) < 2:
            return float("nan")
        span = (self._ts[-1] - self._ts[0]) / 1e9
        return (len(self._ts) - 1) / span if span > 0 else float("nan")


class StageTimer:
    """Sammelt Dauern (ms) pro Stage, z. B. ``with timer.measure("pose"): ...``."""

    def __init__(self, n: int = 120) -> None:
        self._n = n
        self._stats: dict[str, RollingStats] = {}

    def add(self, name: str, ms: float) -> None:
        self._stats.setdefault(name, RollingStats(self._n)).add(ms)

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter_ns() - t0) / 1e6)

    def stats(self, name: str) -> RollingStats:
        return self._stats.setdefault(name, RollingStats(self._n))

    def names(self) -> list[str]:
        return list(self._stats)


class PerfLogger:
    """Schreibt pro Frame eine CSV-Zeile mit Stage-Zeiten (z. B. ``--perf.log debug/perf.csv``)."""

    def __init__(self, path: Path, fields: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=fields, extrasaction="ignore")
        self._writer.writeheader()

    def write(self, row: dict[str, float | int | str]) -> None:
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()
