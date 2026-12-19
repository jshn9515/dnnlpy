"""Measure the memory usage of the current process."""

import threading
from types import TracebackType
from typing import Self

__lazy_modules__ = ['psutil']

import psutil

__all__ = ['MemoryMonitor']


class MemoryMonitor:
    """Track the resident set size (RSS) of this process inside a ``with`` block.

    A background thread samples the RSS every ``interval`` seconds, so the peak covers
    all threads of the process. Spikes shorter than ``interval`` may be missed, so the
    peak is a lower bound.

    The raw byte counts are in :attr:`baseline_bytes`, :attr:`peak_bytes` and
    :attr:`increase_bytes`. The properties without the ``_bytes`` suffix return the
    same values as human-readable strings, e.g. ``'182.81 MiB'``.

    Args:
        interval (float, optional): Seconds between samples. Defaults to 0.01.

    Raises:
        ValueError: If ``interval`` is not positive.

    Examples:
        >>> from dnnlpy import MemoryMonitor
        >>> with MemoryMonitor() as memory:
        ...     data = b'x' * 2**20
        >>> memory.peak_bytes >= memory.baseline_bytes
        True
    """

    def __init__(self, interval: float = 0.01) -> None:
        if interval <= 0:
            raise ValueError(f'`interval` must be positive, got {interval}.')

        self.interval = interval
        self.baseline_bytes = 0
        self.peak_bytes = 0
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _format_bytes(num_bytes: float) -> str:
        """Format a byte count with a binary unit."""
        size = float(num_bytes)
        for unit in ('B', 'KiB', 'MiB', 'GiB'):
            if abs(size) < 1024:
                return f'{size:.2f} {unit}'
            size /= 1024
        return f'{size:.2f} TiB'

    @property
    def increase_bytes(self) -> int:
        """Peak RSS minus the RSS when the block was entered, in bytes."""
        return self.peak_bytes - self.baseline_bytes

    @property
    def baseline(self) -> str:
        """The RSS when the block was entered, formatted."""
        return self._format_bytes(self.baseline_bytes)

    @property
    def peak(self) -> str:
        """The highest RSS seen inside the block, formatted."""
        return self._format_bytes(self.peak_bytes)

    @property
    def increase(self) -> str:
        """Peak RSS minus the RSS when the block was entered, formatted."""
        return self._format_bytes(self.increase_bytes)

    def _rss(self) -> int:
        return self._process.memory_info().rss

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            self.peak_bytes = max(self.peak_bytes, self._rss())

    def __enter__(self) -> Self:
        self.baseline_bytes = self.peak_bytes = self._rss()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()

        if self._thread is not None:
            self._thread.join()
            self._thread = None

        self.peak_bytes = max(self.peak_bytes, self._rss())
