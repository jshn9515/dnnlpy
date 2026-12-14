import multiprocessing as mp
import os
import sys
from functools import cache
from multiprocessing.context import BaseContext

__all__ = [
    'get_context',
    'get_num_workers',
    'has_gil',
]


@cache
def has_gil() -> bool:
    """Check if the current Python interpreter has a Global Interpreter Lock (GIL)."""
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True


@cache
def get_context() -> BaseContext:
    """Get a multiprocessing context with Python 3.14 behavior."""
    if sys.platform in {'win32', 'darwin'}:
        return mp.get_context('spawn')
    else:
        return mp.get_context('forkserver')


def get_num_workers(num_workers: int | None = None) -> int:
    """Get the number of workers to use for parallel processing.

    Args:
        num_workers (int | None, optional): Number of workers to use. Defaults to the
            number of logical CPUs available to the process, or one if the count is
            unknown. On Python 3.12, the system-wide logical CPU count is used.

    Returns:
        int: The number of workers to use.
    """
    if num_workers is not None:
        if num_workers < 1:
            raise ValueError('`num_workers` must be at least 1.')
        return num_workers

    if sys.version_info >= (3, 13):
        num_workers = os.process_cpu_count() or 1
    else:
        num_workers = os.cpu_count() or 1

    return num_workers
