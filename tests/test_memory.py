import time

import pytest

from dnnlpy import MemoryMonitor


@pytest.mark.parametrize(
    'num_bytes, expected',
    [
        (0, '0.00 B'),
        (1023, '1023.00 B'),
        (1024, '1.00 KiB'),
        (1536, '1.50 KiB'),
        (5 * 2**20, '5.00 MiB'),
        (3 * 2**30, '3.00 GiB'),
        (2 * 2**40, '2.00 TiB'),
        (-3 * 2**20, '-3.00 MiB'),
    ],
)
def test_format_bytes(num_bytes: int, expected: str) -> None:
    assert MemoryMonitor._format_bytes(num_bytes) == expected


@pytest.mark.parametrize('interval', [0, -1.0])
def test_invalid_interval(interval: float) -> None:
    with pytest.raises(ValueError, match='positive'):
        MemoryMonitor(interval)


def test_formatted_properties_match_bytes() -> None:
    with MemoryMonitor() as memory:
        pass

    assert memory.baseline_bytes > 0
    assert memory.peak_bytes >= memory.baseline_bytes
    assert memory.increase_bytes == memory.peak_bytes - memory.baseline_bytes
    assert memory.baseline == MemoryMonitor._format_bytes(memory.baseline_bytes)
    assert memory.peak == MemoryMonitor._format_bytes(memory.peak_bytes)
    assert memory.increase == MemoryMonitor._format_bytes(memory.increase_bytes)


def test_peak_includes_freed_allocation() -> None:
    size = 64 * pow(2, 20)  # 64 MiB

    with MemoryMonitor(interval=0.001) as memory:
        # Write every byte so the pages are resident, not just reserved.
        data = b'x' * size
        time.sleep(0.2)
        del data
        time.sleep(0.05)

    assert memory.increase_bytes >= size // 2


def test_reusable() -> None:
    memory = MemoryMonitor()

    for _ in range(2):
        with memory:
            pass
        assert memory.peak_bytes >= memory.baseline_bytes
