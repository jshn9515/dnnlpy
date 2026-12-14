from types import SimpleNamespace

import pytest
from pytest import MonkeyPatch

from dnnlpy import parallel


@pytest.mark.parametrize('enabled', [True, False])
def test_has_gil(monkeypatch: MonkeyPatch, enabled: bool) -> None:
    runtime = SimpleNamespace(version_info=(3, 13), _is_gil_enabled=lambda: enabled)
    monkeypatch.setattr(parallel, 'sys', runtime)
    assert parallel.has_gil.__wrapped__() is enabled


def test_has_gil_before_python_313(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, 'sys', SimpleNamespace(version_info=(3, 12)))
    assert parallel.has_gil.__wrapped__() is True


@pytest.mark.parametrize('count', [0, -1])
def test_invalid_worker_count(count: int) -> None:
    with pytest.raises(ValueError, match='at least 1'):
        parallel.get_num_workers(count)


@pytest.mark.parametrize('count', [1, 128])
def test_explicit_worker_count(count: int) -> None:
    assert parallel.get_num_workers(count) == count


@pytest.mark.parametrize(
    'cpus, gil, platform, expected',
    [
        (None, False, 'linux', 1),
        (1, True, 'linux', 1),
        (7, True, 'linux', 3),
        (128, True, 'linux', 64),
        (128, True, 'win32', 61),
        (8, True, 'win32', 4),
        (128, False, 'win32', 128),
    ],
)
def test_automatic_worker_count(
    monkeypatch: MonkeyPatch, cpus: int | None, gil: bool, platform: str, expected: int
) -> None:
    runtime = SimpleNamespace(version_info=(3, 13), platform=platform)
    monkeypatch.setattr(parallel, 'sys', runtime)
    monkeypatch.setattr(parallel, 'os', SimpleNamespace(process_cpu_count=lambda: cpus))
    monkeypatch.setattr(parallel, 'has_gil', lambda: gil)
    assert parallel.get_num_workers() == expected


def test_worker_count_before_python_313(monkeypatch: MonkeyPatch) -> None:
    runtime = SimpleNamespace(version_info=(3, 12), platform='linux')
    monkeypatch.setattr(parallel, 'sys', runtime)
    monkeypatch.setattr(parallel, 'os', SimpleNamespace(cpu_count=lambda: 8))
    monkeypatch.setattr(parallel, 'has_gil', lambda: True)
    assert parallel.get_num_workers() == 4
