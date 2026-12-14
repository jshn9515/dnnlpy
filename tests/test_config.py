from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from pytest import MonkeyPatch

from dnnlpy import config


def test_default_directories(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv('DNNL_DATA_ROOT', raising=False)
    monkeypatch.delenv('DNNL_EXPERIMENT_ROOT', raising=False)
    data = tmp_path / 'data'
    experiments = tmp_path / 'dnnlpy' / 'experiments'
    monkeypatch.setattr(config.pdi, 'user_data_path', Mock(return_value=data))
    monkeypatch.setattr(config.pdi, 'user_documents_path', lambda: tmp_path)

    assert config.get_data_path() == data
    assert data.is_dir()
    assert config.get_experiment_path() == experiments
    assert experiments.is_dir()


def test_directory_overrides(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    data = tmp_path / 'custom' / 'datasets'
    experiments = tmp_path / 'custom' / 'runs'
    monkeypatch.setenv('DNNL_DATA_ROOT', str(data))
    monkeypatch.setenv('DNNL_EXPERIMENT_ROOT', str(experiments))

    assert config.get_data_path() == data
    assert data.is_dir()
    assert config.get_data_dir() == data.as_posix()
    assert config.get_experiment_path() == experiments
    assert experiments.is_dir()
    assert config.get_experiment_dir() == experiments.as_posix()


@pytest.mark.parametrize(
    'accelerator, expected', [(None, 'cpu'), (torch.device('cuda'), 'cuda:2')]
)
def test_default_device(
    monkeypatch: MonkeyPatch, accelerator: torch.device | None, expected: str
) -> None:
    backend = Mock()
    backend.current_accelerator.return_value = accelerator
    backend.current_device_index.return_value = 2
    monkeypatch.setattr(config, 'accl', backend)

    assert config.get_default_device.__wrapped__() == torch.device(expected)
    backend.current_accelerator.assert_called_once_with(check_available=True)


def test_set_seed_defaults(monkeypatch: MonkeyPatch) -> None:
    backend = Mock()
    monkeypatch.setattr(config, 'torch', backend)

    assert config.set_seed() is backend.default_generator
    backend.manual_seed.assert_not_called()
    backend.use_deterministic_algorithms.assert_called_once_with(False, warn_only=True)
    assert backend.backends.cudnn.deterministic is False
    assert backend.backends.cudnn.benchmark is False


def test_set_seed_with_options(monkeypatch: MonkeyPatch) -> None:
    backend = Mock()
    monkeypatch.setattr(config, 'torch', backend)

    generator = config.set_seed(0, deterministic=True, benchmark=True, warn_only=False)
    assert generator is backend.manual_seed.return_value
    backend.manual_seed.assert_called_once_with(0)
    backend.use_deterministic_algorithms.assert_called_once_with(True, warn_only=False)
    assert backend.backends.cudnn.deterministic is True
    assert backend.backends.cudnn.benchmark is True
