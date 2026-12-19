import os
from functools import cache
from pathlib import Path

__lazy_modules__ = [
    'platformdirs',
    'torch',
    'torch.accelerator',
]

import platformdirs as pdi
import torch
import torch.accelerator as accl

__all__ = [
    'get_data_dir',
    'get_data_path',
    'get_default_device',
    'get_experiment_dir',
    'get_experiment_path',
    'set_seed',
]


def set_seed(
    seed: int | None = None,
    *,
    deterministic: bool = False,
    benchmark: bool = False,
    warn_only: bool = True,
) -> torch.Generator:
    """Seed PyTorch random number generators.

    Args:
        seed (int, optional): Seed value to apply to all supported random number
            generators. Defaults to ``None``.
        deterministic (bool, optional): Whether to request deterministic PyTorch
            algorithms. Defaults to ``False``.
        benchmark (bool, optional): Whether to enable cuDNN benchmark mode. Defaults to
            ``False``.
        warn_only (bool, optional): Whether nondeterministic PyTorch operations should
            warn instead of raising an error. Defaults to ``True``.

    Returns:
        Generator: The PyTorch generator returned by :func:`torch.manual_seed`.
    """
    if seed is not None:
        torch_rng = torch.manual_seed(seed)
    else:
        torch_rng = torch.default_generator

    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark

    return torch_rng


@cache
def get_default_device() -> torch.device:
    """Return the current accelerator device, or CPU when none is available."""
    device = accl.current_accelerator(check_available=True)
    if device is not None:
        index = accl.current_device_index()
        return torch.device(device.type, index)
    else:
        return torch.device('cpu')


def get_data_path() -> Path:
    """Return the dataset root directory, creating it when necessary.

    This function is similar to :func:`get_data_dir`, but it returns a Path object. The
    ``DNNL_DATA_ROOT`` environment variable overrides the default ``~/datasets``
    location.
    """
    default_root = pdi.user_data_path('dnnlpy', appauthor=False)
    root = Path(os.getenv('DNNL_DATA_ROOT', default_root))
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_data_dir() -> str:
    """Return the dataset root directory, creating it when necessary.

    This function is similar to :func:`get_data_path`, but it returns a string. The
    ``DNNL_DATA_ROOT`` environment variable overrides the default ``~/datasets``
    location.
    """
    root = get_data_path()
    return root.as_posix()


def get_experiment_path() -> Path:
    """Return the experiment root directory, creating it when necessary.

    This function is similar to :func:`get_experiment_dir`, but it returns a Path
    object. The ``DNNL_EXPERIMENT_ROOT`` environment variable overrides the default
    ``~/dnnlpy/experiments`` location.
    """
    default_root = pdi.user_documents_path() / 'dnnlpy' / 'experiments'
    root = Path(os.getenv('DNNL_EXPERIMENT_ROOT', default_root))
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_experiment_dir() -> str:
    """Return the experiment root directory, creating it when necessary.

    This function is similar to :func:`get_experiment_root`, but it returns a string.
    The ``DNNL_EXPERIMENT_ROOT`` environment variable overrides the default
    ``~/dnnlpy/experiments`` location.
    """
    root = get_experiment_path()
    return root.as_posix()
