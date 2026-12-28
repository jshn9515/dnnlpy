from collections.abc import Callable
from functools import partial

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.testing import assert_close

import dnnlpy.nn as dnn
import dnnlpy.nn.functional as dF

from .utils import assert_grad_close

type ActFn = Callable[[Tensor], Tensor]


@pytest.mark.parametrize(
    ('custom_fn', 'reference_fn'),
    [
        (dF.relu, F.relu),
        (dF.sigmoid, F.sigmoid),
        (dF.silu, F.silu),
        (dF.tanh, F.tanh),
    ],
)
def test_elementwise_activation_functions_match_torch(
    custom_fn: ActFn, reference_fn: ActFn
):
    base = torch.linspace(-2.9, 3.1, steps=12, dtype=torch.float64).reshape(3, 4)
    assert_grad_close(custom_fn, reference_fn, (base,))


@pytest.mark.parametrize(
    ('custom_fn', 'reference_fn'),
    [
        (dF.relu, F.relu),
        (dF.sigmoid, F.sigmoid),
        (dF.silu, F.silu),
        (dF.tanh, F.tanh),
    ],
)
def test_elementwise_activation_functions_match_torch_at_zero(
    custom_fn: ActFn, reference_fn: ActFn
):
    base = torch.zeros(3, dtype=torch.float64)
    assert_grad_close(custom_fn, reference_fn, (base,))


@pytest.mark.parametrize(
    ('custom_fn', 'reference_fn'),
    [
        (dF.relu, F.relu),
        (dF.sigmoid, F.sigmoid),
        (dF.silu, F.silu),
        (dF.tanh, F.tanh),
    ],
)
def test_elementwise_activation_functions_are_stable_for_extreme_inputs(
    custom_fn: ActFn, reference_fn: ActFn
):
    base = torch.tensor([-1000.0, -100.0, 100.0, 1000.0])
    assert_grad_close(custom_fn, reference_fn, (base,))


def test_tanh_function_is_accurate_near_zero():
    x = torch.tensor([-1e-4, -1e-6, -1e-8, 1e-8, 1e-6, 1e-4])
    # Disable the absolute tolerance, which would hide cancellation errors.
    assert_close(dF.tanh(x), F.tanh(x), rtol=1e-6, atol=0.0)


@pytest.mark.parametrize('dim', [0, 1, -1])
def test_softmax_function_matches_torch(dim: int):
    base = torch.randn(3, 4, 5, dtype=torch.float64)
    custom_fn = partial(dF.softmax, dim=dim)
    reference_fn = partial(F.softmax, dim=dim)
    assert_grad_close(custom_fn, reference_fn, (base,))


def test_softmax_function_is_stable_for_extreme_inputs():
    base = torch.tensor(
        [
            [-1000.0, 0.0, 1000.0],
            [1000.0, 1001.0, 1002.0],
            [-1000.0, -999.0, -998.0],
        ]
    )
    custom_fn = partial(dF.softmax, dim=-1)
    reference_fn = partial(F.softmax, dim=-1)
    assert_grad_close(custom_fn, reference_fn, (base,))


def test_softmax_function_matches_torch_for_tied_maxima():
    base = torch.tensor([[2.0, 2.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    custom_fn = partial(dF.softmax, dim=-1)
    reference_fn = partial(F.softmax, dim=-1)
    assert_grad_close(custom_fn, reference_fn, (base,))


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.parametrize(
    ('custom_cls', 'reference_cls'),
    [
        (dnn.ReLU, nn.ReLU),
        (dnn.Sigmoid, nn.Sigmoid),
        (dnn.SiLU, nn.SiLU),
        (dnn.Tanh, nn.Tanh),
    ],
)
def test_elementwise_activation_modules_match_torch(
    custom_cls: Callable[..., nn.Module], reference_cls: nn.Module, fast: bool
):
    base = torch.linspace(-2.9, 3.1, steps=12, dtype=torch.float64).reshape(3, 4)
    assert_grad_close(custom_cls(fast=fast), reference_cls(), (base,))


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.parametrize('dim', [0, 1, -1])
def test_softmax_module_matches_torch(dim: int, fast: bool):
    base = torch.randn(3, 4, 5, dtype=torch.float64)
    custom_fn = dnn.Softmax(dim=dim, fast=fast)
    reference_fn = nn.Softmax(dim=dim)
    assert_grad_close(custom_fn, reference_fn, (base,))


def test_softmax_module_includes_dim_in_repr():
    assert repr(dnn.Softmax(dim=-1)) == 'Softmax(dim=-1)'
