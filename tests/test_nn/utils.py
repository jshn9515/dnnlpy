from collections.abc import Callable

import torch
from torch import Tensor
from torch.testing import assert_close

type Func = Callable[..., Tensor]

__all__ = [
    'allfinite',
    'assert_grad_close',
    'copy_from_base',
]


def allfinite(tensor: Tensor) -> bool:
    """Check if all elements of a tensor are finite."""
    return bool(tensor.isfinite().all().item())


def copy_from_base(base: Tensor, mode: bool = True) -> Tensor:
    """Returns a copy of the input tensor with `requires_grad` set to ``mode``."""
    return base.detach().clone().requires_grad_(mode)


def assert_grad_close(
    custom_fn: Func,
    reference_fn: Func,
    args: tuple[Tensor, ...],
    rtol: float | None = None,
    atol: float | None = None,
) -> None:
    """Check that outputs and input gradients are finite and match the reference.

    Each tensor in ``bases`` is copied and passed positionally to both functions, and
    the gradient of every input is compared.
    """
    custom_inputs = [copy_from_base(base) for base in args]
    reference_inputs = [copy_from_base(base) for base in args]

    actual = custom_fn(*custom_inputs)
    expected = reference_fn(*reference_inputs)

    assert allfinite(actual), 'Actual output has non-finite values.'
    assert allfinite(expected), 'Reference output has non-finite values.'
    assert_close(actual, expected, rtol=rtol, atol=atol)

    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)

    for i, (x1, x2) in enumerate(zip(custom_inputs, reference_inputs, strict=True)):
        assert x1.grad is not None, f'Input {i} has no gradient.'
        assert x2.grad is not None, f'Reference input {i} has no gradient.'
        assert allfinite(x1.grad), f'Input {i} has a non-finite gradient.'
        assert allfinite(x2.grad), f'Reference input {i} has a non-finite gradient.'
        assert_close(
            x1.grad,
            x2.grad,
            rtol=rtol,
            atol=atol,
            msg=lambda msg, i=i: f'Gradient of input {i}: {msg}',
        )
