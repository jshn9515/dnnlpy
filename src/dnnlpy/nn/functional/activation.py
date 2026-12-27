import torch
from torch import Tensor

__all__ = [
    'relu',
    'sigmoid',
    'silu',
    'softmax',
    'tanh',
]


def relu(x: Tensor) -> Tensor:
    """Apply the rectified linear unit function element-wise."""
    return x.clamp(min=0)


def sigmoid(x: Tensor) -> Tensor:
    """Apply the sigmoid function element-wise."""
    x_nng = x >= 0
    x_exp = torch.where(x_nng, -x, x).exp()
    return torch.where(x_nng, 1 / (1 + x_exp), x_exp / (1 + x_exp))


def silu(x: Tensor) -> Tensor:
    """Apply the sigmoid linear unit function element-wise."""
    return x * sigmoid(x)


def softmax(x: Tensor, dim: int) -> Tensor:
    """Apply the softmax function along the specified dimension."""
    x_max = x.max(dim=dim, keepdim=True).values
    x_exp = (x - x_max).exp()
    return x_exp / x_exp.sum(dim=dim, keepdim=True)


def tanh(x: Tensor) -> Tensor:
    """Apply the hyperbolic tangent function element-wise."""
    x_nng = x >= 0
    x_exp = torch.expm1(-2 * torch.where(x_nng, x, -x))
    x_tanh = -x_exp / (2 + x_exp)
    return torch.where(x >= 0, x_tanh, -x_tanh)
