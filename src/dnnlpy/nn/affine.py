import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from . import functional as dF

__all__ = [
    'Bilinear',
    'Flatten',
    'Identity',
    'Linear',
    'Unflatten',
]


class Identity(nn.Module):
    r"""A module that returns the input as is.

    Args:
        fast (bool, optional): Preserved for module API consistency; has no effect.
            Default: ``False``.
    """

    def __init__(self, *, fast: bool = False) -> None:
        super().__init__()
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Return the input tensor unchanged."""
        return x


class Flatten(nn.Module):
    r"""Flatten a contiguous range of dimensions into one dimension.

    Args:
        start_dim (int, optional): First dimension to flatten. Default: 1 (the batch
            dimension is preserved).
        end_dim (int, optional): Last dimension to flatten. Default: -1 (the last
            dimension).
        fast (bool, optional): Preserved for module API consistency; has no effect.
            Default: ``False``.
    """

    def __init__(
        self,
        start_dim: int = 1,
        end_dim: int = -1,
        *,
        fast: bool = False,
    ) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Flatten the specified range of dimensions of the input tensor."""
        return x.flatten(self.start_dim, self.end_dim)

    def extra_repr(self) -> str:
        """Return a string representation of the module's configuration."""
        return f'start_dim={self.start_dim}, end_dim={self.end_dim}'


class Unflatten(nn.Module):
    r"""Unflatten a dimension into a desired shape.

    Args:
        dim (int): Dimension to unflatten.
        unflattened_size (tuple[int, ...]): New shape of the unflattened dimension.
        fast (bool, optional): Preserved for module API consistency; has no effect.
            Default: ``False``.
    """

    def __init__(
        self,
        dim: int,
        unflattened_size: tuple[int, ...],
        *,
        fast: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.unflattened_size = unflattened_size
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Unflatten the specified dimension of the input tensor."""
        return x.unflatten(self.dim, self.unflattened_size)

    def extra_repr(self) -> str:
        """Return a string representation of the module's configuration."""
        return f'dim={self.dim}, unflattened_size={self.unflattened_size}'


class Linear(nn.Module):
    r"""Apply an affine transformation to the incoming tensor.

    The linear transformation is defined as:

    .. math::

        y = xW^\top + b

    where :math:`x` is the input, :math:`W` is the weight matrix, and :math:`b` is the
    optional bias vector.

    Args:
        in_features (int): Size of each input sample.
        out_features (int): Size of each output sample.
        bias (bool, optional): Whether to learn an additive bias. Default: ``True``.
        fast (bool, optional): If set to ``True``, will use the fast implementation
            from :attr:`torch.nn.functional`. Default: ``False``.
    """

    weight: Tensor
    bias: Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        fast: bool = False,
    ) -> None:
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.in_features = in_features
        self.out_features = out_features
        self.fast = fast

        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, **factory_kwargs)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Initialize the weight and bias parameters.

        The weight and bias are initialized independently from a uniform distribution:

        .. math::

            W_{ij}, b_i \sim \mathcal{U}\left(-\sqrt{k}, \sqrt{k}\right)

        where

        .. math::

            k = \frac{1}{\text{in1\_features}}

        The bias is initialized only if it is not ``None``.
        """
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the linear transformation to the input tensor."""
        if self.fast:
            return F.linear(x, weight=self.weight, bias=self.bias)
        return dF.linear(x, weight=self.weight, bias=self.bias)

    def extra_repr(self) -> str:
        """Return a string representation of the module's configuration."""
        return (
            f'in_features={self.in_features}, '
            f'out_features={self.out_features}, '
            f'bias={self.bias is not None}'
        )


class Bilinear(nn.Module):
    r"""Apply a bilinear transformation to two incoming tensors.

    The bilinear transformation is defined as:

    .. math::

        y = x_1^\top W x_2 + b

    where :math:`x_1` and :math:`x_2` are the input vectors, :math:`W` is the weight
    matrix, and :math:`b` is the optional bias.

    Args:
        in1_features (int): Size of each first input sample.
        in2_features (int): Size of each second input sample.
        out_features (int): Size of each output sample.
        bias (bool, optional): Whether to learn an additive bias. Default: ``True``.
        fast (bool, optional): If set to ``True``, will use the fast implementation
            from :attr:`torch.nn.functional`. Default: ``False``.
    """

    weight: Tensor
    bias: Tensor | None

    def __init__(
        self,
        in1_features: int,
        in2_features: int,
        out_features: int,
        bias: bool = True,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        fast: bool = False,
    ):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.in1_features = in1_features
        self.in2_features = in2_features
        self.out_features = out_features
        self.fast = fast

        self.weight = nn.Parameter(
            torch.empty(out_features, in1_features, in2_features, **factory_kwargs)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Initialize the weight and bias parameters.

        The weight and bias are initialized independently from a uniform distribution:

        .. math::

            W_{ijk}, b_i \sim \mathcal{U}\left(-\sqrt{k}, \sqrt{k}\right)

        where

        .. math::

            k = \frac{1}{\text{in1\_features}}

        The bias is initialized only if it is not ``None``.
        """
        bound = 1 / math.sqrt(self.in1_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input1: Tensor, input2: Tensor) -> Tensor:
        """Apply the bilinear transformation to the input tensors."""
        if self.fast:
            return F.bilinear(input1, input2, weight=self.weight, bias=self.bias)
        return dF.bilinear(input1, input2, weight=self.weight, bias=self.bias)

    def extra_repr(self) -> str:
        """Return a string representation of the module's configuration."""
        return (
            f'in1_features={self.in1_features}, '
            f'in2_features={self.in2_features}, '
            f'out_features={self.out_features}, '
            f'bias={self.bias is not None}'
        )
