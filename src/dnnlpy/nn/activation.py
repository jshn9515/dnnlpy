import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from . import functional as dF

__all__ = [
    'ReLU',
    'SiLU',
    'Sigmoid',
    'Softmax',
    'Tanh',
]


class ReLU(nn.Module):
    r"""Apply the rectified linear unit function element-wise.

    The ReLU function is defined as

    .. math::

        \operatorname{ReLU}(x) = \max(0, x) =
        \begin{cases}
            x, & x > 0, \\
            0, & x \leq 0.
        \end{cases}

    Args:
        fast (bool, optional): If set to ``True``, will use the fast implementation from
            :func:`torch.nn.functional.relu`. Defaults to ``False``.
    """

    def __init__(self, *, fast: bool = False):
        """Initialize the ReLU activation module."""
        super().__init__()
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Apply the rectified linear unit function element-wise."""
        if self.fast:
            return F.relu(x)
        return dF.relu(x)


class SiLU(nn.Module):
    r"""Apply the sigmoid linear unit function element-wise.

    The SiLU function is defined as

    .. math::

        \operatorname{SiLU}(x) = x \cdot \sigma(x)

    where :math:`\sigma(x)` is the sigmoid function.

    Args:
        fast (bool, optional): If set to ``True``, will use the fast implementation from
            :func:`torch.nn.functional.silu`. Defaults to ``False``.
    """

    def __init__(self, *, fast: bool = False):
        """Initialize the SiLU activation module."""
        super().__init__()
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Apply the sigmoid linear unit function element-wise."""
        if self.fast:
            return F.silu(x)
        return dF.silu(x)


class Sigmoid(nn.Module):
    r"""Apply the sigmoid function element-wise.

    The sigmoid function is defined as

    .. math::

        \sigma(x) = \frac{1}{1 + e^{-x}}

    Direct evaluation of this expression may cause numerical overflow when the input is
    a large negative value. To improve numerical stability, we use the following
    mathematically equivalent piecewise formulation:

    .. math::

        \sigma(x) =
        \begin{cases}
            \dfrac{1}{1 + e^{-x}}, & x \geq 0, \\
            \dfrac{e^x}{1 + e^x}, & x < 0.
        \end{cases}

    This formulation ensures that the argument to the exponential function is always
    non-positive, preventing overflow in the exponential computation and improving
    numerical stability during both forward and backward passes.

    Args:
        fast (bool, optional): If set to ``True``, will use the fast implementation
            from :func:`torch.nn.functional.sigmoid`. Defaults to ``False``.
    """

    def __init__(self, *, fast: bool = False):
        """Initialize the Sigmoid activation module."""
        super().__init__()
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Apply the sigmoid function element-wise."""
        if self.fast:
            return F.sigmoid(x)
        return dF.sigmoid(x)


class Softmax(nn.Module):
    r"""Apply the softmax function along a specified dimension.

    The softmax function is defined as

    .. math::

        \operatorname{Softmax}(x_i) =
        \frac{\exp(x_i)}{\sum_j \exp(x_j)}

    For numerical stability, we subtract the maximum value along the specified dimension
    before computing the exponentials:

    .. math::

        \operatorname{Softmax}(x_i) =
        \frac{\exp(x_i - m)}{\sum_j \exp(x_j - m)},
        \quad m = \max_j x_j

    This transformation preserves the mathematical result while preventing exponential
    overflow.

    Args:
        dim (int): The dimension along which to apply the softmax function.
        fast (bool, optional): If set to ``True``, will use the fast implementation from
            :func:`torch.nn.functional.softmax`. Defaults to ``False``.
    """

    def __init__(self, dim: int, *, fast: bool = False):
        """Initialize the softmax activation module."""
        super().__init__()
        self.dim = dim
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Apply the softmax function along the specified dimension."""
        if self.fast:
            return F.softmax(x, dim=self.dim)
        return dF.softmax(x, dim=self.dim)

    def extra_repr(self) -> str:
        """Return a string representation of the module's extra information."""
        return f'dim={self.dim}'


class Tanh(nn.Module):
    r"""Apply the hyperbolic tangent function element-wise.

    The hyperbolic tangent function is defined as

    .. math::

        \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}

    Directly evaluating this expression may cause numerical overflow for large positive
    or negative inputs. To improve numerical stability, we exploit the odd symmetry of
    the hyperbolic tangent function and rewrite it as

    .. math::

        \tanh(x) = \operatorname{sgn}(x)
        \frac{1 - e^{-2|x|}}{1 + e^{-2|x|}}

    Since the exponent is always non-positive, this formulation avoids exponential
    overflow. Furthermore, we use :func:`torch.expm1` to reduce numerical cancellation
    when the input is close to zero.

    Args:
        fast (bool, optional): If set to ``True``, will use the fast implementation from
            :func:`torch.nn.functional.tanh`. Defaults to ``False``.
    """

    def __init__(self, *, fast: bool = False):
        """Initialize the hyperbolic tangent activation module."""
        super().__init__()
        self.fast = fast

    def forward(self, x: Tensor) -> Tensor:
        """Apply the hyperbolic tangent function element-wise."""
        if self.fast:
            return F.tanh(x)
        return dF.tanh(x)
