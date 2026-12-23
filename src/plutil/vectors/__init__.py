"""Symbolic operations for vectors, affine parametric lines, and planes.

The relationship predicates in this package use direction-oriented semantics:
the zero vector is neither parallel nor orthogonal to another vector. Empty
component sequences are not treated as vectors.
"""

from warnings import deprecated as _deprecated

from .._compat import _set_alias_target
from ..common import Variable
from ._core import Vector as _Vector
from ._core import VectorInput as _VectorInput
from ._core import VectorLike as _VectorLike
from ._core import (
    add,
    along,
    are_orthogonal,
    are_parallel,
    away,
    basis,
    change_basis,
    cross,
    crosshat,
    curl,
    curvature,
    div,
    divergence,
    dot,
    hat,
    hatnorm,
    is_perp,
    is_zero,
    kappa,
    mul,
    norm,
    normal,
    one,
    orthogonalize,
    orthonormalize,
    perp,
    perphat,
    project,
    projecthat,
    reject,
    rejecthat,
    sub,
    vec,
    zero,
    zip,
)
from ._geometry import (
    IntersectionResult,
    intersection,
    plane,
    same_parametric_line,
)
from ._geometry import LineInput as _LineInput

Vector = _Vector
"""A tuple of parsed SymPy expression components."""
VectorInput = _VectorInput
"""A native or SymPy vector whose components may be symbolic JSON."""
VectorLike = _VectorLike
"""A native or SymPy tuple or sequence of expression values."""
LineInput = _LineInput
"""An affine parametrization or a pair of point and direction vectors."""

__all__ = (
    "IntersectionResult",
    "LineInput",
    "Vector",
    "VectorInput",
    "VectorLike",
    "add",
    "along",
    "are_equivalent_parametric_lines",
    "are_orthogonal",
    "are_parallel",
    "away",
    "basis",
    "change_basis",
    "cross",
    "crosshat",
    "curl",
    "curvature",
    "div",
    "divergence",
    "dot",
    "hat",
    "hatnorm",
    "intersection",
    "is_perp",
    "is_zero",
    "kappa",
    "mul",
    "norm",
    "normal",
    "one",
    "orthogonalize",
    "orthonormalize",
    "perp",
    "perphat",
    "plane",
    "project",
    "projecthat",
    "reject",
    "rejecthat",
    "same_parametric_line",
    "sub",
    "vec",
    "zero",
    "zip",
)


@_deprecated("Use plutil.vectors.same_parametric_line() instead.")
def are_equivalent_parametric_lines(
    left: VectorInput,
    right: VectorInput,
    *,
    parameter: Variable,
) -> bool:
    """Deprecated alias for :func:`plutil.vectors.same_parametric_line`."""
    return same_parametric_line(left, right, parameter=parameter)


_set_alias_target(are_equivalent_parametric_lines, same_parametric_line)
