"""Deprecated import path for the ordinary differential equation helpers."""

from warnings import warn as _warn

from .calculus import derivative
from .calculus import implicit_derivative as implicit_diff
from .common import (
    ExprInput,
    OneOrMore,
    Variable,
    require_expr,
    var_name,
    var_to_symbol,
)
from .fmt import latex
from .functions import eval_at
from .ode import (
    OdeCheckResult,
)
from .ode import (
    check_explicit as check_explicit_solution,
)
from .ode import (
    check_implicit as check_implicit_solution,
)
from .ode import (
    derivative as d_f,
)
from .ode import (
    latex as diffeq_latex,
)

__all__ = (
    "ExprInput",
    "OdeCheckResult",
    "OneOrMore",
    "Variable",
    "check_explicit_solution",
    "check_implicit_solution",
    "d_f",
    "derivative",
    "diffeq_latex",
    "eval_at",
    "implicit_diff",
    "latex",
    "require_expr",
    "var_name",
    "var_to_symbol",
)

_warn(
    "plutil.diffeq is deprecated. Use plutil.ode, or "
    "plutil.calculus.implicit_derivative() for implicit_diff.",
    DeprecationWarning,
    stacklevel=2,
)
