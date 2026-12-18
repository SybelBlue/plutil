"""Shared partial-credit helper for algebraic problems."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, overload
from warnings import deprecated as _deprecated

import sympy

from ._compat import _set_alias_target
from .common import (
    ExprInput,
    ExprLike,
    Variable,
    _finish,
    _input_to_expr,
    require_expr,
    var_to_symbol,
)
from .vectors._core import Vector, VectorInput, _is_vector_input, _sympify_vector
from .vectors._core import zip as _zip_vectors


class _Evaluator[T](Protocol):
    @overload
    def __call__(self, f: ExprInput, /) -> T: ...
    @overload
    def __call__(self, f: VectorInput, /) -> tuple[T, ...]: ...


def rearrange(
    equation: sympy.Basic | None = None,
    *,
    isolate: Variable | None = None,
    **equation_kwarg: ExprInput,
) -> sympy.Expr:
    """Return the unique expression equal to a variable in an equation.

    Pass a SymPy equality with an explicit ``isolate`` variable, or use one
    keyword argument to define the equation. The keyword form infers the sole
    variable on the right-hand side. For example, ``rearrange(x=t + 1)``
    returns ``x - 1``.

    Linear equations use :func:`sympy.solve_linear`. Other equations fall back
    to :func:`sympy.solve` and must have exactly one explicit solution.

    Raises:
        TypeError: If the equation or isolation variable is missing or ambiguous.
        ValueError: If SymPy does not find exactly one solution for the variable.
    """
    if equation is not None and equation_kwarg:
        raise TypeError("Pass an equation either positionally or by keyword, not both")

    if equation_kwarg:
        if len(equation_kwarg) != 1:
            raise TypeError("Keyword syntax requires exactly one equation")
        variable_name, rhs = next(iter(equation_kwarg.items()))
        lhs = var_to_symbol(variable_name)
        rhs = _input_to_expr(rhs)
        equation = sympy.Eq(lhs, rhs, evaluate=False)
        if isolate is None:
            candidate_variables = {
                variable
                for variable in rhs.free_symbols - {lhs}
                if isinstance(variable, sympy.Symbol)
            }
            if len(candidate_variables) > 1:
                raise TypeError(
                    "`isolate` is required when the right-hand side has multiple variables"
                )
            isolate = next(iter(candidate_variables), lhs)

    if isolate is None:
        raise TypeError("`isolate` is required for a positional equation")

    symbol = var_to_symbol(isolate)

    # SymPy eagerly reduces identities and contradictions to boolean atoms.
    if equation is sympy.true:
        raise ValueError(
            f"Expected exactly one solution for {symbol}, got infinitely many"
        )
    if equation is sympy.false:
        raise ValueError(f"Expected exactly one solution for {symbol}, got 0")

    if not isinstance(equation, sympy.Equality):
        raise TypeError("`equation` must be a SymPy Eq")

    lhs = require_expr(equation.lhs)
    rhs = require_expr(equation.rhs)
    linear_symbol, linear_solution = sympy.solve_linear(lhs - rhs, symbols=[symbol])
    if linear_symbol == symbol:
        return require_expr(linear_solution)

    try:
        solutions = sympy.solve(equation, symbol, dict=True)
    except NotImplementedError as exc:
        raise ValueError(f"SymPy could not solve the equation for {symbol}") from exc
    if len(solutions) != 1 or symbol not in solutions[0]:
        raise ValueError(
            f"Expected exactly one solution for {symbol}, got {len(solutions)}"
        )
    return require_expr(solutions[0][symbol])


def names(value: ExprLike | None) -> frozenset[str]:
    """Return the names of applied SymPy functions in an expression.

    Function names are collected structurally rather than from rendered LaTeX,
    so nested and undefined functions are included. Numeric values and ``None``
    contain no applied functions.

    Examples:
        >>> from plutil import functions
        >>> import sympy
        >>> x = sympy.Symbol("x")
        >>> functions.names(sympy.sin(sympy.exp(x))) == frozenset({"exp", "sin"})
        True
        >>> functions.names(1)
        frozenset()
    """
    if value is None:
        return frozenset()
    expression = _input_to_expr(value)
    return frozenset(
        str(function.func) for function in expression.atoms(sympy.Function)
    )


def _require_set(value: object) -> sympy.Set:
    """Return ``value`` narrowed to a SymPy set."""
    if not isinstance(value, sympy.Set):
        raise TypeError(
            f"Expected a SymPy Set, but got {type(value).__name__}: {value!r}"
        )
    return value


def domain(f: ExprInput, *, d: Variable) -> sympy.Set:
    """Return the natural domain of ``f`` over real inputs.

    Function values may be complex, so roots of negative real values remain in
    the domain. Inputs at singularities, including poles, are excluded.
    Unresolved singularities are retained as :class:`sympy.ConditionSet`
    expressions in the returned set.
    """
    expression = _input_to_expr(f)
    variable = var_to_symbol(d)
    singularities = _require_set(
        sympy.singularities(expression, variable, domain=sympy.S.Reals)
    )
    return _require_set(sympy.Complement(sympy.S.Reals, singularities))


@overload
def eval_at(
    f: ExprInput, simplify: bool = True, **bindings: ExprInput | None
) -> sympy.Expr: ...
@overload
def eval_at(
    f: VectorInput, simplify: bool = True, **bindings: ExprInput | None
) -> Vector: ...
def eval_at(
    f: ExprInput | VectorInput, simplify: bool = True, **bindings: ExprInput | None
) -> sympy.Expr | Vector:
    """Evaluate ``f`` after substitution.

    A vector is evaluated componentwise and returned as a tuple of expressions.

    Raises:
        TypeError: If a scalar input or vector component cannot be parsed,
            or if a result fails validation as a :class:`sympy.Expr`.
    """
    if _is_vector_input(f):
        return tuple(
            _eval_at(component, simplify=simplify, bindings=bindings)
            for component in _sympify_vector(f)
        )
    return _eval_at(f, simplify=simplify, bindings=bindings)


def _eval_at(
    f: ExprInput, *, simplify: bool, bindings: Mapping[str, ExprInput | None]
) -> sympy.Expr:
    expression = _input_to_expr(f)
    values = (
        (_resolve_symbol(expression, k), _input_to_expr(v))
        for k, v in bindings.items()
        if v is not None
    )
    res = require_expr(expression.subs(values))
    if simplify:
        res = require_expr(sympy.simplify(res))
    return res


def eval_at_(**bindings: ExprInput | None) -> _Evaluator[sympy.Expr]:
    """Return a callable that evaluates its argument using the given bindings."""
    return lambda f: eval_at(f, simplify=True, **bindings)


@overload
def evalf_at(f: ExprInput, **bindings: ExprInput | None) -> float: ...
@overload
def evalf_at(f: VectorInput, **bindings: ExprInput | None) -> tuple[float, ...]: ...
def evalf_at(
    f: ExprInput | VectorInput, **bindings: ExprInput | None
) -> float | tuple[float, ...]:
    """Evaluate ``f`` numerically after substituting the given bindings.

    A vector is evaluated componentwise and returned as a tuple of floats.

    Raises:
        TypeError: If evaluation produces a non-expression SymPy object.
        ValueError: If the resulting expression cannot be converted to float.
    """
    if _is_vector_input(f):
        return tuple(
            evalf_at(component, **bindings) for component in _sympify_vector(f)
        )

    fn = _input_to_expr(f)
    out = require_expr(
        fn.evalf(
            subs={
                sympy.Symbol(k): _input_to_expr(v)
                for k, v in bindings.items()
                if v is not None
            }
        )
    )
    try:
        return float(out)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not evaluate as float: {out}") from exc


def evalf_at_(**bindings: ExprInput | None) -> _Evaluator[float]:
    """Return a callable that evaluates its argument using the given bindings."""
    return lambda f: evalf_at(f, **bindings)


_NON_FINITE = (
    sympy.S.NaN,
    sympy.S.ComplexInfinity,
    sympy.S.Infinity,
    sympy.S.NegativeInfinity,
)


def _resolve_symbol(expression: sympy.Expr, name: str) -> sympy.Symbol:
    """Return the free symbol of ``expression`` named ``name``.

    This keeps symbols with assumptions (e.g. ``Symbol("x", real=True)``)
    from being shadowed by a plain ``Symbol("x")``.
    """
    for symbol in expression.free_symbols:
        if isinstance(symbol, sympy.Symbol) and symbol.name == name:
            return symbol
    return sympy.Symbol(name)


def _finite_at(
    expression: sympy.Expr, point: Mapping[sympy.Symbol, sympy.Expr], what: str
) -> sympy.Expr:
    """Substitute ``point`` into ``expression`` and reject non-finite values."""
    value = require_expr(expression.subs(list(point.items()), simultaneous=True))
    _require_finite(value, point, what)
    return value


def _require_finite(
    value: sympy.Expr, point: Mapping[sympy.Symbol, sympy.Expr], what: str
) -> None:
    if value.has(*_NON_FINITE):
        raise ValueError(f"{what} is not finite at {dict(point)}: {value}")


@overload
def finite_at(
    f: ExprInput, *, simplify: bool = True, **point: ExprInput
) -> sympy.Expr: ...
@overload
def finite_at(
    f: VectorInput, *, simplify: bool = True, **point: ExprInput
) -> Vector: ...
def finite_at(
    f: ExprInput | VectorInput, *, simplify: bool = True, **point: ExprInput
) -> sympy.Expr | Vector:
    """Evaluate ``f`` at ``point`` like :func:`eval_at`, rejecting non-finite values.

    The point is substituted before any simplification, so removable
    singularities such as ``(x**2 - 1) / (x - 1)`` at ``x=1`` are rejected.
    A vector is evaluated componentwise and returned as a tuple of expressions.

    Raises:
        ValueError: If the value is NaN or infinite (including complex
            infinity) at ``point``.
    """
    if _is_vector_input(f):
        return tuple(
            finite_at(component, simplify=simplify, **point)
            for component in _sympify_vector(f)
        )

    expression = _input_to_expr(f)
    coordinates = {
        _resolve_symbol(expression, name): _input_to_expr(value)
        for name, value in point.items()
    }
    value = _finite_at(expression, coordinates, "f")
    if simplify:
        value = _finish(value, simplify)
        _require_finite(value, coordinates, "f")
    return value


@overload
def translate_through(
    f: ExprInput, *, y0_name: str = "y", **bindings: ExprInput | VectorInput
) -> sympy.Expr: ...
@overload
def translate_through(
    f: VectorInput, *, y0_name: str = "y", **bindings: ExprInput | VectorInput
) -> Vector: ...
def translate_through(
    f: ExprInput | VectorInput,
    *,
    y0_name: str = "y",
    **bindings: ExprInput | VectorInput,
) -> sympy.Expr | Vector:
    """Translate ``f`` so its value at the bound inputs equals the target.

    The target is the binding named by ``y0_name``. For vector-valued ``f``,
    supply a nonempty vector target of the same dimension. Each component
    is translated independently and the result is a tuple of expressions.

    Raises:
        TypeError: If an input coordinate is a vector or ``f`` and its
            target differ in whether they are scalar or vector-valued.
        ValueError: If the target is missing, the vector dimensions differ,
            or either vector is empty.
    """
    y0 = bindings.pop(y0_name, None)
    if y0 is None:
        raise ValueError(
            f"`{y0_name}` not found in bindings. Set the output variable in bindings or change y0_name."
        )

    point: dict[str, ExprInput] = {}
    for name, value in bindings.items():
        if _is_vector_input(value):
            raise TypeError(f"Input binding `{name}` must be scalar")
        point[name] = value

    def shift(component: sympy.Expr, target: sympy.Expr) -> sympy.Expr:
        return component + target - _eval_at(component, simplify=True, bindings=point)

    if _is_vector_input(f):
        if _is_vector_input(y0):
            return _zip_vectors(f, y0, with_=shift)
    elif not _is_vector_input(y0):
        return shift(_input_to_expr(f), _input_to_expr(y0))

    raise TypeError("The function and target must both be scalar or both be vectors")


def translate_through_(
    *, y0_name: str = "y", **bindings: ExprInput | VectorInput
) -> _Evaluator[sympy.Expr]:
    """Return a callable that translates its argument using the given bindings."""
    y0 = bindings.get(y0_name, None)
    if y0 is None:
        raise ValueError(
            f"`{y0_name}` not found in bindings. Set the output variable in bindings or change y0_name."
        )
    return lambda f: translate_through(f, y0_name=y0_name, **bindings)


def scale_through(
    f: ExprInput, *, y0_name: str = "y", **bindings: ExprInput
) -> sympy.Expr:
    """Makes a transformation that takes a point `(x0..., y0)` and a
    function `f` and returns a scaled `f'` s.t. `y_0 = f'(x_0,...)`
    """
    y0 = bindings.pop(y0_name, None)
    if y0 is None:
        raise ValueError(
            f"`{y0_name}` not found in bindings. Set the output variable in bindings or change y0_name."
        )

    return (
        _input_to_expr(f)
        * _input_to_expr(y0)
        / _eval_at(f, simplify=True, bindings=bindings)
    )


def scale_through_(
    *, y0_name: str = "y", **bindings: ExprInput
) -> Callable[[ExprInput], sympy.Expr]:
    """Makes a transformation that takes a point `(x0..., y0)` and a
    function `f` and returns a scaled `f'` s.t. `y_0 = f'(x_0,...)`
    """
    y0 = bindings.get(y0_name, None)
    if y0 is None:
        raise ValueError(
            f"`{y0_name}` not found in bindings. Set the output variable in bindings or change y0_name."
        )
    return lambda f: scale_through(f, y0_name=y0_name, **bindings)


@_deprecated("Use plutil.functions.rearrange() instead.")
def rearrange_eqn(
    equation: sympy.Basic | None = None,
    *,
    isolate: Variable | None = None,
    **equation_kwarg: ExprInput,
) -> sympy.Expr:
    """Deprecated alias for :func:`plutil.functions.rearrange`."""
    return rearrange(equation, isolate=isolate, **equation_kwarg)


_set_alias_target(rearrange_eqn, rearrange)
