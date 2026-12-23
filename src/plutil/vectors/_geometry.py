"""Affine line and hyperplane construction, comparison, and intersection."""

from __future__ import annotations

import builtins
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import count, islice
from typing import Literal, cast, overload

import sympy as sp
from sympy.polys.polyerrors import PolynomialError

from ..common import (
    ExprInput,
    OneOrMore,
    Variable,
    _finish,
    _input_to_expr,
    _normalize_one_or_more,
    eq,
    require_expr,
    var_to_symbol,
)
from ..equivalence import check_numeric
from ._core import (
    Vector,
    VectorInput,
    _cross_product,
    _dot_product,
    _ExpressionComparison,
    _is_vector_input,
    _is_zero_vector,
    _parallel_directions,
    _same_nonzero_dimension,
    _sympify_vector,
    dot,
    sub,
)

type LineInput = VectorInput | Sequence[VectorInput]
type _PlaneInput = ExprInput | sp.Equality
type _GeometryInput = LineInput | _PlaneInput
type _PlaneForm = Literal["implicit", "equation", "normal"]
type _PlaneOutput = sp.Expr | sp.Equality | Vector
type _IntersectionGeometry = Vector | sp.Expr | None
type _ParameterValues = tuple[sp.Expr | None, sp.Expr | None]

_CARTESIAN_AXIS_NAMES = ("x", "y", "z")


@dataclass(frozen=True)
class IntersectionResult:
    """Intersection geometry, its kind, and any unique input parameter values.

    For point intersections, ``parameters`` follows the order of the two
    operands. A point-direction line uses the multiplier of its direction.
    The entry for a plane is ``None``. Other intersection kinds have no
    unique parameter values and use ``parameters=None``.
    """

    kind: Literal["empty", "point", "line", "flat", "plane"]
    geometry: _IntersectionGeometry
    parameters: _ParameterValues | None = None


@dataclass(frozen=True)
class _Line:
    point: Vector
    direction: Vector

    def at(self, parameter: sp.Expr) -> Vector:
        return tuple(
            component + parameter * step
            for component, step in builtins.zip(self.point, self.direction)
        )


@dataclass(frozen=True)
class _Plane:
    expression: sp.Expr
    normal: Vector
    constant: sp.Expr


@dataclass(frozen=True)
class _Flat:
    components: Vector
    variables: tuple[sp.Symbol, ...]


def _broadly_equivalent(left: sp.Expr, right: sp.Expr) -> bool:
    """Try exact equality, then probabilistic equality over real free symbols."""
    if eq(left, right):
        return True

    symbols = sorted(
        left.free_symbols | right.free_symbols,
        key=lambda symbol: symbol.sort_key(),
    )
    replacements = {
        symbol: sp.Symbol(f"_vector_variable_{index}", real=True)
        for index, symbol in enumerate(symbols)
    }
    left_for_check = require_expr(left.xreplace(replacements))
    right_for_check = require_expr(right.xreplace(replacements))
    domains = {replacement.name: sp.Reals for replacement in replacements.values()}
    try:
        return check_numeric(left_for_check, right_for_check, **domains)
    except (TypeError, ValueError, NotImplementedError):
        return False


def _are_parallel(
    left: Vector,
    right: Vector,
    *,
    compare: _ExpressionComparison,
) -> bool:
    if (
        not _same_nonzero_dimension(left, right)
        or _is_zero_vector(left, compare=compare)
        or _is_zero_vector(right, compare=compare)
    ):
        return False

    products = (
        _cross_product(left, right)
        if len(left) == 3
        else tuple(
            left[i] * right[j] - left[j] * right[i]
            for i in range(len(left))
            for j in range(i + 1, len(left))
        )
    )
    return all(compare(product, sp.S.Zero) for product in products)


def _affine_line_parts(
    parametrization: Vector,
    parameter: sp.Symbol,
) -> tuple[Vector, Vector] | None:
    point = tuple(component.subs(parameter, 0) for component in parametrization)
    direction = tuple(
        sp.simplify(sp.diff(component, parameter)) for component in parametrization
    )
    # A constant derivative alone can miss jumps in a piecewise parametrization.
    if any(
        step.has(parameter) or not eq(component, origin + parameter * step)
        for component, origin, step in builtins.zip(parametrization, point, direction)
    ):
        return None
    return point, direction


def same_parametric_line(
    left: VectorInput,
    right: VectorInput,
    *,
    parameter: Variable,
    exact: bool = False,
) -> bool:
    """Return whether two affine parametrizations describe the same line.

    Each component is sympified, and affine structure is validated exactly.
    Direction and offset comparisons try exact symbolic equality first. By
    default, unresolved comparisons use :func:`plutil.equivalence.check_numeric`
    over the real domain of every free symbol, making the result a grading
    heuristic. Pass ``exact=True`` to decline unresolved comparisons instead
    of sampling. This option does not change the zero-direction rule: a
    symbolic direction is rejected only when all components are provably zero.

    Both parametrizations must be nonempty, have the same dimension, be affine
    in ``parameter``, and have a nonzero direction. Their directions may differ
    by any nonzero scaling, including reversal, and their parameter-zero points
    may differ by a shift along the line.

    ``parameter`` may be a variable name or a plain :class:`sympy.Symbol`; no
    assumptions such as ``real=True`` are required. Mismatched dimensions,
    nonlinear components, and zero directions return ``False``.

    Raises:
        TypeError: If a component cannot be parsed to a SymPy expression.
    """
    parameter_symbol = var_to_symbol(parameter)

    left_line = _sympify_vector(left)
    right_line = _sympify_vector(right)
    if not _same_nonzero_dimension(left_line, right_line):
        return False
    if any(
        component.has(sp.nan, sp.oo, -sp.oo, sp.zoo)
        for component in (*left_line, *right_line)
    ):
        return False

    left_parts = _affine_line_parts(
        left_line,
        parameter_symbol,
    )
    right_parts = _affine_line_parts(
        right_line,
        parameter_symbol,
    )
    if left_parts is None or right_parts is None:
        return False

    left_point, left_direction = left_parts
    right_point, right_direction = right_parts
    compare = eq if exact else _broadly_equivalent
    if not _are_parallel(
        left_direction,
        right_direction,
        compare=compare,
    ):
        return False

    offset = tuple(
        left_component - right_component
        for left_component, right_component in builtins.zip(left_point, right_point)
    )
    return _is_zero_vector(
        offset,
        compare=compare,
    ) or _are_parallel(
        offset,
        right_direction,
        compare=compare,
    )


def _coordinate_symbols(
    variables: OneOrMore[Variable] | None, dimension: int = 3
) -> tuple[sp.Symbol, ...]:
    if variables is None:
        variables = (
            _CARTESIAN_AXIS_NAMES[:dimension]
            if dimension <= len(_CARTESIAN_AXIS_NAMES)
            else tuple(f"x{i}" for i in range(1, dimension + 1))
        )
    normalized: Iterable[Variable] = _normalize_one_or_more(variables)
    symbols = tuple(map(var_to_symbol, normalized))
    if not symbols or len({symbol.name for symbol in symbols}) != len(symbols):
        raise ValueError("variables must contain distinct coordinate symbols")
    return symbols


def _require_finite_geometry(components: Vector) -> None:
    if any(component.has(sp.nan, sp.oo, -sp.oo, sp.zoo) for component in components):
        raise ValueError("geometry must have finite components")


def _exact_decimals(expression: sp.Expr) -> sp.Expr:
    decimals = expression.atoms(sp.Float)
    if not decimals:
        return expression
    # Treat each displayed decimal as an exact coefficient for rank and zero tests.
    return require_expr(
        expression.xreplace({value: sp.Rational(str(value)) for value in decimals})
    )


def _geometry_vector(value: Iterable[object]) -> Vector:
    return tuple(map(_exact_decimals, _sympify_vector(value)))


def _read_line(line: LineInput, parameter: Variable | None) -> _Line:
    first, second = line if len(line) == 2 else (None, None)
    if _is_vector_input(first) and _is_vector_input(second):
        if parameter is not None:
            raise ValueError("a point-direction line does not take an input parameter")
        point, direction = _geometry_vector(first), _geometry_vector(second)
    else:
        if parameter is None:
            raise ValueError("an affine line requires an input parameter")
        parametrization = _geometry_vector(line)
        _require_finite_geometry(parametrization)
        parts = _affine_line_parts(parametrization, var_to_symbol(parameter))
        if parts is None:
            raise ValueError("a line parametrization must be affine in its parameter")
        point, direction = parts

    if len(point) < 2 or len(point) != len(direction):
        raise ValueError(
            "a line requires a point and direction of equal dimension >= 2"
        )
    _require_finite_geometry((*point, *direction))
    if _is_zero_vector(direction, compare=eq):
        raise ValueError("a line requires a nonzero direction")
    return _Line(point, direction)


def _resolve_default_axes(
    expression: sp.Expr, coordinates: tuple[sp.Symbol, ...]
) -> tuple[sp.Symbol, ...]:
    names = {axis.name for axis in coordinates}
    found: dict[str, sp.Symbol] = {}
    for symbol in expression.free_symbols:
        if not isinstance(symbol, sp.Symbol):
            continue
        name = symbol.name
        if name in names:
            if found.setdefault(name, symbol) != symbol:
                raise ValueError(
                    f"multiple plane symbols share the coordinate name {name!r}"
                )
        elif name in _CARTESIAN_AXIS_NAMES or re.fullmatch(r"x[1-9][0-9]*", name):
            raise ValueError(
                f"plane variable {name!r} is outside the default axes. Pass variables= explicitly."
            )
    return tuple(found.get(axis.name, axis) for axis in coordinates)


def _read_plane(
    plane: _PlaneInput, coordinates: tuple[sp.Symbol, ...], *, use_default_axes: bool
) -> _Plane:
    expression = (
        _exact_decimals(require_expr(plane.lhs))
        - _exact_decimals(require_expr(plane.rhs))
        if isinstance(plane, sp.Equality)
        else _exact_decimals(_input_to_expr(plane))
    )
    _require_finite_geometry((expression,))
    if use_default_axes:
        coordinates = _resolve_default_axes(expression, coordinates)
    try:
        polynomial = sp.Poly(sp.simplify(expression), *coordinates)
    except PolynomialError as exc:
        raise ValueError("a plane equation must be affine in its coordinates") from exc
    if polynomial.total_degree() != 1:
        raise ValueError("a plane equation must be affine with a nonzero normal")
    normal = tuple(polynomial.coeff_monomial(symbol) for symbol in coordinates)
    return _Plane(expression, normal, polynomial.coeff_monomial(1))


def _linear_solution(
    equations: Vector, variables: tuple[sp.Symbol, ...]
) -> Vector | None:
    coefficients, constants = sp.linear_eq_to_matrix(equations, variables)
    reduced, pivots = coefficients.row_join(constants).rref(
        iszerofunc=lambda value: eq(value, sp.S.Zero)
    )
    n = len(variables)
    if n in pivots:
        return None

    free = tuple(i for i in range(n) if i not in pivots)
    solution: list[sp.Expr] = list(variables)
    for row, column in enumerate(pivots):
        terms = (
            reduced[row, i] * variables[i]
            for i in free
            if not eq(reduced[row, i], sp.S.Zero)
        )
        solution[column] = reduced[row, n] - sum(terms, start=sp.S.Zero)
    return tuple(solution)


def _intersect_lines(
    left: _Line, right: _Line
) -> tuple[_Line | Vector | None, _ParameterValues | None]:
    if len(left.point) != len(right.point):
        raise ValueError("intersecting lines must have the same dimension")
    left_parameter, right_parameter = sp.Dummy("left"), sp.Dummy("right")
    unknowns = (left_parameter, right_parameter)
    solution = _linear_solution(
        sub(left.at(left_parameter), right.at(right_parameter)), unknowns
    )
    if solution is None:
        return None, None
    if any(value.has(*unknowns) for value in solution):
        return left, None
    left_value, right_value = solution
    return left.at(left_value), (left_value, right_value)


def _intersect_line_plane(
    line: _Line, plane: _Plane
) -> tuple[_Line | Vector | None, sp.Expr | None]:
    if len(line.point) != len(plane.normal):
        raise ValueError("a line and plane must have the same dimension")
    offset = _dot_product(plane.normal, line.point) + plane.constant
    rate = _dot_product(plane.normal, line.direction)
    if eq(rate, sp.S.Zero):
        return (line if eq(offset, sp.S.Zero) else None), None
    value = -offset / rate
    return line.at(value), value


def _intersect_planes(
    left: _Plane, right: _Plane, coordinates: tuple[sp.Symbol, ...]
) -> _Line | _Flat | Vector | sp.Expr | None:
    if _parallel_directions(left.normal, right.normal):
        if all(
            eq(left.constant * b, right.constant * a)
            for a, b in builtins.zip(left.normal, right.normal)
        ):
            return left.expression
        return None

    unknowns = tuple(sp.Dummy(axis.name) for axis in coordinates)
    equations = (
        _dot_product(left.normal, unknowns) + left.constant,
        _dot_product(right.normal, unknowns) + right.constant,
    )
    if len(coordinates) == 3:
        direction = _cross_product(left.normal, right.normal)
        # Fix the first varying coordinate to obtain a unique trace anchor.
        index = next(i for i, value in enumerate(direction) if not eq(value, sp.S.Zero))
        point = _linear_solution((*equations, unknowns[index]), unknowns)
        if point is None:
            raise ValueError(
                "could not determine an anchor for the intersecting planes"
            )
        return _Line(point, direction)

    solution = _linear_solution(equations, unknowns)
    if solution is None:
        return None
    free = tuple(axis for axis in unknowns if any(item.has(axis) for item in solution))
    return _Flat(solution, free) if free else solution


def _output_parameters(
    components: Vector,
    dimension: int,
    parameter: OneOrMore[Variable] | None,
    *,
    placeholders: tuple[sp.Symbol, ...] = (),
) -> tuple[sp.Symbol, ...]:
    names = {
        symbol.name
        for component in components
        for symbol in component.free_symbols
        if isinstance(symbol, sp.Symbol) and symbol not in placeholders
    }
    supplied = (
        tuple(map(var_to_symbol, _normalize_one_or_more(parameter)))
        if parameter is not None
        else ()
    )
    if parameter is not None and len(supplied) not in (1, dimension):
        raise ValueError("provide one output parameter or one per free dimension")
    supplied_names = {symbol.name for symbol in supplied}
    if names & supplied_names or len(supplied_names) != len(supplied):
        raise ValueError(
            "output parameter names must be distinct from each other and the data"
        )
    if not supplied and "t" not in names:
        supplied = (sp.Symbol("t"),)
        supplied_names = {"t"}
    base = supplied[0].name if supplied else "t"
    numbered = (f"{base}{i}" for i in count(1))
    names.update(supplied_names)
    available = (sp.Symbol(name) for name in numbered if name not in names)
    return (*supplied, *islice(available, dimension - len(supplied)))


@overload
def intersection(
    left: _GeometryInput,
    right: _GeometryInput,
    *,
    parameters: tuple[Variable | None, Variable | None] = (None, None),
    variables: OneOrMore[Variable] | None = None,
    parameter: OneOrMore[Variable] | None = None,
    simplify: bool = True,
    details: Literal[False] = False,
) -> _IntersectionGeometry: ...
@overload
def intersection(
    left: _GeometryInput,
    right: _GeometryInput,
    *,
    parameters: tuple[Variable | None, Variable | None] = (None, None),
    variables: OneOrMore[Variable] | None = None,
    parameter: OneOrMore[Variable] | None = None,
    simplify: bool = True,
    details: Literal[True],
) -> IntersectionResult: ...
@overload
def intersection(
    left: _GeometryInput,
    right: _GeometryInput,
    *,
    parameters: tuple[Variable | None, Variable | None] = (None, None),
    variables: OneOrMore[Variable] | None = None,
    parameter: OneOrMore[Variable] | None = None,
    simplify: bool = True,
    details: bool,
) -> _IntersectionGeometry | IntersectionResult: ...
def intersection(
    left: _GeometryInput,
    right: _GeometryInput,
    *,
    parameters: tuple[Variable | None, Variable | None] = (None, None),
    variables: OneOrMore[Variable] | None = None,
    parameter: OneOrMore[Variable] | None = None,
    simplify: bool = True,
    details: bool = False,
) -> _IntersectionGeometry | IntersectionResult:
    """Intersect two lines, a line and a plane, or two planes.

    Supply a line as ``(point, direction)`` or as a componentwise affine
    parametrization. For the latter, name its variable in ``parameters`` in
    operand order. Use ``None`` for point-direction lines and planes. A plane
    is an affine zero-level expression or a SymPy equality in ``variables``.
    Operands must have matching dimensions. The default variables follow the
    line's dimension for a line and a plane, or are ``(x, y, z)`` for two planes.

    Return a point or parametrized affine flat as a tuple, the left zero-level
    expression for coincident planes, or ``None`` for an empty intersection.
    ``parameter`` names the output variables. Supply one per free dimension
    or give the first one and let the remaining names be numbered from it.
    The default names are ``t``, ``t1``, and so on, skipping names in the data.
    Pass ``details=True``
    for an :class:`IntersectionResult` with the kind and input parameter values.
    ``simplify=False`` skips final output simplification. Symbolic coefficients
    give a generic result, which may change at special values of the symbols.

    Raises:
        ValueError: If the geometry, parameters, or variables are invalid.
        TypeError: If an operand or its components cannot be parsed.
    """
    left_parameter, right_parameter = parameters
    left_operand = _read_operand(left, left_parameter)
    right_operand = _read_operand(right, right_parameter)

    values = None
    if isinstance(left_operand, _Line) and isinstance(right_operand, _Line):
        geometry, values = _intersect_lines(left_operand, right_operand)
    else:
        line = left_operand if isinstance(left_operand, _Line) else right_operand
        dimension = len(line.point) if isinstance(line, _Line) else 3
        axes = _coordinate_symbols(variables, dimension)
        use_default_axes = variables is None
        if isinstance(left_operand, _Line):
            surface = _read_plane(
                cast(_PlaneInput, right_operand),
                axes,
                use_default_axes=use_default_axes,
            )
            geometry, value = _intersect_line_plane(left_operand, surface)
            if value is not None:
                values = (value, None)
        elif isinstance(right_operand, _Line):
            surface = _read_plane(left_operand, axes, use_default_axes=use_default_axes)
            geometry, value = _intersect_line_plane(right_operand, surface)
            if value is not None:
                values = (None, value)
        else:
            geometry = _intersect_planes(
                _read_plane(left_operand, axes, use_default_axes=use_default_axes),
                _read_plane(right_operand, axes, use_default_axes=use_default_axes),
                axes,
            )

    if isinstance(geometry, _Line):
        kind = "line"
        (symbol,) = _output_parameters(
            (*geometry.point, *geometry.direction), 1, parameter
        )
        result = tuple(_finish(item, simplify) for item in geometry.at(symbol))
    elif isinstance(geometry, _Flat):
        kind = "flat"
        symbols = _output_parameters(
            geometry.components,
            len(geometry.variables),
            parameter,
            placeholders=geometry.variables,
        )
        substitutions = dict(builtins.zip(geometry.variables, symbols))
        result = tuple(
            _finish(require_expr(item.xreplace(substitutions)), simplify)
            for item in geometry.components
        )
    elif isinstance(geometry, sp.Expr):
        kind = "plane"
        result = _finish(geometry, simplify)
    elif geometry is None:
        kind = "empty"
        result = None
    else:
        kind = "point"
        result = tuple(_finish(item, simplify) for item in geometry)

    if not details:
        return result
    if values is not None and simplify:
        first, second = values
        values = (
            _finish(first, simplify) if first is not None else None,
            _finish(second, simplify) if second is not None else None,
        )
    return IntersectionResult(kind, result, values)


def _read_operand(
    geometry: _GeometryInput, parameter: Variable | None
) -> _Line | _PlaneInput:
    if isinstance(geometry, (Sequence, sp.Tuple)):
        return _read_line(geometry, parameter)
    if parameter is not None:
        raise ValueError("a plane does not take an input parameter")
    return geometry


def _normal_from_directions(directions: Sequence[Vector], dimension: int) -> Vector:
    if len(directions) != dimension - 1 or any(
        len(row) != dimension for row in directions
    ):
        raise ValueError(
            "a plane in n dimensions requires n - 1 directions of dimension n"
        )
    _require_finite_geometry(
        tuple(component for row in directions for component in row)
    )
    if dimension == 1:
        return (sp.S.One,)
    if dimension == 3:
        return _cross_product(*directions)
    matrix = sp.Matrix(directions)
    # Signed minors generalize the ordered cross product to n - 1 directions.
    rows = range(dimension - 1)
    return tuple(
        (-1) ** i * matrix.extract(rows, [j for j in range(dimension) if j != i]).det()
        for i in range(dimension)
    )


def _plane_from_lines(left: _Line, right: _Line) -> tuple[Vector, Vector]:
    dimension = len(left.point)
    if dimension != len(right.point):
        raise ValueError("lines that define a plane must have the same dimension")
    directions = (left.direction, right.direction, sub(right.point, left.point))
    # Pivot columns of the transpose index independent original directions.
    _, pivots = sp.Matrix(directions).T.rref(
        iszerofunc=lambda value: eq(value, sp.S.Zero)
    )
    if len(pivots) != dimension - 1:
        raise ValueError("the two lines must span a unique hyperplane")
    return left.point, _normal_from_directions(
        tuple(directions[i] for i in pivots), dimension
    )


@overload
def plane(
    point: VectorInput,
    *,
    normal: VectorInput,
    variables: OneOrMore[Variable] | None = None,
    form: _PlaneForm = "implicit",
    simplify: bool = True,
) -> _PlaneOutput: ...
@overload
def plane(
    point: VectorInput,
    *,
    directions: Sequence[VectorInput],
    variables: OneOrMore[Variable] | None = None,
    form: _PlaneForm = "implicit",
    simplify: bool = True,
) -> _PlaneOutput: ...
@overload
def plane(
    *,
    through: Sequence[VectorInput],
    variables: OneOrMore[Variable] | None = None,
    form: _PlaneForm = "implicit",
    simplify: bool = True,
) -> _PlaneOutput: ...
@overload
def plane(
    *,
    lines: tuple[LineInput, LineInput],
    parameters: tuple[Variable | None, Variable | None] = (None, None),
    variables: OneOrMore[Variable] | None = None,
    form: _PlaneForm = "implicit",
    simplify: bool = True,
) -> _PlaneOutput: ...
def plane(
    point: VectorInput | None = None,
    *,
    normal: VectorInput | None = None,
    directions: Sequence[VectorInput] | None = None,
    through: Sequence[VectorInput] | None = None,
    lines: tuple[LineInput, LineInput] | None = None,
    parameters: tuple[Variable | None, Variable | None] = (None, None),
    variables: OneOrMore[Variable] | None = None,
    form: _PlaneForm = "implicit",
    simplify: bool = True,
) -> _PlaneOutput:
    """Construct an (n - 1)-dimensional hyperplane in n coordinates.

    Use ``plane(point, normal=normal)``, ``plane(point, directions=directions)``
    with n - 1 independent directions, ``plane(through=points)`` with n
    affinely independent points, or ``plane(lines=(left, right))`` when the
    two lines span a hyperplane. For affine line tuples, supply ``parameters``
    as in :func:`intersection`.

    Return a zero-level expression by default, a SymPy equality with
    ``form="equation"``, or the normal vector with ``form="normal"``. The
    normal keeps its original scale. ``variables`` sets the coordinate
    symbols and defaults to the first n of ``(x, y, z)`` for n <= 3, or
    ``(x1, ..., xn)`` for n >= 4. ``simplify=False`` skips final simplification.

    Raises:
        ValueError: If the inputs do not define a unique plane.
        TypeError: If an input or its components cannot be parsed.
    """
    if sum(value is not None for value in (point, through, lines)) != 1:
        raise ValueError("provide exactly one of point, through, or lines")
    if lines is None and parameters != (None, None):
        raise ValueError("parameters can only be used with lines")
    if point is None and (normal is not None or directions is not None):
        raise ValueError("normal and directions require a point")

    if point is not None:
        anchor = _geometry_vector(point)
        if normal is not None and directions is None:
            perpendicular = _geometry_vector(normal)
        elif directions is not None and normal is None:
            perpendicular = _normal_from_directions(
                tuple(map(_geometry_vector, directions)), len(anchor)
            )
        else:
            raise ValueError("a point requires exactly one of normal or directions")
    elif through is not None:
        if not through:
            raise ValueError("provide n points to define a plane in n dimensions")
        anchor, *other_points = map(_geometry_vector, through)
        if len(through) != len(anchor) or any(
            len(other) != len(anchor) for other in other_points
        ):
            raise ValueError("provide n points of dimension n to define a plane")
        perpendicular = _normal_from_directions(
            tuple(sub(other, anchor) for other in other_points), len(anchor)
        )
    else:
        assert lines is not None
        left, right = (
            _read_line(line, parameter)
            for line, parameter in builtins.zip(lines, parameters, strict=True)
        )
        anchor, perpendicular = _plane_from_lines(left, right)

    if not _same_nonzero_dimension(anchor, perpendicular):
        raise ValueError(
            "a plane requires a nonempty point and normal of equal dimension"
        )
    axes = _coordinate_symbols(variables, len(anchor))
    if len(axes) != len(anchor):
        raise ValueError(
            "the number of variables must match the dimension of the plane"
        )
    _require_finite_geometry((*anchor, *perpendicular))
    if _is_zero_vector(perpendicular, compare=eq):
        raise ValueError("inputs do not define a plane with a nonzero normal")
    names = {axis.name for axis in axes}
    if any(
        isinstance(symbol, sp.Symbol) and symbol.name in names
        for component in (*anchor, *perpendicular)
        for symbol in component.free_symbols
    ):
        raise ValueError("coordinate symbols must be distinct from the plane data")

    if form == "normal":
        return tuple(_finish(item, simplify) for item in perpendicular)
    expression = _finish(dot(perpendicular, sub(axes, anchor)), simplify)
    if form == "implicit":
        return expression
    if form == "equation":
        return cast(sp.Equality, sp.Eq(expression, 0, evaluate=False))
    raise ValueError(f"unknown plane form: {form!r}")
