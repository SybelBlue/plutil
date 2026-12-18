"""Symbolic operations for vectors, affine parametric lines, and planes.

The relationship predicates in this module use direction-oriented semantics:
the zero vector is neither parallel nor orthogonal to another vector. Empty
component sequences are not treated as vectors.
"""

from __future__ import annotations

import builtins
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce, wraps
from itertools import combinations, count, islice, repeat
from typing import Literal, TypeIs, cast, overload
from warnings import deprecated as _deprecated

import prairielearn as pl
import sympy as sp
from sympy.polys.polyerrors import PolynomialError

from ._compat import _set_alias_target
from .common import (
    ExprInput,
    ExprLike,
    OneOrMore,
    Variable,
    _finish,
    _input_to_expr,
    _normalize_one_or_more,
    eq,
    require_expr,
    var_to_symbol,
)
from .equivalence import check_numeric

type Vector = tuple[sp.Expr, ...]
type VectorLike = Sequence[ExprLike] | sp.Tuple
"""A native or SymPy tuple/sequence of expression values."""
type VectorInput = Sequence[ExprInput] | sp.Tuple
"""A native or SymPy vector whose components may be symbolic JSON."""
type _IndexedRow = tuple[int, *tuple[sp.Expr, ...]]
type _ExpressionComparison = Callable[[sp.Expr, sp.Expr], bool]
type LineInput = VectorInput | Sequence[VectorInput]
"""An affine parametrization or a pair of point and direction vectors."""
type _PlaneInput = ExprInput | sp.Equality
type _GeometryInput = LineInput | _PlaneInput
type _PlaneForm = Literal["implicit", "equation", "normal"]
type _PlaneOutput = sp.Expr | sp.Equality | Vector
type _IntersectionGeometry = Vector | sp.Expr | None
type _ParameterValues = tuple[sp.Expr | None, sp.Expr | None]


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


def _validate_dimension(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be a Python integer")
    if n <= 0:
        raise ValueError("n must be positive")


def _is_vector_input(value: object) -> TypeIs[VectorInput]:
    return isinstance(value, (Sequence, sp.Tuple)) and not isinstance(
        value, (str, bytes, bytearray)
    )


@overload
def vec(vector: Iterable[ExprInput] | sp.Tuple, /) -> Vector: ...
@overload
def vec(first: ExprInput, /, *components: ExprInput) -> Vector: ...
@overload
def vec(value: ExprInput | Iterable[ExprInput] | sp.Tuple, /, *, n: int) -> Vector: ...
def vec(
    first: ExprInput | Iterable[ExprInput] | sp.Tuple,
    /,
    *components: ExprInput,
    n: int | None = None,
) -> Vector:
    """Construct a vector from an iterable, individual components, or a scalar.

    ``vec(iterable)`` consumes a finite iterable of components.
    ``vec(iterable, n=3)`` takes the first three components, which also works
    with infinite iterables such as :func:`plutil.rand.factory` results.
    ``vec(1, x, 3)`` returns ``(1, x, 3)`` with sympified components.
    ``vec(x, n=3)`` repeats ``x`` to return ``(x, x, x)``. Components accept
    parsed expressions and serialized PrairieLearn symbolic inputs.

    Raises:
        TypeError: If a component cannot be parsed to a SymPy expression,
            ``n`` is not a Python integer or is a boolean, or extra positional
            components are supplied with an iterable or with ``n``.
        ValueError: If an iterable is empty, has fewer than ``n`` components,
            or ``n`` is not positive.
    """
    if n is not None:
        _validate_dimension(n)

    # Serialized symbolic inputs are mappings and represent scalar components.
    if isinstance(first, (Iterable, sp.Tuple)) and not isinstance(
        first, (sp.Expr, Mapping, str, bytes, bytearray)
    ):
        if components:
            raise TypeError("a vector input must be the only argument to vec")
        vector = _sympify_vector(islice(first, n))
        if n is not None and len(vector) < n:
            raise ValueError(f"vec requires at least {n} components when n is supplied")
        if not vector:
            raise ValueError("vec requires at least one component")
        return vector

    if n is None:
        return _sympify_vector((first, *components))

    if components:
        raise TypeError("vec with n requires exactly one component")
    return _sympify_vector((first,)) * n


def zero(n: int) -> Vector:
    """Return an ``n``-dimensional tuple of zeros.

    Raises:
        TypeError: If ``n`` is not a Python integer or is a boolean.
        ValueError: If ``n`` is not positive.
    """
    _validate_dimension(n)
    return vec(0) * n


def one(n: int) -> Vector:
    """Return an ``n``-dimensional tuple of ones.

    Raises:
        TypeError: If ``n`` is not a Python integer or is a boolean.
        ValueError: If ``n`` is not positive.
    """
    _validate_dimension(n)
    return vec(1) * n


def basis(i: int, *, n: int) -> Vector:
    """Return standard basis vector ``i`` in ``n`` dimensions.

    The index is zero-based: ``basis(0, n=3)`` returns ``(1, 0, 0)``.
    Components are SymPy zeros except for a SymPy one at index ``i``.

    Raises:
        TypeError: If ``n`` or ``i`` is not a Python integer or is a boolean.
        ValueError: If ``n`` is not positive or ``i`` is outside ``[0, n)``.
    """
    _validate_dimension(n)
    if isinstance(i, bool) or not isinstance(i, int):
        raise TypeError("i must be a Python integer")
    if not 0 <= i < n:
        raise ValueError("i must satisfy 0 <= i < n")
    return tuple(sp.S.One if j == i else sp.S.Zero for j in range(n))


def _sympify_vector(vector: Iterable[object]) -> Vector:
    return tuple(_input_to_expr(pl.from_json(component)) for component in vector)


@overload
def zip(
    *vecs: ExprInput | VectorInput,
    with_: None = None,
    with_index: Literal[False] = False,
) -> tuple[Vector, ...]: ...
@overload
def zip(
    *vecs: ExprInput | VectorInput,
    with_: None = None,
    with_index: Literal[True],
) -> tuple[_IndexedRow, ...]: ...
@overload
def zip(
    *vecs: ExprInput | VectorInput,
    with_: None = None,
    with_index: bool,
) -> tuple[Vector, ...] | tuple[_IndexedRow, ...]: ...
@overload
def zip[Result](
    *vecs: ExprInput | VectorInput,
    with_: Callable[..., Result],
    with_index: bool = False,
) -> tuple[Result, ...]: ...
def zip[Result](
    *vecs: ExprInput | VectorInput,
    with_: Callable[..., Result] | None = None,
    with_index: bool = False,
) -> tuple[Vector, ...] | tuple[_IndexedRow, ...] | tuple[Result, ...]:
    """Combine corresponding components of vectors and broadcast scalars.

    With ``with_``, call it as ``with_(a, b, ...)`` for each component position
    and return its results in a tuple. The arguments are SymPy expressions in
    operand order. With the default ``None``, return the component groups as
    tuples. Scalar-only inputs form one group, and no inputs return ``()``.

    With ``with_index=True``, prepend the zero-based Python integer index to
    each group or pass it as the first argument to ``with_``.

    Raises:
        ValueError: If a vector is empty or vector dimensions differ.
    """
    dimensions = {len(value) for value in vecs if _is_vector_input(value)}
    if 0 in dimensions or len(dimensions) > 1:
        raise ValueError("zip requires nonempty vectors of equal dimension")
    dimension = next(iter(dimensions), 1)

    columns = (
        _sympify_vector(value)
        if _is_vector_input(value)
        else repeat(_input_to_expr(pl.from_json(value)), dimension)
        for value in vecs
    )
    groups = builtins.zip(*columns, strict=True)
    if with_index:
        indexed_groups = enumerate(groups)
        if with_ is None:
            return tuple((index, *group) for index, group in indexed_groups)
        return tuple(with_(index, *group) for index, group in indexed_groups)
    if with_ is None:
        return tuple(groups)
    return tuple(with_(*group) for group in groups)


def add(first: ExprInput | VectorInput, /, *rest: ExprInput | VectorInput) -> Vector:
    """Add operands componentwise with scalar broadcasting as in :func:`zip`."""
    return zip(first, *rest, with_=lambda *components: reduce(operator.add, components))


def sub(first: ExprInput | VectorInput, /, *rest: ExprInput | VectorInput) -> Vector:
    """Subtract operands componentwise from left to right, broadcasting scalars."""
    return zip(first, *rest, with_=lambda *components: reduce(operator.sub, components))


def mul(first: ExprInput | VectorInput, /, *rest: ExprInput | VectorInput) -> Vector:
    """Multiply operands componentwise with scalar broadcasting as in :func:`zip`."""
    return zip(first, *rest, with_=lambda *components: reduce(operator.mul, components))


def div(first: ExprInput | VectorInput, /, *rest: ExprInput | VectorInput) -> Vector:
    """Divide operands componentwise from left to right, broadcasting scalars."""
    return zip(
        first, *rest, with_=lambda *components: reduce(operator.truediv, components)
    )


def _is_zero_vector(
    vector: Vector,
    *,
    compare: _ExpressionComparison = eq,
) -> bool:
    return bool(vector) and all(compare(component, sp.S.Zero) for component in vector)


def _same_nonzero_dimension(
    left: Vector,
    right: Vector,
) -> bool:
    return bool(left) and len(left) == len(right)


def _dot_product(
    left: Vector,
    right: Vector,
) -> sp.Expr:
    return sum(
        (
            left_component * right_component
            for left_component, right_component in builtins.zip(left, right)
        ),
        start=sp.S.Zero,
    )


def dot(
    left: VectorInput,
    right: VectorInput,
) -> sp.Expr:
    """Return the symbolic dot product of two vectors.

    Components are sympified. Both vectors must be nonempty and have the same
    dimension.

    Raises:
        ValueError: If the vectors are empty or have different dimensions.
    """
    left_vector = _sympify_vector(left)
    right_vector = _sympify_vector(right)
    if not _same_nonzero_dimension(left_vector, right_vector):
        raise ValueError("dot product requires nonempty vectors of equal dimension")
    return _dot_product(left_vector, right_vector)


def _projection_products(v: Vector, onto: Vector) -> tuple[sp.Expr, sp.Expr]:
    if not _same_nonzero_dimension(v, onto):
        raise ValueError("projection requires nonempty vectors of equal dimension")
    squared_length = _dot_product(onto, onto)
    if eq(squared_length, sp.S.Zero):
        raise ValueError(
            "projection direction must have a nonzero dot product with itself"
        )
    return _dot_product(v, onto), squared_length


def project(v: VectorInput, onto: VectorInput) -> Vector:
    """Return the orthogonal projection of ``v`` onto the direction ``onto``.

    Multiply ``onto`` by ``dot(v, onto) / dot(onto, onto)``. The dot products
    use the same bilinear convention as :func:`dot`.

    Raises:
        ValueError: If either vector is empty, their dimensions differ, or
            ``dot(onto, onto)`` is zero.
    """
    direction = _sympify_vector(onto)
    product, squared_length = _projection_products(_sympify_vector(v), direction)
    scale = product / squared_length
    return tuple(scale * component for component in direction)


def along(v: VectorInput, onto: VectorInput) -> sp.Expr:
    """Return the signed scalar projection of ``v`` along ``onto``.

    Compute ``dot(v, onto) / sqrt(dot(onto, onto))``. For real vectors, the
    result changes sign when the direction is reversed.

    Raises:
        ValueError: If either vector is empty, their dimensions differ, or
            ``dot(onto, onto)`` is zero.
    """
    product, squared_length = _projection_products(
        _sympify_vector(v), _sympify_vector(onto)
    )
    return product / sp.sqrt(squared_length)


def reject(v: VectorInput, onto: VectorInput) -> Vector:
    """Return the component of ``v`` perpendicular to the direction ``onto``.

    Subtract :func:`project` from ``v``, with the same dimension and direction
    requirements.
    """
    return sub(v, project(v, onto))


def away(v: VectorInput, onto: VectorInput) -> sp.Expr:
    """Return the Euclidean norm of the perpendicular component of ``v``.

    For real vectors, this is the distance from ``v`` to the line spanned by
    ``onto``. The same dimension and direction requirements as :func:`reject`
    apply.
    """
    return norm(reject(v, onto))


def norm(v: VectorInput, *, n: ExprLike = 2, evaluate: bool = True) -> sp.Expr:
    """Return the symbolic ``n``-norm of a nonempty vector.

    The default is the Euclidean norm. For a real order ``n >= 1``, the
    norm is the ``n``th root of the sum of the component magnitudes raised
    to ``n``. With ``n=sp.oo``, it is the largest component magnitude.

    The result is simplified by default. Set ``evaluate=False`` to keep
    the norm formula unevaluated.

    Raises:
        ValueError: If ``v`` is empty or the order is outside the supported range.
    """
    vector = _sympify_vector(v)
    if not vector:
        raise ValueError("norm requires a nonempty vector")

    order = _input_to_expr(n)
    magnitudes = (sp.Abs(component, evaluate=evaluate) for component in vector)
    if order is sp.oo:
        result = sp.Max(*magnitudes, evaluate=evaluate)
    else:
        if (order - 1).is_nonnegative is not True:
            raise ValueError("norm order must be a real number at least 1 or sp.oo")
        total = sp.Add(
            *(sp.Pow(magnitude, order, evaluate=evaluate) for magnitude in magnitudes),
            evaluate=evaluate,
        )
        result = sp.Pow(total, sp.S.One / order, evaluate=evaluate)
    return _finish(result, simplify=evaluate)


def _cross_product(
    left: Vector,
    right: Vector,
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def cross(
    left: VectorInput,
    right: VectorInput,
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Return the symbolic cross product of two three-dimensional vectors.

    Components are sympified. As with SymPy's matrix cross product, this helper
    is defined only in three dimensions.

    Raises:
        ValueError: If either vector is not three-dimensional.
    """
    left_vector = _sympify_vector(left)
    right_vector = _sympify_vector(right)
    if len(left_vector) != 3 or len(right_vector) != 3:
        raise ValueError("cross product requires two three-dimensional vectors")
    return _cross_product(left_vector, right_vector)


def perp(v: VectorInput) -> Vector:
    """Return a perpendicular vector of the same dimension as ``v``.
    A zero input returns a zero vector.

    Raises:
        ValueError: If ``v`` is empty or is a nonzero one-dimensional vector.
    """
    vector = _sympify_vector(v)
    n = len(vector)
    if not n:
        raise ValueError("perp requires a nonempty vector")

    for i, component in enumerate(vector):
        if component.is_zero is False:
            break
    else:
        i = next(
            (
                index
                for index, component in enumerate(vector)
                if component.is_zero is None and not eq(component, sp.S.Zero)
            ),
            None,
        )
        if i is None:
            return zero(n)

    if n == 1:
        raise ValueError("perp requires at least two components for a nonzero vector")

    j = i if i else 1
    result: list[sp.Expr] = [sp.S.Zero] * n
    result[0], result[j] = -vector[j], vector[0]
    return tuple(result)


def normal(surface: ExprInput, *, at: VectorInput | None = None) -> Vector:
    """Return a normal vector to an implicit level surface.

    The result is the gradient of ``surface``, with components ordered by
    SymPy's canonical ordering of its free symbols. If ``at`` is supplied, its
    coordinates are substituted in that same order.

    Raises:
        ValueError: If ``surface`` has no variables or ``at`` has the wrong
            dimension.
    """
    expression = _input_to_expr(surface)
    variables = tuple(sorted(expression.free_symbols, key=lambda item: item.sort_key()))
    if not variables:
        raise ValueError("surface must contain at least one variable")

    result = tuple(
        require_expr(sp.diff(expression, variable)) for variable in variables
    )
    if at is None:
        return result

    point = _sympify_vector(at)
    if len(point) != len(variables):
        raise ValueError("point dimension must match the surface variables")
    substitutions = tuple(builtins.zip(variables, point))
    return tuple(
        require_expr(component.subs(substitutions, simultaneous=True))
        for component in result
    )


def is_zero(vector: VectorInput) -> bool:
    """Return whether ``vector`` is a nonempty zero vector.

    Components are sympified and compared with zero using :func:`plutil.eq`.
    An empty component sequence is not considered a vector and returns
    ``False``.
    """
    return _is_zero_vector(_sympify_vector(vector))


def _have_valid_directions(vectors: tuple[Vector, ...]) -> bool:
    dimension = len(vectors[0])
    return (
        dimension > 0
        and all(len(vector) == dimension for vector in vectors)
        and not any(_is_zero_vector(vector) for vector in vectors)
    )


def _parallel_directions(left: Vector, right: Vector) -> bool:
    if len(left) == 3:
        return _is_zero_vector(_cross_product(left, right))
    return all(
        eq(left[i] * right[j], left[j] * right[i])
        for i in range(len(left))
        for j in range(i + 1, len(left))
    )


def are_parallel(
    left: VectorInput,
    right: VectorInput,
    *vectors: VectorInput,
) -> bool:
    """Return whether two or more vectors are pairwise parallel.

    All vectors must be nonempty, nonzero, and have the same dimension.
    Parallel and antiparallel vectors are accepted. A zero vector or invalid
    dimensions return ``False``.
    """
    directions = tuple(_sympify_vector(vector) for vector in (left, right, *vectors))
    return _have_valid_directions(directions) and all(
        _parallel_directions(first, second)
        for first, second in combinations(directions, 2)
    )


def are_orthogonal(
    left: VectorInput,
    right: VectorInput,
    *vectors: VectorInput,
) -> bool:
    """Return whether two or more vectors are pairwise orthogonal.

    All vectors must be nonempty, nonzero, and have the same dimension.
    A zero vector or invalid dimensions return ``False``.
    """
    directions = tuple(_sympify_vector(vector) for vector in (left, right, *vectors))
    return _have_valid_directions(directions) and all(
        eq(_dot_product(first, second), 0)
        for first, second in combinations(directions, 2)
    )


@wraps(are_orthogonal)
def is_perp(
    left: VectorInput,
    right: VectorInput,
    *vectors: VectorInput,
) -> bool:
    return are_orthogonal(left, right, *vectors)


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
    if any(
        not eq(sp.diff(component, parameter, 2), sp.S.Zero)
        for component in parametrization
    ):
        return None

    point = tuple(component.subs(parameter, 0) for component in parametrization)
    direction = tuple(sp.diff(component, parameter) for component in parametrization)
    return point, direction


def same_parametric_line(
    left: VectorInput,
    right: VectorInput,
    *,
    parameter: Variable,
) -> bool:
    """Return whether two affine parametrizations describe the same line.

    Each component is sympified, and affine structure is validated exactly.
    Direction and offset comparisons try exact symbolic equality first, then
    use :func:`plutil.equivalence.check_numeric` over the real domain of every free
    symbol. This fallback makes the result a grading heuristic rather than a
    proof of equivalence.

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
    if not _are_parallel(
        left_direction,
        right_direction,
        compare=_broadly_equivalent,
    ):
        return False

    offset = tuple(
        left_component - right_component
        for left_component, right_component in builtins.zip(left_point, right_point)
    )
    return _is_zero_vector(
        offset,
        compare=_broadly_equivalent,
    ) or _are_parallel(
        offset,
        right_direction,
        compare=_broadly_equivalent,
    )


def _coordinate_symbols(
    variables: OneOrMore[Variable] | None, dimension: int = 3
) -> tuple[sp.Symbol, ...]:
    if variables is None:
        variables = (
            ("x", "y", "z")[:dimension]
            if dimension <= 3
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


def _read_line(line: LineInput, parameter: Variable | None) -> _Line:
    first, second = line if len(line) == 2 else (None, None)
    if _is_vector_input(first) and _is_vector_input(second):
        if parameter is not None:
            raise ValueError("a point-direction line does not take an input parameter")
        point, direction = _sympify_vector(first), _sympify_vector(second)
    else:
        if parameter is None:
            raise ValueError("an affine line requires an input parameter")
        parametrization = _sympify_vector(line)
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
    if _is_zero_vector(direction):
        raise ValueError("a line requires a nonzero direction")
    return _Line(point, direction)


def _read_plane(plane: _PlaneInput, coordinates: tuple[sp.Symbol, ...]) -> _Plane:
    expression = (
        require_expr(plane.lhs) - require_expr(plane.rhs)
        if isinstance(plane, sp.Equality)
        else _input_to_expr(plane)
    )
    _require_finite_geometry((expression,))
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
    solutions = sp.linsolve(tuple(sp.simplify(item) for item in equations), variables)
    if isinstance(solutions, sp.FiniteSet):
        solution = next(iter(solutions), None)
        if isinstance(solution, sp.Tuple):
            return tuple(require_expr(component) for component in solution)
    return None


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
        if isinstance(left_operand, _Line):
            surface = _read_plane(cast(_PlaneInput, right_operand), axes)
            geometry, value = _intersect_line_plane(left_operand, surface)
            if value is not None:
                values = (value, None)
        elif isinstance(right_operand, _Line):
            surface = _read_plane(left_operand, axes)
            geometry, value = _intersect_line_plane(right_operand, surface)
            if value is not None:
                values = (None, value)
        else:
            geometry = _intersect_planes(
                _read_plane(left_operand, axes), _read_plane(right_operand, axes), axes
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
        anchor = _sympify_vector(point)
        if normal is not None and directions is None:
            perpendicular = _sympify_vector(normal)
        elif directions is not None and normal is None:
            perpendicular = _normal_from_directions(
                tuple(map(_sympify_vector, directions)), len(anchor)
            )
        else:
            raise ValueError("a point requires exactly one of normal or directions")
    elif through is not None:
        if not through:
            raise ValueError("provide n points to define a plane in n dimensions")
        anchor, *other_points = map(_sympify_vector, through)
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
    if _is_zero_vector(perpendicular):
        raise ValueError("inputs do not define a plane with a nonzero normal")
    if any(component.has(*axes) for component in (*anchor, *perpendicular)):
        raise ValueError("coordinate symbols must be distinct from the plane data")

    if form == "normal":
        return tuple(_finish(item, simplify) for item in perpendicular)
    expression = _finish(dot(perpendicular, sub(axes, anchor)), simplify)
    if form == "implicit":
        return expression
    if form == "equation":
        return cast(sp.Equality, sp.Eq(expression, 0, evaluate=False))
    raise ValueError(f"unknown plane form: {form!r}")


def hat(v: VectorInput) -> Vector:
    """Return the unit vector in the direction of ``v``.

    Components are sympified. A zero vector is returned as a zero vector rather
    than producing undefined components.

    Raises:
        ValueError: If ``v`` is empty.
    """
    vector = _sympify_vector(v)
    if _is_zero_vector(vector):
        return vector
    magnitude = sp.sqrt(dot(vector, vector))
    return tuple(component / magnitude for component in vector)


def perphat(v: VectorInput) -> Vector:
    """Return a unit vector perpendicular to ``v``.

    Apply :func:`hat` to the result of :func:`perp`. A zero input returns a
    zero vector.
    """
    return hat(perp(v))


def crosshat(left: VectorInput, right: VectorInput) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Return the unit vector in the direction of ``left × right``.

    Apply :func:`hat` to the result of :func:`cross`. A zero cross product
    returns a zero vector.
    """
    return cast(tuple[sp.Expr, sp.Expr, sp.Expr], hat(cross(left, right)))


def projecthat(v: VectorInput, onto: VectorInput) -> Vector:
    """Normalize :func:`project`, preserving a zero projection as zero.

    Use :func:`along` for the signed scalar projection.
    """
    return hat(project(v, onto))


def rejecthat(v: VectorInput, onto: VectorInput) -> Vector:
    """Normalize :func:`reject`, preserving a zero remainder as zero.

    Use :func:`away` for the length of the perpendicular remainder.
    """
    return hat(reject(v, onto))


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
