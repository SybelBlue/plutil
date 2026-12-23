"""Vector inputs, arithmetic, projections, and direction predicates."""

from __future__ import annotations

import builtins
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import reduce, wraps
from itertools import combinations, islice, repeat
from typing import Literal, TypeIs, cast, overload

import prairielearn as pl
import sympy as sp
from sympy.matrices.exceptions import NonInvertibleMatrixError

from ..common import (
    ExprInput,
    ExprLike,
    Variable,
    _finish,
    _input_to_expr,
    eq,
    require_expr,
    var_to_symbol,
)

type Vector = tuple[sp.Expr, ...]
type VectorLike = Sequence[ExprLike] | sp.Tuple
type VectorInput = Sequence[ExprInput] | sp.Tuple
type _IndexedRow = tuple[int, *tuple[sp.Expr, ...]]
type _ExpressionComparison = Callable[[sp.Expr, sp.Expr], bool]

_MISSING_BASIS_INDEX = object()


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


@overload
def basis(*, n: int) -> tuple[Vector, ...]: ...
@overload
def basis(i: int, *, n: int) -> Vector: ...
def basis(i: object = _MISSING_BASIS_INDEX, *, n: int) -> Vector | tuple[Vector, ...]:
    """Return a standard basis vector or the full standard basis.

    The index is zero-based: ``basis(0, n=3)`` returns ``(1, 0, 0)``.
    Omit ``i`` to get all ``n`` standard basis vectors in index order.
    Components are SymPy zeros except for a SymPy one at each vector's index.

    Raises:
        TypeError: If ``n`` or ``i`` is not a Python integer or is a boolean.
        ValueError: If ``n`` is not positive or ``i`` is outside ``[0, n)``.
    """
    _validate_dimension(n)
    if i is _MISSING_BASIS_INDEX:
        return tuple(basis(index, n=n) for index in range(n))
    if isinstance(i, bool) or not isinstance(i, int):
        raise TypeError("i must be a Python integer")
    if not 0 <= i < n:
        raise ValueError("i must satisfy 0 <= i < n")
    return tuple(sp.S.One if j == i else sp.S.Zero for j in range(n))


def _sympify_vector(vector: Iterable[object]) -> Vector:
    return tuple(_input_to_expr(pl.from_json(component)) for component in vector)


def _basis_matrix(
    vectors: Sequence[VectorInput] | sp.Tuple,
    *,
    dimension: int,
    name: str,
) -> sp.Matrix:
    if len(vectors) != dimension:
        raise ValueError(f"{name} must contain exactly {dimension} vectors")
    columns: list[Vector] = []
    for vector in vectors:
        if not _is_vector_input(vector):
            raise ValueError(f"each {name} vector must have {dimension} components")
        columns.append(_sympify_vector(vector))
    if any(len(column) != dimension for column in columns):
        raise ValueError(f"each {name} vector must have {dimension} components")
    matrix = sp.Matrix.hstack(*(sp.Matrix(column) for column in columns))
    if _is_zero_expr(matrix.det()):
        raise ValueError(f"{name} vectors must be linearly independent")
    return matrix


def change_basis(
    coords: VectorInput,
    /,
    *,
    source: Sequence[VectorInput] | sp.Tuple | None = None,
    target: Sequence[VectorInput] | sp.Tuple | None = None,
) -> Vector:
    """Convert coordinates from ``source`` to ``target``.

    Basis vectors are ordered columns in standard coordinates. An omitted
    basis means the standard basis; omitting both returns parsed ``coords``.
    A symbolic basis determinant is accepted unless it is identically zero.

    Raises:
        ValueError: If ``coords`` is empty or a supplied basis is the wrong
            shape or linearly dependent.
    """
    coordinates = _sympify_vector(coords)
    if not coordinates:
        raise ValueError("change_basis requires nonempty coordinates")
    if source is None and target is None:
        return coordinates

    dimension = len(coordinates)
    source_matrix = (
        sp.eye(dimension)
        if source is None
        else _basis_matrix(source, dimension=dimension, name="source basis")
    )
    target_matrix = (
        sp.eye(dimension)
        if target is None
        else _basis_matrix(target, dimension=dimension, name="target basis")
    )
    try:
        converted = target_matrix.LUsolve(source_matrix * sp.Matrix(coordinates))
    except NonInvertibleMatrixError as exc:
        raise ValueError("target basis vectors must be linearly independent") from exc
    return tuple(converted)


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
    compare: _ExpressionComparison | None = None,
) -> bool:
    """Use fast zero facts by default; pass a comparator for other semantics."""
    if compare is None:
        return (
            bool(vector)
            and not any(component.is_zero is False for component in vector)
            and all(_is_zero_expr(component) for component in vector)
        )
    return bool(vector) and all(compare(component, sp.S.Zero) for component in vector)


def _is_zero_expr(expression: sp.Expr) -> bool:
    is_zero = expression.is_zero
    return is_zero if is_zero is not None else eq(expression, sp.S.Zero)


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
    if _is_zero_expr(squared_length):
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


def _field_axes(
    field: Vector, variables: Sequence[Variable] | None
) -> tuple[sp.Symbol, sp.Symbol, sp.Symbol]:
    if variables is None:
        variables = ("x", "y", "z")
    if isinstance(variables, (str, bytes)) or len(variables) != 3:
        raise ValueError("variables must contain three distinct coordinate names")
    if any(not isinstance(variable, (str, sp.Symbol)) for variable in variables):
        raise TypeError("coordinate variables must be names or SymPy symbols")

    axes = tuple(map(var_to_symbol, variables))
    names = {axis.name for axis in axes}
    if len(names) != 3:
        raise ValueError("variables must contain three distinct coordinate names")

    found: dict[str, sp.Symbol] = {}
    for component in field:
        for symbol in component.free_symbols:
            if not isinstance(symbol, sp.Symbol):
                continue
            if symbol.name in names and found.setdefault(symbol.name, symbol) != symbol:
                raise ValueError(
                    f"multiple field symbols share coordinate name {symbol.name!r}"
                )
    return cast(
        tuple[sp.Symbol, sp.Symbol, sp.Symbol],
        tuple(found.get(axis.name, axis) for axis in axes),
    )


def curl(
    field: VectorInput, *, variables: Sequence[Variable] | None = None
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Return the curl of a three-component vector field.

    Coordinates default to ``(x, y, z)``. Pass three ordered names or SymPy
    symbols in ``variables`` to use other axes. Symbols in the field are
    matched by name, preserving their assumptions; other symbols are treated
    as constant parameters.

    Raises:
        ValueError: If the field or coordinate list is not three-dimensional,
            coordinate names repeat, or a coordinate name is ambiguous.
    """
    vector = _sympify_vector(field)
    if len(vector) != 3:
        raise ValueError("curl requires a three-dimensional vector field")
    jacobian = sp.Matrix(vector).jacobian(_field_axes(vector, variables))
    return (
        require_expr(jacobian[2, 1] - jacobian[1, 2]),
        require_expr(jacobian[0, 2] - jacobian[2, 0]),
        require_expr(jacobian[1, 0] - jacobian[0, 1]),
    )


def divergence(
    field: VectorInput, *, variables: Sequence[Variable] | None = None
) -> sp.Expr:
    """Return the divergence of a three-component vector field.

    Coordinates follow the same ordering and name matching rules as
    :func:`curl`. Symbols outside the chosen axes are constant parameters.

    Raises:
        ValueError: If the field or coordinate list is not three-dimensional,
            coordinate names repeat, or a coordinate name is ambiguous.
    """
    vector = _sympify_vector(field)
    if len(vector) != 3:
        raise ValueError("divergence requires a three-dimensional vector field")
    jacobian = sp.Matrix(vector).jacobian(_field_axes(vector, variables))
    return require_expr(jacobian.trace())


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


@overload
def curvature(
    curve: VectorInput,
    *,
    dr: None = None,
    parameter: Variable | None = None,
    at: ExprInput | None = None,
    simplify: bool = True,
    **point: ExprInput,
) -> Vector: ...
@overload
def curvature(
    *,
    dr: VectorInput,
    curve: None = None,
    parameter: Variable | None = None,
    at: ExprInput | None = None,
    simplify: bool = True,
    **point: ExprInput,
) -> Vector: ...
def curvature(
    curve: VectorInput | None = None,
    *,
    dr: VectorInput | None = None,
    parameter: Variable | None = None,
    at: ExprInput | None = None,
    simplify: bool = True,
    **point: ExprInput,
) -> Vector:
    """Return the curvature vector of a parametric curve.

    For a real curve ``r``, compute ``dT/ds`` in any positive dimension,
    where ``T`` is the unit tangent and ``s`` is arc length. Equivalently,
    the result is ``(r'' - r' * (r'·r'') / (r'·r')) / (r'·r')``.
    Pass either the curve ``r`` or its first derivative ``dr``. Infer the
    parameter from the sole free symbol of the chosen input, name it with
    ``parameter``, or bind it to a value with a keyword such as ``t=0``.
    ``parameter=t, at=0`` also evaluates at a value. Other free symbols act
    as constants. Set ``simplify=False`` to preserve the unsimplified formula.

    Raises:
        TypeError: If both ``curve`` and ``dr`` are given, neither is given,
            a keyword binding is combined with ``parameter`` or ``at``, or
            more than one parameter is bound.
        ValueError: If the chosen vector is empty, its parameter cannot be
            inferred unambiguously, its velocity has zero squared length, or
            a derivative is non-finite at the evaluation point.
    """
    return _curvature(
        curve, dr=dr, parameter=parameter, at=at, simplify=simplify, **point
    )


def _curvature(
    curve: VectorInput | None = None,
    *,
    dr: VectorInput | None = None,
    parameter: Variable | None = None,
    at: ExprInput | None = None,
    simplify: bool = True,
    **point: ExprInput,
) -> Vector:
    if curve is None:
        if dr is None:
            raise TypeError("Pass exactly one of `curve` or `dr`")
        components = _sympify_vector(dr)
    else:
        if dr is not None:
            raise TypeError("Pass exactly one of `curve` or `dr`")
        components = _sympify_vector(curve)
    if not components:
        raise ValueError("curvature requires a nonempty vector")

    if point:
        if parameter is not None or at is not None or len(point) != 1:
            raise TypeError(
                "Bind exactly one curve parameter, without `parameter` or `at`"
            )
        ((parameter, at),) = point.items()

    if isinstance(parameter, sp.Symbol):
        variable = parameter
    elif isinstance(parameter, str):
        matches = {
            symbol
            for component in components
            for symbol in component.free_symbols
            if isinstance(symbol, sp.Symbol) and symbol.name == parameter
        }
        if len(matches) > 1:
            raise ValueError(
                f"multiple curve symbols share parameter name {parameter!r}"
            )
        variable = next(iter(matches), var_to_symbol(parameter))
    else:
        symbols = {
            symbol for component in components for symbol in component.free_symbols
        }
        if len(symbols) > 1:
            raise ValueError("Cannot infer a curve parameter. Use `parameter=`.")
        variable = next(iter(symbols), sp.Dummy("t"))

    velocity = (
        components
        if dr is not None
        else tuple(
            require_expr(sp.diff(component, variable)) for component in components
        )
    )
    acceleration = tuple(
        require_expr(sp.diff(component, variable)) for component in velocity
    )
    if at is not None:
        value = _input_to_expr(at)
        velocity = tuple(
            require_expr(component.subs(variable, value)) for component in velocity
        )
        acceleration = tuple(
            require_expr(component.subs(variable, value)) for component in acceleration
        )
        if any(
            component.has(sp.nan, sp.oo, -sp.oo, sp.zoo)
            for component in (*velocity, *acceleration)
        ):
            raise ValueError(
                "curvature is undefined because velocity or acceleration is "
                f"non-finite at {variable}={value}"
            )

    speed_squared = _dot_product(velocity, velocity)
    if eq(speed_squared, sp.S.Zero):
        raise ValueError("curvature is undefined when velocity has zero squared length")
    tangent_acceleration = _dot_product(velocity, acceleration)
    return tuple(
        _finish(
            (speed_squared * second - tangent_acceleration * first) / speed_squared**2,
            simplify,
        )
        for first, second in builtins.zip(velocity, acceleration)
    )


@overload
def kappa(
    curve: VectorInput,
    *,
    dr: None = None,
    parameter: Variable | None = None,
    at: ExprInput | None = None,
    simplify: bool = True,
    **point: ExprInput,
) -> sp.Expr: ...
@overload
def kappa(
    *,
    dr: VectorInput,
    curve: None = None,
    parameter: Variable | None = None,
    at: ExprInput | None = None,
    simplify: bool = True,
    **point: ExprInput,
) -> sp.Expr: ...
def kappa(
    curve: VectorInput | None = None,
    *,
    dr: VectorInput | None = None,
    parameter: Variable | None = None,
    at: ExprInput | None = None,
    simplify: bool = True,
    **point: ExprInput,
) -> sp.Expr:
    """Return the Euclidean norm of the curvature vector.

    Accept the same curve, first derivative, parameter, and point arguments as
    :func:`curvature`. Undefined curvature raises the same ``ValueError``.
    """
    curvature_vector = _curvature(
        curve, dr=dr, parameter=parameter, at=at, simplify=simplify, **point
    )
    return norm(curvature_vector, evaluate=simplify)


def is_zero(vector: VectorInput) -> bool:
    """Return whether ``vector`` is a nonempty zero vector.

    Components are sympified and compared with zero using :func:`plutil.eq`.
    An empty component sequence is not considered a vector and returns
    ``False``.
    """
    return _is_zero_vector(_sympify_vector(vector), compare=eq)


def _have_valid_directions(vectors: tuple[Vector, ...]) -> bool:
    dimension = len(vectors[0])
    return (
        dimension > 0
        and all(len(vector) == dimension for vector in vectors)
        and not any(_is_zero_vector(vector, compare=eq) for vector in vectors)
    )


def _parallel_directions(left: Vector, right: Vector) -> bool:
    if len(left) == 3:
        return _is_zero_vector(_cross_product(left, right), compare=eq)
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


def orthogonalize(*vecs: VectorInput) -> tuple[Vector, ...]:
    """Return a non-normalized orthogonal basis for the supplied vectors.

    Use the bilinear dot product of :func:`dot`, preserving input order while
    omitting zero and linearly dependent vectors. No inputs return ``()``.

    Raises:
        ValueError: If a vector is empty, dimensions differ, or a nonzero
            direction has a zero dot product with itself.
    """
    if not vecs:
        return ()

    directions = tuple(_sympify_vector(vector) for vector in vecs)
    dimension = len(directions[0])
    if not dimension or any(len(vector) != dimension for vector in directions):
        raise ValueError(
            "orthogonalization requires nonempty vectors of equal dimension"
        )

    result: list[Vector] = []
    for direction in directions:
        if _is_zero_vector(direction):
            continue
        remainder = direction
        for prior in result:
            remainder = reject(remainder, prior)
        if _is_zero_vector(remainder):
            continue
        if _is_zero_expr(_dot_product(remainder, remainder)):
            raise ValueError("orthogonalization requires nonzero self-dot products")
        result.append(remainder)
    return tuple(result)


@wraps(are_orthogonal)
def is_perp(
    left: VectorInput,
    right: VectorInput,
    *vectors: VectorInput,
) -> bool:
    return are_orthogonal(left, right, *vectors)


def hat(v: VectorInput) -> Vector:
    """Return the unit vector in the direction of ``v``.

    Components are sympified. A zero vector is returned as a zero vector rather
    than producing undefined components.

    Raises:
        ValueError: If ``v`` is empty.
    """
    vector = _sympify_vector(v)
    if _is_zero_vector(vector, compare=eq):
        return vector
    magnitude = sp.sqrt(dot(vector, vector))
    return tuple(component / magnitude for component in vector)


def hatnorm(v: VectorInput) -> tuple[Vector, sp.Expr]:
    """Return the unit direction and Euclidean norm of ``v``.

    The result is ``(hat(v), norm(v))``. A zero vector returns its zero
    direction and a zero norm. An empty vector raises ``ValueError``.
    """
    vector = _sympify_vector(v)
    return hat(vector), norm(vector)


def orthonormalize(*vecs: VectorInput) -> tuple[Vector, ...]:
    """Apply :func:`hat` to each vector returned by :func:`orthogonalize`."""
    return tuple(hat(vector) for vector in orthogonalize(*vecs))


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
