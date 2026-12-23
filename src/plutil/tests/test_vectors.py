from functools import partial

import prairielearn as pl
import prairielearn.sympy_utils as psu
import pytest
import sympy as sp

from plutil import rand, vectors
from plutil.vectors import (
    are_orthogonal,
    are_parallel,
    basis,
    change_basis,
    cross,
    crosshat,
    curl,
    curvature,
    divergence,
    dot,
    hat,
    hatnorm,
    is_perp,
    is_zero,
    kappa,
    normal,
    one,
    orthogonalize,
    orthonormalize,
    perp,
    perphat,
    same_parametric_line,
    vec,
    zero,
)


def test_vec_constructs_a_symbolic_vector_from_components() -> None:
    x = sp.Symbol("x")

    vector = vec(1, x, sp.Rational(1, 2))

    assert isinstance(vector, tuple)
    assert vector == (1, x, sp.Rational(1, 2))
    assert all(isinstance(component, sp.Expr) for component in vector)
    assert vec(2) == (sp.Integer(2),)
    assert vec(*(1, 2, 3)) == (1, 2, 3)


@pytest.mark.parametrize(
    "constructor", [list, tuple, iter, lambda components: sp.Tuple(*components)]
)
def test_vec_normalizes_vector_inputs(constructor) -> None:
    x = sp.Symbol("x", real=True)
    vector = vec(constructor((1, x, 0.5)))

    assert isinstance(vector, tuple)
    assert vector == (sp.Integer(1), x, sp.Float(0.5))
    assert all(isinstance(component, sp.Expr) for component in vector)
    assert vector[1] is x
    assert vec(vector) == vector


@pytest.mark.parametrize("n", [1, 2, 5])
@pytest.mark.parametrize("value", [-2, sp.Rational(1, 2), sp.Symbol("k")])
def test_vec_repeats_a_component_in_n_dimensions(value, n: int) -> None:
    vector = vec(value, n=n)

    assert isinstance(vector, tuple)
    assert len(vector) == n
    assert all(component == value for component in vector)
    assert all(isinstance(component, sp.Expr) for component in vector)
    assert dot(vector, one(n)) == n * value


def test_vec_accepts_serialized_symbolic_components() -> None:
    x = sp.Symbol("x")
    serialized = pl.sympy_to_json(x + 1)

    assert vec(serialized) == (x + 1,)
    assert vec(serialized, 2) == (x + 1, 2)
    assert vec(serialized, n=3) == (x + 1, x + 1, x + 1)
    assert vec(value for value in (serialized, 2)) == (x + 1, 2)
    assert vec(iter((serialized, 2)), n=1) == (x + 1,)


@pytest.mark.parametrize("vector", [[], (), sp.Tuple(), iter(())])
def test_vec_rejects_empty_vectors(vector) -> None:
    with pytest.raises(ValueError, match="vec requires at least one component"):
        vec(vector)


@pytest.mark.parametrize("components", [(1, 2), (1, 2, 3)])
def test_vec_requires_one_component_when_n_is_supplied(components) -> None:
    with pytest.raises(TypeError, match="vec with n requires exactly one component"):
        vec(*components, n=3)


@pytest.mark.parametrize("components", [([1, 2], 3), ((1, 2), 3)])
def test_vec_rejects_vector_inputs_with_additional_components(components) -> None:
    with pytest.raises(TypeError, match="a vector input must be the only argument"):
        vec(*components)


@pytest.mark.parametrize(
    "constructor", [list, tuple, iter, lambda components: sp.Tuple(*components)]
)
def test_vec_takes_the_first_n_iterable_components(constructor) -> None:
    assert vec(constructor((1, 2, 3)), n=2) == (1, 2)


def test_vec_draws_exactly_n_components_from_a_random_factory() -> None:
    outcomes = iter((2, 3, 5, 7))
    generate = rand.factory(next, outcomes)

    assert vec(generate, n=3) == (2, 3, 5)
    assert generate() == 7


@pytest.mark.parametrize("values", [(), (1,)])
def test_vec_rejects_iterables_with_fewer_than_n_components(values) -> None:
    with pytest.raises(ValueError, match="vec requires at least 2 components"):
        vec(iter(values), n=2)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_zero_returns_a_symbolic_zero_vector(n: int) -> None:
    vector = zero(n)

    assert isinstance(vector, tuple)
    assert len(vector) == n
    assert all(component is sp.S.Zero for component in vector)
    assert is_zero(vector)
    assert dot(vector, one(n)) == 0


@pytest.mark.parametrize("n", [1, 2, 5])
def test_one_returns_a_symbolic_all_ones_vector(n: int) -> None:
    vector = one(n)

    assert isinstance(vector, tuple)
    assert len(vector) == n
    assert all(component is sp.S.One for component in vector)
    assert not is_zero(vector)
    assert dot(vector, vector) == n


@pytest.mark.parametrize("n", [1, 2, 5])
def test_basis_returns_symbolic_orthonormal_vectors(n: int) -> None:
    vectors = tuple(basis(i, n=n) for i in range(n))

    for i, vector in enumerate(vectors):
        assert isinstance(vector, tuple)
        assert len(vector) == n
        assert vector[i] is sp.S.One
        assert sum(component is sp.S.Zero for component in vector) == n - 1
        for j, other in enumerate(vectors):
            assert dot(vector, other) == int(i == j)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_basis_without_index_returns_full_standard_basis(n: int) -> None:
    assert basis(n=n) == tuple(basis(i, n=n) for i in range(n))


@pytest.mark.parametrize("constructor", [zero, one, partial(basis, i=0)])
@pytest.mark.parametrize("n", [0, -1, -5])
def test_vector_constructors_reject_nonpositive_dimensions(constructor, n) -> None:
    with pytest.raises(ValueError, match="n must be positive"):
        constructor(n=n)


@pytest.mark.parametrize("constructor", [zero, one, partial(basis, i=0)])
@pytest.mark.parametrize("n", [True, False, 3.0, "3", None, sp.Integer(3)])
def test_vector_constructors_reject_noninteger_dimensions(constructor, n) -> None:
    with pytest.raises(TypeError, match="n must be a Python integer"):
        constructor(n=n)


@pytest.mark.parametrize("n", [0, -1, -5])
def test_vec_rejects_nonpositive_dimensions(n: int) -> None:
    with pytest.raises(ValueError, match="n must be positive"):
        vec(2, n=n)


@pytest.mark.parametrize("n", [True, False, 3.0, "3", sp.Integer(3)])
def test_vec_rejects_noninteger_dimensions(n) -> None:
    with pytest.raises(TypeError, match="n must be a Python integer"):
        vec(2, n=n)


@pytest.mark.parametrize(("n", "i"), [(1, -1), (1, 1), (3, -1), (3, 3), (3, 4)])
def test_basis_rejects_out_of_range_indices(n: int, i: int) -> None:
    with pytest.raises(ValueError, match="i must satisfy 0 <= i < n"):
        basis(i, n=n)


@pytest.mark.parametrize("i", [True, False, 1.0, "1", None, sp.Integer(1)])
def test_basis_rejects_noninteger_indices(i) -> None:
    with pytest.raises(TypeError, match="i must be a Python integer"):
        basis(i, n=3)


def test_change_basis_with_standard_defaults_and_round_trip() -> None:
    diagonal = ((1, 1), (1, -1))

    assert change_basis((2, 3)) == (2, 3)
    assert change_basis((2, 3), source=diagonal) == (5, -1)
    assert change_basis((5, -1), target=diagonal) == (2, 3)
    assert change_basis((2, 3), source=diagonal, target=diagonal) == (2, 3)
    assert change_basis((2, 3), source=diagonal, target=((2, 0), (0, 1))) == (
        sp.Rational(5, 2),
        -1,
    )


def test_change_basis_supports_one_dimension_and_symbolic_components() -> None:
    x = sp.Symbol("x")
    symbolic = ((x, 0), (0, 1))

    assert change_basis((3,), source=((2,),), target=((6,),)) == (1,)
    assert change_basis((2, 3), source=symbolic) == (2 * x, 3)
    assert change_basis((2, 3), target=symbolic) == (2 / x, 3)
    assert change_basis((pl.sympy_to_json(x), 1), target=symbolic) == (1, 1)


def test_change_basis_accepts_sympy_tuple_bases() -> None:
    diagonal = sp.Tuple(sp.Tuple(1, 1), sp.Tuple(1, -1))

    assert change_basis(sp.Tuple(2, 3), source=diagonal) == (5, -1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"source": ()}, "exactly 2 vectors"),
        ({"target": ((1, 0),)}, "exactly 2 vectors"),
        ({"source": (1, (0, 1))}, "2 components"),
        ({"source": ((1, 0), (0, 1, 0))}, "2 components"),
        ({"target": ((1, 0), (0, 1, 0))}, "2 components"),
        ({"source": ((1, 2), (2, 4))}, "linearly independent"),
        ({"target": ((1, 2), (2, 4))}, "linearly independent"),
    ],
)
def test_change_basis_rejects_invalid_bases(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        change_basis((0, 0), **kwargs)


def test_change_basis_rejects_empty_coordinates() -> None:
    with pytest.raises(ValueError, match="nonempty coordinates"):
        change_basis(())


def test_zip_broadcasts_symbolic_scalars_and_groups_components() -> None:
    x = sp.Symbol("x")
    serialized = pl.sympy_to_json(x)

    assert vectors.zip(serialized, [1, serialized], sp.Tuple(3, 4)) == (
        (x, 1, 3),
        (x, x, 4),
    )
    assert vectors.zip(2, 3) == ((2, 3),)
    assert vectors.zip() == ()


def test_zip_passes_sympy_expressions_to_the_callback_in_operand_order() -> None:
    def combine(a: sp.Expr, b: sp.Expr, c: sp.Expr) -> bool:
        assert all(isinstance(component, sp.Expr) for component in (a, b, c))
        return a / b - c == 5

    assert vectors.zip(18, [2, 3], 4, with_=combine) == (True, False)


def test_zip_prepends_indices_to_component_groups() -> None:
    rows = vectors.zip((10, 20), 3, with_index=True)

    assert rows == ((0, 10, 3), (1, 20, 3))
    assert all(type(index) is int for index, *_ in rows)
    assert vectors.zip(10, 3, with_index=True) == ((0, 10, 3),)
    assert vectors.zip(with_index=True) == ()


def test_zip_passes_indices_as_the_first_callback_argument() -> None:
    def combine(index: int, a: sp.Expr, b: sp.Expr) -> sp.Expr:
        assert type(index) is int
        assert isinstance(a, sp.Expr)
        assert isinstance(b, sp.Expr)
        return a - index * b

    assert vectors.zip((10, 20), 3, with_index=True, with_=combine) == (10, 17)
    assert vectors.zip(with_index=True, with_=combine) == ()


@pytest.mark.parametrize("operands", [(1, []), ([1], 2, (3, 4))])
def test_zip_rejects_invalid_dimensions(operands) -> None:
    with pytest.raises(ValueError, match="nonempty vectors of equal dimension"):
        vectors.zip(*operands)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (vectors.add, (19, 22)),
        (vectors.sub, (5, 2)),
        (vectors.mul, (144, 360)),
        (vectors.div, (1, sp.Rational(2, 5))),
    ],
)
def test_componentwise_arithmetic_broadcasts_operands(operation, expected) -> None:
    assert operation(12, [2, 3], sp.Tuple(3, 5), 2) == expected


def test_componentwise_arithmetic_with_only_scalars_returns_one_component() -> None:
    assert vectors.div(1, 2) == (sp.Rational(1, 2),)


def test_is_zero_vector_sympifies_components_and_handles_symbolic_zero() -> None:
    x = sp.Symbol("x")

    assert is_zero((0, sp.Add(x, -x, evaluate=False), 0.0))
    assert not is_zero((0, x))
    assert not is_zero(())


def test_dot_product_sympifies_two_and_three_dimensional_vectors() -> None:
    x = sp.Symbol("x")

    assert dot((1, x), (x, 2)) == 3 * x
    assert dot((1, 2, 3), (4, 5, 6)) == 32


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((), ()),
        ((1, 2), (1,)),
    ],
)
def test_dot_product_rejects_invalid_dimensions(left, right) -> None:
    with pytest.raises(
        ValueError,
        match="dot product requires nonempty vectors of equal dimension",
    ):
        dot(left, right)


def test_projection_decomposes_a_vector_along_a_nonunit_direction() -> None:
    v = (3, 4)
    onto = (2, 2)

    projected = vectors.project(v, onto)
    remainder = vectors.reject(v, onto)
    assert projected == (sp.Rational(7, 2), sp.Rational(7, 2))
    assert vectors.project(v, (-2, -2)) == projected
    assert dot(remainder, onto) == 0
    assert vectors.add(projected, remainder) == v
    assert vectors.along(v, onto) == 7 * sp.sqrt(2) / 2
    assert vectors.along(v, (-2, -2)) == -7 * sp.sqrt(2) / 2


def test_projection_accepts_serialized_components_and_sympy_tuples() -> None:
    x = sp.Symbol("x")
    v = [pl.sympy_to_json(x), 2, 3]
    onto = sp.Tuple(2, 0, 0)

    assert vectors.project(v, onto) == (x, 0, 0)
    assert vectors.reject(v, onto) == (0, 2, 3)
    assert vectors.along(v, onto) == x
    assert vectors.away(v, onto) == sp.sqrt(13)
    assert vectors.project((0, 0, 0), onto) == (0, 0, 0)


def test_away_measures_distance_to_the_line_spanned_by_the_direction() -> None:
    assert vectors.away((3, -5, 12), onto=(2, 0, 0)) == 13
    assert vectors.away((3, -5, 12), onto=(-2, 0, 0)) == 13
    assert vectors.away((-3, 0, 0), onto=(2, 0, 0)) == 0


@pytest.mark.parametrize(
    "operation",
    [
        vectors.project,
        vectors.along,
        vectors.reject,
        vectors.away,
        vectors.projecthat,
        vectors.rejecthat,
    ],
)
def test_projection_requires_matching_dimensions_and_a_nonzero_self_dot(
    operation,
) -> None:
    with pytest.raises(ValueError, match="nonempty vectors of equal dimension"):
        operation((), ())
    with pytest.raises(ValueError, match="nonempty vectors of equal dimension"):
        operation((1,), (1, 2))

    x = sp.Symbol("x")
    for onto in [(0, 0), (sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1, 0), (1, sp.I)]:
        with pytest.raises(ValueError, match="nonzero dot product"):
            operation((1, 2), onto)


def test_norm_defaults_to_the_euclidean_norm() -> None:
    assert vectors.norm((-3, 4)) == 5
    assert vectors.norm((3 + 4 * sp.I, 12)) == 13


def test_norm_simplifies_the_evaluated_result() -> None:
    x = sp.Symbol("x", real=True)

    assert vectors.norm((sp.cos(x), sp.sin(x))) == 1


def test_norm_can_keep_the_finite_order_formula_unevaluated() -> None:
    result = vectors.norm((-3, 4), evaluate=False)
    terms = (
        sp.Pow(sp.Abs(-3, evaluate=False), 2, evaluate=False),
        sp.Pow(sp.Abs(4, evaluate=False), 2, evaluate=False),
    )

    assert result == sp.Pow(sp.Add(*terms, evaluate=False), sp.S.Half, evaluate=False)
    assert result.doit() == 5


def test_norm_accepts_other_finite_orders() -> None:
    assert vectors.norm(sp.Tuple(-3, 4), n=1) == 7
    assert vectors.norm((-1, 2), n=3) == sp.root(9, 3)
    assert vectors.norm((-1, 1), n=sp.Rational(3, 2)) == 2 ** sp.Rational(2, 3)


def test_infinity_norm_returns_the_largest_component_magnitude() -> None:
    x = sp.Symbol("x")

    assert vectors.norm((-5, 4), n=sp.oo) == 5
    assert vectors.norm((pl.sympy_to_json(x), -4), n=sp.oo) == sp.Max(sp.Abs(x), 4)


def test_infinity_norm_can_keep_the_maximum_unevaluated() -> None:
    result = vectors.norm((-5, 4), n=sp.oo, evaluate=False)
    expected = sp.Max(
        sp.Abs(-5, evaluate=False), sp.Abs(4, evaluate=False), evaluate=False
    )

    assert result == expected
    assert result.doit() == 5


@pytest.mark.parametrize("n", [2, sp.oo])
def test_norm_rejects_empty_vectors(n) -> None:
    with pytest.raises(ValueError, match="norm requires a nonempty vector"):
        vectors.norm((), n=n)


@pytest.mark.parametrize("n", [0, sp.Rational(1, 2), -sp.oo, sp.I])
def test_norm_rejects_invalid_orders(n) -> None:
    with pytest.raises(ValueError, match="norm order must be"):
        vectors.norm((1, 2), n=n)


def test_cross_product_returns_a_symbolic_three_dimensional_vector() -> None:
    x = sp.Symbol("x")

    assert cross((1, x, 0), (0, 1, x)) == (x**2, -x, 1)
    assert cross((0, 1, x), (1, x, 0)) == (-(x**2), x, -1)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1, 2), (3, 4)),
        ((1, 2, 3), (4, 5)),
        ((), ()),
    ],
)
def test_cross_product_requires_three_dimensions(left, right) -> None:
    with pytest.raises(
        ValueError,
        match="cross product requires two three-dimensional vectors",
    ):
        cross(left, right)


def test_curl_and_divergence_of_three_component_field() -> None:
    x, y, z = sp.symbols("x y z")
    field = (x * y, y * z, z * x)

    assert curl(field) == (-y, -z, -x)
    assert divergence(field) == x + y + z
    assert curl((-y, x, 0)) == (0, 0, 2)
    assert divergence((-y, x, 0)) == 0
    assert curl((1, 2, 3)) == (0, 0, 0)
    assert divergence((1, 2, 3)) == 0


def test_curl_and_divergence_use_custom_axes_and_constant_parameters() -> None:
    u, v, w, a = sp.symbols("u v w a")
    field = (a * u * v, v * w, w * u)

    assert curl(field, variables=(u, v, w)) == (-v, -w, -a * u)
    assert divergence(field, variables=("u", "v", "w")) == a * v + w + u


def test_curl_and_divergence_preserve_field_symbol_assumptions() -> None:
    x = sp.Symbol("x", real=True)
    y = sp.Symbol("y", positive=True)
    field = (x * y, y, x)

    assert curl(field) == (0, -1, -x)
    assert divergence(field) == y + 1


def test_curl_and_divergence_accept_serialized_components() -> None:
    x, y, z = sp.symbols("x y z")
    field = tuple(pl.sympy_to_json(component) for component in (x * y, y * z, z * x))

    assert curl(field) == (-y, -z, -x)
    assert divergence(field) == x + y + z


@pytest.mark.parametrize("field", [(), (1, 2), (1, 2, 3, 4)])
@pytest.mark.parametrize("operation", [curl, divergence])
def test_vector_field_operations_require_three_components(field, operation) -> None:
    with pytest.raises(ValueError, match="three-dimensional vector field"):
        operation(field)


@pytest.mark.parametrize(
    "variables", [("x", "y"), ("x", "y", "z", "w"), ("x", "x", "z"), "xyz"]
)
@pytest.mark.parametrize("operation", [curl, divergence])
def test_vector_field_operations_require_three_distinct_axes(
    variables, operation
) -> None:
    with pytest.raises(ValueError, match="three distinct coordinate names"):
        operation((1, 2, 3), variables=variables)


@pytest.mark.parametrize("operation", [curl, divergence])
def test_vector_field_operations_reject_ambiguous_coordinate_symbols(operation) -> None:
    x = sp.Symbol("x")
    real_x = sp.Symbol("x", real=True)
    with pytest.raises(
        ValueError, match="multiple field symbols share coordinate name"
    ):
        operation((x + real_x, 0, 0))


@pytest.mark.parametrize(
    "vector",
    [[3, 4], sp.Tuple(0, 0, 5), (0, 0, 0, pl.sympy_to_json(sp.Symbol("x")))],
)
def test_perp_returns_a_nonzero_orthogonal_vector(vector) -> None:
    perpendicular = perp(vector)

    assert len(perpendicular) == len(vector)
    assert is_perp(vector, perpendicular)


def test_perp_prefers_a_component_known_to_be_nonzero() -> None:
    x = sp.Symbol("x")
    perpendicular = perp((x, 0, 1))

    assert are_orthogonal((0, 0, 1), tuple(c.subs(x, 0) for c in perpendicular))


def test_perp_rejects_empty_vectors() -> None:
    with pytest.raises(ValueError, match="perp requires a nonempty vector"):
        perp(())


def test_perp_rejects_nonzero_one_dimensional_vectors() -> None:
    with pytest.raises(ValueError, match="perp requires at least two components"):
        perp((1,))


@pytest.mark.parametrize("n", [1, 3])
def test_perp_returns_fresh_zero_vectors(n: int) -> None:
    vector = zero(n)
    perpendicular = perp(vector)

    assert perpendicular == vector
    assert perpendicular is not vector
    assert perp(vector) is not perpendicular


def test_perp_recognizes_symbolic_zero_vectors() -> None:
    x = sp.Symbol("x")

    assert perp((0, sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1)) == zero(2)


def test_vector_inputs_accept_sympy_and_serialized_tuples() -> None:
    x = sp.Symbol("x", real=True)
    vector = sp.Tuple(x, 2)
    vector_json: tuple[psu.SympyJson, ...] = (
        pl.sympy_to_json(x),
        pl.sympy_to_json(sp.Integer(2)),
    )

    assert dot(vector, (2, 3)) == 2 * x + 6
    assert dot(vector_json, (2, 3)) == 2 * x + 6


def test_hat_returns_a_unit_vector_in_the_same_direction() -> None:
    unit = hat((3, 4))

    assert unit == (sp.Rational(3, 5), sp.Rational(4, 5))
    assert dot(unit, unit) == 1


def test_hat_accepts_sympy_and_serialized_vectors() -> None:
    vector = sp.Tuple(3, 4)
    vector_json: tuple[psu.SympyJson, ...] = tuple(
        pl.sympy_to_json(sp.Integer(value)) for value in vector
    )

    assert hat(vector) == (sp.Rational(3, 5), sp.Rational(4, 5))
    assert hat(vector_json) == (sp.Rational(3, 5), sp.Rational(4, 5))


def test_hat_preserves_a_zero_vector() -> None:
    assert hat((0, 0, 0)) == (0, 0, 0)


def test_hat_rejects_an_empty_vector() -> None:
    with pytest.raises(
        ValueError,
        match="dot product requires nonempty vectors of equal dimension",
    ):
        hat(())


def test_hatnorm_returns_both_parts() -> None:
    assert hatnorm((3, 4)) == ((sp.Rational(3, 5), sp.Rational(4, 5)), 5)
    assert hatnorm((0, 0)) == ((0, 0), 0)
    with pytest.raises(ValueError):
        hatnorm(())


def test_perphat_normalizes_the_perpendicular_vector() -> None:
    assert perphat((3, 4)) == (sp.Rational(-4, 5), sp.Rational(3, 5))
    assert perphat((0, 0)) == (0, 0)


def test_crosshat_normalizes_the_cross_product() -> None:
    assert crosshat((0, 0, 1), (4, 3, 0)) == (sp.Rational(-3, 5), sp.Rational(4, 5), 0)
    assert crosshat((0, 0, 1), (0, 0, 2)) == (0, 0, 0)


def test_projecthat_and_rejecthat_normalize_the_components() -> None:
    unit = sp.sqrt(2) / 2
    assert vectors.projecthat((-4, 2), onto=(1, 1)) == (-unit, -unit)
    assert vectors.rejecthat((-4, 2), (1, 1)) == (-unit, unit)
    assert vectors.projecthat((1, -1), (1, 1)) == (0, 0)
    assert vectors.rejecthat((2, 2), (1, 1)) == (0, 0)


def test_normal_returns_the_gradient_in_canonical_variable_order() -> None:
    x, y, z = sp.symbols("x y z")

    assert normal(x**2 + 2 * y**2 + 3 * z**2 - 1) == (2 * x, 4 * y, 6 * z)


def test_normal_evaluates_at_vector_inputs() -> None:
    x, y, z = sp.symbols("x y z")
    point = sp.Tuple(1, 2, 3)
    point_json: tuple[psu.SympyJson, ...] = tuple(
        pl.sympy_to_json(sp.Integer(value)) for value in (1, 2, 3)
    )

    assert normal(x**2 + y**2 + z**2, at=(1, 2, 3)) == (2, 4, 6)
    assert normal(x**2 + y**2 + z**2, at=point) == (2, 4, 6)
    assert normal(x**2 + y**2 + z**2, at=point_json) == (2, 4, 6)


def test_normal_rejects_a_constant_surface_or_wrong_point_dimension() -> None:
    x, y, z = sp.symbols("x y z")

    with pytest.raises(ValueError, match="surface must contain at least one variable"):
        normal(3)
    with pytest.raises(
        ValueError,
        match="point dimension must match the surface variables",
    ):
        normal(x**2 + y**2 + z**2, at=(1, 2))


def test_curvature_of_circle_and_helix() -> None:
    t = sp.Symbol("t")
    assert curvature((sp.cos(t), sp.sin(t))) == (
        -sp.cos(t),
        -sp.sin(t),
    )
    assert curvature((sp.cos(t), sp.sin(t), t), t=0) == (
        -sp.Rational(1, 2),
        0,
        0,
    )
    assert curvature((sp.cos(t), sp.sin(t), t), at=0) == (
        -sp.Rational(1, 2),
        0,
        0,
    )
    assert curvature(dr=(-sp.sin(t), sp.cos(t)), t=0) == (-1, 0)


def test_curvature_supports_higher_and_lower_dimensions() -> None:
    t = sp.Symbol("t")
    curve = (sp.cos(t), sp.sin(t), sp.cos(t), sp.sin(t))
    assert curvature(curve, parameter=t, at=0) == (
        -sp.Rational(1, 2),
        0,
        -sp.Rational(1, 2),
        0,
    )
    assert curvature((t**2,), parameter=t, at=1) == (0,)
    assert curvature((1 + 2 * t, 3 - t, t), parameter=t) == (0, 0, 0)


def test_curvature_accepts_assumed_symbols_and_serialized_components() -> None:
    t = sp.Symbol("t", real=True)
    curve = sp.Tuple(sp.cos(t), sp.sin(t))
    serialized = tuple(
        pl.sympy_to_json(component) for component in (sp.cos(t), sp.sin(t))
    )
    assert curvature(curve, parameter="t", at=0) == (-1, 0)
    assert curvature(serialized, parameter="t", at=0) == (-1, 0)
    assert vectors.curvature(curve, t=0) == (-1, 0)


def test_curvature_binding_selects_parameter_among_other_symbols() -> None:
    a, t = sp.symbols("a t")
    curve = (a * sp.cos(t), a * sp.sin(t))
    assert curvature(curve, t=0) == curvature(curve, parameter=t, at=0)
    with pytest.raises(ValueError, match="Cannot infer a curve parameter"):
        curvature(curve)


def test_curvature_accepts_first_derivative_directly() -> None:
    t = sp.Symbol("t")
    curve = (t**2, t**3)
    assert curvature(dr=(2 * t, 3 * t**2), at=1) == curvature(curve, at=1)
    assert curvature(dr=sp.Tuple(1, 2, 3)) == (0, 0, 0)
    with pytest.raises(ValueError, match="velocity has zero squared length"):
        curvature(dr=(0, 0))
    with pytest.raises(ValueError, match="velocity has zero squared length"):
        curvature(dr=(2 * t, 3 * t**2), parameter=t, at=0)


def test_curvature_requires_either_curve_or_first_derivative() -> None:
    t = sp.Symbol("t")
    with pytest.raises(TypeError, match="exactly one"):
        curvature()  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError, match="exactly one"):
        curvature((t, t**2), dr=(1, 2 * t))  # pyright: ignore[reportArgumentType]


def test_curvature_rejects_mixed_or_multiple_bindings() -> None:
    t = sp.Symbol("t")
    curve = (sp.cos(t), sp.sin(t))
    with pytest.raises(TypeError, match="Bind exactly one curve parameter"):
        curvature(curve, parameter=t, t=0)
    with pytest.raises(TypeError, match="Bind exactly one curve parameter"):
        curvature(curve, at=0, t=0)
    with pytest.raises(TypeError, match="Bind exactly one curve parameter"):
        curvature(curve, t=0, s=1)


def test_curvature_raises_when_undefined() -> None:
    t = sp.Symbol("t")
    with pytest.raises(ValueError, match="velocity has zero squared length"):
        curvature((1, 2))
    with pytest.raises(ValueError, match="velocity has zero squared length"):
        curvature((t**2, t**3), parameter=t, at=0)
    with pytest.raises(ValueError, match="velocity or acceleration is non-finite"):
        curvature((sp.sqrt(t), t), parameter=t, at=0)
    assert curvature((t**2, t**3), parameter=t, at=1) == (
        -sp.Rational(18, 169),
        sp.Rational(12, 169),
    )


def test_kappa_returns_the_curvature_norm() -> None:
    t = sp.Symbol("t", real=True)
    curve = (sp.cos(t), sp.sin(t))
    assert kappa(curve) == 1
    assert kappa(dr=(-sp.sin(t), sp.cos(t)), t=0) == 1
    assert kappa((sp.cos(t), sp.sin(t), t), t=0) == sp.Rational(1, 2)
    assert kappa((t, t**2), t=0) == 2
    assert kappa((t, 0), t=0) == 0
    with pytest.raises(ValueError, match="velocity has zero squared length"):
        kappa((1, 2))


def test_curvature_rejects_empty_curve() -> None:
    with pytest.raises(ValueError, match="nonempty vector"):
        curvature((), parameter="t")
    with pytest.raises(ValueError, match="nonempty vector"):
        curvature(dr=(), parameter="t")


def test_curvature_rejects_ambiguous_parameter_name() -> None:
    t = sp.Symbol("t")
    real_t = sp.Symbol("t", real=True)
    with pytest.raises(ValueError, match="multiple curve symbols"):
        curvature((t, real_t), parameter="t")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1, 2), (3, 6)),
        ((1, 2), (-3, -6)),
        ((1, 2, 3), (sp.Rational(1, 2), 1, sp.Rational(3, 2))),
    ],
)
def test_are_parallel_accepts_scalings_and_reversals(left, right) -> None:
    assert are_parallel(left, right)
    assert are_parallel(left=right, right=left)


def test_are_parallel_checks_additional_vectors() -> None:
    assert are_parallel((1, 2), (3, 6), (-2, -4), (5, 10))
    assert not are_parallel((1, 2), (3, 6), (2, 1))


def test_are_parallel_uses_symbolic_equality() -> None:
    x = sp.Symbol("x")

    assert are_parallel((x + 1, 2 * x + 2), (1, 2))


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1, 2), (1, 2, 3)),
        ((0, 0), (1, 2)),
        ((1, 2), (0, 0)),
        ((), ()),
        ((1, 2), (2, 1)),
    ],
)
def test_are_parallel_rejects_invalid_or_nonparallel_vectors(left, right) -> None:
    assert not are_parallel(left, right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1, 2), (-2, 1)),
        ((1, 1, 0), (1, -1, 4)),
    ],
)
def test_are_orthogonal_accepts_two_and_three_dimensions(left, right) -> None:
    assert are_orthogonal(left, right)
    assert are_orthogonal(left=right, right=left)


@pytest.mark.parametrize("predicate", [are_orthogonal, is_perp])
def test_orthogonality_predicates_check_every_pair(predicate) -> None:
    first = (1, 0, 0)
    second = (0, 1, 0)

    assert predicate(first, second, sp.Tuple(0, 0, 1))
    assert not predicate(first, second, (0, 1, 1))


@pytest.mark.parametrize(
    ("predicate", "second"),
    [(are_parallel, (2, 0)), (are_orthogonal, (0, 1)), (is_perp, (0, 1))],
)
def test_vector_relationships_reject_invalid_additional_vectors(
    predicate, second
) -> None:
    assert not predicate((1, 0), second, ())
    assert not predicate((1, 0), second, (0, 0))
    assert not predicate((1, 0), second, (1, 0, 0))


def test_are_orthogonal_uses_symbolic_equality() -> None:
    x = sp.Symbol("x")

    assert are_orthogonal((x, 1), (1, -x))


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1, 2), (1, 2, 3)),
        ((0, 0), (1, 2)),
        ((1, 2), (0, 0)),
        ((), ()),
        ((1, 2), (2, 1)),
    ],
)
def test_are_orthogonal_rejects_invalid_or_nonorthogonal_vectors(left, right) -> None:
    assert not are_orthogonal(left, right)


def test_orthogonalize_omits_zero_and_dependent_vectors() -> None:
    result = orthogonalize((0, 0), (1, 1), (2, 2), (0, 1), (0, 0))

    assert result == ((1, 1), (sp.Rational(-1, 2), sp.Rational(1, 2)))
    assert are_orthogonal(*result)
    assert sp.Matrix.hstack(*(sp.Matrix(vector) for vector in result)).rank() == 2
    assert orthogonalize() == ()
    assert orthogonalize((0, 0), (0, 0)) == ()


def test_orthogonalize_accepts_symbolic_and_serialized_components() -> None:
    x = sp.Symbol("x")
    result = orthogonalize((pl.sympy_to_json(x), 1), sp.Tuple(1, 0))

    assert result[0] == (x, 1)
    assert len(result) == 2
    assert are_orthogonal(*result)
    assert all(
        not component.has(sp.conjugate(x)) for vector in result for component in vector
    )


def test_orthogonalize_detects_symbolic_zero_and_dependence() -> None:
    x = sp.Symbol("x")
    identity = sp.Add(sp.sin(x) ** 2, sp.cos(x) ** 2, -1, evaluate=False)

    assert orthogonalize((identity, 0), (x, 1), (2 * x, 2)) == ((x, 1),)


def test_orthogonalize_uses_bilinear_dot_for_complex_components() -> None:
    result = orthogonalize((1, sp.I / 2), (1, 0))

    assert result == ((1, sp.I / 2), (-sp.Rational(1, 3), -2 * sp.I / 3))
    assert are_orthogonal(*result)


@pytest.mark.parametrize("vecs", [((),), ((1, 2), (1, 2, 3)), ((0, 0), (1, 2, 3))])
def test_orthogonalize_rejects_invalid_dimensions(vecs) -> None:
    with pytest.raises(ValueError, match="nonempty vectors of equal dimension"):
        orthogonalize(*vecs)


def test_orthogonalize_rejects_nonzero_zero_self_dot() -> None:
    with pytest.raises(ValueError, match="nonzero self-dot products"):
        orthogonalize((1, sp.I))


def test_orthonormalize_applies_hat_to_orthogonalized_vectors() -> None:
    inputs = ((0, 0), (3, 0), (6, 0), (3, 4))
    result = orthonormalize(*inputs)

    assert result == ((1, 0), (0, 1))
    assert result == tuple(hat(vector) for vector in orthogonalize(*inputs))
    assert are_orthogonal(*result)
    assert all(dot(vector, vector) == 1 for vector in result)
    assert orthonormalize() == ()


def test_equivalent_affine_lines_accept_two_dimensional_shift_and_reversal() -> None:
    t = sp.Symbol("t")
    target = (1 + 2 * t, 3 - t)
    equivalent = (5 - 6 * t, 1 + 3 * t)

    assert same_parametric_line(equivalent, target, parameter=t)
    assert same_parametric_line(target, equivalent, parameter=t)


def test_equivalent_affine_lines_accept_three_dimensional_scaling_and_shift() -> None:
    t = sp.Symbol("t")
    target = (1 - 3 * t, -1 + 9 * t, 2 + 4 * t)
    equivalent = (-5 - 6 * t, 17 + 18 * t, 10 + 8 * t)

    assert same_parametric_line(equivalent, target, parameter=t)


def test_equivalent_affine_lines_support_symbolic_components() -> None:
    a, t = sp.symbols("a t")
    target = (a + t, 3 - 2 * t)
    equivalent = (a + 2 - 3 * t, -1 + 6 * t)

    assert same_parametric_line(equivalent, target, parameter=t)


def test_equivalent_affine_lines_use_probabilistic_equivalence_fallback() -> None:
    a, t = sp.symbols("a t", real=True)
    unresolved_identity = sp.floor(a) + sp.frac(a)
    target = (a * t, t)
    equivalent = (unresolved_identity * t, t)

    assert not sp.simplify(unresolved_identity - a).is_zero
    assert same_parametric_line(equivalent, target, parameter=t)
    assert not same_parametric_line(equivalent, target, parameter=t, exact=True)


@pytest.mark.parametrize(
    ("target", "equivalent"),
    [
        (
            (1 + 2 * sp.Symbol("t"), 3 - sp.Symbol("t")),
            (5 - 6 * sp.Symbol("t"), 1 + 3 * sp.Symbol("t")),
        ),
        (
            (1 - 3 * sp.Symbol("t"), -1 + 9 * sp.Symbol("t"), 2 + 4 * sp.Symbol("t")),
            (
                -5 - 6 * sp.Symbol("t"),
                17 + 18 * sp.Symbol("t"),
                10 + 8 * sp.Symbol("t"),
            ),
        ),
    ],
)
def test_exact_affine_lines_accept_shift_scale_and_reversal(
    target: tuple[sp.Expr, ...], equivalent: tuple[sp.Expr, ...]
) -> None:
    assert same_parametric_line(equivalent, target, parameter="t", exact=True)
    assert same_parametric_line(target, equivalent, parameter="t", exact=True)


def test_exact_affine_lines_keep_tiny_nonzero_directions() -> None:
    t = sp.Symbol("t")
    tiny = sp.Rational(1, 10**80)

    assert same_parametric_line(
        (tiny * t, 2 * tiny * t),
        (1 - 3 * tiny * t, 2 - 6 * tiny * t),
        parameter=t,
        exact=True,
    )


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((0, 0), (sp.Symbol("t"), 0)),
        ((sp.Symbol("t"), 0), (0, 0)),
        ((sp.Symbol("t") ** 2, 0), (sp.Symbol("t"), 0)),
        ((sp.Symbol("t"), 0), (sp.Symbol("t"), 1)),
    ],
)
def test_exact_affine_lines_reject_zero_nonlinear_and_distinct_lines(
    left: tuple[sp.Expr, ...], right: tuple[sp.Expr, ...]
) -> None:
    assert not same_parametric_line(left, right, parameter="t", exact=True)


def test_exact_affine_lines_keep_current_symbolic_zero_direction_rule() -> None:
    a, t = sp.symbols("a t")

    assert same_parametric_line(
        (a * t, 2 * a * t),
        (a + 2 * a * t, 2 * a + 4 * a * t),
        parameter=t,
        exact=True,
    )


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((1, 2), (1, 2, 3)),
        ((1, 2), (1, 2)),
        ((1, 2), (1 + sp.Symbol("t"), 2)),
        ((1 + sp.Symbol("t"), 2), (1, 2)),
        ((sp.Symbol("t") ** 2, sp.Symbol("t")), (sp.Symbol("t"), 0)),
        ((sp.Symbol("t"), 0), (sp.Symbol("t") ** 2, sp.Symbol("t"))),
        ((sp.Symbol("t"), 0), (0, sp.Symbol("t"))),
        ((sp.Symbol("t"), 1), (sp.Symbol("t"), 2)),
        ((sp.nan * sp.Symbol("t"), 0), (sp.Symbol("t"), 0)),
        ((), ()),
    ],
)
def test_equivalent_affine_lines_reject_invalid_or_different_lines(left, right) -> None:
    t = sp.Symbol("t")

    assert not same_parametric_line(left, right, parameter=t)


def test_equivalent_affine_lines_accepts_a_parameter_name() -> None:
    t = sp.Symbol("t")

    assert same_parametric_line(
        (t, 2 * t),
        (1 + t, 2 + 2 * t),
        parameter="t",
    )


def test_plane_and_intersection_construct_the_trace_from_shifted_lines() -> None:
    a, b, s, t, x, y, z = sp.symbols("a b s t x y z")
    point = (a, b, sp.Integer(2))
    u, v = (1, 2, -1), (2, 0, 1)
    left = vectors.add(point, vectors.mul(t, u))
    right = vectors.add(point, vectors.mul(s + 1, v))
    plane = vectors.plane(point, directions=(u, v))

    assert plane == 2 * (x - a) - 3 * (y - b) - 4 * (z - 2)
    assert vectors.plane(lines=(left, right), parameters=(t, "s")) == plane
    assert vectors.intersection(left, right, parameters=(t, s), details=True) == (
        vectors.IntersectionResult("point", point, (sp.S.Zero, sp.S.NegativeOne))
    )
    root = (a - 4, b, sp.S.Zero)
    assert vectors.intersection(right, z, parameters=(s, None)) == root
    assert vectors.intersection(z, right, parameters=(None, s), details=True) == (
        vectors.IntersectionResult("point", root, (None, sp.Integer(-3)))
    )
    trace = vectors.intersection(z, plane, parameter=t)
    assert isinstance(trace, tuple)
    assert trace[0].subs(t, 0) == 0
    assert same_parametric_line(trace, (a - 4 + 3 * t, b + 2 * t, 0), parameter=t)


def test_plane_constructs_hyperplanes_from_directions_points_and_normals() -> None:
    a, x1, x2, x3, x4 = sp.symbols("a x1 x2 x3 x4")
    anchor = (0, 0, 0, a)
    directions = [basis(i, n=4) for i in range(3)]
    points = [anchor, *(vectors.add(anchor, direction) for direction in directions)]

    assert vectors.plane(anchor, directions=directions) == a - x4
    assert vectors.plane(through=points, variables=(x1, x2, x3, x4)) == a - x4
    assert vectors.plane(anchor, normal=sp.Tuple(0, 0, 0, 2)) == 2 * (x4 - a)
    assert vectors.plane(anchor, directions=directions, form="normal") == (0, 0, 0, -1)
    assert vectors.plane(anchor, directions=directions, form="equation") == sp.Eq(
        a - x4, 0
    )
    assert vectors.plane(through=((2,),), variables="u") == sp.Symbol("u") - 2


def test_plane_from_lines_uses_the_dimension_of_their_affine_span() -> None:
    x, y, z, x4 = sp.symbols("x y z x4")
    first = ((0, 0, 2), (1, 0, 0))
    parallel = ((0, 1, 2), (2, 0, 0))
    assert vectors.plane(lines=(first, parallel)) == z - 2
    with pytest.raises(ValueError, match="span a unique hyperplane"):
        vectors.plane(lines=(first, ((0, 1, 3), (0, 1, 0))))
    with pytest.raises(ValueError, match="span a unique hyperplane"):
        vectors.plane(lines=(first, first))

    lines = (((0, 0, 0, 2), (1, 0, 0, 0)), ((0, 0, 1, 2), (0, 1, 0, 0)))
    assert vectors.plane(lines=lines) == 2 - x4
    assert vectors.plane((0, 0), directions=((1, 2),), variables=(x, y)) == 2 * x - y


def test_plane_rejects_degenerate_spans_and_dimension_mismatches() -> None:
    with pytest.raises(ValueError, match="nonzero normal"):
        vectors.plane((1, 2), normal=(0, 0))
    with pytest.raises(ValueError, match="nonzero normal"):
        vectors.plane(through=((0, 0, 0), (1, 0, 0), (2, 0, 0)))
    with pytest.raises(ValueError, match="n - 1 directions"):
        vectors.plane((1, 2, 3, 4), directions=((1, 0, 0, 0), (0, 1, 0, 0)))
    with pytest.raises(ValueError, match="dimension n"):
        vectors.plane(through=((1, 2), (1, 2, 3)))
    with pytest.raises(ValueError, match="number of variables must match"):
        vectors.plane((1, 2), normal=(1, 0), variables="x")


def test_intersection_classifies_parallel_skew_and_contained_inputs() -> None:
    t, z = sp.symbols("t z")
    line = ((0, 0, 0), (1, 0, 0))
    assert vectors.intersection(line, ((0, 1, 0), (1, 0, 0))) is None
    assert vectors.intersection(line, ((0, 1, 1), (0, 1, 0))) is None
    assert vectors.intersection(line, ((1, 0, 0), (-1, 0, 0))) == (t, 0, 0)
    assert vectors.intersection(line, z + 1) is None
    assert vectors.intersection(z, line, details=True) == (
        vectors.IntersectionResult("line", (t, sp.S.Zero, sp.S.Zero))
    )
    assert vectors.intersection(z, 2 * z - 1) is None
    assert vectors.intersection(z + 1, -2 * z - 2, details=True) == (
        vectors.IntersectionResult("plane", z + 1)
    )


def test_intersection_uses_trigonometric_identities_during_elimination() -> None:
    a = sp.Symbol("a")
    c, s = sp.cos(a), sp.sin(a)
    first = ((0, 0, 0), (c, s, 1))
    second = ((1, 0, c), (-s, c, 0))
    assert vectors.intersection(first, second, details=True) == (
        vectors.IntersectionResult("point", (c**2, sp.sin(2 * a) / 2, c), (c, s))
    )
    assert vectors.intersection(((0, 0), (c, 1 - s)), ((1, 0), (1 + s, c))) is None

    x1, x2, x3, x4 = axes = sp.symbols("x1:5")
    left = c * x1 + (1 - s) * x2 + x3
    right = (1 + s) * x1 + c * x2 + x4 - 1
    u, v = sp.symbols("u v")
    result = vectors.intersection(left, right, variables=axes, parameter=(u, v))
    assert isinstance(result, tuple)
    assert result[1] == u and result[3] == v
    substitutions = dict(zip(axes, result, strict=True))
    assert sp.simplify(left.subs(substitutions)) == 0
    assert sp.simplify(right.subs(substitutions)) == 0


def test_geometry_treats_float_components_as_exact_decimals() -> None:
    x, y, z = sp.symbols("x y z")
    assert vectors.intersection(((0, 0, 0), (0.1, 0.2, -0.3)), x + y + z - 1) is None
    lines = (((0, 0, 0), (0.1, 0.2, 0.3)), ((0.3, 0.6, 0.9), (1, 0, 0)))
    assert vectors.intersection(*lines) == tuple(
        map(sp.Rational, ("0.3", "0.6", "0.9"))
    )
    assert vectors.plane(lines=lines, form="normal") == (
        0,
        sp.Rational("0.3"),
        sp.Rational("-0.2"),
    )
    assert vectors.intersection(x + 0.1 * y - 0.1, x + 0.1 * y + 0.2) is None
    assert vectors.intersection(x + 0.1 * y - 0.1, y - 0.2, variables=(x, y)) == (
        sp.Rational("0.08"),
        sp.Rational("0.2"),
    )


def test_intersection_accepts_equalities_serialized_vectors_and_shared_parameter_names() -> (
    None
):
    t, z = sp.symbols("t z")
    line = ([pl.sympy_to_json(sp.S.Zero), 0, 0], sp.Tuple(2, 4, 6))
    equation = vectors.plane((0, 0, 1), normal=(0, 0, 1), form="equation")
    point = (sp.Rational(1, 3), sp.Rational(2, 3), 1)
    assert vectors.intersection(line, equation) == point
    assert vectors.intersection(line, pl.sympy_to_json(z - 1)) == point
    assert vectors.intersection((t, 2 * t), (1 - t, t), parameters=(t, t)) == point[:2]


def test_intersection_handles_hyperplanes_in_other_dimensions() -> None:
    x, y, u, v, t, t1 = sp.symbols("x y u v t t1")
    assert vectors.intersection(x + y, x - y - 1, variables=(x, y)) == (
        sp.Rational(1, 2),
        sp.Rational(-1, 2),
    )
    assert vectors.intersection(x, x - 1, variables=x) is None

    x1, x2, _, x4 = axes = sp.symbols("x1:5")
    vertical = vectors.plane((0, 0, 0, t), normal=(0, 0, 0, 1))
    result = vectors.intersection(
        x1 + x2, vertical, variables=axes, parameter=(u, v), details=True
    )
    assert result == vectors.IntersectionResult("flat", (-u, u, v, t))
    assert vectors.intersection(x1 + x2, vertical, variables=axes) == (
        -t1,
        t1,
        sp.Symbol("t2"),
        t,
    )
    assert vectors.intersection(((0, 0, 0, 0), (1, 2, 3, 4)), x4 - 3) == (
        sp.Rational(3, 4),
        sp.Rational(3, 2),
        sp.Rational(9, 4),
        3,
    )


def test_intersection_validates_affine_inputs_and_output_parameter_names() -> None:
    t, z = sp.symbols("t z")
    with pytest.raises(ValueError, match="requires an input parameter"):
        vectors.intersection((t, 0), ((0, 0), (1, 0)))
    with pytest.raises(ValueError, match="must be affine"):
        vectors.intersection((t**2, 0), ((0, 0), (1, 0)), parameters=(t, None))
    with pytest.raises(ValueError, match="must be affine"):
        vectors.intersection(z**2 - 1, z)
    with pytest.raises(ValueError, match="nonzero direction"):
        vectors.intersection(((0, 0, 0), (0, 0, 0)), z)
    with pytest.raises(ValueError, match="same dimension"):
        vectors.intersection(((0, 0), (1, 0)), z, variables=("x", "y", "z"))
    with pytest.raises(ValueError, match="output parameter names"):
        vectors.intersection(((0, t, 0), (1, 0, 0)), z, parameter=t)


def test_geometry_rejects_non_affine_piecewise_parametrizations() -> None:
    t = sp.Symbol("t")
    shifted = sp.Piecewise((t, t < 0), (t + 1, True))
    for component in (sp.sqrt(t**2), shifted):
        line = (component, t, 0)
        other = ((-1, 0, 0), (0, 1, 0))
        assert not same_parametric_line(line, (-1, t, 0), parameter=t)
        with pytest.raises(ValueError, match="must be affine"):
            vectors.intersection(line, other, parameters=(t, None))
        with pytest.raises(ValueError, match="must be affine"):
            vectors.plane(lines=(line, other), parameters=(t, None))


def test_intersection_resolves_and_validates_default_axes_by_name() -> None:
    x, y, z, x5 = sp.symbols("x y z x5")
    real_z = sp.Symbol("z", real=True)
    line = ((0, 0), (1, 1))
    for left, right in ((line, x + z - 1), (x + real_z - 1, line)):
        with pytest.raises(ValueError, match="'z' is outside the default axes"):
            vectors.intersection(left, right)
    with pytest.raises(ValueError, match="'x5' is outside the default axes"):
        vectors.intersection(((0, 0, 0, 0), (1, 1, 1, 1)), x5)
    assert vectors.intersection(line, x + z - 1, variables=(x, y)) == (1 - z, 1 - z)
    assert vectors.intersection(((0, 0, 1), (0, 0, 1)), real_z) == (0, 0, 0)
    assert vectors.intersection(real_z, y, parameter="u") == (-sp.Symbol("u"), 0, 0)
    with pytest.raises(ValueError, match="multiple plane symbols"):
        vectors.intersection(z + real_z, y)


def test_plane_checks_coordinate_names_regardless_of_symbol_assumptions() -> None:
    real_x = sp.Symbol("x", real=True)
    with pytest.raises(ValueError, match="coordinate symbols must be distinct"):
        vectors.plane((real_x, 0, 0), normal=(1, 0, 0))
    with pytest.raises(ValueError, match="coordinate symbols must be distinct"):
        vectors.plane((0, 0, 0), normal=(real_x, 0, 0))
    u, v, w = sp.symbols("u v w")
    assert (
        vectors.plane((real_x, 0, 0), normal=(1, 0, 0), variables=(u, v, w))
        == u - real_x
    )


def test_geometry_can_skip_final_output_simplification() -> None:
    a, t, z = sp.symbols("a t z")
    factor = sp.sin(a) ** 2 + sp.cos(a) ** 2
    assert vectors.plane((0, 0), normal=(factor, 0), form="normal") == (1, 0)
    assert vectors.plane((0, 0), normal=(factor, 0), form="normal", simplify=False) == (
        factor,
        0,
    )
    line = ((0, 0, 0), (factor, 0, 0))
    assert vectors.intersection(line, z) == (t, 0, 0)
    assert vectors.intersection(line, z, simplify=False) == (t * factor, 0, 0)
