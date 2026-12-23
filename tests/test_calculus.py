from __future__ import annotations

from typing import Any

import prairielearn as pl
import pytest
import sympy
from sympy.abc import x, y

import plutil.lenses as lenses_mod
from plutil.calculus import (
    approximate_area,
    arc_length,
    d,
    derivative,
    derivative_,
    differential,
    extrema,
    gradient,
    implicit_derivative,
    integrate,
    integrate_,
    mean_value_theorem,
    mvt,
    parametric_derivative,
    reimann_sum,
    secant,
    secant_,
    tangent,
    tangent_,
    tangent_line_of,
)
from plutil.common import eq
from plutil.credit import award_missing_constant
from plutil.feedback import missing_constant
from plutil.lenses import SympyQuestion
from plutil.tests.helpers import question_data


def test_implicit_derivative_applies_the_chain_rule() -> None:
    result = implicit_derivative(x**2 + x * y, (x, y), d="t")
    expected = ((2 * x + y) * d("x") + x * d("y")) / d("t")
    assert eq(result, expected)
    assert implicit_derivative(x**2, (), d="t") == x**2


def test_d_preserves_differential_symbols():
    dx = sympy.Symbol("dx")
    assert d(x) == d("x") == d(u=x) == dx
    assert derivative(x, d=x) == 1


def test_d_infers_the_actual_free_symbol():
    parameter = sympy.Symbol("t", positive=True)
    expression = parameter**2
    assert d(expression) == 2 * parameter
    assert d(expression, evaluate=False) == sympy.Derivative(expression, parameter)
    assert d(pl.sympy_to_json(x**3)) == 3 * x**2


def test_d_treats_constants_componentwise():
    assert d(3) is sympy.S.Zero
    assert d(sympy.Integral(x, (x, 0, 1))) is sympy.S.Zero
    assert d((3, sympy.pi)) == (0, 0)
    assert d(()) == ()


@pytest.mark.parametrize("expression", [x + y, (x, y)])
def test_d_requires_a_single_variable_across_the_input(expression):
    with pytest.raises(ValueError, match="Cannot infer a differentiation variable"):
        d(expression)


def test_unevaluated_d_requires_a_variable_for_constants():
    with pytest.raises(ValueError, match="Cannot infer a differentiation variable"):
        d(3, evaluate=False)
    assert derivative(3, d=x, evaluate=False) == sympy.Derivative(3, x)


def test_derivative_single_variable():
    assert eq(derivative(x**3 + 2 * x, d="x"), 3 * x**2 + 2)


def test_derivative_sequence_repeats_differentiation():
    assert eq(derivative(x**3, d=(x, x)), 6 * x)
    assert eq(derivative(x**3, d=["x", "x", "x"]), 6)


def test_derivative_sequence_mixed_partials():
    assert eq(derivative(x**2 * y**3, d=(x, "y")), 6 * x * y**2)


def test_derivative_sequence_unevaluated():
    result = derivative(x**2 * y, d=(x, y), evaluate=False)

    assert result == sympy.Derivative(x**2 * y, x, y)
    assert eq(result.doit(), 2 * x)


def test_derivative_rejects_empty_sequence():
    with pytest.raises(ValueError, match="at least one variable"):
        derivative(x, d=())


def test_derivative_partial_accepts_sequence():
    assert eq(derivative_(d=(x, x))(sympy.sin(x)), -sympy.sin(x))


@pytest.mark.parametrize(
    "vector",
    [
        (x**3, sympy.sin(x), 4),
        [x**3, sympy.sin(x), 4],
        sympy.Tuple(x**3, sympy.sin(x), 4),
        (pl.sympy_to_json(x**3), pl.sympy_to_json(sympy.sin(x)), 4),
    ],
)
def test_derivative_vector_inputs(vector):
    result = derivative(vector, d=x)

    assert d(vector) == result
    assert result == (3 * x**2, sympy.cos(x), 0)
    assert isinstance(result, tuple)
    assert all(isinstance(component, sympy.Expr) for component in result)


def test_derivative_vector_mixed_partials():
    assert derivative((x**3, x**2 * y**3), d=(x, y)) == (0, 6 * x * y**2)


def test_derivative_vector_unevaluated_and_partial():
    expected = (sympy.Derivative(x**3, x, x), sympy.Derivative(sympy.sin(x), x, x))

    assert derivative((x**3, sympy.sin(x)), d=(x, x), evaluate=False) == expected
    assert derivative_(d=(x, x), evaluate=False)((x**3, sympy.sin(x))) == expected


def test_derivative_vector_rejects_empty_variable_sequence():
    with pytest.raises(ValueError, match="at least one variable"):
        derivative((x, x**2), d=())


def test_gradient_returns_ordered_vector():
    expression = x**2 * y + y**2

    assert gradient(expression) == (2 * x * y, x**2 + 2 * y)
    assert gradient(expression, d=("y", x)) == (x**2 + 2 * y, 2 * x * y)
    assert gradient(3, d=(x, y)) == (0, 0)


def test_gradient_evaluates_at_vector_and_keyword_points():
    expression = x**2 * y + y**2
    json_point = tuple(pl.sympy_to_json(sympy.Integer(value)) for value in (2, 3))

    assert gradient(expression, d=(y, x), at=sympy.Tuple(2, 3)) == (13, 12)
    assert gradient(pl.sympy_to_json(expression), at=json_point) == (12, 10)
    assert gradient(expression, x=2, y=3) == (12, 10)
    assert gradient(expression, x=2) == (4 * y, 4 + 2 * y)
    assert gradient(expression, x=y, y=x) == (2 * x * y, y**2 + 2 * x)


def test_gradient_preserves_symbol_assumptions():
    positive_x = sympy.Symbol("x", positive=True)

    assert gradient(positive_x**2, d="x", x=2) == (4,)


def test_gradient_rejects_invalid_variables_and_points():
    with pytest.raises(ValueError, match="at least one variable"):
        gradient(3)
    with pytest.raises(ValueError, match="at least one variable"):
        gradient(x, d=())
    with pytest.raises(ValueError, match="distinct names"):
        gradient(x + y, d=(x, "x"))
    with pytest.raises(ValueError, match="point dimension"):
        gradient(x + y, at=(1,))
    with pytest.raises(ValueError, match="either `at` or point keywords"):
        gradient(x + y, at=(1, 2), x=1)


def test_parametric_derivative_of_curve_coordinate():
    t = sympy.Symbol("t")

    result = parametric_derivative(f_t=t**3, t=t, d=t**2)

    assert eq(result, sympy.Rational(3, 2) * t)


@pytest.mark.parametrize("parameter", ["t", sympy.Symbol("t")])
def test_parametric_derivative_sequence_repeats_differentiation(parameter):
    t = sympy.Symbol("t")

    result = parametric_derivative(t**3, t=parameter, d=(t**2, t**2))

    assert eq(result, sympy.Rational(3, 4) / t)


def test_parametric_derivative_sequence_supports_different_coordinates():
    t = sympy.Symbol("t")

    result = parametric_derivative(t**4, t=t, d=(t**2, t**3))

    assert eq(result, sympy.Rational(4, 3) / t)


def test_parametric_derivative_rejects_empty_sequence():
    t = sympy.Symbol("t")

    with pytest.raises(ValueError, match="at least one parametrized coordinate"):
        parametric_derivative(t**3, t=t, d=())


@pytest.mark.parametrize(
    ("simplify", "expected"),
    [
        (
            False,
            lambda t: (-(sympy.sin(t) ** 2) / sympy.cos(t) ** 2 - 1) / sympy.cos(t),
        ),
        (True, lambda t: -1 / sympy.cos(t) ** 3),
    ],
)
def test_parametric_derivative_simplification_modes(simplify, expected):
    t = sympy.Symbol("t")

    result = parametric_derivative(
        sympy.cos(t),
        t=t,
        d=(sympy.sin(t), sympy.sin(t)),
        simplify=simplify,
    )

    assert result == expected(t)


def test_differential_single_variable():
    assert differential(x**3, d="x") == 3 * x**2 * sympy.Symbol("dx")
    assert differential(5, d=x) == 0


def test_differential_sums_partial_derivatives_of_serialized_expression():
    z = sympy.Symbol("z")
    f = pl.sympy_to_json(z * x**2 * y)
    result = differential(f, d=[x, "y"])

    assert result.expand() == 2 * z * x * y * d(x) + z * x**2 * d(y)


def test_differential_preserves_variable_assumptions():
    positive_x = sympy.Symbol("x", positive=True)

    assert differential(positive_x**2, d=positive_x) == 2 * positive_x * d(x)


def test_differential_simplifies_evaluated_sum():
    f = x**2 * y**2 * (sympy.sin(y) ** 2 + sympy.cos(y) ** 2)

    assert differential(f, d=(x, y)) == 2 * x * y * (y * d(x) + x * d(y))


@pytest.mark.parametrize("variables", [(x, y), (y, x)])
def test_differential_unevaluated_preserves_variable_order(variables):
    f = x**2 * y
    result = differential(f, d=variables, evaluate=False)

    assert result.args == tuple(
        sympy.Derivative(f, variable) * d(variable) for variable in variables
    )
    assert sympy.simplify(result.doit()) == differential(f, d=(x, y))


def test_differential_rejects_empty_sequence():
    with pytest.raises(ValueError, match="at least one variable"):
        differential(x, d=())


@pytest.mark.parametrize("duplicate", ["x", sympy.Symbol("x", real=True)])
def test_differential_rejects_duplicate_variable_names(duplicate):
    with pytest.raises(ValueError, match="distinct variable names"):
        differential(x, d=(x, duplicate))


@pytest.mark.parametrize("dx", [sympy.Symbol("dx"), sympy.Symbol("dx", real=True)])
def test_differential_rejects_generated_names_matching_input_variables(dx):
    with pytest.raises(ValueError, match=r"`dx` conflicts with an input symbol name"):
        differential(x, d=(x, dx))


@pytest.mark.parametrize("dx", [sympy.Symbol("dx"), sympy.Symbol("dx", real=True)])
def test_differential_rejects_generated_names_matching_free_symbols(dx):
    with pytest.raises(ValueError, match=r"`dx` conflicts with an input symbol name"):
        differential(x * dx, d=x)


def test_integrate_indefinite_adds_constant():
    indefinite = integrate(x, d="x")

    assert eq(indefinite, x**2 / 2 + sympy.Symbol("C"))


def test_integrate_indefinite_accepts_symbol():
    indefinite = integrate(x, d=x)

    assert eq(indefinite, x**2 / 2 + sympy.Symbol("C"))


def test_integrate_reciprocal_uses_log_absolute_value():
    indefinite = integrate(1 / x, d=x)

    assert eq(indefinite, sympy.log(sympy.Abs(x)) + sympy.Symbol("C"))


def test_integrate_indefinite_skips_false_constant():
    indefinite = integrate(x, d="x", C=False)

    assert eq(indefinite, x**2 / 2)


def test_integrate_definite_respects_bounds():
    definite = integrate(x, d="x", bounds=(0, 1))

    assert eq(definite, sympy.Rational(1, 2))


def test_integrate_known_point_shifts_antiderivative():
    shifted = integrate(2 * x, d="x", known_antideriv_point=(0, 5))

    assert eq(shifted, x**2 + 5)


@pytest.mark.parametrize(
    "vector",
    [
        (x, 2 * x, 3),
        [x, 2 * x, 3],
        sympy.Tuple(x, 2 * x, 3),
        (pl.sympy_to_json(x), pl.sympy_to_json(2 * x), 3),
    ],
)
@pytest.mark.parametrize("constant", [None, False])
def test_integrate_vector_inputs(vector, constant):
    result = integrate(vector, d=x, C=constant)

    assert result == (x**2 / 2, x**2, 3 * x)
    assert isinstance(result, tuple)
    assert all(isinstance(component, sympy.Expr) for component in result)


@pytest.mark.parametrize(
    ("constant", "expected_constants"),
    [
        ("K", sympy.symbols("K_1 K_2 K_3")),
        (sympy.Symbol("K"), sympy.symbols("K_1 K_2 K_3")),
        (
            sympy.Symbol("A", positive=True),
            sympy.symbols("A_1 A_2 A_3", positive=True),
        ),
    ],
)
def test_integrate_vector_uses_constant_as_template(constant, expected_constants):
    first, second, third = expected_constants

    assert integrate((x, 2 * x, 0), d=x, C=constant) == (
        x**2 / 2 + first,
        x**2 + second,
        third,
    )
    assert integrate_(d=x, C=constant)((x, 2 * x, 0)) == (
        x**2 / 2 + first,
        x**2 + second,
        third,
    )


def test_integrate_vector_adds_independent_default_constants():
    c_1, c_2 = sympy.symbols("C_1 C_2")
    expected = (x**2 / 2 + c_1, x**2 + c_2)

    assert integrate((x, 2 * x), d=x) == expected
    assert integrate_(d=x)((x, 2 * x)) == expected


def test_integrate_vector_respects_bounds_and_log_absolute_value():
    assert integrate((x, 2 * x), d=x, bounds=(0, 1)) == (
        sympy.Rational(1, 2),
        1,
    )
    assert integrate((1 / x, x), d=x, C=None) == (sympy.log(sympy.Abs(x)), x**2 / 2)


@pytest.mark.parametrize("bounds", [None, (0, 1)])
def test_integrate_vector_unevaluated_and_partial(bounds):
    limits = x if bounds is None else (x, *bounds)
    expected = (sympy.Integral(x, limits), sympy.Integral(2 * x, limits))

    assert integrate((x, 2 * x), d=x, bounds=bounds, evaluate=False) == expected
    assert integrate_(d=x, bounds=bounds, evaluate=False)((x, 2 * x)) == expected


@pytest.mark.parametrize(
    "value",
    [
        (4, 5),
        sympy.Tuple(4, 5),
        tuple(pl.sympy_to_json(sympy.Integer(component)) for component in (4, 5)),
    ],
)
def test_integrate_vector_known_point(value):
    assert integrate((2 * x, 3 * x**2), d=x, known_antideriv_point=(1, value)) == (
        x**2 + 3,
        x**3 + 4,
    )
    assert integrate_(d=x, known_antideriv_point=(1, value))((2 * x, 3 * x**2)) == (
        x**2 + 3,
        x**3 + 4,
    )


def test_integrate_vector_known_point_requires_matching_dimension():
    with pytest.raises(ValueError, match="point dimension must match the vector"):
        integrate((x, 2 * x), d=x, C=None, known_antideriv_point=(0, (5,)))


def test_integrate_known_point_requires_matching_value_kind():
    with pytest.raises(TypeError, match="must have a vector value"):
        integrate((x, 2 * x), d=x, C=None, known_antideriv_point=(0, 5))
    with pytest.raises(TypeError, match="must have a scalar value"):
        integrate(x, d=x, C=None, known_antideriv_point=(0, (5,)))


def test_calculus_operations_preserve_empty_vectors():
    assert derivative((), d=x) == ()
    assert integrate((), d=x) == ()


def test_tangent_of_through_differentiates_function_at_point():
    line = tangent(f=x**2, d=x, at=(2, 4))

    assert eq(line, 4 * x - 4)


def test_tangent_of_through_accepts_precomputed_derivative():
    t = sympy.Symbol("t")
    line = tangent(df=3 * t**2, d=t, at=(2, 7))

    assert eq(line, 12 * t - 17)


def test_tangent_of_through_supports_custom_output_variable_name():
    u = sympy.Symbol("u")
    line = tangent(f=u**3, d=u, at=(1, 5), y0_name="v")

    assert eq(line, 3 * u + 2)


def test_tangent_of_through_requires_function_or_derivative():
    with pytest.raises(ValueError, match="At least one of f and df must be specified"):
        # This intentionally exercises runtime validation for an invalid call.
        tangent(d=x, at=(2, 4))  # pyright: ignore[reportCallIssue]


def test_mvt_returns_solutions_and_average_value():
    solutions, average = mvt(x**2, d=x, bounds=(0, 2))

    assert solutions == (2 * sympy.sqrt(3) / 3,)
    assert eq(average, sympy.Rational(4, 3))


def test_mvt_excludes_solutions_outside_bounds():
    solutions, average = mvt(x**2, d=x, bounds=(1, 2))

    assert solutions == (sympy.sqrt(21) / 3,)
    assert eq(average, sympy.Rational(7, 3))


def test_mvt_returns_multiple_solutions():
    solutions, average = mvt(x**2, d=x, bounds=(-2, 2))

    expected = 2 * sympy.sqrt(3) / 3
    assert set(solutions) == {-expected, expected}
    assert eq(average, sympy.Rational(4, 3))


def test_mvt_rejects_zero_width_interval():
    with pytest.raises(ZeroDivisionError):
        mvt(x**2, d=x, bounds=(1, 1))


def test_mvt_rejects_reversed_interval():
    with pytest.raises(ValueError):
        mvt(x**2, d=x, bounds=(2, 1))


def test_mean_value_theorem_is_deprecated_alias_for_mvt():
    expected = mvt(x**2, d=x, bounds=(0, 2))

    with pytest.warns(DeprecationWarning, match=r"Use plutil\.calculus\.mvt\(\)"):
        assert mean_value_theorem(x**2, d=x, bounds=(0, 2)) == expected


def test_extrema_returns_local_extrema_and_skips_stationary_inflections():
    assert extrema(x**3 - 3 * x, d=x) == ((-1, 2), (1, -2))
    assert extrema(f=x**3, d=x) == ()


def test_extrema_accepts_a_precomputed_derivative():
    t = sympy.Symbol("t", real=True)
    assert extrema(df=3 * t**2 - 3, d="t") == ((-1, 2), (1, -2))
    assert extrema(df=2 * t, d=t, t=sympy.Interval(-1, 2)) == (
        (-1, 1),
        (0, 0),
        (2, 4),
    )


def test_extrema_prefers_the_function_when_both_are_given():
    assert extrema(f=x**2 + 5, df=0, d=x) == ((0, 5),)


def test_extrema_requires_a_function_or_derivative():
    with pytest.raises(ValueError, match="At least one of f and df must be specified"):
        extrema(d=x)


def test_extrema_uses_named_domain_and_checks_closed_endpoints():
    domain = sympy.Interval.Lopen(-2, 3)
    assert extrema(x**2, d="x", x=domain) == ((0, 0), (3, 9))
    assert extrema(x**2, d=x, x=domain, check_endpoints=False) == ((0, 0),)
    assert extrema(x**2, d=x, x=sympy.Interval(0, 3), check_endpoints=False) == ()


def test_extrema_finds_a_corner_with_nonzero_slopes():
    real_x = sympy.Symbol("x", real=True)
    assert extrema(sympy.Abs(real_x) + real_x / 2, d="x") == ((0, 0),)


@pytest.mark.parametrize(
    ("method", "n", "expected"),
    [
        ("left", 2, sympy.Rational(1, 8)),
        ("left", 4, sympy.Rational(7, 32)),
        ("right", 2, sympy.Rational(5, 8)),
        ("right", 4, sympy.Rational(15, 32)),
        ("midpoint", 2, sympy.Rational(5, 16)),
        ("midpoint", 4, sympy.Rational(21, 64)),
    ],
)
def test_reimann_sum_supports_each_method(method, n, expected):
    area = reimann_sum(x**2, d="x", bounds=(0, 1), n=n, method=method)

    assert eq(area, expected)


@pytest.mark.parametrize(
    ("method", "n", "expected"),
    [
        ("left", 2, sympy.Rational(1, 8)),
        ("left", 4, sympy.Rational(7, 32)),
        ("right", 2, sympy.Rational(5, 8)),
        ("right", 4, sympy.Rational(15, 32)),
        ("midpoint", 2, sympy.Rational(5, 16)),
        ("midpoint", 4, sympy.Rational(21, 64)),
    ],
)
def test_reimann_sum_uses_table_values_for_each_method(method, n, expected):
    table = {
        0: 0,
        0.125: sympy.Rational(1, 64),
        0.25: sympy.Rational(1, 16),
        0.375: sympy.Rational(9, 64),
        0.5: sympy.Rational(1, 4),
        0.625: sympy.Rational(25, 64),
        0.75: sympy.Rational(9, 16),
        0.875: sympy.Rational(49, 64),
        1: 1,
    }

    area = reimann_sum(table, d="x", bounds=(0, 1), n=n, method=method)

    assert eq(area, expected)


def test_reimann_sum_preserves_native_numeric_table_results() -> None:
    area = reimann_sum({0: 0, 0.5: 1}, d="x", bounds=(0, 1), n=2, method="left")

    assert isinstance(area, float)
    assert area == 0.5


def test_approximate_area_is_deprecated_alias_for_reimann_sum():
    table = {0: 0, 0.5: 1}
    expected = reimann_sum(table, d=x, bounds=(0, 1), n=2, method="left")

    with pytest.warns(
        DeprecationWarning, match=r"Use plutil\.calculus\.reimann_sum\(\)"
    ):
        result = approximate_area(table, d=x, bounds=(0, 1), n=2, method="left")

    assert result == expected


def test_award_missing_constant_credit_grants_partial_credit(monkeypatch):
    calls = []
    monkeypatch.setattr(
        lenses_mod.pl,
        "set_weighted_score_data",
        lambda data: calls.append(data),
    )

    data = question_data(
        submitted_answers={"answer": pl.to_json(x**2)},
        correct_answers={"answer": "x^2 + C"},
        partial_scores={"answer": {"score": 0.0}},
    )

    awarded = award_missing_constant(SympyQuestion(data, "answer", variables=["x"]))

    assert awarded is True
    assert data["partial_scores"]["answer"]["score"] == 0.8
    assert data["partial_scores"]["answer"].get("feedback") == missing_constant()
    assert len(calls) == 1


def test_award_missing_constant_credit_accepts_custom_constant_name(monkeypatch):
    calls = []
    monkeypatch.setattr(
        lenses_mod.pl,
        "set_weighted_score_data",
        lambda data: calls.append(data),
    )

    data = question_data(
        submitted_answers={"answer": pl.to_json(x**2)},
        correct_answers={"answer": "x^2 + K"},
        partial_scores={"answer": {"score": 0.0}},
    )

    awarded = award_missing_constant(
        SympyQuestion(data, "answer", variables=["x"]),
        C="K",
    )

    assert awarded is True
    assert data["partial_scores"]["answer"]["score"] == 0.8
    assert data["partial_scores"]["answer"].get("feedback") == missing_constant("K")
    assert len(calls) == 1


def test_award_missing_constant_credit_skips_already_correct_answers(monkeypatch):
    calls = []
    monkeypatch.setattr(
        lenses_mod.pl,
        "set_weighted_score_data",
        lambda data: calls.append(data),
    )

    data = question_data(partial_scores={"answer": {"score": 1.0}})

    assert award_missing_constant(SympyQuestion(data, "answer")) is False
    assert calls == []


def test_award_missing_constant_credit_does_not_grant_credit_for_other_answers(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        lenses_mod.pl,
        "set_weighted_score_data",
        lambda data: calls.append(data),
    )

    data = question_data(
        submitted_answers={"answer": pl.to_json(x**2 + 1)},
        correct_answers={"answer": "x^2 + C"},
        partial_scores={"answer": {"score": 0.0}},
    )

    assert (
        award_missing_constant(SympyQuestion(data, "answer", variables=["x"])) is False
    )
    assert data["partial_scores"]["answer"]["score"] == 0.0
    assert len(calls) == 0


def test_tangent_of_returns_tangent_line():
    assert eq(tangent(x**2, x=1), 2 * x - 1)


def test_tangent_of_treats_unbound_symbols_as_constants():
    assert eq(tangent(y * x**2, x=1), y * (2 * x - 1))


def test_tangent_of_with_several_bindings_returns_tangent_plane():
    assert eq(tangent(x**2 + y**2, x=1, y=2), 2 * x + 4 * y - 5)


def test_tangent_of_finds_symbols_with_assumptions():
    real_x = sympy.Symbol("x", real=True)

    assert eq(tangent(real_x**2, x=1), 2 * real_x - 1)


def test_tangent_of_can_skip_simplification():
    result = tangent(x**2, simplify=False, x=1)

    assert result == 1 + 2 * (x - 1)


def test_tangent_of_rejects_non_differentiable_point():
    with pytest.raises(ValueError, match="not finite"):
        tangent(sympy.sqrt(x), x=0)


def test_tangent_of_requires_a_point():
    with pytest.raises(TypeError, match="Bind at least one variable"):
        tangent(x**2)


def test_tangent_of__builds_reusable_transformation():
    tangent = tangent_(x=0)

    assert eq(tangent(sympy.exp(x)), x + 1)
    assert eq(tangent(sympy.sin(x)), x)


def test_tangent_of__requires_a_point_eagerly():
    with pytest.raises(TypeError, match="Bind at least one variable"):
        tangent_()


def test_secant_of_returns_secant_line():
    assert eq(secant(x**2, x=(1, 3)), 4 * x - 3)


def test_secant_of_accepts_symbolic_endpoints():
    h = sympy.Symbol("h", nonzero=True)

    assert eq(secant(x**2, x=(1, 1 + h)), 1 + (2 + h) * (x - 1))


def test_secant_of_rejects_coincident_endpoints():
    with pytest.raises(ValueError, match="must be distinct"):
        secant(x**2, x=(2, 2))


def test_secant_of_rejects_non_finite_endpoint():
    with pytest.raises(ValueError, match="not finite"):
        secant(1 / x, x=(0, 1))


@pytest.mark.parametrize(
    "endpoints",
    [{}, {"x": (0, 1), "y": (0, 1)}, {"x": 1}, {"x": (0, 1, 2)}],
)
def test_secant_of_requires_one_pair_of_endpoints(endpoints: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match="endpoints"):
        secant(x**2, **endpoints)


def test_secant_of__builds_reusable_transformation():
    secant = secant_(x=(0, 2))

    assert eq(secant(x**2), 2 * x)
    assert eq(secant(x**3), 4 * x)


def test_secant_of__validates_endpoints_eagerly():
    with pytest.raises(TypeError, match="endpoints"):
        secant_(x=1)  # type: ignore[arg-type]


def test_secant_of_parametric_curve():
    t = sympy.Symbol("t")
    line = secant(x_t=t**2, y_t=t**3, t=(1, 2))

    assert eq(line, sympy.Rational(7, 3) * x - sympy.Rational(4, 3))


def test_secant_of_parametric_circle():
    t = sympy.Symbol("t")
    line = secant(x_t=sympy.cos(t), y_t=sympy.sin(t), t=(0, sympy.pi / 2))

    assert eq(line, 1 - x)


def test_secant_of_parametric_supports_custom_output_variable():
    t, u = sympy.symbols("t u")

    assert eq(secant(x_t=2 * t, y_t=t**2, out_x="u", t=(0, 2)), u)


def test_secant_of_parametric_finds_symbols_with_assumptions():
    t = sympy.Symbol("t", positive=True)

    assert eq(
        secant(x_t=t**2, y_t=t**3, t=(1, 2)),
        sympy.Rational(7, 3) * x - sympy.Rational(4, 3),
    )


def test_secant_of_parametric_can_skip_simplification():
    t = sympy.Symbol("t")
    result = secant(x_t=t**2, y_t=t**3, simplify=False, t=(1, 2))

    assert eq(result, sympy.Rational(7, 3) * x - sympy.Rational(4, 3))


def test_secant_of_parametric_rejects_vertical_secant():
    t = sympy.Symbol("t")

    with pytest.raises(ZeroDivisionError, match="secant is vertical"):
        secant(x_t=t**2, y_t=t, t=(-1, 1))


def test_secant_of_parametric_rejects_coincident_endpoints():
    t = sympy.Symbol("t")

    with pytest.raises(ValueError, match="distinct"):
        secant(x_t=t**2, y_t=t**3, t=(2, 2))


def test_secant_of_parametric_rejects_non_finite_endpoint():
    t = sympy.Symbol("t")

    with pytest.raises(ValueError, match="not finite"):
        secant(x_t=t, y_t=1 / t, t=(0, 1))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"f": x**2, "x_t": x, "y_t": x**2, "x": (0, 1)}, "not both"),
        ({"x_t": x, "x": (0, 1)}, "`y_t` is required"),
        ({"y_t": x**2, "x": (0, 1)}, "`x_t` is required"),
        ({"x_t": x, "y_t": x**2}, "Bind exactly one variable"),
        ({"x_t": x, "y_t": x**2, "x": 1}, "Expected a pair"),
        ({}, "`f` is required"),
    ],
)
def test_secant_of_rejects_mixed_or_incomplete_forms(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        secant(**kwargs)


@pytest.mark.parametrize("keyword", ["x_t", "y_t", "out_x"])
def test_secant_of__rejects_parametric_form_eagerly(keyword: str) -> None:
    with pytest.raises(
        TypeError, match=f"parametric form is not supported.*`{keyword}`"
    ):
        secant_(**{keyword: x, "t": (0, 1)})


def test_tangent_line_of_is_deprecated_alias_for_through_form():
    with pytest.warns(DeprecationWarning, match=r"tangent"):
        line = tangent_line_of(f=x**2, d=x, at=(2, 4))

    assert eq(line, 4 * x - 4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"d": x, "at": (2, 4), "x": 1}, "not both"),
        ({"d": x}, "`at` is required"),
        ({"at": (2, 4)}, "`d` is required"),
        ({"df": 2 * x, "x": 1}, "`d` is required"),
    ],
)
def test_tangent_of_rejects_mixed_or_incomplete_forms(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        tangent(f=x**2, **kwargs)


def test_tangent_of__supports_through_form():
    tangent = tangent_(d=x, at=(2, 4))

    assert eq(tangent(x**2), 4 * x - 4)


def test_tangent_of__rejects_mixed_forms_eagerly():
    with pytest.raises(TypeError, match="not both"):
        tangent_(d=x, at=(2, 4), x=1)  # pyright: ignore[reportArgumentType]


def test_tangent_of_parametric_curve():
    t = sympy.Symbol("t")
    line = tangent(x_t=t**2, y_t=t**3, t=1)

    assert eq(line, sympy.Rational(3, 2) * x - sympy.Rational(1, 2))


def test_tangent_of_parametric_circle():
    t = sympy.Symbol("t")
    line = tangent(x_t=sympy.cos(t), y_t=sympy.sin(t), t=sympy.pi / 4)

    assert eq(line, sympy.sqrt(2) - x)


def test_tangent_of_parametric_allows_horizontal_tangent():
    t = sympy.Symbol("t")

    assert eq(tangent(x_t=t, y_t=t**2, t=0), 0)


def test_tangent_of_parametric_supports_custom_output_variable():
    t, u = sympy.symbols("t u")

    assert eq(tangent(x_t=2 * t, y_t=t**2, out_x="u", t=1), u - 1)


def test_tangent_of_parametric_accepts_output_symbol_with_assumptions():
    t = sympy.Symbol("t")
    real_x = sympy.Symbol("x", real=True)
    line = tangent(x_t=2 * t, y_t=t**2, out_x=real_x, t=1)

    assert line.free_symbols == {real_x}
    assert eq(line, real_x - 1)


def test_tangent_of_parametric_finds_symbols_with_assumptions():
    t = sympy.Symbol("t", positive=True)

    assert eq(
        tangent(x_t=t**2, y_t=t**3, t=1),
        sympy.Rational(3, 2) * x - sympy.Rational(1, 2),
    )


def test_tangent_of_parametric_can_skip_simplification():
    t = sympy.Symbol("t")
    result = tangent(x_t=t**2, y_t=t**3, simplify=False, t=1)

    assert eq(result, sympy.Rational(3, 2) * x - sympy.Rational(1, 2))


def test_tangent_of_parametric_rejects_vertical_tangent():
    t = sympy.Symbol("t")

    with pytest.raises(ZeroDivisionError, match="dx/dt is zero"):
        tangent(x_t=t**2, y_t=t, t=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"f": x**2, "y_t": x**2, "x": 1}, "not both"),
        ({"y_t": x**2, "d": x, "at": (1, 1)}, "not both"),
        ({"x_t": x, "y_t": x**2, "at": (1, 1), "x": 1}, "not both"),
        ({"x_t": x}, "`y_t` is required"),
        ({"y_t": x**2, "x": 1}, "`x_t` is required"),
        ({"x_t": x, "y_t": x**2}, "Bind exactly the curve parameter"),
        ({"x_t": x, "y_t": x**2, "x": 1, "y": 2}, "Bind exactly the curve parameter"),
    ],
)
def test_tangent_of_parametric_rejects_mixed_or_incomplete_forms(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        tangent(**kwargs)


@pytest.mark.parametrize("keyword", ["x_t", "y_t", "out_x"])
def test_tangent_of__rejects_parametric_form_eagerly(keyword: str) -> None:
    with pytest.raises(
        TypeError, match=f"parametric form is not supported.*`{keyword}`"
    ):
        tangent_(**{keyword: x, "t": 1})


def test_arc_length_of_graph_of_function():
    length = arc_length(
        t=x, y_t=sympy.Rational(2, 3) * x ** sympy.Rational(3, 2), bounds=(0, 3)
    )

    assert eq(length, sympy.Rational(14, 3))


def test_arc_length_of_defaults_x_t_to_parameter():
    t = sympy.Symbol("t")

    assert eq(arc_length(t=t, y_t=2 * t, bounds=(0, 1)), sympy.sqrt(5))


def test_arc_length_of_parametric_curve():
    t = sympy.Symbol("t")
    length = arc_length(
        t=t, x_t=3 * sympy.cos(t), y_t=3 * sympy.sin(t), bounds=(0, 2 * sympy.pi)
    )

    assert eq(length, 6 * sympy.pi)


def test_arc_length_of_accepts_precomputed_derivatives():
    t = sympy.Symbol("t")

    assert eq(arc_length(t=t, dx_t=3, dy_t=4, bounds=(0, 2)), 10)


def test_arc_length_of_defaults_dx_t_to_one():
    length = arc_length(t=x, dy_t=sympy.sqrt(x), bounds=(0, 3))

    assert eq(length, sympy.Rational(14, 3))


def test_arc_length_of_without_bounds_adds_constant():
    t = sympy.Symbol("t")

    assert eq(arc_length(t=t, dx_t=3, dy_t=4), 5 * t)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"y_t": x**2, "dy_t": 2 * x}, "not both"),
        ({"x_t": x, "dy_t": 2 * x}, "not both"),
        ({"y_t": x**2, "dx_t": 1}, "not both"),
        ({"dx_t": 1}, "`dy_t` is required"),
        ({"x_t": x}, "`y_t` is required"),
        ({}, "`y_t` or `dy_t` is required"),
    ],
)
def test_arc_length_of_rejects_mixed_or_incomplete_forms(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        arc_length(t=x, **kwargs)
