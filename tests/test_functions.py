from __future__ import annotations

from typing import Any

import prairielearn as pl
import pytest
import sympy
from sympy.abc import s, t, x, y

from plutil import (
    VectorInput,
    domain,
    eval_at,
    eval_at_,
    evalf_at,
    evalf_at_,
    finite_at,
)
from plutil.common import eq
from plutil.functions import rearrange, translate_through, translate_through_


def test_domain_allows_complex_values_of_roots() -> None:
    assert domain(sympy.sqrt(x), d=x) == sympy.S.Reals


def test_domain_excludes_singularities_of_negative_powers() -> None:
    result = domain(1 / sympy.sqrt(x), d=x)

    assert result == sympy.Complement(sympy.S.Reals, sympy.FiniteSet(0))


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (1 / (x**2 - 1), sympy.Complement(sympy.S.Reals, sympy.FiniteSet(-1, 1))),
        (1 / (x**2 + 1), sympy.S.Reals),
    ],
)
def test_domain_only_excludes_real_poles(
    expression: sympy.Expr, expected: sympy.Set
) -> None:
    assert domain(expression, d=x) == expected


def test_domain_preserves_unresolved_conditions() -> None:
    parameter = sympy.Symbol("a", real=True)

    result = domain(1 / (x**5 - x + parameter), d=x)

    assert result.has(sympy.ConditionSet)


def test_domain_rejects_non_expression_input() -> None:
    invalid: Any = sympy.FiniteSet(1)

    with pytest.raises(TypeError, match="Expected an expression"):
        domain(invalid, d=x)


def test_rearrange_eqn_solves_for_requested_linear_variable():
    assert eq(rearrange(sympy.Eq(x, t - 3), isolate=t), x + 3)


def test_rearrange_eqn_infers_variable_from_keyword():
    assert eq(rearrange(x=t + 1), x - 1)


def test_rearrange_eqn_infers_keyword_variable_when_rhs_is_constant():
    assert eq(rearrange(x=3), 3)


def test_rearrange_eqn_inferred_keyword_eqn_still_needs_isolate():
    with pytest.raises(TypeError, match="`isolate` is required"):
        rearrange(x=t + s)


def test_rearrange_eqn_inferred_keyword_eqn_can_handle_multiple_vars():
    assert eq(rearrange(x=t + s, isolate=t), x - s)


def test_rearrange_eqn_keyword_allows_explicit_isolation_variable():
    assert eq(rearrange(x=t + 1, isolate=t), x - 1)


def test_rearrange_eqn_falls_back_for_unique_nonlinear_solution():
    assert eq(rearrange(sympy.Eq(t**2, 0), isolate=t), 0)


def test_rearrange_eqn_rejects_multiple_solutions():
    with pytest.raises(ValueError, match="Expected exactly one solution"):
        rearrange(sympy.Eq(t**2, 4), isolate=t)


@pytest.mark.parametrize(
    ("equation", "solution_count"),
    [
        (sympy.Eq(t, t + 1), "0"),
        (sympy.Eq(t, t), "infinitely many"),
    ],
)
def test_rearrange_eqn_rejects_evaluated_boolean_equations(
    equation: sympy.Basic, solution_count: str
):
    with pytest.raises(ValueError, match=f"got {solution_count}"):
        rearrange(equation, isolate=t)


def test_rearrange_eqn_wraps_unsupported_solver_error(
    monkeypatch: pytest.MonkeyPatch,
):
    def unsupported_solver(*_args: object, **_kwargs: object) -> None:
        raise NotImplementedError

    monkeypatch.setattr(sympy, "solve", unsupported_solver)

    with pytest.raises(ValueError, match="SymPy could not solve the equation"):
        rearrange(sympy.Eq(t**2, 4), isolate=t)


def test_rearrange_eqn_requires_isolate_for_positional_equation():
    with pytest.raises(TypeError, match="`isolate` is required"):
        rearrange(sympy.Eq(x, t - 3))


def test_rearrange_eqn_rejects_multiple_keyword_equations():
    with pytest.raises(TypeError, match="exactly one equation"):
        rearrange(x=t + 1, y=t - 1)


def test_rearrange_eqn_requires_an_equation():
    with pytest.raises(TypeError, match="must be a SymPy Eq"):
        rearrange(t - 1, isolate=t)


def test_eval_at_substitutes_values_and_leaves_unbound_symbols():
    result = eval_at(x + y, x=2)

    assert isinstance(result, sympy.Expr)
    assert eq(result, y + 2)


def test_eval_at_substitutes_numeric_values_and_simplifies() -> None:
    assert eval_at((x + 1) ** 2, x=2) == 9
    assert eval_at(x**2 - y**2, x=y) == 0


def test_eval_at_matches_symbols_with_assumptions() -> None:
    real_x = sympy.Symbol("x", real=True)

    assert eval_at(real_x**2 + 1, x=3) == 10
    assert eval_at((real_x, x**2 + y), x=3, y=None) == (3, y + 9)


@pytest.mark.parametrize(
    "vector",
    [
        (x / 2, x**2),
        [x / 2, x**2],
        sympy.Tuple(x / 2, x**2),
        (pl.sympy_to_json(x / 2), pl.sympy_to_json(x**2)),
    ],
)
def test_evaluation_accepts_vector_inputs(vector: VectorInput) -> None:
    expected = (sympy.Rational(3, 2), sympy.Integer(9))

    assert eval_at(vector, x=3) == expected
    assert eval_at_(x=3)(vector) == expected
    assert finite_at(vector, x=3) == expected
    assert evalf_at(vector, x=3) == (1.5, 9.0)
    assert evalf_at_(x=3)(vector) == (1.5, 9.0)


def test_symbolic_vector_evaluation_respects_simplify_false() -> None:
    expr = (y**2 - 1) / (y - 1)
    vector = (x + expr,)

    assert eval_at(vector, x=0, simplify=False) == (expr,)
    assert finite_at(vector, x=0, simplify=False) == (expr,)
    assert eval_at(vector, x=0) == (y + 1,)
    assert finite_at(vector, x=0) == (y + 1,)


@pytest.mark.parametrize(
    "value",
    [sympy.FiniteSet(1), sympy.true, sympy.Tuple(1, sympy.FiniteSet(2))],
)
def test_eval_at_rejects_non_expression_inputs(value: sympy.Basic) -> None:
    invalid: Any = value

    with pytest.raises(TypeError, match="Expected"):
        eval_at(invalid)


@pytest.mark.parametrize(
    "substitution_result",
    [sympy.FiniteSet(1), sympy.true, sympy.Tuple(1, 2)],
)
def test_eval_at_rejects_non_expression_substitution_results(
    substitution_result: sympy.Basic,
) -> None:
    class NonExprReturningExpr(sympy.Expr):
        def _eval_subs(self, old: sympy.Basic, new: sympy.Basic) -> sympy.Basic:
            return substitution_result

    with pytest.raises(
        TypeError, match=rf"Expected a SymPy Expr.*{type(substitution_result).__name__}"
    ):
        eval_at(NonExprReturningExpr(), x=1)


def test_evalf_at_returns_a_float_for_numeric_expressions() -> None:
    assert evalf_at(x / 2, x=3) == pytest.approx(1.5)


def test_evalf_at_rejects_non_expression_evaluation_results() -> None:
    class SetEvaluatingExpr(sympy.Expr):
        def _eval_evalf(self, prec: int) -> Any:
            return sympy.FiniteSet(1)

    with pytest.raises(TypeError, match=r"Expected a SymPy Expr.*FiniteSet"):
        evalf_at(SetEvaluatingExpr())


@pytest.mark.parametrize("expression", [x, (1, x)])
def test_evalf_at_wraps_non_numeric_conversion_errors(
    expression: sympy.Expr | VectorInput,
) -> None:
    with pytest.raises(ValueError, match=r"Could not evaluate as float: x") as exc_info:
        evalf_at(expression)

    assert isinstance(exc_info.value.__cause__, TypeError)


def test_translate_through__shifts_function_to_hit_target_point():
    translate = translate_through_(x=0, y=2)

    assert eq(translate(x**2), x**2 + 2)


def test_translate_through__requires_output_binding():
    with pytest.raises(ValueError, match="not found in bindings"):
        translate_through_(x=0)


@pytest.mark.parametrize(
    ("vector", "target"),
    [
        ((x + y, x**2), [7, 10]),
        ([x + y, x**2], sympy.Tuple(7, 10)),
        (
            sympy.Tuple(x + y, x**2),
            (pl.sympy_to_json(sympy.Integer(7)), pl.sympy_to_json(sympy.Integer(10))),
        ),
        ((pl.sympy_to_json(x + y), pl.sympy_to_json(x**2)), (7, 10)),
    ],
)
def test_translate_through_vector_inputs(vector: VectorInput, target: VectorInput):
    translated = translate_through(vector, y0_name="z", x=2, y=1, z=target)

    assert translated == (x + y + 4, x**2 + 6)
    assert eval_at(translated, x=2, y=1) == (7, 10)
    assert translate_through_(y0_name="z", x=2, y=1, z=target)(vector) == translated


def test_translate_through_rejects_mismatched_vector_dimensions():
    with pytest.raises(ValueError, match="equal dimension"):
        translate_through((x, x**2), x=2, y=(5,))


def test_translate_through_requires_matching_scalar_or_vector_target():
    with pytest.raises(TypeError, match="function and target"):
        translate_through((x,), x=2, y=5)
    with pytest.raises(TypeError, match="function and target"):
        translate_through(x, x=2, y=(5,))


def test_translate_through_requires_scalar_input_bindings():
    with pytest.raises(TypeError, match="Input binding `x` must be scalar"):
        translate_through((x,), x=(2,), y=(5,))


def test_finite_at_returns_simplified_value():
    assert finite_at((x + 1) ** 2, x=2) == 9


def test_finite_at_leaves_unbound_symbols():
    assert eq(finite_at(x + y, x=2), y + 2)


@pytest.mark.parametrize(
    "expression",
    [1 / x, sympy.log(x), (x**2 - 1) / (x - 1) - x - 1 + 1 / x],
)
def test_finite_at_rejects_non_finite_values(expression: sympy.Expr) -> None:
    with pytest.raises(ValueError, match="not finite"):
        finite_at(expression, x=0)


@pytest.mark.parametrize(
    "expression", [(x**2 - 1) / (x - 1), (0, (x**2 - 1) / (x - 1))]
)
def test_finite_at_rejects_removable_singularity(
    expression: sympy.Expr | VectorInput,
) -> None:
    with pytest.raises(ValueError, match="not finite"):
        finite_at(expression, x=1)
