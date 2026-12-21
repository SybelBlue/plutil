from typing import assert_type

import prairielearn as pl
import pytest
import sympy as sp

from plutil import Vector, defmt
from plutil.lenses import Question, SympyQuestion
from plutil.tests.helpers import question_data


def _lens(value: object, *, name: str = "answer") -> SympyQuestion:
    data = question_data(submitted_answers={name: value})
    return SympyQuestion(data, name, variables=("x", "y"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, sp.Integer(0)),
        (sp.Rational(3, 4), sp.Rational(3, 4)),
        (pl.to_json(sp.sqrt(2)), sp.sqrt(2)),
        (-2, sp.Integer(-2)),
        (None, None),
        ("", None),
        ("(", None),
        ({"bad": "shape"}, None),
        (sp.I, None),
        (sp.oo, None),
        (sp.nan, None),
        (sp.FiniteSet(1), None),
        (sp.Symbol("x"), None),
    ],
)
def test_finite_real_scalar(value: object, expected: sp.Expr | None) -> None:
    lens = _lens(value)

    assert defmt.read_finite_real_scalar(lens) == expected
    assert lens.data["partial_scores"] == {}


def test_scalar_guards_are_independent() -> None:
    zero = _lens(0)
    negative = _lens(-3)
    positive = _lens(2)

    assert defmt.read_finite_real_scalar(zero) == 0
    assert defmt.read_finite_real_scalar(zero, positive=True) is None
    assert defmt.read_finite_real_scalar(zero, nonzero=True) is None
    assert defmt.read_finite_real_scalar(negative, nonzero=True) == -3
    assert defmt.read_finite_real_scalar(negative, positive=True) is None
    assert defmt.read_finite_real_scalar(positive, positive=True) == 2


def test_numeric_question_lens_reads_finite_real_scalar() -> None:
    data = question_data(submitted_answers={"answer": 1.25})

    assert defmt.read_finite_real_scalar(Question(data, "answer")) == sp.Float(1.25)


def test_reader_skips_existing_format_error_without_scoring() -> None:
    data = question_data(
        submitted_answers={"answer": 2},
        format_errors={"answer": "Invalid input"},
        partial_scores={"answer": {"score": 0.3, "weight": 2}},
    )
    lens = SympyQuestion(data, "answer")

    assert defmt.read_finite_real_scalar(lens) is None
    assert defmt.read_symbolic_formula(lens, allowed_symbols=()) is None
    assert data["partial_scores"]["answer"] == {"score": 0.3, "weight": 2}


def test_symbolic_formula_checks_allowed_symbols_and_nonconstant() -> None:
    x, y = sp.symbols("x y")
    lens = _lens(x**2 + 2)

    assert (
        defmt.read_symbolic_formula(lens, allowed_symbols={x}, nonconstant=True)
        == x**2 + 2
    )
    assert defmt.read_symbolic_formula(lens, allowed_symbols={y}) is None
    assert (
        defmt.read_symbolic_formula(_lens(2), allowed_symbols={x}, nonconstant=True)
        is None
    )
    assert defmt.read_symbolic_formula(_lens(2), allowed_symbols={x}) == 2


@pytest.mark.parametrize("value", [sp.I, sp.I * sp.Symbol("x"), sp.oo, sp.nan])
def test_symbolic_formula_rejects_explicit_nonreal_or_nonfinite(value: sp.Expr) -> None:
    assert (
        defmt.read_symbolic_formula(_lens(value), allowed_symbols={sp.Symbol("x")})
        is None
    )


def test_symbolic_formula_rejects_set_or_malformed_input() -> None:
    assert (
        defmt.read_symbolic_formula(_lens(sp.FiniteSet(1)), allowed_symbols=()) is None
    )
    assert defmt.read_symbolic_formula(_lens("("), allowed_symbols=()) is None


def test_finite_real_vector_accepts_zero_by_default_and_can_require_nonzero() -> None:
    data = question_data(submitted_answers={"a": 0, "b": 0})
    lenses = [SympyQuestion(data, name) for name in ("a", "b")]

    assert assert_type(defmt.read_finite_real_vector(lenses), Vector | None) == (
        0,
        0,
    )
    assert defmt.read_finite_real_vector(lenses, nonzero=True) is None
    assert defmt.read_finite_real_vector([_lens(0), _lens(-2)], nonzero=True) == (
        0,
        -2,
    )


def test_numeric_question_lenses_read_zero_vector() -> None:
    data = question_data(submitted_answers={"a": 0, "b": 0})
    lenses = [Question(data, name) for name in ("a", "b")]

    assert defmt.read_finite_real_vector(lenses) == (0, 0)


def test_finite_real_vector_requires_complete_valid_components() -> None:
    assert defmt.read_finite_real_vector([]) is None
    assert defmt.read_finite_real_vector([_lens(1), _lens(None)]) is None
    assert defmt.read_finite_real_vector([_lens(1), _lens(sp.I)]) is None
