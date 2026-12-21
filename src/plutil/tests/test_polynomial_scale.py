from typing import cast

import pytest
import sympy as sp

from plutil import equivalence
from plutil.common import OneOrMore, Variable


@pytest.mark.parametrize(
    ("reference", "candidate", "variables"),
    [
        (sp.Symbol("x") + 2, 3 * sp.Symbol("x") + 6, "x"),
        (sp.Symbol("x") + 2, -2 * sp.Symbol("x") - 4, "x"),
        (
            (sp.Symbol("x") + sp.Symbol("y")) ** 2,
            4 * sp.Symbol("x") ** 2
            + 8 * sp.Symbol("x") * sp.Symbol("y")
            + 4 * sp.Symbol("y") ** 2,
            ("x", "y"),
        ),
        (
            sp.pi * sp.Symbol("x") + sp.sqrt(2),
            2 * sp.pi * sp.Symbol("x") + 2 * sp.sqrt(2),
            "x",
        ),
        (sp.Integer(3), sp.Integer(-6), "x"),
        (sp.Integer(3), sp.Integer(-6), ()),
    ],
)
def test_polynomial_scalar_multiples_are_accepted(
    reference: sp.Expr,
    candidate: sp.Expr,
    variables: OneOrMore[Variable],
) -> None:
    assert equivalence.same_polynomial_up_to_scale(
        reference, candidate, variables=variables
    )


@pytest.mark.parametrize(
    ("reference", "candidate", "variables"),
    [
        (sp.Symbol("x"), sp.Symbol("x") ** 3, "x"),
        (
            sp.Symbol("x") ** 2 + sp.Symbol("y") ** 2,
            sp.Symbol("x") ** 4 + sp.Symbol("y") ** 4,
            ("x", "y"),
        ),
        (sp.Integer(0), sp.Integer(0), "x"),
        (sp.Symbol("x"), sp.Integer(0), "x"),
        (sp.Integer(1), sp.Symbol("x"), "x"),
        (sp.Integer(1), sp.Symbol("x"), ()),
        (sp.Symbol("x"), sp.Symbol("x") + sp.Symbol("y"), "x"),
        (sp.Symbol("x"), sp.sin(sp.Symbol("x")), "x"),
        (sp.Symbol("x"), 1 / sp.Symbol("x"), "x"),
        (
            sp.Integer(1),
            sp.Mul(
                sp.Symbol("x"),
                sp.Pow(sp.Symbol("x"), -1, evaluate=False),
                evaluate=False,
            ),
            "x",
        ),
        (sp.Symbol("x"), sp.Float("0.1") * sp.Symbol("x"), "x"),
        (sp.Symbol("x"), sp.I * sp.Symbol("x"), "x"),
        (sp.Symbol("x"), sp.oo * sp.Symbol("x"), "x"),
        (sp.Symbol("x"), sp.nan, "x"),
    ],
)
def test_polynomial_scalar_multiples_reject_other_residuals(
    reference: sp.Expr,
    candidate: sp.Expr,
    variables: OneOrMore[Variable],
) -> None:
    assert not equivalence.same_polynomial_up_to_scale(
        reference, candidate, variables=variables
    )


def test_polynomial_scalar_multiple_matches_declared_variable_names() -> None:
    x = sp.Symbol("x")
    real_x = sp.Symbol("x", real=True)

    assert equivalence.same_polynomial_up_to_scale(real_x + 1, 2 * x + 2, variables=x)


def test_polynomial_scalar_multiple_rejects_ambiguous_same_name_symbols() -> None:
    x = sp.Symbol("x")
    real_x = sp.Symbol("x", real=True)

    assert not equivalence.same_polynomial_up_to_scale(
        x + 1, x - real_x + 1, variables=x
    )


@pytest.mark.parametrize(
    ("variables", "error"),
    [
        (("x", "x"), ValueError),
        ((1,), TypeError),
        ((sp.Symbol("x", commutative=False),), ValueError),
    ],
)
def test_polynomial_scalar_multiple_rejects_invalid_variable_declarations(
    variables: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="variables"):
        equivalence.same_polynomial_up_to_scale(
            sp.Symbol("x"),
            sp.Symbol("x"),
            variables=cast(OneOrMore[Variable], variables),
        )


def test_polynomial_scalar_multiple_rejects_unparsed_inputs() -> None:
    assert not equivalence.same_polynomial_up_to_scale(
        cast(sp.Expr, "x"), sp.Symbol("x"), variables="x"
    )
