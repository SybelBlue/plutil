# pyright: reportDeprecated=error

import subprocess
import sys
from inspect import signature, unwrap
from textwrap import dedent
from typing import TYPE_CHECKING, assert_type

import pytest
import sympy
from sympy.abc import x, y

import plutil
from plutil import calculus, credit, equivalence, fmt, vectors
from plutil.tests.helpers import question_data

if TYPE_CHECKING:
    # Pyright rejects unused ignores, so these also check for the diagnostics.
    calculus.tangent_of()  # pyright: ignore[reportCallIssue, reportDeprecated]


def test_legacy_module_imports_warn_and_resolve_pickled_classes() -> None:
    subprocess.run(
        [
            sys.executable,
            "-Werror::DeprecationWarning",
            "-c",
            dedent("""
                import pickle
                import sys
                import warnings

                import plutil
                from plutil import credit, fmt, ode

                assert 'plutil.defmt' not in sys.modules
                assert 'plutil.diffeq' not in sys.modules
                assert 'plutil.partial_credit' not in sys.modules

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', DeprecationWarning)
                    old_credit = plutil.partial_credit
                    from plutil import diffeq

                assert len(caught) == 2
                assert all(entry.category is DeprecationWarning for entry in caught)
                assert 'plutil.credit' in str(caught[0].message)
                assert 'plutil.ode' in str(caught[1].message)
                assert old_credit.award_partial_credit is credit.award
                assert old_credit.CreditScheme is credit.CreditScheme
                assert diffeq.check_explicit_solution is ode.check_explicit
                assert diffeq.OdeCheckResult is ode.OdeCheckResult
                assert pickle.loads(b'cplutil.diffeq\\nOdeCheckResult\\n.') is ode.OdeCheckResult
                assert pickle.loads(b'cplutil.partial_credit\\nCreditScheme\\n.') is credit.CreditScheme
            """),
        ],
        check=True,
    )


def test_legacy_function_calls_warn_with_the_replacement() -> None:
    from plutil import check_implicit_equivalence  # pyright: ignore[reportDeprecated]

    with pytest.warns(DeprecationWarning, match=r"plutil\.equivalence\.check_implicit"):
        result = check_implicit_equivalence(  # pyright: ignore[reportDeprecated]
            x, 2 * x, variables=x
        )
    assert result == equivalence.check_implicit(x, 2 * x, variables=x)

    with pytest.warns(DeprecationWarning, match=r"plutil\.fmt\.count_in_latex"):
        count = plutil.count_in_latex(x + y, "x", "y")  # pyright: ignore[reportDeprecated]
    assert count == 2
    assert fmt.count_in_latex(None, "x") == 0

    lens = plutil.Question(question_data(), "answer")
    with pytest.warns(DeprecationWarning, match=r"plutil\.feedback\.set_if_trivial"):
        applied = plutil.give_triviality_feedback(  # pyright: ignore[reportDeprecated]
            lens, x, constant_in=y
        )
    assert applied
    assert lens.feedback == plutil.feedback.UNUSED_ANSWER

    with pytest.warns(
        DeprecationWarning, match=r"plutil\.vectors\.same_parametric_line"
    ):
        assert vectors.are_equivalent_parametric_lines(  # pyright: ignore[reportDeprecated]
            (x, 0), (x + 1, 0), parameter=x
        )


def test_legacy_overloaded_function_preserves_signature_and_return_type() -> None:
    versions = (
        (calculus.tangent_of, calculus.tangent),  # pyright: ignore[reportDeprecated]
        (calculus.tangent_of_, calculus.tangent_),  # pyright: ignore[reportDeprecated]
        (calculus.secant_of, calculus.secant),  # pyright: ignore[reportDeprecated]
        (calculus.arc_length_of, calculus.arc_length),  # pyright: ignore[reportDeprecated]
    )
    for alias, replacement in versions:
        assert signature(alias) == signature(replacement)
        assert unwrap(alias) is replacement

    with pytest.warns(DeprecationWarning, match=r"plutil\.calculus\.tangent\(\)"):
        at_point = calculus.tangent_of(x**2, x=1)  # pyright: ignore[reportDeprecated]
        assert assert_type(at_point, sympy.Expr) == 2 * x - 1
    with pytest.warns(DeprecationWarning, match=r"plutil\.calculus\.tangent\(\)"):
        through = calculus.tangent_of(  # pyright: ignore[reportDeprecated]
            df=2 * x, d=x, at=(1, 1)
        )
        assert assert_type(through, sympy.Expr) == 2 * x - 1


def test_direct_credit_imports_remain_supported() -> None:
    assert plutil.award_partial_credit is credit.award
    assert plutil.rule is credit.rule
