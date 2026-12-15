import subprocess
import sys
from inspect import signature
from textwrap import dedent
from typing import assert_type

import pytest
import sympy
from sympy.abc import x, y

import plutil
from plutil import calculus, credit, equivalence, fmt
from plutil.tests.helpers import question_data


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
    with pytest.warns(DeprecationWarning, match=r"plutil\.equivalence\.check_implicit"):
        result = plutil.check_implicit_equivalence(x, 2 * x, variables=x)
    assert result == equivalence.check_implicit(x, 2 * x, variables=x)

    with pytest.warns(DeprecationWarning, match=r"plutil\.fmt\.count_in_latex"):
        assert plutil.count_in_latex(x + y, "x", "y") == 2
    assert fmt.count_in_latex(None, "x") == 0

    lens = plutil.Question(question_data(), "answer")
    with pytest.warns(DeprecationWarning, match=r"plutil\.feedback\.set_if_trivial"):
        assert plutil.give_triviality_feedback(lens, x, constant_in=y)
    assert lens.feedback == plutil.feedback.UNUSED_ANSWER


def test_legacy_overloaded_function_preserves_signature_and_return_type() -> None:
    assert signature(calculus.tangent_of) == signature(calculus.tangent)
    with pytest.warns(DeprecationWarning, match=r"plutil\.calculus\.tangent\(\)"):
        assert assert_type(calculus.tangent_of(x**2, x=1), sympy.Expr) == 2 * x - 1
    with pytest.warns(DeprecationWarning, match=r"plutil\.calculus\.tangent\(\)"):
        assert (
            assert_type(calculus.tangent_of(df=2 * x, d=x, at=(1, 1)), sympy.Expr)
            == 2 * x - 1
        )


def test_direct_credit_imports_remain_supported() -> None:
    assert plutil.award_partial_credit is credit.award
    assert plutil.rule is credit.rule
