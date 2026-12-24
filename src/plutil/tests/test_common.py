from __future__ import annotations

import math
from typing import Any, cast

import prairielearn as pl
import pytest
import sympy
from sympy.abc import n, t, x, y
from sympy.printing.latex import LatexPrinter

import plutil
import plutil.common as common_mod
from plutil.common import (
    eq,
    getrec,
    hypot,
    is_trivial,
    json_to_sympy,
    setrec,
    sign,
    spint,
    str_to_sympy,
    truncate_to_significant_digits,
)
from plutil.feedback import set_if_trivial
from plutil.fmt import _PlLatexPrinter, latex, lim_latex
from plutil.lenses import Question, SympyQuestion
from plutil.tests.helpers import question_data


def test_spint_constructs_an_exact_sympy_integer():
    value = spint(3)

    assert isinstance(value, sympy.Integer)
    assert value / 2 == sympy.Rational(3, 2)


def test_deprecated_mustache_bool_aliases_remain_callable() -> None:
    with pytest.warns(DeprecationWarning, match=r"plutil\.fmt\.mbool"):
        assert common_mod.mbool(True) == "true"
    with pytest.warns(DeprecationWarning, match=r"plutil\.fmt\.mbool"):
        assert plutil.mbool(False) == "false"


@pytest.mark.parametrize(("value", "expected"), [(3.9, 3), (-3.9, -3)])
def test_spint_truncates_float_input(value: float, expected: int):
    assert spint(value) == expected


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [
        (0, 3, 0.0),
        (sympy.Rational(12399, 100), 3, 123.0),
        (sympy.Rational(12399, 100000), 3, 0.123),
        (-12.399, 3, -12.3),
    ],
)
def test_truncate_to_significant_digits(value, digits, expected):
    assert truncate_to_significant_digits(value, digits) == expected


def test_truncate_to_significant_digits_requires_positive_digits():
    with pytest.raises(ValueError, match="digits must be positive"):
        truncate_to_significant_digits(12.3, 0)


def test_hypot_returns_exact_numeric_hypotenuse():
    assert hypot(3, 4) == 5


def test_hypot_preserves_symbolic_inputs():
    assert hypot(x, y) == sympy.sqrt(x**2 + y**2)


def test_hypot_accepts_serialized_prairielearn_inputs():
    assert hypot(pl.to_json(3), pl.to_json(4)) == 5


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        ({}, False),
        ({"constant_in": x}, False),
        ({"constant_in": "y"}, True),
        ({"min_terms": 2}, False),
        ({"min_terms": 3}, True),
        ({"constant_in": "y", "min_terms": 2}, True),
        ({"constant_in": x, "min_terms": 3}, True),
    ],
)
def test_is_trivial(checks, expected):
    assert is_trivial(x**2 + 1, **checks) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(x + 1, True), (y + 1, True), (x + y, False)],
)
def test_is_trivial_constant_in_multiple_variables(value, expected):
    assert is_trivial(value, constant_in=(x, y)) is expected


def test_give_triviality_feedback_sets_feedback_only_when_trivial():
    lens = Question(question_data(), "answer")

    assert set_if_trivial(lens, x**2 + 1, constant_in=x) is False
    assert lens.feedback is None

    assert set_if_trivial(lens, x**2 + 1, constant_in=y) is True
    assert lens.feedback == (
        "Your answer was not used in the calculation of later values."
    )

    assert set_if_trivial(lens, x, min_terms=2, feedback="Too simple.") is True
    assert lens.feedback == "Too simple."

    assert set_if_trivial(lens, x, min_terms=2, feedback=None) is True
    assert lens.feedback == "Too simple."


def test_is_trivial_can_simplify_before_checking():
    value = sympy.Add(x, -x, evaluate=False)

    assert not is_trivial(value, min_terms=2)
    assert not is_trivial(value, constant_in=x)
    assert is_trivial(value, min_terms=2, simplify=True)
    assert is_trivial(value, constant_in=x, simplify=True)


def test_pl_json_to_sympy_round_trips_pl_json():
    expr = json_to_sympy(pl.to_json(2 * x + 3))

    assert expr is not None
    assert eq(expr, 2 * x + 3)


def test_pl_json_to_sympy_returns_none_for_none():
    assert json_to_sympy(None) is None


def test_sympy_lens_correct_answer_stores_pl_json():
    data = question_data()
    lens = SympyQuestion(data, "answer")

    lens.correct_answer = 2 * x + 3

    assert data["correct_answers"]["answer"] == pl.to_json(2 * x + 3)
    assert lens.correct_answer == 2 * x + 3


def test_sympy_lens_correct_answer_parses_strings():
    data = question_data()
    lens = SympyQuestion(data, "answer", variables=x)

    lens.correct_answer = "2*x + 3"

    assert lens.correct_answer == 2 * x + 3


def test_lens_format_error_sets_error():
    data = question_data(format_errors={})
    lens = Question(data, "answer")

    lens.format_error = "Use a set."

    assert data["format_errors"] == {"answer": "Use a set."}
    assert lens.format_error == "Use a set."


def test_lens_format_error_replaces_existing_error():
    data = question_data(format_errors={"answer": "Original error."})
    lens = Question(data, "answer")

    lens.format_error = "Replacement error."

    assert data["format_errors"]["answer"] == "Replacement error."


def test_lens_format_error_can_be_cleared():
    data = question_data(format_errors={"answer": "Original error."})
    lens = Question(data, "answer")

    lens.format_error = None

    assert lens.format_error is None
    assert data["format_errors"] == {}


def test_lens_feedback_sets_question_feedback():
    data = question_data(feedback={})
    question = Question(data, "answer")

    question.feedback = "Try factoring first."

    assert data["partial_scores"]["answer"].get("feedback") == "Try factoring first."


def test_lens_feedback_sets_data_feedback():
    data = question_data(feedback={})
    question = Question(data, "answer")

    question.feedback = "Try factoring first."

    assert data["feedback"][question.answers_name] == "Try factoring first."


@pytest.mark.parametrize(
    "feedback",
    ["Try factoring first.", {"suggestion": "Try factoring first."}],
)
def test_lens_feedback_reads_data_feedback(feedback: str | dict[str, str]):
    data = question_data(feedback={"answer": feedback})
    question = Question(data, "answer")

    assert question.feedback == feedback


def test_getrec_walks_nested_indexables_and_uses_default():
    data = {"a": [{"b": 4}, {"b": 9}]}

    assert getrec(data, "a", 0, "b") == 4
    assert getrec(data, "a", 1, "b") == 9
    assert getrec(data, "a", 2, "b", default=9) == 9
    assert getrec(None, "a", default=9) is None


def test_getrec_raises_on_non_indexable_intermediate():
    with pytest.raises(
        TypeError, match=r"data\['a'\] \(type int\) cannot be indexed by 'b'"
    ):
        getrec({"a": 1}, "a", "b")


def test_setrec_creates_nested_paths_and_returns_value():
    data = {}

    result = setrec(data, "a", "b", "c", v=7)

    assert result == 7
    assert data == {"a": {"b": {"c": 7}}}


def test_setrec_default_creates_nested_paths_and_returns_default():
    data = {}

    result = setrec(data, "a", "b", "c", default=7)

    assert result == 7
    assert data == {"a": {"b": {"c": 7}}}


def test_setrec_default_preserves_existing_value():
    data = {"a": {"b": {"c": 4}}}

    result = setrec(data, "a", "b", "c", default=7)

    assert result == 4
    assert data == {"a": {"b": {"c": 4}}}


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((x + 1) ** 2, x**2 + 2 * x + 1),
        (sympy.Rational(1, 2), 0.5),
        (sympy.oo, sympy.oo),
        (-sympy.oo, -sympy.oo),
        (float("inf"), sympy.oo),
    ],
)
def test_sympy_eq_recognizes_equivalent_values(left, right):
    assert eq(left, right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (x + 1, x + 2),
        (sympy.oo, -sympy.oo),
        (sympy.oo, sympy.nan),
        (sympy.nan, sympy.oo),
        (-sympy.oo, sympy.nan),
        (sympy.oo, 1),
        (sympy.oo, x),
    ],
)
def test_sympy_eq_rejects_unequal_and_nonfinite_values(left, right):
    assert not eq(left, right)


def test_eq_applies_after_before_symbolic_comparison():
    assert eq("(x + 1)**2", "x**2 + 2*x + 1", after=sympy.sympify)


def test_eq_applies_after_before_normal_comparison():
    assert eq("PrairieLearn", "prairielearn", after=str.casefold)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (sympy.Interval(0, 1), sympy.Interval(0, 1.0)),
        (sympy.Range(0, 5), sympy.FiniteSet(0, 1, 2, 3, 4)),
    ],
)
def test_eq_recognizes_equivalent_sets(left, right):
    assert left != right
    assert eq(left, right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (sympy.FiniteSet(1, 2), sympy.FiniteSet(2, 3)),
        (sympy.Interval(0, 1), sympy.Interval(0, 2)),
        (sympy.FiniteSet(1), 1),
    ],
)
def test_eq_rejects_unequal_sets(left, right):
    assert not eq(left, right)


def test_eq_recognizes_equivalent_symbolic_interval_endpoints_in_both_orders():
    a = sympy.Integer(5)
    canonical = sympy.Interval(sympy.log(a), 1 + sympy.log(a))
    alternate = sympy.Interval(sympy.log(a), sympy.log(a * sympy.E))

    assert eq(canonical, alternate)
    assert eq(alternate, canonical)


def test_eq_rejects_wrong_symbolic_interval_endpoint_in_both_orders():
    a = sympy.Integer(5)
    canonical = sympy.Interval(sympy.log(a), 1 + sympy.log(a))
    wrong_lower = sympy.Interval(1, sympy.log(a * sympy.E))

    assert not eq(canonical, wrong_lower)
    assert not eq(wrong_lower, canonical)


@pytest.mark.parametrize(
    "alternate",
    [
        sympy.Interval(0, 1, left_open=True),
        sympy.Interval(0, 1, right_open=True),
    ],
)
def test_eq_rejects_intervals_with_different_openness_in_both_orders(alternate):
    closed = sympy.Interval(0, 1)

    assert not eq(closed, alternate)
    assert not eq(alternate, closed)


def test_eq_returns_false_when_non_interval_set_comparison_is_undecidable():
    a = sympy.Integer(5)
    canonical = sympy.Interval(sympy.log(a), 1 + sympy.log(a))
    wrong_lower = sympy.Interval(1, sympy.log(a * sympy.E))
    left = sympy.ProductSet(canonical, sympy.FiniteSet(0))
    right = sympy.ProductSet(wrong_lower, sympy.FiniteSet(0))

    assert not eq(left, right)


def test_str_to_sympy_respects_requested_variables():
    expr = str_to_sympy("4 - t/2 + t^2/10", ["t"])
    assert eq(expr, 4 - t / 2 + t**2 / 10)


def test_normalize_one_or_many_wraps_single_string_without_splitting():
    assert tuple(common_mod._normalize_one_or_more("xyz")) == ("xyz",)


def test_str_to_sympy_passes_single_variable_name_as_one_item(monkeypatch):
    seen_variable_names = []

    def fake_convert_string_to_sympy(raw_expr, variable_names, **kwargs):
        seen_variable_names.append(tuple(variable_names))
        return x

    monkeypatch.setattr(
        common_mod.psu,
        "convert_string_to_sympy",
        fake_convert_string_to_sympy,
    )

    expr = str_to_sympy("x", list("xyz"))

    assert expr == x
    assert len(seen_variable_names) == 1
    assert set(seen_variable_names[0]) == set("xyz")


def test_latex_can_render_log_with_explicit_base_and_display_fractions():
    rendered = latex(sympy.log(x / 2), log_base=2)

    assert rendered == r"\log_{2}{\left(\dfrac{x}{2} \right)}"


@pytest.mark.parametrize(
    "settings",
    [
        None,
        {"fold_frac_powers": True, "ln_notation": True},
        {"mode": "inline"},
    ],
)
def test_private_latex_printer_preserves_base_settings(settings):
    expr = (
        sympy.log(x) + sympy.asin(x) + x ** sympy.Rational(3, 2) + sympy.Limit(x, x, 0)
    )
    expected = LatexPrinter(settings).doprint(expr)
    printer: LatexPrinter = _PlLatexPrinter(settings)

    assert printer.doprint(expr) == expected
    assert _PlLatexPrinter(settings=settings).doprint(expr) == expected
    if settings is None:
        assert _PlLatexPrinter().doprint(expr) == expected


@pytest.mark.parametrize(
    ("style", "base_tex"),
    [
        ("radical", r"\sqrt{x^{3}}"),
        ("stacked", r"x^{\dfrac{3}{2}}"),
        ("linear", r"x^{3/2}"),
    ],
)
def test_latex_applies_ratio_power_style_to_log_base(style, base_tex):
    rendered = latex(
        sympy.log(x),
        log_base=x ** sympy.Rational(3, 2),
        ratio_power_style=style,
    )

    assert rendered == rf"\log_{{{base_tex}}}{{\left(x \right)}}"


@pytest.mark.parametrize(
    ("displaystyle", "fraction"),
    [(True, r"\dfrac{1}{2}"), (False, r"\frac{1}{2}")],
)
def test_latex_applies_displaystyle_to_log_base(displaystyle, fraction):
    rendered = latex(
        sympy.log(x), log_base=sympy.Rational(1, 2), displaystyle=displaystyle
    )

    assert rendered == rf"\log_{{{fraction}}}{{\left(x \right)}}"


def test_latex_preserves_custom_latex_when_log_base_is_set():
    class CustomLatex(sympy.Function):
        def _latex(self, printer):
            argument = printer._print(self.args[0])
            return rf"\log_{{7}}{{\left({argument} \right)}} + \operatorname{{asin}}"

    expected = r"\log_{7}{\left(x \right)} + \operatorname{asin}"
    custom_expr = cast(sympy.Expr, CustomLatex(x))

    assert latex(custom_expr, log_base=2) == expected
    assert latex(custom_expr, log_base=sympy.E) == expected


@pytest.mark.parametrize(
    "operator",
    [sympy.sin, sympy.cos, sympy.tan, sympy.csc, sympy.sec, sympy.cot],
)
def test_latex_leaves_standard_trig_operators_unchanged(operator):
    expr = operator(x)

    assert latex(expr) == sympy.latex(expr)


@pytest.mark.parametrize(
    ("operator", "name"),
    [
        (sympy.asin, "sin"),
        (sympy.acos, "cos"),
        (sympy.atan, "tan"),
        (sympy.acsc, "csc"),
        (sympy.asec, "sec"),
        (sympy.acot, "cot"),
    ],
)
def test_latex_renders_inverse_trig_operators_as_negative_powers(operator, name):
    assert latex(operator(x)) == rf"\operatorname{{{name}}}^{{-1}}{{\left(x \right)}}"


@pytest.mark.parametrize(
    ("expr", "display_latex", "inline_latex"),
    [
        (
            sympy.Sum(1 / x, (x, 1, n)),
            r"\displaystyle \sum_{x=1}^{n} \dfrac{1}{x}",
            r"\sum_{x=1}^{n} \frac{1}{x}",
        ),
        (
            sympy.Integer(2) * sympy.Sum(1 / x, (x, 1, n)),
            r"2 \displaystyle \sum_{x=1}^{n} \dfrac{1}{x}",
            r"2 \sum_{x=1}^{n} \frac{1}{x}",
        ),
        (
            sympy.Integral(x**2, (x, 0, 1)),
            r"\displaystyle \int_{0}^{1} x^{2}\, dx",
            r"\int_{0}^{1} x^{2}\, dx",
        ),
        (
            sympy.Product(x, (x, 1, n)),
            r"\displaystyle \prod_{x=1}^{n} x",
            r"\prod_{x=1}^{n} x",
        ),
    ],
)
def test_latex_renders_large_operators_in_requested_style(
    expr, display_latex, inline_latex
):
    assert latex(expr) == display_latex
    assert latex(expr, displaystyle=False) == inline_latex


def test_latex_dispatches_limits_to_lim_latex(monkeypatch: pytest.MonkeyPatch):
    limit = sympy.Limit(sympy.log(x), x, 2, dir="+")
    calls = []

    def fake_lim_latex(**kwargs):
        calls.append(kwargs)
        return "rendered limit"

    monkeypatch.setattr(plutil.fmt, "lim_latex", fake_lim_latex)

    rendered = latex(limit, log_base=2, reparse=True, displaystyle=False)

    assert rendered == "rendered limit"
    assert calls == [
        {
            "body": sympy.log(x),
            "var": x,
            "val": sympy.Integer(2),
            "dir": sympy.Symbol("+"),
            "log_base": 2,
            "reparse": True,
            "displaystyle": False,
            "ratio_power_style": "radical",
        }
    ]


@pytest.mark.parametrize(
    ("expr", "rendered"),
    [
        (n ** sympy.Rational(3, 2), r"\sqrt{n^{3}}"),
        (x ** sympy.Rational(2, 3), r"\sqrt[3]{x^{2}}"),
        (n ** sympy.Rational(-3, 2), r"\dfrac{1}{\sqrt{n^{3}}}"),
        ((x + 1) ** sympy.Rational(5, 2), r"\sqrt{\left(x + 1\right)^{5}}"),
        (sympy.sqrt(x), r"\sqrt{x}"),
        (1 / sympy.sqrt(x), r"\dfrac{1}{\sqrt{x}}"),
        (x**3, r"x^{3}"),
    ],
)
def test_latex_simplifies_ratio_powers_by_default(expr, rendered):
    assert latex(expr) == rendered


def test_latex_renders_tuples_as_parenthesized_lists():
    assert latex((x / 2, 1)) == r"\left(\dfrac{x}{2}, 1\right)"


def test_latex_renders_nested_tuples_with_shared_options():
    rendered = latex(
        ((sympy.log(x), n ** sympy.Rational(3, 2)), x / 2),
        log_base=2,
        displaystyle=False,
        ratio_power_style="stacked",
    )

    assert rendered == (
        r"\left(\left(\log_{2}{\left(x \right)}, n^{\frac{3}{2}}\right),"
        r" \frac{x}{2}\right)"
    )


def test_latex_renders_sympy_tuples_like_python_tuples():
    value = sympy.Tuple(x / 2, sympy.Tuple(1, n ** sympy.Rational(3, 2)))

    assert latex(value) == latex((x / 2, (1, n ** sympy.Rational(3, 2))))
    assert latex(value) == r"\left(\dfrac{x}{2}, \left(1, \sqrt{n^{3}}\right)\right)"


def test_latex_renders_empty_tuple():
    assert latex(()) == r"\left(\right)"


@pytest.mark.parametrize(
    ("style", "positive", "negative"),
    [
        (
            "radical",
            r"\sqrt{n^{3}}",
            r"\dfrac{1}{\sqrt{n^{3}}}",
        ),
        (
            "stacked",
            r"n^{\dfrac{3}{2}}",
            r"\dfrac{1}{n^{\dfrac{3}{2}}}",
        ),
        ("linear", r"n^{3/2}", r"n^{-3/2}"),
    ],
)
def test_latex_renders_ratio_power_styles(
    style: common_mod.RatioPowerStyle,
    positive: str,
    negative: str,
) -> None:
    assert latex(n ** sympy.Rational(3, 2), ratio_power_style=style) == positive
    assert latex(n ** sympy.Rational(-3, 2), ratio_power_style=style) == negative


@pytest.mark.parametrize("style", ["radical", "stacked", "linear"])
def test_latex_ratio_power_styles_preserve_root_notation(
    style: common_mod.RatioPowerStyle,
) -> None:
    reciprocal_root = latex(1 / sympy.sqrt(n), ratio_power_style=style)

    assert latex(sympy.sqrt(n), ratio_power_style=style) == r"\sqrt{n}"
    assert reciprocal_root == r"\dfrac{1}{\sqrt{n}}"


def test_latex_stacked_ratio_powers_follow_displaystyle() -> None:
    value = n ** sympy.Rational(3, 2)

    assert latex(value, ratio_power_style="stacked") == r"n^{\dfrac{3}{2}}"
    assert (
        latex(value, ratio_power_style="stacked", displaystyle=False)
        == r"n^{\frac{3}{2}}"
    )


@pytest.mark.parametrize(
    ("expr", "linear_latex", "stacked_latex"),
    [
        (
            sympy.Integral(x**2, (x, 0, sympy.Rational(5, 2))),
            r"\displaystyle \int_{0}^{5 / 2} x^{2}\, dx",
            r"\displaystyle \int_{0}^{\dfrac{5}{2}} x^{2}\, dx",
        ),
        (
            sympy.Integral(
                x / 2, (x, -sympy.Rational(1, 2), sympy.pi / 2), (y, 0, 1 / n)
            ),
            (
                r"\displaystyle \int_{0}^{1 / n}\displaystyle \int_{- 1 / 2}^{\pi / 2}"
                r" \dfrac{x}{2}\, dx\, dy"
            ),
            (
                r"\displaystyle \int_{0}^{\dfrac{1}{n}}\displaystyle "
                r"\int_{- \dfrac{1}{2}}^{\dfrac{\pi}{2}} \dfrac{x}{2}\, dx\, dy"
            ),
        ),
        (
            sympy.Sum(1 / x, (x, 1, n / 2)),
            r"\displaystyle \sum_{x=1}^{n / 2} \dfrac{1}{x}",
            r"\displaystyle \sum_{x=1}^{\dfrac{n}{2}} \dfrac{1}{x}",
        ),
        (
            sympy.Product(x, (x, 1, sympy.Rational(7, 3))),
            r"\displaystyle \prod_{x=1}^{7 / 3} x",
            r"\displaystyle \prod_{x=1}^{\dfrac{7}{3}} x",
        ),
    ],
)
def test_latex_linear_style_renders_operator_limits_inline(
    expr: sympy.Expr, linear_latex: str, stacked_latex: str
) -> None:
    assert latex(expr, ratio_power_style="linear") == linear_latex
    assert latex(expr, ratio_power_style="stacked") == stacked_latex


def test_latex_linear_operator_limits_ignore_displaystyle() -> None:
    value = sympy.Integral(x, (x, 0, sympy.Rational(5, 2)))

    assert latex(value, ratio_power_style="linear", displaystyle=False) == (
        r"\int_{0}^{5 / 2} x\, dx"
    )
    assert latex(value, displaystyle=False) == r"\int_{0}^{\frac{5}{2}} x\, dx"


def test_latex_propagates_linear_ratio_powers_through_tuples() -> None:
    value = (n ** sympy.Rational(3, 2), (x, n ** sympy.Rational(-3, 2)))

    assert latex(value, ratio_power_style="linear") == (
        r"\left(n^{3/2}, \left(x, n^{-3/2}\right)\right)"
    )


@pytest.mark.parametrize(
    ("legacy", "style"),
    [(True, "radical"), (False, "stacked")],
)
def test_latex_deprecated_ratio_power_option_silently_maps_to_style(
    legacy: bool,
    style: common_mod.RatioPowerStyle,
    recwarn: pytest.WarningsRecorder,
) -> None:
    value = (n ** sympy.Rational(3, 2), n ** sympy.Rational(-3, 2))

    rendered = latex(value, simplifyRatioPowers=legacy)

    assert not recwarn.list
    assert rendered == latex(value, ratio_power_style=style)


def test_latex_rejects_ratio_power_option_conflicts() -> None:
    with pytest.raises(TypeError, match="either `ratio_power_style`"):
        cast(Any, latex)(
            n ** sympy.Rational(3, 2),
            ratio_power_style="linear",
            simplifyRatioPowers=False,
        )


def test_latex_rejects_unknown_ratio_power_style() -> None:
    invalid_style = cast(common_mod.RatioPowerStyle, "diagonal")

    with pytest.raises(ValueError, match="radical.*stacked.*linear"):
        latex(n ** sympy.Rational(3, 2), ratio_power_style=invalid_style)


def test_lim_latex_simplifies_ratio_powers():
    rendered = lim_latex(var=n, val=sympy.oo, body=1 / n ** sympy.Rational(3, 2))

    assert rendered == r"\displaystyle \lim_{n \to \infty} {\dfrac{1}{\sqrt{n^{3}}}}"


def test_lim_latex_propagates_linear_ratio_power_style() -> None:
    rendered = lim_latex(
        var=n,
        val=sympy.oo,
        body=n ** sympy.Rational(-3, 2),
        ratio_power_style="linear",
    )

    assert rendered == r"\displaystyle \lim_{n \to \infty} {n^{-3/2}}"


def test_lim_latex_deprecated_ratio_power_option_silently_maps(
    recwarn: pytest.WarningsRecorder,
) -> None:
    rendered = lim_latex(
        var=n,
        val=sympy.oo,
        body=n ** sympy.Rational(3, 2),
        simplifyRatioPowers=False,
    )

    assert not recwarn.list
    assert rendered == r"\displaystyle \lim_{n \to \infty} {n^{\dfrac{3}{2}}}"


def test_lim_latex_renders_two_sided_limit():
    rendered = lim_latex(var=x, val=3, body=x**2)

    assert rendered == r"\displaystyle \lim_{x \to 3} {x^{2}}"


def test_latex_renders_sympy_two_sided_limit():
    value = sympy.Limit(1 / x, x, 0, dir="+-")

    assert latex(value) == r"\displaystyle \lim_{x \to 0} {\dfrac{1}{x}}"


def test_lim_latex_formats_nested_limits_with_shared_options():
    inner = sympy.Limit(sympy.log(x), x, 0, dir="+-")

    assert lim_latex(
        var=n, val=sympy.oo, body=inner, log_base=2, displaystyle=False
    ) == (r"\lim_{n \to \infty} {\lim_{x \to 0} {\log_{2}{\left(x \right)}}}")


def test_lim_latex_renders_multivariable_limit():
    y = sympy.Symbol("y")

    rendered = lim_latex(var=(x, y), val=(0, 0), body=x**2 + y**2)

    assert rendered == (
        r"\displaystyle \lim_{\left(x, y\right) \to \left(0, 0\right)} "
        r"{\left(x^{2} + y^{2}\right)}"
    )


@pytest.mark.parametrize(
    ("var", "val"),
    [
        (["x", "y"], [0, 0]),
        (sympy.Tuple(x, sympy.Symbol("y")), sympy.Tuple(0, 0)),
    ],
)
def test_lim_latex_accepts_python_sequences_and_sympy_tuples(var, val):
    rendered = lim_latex(var=var, val=val, body=x)

    assert rendered == (
        r"\displaystyle \lim_{\left(x, y\right) \to \left(0, 0\right)} {x}"
    )


def test_lim_latex_forwards_latex_options_to_multivariable_values():
    y, n = sympy.symbols("y n")

    rendered = lim_latex(
        var=(x, y),
        val=(sympy.log(x), n ** sympy.Rational(3, 2)),
        body=x,
        log_base=2,
        displaystyle=False,
        ratio_power_style="linear",
    )

    assert rendered == (
        r"\lim_{\left(x, y\right) \to \left(\log_{2}{\left(x \right)}, "
        r"n^{3/2}\right)} {x}"
    )


@pytest.mark.parametrize(
    ("var", "val"),
    [
        ((x, sympy.Symbol("y")), 0),
        (x, (0, 0)),
    ],
)
def test_lim_latex_rejects_mixed_scalar_and_sequence_inputs(var, val):
    with pytest.raises(TypeError, match="both be scalars or both be sequences"):
        lim_latex(var=var, val=val, body=x)


@pytest.mark.parametrize(
    ("var", "val", "message"),
    [
        ((), (), "var must be a nonempty sequence"),
        ((x,), (), "val must be a nonempty sequence"),
        ((x, sympy.Symbol("y")), (0,), "matching lengths.*2 and 1"),
    ],
)
def test_lim_latex_rejects_invalid_multivariable_shape(var, val, message):
    with pytest.raises(ValueError, match=message):
        lim_latex(var=var, val=val, body=x)


@pytest.mark.parametrize("direction", ["+", "+-", sympy.Symbol("-")])
def test_lim_latex_rejects_direction_for_multivariable_limit(direction):
    with pytest.raises(ValueError, match="dir must be None"):
        lim_latex(var=(x, "y"), val=(0, 0), dir=direction, body=x)


def test_lim_latex_identifies_invalid_multivariable_variable():
    with pytest.raises(TypeError, match=r"var\[1\].*got int"):
        lim_latex(var=(x, 2), val=(0, 0), body=x)  # type: ignore[arg-type]


def test_lim_latex_identifies_invalid_multivariable_value():
    with pytest.raises(TypeError, match=r"val\[1\].*expression input"):
        lim_latex(var=(x, "y"), val=(0, object()), body=x)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("body", "body_latex"),
    [
        (x**2 + 1, r"x^{2} + 1"),
        (x**2 - x + 1, r"x^{2} - x + 1"),
    ],
)
def test_lim_latex_wraps_multiterm_body(body, body_latex):
    rendered = lim_latex(var=x, val=3, body=body)

    assert rendered == rf"\displaystyle \lim_{{x \to 3}} {{\left({body_latex}\right)}}"


@pytest.mark.parametrize("direction", ["+", "-"])
def test_lim_latex_renders_one_sided_limit(direction):
    rendered = lim_latex(var=x, val=sympy.Symbol("a"), dir=direction, body=1 / x)

    assert (
        rendered
        == rf"\displaystyle \lim_{{x \to a^{{{direction}}}}} {{\dfrac{{1}}{{x}}}}"
    )


def test_lim_latex_forwards_latex_options():
    rendered = lim_latex(
        var=x,
        val=1,
        body=sympy.log(x / 2),
        log_base=2,
        reparse=False,
    )

    assert rendered == (
        r"\displaystyle \lim_{x \to 1} "
        r"{\log_{2}{\left(\dfrac{x}{2} \right)}}"
    )


@pytest.mark.parametrize("base", [common_mod.sympy.E, math.e])
def test_latex_renders_base_e_log_as_ln(base):
    rendered = latex(sympy.log(x / 2), log_base=base)

    assert rendered == r"\ln{\left(\dfrac{x}{2} \right)}"


@pytest.mark.parametrize(
    ("v", "s"),
    [
        (-1, -1),
        (0, 0),
        (1, 1),
        (-10, -1),
        (10, 1),
        (-10.5, -1),
        (10.5, 1),
        (0.0, 0),
        (+0, 0),
        (-0, 0),
        (sympy.oo, 1),
        (-sympy.oo, -1),
    ],
)
def test_sign(v, s):
    assert sign(v) == s


def test_sign_rejects_an_indeterminate_symbolic_sign() -> None:
    with pytest.raises(ValueError, match="Could not determine the sign"):
        sign(x)
