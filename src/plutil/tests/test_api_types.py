from collections.abc import Callable, Iterator
from decimal import Decimal
from typing import Any, Literal, assert_type, cast

import numpy as np
import numpy.typing as npt
import prairielearn as pl
import prairielearn.sympy_utils as psu
import pytest
import sympy
from sympy.abc import x

from plutil import (
    CheckboxQuestion,
    Choice,
    ChoiceSet,
    ExprInput,
    ExprLike,
    ImplicitEquivalenceResult,
    ImplicitWitnesses,
    MultipleChoiceOption,
    MultipleChoiceQuestion,
    PlValue,
    SetInput,
    SetLike,
    SympyInput,
    SympyValue,
    VectorInput,
    VectorLike,
    are_orthogonal,
    are_parallel,
    basis,
    cross,
    defmt,
    domain,
    dot,
    equivalence,
    fmt,
    functions,
    is_finite_integer,
    is_finite_real_number,
    latex,
    lim_latex,
    normal,
    obfuscations,
    rand,
    require_expr,
    to_expr,
    vec,
)
from plutil.calculus import (
    d,
    derivative,
    derivative_,
    differential,
    integrate,
    integrate_,
    parametric_derivative,
    reimann_sum,
)
from plutil.choices import checkbox, multiple_choice
from plutil.common import (
    _input_to_expr,
    _input_to_set,
    eq,
    str_to_sympy,
)
from plutil.functions import eval_at, eval_at_, evalf_at, evalf_at_, finite_at
from plutil.vectors import (
    curl,
    curvature,
    divergence,
    is_zero,
    kappa,
    same_parametric_line,
)


def test_curvature_and_kappa_overloads() -> None:
    assert_type(curvature((x, x**2)), tuple[sympy.Expr, ...])
    assert_type(curvature(dr=(1, 2 * x)), tuple[sympy.Expr, ...])
    assert_type(kappa((x, x**2)), sympy.Expr)
    assert_type(kappa(dr=(1, 2 * x)), sympy.Expr)


def test_rand_factory_preserves_generator_return_types() -> None:
    assert_type(rand.mbool(), Literal["true", "false"])
    population = cast(tuple[int, ...], (1, 2, 3))
    assert_type(rand.combination(population, 2), tuple[int, ...])
    assert_type(
        rand.combination(population, 2, output_order="rev-index"),
        tuple[int, ...],
    )
    assert_type(
        rand.combination(population, 2, output_order="rand"),
        tuple[int, ...],
    )
    integer_factory = rand.factory(rand.int, 1, 2)
    integer_callable: Callable[[], int] = integer_factory
    assert_type(integer_factory, rand.Factory[int])
    assert callable(integer_callable)
    assert_type(iter(integer_factory), Iterator[int])
    assert_type(
        rand.factory(rand.mbool, 75),
        rand.Factory[Literal["true", "false"]],
    )
    assert_type(
        rand.factory(rand.sp.poly, of="x", degree=2),
        rand.Factory[sympy.Expr],
    )


def test_rand_numpy_generators_preserve_array_dtypes() -> None:
    assert_type(rand.np.bool(size=2), npt.NDArray[np.bool_])
    assert_type(rand.np.mbool(size=2), npt.NDArray[np.str_])
    assert_type(rand.np.sign(size=2), npt.NDArray[np.int8])
    assert_type(rand.np.int(1, 2, size=2), npt.NDArray[np.int64])
    assert_type(rand.np.float(1.0, 2.0, size=2), npt.NDArray[np.float64])
    assert_type(rand.np.normal(size=2), npt.NDArray[np.float64])
    assert_type(rand.np.exponential(size=2), npt.NDArray[np.float64])
    assert_type(
        rand.np.complex(1j, 1j, size=2),
        npt.NDArray[np.complex128],
    )


def test_expression_apis_return_sympy_expressions() -> None:
    value: ExprLike = x**2 + 1
    conservative_value: sympy.Basic = x**2 + 1
    symbol = sympy.Symbol("x")

    assert_type(to_expr(value), sympy.Expr)
    assert_type(to_expr(2), sympy.Expr)
    assert_type(require_expr(conservative_value), sympy.Expr)
    assert_type(d(symbol), sympy.Symbol)
    assert_type(d("x"), sympy.Symbol)
    assert_type(d(u=symbol), sympy.Symbol)
    assert_type(d(value), sympy.Expr)
    assert_type(d(3), sympy.Expr)
    assert_type(derivative(value, d=x), sympy.Expr)
    assert_type(derivative(value, d=(x, "x")), sympy.Expr)
    assert_type(derivative_(d=x)(value), sympy.Expr)
    assert_type(differential(value, d=(x, "y")), sympy.Expr)
    assert_type(parametric_derivative(value, t=x, d=x), sympy.Expr)
    assert_type(parametric_derivative(value, t=x, d=(x, x)), sympy.Expr)
    assert_type(integrate(value, d=x), sympy.Expr)
    assert_type(integrate_(d=x)(value), sympy.Expr)
    assert_type(eval_at(value, x=2), sympy.Expr)
    assert_type(eval_at_(x=2)(value), sympy.Expr)
    assert_type(evalf_at(value, x=2), float)
    assert_type(evalf_at_(x=2)(value), float)
    assert_type(finite_at(value, x=2), sympy.Expr)
    assert_type(is_finite_real_number(value), bool)
    assert_type(is_finite_integer(value), bool)
    assert_type(fmt.mbool(value), Literal["true", "false"])
    assert_type(functions.names(value), frozenset[str])
    assert_type(obfuscations.GAS_COSTS, dict[str, int])
    assert_type(
        obfuscations.trig(value, angle=x, max_gas=4),
        obfuscations.TrigObfuscation,
    )
    assert_type(
        obfuscations.trig(value, angle=x, max_gas=4, max_k=1),
        obfuscations.TrigObfuscation,
    )
    assert_type(
        obfuscations.trig(value, angle=x, max_gas=4, max_k=None),
        tuple[obfuscations.TrigObfuscation, ...],
    )
    max_k: int = 2
    assert_type(
        obfuscations.trig(value, angle=x, max_gas=4, max_k=max_k),
        obfuscations.TrigObfuscation | tuple[obfuscations.TrigObfuscation, ...],
    )
    assert_type(
        reimann_sum(value, d=x, bounds=(0, 1), n=2, method="left"),
        ExprLike,
    )
    assert_type(
        equivalence.check_implicit(x, x, variables=x),
        ImplicitEquivalenceResult,
    )
    assert_type(ImplicitWitnesses(eq=({x: 0},)), ImplicitWitnesses)
    assert_type(ImplicitWitnesses(eq={x: sympy.Integers}), ImplicitWitnesses)


def test_formatting_apis_return_strings() -> None:
    notation: fmt.Notation = "general"
    currency_code: fmt.CurrencyCode = "USD"
    prefix: fmt.SIPrefix = "k"
    ratio_power_style: fmt.RatioPowerStyle = "linear"
    matrix_format: fmt.MatrixFormat = "pmatrix"

    assert_type(fmt.number(Decimal("1.25"), notation=notation), str)
    assert_type(fmt.scientific(sympy.pi), str)
    assert_type(fmt.currency(1, currency=currency_code), str)
    assert_type(fmt.currency(1, currency=currency_code, latex=True), str)
    assert_type(fmt.quantity(1, "V", prefix=prefix), str)
    assert_type(fmt.latex(x + 1), str)
    assert_type(fmt.lim_latex(var=x, val=0, body=x + 1), str)
    assert_type(lim_latex(var=x, val=0, body=x + 1), str)
    assert_type(lim_latex(var=(x, "y"), val=(0, 0), body=x + 1), str)
    assert_type(
        lim_latex(
            var=sympy.Tuple(x, sympy.Symbol("y")),
            val=sympy.Tuple(0, 0),
            body=x,
        ),
        str,
    )
    assert_type(fmt.matrix_latex(((1, x), (x + 1, 0)), format=matrix_format), str)
    assert_type(fmt.matrix_latex(np.array([[1, 2]]), transpose=True), str)
    assert_type(
        fmt.latex(x ** sympy.Rational(3, 2), ratio_power_style=ratio_power_style),
        str,
    )
    assert_type(fmt.latex(x + 1, simplifyRatioPowers=False), str)

    assert_type(defmt.parse("1.25"), tuple[Decimal, defmt.FormatSpec])
    assert_type(
        defmt.parse("1.25", kind="number"),
        tuple[Decimal, defmt.NumberFormat],
    )
    assert_type(
        defmt.parse("$1.25", kind="currency"),
        tuple[Decimal, defmt.CurrencyFormat],
    )
    assert_type(
        defmt.parse("1.25 V", kind="quantity"),
        tuple[Decimal, defmt.QuantityFormat],
    )
    assert_type(
        defmt.parse("1.25 V", unit="V"),
        tuple[Decimal, defmt.QuantityFormat],
    )
    format_kind = cast(defmt.FormatKind, "number")
    assert_type(
        defmt.parse("1.25", kind=format_kind),
        tuple[Decimal, defmt.FormatSpec],
    )
    format_spec: defmt.FormatSpec = defmt.NumberFormat()
    assert_type(format_spec(Decimal("1.25")), str)

    encoded = fmt.json(defmt.NumberFormat())
    assert_type(defmt.json(encoded), Any)
    assert_type(defmt.json(encoded, into=defmt.NumberFormat), defmt.NumberFormat)
    encoded_choices = fmt.json(
        ChoiceSet("pl-multiple-choice", (Choice("yes", correct=True), Choice("no")))
    )
    assert_type(defmt.json(encoded_choices, into=ChoiceSet[str]), ChoiceSet[str])


def test_structured_formatting_apis_return_json_values() -> None:
    value: fmt.JsonValue = fmt.json({"expression": x + 1, "enabled": True})

    assert_type(fmt.json(value), fmt.JsonValue)
    assert_type(fmt.mustache(value), fmt.JsonValue)


def test_domain_apis_return_sympy_sets() -> None:
    assert_type(domain(x**2, d=x), sympy.Set)


def test_numeric_predicates_narrow_objects_to_sympy_expressions() -> None:
    finite_real: object = sympy.sqrt(2)
    finite_integer: object = sympy.Add(1, 1, evaluate=False)

    if is_finite_real_number(finite_real):
        assert_type(finite_real, sympy.Expr)

    if is_finite_integer(finite_integer):
        assert_type(finite_integer, sympy.Expr)


def test_vector_predicates_return_booleans() -> None:
    t = sympy.Symbol("t")
    vector: VectorLike = (1, t)
    vector_input: VectorInput = vector

    assert_type(is_zero(vector_input), bool)
    assert_type(are_parallel((1, 2), (2, 4)), bool)
    assert_type(are_orthogonal((1, 0), (0, 1)), bool)
    assert_type(
        same_parametric_line(
            (t, 2 * t),
            (1 + t, 2 + 2 * t),
            parameter=t,
            exact=True,
        ),
        bool,
    )
    assert_type(
        equivalence.same_polynomial_up_to_scale(t + 1, 2 * t + 2, variables=t),
        bool,
    )


def test_vector_constructors_return_symbolic_vectors() -> None:
    vector: VectorInput = (1, x, 3)

    assert_type(vec(vector), tuple[sympy.Expr, ...])
    assert_type(vec([1, x, 3]), tuple[sympy.Expr, ...])
    assert_type(vec(sympy.Tuple(1, x, 3)), tuple[sympy.Expr, ...])
    assert_type(vec(1, x, 3), tuple[sympy.Expr, ...])
    assert_type(vec(x, n=3), tuple[sympy.Expr, ...])
    assert_type(basis(0, n=3), tuple[sympy.Expr, ...])
    assert_type(basis(n=3), tuple[tuple[sympy.Expr, ...], ...])


def test_vector_products_return_symbolic_values() -> None:
    assert_type(dot((1, 2), (3, 4)), sympy.Expr)
    assert_type(
        cross((1, 0, 0), (0, 1, 0)),
        tuple[sympy.Expr, sympy.Expr, sympy.Expr],
    )
    assert_type(curl((x, 0, 0)), tuple[sympy.Expr, sympy.Expr, sympy.Expr])
    assert_type(divergence((x, 0, 0)), sympy.Expr)
    assert_type(normal(x**2, at=(2,)), tuple[sympy.Expr, ...])


def test_vector_evaluation_returns_typed_tuples() -> None:
    vector: VectorInput = (x, x**2)

    assert_type(eval_at(vector, x=2), tuple[sympy.Expr, ...])
    assert_type(eval_at_(x=2)(vector), tuple[sympy.Expr, ...])
    assert_type(finite_at(vector, x=2), tuple[sympy.Expr, ...])
    assert_type(evalf_at(vector, x=2), tuple[float, ...])
    assert_type(evalf_at_(x=2)(vector), tuple[float, ...])


def test_translation_preserves_scalar_and_vector_return_types() -> None:
    expression = sympy.Symbol("x")
    vector: VectorInput = (expression, expression**2)

    assert_type(functions.translate_through(expression, x=2, y=5), sympy.Expr)
    assert_type(functions.translate_through_(x=2, y=5)(expression), sympy.Expr)
    assert_type(
        functions.translate_through(vector, x=2, y=(5, 6)), tuple[sympy.Expr, ...]
    )
    assert_type(
        functions.translate_through_(x=2, y=(5, 6))(vector), tuple[sympy.Expr, ...]
    )


def test_vector_calculus_returns_symbolic_vectors() -> None:
    vector: VectorInput = (x, x**2)

    assert_type(d(vector), tuple[sympy.Expr, ...])
    assert_type(derivative(vector, d=x), tuple[sympy.Expr, ...])
    assert_type(derivative([x, x**2], d=x), tuple[sympy.Expr, ...])
    assert_type(derivative(sympy.Tuple(x, x**2), d=x), tuple[sympy.Expr, ...])
    assert_type(derivative_(d=x)(vector), tuple[sympy.Expr, ...])
    assert_type(integrate(vector, d=x), tuple[sympy.Expr, ...])
    assert_type(integrate(vector, d=x, C="K"), tuple[sympy.Expr, ...])
    assert_type(integrate(vector, d=x, C=sympy.Symbol("K")), tuple[sympy.Expr, ...])
    assert_type(integrate(vector, d=x, C=None), tuple[sympy.Expr, ...])
    assert_type(integrate([x, x**2], d=x, C=None), tuple[sympy.Expr, ...])
    assert_type(integrate(sympy.Tuple(x, x**2), d=x, C=None), tuple[sympy.Expr, ...])
    assert_type(integrate_(d=x, C=None)(vector), tuple[sympy.Expr, ...])
    assert_type(integrate_(d=x)(vector), tuple[sympy.Expr, ...])
    assert_type(
        integrate(vector, d=x, C=None, known_antideriv_point=(0, (1, 2))),
        tuple[sympy.Expr, ...],
    )


def test_multiple_choice_lens_has_a_typed_boolean_award() -> None:
    data: pl.QuestionData
    data = {  # pyright: ignore[reportAssignmentType]
        "params": {"answer": [{"key": "a"}, {"key": "b"}]},
        "correct_answers": {"answer": {"key": "a"}},
        "submitted_answers": {"answer": "b"},
        "partial_scores": {},
        "feedback": {},
        "score": 0.0,
    }

    question = MultipleChoiceQuestion(data, "answer")

    assert_type(question.answer_choices, tuple[MultipleChoiceOption, ...])
    assert_type(question.answer_keys, tuple[str, ...])
    assert_type(question.get_choice("a"), MultipleChoiceOption | None)
    assert_type(question.correct_answer, str)
    assert_type(question.correct_choice, MultipleChoiceOption)
    assert_type(question.submitted_answer, str | None)
    assert_type(question.submitted_choice, MultipleChoiceOption | None)
    assert_type(question.award_credit_for(), bool)
    assert_type(question.award_credit_for(("a", {"key": "b"})), bool)


def test_text_parsers_preserve_the_expression_or_set_possibility() -> None:
    assert_type(to_expr("x + 1", variables=x), SympyValue)
    assert_type(str_to_sympy("{1, 2}", variables=()), SympyValue)


def test_set_values_remain_sets_when_parsed() -> None:
    value: SetLike = sympy.Interval(0, 1)
    parsed = to_expr(value)
    symbolic_values: tuple[PlValue, ...] = (x, 1, 1.5, value)

    assert_type(parsed, sympy.Set)
    assert parsed is value
    assert symbolic_values == (x, 1, 1.5, value)


def test_input_types_accept_and_validate_sympy_json() -> None:
    expr_json: psu.SympyJson = pl.sympy_to_json(x**2 + 1)
    set_json: psu.SympyJson = pl.sympy_to_json(sympy.Interval(0, 1), allow_sets=True)
    expr_input: ExprInput = expr_json
    vector_json: tuple[psu.SympyJson, ...] = (
        pl.sympy_to_json(x),
        pl.sympy_to_json(sympy.Integer(1)),
    )
    vector_input: VectorInput = vector_json
    set_input: SetInput = set_json
    sympy_inputs: tuple[SympyInput, ...] = (expr_input, set_input)

    assert_type(to_expr(expr_json), SympyValue)
    assert_type(to_expr(set_json), SympyValue)
    assert_type(_input_to_expr(expr_input), sympy.Expr)
    assert_type(_input_to_set(set_input), sympy.Set)
    assert_type(derivative(expr_input, d=x), sympy.Expr)
    assert_type(integrate(expr_input, d=x), sympy.Expr)
    assert_type(derivative(vector_input, d=x), tuple[sympy.Expr, ...])
    assert_type(integrate(vector_input, d=x, C=None), tuple[sympy.Expr, ...])
    assert_type(dot((expr_input,), (1,)), sympy.Expr)
    assert_type(vec(expr_input, 1), tuple[sympy.Expr, ...])
    assert_type(vec(expr_input, n=3), tuple[sympy.Expr, ...])
    assert_type(vec(vector_input), tuple[sympy.Expr, ...])
    assert_type(dot(vector_input, (1, 1)), sympy.Expr)
    assert_type(is_zero((expr_input,)), bool)
    assert_type(are_parallel((expr_input,), (1,)), bool)
    assert_type(are_orthogonal((expr_input,), (1,)), bool)
    assert_type(
        same_parametric_line(
            (expr_input,),
            (expr_input,),
            parameter="x",
        ),
        bool,
    )
    assert_type(latex(set_input), str)
    assert _input_to_expr(expr_input) == x**2 + 1
    assert _input_to_set(set_input) == sympy.Interval(0, 1)
    assert latex(set_input) == r"\left[0, 1\right]"
    assert_type(latex((expr_input, (set_input, x))), str)
    assert_type(latex((sympy.Tuple(x, 1), sympy.Tuple())), str)
    assert eq(
        reimann_sum(
            expr_input,
            d=x,
            bounds=(0, 1),
            n=2,
            method="left",
        ),
        sympy.Rational(9, 8),
    )
    assert len(sympy_inputs) == 2


def test_input_types_reject_sympy_json_with_the_wrong_value_kind() -> None:
    expr_json: psu.SympyJson = pl.sympy_to_json(x + 1)
    set_json: psu.SympyJson = pl.sympy_to_json(sympy.FiniteSet(1, 2), allow_sets=True)

    with pytest.raises(TypeError, match="Expected an expression"):
        derivative(set_json, d=x)

    with pytest.raises(TypeError, match="Expected a set"):
        _input_to_set(expr_json)


type Outcome = Literal["converges", "diverges"]


def test_choice_sets_keep_their_tag_type() -> None:
    tagged = multiple_choice(
        Choice[Outcome]("proves convergence", tag="converges"),
        Choice[Outcome]("proves divergence", tag="diverges"),
        correct="converges",
    )

    assert_type(tagged, ChoiceSet[Outcome])
    assert_type(tagged.get_tag("diverges").tag, Outcome | None)
    assert_type(multiple_choice("a", "b", correct="a"), ChoiceSet[str])
    assert_type(checkbox("a", "b", correct=["a"]), ChoiceSet[str])


def test_checkbox_lens_has_typed_answers() -> None:
    data: pl.QuestionData
    data = {  # pyright: ignore[reportAssignmentType]
        "params": {"answer": [{"key": "a"}, {"key": "b"}]},
        "correct_answers": {"answer": [{"key": "a"}]},
        "submitted_answers": {"answer": ["b"]},
    }

    question = CheckboxQuestion(data, "answer")

    assert_type(question.correct_answer, list[str])
    assert_type(question.correct_choices, tuple[MultipleChoiceOption, ...])
    assert_type(question.submitted_answer, list[str] | None)
    assert_type(question.submitted_choices, tuple[MultipleChoiceOption, ...])


def test_choice_lenses_type_their_tags() -> None:
    data: pl.QuestionData
    data = {  # pyright: ignore[reportAssignmentType]
        "params": {
            "answer": [{"key": "a", "html": "yes"}],
            "answer_options": [{"text": "yes", "tag": "converges"}],
        },
        "submitted_answers": {"answer": "a"},
    }

    question = MultipleChoiceQuestion[Outcome](data, "answer")
    boxes = CheckboxQuestion[Outcome](data, "answer")

    assert_type(question["converges"], MultipleChoiceOption)
    assert_type(question.submitted_tag(), Outcome | None)
    assert_type(question.tag_of("a"), Outcome | None)
    assert_type(boxes.submitted_tags(), tuple[Outcome, ...])
    assert_type(MultipleChoiceQuestion(data, "answer").submitted_tag(), str | None)
    with pytest.raises(KeyError):
        _ = question["oscillates"]  # pyright: ignore[reportArgumentType]
