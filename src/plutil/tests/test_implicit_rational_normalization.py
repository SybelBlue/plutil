"""Guarded fraction clearing must preserve domains, bounds, and submissions."""

import copy
from collections.abc import Callable
from typing import Any, cast

import prairielearn as pl
import pytest
import sympy as sp
from sympy.logic.boolalg import Boolean

from plutil import (
    ImplicitWitnesses,
    SympyQuestion,
    check_implicit_equivalence,
    equivalence,
    validate_implicit_expression_input,
    validate_implicit_polynomial_input,
)
from plutil.tests.helpers import question_data


def _symbolic_json(text: str, variables: tuple[sp.Symbol, ...]) -> dict[str, Any]:
    """Store literal source without first constructing/evaluating a SymPy Expr."""
    return {
        "_type": "sympy",
        "_value": text,
        "_variables": [variable.name for variable in variables],
        "_assumptions": {
            variable.name: variable.assumptions0 for variable in variables
        },
    }


@pytest.mark.parametrize("scale", [-3, -1, 1, sp.Rational(2, 3)])
@pytest.mark.parametrize(
    ("reference", "candidate"),
    [
        ("(y+5)/x**2-c", "y+5-c*x**2"),
        ("y+5-c*x**2", "(y+5)/x**2-c"),
        ("(y+5)/x**2-c", "(y+5-c*x**2)/x"),
    ],
    ids=["rational-reference", "rational-candidate", "both-rational"],
)
def test_guarded_parabola_family(
    scale: sp.Rational | int, reference: str, candidate: str
) -> None:
    x, y, c = sp.symbols("x y c", real=True)
    candidate = f"({scale})*({candidate})"
    data = question_data(
        submitted_answers={"answer": _symbolic_json(candidate, (x, y, c)), "other": 17},
        raw_submitted_answers={"answer": candidate},
        format_errors={"other": "Unrelated error."},
        params={"unrelated": {"values": [1, 2, 3]}},
        extensions={"example": {"path": "/tmp/example"}},
    )
    original = copy.deepcopy(data)
    lens = SympyQuestion(data, "answer", variables=(x, y, c))

    assert validate_implicit_expression_input(
        lens, condition=sp.Ne(x, 0), timeout_seconds=5
    )
    result = check_implicit_equivalence(
        reference, lens, variables=(x, y, c), condition=sp.Ne(x, 0), timeout_seconds=5
    )

    assert result.accepted and result.exact
    assert result.method == "canonical"
    assert data == original


@pytest.mark.parametrize("serialized", [False, True], ids=["string", "json-string"])
@pytest.mark.parametrize(
    ("reference", "candidate", "names"),
    [
        ("y-2", "y - sqrt(4)", "y"),
        ("y-2*x+z", "y - 4^(1/2)*x + z", "x y z"),
        ("y-x", "y - x + 2^70 - 2^70", "x y"),
        ("y-x", "y - 10^20*x/10^20", "x y"),
        ("27-x", "9^(3/2)-x", "x"),
        ("243-x", "9^(5/2)-x", "x"),
        ("1/243-x", "9^(-5/2)-x", "x"),
        ("2-x", "32^(1/5)-x", "x"),
    ],
    ids=[
        "constant-sqrt",
        "three-variable-radical",
        "constant-sum",
        "constant-product",
        "radical-cube",
        "radical-fifth-power",
        "negative-radical-power",
        "fifth-root",
    ],
)
def test_exact_constant_arithmetic_in_parsed_residuals(
    serialized: bool, reference: str, candidate: str, names: str
) -> None:
    variables = tuple(sp.symbols(names, seq=True, real=True))
    submitted = _symbolic_json(candidate, variables) if serialized else candidate
    data = question_data(submitted_answers={"answer": submitted})
    original = copy.deepcopy(data)
    lens = SympyQuestion(data, "answer", variables=variables)

    assert validate_implicit_expression_input(lens)
    assert validate_implicit_polynomial_input(lens)
    result = check_implicit_equivalence(reference, lens, variables=variables)
    assert result.accepted and result.exact
    assert result.method == "canonical"
    assert data == original


@pytest.mark.parametrize("entry", ["compare", "validate", "witness"])
def test_oversized_radicals_are_rejected_before_root_extraction(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    x = sp.Symbol("x")
    radical = f"{(1 << 12700) + 12345}^(1/2)"
    data = question_data(
        submitted_answers={"answer": _symbolic_json(radical + "-x", (x,))}
    )

    def unexpected_root(*args: object, **kwargs: object) -> None:
        pytest.fail("an oversized radical base must be rejected before root extraction")

    monkeypatch.setattr(equivalence.sp, "integer_nthroot", unexpected_root)
    message = "constant radical base numerators and denominators must fit in 128 bits"
    if entry == "validate":
        assert not validate_implicit_expression_input(
            SympyQuestion(data, "answer", variables=x)
        )
        assert message in data["format_errors"]["answer"]
        assert data["submitted_answers"]["answer"] is None
    elif entry == "compare":
        with pytest.raises(ValueError, match=message):
            check_implicit_equivalence(x, radical + "-x", variables=x)
    else:
        with pytest.raises(ValueError, match=message):
            check_implicit_equivalence(
                x, x, variables=x, witnesses=ImplicitWitnesses(neq={x: radical})
            )


def test_shared_divisors_have_only_original_polynomial_generators() -> None:
    x, y = sp.symbols("x y")
    divisors: set[sp.Poly] = set()
    for residual in ("sqrt(y)+1/(x+1)", "y^(1/3)+2/(x+1)"):
        fraction = equivalence._rational_polynomials(
            equivalence._validated_implicit_expr(residual, (x, y)),
            (x, y),
            max_total_degree=4,
            max_terms=30,
            max_coefficient_bits=64,
        )
        assert fraction is not None
        _numerator, denominator, original_divisors = fraction
        assert denominator.gens == (x, y)
        divisors.update(original_divisors)
    assert divisors == {sp.Poly(x + 1, x, y, domain=sp.QQ)}


@pytest.mark.parametrize(
    "validator",
    [validate_implicit_polynomial_input, validate_implicit_expression_input],
)
@pytest.mark.parametrize(
    "answer",
    ["x = 1", pl.to_json(sp.Interval(0, 1)), sp.Eq(sp.Symbol("x"), 1)],
    ids=["equation-string", "set-json", "equation-object"],
)
def test_nonexpression_submissions_receive_an_expression_error(
    validator: Callable[[SympyQuestion], bool], answer: Any
) -> None:
    x = sp.Symbol("x")
    data = question_data(submitted_answers={"answer": answer})
    assert not validator(SympyQuestion(data, "answer", variables=x))
    assert "the answer must be an expression" in data["format_errors"]["answer"]
    assert data["submitted_answers"]["answer"] is None


@pytest.mark.parametrize("serialized", [False, True], ids=["string", "json-string"])
def test_strict_polynomial_validation_preserves_original_poles(
    serialized: bool,
) -> None:
    x, y = sp.symbols("x y")
    candidate = "x**2/x - y"
    submitted = _symbolic_json(candidate, (x, y)) if serialized else candidate
    data = question_data(submitted_answers={"answer": submitted})
    lens = SympyQuestion(data, "answer", variables=(x, y))

    result = check_implicit_equivalence(x - y, lens, variables=(x, y))
    assert not result.accepted
    assert result.reason == "cad-domain-invalid"
    assert not validate_implicit_polynomial_input(lens)
    assert data["submitted_answers"]["answer"] is None


def test_equivalent_rational_witness_coordinates_count_as_one_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y = sp.symbols("x y")
    monkeypatch.setattr(
        equivalence,
        "_slice_evidence",
        lambda *args, **kwargs: equivalence._SliceEvidence(None, ()),
    )
    result = check_implicit_equivalence(
        y,
        y * (x + 1),
        variables=(x, y),
        strategy="witness",
        on_inconclusive="witness",
        witnesses=ImplicitWitnesses(
            eq=({x: "1/2", y: 0}, {x: "2/4", y: 0}, {x: 1, y: 0})
        ),
    )
    assert not result.accepted and not result.exact
    assert result.reason == "insufficient-witness-evidence"


@pytest.mark.parametrize(
    ("reference", "candidate", "region", "accepted"),
    [
        ("y-1", "(y-1)/(x**2+1)", lambda x, y: {}, True),
        ("y-1", "(y-1)/(x-1)", lambda x, y: {"condition": x > 1}, True),
        (
            "y-1",
            "(y-1)/(x*y+5)",
            lambda x, y: {"domains": {x: sp.Interval(0, 1), y: sp.Interval(0, 1)}},
            True,
        ),
        (
            "x-y",
            "1/x-1/y",
            lambda x, y: {
                "condition": sp.And(
                    cast(Boolean, sp.Ne(x, 0)), cast(Boolean, sp.Ne(y, 0))
                )
            },
            True,
        ),
        ("y-x", "(y-x)*sqrt(x)/x", lambda x, y: {"condition": x > 0}, True),
        ("y-x", "(y-x)*sqrt(x)/x", lambda x, y: {"condition": sp.Ne(x, 0)}, False),
        ("0", "(sqrt(x)-sqrt(x))/x", lambda x, y: {"condition": sp.Ne(x, 0)}, False),
    ],
    ids=[
        "positive-divisor",
        "shifted-divisor",
        "box-domain",
        "two-divisors",
        "root-and-reciprocal",
        "undefined-root",
        "cancelled-root",
    ],
)
def test_general_rational_divisors(
    reference: str,
    candidate: str,
    region: Callable[[sp.Symbol, sp.Symbol], dict[str, Any]],
    accepted: bool,
) -> None:
    x, y = sp.symbols("x y", real=True)
    data = question_data(
        submitted_answers={"answer": _symbolic_json(candidate, (x, y))}
    )
    original = copy.deepcopy(data)
    lens = SympyQuestion(data, "answer", variables=(x, y))
    result = check_implicit_equivalence(
        reference, lens, variables=(x, y), **region(x, y), seed=0
    )
    assert data == original
    assert result.accepted is accepted
    assert result.exact is accepted
    assert validate_implicit_expression_input(lens, **region(x, y)) is accepted
    if accepted:
        assert data == original
    else:
        assert data["submitted_answers"]["answer"] is None


def test_three_variable_example_uses_polynomial_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y, c = sp.symbols("x y c", real=True)
    candidate = (y + 5) / x**2 - c
    data = question_data(submitted_answers={"answer": pl.to_json(candidate)})

    def unexpected_abstraction(*args: object, **kwargs: object) -> None:
        pytest.fail("guarded fractions must not consume auxiliary CAD variables")

    monkeypatch.setattr(
        equivalence, "_abstract_powered_formula", unexpected_abstraction
    )
    assert validate_implicit_expression_input(
        SympyQuestion(data, "answer", variables=(x, y, c)), condition=sp.Ne(x, 0)
    )
    result = check_implicit_equivalence(
        y + 5 - c * x**2, candidate, variables=(x, y, c), condition=sp.Ne(x, 0)
    )
    assert result.accepted and result.exact
    assert result.method == "canonical"


@pytest.mark.parametrize("extra_component", [False, True])
def test_fraction_clearing_does_not_accept_wrong_zero_sets(
    extra_component: bool,
) -> None:
    x, y, c = sp.symbols("x y c", real=True)
    reference = y + 5 - c * x**2
    candidate = (y + 5) / x**2 - (c if extra_component else 2 * c)
    if extra_component:
        candidate *= x - 1

    result = check_implicit_equivalence(
        reference, candidate, variables=(x, y, c), condition=sp.Ne(x, 0), seed=0
    )

    assert result.verdict == "different"
    assert result.exact and not result.accepted


@pytest.mark.parametrize(
    "condition", [lambda x: sp.true, lambda x: x >= 0, lambda x: sp.Ne(x, 1)]
)
def test_divisor_zero_anywhere_in_region_prevents_clearing(
    condition: Callable[[sp.Symbol], sp.Basic],
) -> None:
    x, y, c = sp.symbols("x y c", real=True)
    candidate = (y + 5) / x**2 - c
    data = question_data(submitted_answers={"answer": pl.to_json(candidate)})

    result = check_implicit_equivalence(
        y + 5 - c * x**2, candidate, variables=(x, y, c), condition=condition(x)
    )
    assert not result.accepted and not result.exact
    assert result.reason == "cad-domain-invalid"
    assert not validate_implicit_expression_input(
        SympyQuestion(data, "answer", variables=(x, y, c)), condition=condition(x)
    )
    assert data["submitted_answers"]["answer"] is None
    assert "cad-domain-invalid" in data["format_errors"]["answer"]
    assert "divisors are nonzero" in data["format_errors"]["answer"]


@pytest.mark.parametrize(
    ("domain", "accepted"),
    [
        (sp.Interval.open(0, sp.oo), True),
        (sp.Interval(-3, -1), True),
        (sp.Interval(1, 4), True),
        (sp.Interval.Lopen(0, 1), True),
        (sp.Interval(0, 1), False),
        (sp.Interval(-1, 1), False),
    ],
)
def test_interval_domains_control_divisor_proofs(
    domain: sp.Set, accepted: bool
) -> None:
    x, y, c = sp.symbols("x y c", real=True)
    candidate = (y + 5) / x**2 - c
    data = question_data(submitted_answers={"answer": pl.to_json(candidate)})

    assert (
        validate_implicit_expression_input(
            SympyQuestion(data, "answer", variables=(x, y, c)), domains={x: domain}
        )
        is accepted
    )
    result = check_implicit_equivalence(
        y + 5 - c * x**2, candidate, variables=(x, y, c), domains={x: domain}
    )
    assert result.accepted is accepted
    assert result.exact is accepted


@pytest.mark.parametrize(
    "expression",
    [
        lambda x: sp.Pow(sp.Pow(x, -1, evaluate=False), -1, evaluate=False),
        lambda x: sp.Mul(x, sp.Pow(x, -1, evaluate=False), evaluate=False),
        lambda x: sp.Mul(0, sp.Pow(x, -1, evaluate=False), evaluate=False),
        lambda x: sp.Pow(sp.Pow(x, -1, evaluate=False), 0, evaluate=False),
        lambda x: sp.Pow(1 + sp.Pow(x, -1, evaluate=False), -1, evaluate=False),
    ],
)
@pytest.mark.parametrize("guarded", [False, True])
def test_original_divisors_survive_nested_reciprocals_and_cancellation(
    expression: Callable[[sp.Symbol], sp.Expr], guarded: bool
) -> None:
    # Real declarations also exercise alignment of the plain serialized symbols.
    x = sp.Symbol("x")
    real_variables = sp.symbols("x y c", real=True)
    residual = expression(x)
    condition = (
        sp.And(cast(Boolean, sp.Ne(x, 0)), cast(Boolean, sp.Ne(x + 1, 0)))
        if guarded
        else sp.Ne(x + 1, 0)
    )
    data = question_data(submitted_answers={"answer": pl.to_json(residual)})
    original = copy.deepcopy(data)

    result = check_implicit_equivalence(
        residual, residual, variables=real_variables, condition=condition
    )
    assert result.accepted is guarded
    assert result.exact is guarded
    assert (
        validate_implicit_expression_input(
            SympyQuestion(data, "answer", variables=real_variables), condition=condition
        )
        is guarded
    )
    if guarded:
        assert data == original
    else:
        assert result.reason == "cad-domain-invalid"
        assert data["submitted_answers"]["answer"] is None


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        (lambda x: sp.sin(x) / x, "powered expression"),
        (lambda x: (x + sp.Float("0.5")) / x, "exact rational coefficients"),
        (lambda x: x**-4, "total degree 4"),
        (lambda x: (x**4 + 1) ** 4 / x, "total degree"),
        (lambda x: (x + 2**80) / x, "64 bits"),
        (
            lambda x: sp.Add(x, sp.Pow(2, 10**9, evaluate=False), evaluate=False),
            "12800-bit working size limit",
        ),
        (
            lambda x: sp.Pow(2, sp.Rational(1, 2**100), evaluate=False) - x,
            "total degree 4",
        ),
        (
            lambda x: sp.Add(
                *(sp.Mul(i, x, evaluate=False) for i in range(201)), evaluate=False
            ),
            "too large",
        ),
    ],
)
def test_original_input_limits_run_before_normalization(
    monkeypatch: pytest.MonkeyPatch,
    expression: Callable[[sp.Symbol], sp.Expr],
    message: str,
) -> None:
    x = sp.Symbol("x")

    def unexpected_normalization(*args: object, **kwargs: object) -> None:
        pytest.fail("unsupported input must be rejected before fraction construction")

    monkeypatch.setattr(equivalence, "_rational_polynomials", unexpected_normalization)
    with pytest.raises(ValueError, match=message):
        check_implicit_equivalence(x, expression(x), variables=x, condition=sp.Ne(x, 0))
    data = question_data(submitted_answers={"answer": expression(x)})
    assert not validate_implicit_expression_input(
        SympyQuestion(data, "answer", variables=x), condition=sp.Ne(x, 0)
    )


def test_combined_fraction_degree_is_guarded_before_multiplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y = sp.symbols("x y")
    residual = x**-3 + y**-3
    original_multiply = sp.Poly.__mul__

    def bounded_multiply(left: sp.Poly, right: Any) -> Any:
        if isinstance(right, sp.Poly):
            assert left.total_degree() + right.total_degree() <= 4
        return original_multiply(left, right)

    monkeypatch.setattr(sp.Poly, "__mul__", bounded_multiply)
    result = check_implicit_equivalence(
        residual,
        residual,
        variables=(x, y),
        condition=sp.And(cast(Boolean, sp.Ne(x, 0)), cast(Boolean, sp.Ne(y, 0))),
    )
    assert not result.accepted
    assert result.reason == "cad-variable-limit"


def test_normalization_obeys_stricter_validation_limits() -> None:
    x, y, c = sp.symbols("x y c")
    data = question_data(submitted_answers={"answer": pl.to_json((y + 5) / x**2 - c)})
    assert not validate_implicit_expression_input(
        SympyQuestion(data, "answer", variables=(x, y, c)),
        condition=sp.Ne(x, 0),
        max_terms=2,
    )
    assert data["submitted_answers"]["answer"] is None


@pytest.mark.parametrize("limit", ["terms", "coefficients"])
def test_combining_fractions_cannot_bypass_polynomial_limits(
    monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    x, y = sp.symbols("x y")
    residual = (
        1 / (x + 1) + 1 / (y + 1) + 1 / (x + y + 1)
        if limit == "terms"
        else 1 / (2**40 * x + 1) + 1 / (2**40 * x + 2)
    )
    data = question_data(submitted_answers={"answer": pl.to_json(residual)})

    def unexpected_cad(*args: object, **kwargs: object) -> None:
        pytest.fail("oversized fractions must not reach denominator CAD")

    monkeypatch.setattr(equivalence, "_run_cad", unexpected_cad)
    assert not validate_implicit_expression_input(
        SympyQuestion(data, "answer", variables=(x, y)),
        condition=sp.And(x > 0, y > 0),
        max_variables=2,
        max_terms=3 if limit == "terms" else 30,
    )
    assert data["submitted_answers"]["answer"] is None


@pytest.mark.parametrize(
    ("run", "parse_accepted"),
    [
        (equivalence._CadRunResult(timed_out=True, reason="cad-timeout"), True),
        (equivalence._CadRunResult(reason="cad-error:ImportError"), True),
        (equivalence._CadRunResult(reason="cad-domain-unproved"), False),
        (equivalence._CadRunResult(results=(False,)), False),
    ],
)
def test_denominator_proof_requires_exact_success(
    monkeypatch: pytest.MonkeyPatch,
    run: equivalence._CadRunResult,
    parse_accepted: bool,
) -> None:
    x, y, c = sp.symbols("x y c")
    candidate = (y + 5) / x**2 - c
    data = question_data(submitted_answers={"answer": pl.to_json(candidate)})
    original = copy.deepcopy(data)
    monkeypatch.setattr(equivalence, "_run_cad", lambda *args, **kwargs: run)

    result = check_implicit_equivalence(
        y + 5 - c * x**2,
        candidate,
        variables=(x, y, c),
        condition=sp.Ne(x, 0),
        on_inconclusive="witness",
        witnesses=ImplicitWitnesses(eq=tuple({x: n, y: -5, c: 0} for n in (1, 2, 3))),
    )
    assert not result.accepted and not result.exact
    assert result.timed_out is run.timed_out
    assert (
        validate_implicit_expression_input(
            SympyQuestion(data, "answer", variables=(x, y, c)), condition=sp.Ne(x, 0)
        )
        is parse_accepted
    )
    if parse_accepted:
        assert data == original


def test_denominator_and_comparison_proofs_share_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y, c = sp.symbols("x y c")
    clock = 0.0
    budgets: list[float] = []

    def run_cad(*args: object, timeout_seconds: float, **kwargs: object) -> Any:
        nonlocal clock
        budgets.append(timeout_seconds)
        clock += 0.6
        return equivalence._CadRunResult(results=(len(budgets) == 1,))

    monkeypatch.setattr(equivalence, "_monotonic", lambda: clock)
    monkeypatch.setattr(equivalence, "_run_cad", run_cad)
    monkeypatch.setattr(
        equivalence,
        "_slice_evidence",
        lambda *args, **kwargs: equivalence._SliceEvidence(None, ()),
    )
    result = check_implicit_equivalence(
        (y + 5 - c * x**2) / x,
        (y + 5) / x**2 - 2 * c,
        variables=(x, y, c),
        condition=sp.Ne(x, 0),
    )
    assert result.verdict == "different" and result.exact
    assert budgets == [pytest.approx(1.0), pytest.approx(0.4)]


def test_normalization_uses_internal_proofs_and_retries_after_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from plutil._vendor.sympy_extras.polys.cad import qe

    x, y, c = sp.symbols("x y c")
    candidate = (y + 5) / x**2 - c
    data = question_data(submitted_answers={"answer": pl.to_json(candidate)})
    original = copy.deepcopy(data)
    proof_calls = 0
    original_decide = qe.decide

    def counted_decide(*args: Any, **kwargs: Any) -> Any:
        nonlocal proof_calls
        proof_calls += 1
        return original_decide(*args, **kwargs)

    def unexpected_public_check(*args: object, **kwargs: object) -> None:
        pytest.fail("normalization must not recurse into the public checker")

    monkeypatch.setattr(qe, "decide", counted_decide)
    monkeypatch.setattr(
        equivalence, "check_implicit_equivalence", unexpected_public_check
    )
    lens = SympyQuestion(data, "answer", variables=(x, y, c))
    assert validate_implicit_expression_input(lens, condition=sp.Ne(x, 0))
    result = check_implicit_equivalence(
        y + 5 - c * x**2, lens, variables=(x, y, c), condition=sp.Ne(x, 0)
    )
    assert result.accepted and result.exact
    assert proof_calls == 2
    assert data == original


def test_no_cad_proof_is_attempted_by_canonical_strategy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = sp.Symbol("x")

    def unexpected_cad(*args: object, **kwargs: object) -> None:
        pytest.fail("canonical strategy must not run a denominator CAD proof")

    monkeypatch.setattr(equivalence, "_run_cad", unexpected_cad)
    result = check_implicit_equivalence(
        x, 1 / x, variables=x, condition=sp.Ne(x, 0), strategy="canonical"
    )
    assert result.reason == "powered-expression-requires-cad"
    assert not result.accepted
