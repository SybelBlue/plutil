# Implicit-equation equivalence

Full API reference: {py:mod}`plutil.equivalence`.

`check_implicit` compares equations through residuals: pass `f` for
the equation `f = 0`. Two residuals are equivalent when they have the same real
zero set in the requested region. Their nonzero sets therefore agree as well.
The result reports whether the conclusion is exact, which method produced it,
and whether the selected grading policy accepts the answer.

```python
import sympy as sp

from plutil import equivalence

x, y = sp.symbols("x y")
result = equivalence.check_implicit(
    x**2 + y**2,
    x**4 + y**4,
    variables=(x, y),
)

assert result.verdict == "equivalent"
assert result.accepted
assert result.exact
```

## Polynomial residuals up to scale

`equivalence.same_polynomial_up_to_scale(reference, candidate, *, variables)`
checks whether two nonzero polynomial residuals differ by a nonzero real
constant. It accepts already parsed SymPy expressions and has no effect on
scores. Declare every polynomial variable; constants are allowed, including
nonzero constant residuals. Coefficients must be exact, finite real SymPy
numbers, so decimal `Float` coefficients are rejected. Symbolic coefficient
equalities must be established; if SymPy cannot prove one, the predicate
returns `False`.

This is narrower than `grade_implicit`, which compares real zero sets.
For example, `x` and `x**3` have the same zero set but are not scalar
multiples. Zero residuals, undeclared symbols, nonpolynomials, and non-real
or non-finite coefficients are also rejected.

Canonical and follow-through grading can share the predicate while the lens
continues to own score and feedback decisions:

```python
import sympy as sp

from plutil import SympyQuestion, equivalence


def grade_equation(lens: SympyQuestion, follow_through: sp.Expr) -> None:
    submitted = lens.submitted_answer
    if lens.format_error is not None or not isinstance(submitted, sp.Expr):
        return

    canonical = lens.correct_answer
    if isinstance(canonical, sp.Expr) and equivalence.same_polynomial_up_to_scale(
        canonical, submitted, variables=lens.variables
    ):
        lens.set_rich_score(1.0, preserve_higher=True)
    elif equivalence.same_polynomial_up_to_scale(
        follow_through, submitted, variables=lens.variables
    ):
        lens.set_rich_score(
            1.0,
            feedback="This result is consistent with your earlier work.",
            preserve_higher=True,
        )
```

## Supported exact contract for `check_implicit`

This API intentionally supports a bounded subset so a student submission
cannot start an unbounded symbolic calculation. Every residual and individual
region polynomial must satisfy these limits:

- residuals are polynomials over exact rational coefficients or use supported
  negative integer and noninteger rational powers;
- variables are real;
- residual, region, and generated defining polynomials have total degree at
  most four;
- each polynomial has at most 30 terms; and
- coefficient numerators and denominators fit in 64 bits.

The exact CAD tier additionally accepts at most three original plus generated
variables, four authored region relations, and 60 terms across the complete
request. Each distinct abstracted power expression introduces one generated
variable; an identical expression shared by the residuals is reused.
When power abstraction is needed, different negative exponents of the same base
are distinct expressions, so `x**-1` and `x**-2`, for example, introduce two
generated variables.
Requests that are individually valid but exceed this combined CAD envelope
return an inconclusive verdict instead of raising an input error.

Rational powers follow SymPy's principal-real convention. A noninteger power
requires a nonnegative base, including powers with odd denominators, and a
negative noninteger power requires a strictly positive base. The checker proves
these requirements over the entire region before comparing zero sets. Put the
needed guards in `condition` or `domains`:

```python
result = equivalence.check_implicit(
    sp.sqrt(x) + y,
    x - y**2,
    variables=(x, y),
    condition=sp.And(x >= 0, y <= 0),
)

assert result.verdict == "equivalent"
assert result.exact
```

Positive and negative fractional powers use the same exact lowering. For
example, `x**sp.Rational(3, 2)` is supported where `x >= 0`, and
`x**sp.Rational(-1, 2)` is supported where `x > 0`. Negative integer powers
require only a nonzero base, so `x**-1` is supported where `sp.Ne(x, 0)`,
including negative values of `x`. These powers are only supported in residuals;
region conditions remain polynomial and interval endpoints remain rational.

For bounded rational residuals built from integer powers, the checker first
tries guarded denominator clearing on **both** residuals. It collects every
original divisor, including those inside nested reciprocals, and uses an exact
polynomial CAD proof that all are nonzero throughout `condition` and `domains`.
Only then can it compare the polynomial numerators without auxiliary variables:

```python
x, y, c = sp.symbols("x y c", real=True)
result = equivalence.check_implicit(
    y + 5 - c * x**2,
    (y + 5) / x**2 - c,
    variables=(x, y, c),
    condition=sp.Ne(x, 0),
)

assert result.accepted and result.exact
assert result.method == "canonical"
```

Here `c` remains a comparison variable. The same normalization is used by
`validate_implicit`. Original residual limits still apply,
and all intermediate numerators, denominators, and divisor polynomials must
also fit the polynomial limits. Degree guards run before multiplication or
power expansion. If fraction construction cannot fit these bounds, the
expression retains the existing powered path and its limits. Divisor proofs
respect the CAD envelope and share the operation's timeout budget with the
subsequent comparison. A false or inconclusive divisor proof never permits
clearing, including when heuristic witness acceptance is enabled.
Mixed expressions can clear polynomial divisors while retaining their original
noninteger powers and the corresponding domain proofs.

Definedness is proved for the expression structure that reaches the checker.
SymPy can cancel factors while constructing an expression, so a pole removed
before validation cannot be recovered. When preserving such a pole matters,
construct the relevant `Mul`, `Add`, and `Pow` nodes with `evaluate=False`
before passing the expression to the checker. The implicit APIs read strings
and symbolic JSON without evaluating variable-dependent arithmetic, so an
intact serialized `1/(1/x)` still requires `x != 0`. Use
`symbolic_decimals.parse(..., simplify_expression=False)` when earlier decimal
parsing must also preserve this structure.

Exact constant arithmetic is folded before polynomial validation, so constant
radicals such as `sqrt(4)` do not need auxiliary variables. Large constants may
cancel (for example, `y-x+2^70-2^70` or `y-10^20*x/10^20`); the resulting
polynomial must still satisfy the 64-bit coefficient limit. Constant arithmetic
has a 12,800-bit working size, checked before raising constants to large powers.
Exact rational roots are extracted with integer arithmetic; a root of degree
`q` permits at most `64*q` bits in its base's numerator and denominator. These
guards also apply to witness coordinates. Exact constant powers such as
`9^(5/2)` fold to their rational values before polynomial degree validation.
Exact rational witness coordinates are normalized as well: `"1/2"` and
`"2/4"` identify the same point for witness-count requirements.

Decimals are not silently rationalized. If a question permits decimal input,
run `symbolic_decimals.parse` first and then validate the resulting exact
expression. Call `validate_implicit` from `parse(data)` when
the question admits powered expressions. Pass the same region used for grading
so the helper can prove that every submitted power is defined:

```python
import sympy as sp

from plutil import SympyQuestion, equivalence, symbolic_decimals


def generate(data):
    x, y = sp.symbols("x y")
    answer = SympyQuestion(data, "curve", variables=(x, y))
    answer.correct_answer = x - y**2


def parse(data):
    x, y = sp.symbols("x y")
    answer = SympyQuestion(data, "curve", variables=(x, y))
    symbolic_decimals.parse(answer)
    equivalence.validate_implicit(answer, condition=x >= 0)


def grade(data):
    x, y = sp.symbols("x y")
    answer = SympyQuestion(data, "curve", variables=(x, y))
    result = equivalence.grade_implicit(
        answer,
        condition=x >= 0,
    )

    if result is not None:
        data["params"]["grading_method"] = result.method
```

`grade_implicit` reads the correct answer, parsed submission,
variables, answer name, and weight from the same lens. It sets full or no credit
from `result.accepted` and returns the unchanged `ImplicitEquivalenceResult` so
the question can record diagnostics such as the method, timeout, reason, or
counterexample. It returns `None` without grading when parsing already produced
a format error or there is no parsed expression submission. A non-expression
correct answer is an authoring error and raises `TypeError`.

Parse and grade are independent executions: the parse helper stores only the
ordinary parsed answer or format error, and grading repeats the powered-domain
or divisor proof using the supplied region. Successful validation preserves the
submitted expression's stored representation. No proof state is stored in
`data` or assumed to survive between phases. The lower-level `check_implicit` also
accepts a lens as its candidate when callers need a read-only check without
score mutation.

Use `validate_implicit_polynomial` instead when the question intentionally
requires a strict polynomial answer; that API continues to reject rational
powers.

The checker enforces the residual limits again. The parse helper is still
important because it gives students an actionable format error and prevents a
known-unsupported answer from reaching grading. If its powered-domain proof
times out or the CAD backend fails, however, it leaves the parsed answer intact:
the grading check then retries the proof and safely returns an inconclusive
verdict if the failure recurs. An infrastructure failure is not reported as a
student format error. For a powered submission, if the authored condition or
domains alone exceed the CAD envelope, the helper raises `ValueError` without
modifying the submission.

## How decisions are made

The default `strategy="auto"` is tiered:

1. For polynomial residuals, normalize square-free factors. This exactly proves common cases
   such as scalar multiples and repeated factors. Guarded rational residuals
   enter this tier after the exact divisor proof described above.
2. Compare exact roots on randomly sampled univariate slices. A mismatch is an
   exact counterexample; in one variable, a complete root comparison is an
   exact decision. Pass `seed` for reproducible slice selection.
3. Run a vendored pure-Python CAD implementation inside a one-second signal
   timeout and the complexity envelope above. Powered residuals skip the first
   two polynomial-only tiers, are converted to exact polynomial constraints,
   and use CAD for both definedness and equivalence.

Accordingly, `strategy="canonical"` never settles a powered residual, even when
the two residual expressions are structurally identical: structural equality
does not prove that the expression is defined throughout the region. Such a
request returns `verdict="inconclusive"` with
`reason="powered-expression-requires-cad"`.
This strategy also skips guarded denominator clearing, which requires a CAD
domain proof. The `auto`, `cad`, and `witness` strategies permit that proof;
after successful clearing they follow their ordinary polynomial contracts.

A CAD timeout, unsupported CAD region, or backend failure returns
`verdict="inconclusive"` and `accepted=False`. This is the safe default for
grading.

Authors may explicitly choose `on_inconclusive="witness"`. If at least three
distinct zero-set points agreed during authored and automatic slice checks, an
otherwise inconclusive answer may be accepted with `exact=False`. This mode is
fast and useful when false rejection is more costly than the possibility of a
false acceptance, but it is evidence rather than a symbolic proof.

```python
result = equivalence.check_implicit(
    reference,
    submitted,
    variables=(x, y),
    on_inconclusive="witness",
)

if result.accepted:
    # Apply the question's grading policy here.
    ...
```

## Regions and authored witnesses

Use `condition` for a Boolean combination of polynomial relations and
`domains` for real intervals. Both constrain the set on which equality and
inequality semantics are compared:

```python
result = equivalence.check_implicit(
    x,
    x * y,
    variables=(x, y),
    condition=sp.Ne(y, 0),
    domains={x: sp.Interval(-2, 2)},
)
```

Here the extra component `y = 0` is outside the region, so the equations are
equivalent there.

`ImplicitWitnesses` adds exact, author-selected points. An `eq` point must make
the reference residual zero; a `neq` point must make it nonzero. The checker
validates those labels against the reference, then checks the submitted
residual. A mislabeled or out-of-region author witness raises `ValueError`
instead of silently changing grading.

```python
from plutil import ImplicitWitnesses

witnesses = ImplicitWitnesses(
    eq={x: 0, y: 0},
    neq={x: 1, y: 0},
)
```

`ImplicitWitnesses` is keyword-only. Both `eq` and `neq` accept either one
point mapping, as above, or a sequence of point mappings.

To sample a coordinate, use any domain supported by `rand.sp.in_domain` in
place of its exact value. This is useful when fixed coordinates already force
a point onto or off the reference zero set. The checker draws one value for
each domain coordinate, converts it to an exact SymPy value, and then performs
the same region and label validation as it does for a fully authored point:

```python
witnesses = ImplicitWitnesses(
    eq={x: 0, y: sp.Interval(-5, 5)},
)
```

By default, sampling inherits the surrounding `plutil.rand` state, including
the seed established by PrairieLearn. Pass
`equivalence.check_implicit(seed=...)` to use an isolated, reproducible stream.
Repeat a witness template in `eq` or `neq` to draw more than one point.

Witnesses are particularly useful for isolated points and components that a
small sampled family of slices might miss.

## Reading the result

`ImplicitEquivalenceResult` contains:

- `verdict`: `"equivalent"`, `"different"`, or `"inconclusive"`;
- `accepted`: the Boolean grading outcome after applying the fallback policy;
- `exact`: whether the verdict is a proof rather than heuristic evidence;
- `method`: `"canonical"`, `"witness"`, or `"cad"`;
- `timed_out`: whether CAD reached its deadline;
- `counterexample`: an exact point when the witness tier found one; and
- `reason`: a stable diagnostic string.

`bool(result)` is the same as `result.accepted`. Prefer inspecting `exact`,
`timed_out`, and `reason` when collecting grading diagnostics.

