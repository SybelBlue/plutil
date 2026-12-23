# Calculus and stock feedback

Full API reference: {py:mod}`plutil.calculus`, {py:mod}`plutil.ode`,
{py:mod}`plutil.credit`, {py:mod}`plutil.feedback`.

## `plutil.calculus`

### `d(u, *, evaluate=True) -> Symbol | Expr | Vector`

Use `d` when the variable can be inferred. A bare symbol or variable name
constructs a differential symbol. For a scalar expression or vector, `d` uses
the sole free SymPy symbol across the input. Evaluated derivatives of constants
are zero, componentwise for vectors.

```python
from plutil import calculus
from sympy.abc import x

calculus.d(x)  # -> dx
calculus.d("x")  # -> dx
calculus.d(x**2)  # -> 2*x
calculus.d((x, x**2))  # -> (1, 2*x)
calculus.d(3)  # -> 0
```

Use `evaluate=False` to keep an inferred derivative unevaluated. Use
`calculus.derivative(f, d=x)` to choose a variable explicitly, including when
the input has several free symbols or when you need an unevaluated derivative
of a constant.

### `derivative(f, *, d) -> Expr | Vector`

Symbolic derivative of `f` with respect to `d`.

```python
from plutil import calculus
from sympy.abc import x

calculus.derivative(x**3 + 2 * x, d=x)  # -> 3*x**2 + 2
```

Pass a sequence to `d` to differentiate repeatedly, in order. Repeating a
variable gives a higher derivative; mixing variables gives a mixed partial.

```python
from sympy.abc import y

calculus.derivative(x**3, d=(x, x))  # -> 6*x
calculus.derivative(x**2 * y**3, d=(x, y))  # -> 6*x*y**2
```

Pass a {py:data}`plutil.vectors.VectorInput` to differentiate each component
and return a tuple of SymPy expressions. Native sequences, SymPy tuples, and
components serialized by PrairieLearn are supported. The same options apply
to every component, including repeated differentiation and `evaluate=False`.
The callable returned by `derivative_` also accepts vector inputs.

```python
calculus.derivative((x**3, x**2), d=x)  # -> (3*x**2, 2*x)
```

### `gradient(f, *, d=None, at=None, **point) -> Vector`

Return the tuple of first partial derivatives of a scalar expression. By
default, components follow the canonical order of the expression's free
symbols. Use `d` to choose variables and their order. Supply a coordinate
vector with `at=`, or bind variables by keyword. Keyword bindings can be
partial; `at` and keyword bindings cannot be combined.

```python
from sympy.abc import x, y

calculus.gradient(x**2 * y + y**2)  # -> (2*x*y, x**2 + 2*y)
calculus.gradient(x**2 * y + y**2, d=(y, x), at=(2, 3))  # -> (13, 12)
calculus.gradient(x**2 * y + y**2, x=2)  # -> (4*y, 2*y + 4)
```

### `differential(f, *, d, evaluate=True) -> Expr`

Compute the total differential of a scalar expression over the variables in
`d`. Each variable contributes one first partial derivative multiplied by its
differential symbol. Symbols outside `d` are held constant. `f` accepts a
SymPy expression, a native number, or a serialized PrairieLearn expression.

```python
from plutil import calculus
from sympy.abc import x, y

dx, dy = calculus.d(x), calculus.d(y)
calculus.differential(x**2 * y, d=x)  # -> 2*x*y*dx
assert calculus.differential(x**2 * y, d=(x, y)) == x * (2 * y * dx + x * dy)
```

Pass a name, a SymPy symbol, or a nonempty sequence of distinct variable names
or symbols. Pass the original SymPy symbol when it carries assumptions.
Generated names such as `dx` must be distinct from the variables in `d` and the
free symbols in `f`. By default, SymPy simplifies the entire sum after
evaluating the partial derivatives. This can factor expressions shared by
multiple terms. Set `evaluate=False` to keep the partial derivatives and their
sum unevaluated. The unevaluated sum stores its terms in `d` order. Call
`.doit()` to evaluate the expression.

### `parametric_derivative(f_t, *, t, d, simplify=True) -> Expr`

Differentiate the parametrized expression `f_t` along a coordinate parametrized
by `t`. As with `derivative`, pass a sequence to `d` to differentiate
repeatedly, in order.

```python
from plutil import calculus
from sympy.abc import t

# dy/dx for x(t) = t**2 and y(t) = t**3
calculus.parametric_derivative(t**3, t=t, d=t**2)  # -> 3*t/2

# d²y/dx² for the same curve
calculus.parametric_derivative(t**3, t=t, d=(t**2, t**2))  # -> 3/(4*t)
```

Each entry in `d` is the parametrized coordinate for that differentiation, so
the sequence may also contain different coordinates. The parameter `t` may be
a string or a SymPy symbol. The final result is simplified by default; pass
`simplify=False` to preserve the expression produced directly by the
derivative and quotient operations.

### `extrema(f=None, *, df=None, d, check_endpoints=True, **domains)`

Find local minima and maxima as a tuple of `(input, f(input))` pairs. Pass a
variable name or symbol as `d`. Use a keyword named for that variable to
restrict the search to a SymPy set. The default is `S.Reals`. Use
`check_endpoints=False` to search only the interior of the domain.

Pass `df` when you only have the derivative. The returned values come from a
SymPy antiderivative with no added constant. If you pass both arguments, the
function uses `f`.

```python
from plutil import calculus
from sympy import Interval
from sympy.abc import x

calculus.extrema(x**2, d=x, x=Interval(-2, 3))  # -> ((-2, 4), (0, 0), (3, 9))
calculus.extrema(x**2, d=x, x=Interval(-2, 3), check_endpoints=False)  # -> ((0, 0),)
calculus.extrema(df=2 * x, d=x, x=Interval(-2, 3))  # -> ((-2, 4), (0, 0), (3, 9))
```

SymPy must determine the real continuity domain and resolve the search to
finitely many candidates. For periodic functions with infinitely many extrema,
give a bounded interval.

### `tangent(f, **point) -> Expr`

Return the tangent line to `f` at a point. Bind the input variable the same
way as `functions.eval_at`. If you bind several variables, you get the tangent plane
(linearization).

```python
from plutil import calculus
from sympy.abc import x, y

calculus.tangent(x**2, x=1)  # -> 2*x - 1
calculus.tangent(x**2 + y**2, x=1, y=2)  # -> 2*x + 4*y - 5
```

Unbound symbols are treated as constants. The result is simplified unless you
pass `simplify=False`. `ValueError` is raised when `f` or a derivative is not
finite at the point.

### `tangent(*, f=None, df=None, d, at, y0_name="y") -> Expr`

Passing `d` switches to the through-a-point form: the line with slope `f'(x0)`
through `at=(x0, y0)`. Here `y0` does not have to equal `f(x0)`. Pass the
derivative as `df` instead of `f` when only derivative data is known.

```python
calculus.tangent(f=x**2, d=x, at=(2, 4))  # -> 4*x - 4
calculus.tangent(df=3 * x**2, d=x, at=(2, 7))  # -> 12*x - 17
```

Use `y0_name` when the dependent variable has another name, such as
`y0_name="v"` for a point expressed with coordinates `(u, v)`.

### `tangent(*, x_t, y_t, out_x="x", **point) -> Expr`

Passing `x_t` and `y_t` switches to the parametric form: the tangent to the curve
`(x_t, y_t)` at a parameter value, as a function of `out_x`. Bind exactly the
parameter. Unlike `arc_length`, `x_t` is required.

```python
from sympy import cos, pi, sin
from sympy.abc import t

calculus.tangent(x_t=t**2, y_t=t**3, t=1)  # -> 3*x/2 - 1/2
calculus.tangent(x_t=cos(t), y_t=sin(t), t=pi / 4)  # -> -x + sqrt(2)
```

Use `out_x` to give the result's variable another name. `ZeroDivisionError` is
raised when `dx/dt` is zero at the point, because the tangent is vertical.

The names `df`, `d`, `at`, `y0_name`, `x_t`, `y_t`, `out_x` and `simplify` are
reserved, so they cannot be used as variable bindings. Mixing forms raises
`TypeError`.

`tangent_line_of` is a deprecated alias for this form.

### `secant(f, **endpoints) -> Expr`

Return the line through `(a, f(a))` and `(b, f(b))`. Bind a single variable to
the pair of endpoints.

```python
from plutil import calculus

calculus.secant(x**2, x=(1, 3))  # -> 4*x - 3
```

`ValueError` is raised when the endpoints coincide or `f` is not finite at
either one.

### `secant(*, x_t, y_t, out_x="x", **endpoints) -> Expr`

Passing `x_t` and `y_t` switches to the parametric form: the line through the
curve's points at two parameter values, as a function of `out_x`. Bind the
parameter to the pair of values. Both `x_t` and `y_t` are required.

```python
from sympy import cos, pi, sin
from sympy.abc import t

calculus.secant(x_t=t**2, y_t=t**3, t=(1, 2))  # -> 7*x/3 - 4/3
calculus.secant(x_t=cos(t), y_t=sin(t), t=(0, pi / 2))  # -> 1 - x
```

`ZeroDivisionError` is raised when `x_t` takes the same value at both ends,
because the secant is vertical. The names `x_t`, `y_t`, `out_x` and `simplify`
are reserved, so they cannot be used as variable bindings.

### `tangent_(...)` and `secant_(...)`

The trailing-underscore forms take every argument except the function itself
and return a reusable transformation, for example for use in partial-credit
rules. `tangent_` supports the binding and through-a-point forms. Neither
supports the parametric form; passing `x_t`, `y_t` or `out_x` to either raises
`TypeError`.

```python
from plutil import calculus
from sympy import sin

calculus.tangent_(x=0)(sin(x))  # -> x
calculus.tangent_(d=x, at=(2, 4))(x**2)  # -> 4*x - 4
calculus.secant_(x=(0, 2))(x**3)  # -> 4*x
```

### `integrate(f, *, d, C="C", bounds=None, known_antideriv_point=None) -> Expr | Vector`

Integrate `f` with respect to `d`.

| Mode                             | Behavior                                           |
| -------------------------------- | -------------------------------------------------- |
| Default                          | Indefinite integral + `+ C` (set `C=None` to omit) |
| `bounds=(lower, upper)`          | Definite integral                                  |
| `known_antideriv_point=(x0, y0)` | Antiderivative shifted to pass through `(x0, y0)`  |

```python
from plutil import calculus, functions
from sympy.abc import t, x

calculus.integrate(x, d=x)  # -> C + x**2/2

calculus.integrate(x, d=x, bounds=(0, 1))  # -> 1/2

calculus.integrate(2 * x, d=x, known_antideriv_point=(0, 5))  # -> x**2 + 5

# Chain integrals in generate()
v = calculus.integrate(4 - t / 2 + t**2 / 10, d=t, known_antideriv_point=(0, 0))
s = calculus.integrate(v, d=t, known_antideriv_point=(0, 0))
distance = functions.eval_at(s, t=8) - functions.eval_at(s, t=0)  # -> 1792/15
```

Vector inputs are integrated componentwise and return a tuple of SymPy
expressions. For an indefinite integral of an n-component vector, `C` is a
template for independent constants: the default produces `C_1` through `C_n`,
and `C="K"` produces `K_1` through `K_n`. Passing a SymPy symbol also preserves
its assumptions in each constant. Set `C=None` or `C=False` to omit constants.
Bounds and `evaluate=False` apply to every component and omit constants. To
set a known antiderivative point, supply a vector value with the same dimension
as the input; this also omits constants. The callable returned by `integrate_`
supports these options and vector inputs.

```python
calculus.integrate((x, 2 * x), d=x)  # -> (C_1 + x**2/2, C_2 + x**2)
calculus.integrate((x, 2 * x), d=x, C="K")  # -> (K_1 + x**2/2, K_2 + x**2)
calculus.integrate((x, 2 * x), d=x, C=None)  # -> (x**2/2, x**2)
calculus.integrate((x, 2 * x), d=x, bounds=(0, 1))  # -> (1/2, 1)
calculus.integrate(
    (2 * x, 3 * x**2), d=x, known_antideriv_point=(1, (4, 5))
)  # -> (x**2 + 3, x**3 + 4)
```

### `reimann_sum(f, *, d, bounds, n, method)`

{py:func}`~plutil.calculus.reimann_sum` approximates the definite integral of
`f` over `bounds=(lower, upper)` with `n` equal-width rectangles. Choose
`method="left"`, `"right"`, or `"midpoint"` to set the sample point in each
subinterval. Pass an expression in `d` or a dictionary mapping the selected
sample points to function values.

```python
from plutil import calculus
from sympy.abc import x

calculus.reimann_sum(x**2, d=x, bounds=(0, 1), n=2, method="left")  # -> 0.125
```

`approximate_area` is a deprecated alias for `reimann_sum` and warns when called.

### `mvt(f, *, d, bounds)`

{py:func}`~plutil.calculus.mvt` applies the integral mean value theorem. It
returns `(solutions, average)` for `f` over `bounds=(lower, upper)`. The
solutions are the inputs strictly between the bounds where `f` equals its
average value.

```python
from plutil import calculus
from sympy.abc import x

calculus.mvt(x**2, d=x, bounds=(-1, 2))  # -> ((1,), 1)
```

`mean_value_theorem` is a deprecated alias for `mvt` and warns when called.

### `credit.award_missing_constant(lens, C="C", partial_score=0.8, feedback=None) -> bool`

Grant partial credit when the student’s antiderivative is correct up to a missing
`+ C`. Uses the lens-based `award_partial_credit` API.

```python
from plutil import SympyQuestion, credit


def grade(data):
    lens = SympyQuestion(data, "answer1", variables="x")
    credit.award_missing_constant(lens)
```

Use `C="K"` if the question expects `+ K` instead of `+ C`. The default
feedback is `feedback.missing_constant(C)`, so it names the same constant; pass
`feedback=""` to award the score without feedback.

## Ordinary differential equations

Use `ode.derivative(y, x)` to write an unevaluated derivative in an ODE.
`ode.check_explicit` checks an explicit solution and `ode.check_implicit`
checks a family of the form `F(x, y) = C`. Both return an `OdeCheckResult` with
the verdict and timeout status. Use `ode.latex` to render derivative notation.

`calculus.implicit_derivative` constructs an implicit derivative with respect
to a named variable, for example `calculus.implicit_derivative(f, (x, y), d=t)`.

## `plutil.feedback`

Pass stock feedback text to any helper that accepts a `feedback` argument.

```python
from plutil import credit, feedback
```

### `feedback.missing_constant(C="C") -> str`

"Your answer is correct up to an additive constant. Include C for full
credit.", naming the given constant.

### `feedback.derived_answer(*sources) -> str`

Explains that the correct answer was computed from the student's other answers.
`sources` are student-facing names for those parts; without them, the text
refers to "the other answers in this question".

```python
feedback.derived_answer()
# -> "The correct answer was computed based on the other answers in this question."
feedback.derived_answer("(a)", "(b)")
# -> "The correct answer was computed based on your answers to (a) and (b)."

credit.award(lens, ..., feedback=feedback.derived_answer("(a)"))
```

### `feedback.set_if_trivial(lens, value, ...) -> bool`

Apply the same `constant_in`, `min_terms`, and `simplify` checks as
`plutil.is_trivial`. If the value matches, the helper sets feedback on the lens
and returns `True`. It defaults to `feedback.UNUSED_ANSWER`. Pass
`feedback=None` to check without writing feedback.
