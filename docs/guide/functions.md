# Working with functions

Full API reference: {py:mod}`plutil.functions`.

Helpers for evaluating and transforming symbolic functions.

## `domain(f, *, d) -> Set`

Return the natural domain of an expression over real inputs while allowing its
values to be complex. This differs from SymPy's `continuous_domain`, which
applies real-valued constraints to roots and inverse functions. Poles are still
excluded, and unresolved singularities remain represented by `ConditionSet`
expressions in the returned set.

```python
from plutil import functions
from sympy import S, sqrt
from sympy.abc import x

functions.domain(sqrt(x), d=x)  # -> Reals
functions.domain(1 / sqrt(x), d=x)  # -> Reals ∖ {0}
functions.domain(1 / (x**2 + 1), d=x) == S.Reals  # -> True
```

## `eval_at(f, **bindings) -> Expr | Vector`

Substitute values into a SymPy expression and simplify. Pass a
{py:data}`plutil.vectors.VectorInput` to apply the same bindings to each
component and get a tuple of SymPy expressions. Use `simplify=False` to skip
simplification after substitution. Use `eval_at_` to fix the bindings in advance.

```python
from plutil import functions
from sympy.abc import t, x, y

functions.eval_at(x + y, x=2)  # -> y + 2
functions.eval_at(4 - t / 2 + t**2 / 10, t=8)  # -> 32/5
functions.eval_at((t, t**2), t=3)  # -> (3, 9)
functions.eval_at_(t=3)((t, t**2))  # -> (3, 9)
```

## `evalf_at(f, **bindings) -> float | tuple[float, ...]`

Substitute and numerically evaluate an expression or each component of a
vector. A vector returns a tuple of native floats. `evalf_at_` fixes the
bindings in advance. A non-expression result raises `TypeError`. A value
that cannot be converted to a native float raises `ValueError` with the
original conversion exception as the cause.

## `finite_at(f, **point) -> Expr | Vector`

Evaluate an expression or vector at the point. A vector returns a tuple of
SymPy expressions. If any value is NaN or infinite, `finite_at` raises
`ValueError`. The point is substituted before simplification, so removable
singularities are rejected too.

```python
from plutil import functions
from sympy.abc import x

functions.finite_at(x**2, x=3)  # -> 9
functions.finite_at(1 / x, x=0)  # ValueError: f is not finite at {x: 0}: zoo
functions.finite_at((x**2 - 1) / (x - 1), x=1)  # ValueError (0/0)
```

## `translate_through(f, *, y0_name="y", **bindings)` and `scale_through(f, *, y0_name="y", **bindings)`

Transform a function so it passes through a given point. `translate_through`
adds a vertical shift, while `scale_through` multiplies the function by a
constant. Bind all input coordinates; the output coordinate is the binding
named `y0_name` (default `y`).

For a vector-valued function, `translate_through` takes a nonempty vector
target of the same dimension. It shifts each component independently and
returns a tuple of expressions.

```python
from sympy import symbols

from plutil import functions

x, y = symbols("x y")
functions.translate_through(x**2, x=0, y=2)  # -> x**2 + 2
functions.translate_through((x, x**2), x=1, y=(3, 5))  # -> (x + 2, x**2 + 4)
functions.scale_through(x**2 + 1, x=0, y=3)  # -> 3*x**2 + 3

# Use another output name when y is an input variable.
functions.translate_through(x + y, y0_name="z", x=1, y=2, z=5)  # -> x + y + 2
```

## `translate_through_(*, y0_name="y", **bindings)` and `scale_through_(*, y0_name="y", **bindings)`

The trailing-underscore forms build reusable transformations with the point
bindings supplied in advance.

```python
from plutil import functions

shift = functions.translate_through_(x=0, y=2)
scale = functions.scale_through_(x=0, y=3)

shift(x**2)  # -> x**2 + 2
scale(x**2 + 1)  # -> 3*x**2 + 3
```

## `rearrange(equation, *, isolate=variable, [lhs_var]=...) -> Expr`

Solve an equation for one variable.
A single keyword argument defines an equation and infers the sole variable on its right-hand side.
Pass `isolate` when the right-hand side has multiple variables, when selecting a different variable, or when using a positional equation.

```python
from plutil import functions
from sympy import Eq, Symbol
from sympy.abc import s, t

functions.rearrange(x=t + 1)  # -> x - 1
functions.rearrange(x=s + t, isolate=t)  # -> x - s
functions.rearrange(Eq(Symbol("x"), t - 3), isolate=t)  # -> x + 3
```

Linear equations use SymPy's dedicated linear solver.
Other equations fall back to the general solver.
The function raises `ValueError` rather than choosing a branch when an equation has zero or multiple solutions.

## `names(value) -> frozenset[str]`

Return the unique names of functions applied in an expression. The inspection
is structural, so nested and undefined functions are included while powers
such as `sqrt(x)` are not treated as function applications.

```python
import sympy
from sympy.abc import x

from plutil import functions

functions.names(sympy.sin(sympy.exp(x)))  # -> frozenset({"sin", "exp"})
functions.names(1)  # -> frozenset()
```

This is useful for exact function-vocabulary checks in grading. See
{doc}`obfuscations` for a trigonometric rewrite example.
