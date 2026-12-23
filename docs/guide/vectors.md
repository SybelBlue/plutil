# Vector and line geometry

Full API reference: {py:mod}`plutil.vectors`.

The vector helpers do not read or mutate PrairieLearn question data or
scores. Components accept expression values or serialized PrairieLearn
symbolic inputs, which are converted to SymPy expressions. Vector relationship
predicates use {py:func}`plutil.eq`. {py:data}`plutil.vectors.Vector` is the
normalized tuple of SymPy expressions returned by vector-producing helpers.
{py:data}`plutil.vectors.VectorLike` also accepts native sequences and SymPy
tuples, while {py:data}`plutil.vectors.VectorInput` additionally accepts
PrairieLearn symbolic JSON as individual components. This includes the JSON
list produced when a native vector is passed through {py:func}`plutil.fmt.json`.

## Vector constructors

Use `vec(iterable)` to build a vector from a finite iterable, such as a list,
SymPy tuple, or generator. With `n` supplied, `vec(iterable, n=n)` consumes
only the first `n` components, so it also works with a `rand.factory`.
`vec(first, *components)` accepts individual components, and `vec(value, n=n)`
repeats a scalar across `n` dimensions. Components can be parsed expressions
or serialized PrairieLearn symbolic inputs.

```python
from plutil import rand, vectors
from sympy.abc import k, x

vectors.vec(1, x, 3)  # -> (1, x, 3)
vectors.vec(k, n=4)  # -> (k, k, k, k)
vectors.vec([1, x, 3])  # -> (1, x, 3)
vectors.vec(rand.factory(rand.int, -5, 5), n=3)  # Three independent random draws
```

`zero(n)` and `one(n)` return the all-zero and all-ones vectors in `n`
dimensions. `basis(i, *, n)` returns one standard basis vector with a one at
zero-based index `i`; `basis(n=n)` returns all `n` standard basis vectors in
index order. Each vector is a native tuple of SymPy expressions, and a full
basis is a tuple of those vectors. `zero(n)` and `one(n)` are conveniences for
`vec(0, n=n)` and `vec(1, n=n)`.

```python
from plutil import vectors

vectors.zero(3)  # -> (0, 0, 0)
vectors.one(3)  # -> (1, 1, 1)
vectors.basis(0, n=3)  # -> (1, 0, 0)
vectors.basis(2, n=3)  # -> (0, 0, 1)
vectors.basis(n=2)  # -> ((1, 0), (0, 1))
```

Dimensions must be positive, and basis indices must satisfy `0 <= i < n`;
invalid values raise `ValueError`. Dimensions and basis indices must be
Python integers; booleans and non-integer types raise `TypeError`.
`vec` requires at least one positional argument. An iterable or the `n`
keyword requires exactly one positional argument. An empty iterable or an
iterable that runs out before supplying `n` components raises `ValueError`.

## Change of basis

`change_basis(coords, *, source=None, target=None)` converts coordinates
from one full basis to another. Give each basis as an ordered sequence of
vectors written in standard coordinates. An omitted basis means the standard
basis, and omitting both returns parsed `coords`. The result is a tuple of
SymPy expressions.

```python
from plutil import vectors

diagonal = ((1, 1), (1, -1))
vectors.change_basis((2, 3), source=diagonal)  # -> (5, -1)
vectors.change_basis((5, -1), target=diagonal)  # -> (2, 3)
```

Coordinates must be nonempty. In `n` dimensions, each supplied basis must
contain `n` vectors with `n` components each. A linearly dependent basis
raises `ValueError`. A basis with a symbolic determinant such as `x` is
accepted generically, so a result may contain `1/x` and is valid where that
basis is nonsingular.

## Componentwise operations

{py:func}`~plutil.vectors.zip` groups corresponding components from any number
of operands. It repeats scalars across the vector dimension, and all vectors
must be nonempty and have the same dimension. Pass `with_` to call a function
with each group of SymPy expressions in operand order. The return value is a
tuple of groups, or a tuple of callback results when `with_` is supplied.
Scalar-only operands form one group. Set `with_index=True` to prepend a
zero-based Python `int` to each group or pass it as the first argument to
`with_`.

`add`, `sub`, `mul`, and `div` use the same broadcasting rules and return a
tuple of SymPy expressions. Each takes one or more operands, and `sub` and
`div` apply them from left to right.

```python
from plutil import vectors

vectors.zip((1, 2), 3)  # -> ((1, 3), (2, 3))
vectors.zip(10, (1, 2), with_=lambda a, b: a - b)  # -> (9, 8)
vectors.zip((10, 20), 3, with_index=True)  # -> ((0, 10, 3), (1, 20, 3))
vectors.zip(
    (10, 20), 3, with_index=True, with_=lambda i, a, b: a - i * b
)  # -> (10, 17)
vectors.add(1, (2, 3), (4, 5))  # -> (7, 9)
vectors.mul((2, 3), 4)  # -> (8, 12)
vectors.div(12, (2, 3), 2)  # -> (3, 2)
```

## Vector relationships

`dot(left, right)` returns a SymPy expression for nonempty vectors of the same
dimension. `cross(left, right)` returns a three-component tuple and requires
two three-dimensional vectors. Invalid dimensions raise `ValueError`.

```python
from plutil import vectors
from sympy.abc import x

vectors.dot((1, x), (x, 2))  # -> 3*x
vectors.cross((1, x, 0), (0, 1, x))  # -> (x**2, -x, 1)
```

`is_zero(vector)` checks whether a nonempty vector has all-zero components.
`perp(vector)` constructs a perpendicular vector in two or more dimensions.
A zero vector returns a zero tuple of the same dimension. Empty vectors and
nonzero one-dimensional vectors raise `ValueError` for `perp`.

```python
vectors.is_zero((x - x, 0))  # -> True
vectors.perp((3, 4))  # -> (-4, 3)
vectors.perp((0, 0, 5))  # -> (-5, 0, 0)
vectors.perp((0, 0))  # -> (0, 0)
```

## Parallel and orthogonal predicates

`are_parallel(left, right, *vectors)` and
`are_orthogonal(left, right, *vectors)` check the relationship between every
pair of supplied vectors. `is_perp(left, right, *vectors)` is an alias for
`are_orthogonal`. Parallel vectors may point in the same or opposite direction
and may differ by any nonzero scaling.

These predicates require at least two vectors. They return `False` if any
vector is empty or zero, or if dimensions differ.

```python
from plutil import vectors
from sympy.abc import x

vectors.are_parallel((1, 2, 3), (-2, -4, -6), (3, 6, 9))  # -> True
vectors.are_orthogonal((x, 1), (1, -x))  # -> True
vectors.are_orthogonal((1, 0, 0), (0, 1, 0), (0, 0, 1))  # -> True
vectors.is_perp((3, 4), (-4, 3))  # -> True
vectors.are_parallel((0, 0), (1, 2))  # -> False
```

`orthogonalize(*vecs)` applies Gram–Schmidt in input order and returns a tuple
of nonzero, linearly independent vectors. The vectors are orthogonal under the
same bilinear dot product as `are_orthogonal`; their lengths are not normalized.
Zero and dependent inputs are omitted. No inputs return `()`. Empty vectors,
unequal dimensions, and nonzero vectors with zero self-dot product raise
`ValueError`.

```python
vectors.orthogonalize((1, 1), (2, 2), (0, 1))
# -> ((1, 1), (-1/2, 1/2))
```

`orthonormalize(*vecs)` applies `hat` to each vector from `orthogonalize`,
returning unit vectors with the same zero, dependence, and error behavior.

```python
vectors.orthonormalize((3, 0), (6, 0), (3, 4))
# -> ((1, 0), (0, 1))
```

## Vector fields in three dimensions

`curl(field)` returns a three-component tuple and `divergence(field)` returns a
SymPy expression. Both require exactly three field components, ordered by the
coordinate axes. The axes default to `(x, y, z)`; pass `variables=(u, v, w)`
to choose another ordered set of three distinct axes. Names are matched to
symbols in the field, including symbols with assumptions. Other symbols act
as constant parameters.

```python
from plutil import vectors
from sympy.abc import x, y, z

field = (x * y, y * z, z * x)
vectors.curl(field)  # -> (-y, -z, -x)
vectors.divergence(field)  # -> x + y + z
vectors.curl((-y, x, 0))  # -> (0, 0, 2)
```

Field components accept the same symbolic inputs as other vector helpers.
Wrong field dimensions, wrong or repeated coordinate names, and multiple
symbols sharing a coordinate name raise `ValueError`.

## Vector projections

{py:func}`~plutil.vectors.project` returns the component of `v` parallel to
`onto`. {py:func}`~plutil.vectors.reject` returns the perpendicular remainder.
{py:func}`~plutil.vectors.along` returns the signed scalar projection of `v`
along `onto` for real vectors. {py:func}`~plutil.vectors.away` returns the
length of the perpendicular remainder, which for real vectors is the
distance from `v` to the line spanned by `onto`.

```python
from plutil import vectors

vectors.project((4, 2), onto=(1, 1))  # -> (3, 3)
vectors.reject((4, 2), onto=(1, 1))  # -> (1, -1)
vectors.along((4, 2), onto=(-1, -1))  # -> -3*sqrt(2)
vectors.away((4, 2), onto=(1, 1))  # -> sqrt(2)
```

The helpers use the same dot product as {py:func}`~plutil.vectors.dot`.
Both vectors must be nonempty and have equal dimensions. A direction with
`dot(onto, onto) == 0` raises `ValueError`.

{py:func}`~plutil.vectors.projecthat` and {py:func}`~plutil.vectors.rejecthat`
apply {py:func}`~plutil.vectors.hat` to the parallel and perpendicular
components. For the corresponding scalars, see {py:func}`~plutil.vectors.along`
and {py:func}`~plutil.vectors.away`, respectively. A zero component returns a
zero vector.

```python
vectors.projecthat((4, 2), (1, 1))  # -> (sqrt(2)/2, sqrt(2)/2)
vectors.rejecthat((4, 2), (1, 1))  # -> (sqrt(2)/2, -sqrt(2)/2)
```

## Unit vectors

{py:func}`~plutil.vectors.norm` returns the symbolic norm of a nonempty vector.
The default `n=2` gives the Euclidean norm. Use a real order `n >= 1` or pass
`n=sp.oo` for the largest absolute component. Set `evaluate=False` to keep
the norm formula unevaluated. Call `.doit()` to evaluate it later.

```python
import sympy as sp

from plutil import vectors

vectors.norm((-3, 4))  # -> 5
vectors.norm((-3, 4), n=1)  # -> 7
vectors.norm((-3, 4), n=sp.oo)  # -> 4
vectors.norm((-3, 4), evaluate=False)  # -> sqrt(Abs(-3)**2 + Abs(4)**2)
```

{py:func}`~plutil.vectors.hat` divides a nonzero vector by its symbolic magnitude
to produce a unit vector in the same direction. Its components accept the same parsed and
serialized symbolic input forms as the other vector helpers. For convenience,
a zero vector is returned as a zero vector instead of producing undefined
components. An empty vector raises `ValueError`.

```python
from plutil import vectors

vectors.hat((3, 4))  # -> (3/5, 4/5)
vectors.hat((0, 0))  # -> (0, 0)
```

Use {py:func}`~plutil.vectors.hatnorm` to get both parts at once. It
returns the hat vector first and its Euclidean norm second. A zero vector
returns a zero direction and a zero norm.

```python
vectors.hatnorm((3, 4))  # -> ((3/5, 4/5), 5)
vectors.hatnorm((0, 0))  # -> ((0, 0), 0)
```

{py:func}`~plutil.vectors.perphat` applies {py:func}`~plutil.vectors.hat` to
the result of {py:func}`~plutil.vectors.perp` to produce a unit vector
perpendicular to the input. {py:func}`~plutil.vectors.crosshat` applies
{py:func}`~plutil.vectors.hat` to the result of {py:func}`~plutil.vectors.cross`
to produce a unit vector in the direction of the cross product. Both return
a zero vector when the result being normalized is zero.

```python
from plutil import vectors

vectors.perphat((3, 4))  # -> (-4/5, 3/5)
vectors.crosshat((2, 0, 0), (0, 3, 0))  # -> (0, 0, 1)
```

## Surface normals

`normal(surface, *, at=None)` returns the gradient normal to an implicit level
surface. Components follow SymPy's canonical ordering of the surface's free
symbols. Pass `at` as a coordinate vector in that same order to evaluate the
normal at a point.

```python
from plutil import vectors
from sympy.abc import x, y, z

sphere = x**2 + y**2 + z**2 - 9
vectors.normal(sphere)  # -> (2*x, 2*y, 2*z)
vectors.normal(sphere, at=(1, 2, 2))  # -> (2, 4, 4)
```

The surface and point may use the same parsed or serialized symbolic input
forms as the other vector helpers. A constant expression and a point of the
wrong dimension raise `ValueError`.

## Curvature vectors

`curvature(curve, *, parameter=None, at=None, **point)` or
`curvature(*, dr, parameter=None, at=None, **point)` returns the change in
unit tangent per unit arc length for a real parametric curve. Use `dr` when
its first derivative is already known. The function works in any positive
dimension and returns a tuple with one component per coordinate.
The parameter is inferred when the chosen input has exactly one free symbol.
Use `parameter` as a name or SymPy symbol when other symbols act as constants.
To evaluate at a parameter value, bind it by name (such as `t=0`) or pass
`parameter=t, at=0`.

```python
import sympy as sp
from plutil import vectors

t = sp.Symbol("t")
vectors.curvature((sp.cos(t), sp.sin(t)))
# -> (-cos(t), -sin(t))
vectors.curvature((sp.cos(t), sp.sin(t), t), t=0)
# -> (-1/2, 0, 0)
vectors.curvature(dr=(-sp.sin(t), sp.cos(t)), t=0)
# -> (-1, 0)
vectors.kappa((sp.cos(t), sp.sin(t), t), t=0)
# -> 1/2
```

`kappa` returns the Euclidean norm of the curvature vector and accepts the
same arguments as `curvature`. Pass either `curve` or `dr`, and make it
nonempty. Both functions raise `ValueError` when speed is zero, a derivative
is nonfinite at the requested parameter value, the input is empty, or the
parameter is ambiguous. Bind exactly one parameter when using the keyword
form; it cannot be combined with `parameter` or `at`. `simplify=False` skips
final simplification of the components and norm.

## Affine parametric lines

`same_parametric_line(left, right, *, parameter)` checks
whether two component-wise parametrizations describe the same line. Both must
have the same nonzero dimension, be affine in the supplied variable, and have
nonzero parallel direction vectors. Scaling, reversing, or shifting the
parameter does not change the represented line. The variable may be supplied
as a name or a SymPy symbol.

Affine structure is validated exactly. Direction and offset comparisons first
use {py:func}`plutil.eq`; by default, unresolved comparisons fall back to
{py:func}`plutil.equivalence.check_numeric`, sampling every remaining free
symbol over the reals. A `True` result from that fallback is a grading
heuristic. Pass `exact=True` to use symbolic comparison alone. This can return
`False` for equal lines when SymPy cannot establish an identity. It retains
the existing zero-direction rule: a symbolic direction is rejected only if
every component is provably zero, so a direction can vanish at special values
of its other symbols.

```python
import sympy as sp

from plutil import vectors

t = sp.Symbol("t")  # No real=True assumption is required.
target = (1 - 3 * t, -1 + 9 * t, 2 + 4 * t)
shifted_and_scaled = (-5 - 6 * t, 17 + 18 * t, 10 + 8 * t)

vectors.same_parametric_line(
    shifted_and_scaled,
    target,
    parameter=t,
    exact=True,
)  # -> True
```

The exact option can be passed through by a lens-based line grader without
changing how its component lenses handle scores.

Nonlinear components, zero directions, different dimensions, parallel lines at
different offsets, and nonparallel directions return `False`.

## Hyperplanes and intersections

{py:func}`~plutil.vectors.plane` constructs an `(n - 1)`-dimensional plane in
`n` coordinates. Supply a point and a normal, a point and `n - 1` independent
directions, `n` affinely independent points, or two lines whose affine span is
a hyperplane.

```python
from plutil import vectors
from sympy.abc import x, y, z

point = (1, 2, 3)
surface = vectors.plane(point, normal=(1, 0, 2))  # -> x + 2*z - 7
vectors.plane(point, directions=((0, 1, 0), (-2, 0, 1)))
vectors.plane(through=(point, (1, 3, 3), (-1, 2, 4)), variables=("u", "v", "w"))
vectors.plane(lines=((point, (0, 1, 0)), (point, (-2, 0, 1))))
vectors.plane((0, 0, 0, 2), normal=(0, 0, 0, 1))  # -> x4 - 2
```

The default output is an expression equal to zero on the plane. Choose
`form="equation"` for a SymPy equality or `form="normal"` for the normal
vector. `variables=` names the coordinate axes and accepts a name, symbol, or
sequence of either. The defaults are `(x,)`, `(x, y)`, `(x, y, z)`, then
`(x1, ..., xn)` for `n >= 4`.

{py:func}`~plutil.vectors.intersection` accepts lines and planes in matching
dimensions. Supply a line as `(point, direction)` or as an affine tuple. For
an affine tuple, name its variable in `parameters=(left, right)`, using `None`
for each plane or point-direction line. `plane(lines=...)` uses the same
convention. Supply a plane as an expression equal to zero or a SymPy equality.
For a pair of planes, provide `variables=` if the axes differ from `(x, y, z)`.
For a line and a plane, the default axes follow the dimension of the line.
Default axes match symbols by name, including symbols with assumptions. Pass
`variables=` explicitly to use a default axis name from another dimension as a
symbolic coefficient.

```python
from sympy.abc import s, t

line = (1 + 2 * (s + 1), 2, 3 + (s + 1))
root = vectors.intersection(line, z, parameters=(s, None), details=True)
root.geometry  # -> (-5, 2, 0)
root.parameters  # -> (-4, None)
trace = vectors.intersection(z, surface, parameter=t)  # -> (7, t, 0)
```

The default result is a tuple for a point or a parametrized intersection, the
left zero-level expression for coincident planes, or `None` for disjoint
operands. With `details=True`, the result also provides its `kind` (`"point"`,
`"line"`, `"flat"`, `"plane"`, or `"empty"`) and any unique input parameter
values. A `"flat"` has two or more free parameters. `parameter=` can name
them all or supply the first name and let the helper number the rest. Both
helpers accept `simplify=False` to skip final output simplification. They treat
floating-point components and coefficients as exact rationals using their
decimal representations. Results with symbolic coefficients describe the generic
case and may change at special values of the symbols.
