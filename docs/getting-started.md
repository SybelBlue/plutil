# Getting started

## Adding plutil to a course

The `release` branch of the [plutil repository](https://github.com/SybelBlue/plutil)
contains only the package: the contents of `src/plutil` sit at its root. Place
it at `serverFilesCourse/plutil` in your course so every question can import it.

To pin a version, use the matching `course-vMAJOR.MINOR.PATCH` tag instead of
the rolling branch. For example, use `course-v0.3.0` for the 0.3.0 course
snapshot. See {doc}`releasing` for how source and course tags are paired.

## Importing

Import the most specific public module for each helper and qualify calls with
that module's name.

```python
from sympy.abc import x

from plutil import calculus, fmt, rand

coefficient = rand.int(1, 5)
antiderivative = calculus.integrate(coefficient * x, d=x)
display = fmt.latex(antiderivative)
```

Import classes and types directly, along with `award_partial_credit` and `rule`.

```python
from plutil import ExprInput, SympyQuestion, award_partial_credit, rule
```

For shared helpers exported by the package, use `import plutil` and call them
as `plutil.eq(...)` or `plutil.getrec(...)`. Import from `plutil.common` only
when it is the sole available path for the helper you need.

## A first question

Wrap PrairieLearn's `data` in a lens for each `answers-name` in
`question.html`, choosing the lens for the kind of answer you want:

```html
<pl-number-input answers-name="number"></pl-number-input>
<pl-symbolic-input answers-name="expression" variables="x"></pl-symbolic-input>
```

```python
from plutil import Data, Question, SympyQuestion
from sympy.abc import x


def generate(data):
    Data(data).params["prompt"] = "Enter the meaning of life."
    Question(data, "number").correct_answer = 42
    SympyQuestion(data, "expression", variables="x").correct_answer = x**2 + 1
```

To go further, read {doc}`guide/grading`
for partial credit and {doc}`guide/rand` for randomized parameters.
