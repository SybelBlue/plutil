# Scoring and partial credit

Full API reference: {py:mod}`plutil.lenses`, {py:mod}`plutil.credit`,
{py:mod}`plutil.sets`.

## Set domain validation

`sets.reject_outside_domain(lens, domain, *, nested_set_checking=..., message=...)`
adds a format error when a submitted finite set or interval is not provably
inside the authored {py:class}`plutil.rand.sp.Domain`. Finite-set membership,
interval containment, and indeterminate symbolic checks are handled
conservatively. Blank answers, non-set answers, and unsupported non-finite sets
are left unchanged so this validator can be composed with other format checks.

Nested sets are rejected by default with `nested_set_checking="require-flat"`.
Use `"recurse"` to validate every leaf in nested finite sets and any nested
interval as a subset of the domain, or `"ignore"` to skip nested sets while
continuing to validate top-level non-set members. In recursive mode, another
kind of nested set that cannot be enumerated as finite is rejected.

The default message includes the authored domain: `"Every value in the set must
be in {domain}."`. The `{domain}` token in any custom message is replaced with
`str(domain)`. Pass `message=None` to record a blank format error, rejecting the
answer without displaying feedback.

```python
import sympy as sp

from plutil import SympyQuestion, sets


def parse(data):
    sets.reject_outside_domain(
        SympyQuestion(data, "critical-points", variables="x"),
        sp.Interval(-2, 2),
        message="Every critical point must be in {domain}.",
    )
```

## `Question.set_rich_score(score, *, weight=None, feedback=None, preserve_higher=False) -> bool`

Assign a score with optional weight and feedback. The default preserves the
historical behavior of replacing any stored score. Pass
`preserve_higher=True` to write only when no score exists or the proposed score
is strictly higher. That comparison reads the current `partial_scores` data,
including native grading that predates the lens. In this mode, an existing
weight is preserved unless `weight` is explicitly supplied; an equal or lower
score leaves the entire record unchanged. The return value reports whether the
score was written.

```python
from plutil import Question

lens = Question(data, "answer")
lens.set_rich_score(
    0.75,
    feedback="Your later work is consistent with this answer.",
    preserve_higher=True,
)
```

## `credit.set_group_score(lenses, score, *, feedback=None, preserve_higher=False) -> bool`

Assign one score and optional feedback to every component of a multi-element
mathematical answer. Pass already-constructed lenses so each component can use
the appropriate lens type. Existing element weights are preserved.

The return value is `True` when at least one component score is written. With
`preserve_higher=True`, each component is considered independently: equal or
higher existing scores remain untouched while lower or missing scores are
updated. An empty group returns `False`. Repeated lenses that refer to the same
answer name in the same question data are scored only once.

```python
from plutil import SympyQuestion, credit


def grade(data):
    vector = [
        SympyQuestion(data, "component-x", variables="x"),
        SympyQuestion(data, "component-y", variables="x"),
        SympyQuestion(data, "component-z", variables="x"),
    ]
    credit.set_group_score(
        vector,
        0.75,
        feedback="Your components are mutually consistent.",
        preserve_higher=True,
    )
```

## Guarded response readers and vector candidate credit

The readers in {py:mod}`plutil.defmt` read submitted answers through
already-constructed lenses. Scalar and numeric vector readers accept `Question`
or `SympyQuestion`; formula readers use `SympyQuestion`. They return `None` for
missing, format-invalid, malformed, or rejected values without changing scores.
`read_finite_real_scalar` accepts optional `positive` and `nonzero` guards;
`read_finite_real_vector` accepts an optional `nonzero` guard and allows the
all-zero vector by default. It returns a {py:data}`plutil.vectors.Vector` when
valid. `read_symbolic_formula` restricts free symbols to an `allowed_symbols`
collection and can require a nonconstant expression.

`credit.award_vector_candidate(lenses, candidate, score, *, feedback=None,
preserve_higher=True)` compares every submitted component with the corresponding
candidate using `plutil.eq`. It leaves native grading alone for a complete
canonical answer. A distinct complete match receives the requested score via
`set_group_score`, preserving each component's weight and, by default, any
equal or higher existing score. It returns whether a component score was
written. Comparisons are exact; callers supply any question-specific
restrictions or numeric normalization before invoking the helper.

For numeric follow-through, a later vector can be graded using a valid earlier
point. Zero is permitted for the point; require a nonzero vector only when the
question calls for one:

```python
from plutil import Question, credit, defmt


def grade(data):
    point = [Question(data, name) for name in ("point-x", "point-y")]
    displacement = [
        Question(data, name) for name in ("displacement-x", "displacement-y")
    ]
    submitted_point = defmt.read_finite_real_vector(point)
    if submitted_point is not None:
        candidate = (submitted_point[0] + 1, submitted_point[1] - 2)
        credit.award_vector_candidate(
            displacement,
            candidate,
            0.7,
            feedback="Your displacement follows from your point.",
        )
```

For symbolic follow-through, validate each earlier formula before constructing
the candidate:

```python
import sympy as sp

from plutil import SympyQuestion, credit, defmt


def grade(data):
    t = sp.Symbol("t", real=True)
    vx = defmt.read_symbolic_formula(
        SympyQuestion(data, "velocity-x", variables=t), allowed_symbols={t}
    )
    vy = defmt.read_symbolic_formula(
        SympyQuestion(data, "velocity-y", variables=t), allowed_symbols={t}
    )
    if vx is not None and vy is not None:
        position = [
            SympyQuestion(data, name, variables=t)
            for name in ("position-x", "position-y")
        ]
        candidate = (sp.integrate(vx, t), sp.integrate(vy, t))
        credit.award_vector_candidate(position, candidate, 0.75)
```

## `MultipleChoiceQuestion`

`MultipleChoiceQuestion` extends the standard `BaseQuestion[str]` lens for
PrairieLearn's prepared `pl-multiple-choice` representation; construct it as
`MultipleChoiceQuestion(data, "answers-name")`.

Its typed multiple-choice properties are:

- `answer_choices`: prepared option mappings in presentation order;
- `answer_keys`: the corresponding stable option keys;
- `correct_answer`: the canonical key, which can also be assigned to select an
  existing prepared option;
- `correct_choice`: the full prepared canonical option;
- `submitted_answer`: the submitted key, or `None` for a non-string value;
- `submitted_choice`: the submitted prepared option when the key is valid; and
- `get_choice(key)`: look up a prepared option by key.

```python
choice = MultipleChoiceQuestion(data, "convergence")
choice.answer_keys  # e.g. ("a", "b")
choice.correct_answer  # e.g. "a"
choice.submitted_choice  # the selected option mapping, if valid

# Select another already-prepared option as canonical.
choice.correct_answer = "b"
```

Because it extends `BaseQuestion`, the usual score, weight, feedback, format
error, and raw-submission APIs remain available.

### `award_credit_for(credit_for=None, *, score=1.0, feedback=None) -> bool`

Award follow-through credit when the submitted key for a prepared
`pl-multiple-choice` is valid and noncanonical. This works for any number of
options. The helper uses PrairieLearn's prepared option keys—not option order,
rendered HTML, displayed letter labels, or option count—and preserves the
native element weight and any equal or higher score. `score` defaults to full
credit (`1.0`) and can be set to a lower partial-credit value.

Use `credit_for` to restrict credit to a subset of the prepared options. It
accepts one option key, one `MultipleChoiceOption`, or a sequence mixing both.
Omitting it makes every valid noncanonical option eligible.

Question-local grading must first decide which noncanonical choices are
mathematically justified:

```python
from plutil import MultipleChoiceQuestion


def grade(data):
    # Derive this from the student's submitted work for the particular problem.
    follow_through_is_justified = check_student_reasoning(data)
    if follow_through_is_justified:
        choice = MultipleChoiceQuestion(data, "convergence")
        choice.award_credit_for(
            ("b", choice.answer_choices[2]),
            feedback="This choice is consistent with your submitted work.",
        )
```

Blank, absent, invalid, and canonical submissions return `False`. Malformed
prepared question data raises `TypeError` or `ValueError`, including duplicate
or invalid option keys and a missing or invalid canonical key. The method never
decides which noncanonical option is mathematically justified; that remains the
caller's responsibility.

### Tags and `CheckboxQuestion`

Options built with [`choices`](choices.md) can carry a semantic `tag`.
After PrairieLearn shuffles and re-keys them, `question[tag]` (or
`choice_for_tag(tag)`) returns the prepared option, `tag_of(key_or_option)` maps
back, and `submitted_tag()` names the selected option. Parametrize the lens with
the tag type, as in `MultipleChoiceQuestion[Outcome]` or `CheckboxQuestion[Outcome]`, so
the type checker rejects unknown tags. Unparametrized lenses accept any `str`. Lookup reads `params[f"{answers_name}_options"]` (override
with `options_param=`) and matches option text against the prepared HTML. An
unknown tag raises `KeyError`, and a tag PrairieLearn did not display raises
`LookupError`.

`CheckboxQuestion` is the `pl-checkbox` counterpart. It shares `answer_choices`, `get_choice`, and the tag lookups, and
adds `correct_choices`, `correct_answer` (a list of keys), `submitted_choices`,
and `submitted_tags()`.

## `credit.award(lens, *rules, ...) -> bool`

Grade a symbolic answer using a `SympyQuestion` lens and an ordered list of rules.
Fully correct answers receive a score of `1.0`; otherwise, the first matching
partial-credit rule wins.

**Rule conditions:**

| Condition          | Meaning                                                             |
| ------------------ | ------------------------------------------------------------------- |
| `submitted_is`     | Compare the submission with one or more expected values             |
| `change_correct`   | Transform the correct answer before comparing it                    |
| `change_submitted` | Transform the submitted answer before comparing it                  |
| `change_both`      | Apply the same transformation to both answers before comparing them |
| `satisfies`        | Check a predicate receiving the correct and submitted answers       |
| `if_`              | Enable an unconditional rule, or conditionally disable another rule |

Except for `change_correct` and `change_submitted`, which may be combined, pass
one condition to each `rule`. Conditions accept multiple values or functions;
the rule matches if any candidate matches. When both change conditions contain
multiple functions, every combination is tried.

Returns `True` if a score was written; `False` if grading was skipped or no
answer or rule matched.

```python
import plutil
from plutil import SympyQuestion, calculus, credit


def grade(data):
    credit.award(
        SympyQuestion(data, "f", variables="x"),
        credit.rule(
            0.8,
            satisfies=lambda correct, submitted: plutil.eq(
                calculus.derivative(correct, d="x"),
                calculus.derivative(submitted, d="x"),
            ),
        ),
        feedback="Derivative matches; check the original function.",
    )
```

Optional kwargs: `addl_correct_ans`, `feedback`, `include_display_ans` (default
`True`), `clobber_existing_score` (default `True`), and `preserve_higher`
(default `False`). You can also call the same API as
`lens.award_partial_credit(*rules, ...)`.

Use `preserve_higher=True` for custom grading that runs after native element
grading. A matching custom score is then written only if it improves the score
currently stored in `partial_scores`; otherwise the native score and feedback
remain intact. Follow-through feedback is therefore installed only when the
custom score wins:

```python
credit.award(
    SympyQuestion(data, "expression", variables="x"),
    credit.rule(0.7, submitted_is=follow_through_answer),
    feedback="Correctly follows from your earlier result.",
    preserve_higher=True,
)
```

`clobber_existing_score=False` retains its legacy behavior of skipping grading
after that lens instance has already assigned a score. `preserve_higher=True`
controls the eventual write and, unlike the lens-local flag, compares against
native scores that predate the lens. The defaults are unchanged for backwards
compatibility.

## `credit.award_interval_clusivity(lens, *, partial_score=0.5, feedback=<stock message>, preserve_higher=True) -> bool`

Award partial credit when the submitted and correct answers are intervals with
equivalent boundary values but different **clusivity**—whether each endpoint is
included (closed) or excluded (open). Incorrect bounds, non-interval answers,
and exact matches are left unchanged.

```python
import sympy as sp

from plutil import SympyQuestion, credit

x = sp.Symbol("x", real=True)


def generate(data):
    domain = SympyQuestion(data, "domain", variables=x)
    domain.correct_answer = sp.Interval.open(-abs(x), abs(x))


def grade(data):
    domain = SympyQuestion(data, "domain", variables=x)
    # A submitted interval of [-|x|, |x|] gains partial credit under this scheme.
    credit.award_interval_clusivity(domain)
```

Here the correct interval is $(-|x|, |x|)$, while the closed submission
$[-|x|, |x|]$ has the same symbolic boundary values but incorrect clusivity.

The default score is `0.5`, and the default feedback asks the student to check
which finite endpoints are included. Pass a custom `partial_score` or
`feedback`, or pass `feedback=None` to award credit without feedback.
By default, an equal or higher native or previously assigned score is preserved;
set `preserve_higher=False` to replace it.

## `credit.rule(score, *, ...) -> PartialCreditRule`

Create a rule for `credit.award`. Pass one condition:

| Kwarg              | Meaning                                                             |
| ------------------ | ------------------------------------------------------------------- |
| `submitted_is`     | Compare the submission with one or more expected values             |
| `change_correct`   | Transform the correct answer before comparing it                    |
| `change_submitted` | Transform the submitted answer before comparing it                  |
| `change_both`      | Apply the same transformation to both answers before comparing them |
| `satisfies`        | Check a predicate receiving the correct and submitted answers       |
| `if_`              | Enable an unconditional rule, or conditionally disable another rule |

`change_correct` and `change_submitted` are the exception to the one-condition rule:
they may be passed together to transform both sides of the comparison. Each
also accepts multiple functions; every combination is tried.

Use `change_both` when both answers need the same normalization. It also accepts
multiple functions and tries each one as a separate rule.

```python
from sympy import Symbol

from plutil import SympyQuestion, credit

x = Symbol("x")

credit.award(
    SympyQuestion(data, "f", variables=x),
    credit.rule(
        0.75,
        change_correct=lambda correct: correct.diff(x),
        change_submitted=lambda submitted: submitted.diff(x),
    ),
)
```
