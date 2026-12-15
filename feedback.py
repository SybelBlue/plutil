"""Stock feedback text and helpers for setting answer feedback.

Import as a module and pass the result anywhere ``feedback`` is accepted::

    from plutil import credit, feedback

    credit.award(lens, ..., feedback=feedback.derived_answer("(a)"))
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from .common import ExprInput, OneOrMore, Variable
    from .lenses import BaseQuestion

UNUSED_ANSWER: Final = "Your answer was not used in the calculation of later values."
"""Feedback for a trivial answer that later parts did not build on."""

INTERVAL_CLUSIVITY: Final = (
    "Your interval has the correct boundary values, but check which "
    "finite endpoints are included."
)
"""Feedback for an interval with the wrong endpoint inclusion."""


def missing_constant(C: Variable = "C") -> str:
    """Feedback for an antiderivative that is correct except for its constant."""
    from .common import var_name  # common imports this module

    return (
        "Your answer is correct up to an additive constant. "
        f"Include {var_name(C)} for full credit."
    )


def derived_answer(*sources: str) -> str:
    """Feedback for a correct answer computed from the student's other answers.

    ``sources`` are student-facing names of the parts it was computed from,
    such as ``"(a)"`` or ``"the velocity"``. Without them, the feedback refers
    to "the other answers in this question".
    """
    return (
        f"The correct answer was computed based on {_your_answers_to(sources)}."
        if sources
        else "The correct answer was computed based on the other answers in this question."
    )


def _your_answers_to(sources: tuple[str, ...]) -> str:
    noun = "answer" if len(sources) == 1 else "answers"
    if len(sources) <= 2:
        listed = " and ".join(sources)
    else:
        listed = f"{', '.join(sources[:-1])}, and {sources[-1]}"
    return f"your {noun} to {listed}"


def set_if_trivial(
    lens: BaseQuestion[Any],
    value: ExprInput,
    *,
    constant_in: OneOrMore[Variable] | None = None,
    min_terms: int | None = None,
    simplify: bool = False,
    feedback: str | None = UNUSED_ANSWER,
) -> bool:
    """Set ``feedback`` on ``lens`` when :func:`plutil.common.is_trivial` matches ``value``.

    Takes the same arguments as :func:`plutil.common.is_trivial`, plus the lens to receive
    the feedback. ``feedback`` defaults to
    :data:`plutil.feedback.UNUSED_ANSWER`; pass ``None`` to leave the
    feedback unchanged.

    Returns:
        Whether ``value`` is trivial.
    """
    from .common import is_trivial

    trivial = is_trivial(
        value, constant_in=constant_in, min_terms=min_terms, simplify=simplify
    )
    if trivial and feedback is not None:
        lens.feedback = feedback
    return trivial
