import prairielearn as pl
import pytest
import sympy as sp

import plutil.lenses as lenses_mod
from plutil.common import ParsableValue
from plutil.credit import award_vector_candidate
from plutil.lenses import Question, SympyQuestion
from plutil.tests.helpers import question_data


def _vector_lenses(
    submitted: tuple[object, ...],
    correct: tuple[object, ...],
    *,
    partial_scores: dict[str, pl.PartialScore] | None = None,
    format_errors: dict[str, str] | None = None,
) -> list[SympyQuestion]:
    names = tuple(f"component-{i}" for i in range(len(correct)))
    data = question_data(
        submitted_answers=dict(zip(names, submitted)),
        correct_answers=dict(zip(names, correct)),
        partial_scores=partial_scores,
        format_errors=format_errors,
    )
    return [SympyQuestion(data, name, variables="x") for name in names]


@pytest.mark.parametrize("score", [0.65, 1.0])
def test_awards_a_complete_numeric_candidate_with_component_weights(
    monkeypatch: pytest.MonkeyPatch, score: float
) -> None:
    calls: list[pl.QuestionData] = []
    monkeypatch.setattr(
        lenses_mod.pl, "set_weighted_score_data", lambda data: calls.append(data)
    )
    lenses = _vector_lenses(
        (4, 5),
        (1, 2),
        partial_scores={
            "component-0": {"score": 0.0, "weight": 2},
            "component-1": {"score": 0.0, "weight": 3},
        },
    )

    assert award_vector_candidate(lenses, (4, 5), score, feedback="Coherent")
    assert lenses[0].data["partial_scores"] == {
        "component-0": {"score": score, "weight": 2, "feedback": "Coherent"},
        "component-1": {"score": score, "weight": 3, "feedback": "Coherent"},
    }
    assert calls == [lenses[0].data, lenses[0].data]


def test_awards_symbolically_equivalent_components() -> None:
    x = sp.Symbol("x")
    lenses = _vector_lenses((x + 1, x + x), (x, x**2))

    assert award_vector_candidate(lenses, (1 + x, 2 * x), 0.75)
    assert lenses[0].data["partial_scores"] == {
        "component-0": {"score": 0.75},
        "component-1": {"score": 0.75},
    }


def test_awards_numeric_question_lenses() -> None:
    data = question_data(
        submitted_answers={"a": 4, "b": 5},
        correct_answers={"a": 1, "b": 2},
    )
    lenses = [Question(data, name) for name in ("a", "b")]

    assert award_vector_candidate(lenses, (4, 5), 0.7)
    assert data["partial_scores"] == {
        "a": {"score": 0.7},
        "b": {"score": 0.7},
    }


def test_canonical_vector_leaves_native_scores_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[pl.QuestionData] = []
    monkeypatch.setattr(
        lenses_mod.pl, "set_weighted_score_data", lambda data: calls.append(data)
    )
    original: dict[str, pl.PartialScore] = {
        "component-0": {"score": 1.0, "weight": 2, "feedback": "Native"},
        "component-1": {"score": 1.0, "weight": 3, "feedback": "Native"},
    }
    lenses = _vector_lenses((1, 2), (1, 2), partial_scores=original)

    assert not award_vector_candidate(lenses, (1, 2), 0.5)
    assert lenses[0].data["partial_scores"] == original
    assert calls == []


@pytest.mark.parametrize(
    ("submitted", "candidate", "format_errors"),
    [
        ((4, 9), (4, 5), None),
        ((4,), (4, 5), None),
        ((4, "("), (4, 5), None),
        ((4, sp.I), (4, sp.I), None),
        ((4, sp.oo), (4, sp.oo), None),
        ((4, 5), (4, 5), {"component-1": "Invalid"}),
    ],
)
def test_rejected_vector_does_not_change_any_score(
    monkeypatch: pytest.MonkeyPatch,
    submitted: tuple[object, ...],
    candidate: tuple[ParsableValue, ...],
    format_errors: dict[str, str] | None,
) -> None:
    calls: list[pl.QuestionData] = []
    monkeypatch.setattr(
        lenses_mod.pl, "set_weighted_score_data", lambda data: calls.append(data)
    )
    original: dict[str, pl.PartialScore] = {
        "component-0": {"score": 0.2, "weight": 2},
        "component-1": {"score": 0.3, "weight": 3},
    }
    lenses = _vector_lenses(
        submitted,
        (1, 2),
        partial_scores=original,
        format_errors=format_errors,
    )

    assert not award_vector_candidate(lenses, candidate, 0.7)
    assert lenses[0].data["partial_scores"] == original
    assert calls == []


def test_dimension_mismatch_and_empty_vector_do_not_score() -> None:
    lenses = _vector_lenses((4, 5), (1, 2))

    assert not award_vector_candidate(lenses, (4,), 0.7)
    assert not award_vector_candidate([], (), 0.7)
    assert lenses[0].data["partial_scores"] == {}


def test_preserves_higher_scores_component_by_component() -> None:
    lenses = _vector_lenses(
        (4, 5),
        (1, 2),
        partial_scores={
            "component-0": {"score": 0.9, "weight": 2, "feedback": "Native"},
            "component-1": {"score": 0.2, "weight": 3},
        },
    )

    assert award_vector_candidate(lenses, (4, 5), 0.6, feedback="Coherent")
    assert lenses[0].data["partial_scores"] == {
        "component-0": {"score": 0.9, "weight": 2, "feedback": "Native"},
        "component-1": {"score": 0.6, "weight": 3, "feedback": "Coherent"},
    }


def test_can_replace_higher_scores_when_requested() -> None:
    lenses = _vector_lenses(
        (4, 5),
        (1, 2),
        partial_scores={
            "component-0": {"score": 0.9, "weight": 2},
            "component-1": {"score": 0.8, "weight": 3},
        },
    )

    assert award_vector_candidate(lenses, (4, 5), 0.6, preserve_higher=False)
    assert lenses[0].data["partial_scores"] == {
        "component-0": {"score": 0.6, "weight": 2},
        "component-1": {"score": 0.6, "weight": 3},
    }


def test_returns_false_when_every_component_score_is_preserved() -> None:
    lenses = _vector_lenses(
        (4, 5),
        (1, 2),
        partial_scores={
            "component-0": {"score": 0.9, "weight": 2},
            "component-1": {"score": 0.6, "weight": 3},
        },
    )

    assert not award_vector_candidate(lenses, (4, 5), 0.6)
