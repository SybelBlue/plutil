from importlib import import_module as _import_module
from types import ModuleType as _ModuleType
from typing import TYPE_CHECKING, Final
from warnings import deprecated as _deprecated

from . import choices, fabc, feedback, fmt, obfuscations, rand, vectors
from ._compat import _set_alias_target
from .assumptions import (
    AssumptionsTypedDict,
    check,
    is_finite_integer,
    is_finite_real_number,
)
from .choices import (
    Choice,
    ChoiceParams,
    ChoiceSet,
)
from .common import (
    ExprInput,
    ExprLike,
    NumberLike,
    PlValue,
    SetInput,
    SetLike,
    SympyInput,
    SympyValue,
    clamp,
    count_in_latex,
    dbg,
    eq,
    function_names,
    getrec,
    give_triviality_feedback,
    hypot,
    is_trivial,
    json_to_sympy,
    mbool,
    require_expr,
    setrec,
    sign,
    spint,
    to_expr,
    truncate_to_significant_digits,
)
from .credit import award as award_partial_credit
from .credit import award_interval_clusivity as _award_interval_clusivity
from .credit import rule
from .equivalence import (
    ImplicitEquivalenceResult,
    ImplicitWitnesses,
    check_implicit_equivalence,
    equivalent,
    grade_implicit_equivalence,
    validate_implicit_expression_input,
    validate_implicit_polynomial_input,
)
from .fmt import latex, lim_latex
from .functions import (
    domain,
    eval_at,
    eval_at_,
    evalf_at,
    evalf_at_,
    finite_at,
    rearrange_eqn,
)
from .lenses import (
    CheckboxQuestion,
    Data,
    MultipleChoiceOption,
    MultipleChoiceQuestion,
    NoPreferences,
    Question,
    SympyQuestion,
    set_group_rich_score,
)
from .sets import (
    grade_sympy_set,
    reject_non_sympy_set_input,
    reject_set_outside_domain,
)
from .symbolic_decimals import parse_symbolic_decimals
from .vectors import (
    Vector,
    VectorInput,
    VectorLike,
    are_orthogonal,
    are_parallel,
    basis,
    cross,
    curl,
    curvature,
    divergence,
    dot,
    hat,
    normal,
    vec,
)

if TYPE_CHECKING:
    from . import partial_credit as partial_credit
else:

    def __getattr__(name: str) -> _ModuleType:
        # The old module used to be loaded and attached during package import.
        if name == "partial_credit":
            return _import_module(".partial_credit", __name__)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@_deprecated("Use plutil.credit.award_interval_clusivity() instead.")
def award_interval_clusivity_credit(
    lens: SympyQuestion,
    *,
    partial_score: float = 0.5,
    feedback: str | None = feedback.INTERVAL_CLUSIVITY,
    preserve_higher: bool = True,
) -> bool:
    """Deprecated alias for :func:`plutil.credit.award_interval_clusivity`."""
    return _award_interval_clusivity(
        lens,
        partial_score=partial_score,
        feedback=feedback,
        preserve_higher=preserve_higher,
    )


_set_alias_target(award_interval_clusivity_credit, _award_interval_clusivity)


__all__: Final[tuple[str, ...]] = (
    "AssumptionsTypedDict",
    "CheckboxQuestion",
    "Choice",
    "ChoiceParams",
    "ChoiceSet",
    "Data",
    "ExprInput",
    "ExprLike",
    "ImplicitEquivalenceResult",
    "ImplicitWitnesses",
    "MultipleChoiceOption",
    "MultipleChoiceQuestion",
    "NoPreferences",
    "NumberLike",
    "PlValue",
    "Question",
    "SetInput",
    "SetLike",
    "SympyInput",
    "SympyQuestion",
    "SympyValue",
    "Vector",
    "VectorInput",
    "VectorLike",
    "are_orthogonal",
    "are_parallel",
    "award_interval_clusivity_credit",
    "award_partial_credit",
    "basis",
    "check",
    "check_implicit_equivalence",
    "choices",
    "clamp",
    "count_in_latex",
    "cross",
    "curl",
    "curvature",
    "dbg",
    "divergence",
    "domain",
    "dot",
    "eq",
    "equivalent",
    "eval_at",
    "eval_at_",
    "evalf_at",
    "evalf_at_",
    "fabc",
    "feedback",
    "finite_at",
    "fmt",
    "function_names",
    "getrec",
    "give_triviality_feedback",
    "grade_implicit_equivalence",
    "grade_sympy_set",
    "hat",
    "hypot",
    "is_finite_integer",
    "is_finite_real_number",
    "is_trivial",
    "json_to_sympy",
    "latex",
    "lim_latex",
    "mbool",
    "normal",
    "obfuscations",
    "parse_symbolic_decimals",
    "rand",
    "rearrange_eqn",
    "reject_non_sympy_set_input",
    "reject_set_outside_domain",
    "require_expr",
    "rule",
    "set_group_rich_score",
    "setrec",
    "sign",
    "spint",
    "to_expr",
    "truncate_to_significant_digits",
    "validate_implicit_expression_input",
    "validate_implicit_polynomial_input",
    "vec",
    "vectors",
)
