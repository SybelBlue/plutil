"""Deprecated import path for the partial-credit helpers."""

from warnings import warn as _warn

from .common import OneOrMore, PlValue, SympyInput, eq
from .credit import (
    CompoundRule,
    CreditScheme,
    Literal,
    PartialCreditRule,
    Predicate,
    SympyCreditScheme,
    Transform,
    rule,
)
from .credit import (
    award as award_partial_credit,
)
from .credit import (
    award_interval_clusivity as award_interval_clusivity_credit,
)

__all__ = (
    "CompoundRule",
    "CreditScheme",
    "Literal",
    "OneOrMore",
    "PartialCreditRule",
    "PlValue",
    "Predicate",
    "SympyCreditScheme",
    "SympyInput",
    "Transform",
    "award_interval_clusivity_credit",
    "award_partial_credit",
    "eq",
    "rule",
)

_warn(
    "plutil.partial_credit is deprecated. Use plutil.credit instead, including "
    "credit.award() and credit.award_interval_clusivity().",
    DeprecationWarning,
    stacklevel=2,
)
