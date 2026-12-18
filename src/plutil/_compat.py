"""Introspection support for legacy callable names."""

from collections.abc import Callable
from functools import update_wrapper


def _set_alias_target(
    alias: Callable[..., object], target: Callable[..., object]
) -> None:
    """Expose the target to introspection while keeping the alias's public name."""
    update_wrapper(
        alias, target, assigned=("__annotations__", "__type_params__"), updated=()
    )
