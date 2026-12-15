"""Support callable aliases while their old public names are deprecated."""

from collections.abc import Callable
from functools import wraps
from typing import cast
from warnings import warn


def deprecated_alias[F: Callable[..., object]](module: str, name: str, target: F) -> F:
    """Forward to a public function, preserving its signature and type."""
    replacement = f"{target.__module__}.{target.__name__}"

    @wraps(target)
    def alias(*args, **kwargs):
        warn(f"Use {replacement}() instead.", DeprecationWarning, stacklevel=2)
        return target(*args, **kwargs)

    alias.__module__ = module
    alias.__name__ = alias.__qualname__ = name
    alias.__doc__ = f"Deprecated alias for :func:`{replacement}`."
    return cast(F, alias)
