"""Environment adapters. Add one module per environment and register it here."""
from __future__ import annotations

from adapt.envs.base import EnvAdapter, Observation, TrialHandle

__all__ = ["EnvAdapter", "Observation", "TrialHandle", "make_adapter", "REGISTRY"]

#: name -> "module:attribute" of an `EnvAdapter` subclass. Lazy so the generic
#: package imports without any particular environment's dependencies.
REGISTRY: dict[str, str] = {
    "dabstep": "adapt.envs.dabstep:DabstepAdapter",
}


def make_adapter(name: str, **kwargs: object) -> EnvAdapter:
    import importlib

    try:
        target = REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown environment {name!r}; known: {sorted(REGISTRY)}") from None
    module_name, _, attr = target.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, attr)(**kwargs)  # type: ignore[no-any-return]
