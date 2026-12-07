import os
from typing import Callable, Dict, Tuple, Type
from urllib.parse import parse_qsl, urlencode

from .base import LLMBackend

_REGISTRY: Dict[str, Callable[[str, str, dict], LLMBackend]] = {}
DEFAULT_SPEC = "http"
ROLES = ("director", "coder", "verifier")


def register_backend(scheme: str):
    """Class decorator: ``@register_backend("myapi")`` → spec "myapi:rest?k=v" builds
    ``cls.from_spec(rest, spec)`` and then sets ``backend.options = {k: v}``."""

    def deco(cls: Type[LLMBackend]):
        cls.scheme = scheme
        _REGISTRY[scheme] = lambda rest, spec, opts: cls.from_spec(rest, spec).configure(opts)
        return cls

    return deco


def _load_builtins() -> None:
    # import for registration side effects; optional deps are imported lazily inside each backend
    from . import codebuddy, copilot, http_backend  # noqa: F401


def parse_spec(spec: str) -> Tuple[str, str, dict]:
    head, _, query = spec.partition("?")
    scheme, _, rest = head.partition(":")
    return scheme, rest, dict(parse_qsl(query))


def create_backend(spec: str) -> LLMBackend:
    _load_builtins()
    scheme, rest, opts = parse_spec(spec)
    if scheme not in _REGISTRY:
        raise ValueError(f"unknown LLM backend {scheme!r} in {spec!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[scheme](rest, spec, opts)


def with_options(spec: str, **opts) -> str:
    """spec with these query options set (others kept): with_options("codebuddy:m?effort=low", effort="medium")."""
    head, _, query = spec.partition("?")
    q = dict(parse_qsl(query))
    q.update({k: str(v) for k, v in opts.items()})
    return head + ("?" + "&".join(f"{k}={v}" for k, v in q.items()) if q else "")


def spec_for(role: str) -> str:
    from ..config import file_config

    llm = file_config().get("llm", {})
    return (os.environ.get(f"PVG_LLM_{role.upper()}") or os.environ.get("PVG_LLM")
                     or llm.get(role) or llm.get("default") or DEFAULT_SPEC)


def backend_for(role: str) -> LLMBackend:
    return create_backend(spec_for(role))


def registered() -> list:
    _load_builtins()
    return sorted(_REGISTRY)
