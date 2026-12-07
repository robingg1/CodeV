"""Pluggable LLM backends for the crew. See base.py (interface) and registry.py (spec strings)."""

from .base import LLMBackend, LLMError, LLMQuotaError, LLMRateLimited, Tool, as_tools, llm_error, parse_structured
from .registry import backend_for, create_backend, register_backend, registered, spec_for

__all__ = ["LLMBackend", "LLMError", "LLMQuotaError", "LLMRateLimited", "Tool", "as_tools", "llm_error",
           "parse_structured", "backend_for", "create_backend", "register_backend", "registered", "spec_for"]
