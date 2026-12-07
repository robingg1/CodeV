"""Backend-neutral LLM interface used by the crew roles.

A role never talks to a provider directly. It calls one of two methods on an ``LLMBackend``:

  chat(system, prompt, images=None, schema=None, session=None, timeout=None) -> str | BaseModel
      one reply, no tools (Director storyboards, Verifier dailies review). ``images`` are
      local file paths. ``schema`` (pydantic model) → the reply is parsed and validated.

  run_agent(system, task, tools, session=None, max_steps=40, timeout=None[, images]) -> str
      tool-using loop until the model stops calling tools (Coder, Verifier spec writing).
      ``tools`` are ``Tool`` objects wrapping plain Python callables; a tool may return a
      ``ToolOutput(text, images)`` (e.g. the Coder's preview mosaic). ``images`` (optional
      keyword) are attached to the task message. The tools enforce their
      own scope (writable paths…), so a backend only has to expose exactly these tools and
      nothing else (no shell / file system tools of its own).

``timeout`` (seconds) overrides the spec's ``timeout`` option for this call — the workflow uses it to
keep every call inside the production's time budget. A run_agent that times out raises LLMError;
side effects of tools already executed (files written) remain.

``session`` is a mutable dict owned by the caller and persisted in the production state;
backends keep whatever they need to continue a conversation there (a resume id, recent
messages …), so multi-round revisions keep context across processes.

New backends: subclass LLMBackend, implement both methods, decorate with
``@register_backend("scheme")`` (see registry.py). Spec strings are ``scheme[:rest]``.
"""

from __future__ import annotations

from pathlib import Path

import inspect
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, Union, get_type_hints

from pydantic import BaseModel, ValidationError


class LLMError(RuntimeError):
    pass


class LLMRateLimited(LLMError):
    """A transient 429 / rate limit: worth waiting and retrying (the backend does, a few times)."""


class LLMQuotaError(LLMError):
    """The account's quota is used up (e.g. the daily token budget): no retry helps until it is refilled. The
    production pauses (status paused_quota) instead of rendering / reviewing half-written work."""


_QUOTA_RX = re.compile(r"额度|quota|insufficient[_ ]?(balance|credit)|billing|daily (token )?limit", re.I)
_RATE_RX = re.compile(r"\b429\b|rate[ _-]?limit|too many requests|overloaded|\b529\b|限流|请求过于频繁", re.I)


def llm_error(msg: str) -> LLMError:
    """The LLMError subclass for a backend error message: quota used up / transient rate limit / other."""
    if _RATE_RX.search(msg) or _QUOTA_RX.search(msg):
        return LLMQuotaError(msg) if _QUOTA_RX.search(msg) else LLMRateLimited(msg)
    return LLMError(msg)


# ----------------------------------------------------------------------------- tools

_PY2JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class ToolOutput:
    """A tool result with images (local paths), e.g. a rendered preview. Backends that can put images in a
    tool result do so (codebuddy: MCP image content); the others return the text and attach the images to
    the next user turn (``images_fallback_text`` names them so the model knows they are coming)."""
    text: str
    images: List[str]

    def __str__(self) -> str:
        return self.text


MAX_IMAGE_SIDE = 2048


def encode_image(path: str, max_side: int = MAX_IMAGE_SIDE):
    """(mime type, base64) of a local image; longer side shrunk to ``max_side`` (5504 px reference photos
    were sent raw before — ~2 MB each, and the provider downsamples anyway)."""
    import base64
    import io
    import mimetypes

    raw = Path(path).read_bytes()
    mt = mimetypes.guess_type(str(path))[0] or "image/png"
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(raw))
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            if mt == "image/png":
                im.save(buf, "PNG", optimize=True)
            else:
                im.convert("RGB").save(buf, "JPEG", quality=90)
                mt = "image/jpeg"
            raw = buf.getvalue()
    except Exception:  # noqa: BLE001 — not decodable by PIL: send as is
        pass
    return mt, base64.b64encode(raw).decode()


def images_fallback_text(out: "ToolOutput") -> str:
    return out.text + f"\n[{len(out.images)} image(s) attached to the next message: " + \
        ", ".join(Path(p).name for p in out.images) + "]"


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]          # JSON schema (type=object)
    fn: Callable[..., Any]

    def __call__(self, **kwargs) -> Union[str, ToolOutput]:
        try:
            out = self.fn(**kwargs)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:  # noqa: BLE001 — tool errors go back to the model
            # BaseException, not Exception: pytest's Skipped / Exit derive from it, and a tool that
            # raises one (a spec test skipping because the scene does not exist yet) must not kill
            # the whole run - the model has to see it as an error and carry on.
            return f"ERROR: {type(e).__name__}: {e}"
        if isinstance(out, (str, ToolOutput)):
            return out
        return json.dumps(out, ensure_ascii=False, default=str)

    def text(self, **kwargs) -> str:
        """Call and flatten to text (backends without image tool results)."""
        out = self(**kwargs)
        return images_fallback_text(out) if isinstance(out, ToolOutput) else out

    @classmethod
    def from_callable(cls, fn: Callable, name: Optional[str] = None) -> "Tool":
        """Build from a function's signature + Google-style docstring (``Args:`` section)."""
        doc = inspect.getdoc(fn) or ""
        summary, _, rest = doc.partition("\nArgs:")
        arg_docs = {}
        for line in rest.splitlines():
            m = re.match(r"\s*(\w+)\s*(?:\(.*?\))?:\s*(.*)", line)
            if m:
                arg_docs[m.group(1)] = m.group(2).strip()
        hints = get_type_hints(fn)
        props, required = {}, []
        for p in inspect.signature(fn).parameters.values():
            if p.name in ("self", "cls") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            t = hints.get(p.name, str)
            t = getattr(t, "__origin__", t)
            if t is Union:
                t = str
            props[p.name] = {"type": _PY2JSON.get(t, "string"), "description": arg_docs.get(p.name, "")}
            if p.default is inspect.Parameter.empty:
                required.append(p.name)
        return cls(name=name or fn.__name__, description=summary.strip(),
                   parameters={"type": "object", "properties": props, "required": required}, fn=fn)


def as_tools(items: Sequence[Union[Tool, Callable]]) -> List[Tool]:
    return [t if isinstance(t, Tool) else Tool.from_callable(t) for t in items]


# ----------------------------------------------------------------------------- structured output


def schema_instructions(schema: Type[BaseModel]) -> str:
    return ("\n\nRespond with ONLY a JSON object (no prose, no code fence) that validates against this "
            f"JSON schema:\n{json.dumps(schema.model_json_schema(), ensure_ascii=False)}")


def parse_structured(text: str, schema: Type[BaseModel]) -> BaseModel:
    """Parse the first JSON object in ``text`` into ``schema`` (tolerates code fences / prose)."""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    elif not s.startswith("{"):
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            s = s[i:j + 1]
    try:
        return schema.model_validate_json(s)
    except ValidationError as e:
        raise LLMError(f"reply does not match {schema.__name__}: {e}\n---\n{text[:2000]}") from e


# ----------------------------------------------------------------------------- backend


class LLMBackend:
    """Base class. ``spec`` is the string the backend was created from (for logs); ``options``
    are the parsed ``?k=v`` spec options; ``model_used`` is the model id the provider actually
    served on the last call (when it reports one)."""

    scheme: str = ""
    supports_images: bool = True

    def __init__(self, spec: str = ""):
        self.spec = spec
        self.options: dict = {}
        self.model_used: Optional[str] = None

    def configure(self, options: dict) -> "LLMBackend":
        self.options = dict(options)
        return self

    def opt(self, key: str, default=None, cast=None):
        v = self.options.get(key, default)
        return cast(v) if cast is not None and v is not None else v

    def chat(self, system: str, prompt: str, images: Optional[Sequence[str]] = None,
             schema: Optional[Type[BaseModel]] = None, session: Optional[dict] = None,
             timeout: Optional[float] = None) -> Union[str, BaseModel]:
        raise NotImplementedError

    def run_agent(self, system: str, task: str, tools: Sequence[Union[Tool, Callable]],
                  session: Optional[dict] = None, max_steps: int = 40, timeout: Optional[float] = None,
                  images: Optional[Sequence[str]] = None) -> str:
        """images: local paths attached to the task message (reference pictures). Callers pass the
        keyword only when there are images, so older backends without it keep working."""
        raise NotImplementedError

    # ------------------------------------------------------------------ transcripts (optional)
    def transcript(self, session_id: str) -> Optional["Path"]:
        """Local file with the provider's full transcript of a session (copied to logs/llm/), if any.
        Backends report the id of each call in ``session["session_id"]``."""
        return None

    def transcript_stats(self, path) -> dict:
        """Requests / tokens / span of a transcript file (for logs/llm/usage.json)."""
        return {}

    def _timeout(self, override: Optional[float], default: float) -> float:
        t = self.opt("timeout", default, float)
        return min(t, override) if override is not None else t

    # helper for chat implementations without native structured output
    def _chat_structured(self, call: Callable[[str], str], prompt: str, schema: Type[BaseModel]) -> BaseModel:
        """call(prompt) -> text. One self-contained retry with the validation error."""
        full = prompt + schema_instructions(schema)
        text = call(full)
        try:
            return parse_structured(text, schema)
        except LLMError as e:
            retry = (f"{full}\n\nA previous attempt returned invalid output:\n{text[:3000]}\n\n"
                     f"Problem: {str(e).splitlines()[0][:1500]}\nReturn ONLY the corrected JSON object.")
            return parse_structured(call(retry), schema)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.spec!r})"
