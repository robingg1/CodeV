"""Plain-HTTP backend for the OpenAI chat-completions protocol (no vendor SDK).

  openai:<model>   https://api.openai.com/v1   key: PVG_API_KEY or OPENAI_API_KEY
  http:<model>     PVG_BASE_URL (required)     key: PVG_API_KEY (optional)

Spec options: effort (→ reasoning_effort), temperature, timeout (s).

Tool calling uses the standard ``tools`` / ``tool_calls`` fields; the loop runs here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Type, Union

from pydantic import BaseModel

from .base import LLMBackend, LLMError, Tool, ToolOutput, as_tools, encode_image, images_fallback_text, llm_error
from .history import remember, with_history
from .registry import register_backend


def _image_part(path: str) -> dict:
    mt, b64 = encode_image(path)
    return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b64}"}}


class OpenAICompatBackend(LLMBackend):
    def __init__(self, model: str, base_url: str, api_key: Optional[str], spec: str):
        super().__init__(spec)
        if not model:
            raise ValueError(f"{spec!r}: model id missing (e.g. openai:gpt-5.2 / http:qwen3-vl)")
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key

    def _post(self, messages: List[dict], tools: Optional[List[Tool]] = None, json_mode: bool = False,
              timeout: Optional[float] = None) -> dict:
        body = {"model": self.model, "messages": messages}
        if self.opt("temperature") is not None:
            body["temperature"] = self.opt("temperature", cast=float)
        if self.opt("effort"):
            body["reasoning_effort"] = self.opt("effort")
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                               "parameters": t.parameters}} for t in tools]
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return self._completion(body, timeout)

    def _completion(self, body: dict, timeout: Optional[float]) -> dict:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers,
                           timeout=max(timeout if timeout is not None else self.opt("timeout", 600.0, float), 5.0))
        except httpx.HTTPError as e:                    # connect / read timeout / protocol errors
            raise LLMError(f"HTTP {type(e).__name__} from {self.base_url}: {e}") from e
        if r.status_code >= 400:
            if "response_format" in body and r.status_code == 400:      # gateway without response_format support
                return self._completion({k: v for k, v in body.items() if k != "response_format"}, timeout)
            raise llm_error(f"HTTP {r.status_code} from {self.base_url}: {r.text[:1500]}")
        try:
            data = r.json()
            msg = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"malformed response from {self.base_url}: {r.text[:1500]}") from e
        self.model_used = data.get("model") or self.model
        return msg

    def chat(self, system: str, prompt: str, images: Optional[Sequence[str]] = None,
             schema: Optional[Type[BaseModel]] = None, session: Optional[dict] = None,
             timeout: Optional[float] = None) -> Union[str, BaseModel]:
        import time as _t

        end = _t.time() + self._timeout(timeout, 600.0)

        def call(p: str) -> str:
            user = [{"type": "text", "text": with_history(p, session)}] + [_image_part(i) for i in images or []]
            msg = self._post([{"role": "system", "content": system}, {"role": "user", "content": user}],
                             json_mode=schema is not None, timeout=end - _t.time())
            return msg.get("content") or ""

        out = call(prompt) if schema is None else self._chat_structured(call, prompt, schema)
        remember(session, prompt, out.model_dump_json() if isinstance(out, BaseModel) else out)
        return out

    def run_agent(self, system: str, task: str, tools, session: Optional[dict] = None, max_steps: int = 40,
                  timeout: Optional[float] = None, images: Optional[Sequence[str]] = None) -> str:
        import time as _t

        end = _t.time() + self._timeout(timeout, 1800.0)
        ts = {t.name: t for t in as_tools(tools)}
        first = with_history(task, session)
        user = [{"type": "text", "text": first}] + [_image_part(i) for i in images] if images else first
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(max_steps):
            if _t.time() > end:
                raise LLMError("run_agent time budget exhausted")
            msg = self._post(messages, list(ts.values()), timeout=end - _t.time())
            calls = msg.get("tool_calls") or []
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            if not calls:
                out = msg.get("content") or ""
                remember(session, task, out)
                return out
            pending: List[str] = []        # tool images: OpenAI tool messages are text-only → next user turn
            for c in calls:
                fn = c["function"]
                t = ts.get(fn["name"])
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError as e:
                    result = f"ERROR: invalid JSON arguments: {e}"
                else:
                    result = t(**args) if t else f"ERROR: unknown tool {fn['name']}"
                if isinstance(result, ToolOutput):
                    pending += result.images
                    result = images_fallback_text(result)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            if pending:
                messages.append({"role": "user", "content": [{"type": "text", "text": "Images returned by the tools:"}]
                                 + [_image_part(i) for i in pending]})
        messages.append({"role": "user", "content": "Step limit reached. Stop calling tools and summarise."})
        out = self._post(messages).get("content") or ""
        remember(session, task, out)
        return out


@register_backend("openai")
class OpenAIBackend(OpenAICompatBackend):
    @classmethod
    def from_spec(cls, rest: str, spec: str) -> "OpenAIBackend":
        key = os.environ.get("PVG_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return cls(rest, base, key, spec)


@register_backend("http")
class HTTPBackend(OpenAICompatBackend):
    @classmethod
    def from_spec(cls, rest: str, spec: str) -> "HTTPBackend":
        base = os.environ.get("PVG_BASE_URL")
        if not base:
            raise ValueError("http backend needs PVG_BASE_URL (OpenAI-compatible endpoint, e.g. http://host:8000/v1)")
        return cls(rest, base, os.environ.get("PVG_API_KEY"), spec)
