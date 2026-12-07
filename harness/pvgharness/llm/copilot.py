"""Tencent Copilot chat completions. The gateway requires streaming requests."""
import json
import os

import httpx

from .base import LLMError, llm_error
from .http_backend import OpenAICompatBackend
from .registry import register_backend


@register_backend("copilot")
class CopilotBackend(OpenAICompatBackend):
    @classmethod
    def from_spec(cls, rest, spec):
        key = os.environ.get("TENCENT_API_KEY")
        if not key:
            raise ValueError("Set TENCENT_API_KEY to use the Copilot API")
        return cls(rest, os.environ.get("TENCENT_BASE_URL", "https://copilot.tencent.com/v2"), key, spec)

    def _completion(self, body, timeout):
        # Structured chat already includes the JSON schema in the prompt.
        payload = {k: v for k, v in body.items() if k != "response_format"}
        headers = {"Accept": "text/event-stream", "Authorization": f"Bearer {self.api_key}"}
        content, calls = [], {}
        finished = False
        try:
            with httpx.stream("POST", self.base_url + "/chat/completions",
                              json={**payload, "stream": True}, headers=headers,
                              timeout=max(timeout or self.opt("timeout", 600, float), 1)) as response:
                if response.is_error:
                    raise llm_error(f"Copilot HTTP {response.status_code}: {response.read().decode(errors='replace')[:500]}")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        finished = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise llm_error(f"Copilot: {str(event['error'])[:500]}")
                    self.model_used = event.get("model") or self.model
                    for choice in event.get("choices", []):
                        if choice.get("index", 0) != 0:
                            continue
                        reason = choice.get("finish_reason")
                        if reason and reason not in ("tool_calls", "stop"):
                            raise LLMError(f"Copilot stopped with finish_reason={reason}")
                        finished |= bool(reason)
                        delta = choice.get("delta") or {}
                        content.append(delta.get("content") or "")
                        for part in delta.get("tool_calls") or []:
                            call = calls.setdefault(part["index"], {"id": "", "type": "function",
                                                                    "function": {"name": "", "arguments": ""}})
                            call["id"] += part.get("id") or ""
                            for key in ("name", "arguments"):
                                call["function"][key] += (part.get("function") or {}).get(key) or ""
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise LLMError(f"Invalid Copilot stream: {exc}") from exc
        message = {"role": "assistant", "content": "".join(content)}
        if not finished or not (message["content"] or calls):
            raise LLMError("Copilot returned an incomplete or empty stream")
        if calls:
            if any(not c["id"] or not c["function"]["name"] for c in calls.values()):
                raise LLMError("Copilot returned an incomplete tool call")
            message["tool_calls"] = [calls[index] for index in sorted(calls)]
        return message
