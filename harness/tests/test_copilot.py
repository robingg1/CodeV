import json

import httpx
import pytest

from pvgharness.llm import LLMError, Tool, create_backend


def event(delta, finish=None):
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return "data: " + json.dumps({"choices": [choice]}) + "\n\n"


def test_streamed_tool_call(monkeypatch):
    monkeypatch.setenv("TENCENT_API_KEY", "fixture")
    requests = []

    def stream(method, url, *, json, headers, timeout):
        assert method == "POST" and url.endswith("/chat/completions")
        assert json["stream"] and headers["Authorization"] == "Bearer fixture"
        requests.append(json)
        if len(requests) == 1:
            first = {"index": 0, "id": "t0", "function": {"name": "add", "arguments": '{"n":'}}
            second = {"index": 0, "function": {"arguments": '4}'}}
            body = event({"tool_calls": [first]}) + event({"tool_calls": [second]}, "tool_calls")
        else:
            assert json["messages"][-1] == {"role": "tool", "tool_call_id": "t0", "content": "5"}
            body = event({"reasoning_content": "internal"}) + event({"content": "five"}, "stop")
        from contextlib import nullcontext
        return nullcontext(httpx.Response(200, text=body + "data: [DONE]\n\n"))

    monkeypatch.setattr(httpx, "stream", stream)
    tool = Tool("add", "Add one", {"type": "object", "properties": {"n": {"type": "integer"}}},
                lambda n: str(n + 1))
    backend = create_backend("copilot:fixture")
    assert backend.run_agent("system", "use add", [tool]) == "five"
    assert len(requests) == 2


def test_interrupted_stream(monkeypatch):
    from contextlib import nullcontext
    monkeypatch.setenv("TENCENT_API_KEY", "fixture")
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: nullcontext(
        httpx.Response(200, text=event({"content": "unfinished"}))))
    with pytest.raises(LLMError, match="incomplete"):
        create_backend("copilot:fixture").chat("system", "prompt")
