"""CodeBuddy Agent SDK backend (``codebuddy`` / ``codebuddy:<model>``).

Auth: whatever the local CodeBuddy CLI is logged in with (no key handling here).

Spec options: ``codebuddy:<model>?effort=low|medium|high|xhigh&thinking=off|adaptive|<tokens>&timeout=<s>``.
Hidden reasoning dominates latency on agentic edit loops (a 300-char edit can carry 20k+
thinking tokens), so the per-role thinking budget is the main speed knob — see pvg.toml.

Isolation: every built-in CodeBuddy tool is disallowed; the only tools the model sees are the
harness tools passed to ``run_agent``, served in-process as an SDK MCP server. Those tools
enforce their own scope, so the CLI's permission modes are not relied on. If a CLI update adds
a built-in tool that is not in the deny list, a warning is logged (see ``_check_init``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Type, Union

from pydantic import BaseModel

from .base import (LLMBackend, LLMError, LLMRateLimited, Tool, ToolOutput, as_tools, encode_image,
                   images_fallback_text, llm_error)
from .registry import register_backend

log = logging.getLogger("pvg.llm.codebuddy")

# Built-in tool names reported by the CLI (init message). Kept as a deny list because the
# SDK's ``tools=`` whitelist is not honoured by current CLI versions.
BUILTIN_TOOLS = [
    "Agent", "Read", "Write", "Edit", "MultiEdit", "Bash", "PowerShell", "Glob", "Grep", "LS",
    "EnterPlanMode", "ExitPlanMode", "TaskCreate", "TaskGet", "TaskUpdate", "TaskList", "WebFetch",
    "WebSearch", "TaskStop", "TaskOutput", "Skill", "AskUserQuestion", "AskUserForStructuredInput",
    "StructuredOutput", "ToolSearch", "DeferExecuteTool", "SendMessage", "SendUserMessage", "TeamCreate",
    "TeamDelete", "NotebookEdit", "NotebookRead", "LSP", "ImageGen", "LibraryUpload", "ImageEdit",
    "Artifact", "ArtifactControl", "VideoGen", "AudioTranscribe", "EnterWorktree", "LeaveWorktree",
    "CronCreate", "CronDelete", "CronList", "WeChatReply", "WeComReply", "PushNotification",
    "ReportFindings", "ComputerUse", "ListMcpResources", "ReadMcpResource", "WaitForMcpServers",
    "Workflow", "Monitor", "REPL", "A2AGetAgentCard", "A2ASendMessage", "A2AGetTask", "A2ACancelTask",
    "MessageColleague", "SpeakInChannel", "ChannelTasks", "CreateColleague", "CreateChannel",
    "ListColleagues", "TodoWrite", "KillShell", "BashOutput", "SlashCommand", "SkillManage",
]
MCP_SERVER = "pvg"
# CLI features that only add noise / context to a harness-driven session
CLI_ENV = {
    "CODEBUDDY_DISABLE_TASK_REMINDERS": "1",       # "task tools haven't been used" injections
    "CODEBUDDY_DISABLE_AUTO_MEMORY": "1",
    "CODEBUDDY_CODE_DISABLE_BACKGROUND_TASKS": "1",
}
# A call to a tool name that is not exposed ends the CLI run with a non-retryable error
# ("Tool X not found in agent cli." / 'Tool "X" does not exist in the current tool set.') —
# the CLI does not feed it back to the model. We do: resume the session with a tool error.
_TOOL_NOT_FOUND = re.compile(r'Tool "?([^"\s]+?)"? (?:not found in agent|does not exist in the current tool set)')
TOOL_NOT_FOUND_RETRIES = 2
RATE_LIMIT_WAITS_S = (60, 120, 240)     # a transient 429 is retried after these waits (quota exhaustion is not)
RATE_LIMIT_RESUME_PROMPT = ("The previous turn was cut off by a temporary rate limit; nothing after the last "
                            "completed tool call happened. Re-check the state of any file you were editing, then "
                            "continue the task where you left off.")


class _ToolNotFound(LLMError):
    def __init__(self, msg: str, tool: str, session_id: Optional[str]):
        super().__init__(msg)
        self.tool, self.session_id = tool, session_id


def _flat_messages(e: BaseException) -> str:
    """Error text incl. sub-exceptions of (anyio) exception groups and SDK ``errors`` lists."""
    parts = [str(e)] + [str(x) for x in getattr(e, "errors", None) or []]
    for sub in getattr(e, "exceptions", None) or []:
        parts.append(_flat_messages(sub))
    return " | ".join(p for p in parts if p)


def _run_sync(coro):
    """Run a coroutine from sync code, also when an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: Dict[str, Any] = {}

    def target():
        try:
            box["v"] = asyncio.run(coro)
        except BaseException as e:  # noqa: BLE001
            box["e"] = e

    th = threading.Thread(target=target)
    th.start()
    th.join()
    if "e" in box:
        raise box["e"]
    return box["v"]


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def _progress(session: Optional[dict], phase: str, **data) -> None:
    if session is None:
        return
    diagnostic = session.setdefault("diagnostic", {})
    diagnostic.update(phase=phase, **data)
    callback = session.get("_progress")
    if callback:
        try:
            callback(phase, **data)
        except Exception as exc:  # diagnostics must not abort the model call
            log.warning("Progress callback failed (%s)", type(exc).__name__)


def _image_block(path: str) -> dict:
    mt, data = encode_image(path)
    return {"type": "image", "source": {"type": "base64", "media_type": mt, "data": data}}


@register_backend("codebuddy")
class CodeBuddyBackend(LLMBackend):
    def __init__(self, model: Optional[str] = None, spec: str = "codebuddy", cwd: Optional[str] = None):
        super().__init__(spec)
        self.model = model or None
        self.cwd = cwd

    def transcript(self, session_id: str) -> Optional[Path]:
        return find_transcript(session_id)

    def transcript_stats(self, path) -> dict:
        return transcript_stats(path)

    def _thinking(self):
        t = str(self.opt("thinking", "")).lower()
        if not t:
            return None
        if t in ("off", "0", "none", "disabled"):
            return {"type": "disabled"}
        if t == "adaptive":
            return {"type": "adaptive"}
        return {"type": "enabled", "budget_tokens": int(t)}

    @classmethod
    def from_spec(cls, rest: str, spec: str) -> "CodeBuddyBackend":
        return cls(model=rest or None, spec=spec)

    # ------------------------------------------------------------------ core
    def _options(self, system: str, session: Optional[dict], max_turns: int, mcp=None, allowed=None):
        from codebuddy_agent_sdk import CodeBuddyAgentOptions

        # PVG_CODEBUDDY_PORT: the CLI's own local server port, when the default one is taken by another
        # session on this machine (EADDRINUSE -> "CodeBuddy returned no result message"). Unset = unchanged.
        # Any value -> a fresh free port per CLI call: one production runs several agents concurrently
        # (Coder || Verifier.write_spec), so a single fixed port collides inside the same process.
        extra = {"port": str(_free_port())} if os.environ.get("PVG_CODEBUDDY_PORT") else {}
        return CodeBuddyAgentOptions(
            system_prompt=system,
            model=self.model,
            max_turns=max_turns,
            disallowed_tools=list(BUILTIN_TOOLS),
            allowed_tools=list(allowed or []),
            mcp_servers=mcp or {},
            permission_mode="bypassPermissions" if mcp else "default",
            setting_sources=[],                       # ignore user/project settings, hooks, CODEBUDDY.md
            resume=(session or {}).get("resume"),
            cwd=self.cwd or str(Path.cwd()),
            thinking=self._thinking(),
            effort=self.opt("effort"),
            env=dict(CLI_ENV),
            extra_args=extra,
        )

    def _single_result(self) -> bool:
        return os.environ.get("PVG_SINGLE_TOOL_RESULT", "0") not in ("0", "false", "off")

    def _check_init(self, m, allowed: Sequence[str]) -> None:
        data = getattr(m, "data", None) or {}
        self.model_used = data.get("model") or self.model_used
        tools = data.get("tools") or []
        extra = [t for t in tools if t not in allowed and not t.startswith(f"mcp__{MCP_SERVER}__")]
        if extra:
            log.warning("CodeBuddy exposes unexpected built-in tools %s — add them to BUILTIN_TOOLS", extra)

    async def _query(self, prompt: str, images: Sequence[str], options, allowed: Sequence[str], session=None):
        from codebuddy_agent_sdk import AssistantMessage, ResultMessage, SystemMessage, TextBlock, ToolUseBlock, query

        content: List[dict] = [{"type": "text", "text": prompt}] + [_image_block(p) for p in images]

        async def messages():
            yield {"type": "user", "message": {"role": "user", "content": content}}

        texts: List[str] = []
        result = None
        session_id = options.resume
        try:
            async for m in query(prompt=messages(), options=options):
                if isinstance(m, SystemMessage) and m.subtype == "init":
                    self._check_init(m, allowed)
                    session_id = (getattr(m, "data", None) or {}).get("session_id") or session_id
                    if session is not None:
                        session.update(session_id=session_id, resume=session_id, model=self.model_used)
                    _progress(session, "cli_init", session_id=session_id, model=self.model_used)
                elif isinstance(m, AssistantMessage):
                    diagnostic = (session or {}).get("diagnostic") or {}
                    _progress(session, "assistant_turn", turns=diagnostic.get("turns", 0) + 1,
                              tool_calls=diagnostic.get("tool_calls", 0) + sum(isinstance(b, ToolUseBlock) for b in m.content))
                    turn = [b.text for b in m.content if isinstance(b, TextBlock)]
                    for b in m.content:
                        if isinstance(b, ToolUseBlock) and b.name not in allowed:
                            log.warning("model tried tool %s (not exposed)", b.name)
                    if turn:
                        texts = turn                      # keep the last assistant text
                elif isinstance(m, ResultMessage):
                    result = m
        except (LLMError, asyncio.CancelledError):
            raise
        except Exception as e:  # noqa: BLE001 — SDK / CLI errors (ExecutionError, ProcessError, …)
            msg = _flat_messages(e)
            hit = _TOOL_NOT_FOUND.search(msg)
            if hit:
                raise _ToolNotFound(f"CodeBuddy: {msg}", hit.group(1), session_id) from e
            raise llm_error(f"CodeBuddy {type(e).__name__}: {msg}") from e
        if result is None:
            raise LLMError("CodeBuddy returned no result message")
        if result.is_error:
            msg = f"CodeBuddy error ({result.subtype}): {result.errors or result.result}"
            hit = _TOOL_NOT_FOUND.search(msg)
            if hit:
                raise _ToolNotFound(msg, hit.group(1), result.session_id or session_id)
            raise llm_error(msg)
        return (result.result or "\n".join(texts)).strip(), result.session_id

    @staticmethod
    def _tool_error_prompt(tool: str, allowed: Sequence[str]) -> str:
        return (f"TOOL ERROR: there is no tool named `{tool}`; that call (and any other tool call in the same "
                f"turn) was NOT executed. Call tools only by these exact names: {', '.join(allowed)}. "
                "Re-check the state of any file you were editing, then continue the task where you left off.")

    def _call(self, prompt, images, options, allowed, session, timeout_override=None) -> str:
        timeout = self._timeout(timeout_override, 1800)
        if timeout <= 0:
            raise LLMError("CodeBuddy call has no remaining time budget")
        started = time.monotonic()
        end = started + timeout
        if session is not None:
            session["diagnostic"] = {"turns": 0, "tool_calls": 0}
        _progress(session, "query_start", image_count=len(images or []), timeout_s=timeout)

        def once(p, opts, imgs):
            left = end - time.monotonic()
            if left <= 0:
                raise LLMError("CodeBuddy call has no remaining time budget")

            async def go():
                try:
                    return await asyncio.wait_for(self._query(p, imgs, opts, allowed, session=session), left)
                except asyncio.TimeoutError:
                    _progress(session, "timeout", error_category="timeout", elapsed_s=round(time.monotonic() - started, 3),
                              remaining_s=0.0)
                    raise LLMError(f"CodeBuddy call timed out after {timeout:g}s") from None

            try:
                return _run_sync(go())
            except LLMError as e:
                if (session or {}).get("diagnostic", {}).get("phase") != "timeout":
                    _progress(session, "query_error", error_category=type(e).__name__,
                              elapsed_s=round(time.monotonic() - started, 3), remaining_s=max(0.0, end - time.monotonic()))
                raise
            except Exception as e:  # noqa: BLE001 — never let a raw SDK/asyncio error escape the backend
                raise llm_error(f"CodeBuddy {type(e).__name__}: {_flat_messages(e)}") from e

        retries = TOOL_NOT_FOUND_RETRIES if allowed else 0
        waits = list(RATE_LIMIT_WAITS_S)
        p, opts, imgs = prompt, options, images or []
        while True:
            try:
                out, session_id = once(p, opts, imgs)
                break
            except LLMRateLimited as e:
                # transient 429: wait, then continue the SAME session where it stopped (files written so far
                # stay; the model is told to re-check them). No session yet = the same call again.
                if not waits or end - time.monotonic() < waits[0] + 60:
                    raise
                wait = waits.pop(0)
                sid = (session or {}).get("session_id") if allowed else None   # chat: just ask again
                log.warning("rate limited (%s) - retrying in %ds%s", str(e)[:160], wait,
                            f", resuming session {sid}" if sid else "")
                _progress(session, "rate_limited", wait_s=wait, error=str(e)[:300])
                time.sleep(wait)
                if sid:
                    p, imgs = RATE_LIMIT_RESUME_PROMPT, []
                    opts = dataclasses.replace(options, resume=sid)
            except _ToolNotFound as e:
                if retries <= 0 or not e.session_id or end - time.monotonic() < 10:
                    raise
                retries -= 1
                log.warning("model called unknown tool %s — resuming session %s with a tool error",
                            e.tool, e.session_id)
                p, imgs = self._tool_error_prompt(e.tool, allowed), []
                opts = dataclasses.replace(options, resume=e.session_id)
        if session is not None:
            session["resume"] = session_id
            session["session_id"] = session_id
            session["model"] = self.model_used
        _progress(session, "query_done", elapsed_s=round(time.monotonic() - started, 3),
                  remaining_s=max(0.0, end - time.monotonic()))
        return out

    # ------------------------------------------------------------------ API
    def chat(self, system: str, prompt: str, images: Optional[Sequence[str]] = None,
             schema: Optional[Type[BaseModel]] = None, session: Optional[dict] = None,
             timeout: Optional[float] = None) -> Union[str, BaseModel]:
        import time as _t

        end = _t.time() + self._timeout(timeout, 1800)

        def call(p: str) -> str:
            return self._call(p, images, self._options(system, session, max_turns=2), [], session,
                              timeout_override=end - _t.time())

        return call(prompt) if schema is None else self._chat_structured(call, prompt, schema)

    def run_agent(self, system: str, task: str, tools, session: Optional[dict] = None, max_steps: int = 40,
                  timeout: Optional[float] = None, images: Optional[Sequence[str]] = None) -> str:
        from codebuddy_agent_sdk import create_sdk_mcp_server, tool as sdk_tool

        ts: List[Tool] = as_tools(tools)
        handlers = []
        # The model may emit several tool calls in one turn and the SDK dispatches them concurrently. Agent
        # tools are stateful (IR revisions, workspace files), so run them one at a time in dispatch order
        # (asyncio.Lock is FIFO); a batch then behaves exactly like the same calls made one per turn.
        serial = asyncio.Lock()
        for t in ts:
            async def handler(args: dict, _t=t):
                async with serial:
                    tool_started = time.monotonic()
                    _progress(session, "tool_start", tool=_t.name)
                    out = await asyncio.to_thread(_t, **(args or {}))
                    _progress(session, "tool_done", tool=_t.name, tool_elapsed_s=round(time.monotonic() - tool_started, 3),
                              rejected=isinstance(out, str) and out.startswith(("ERROR", "REJECTED")))
                if isinstance(out, ToolOutput):     # MCP image content → the model sees the picture
                    if self._single_result():
                        # Against an OpenAI-chat-completions endpoint the CLI forwards TEXT tool results
                        # only ("Only text tool outputs are supported for chat completions"), and a
                        # multi-block result is rejected outright ("each tool_use must have a single
                        # result"). So name the pictures in the text instead of attaching them.
                        return {"content": [{"type": "text", "text": images_fallback_text(out)}]}
                    blocks = [{"type": "text", "text": out.text}]
                    for p in out.images:
                        b = _image_block(p)["source"]
                        blocks.append({"type": "image", "data": b["data"], "mimeType": b["media_type"]})
                    return {"content": blocks}
                return {"content": [{"type": "text", "text": out}]}

            handlers.append(sdk_tool(t.name, t.description, t.parameters)(handler))
        server = create_sdk_mcp_server(name=MCP_SERVER, tools=handlers)
        allowed = [f"mcp__{MCP_SERVER}__{t.name}" for t in ts]
        system = system + "\n\nYour only tools are (call them by these exact names): " + ", ".join(allowed) + \
            ". You have no shell and no direct file system access — use these tools."
        opts = self._options(system, session, max_turns=max_steps, mcp={MCP_SERVER: server}, allowed=allowed)
        return self._call(task, images, opts, allowed, session, timeout_override=timeout)


# ----------------------------------------------------------------------------- transcripts
TRANSCRIPTS = Path.home() / ".codebuddy" / "projects"


def find_transcript(session_id: str) -> Optional[Path]:
    """The CLI stores every session as ~/.codebuddy/projects/<cwd-key>/<session_id>.jsonl."""
    if not session_id:
        return None
    hits = sorted(TRANSCRIPTS.glob(f"*/{session_id}.jsonl"))
    return hits[0] if hits else None


def _rows(path: Path):
    import json

    for line in open(path, errors="replace"):
        try:
            yield json.loads(line)
        except ValueError:
            continue


def transcript_stats(path: Path) -> dict:
    """Per model request (rows deduplicated by providerData.messageId — a request's text / tool-call rows each
    repeat its usage). Prompt-cache hits are reported by this gateway as rawUsage.prompt_cache_hit_tokens
    (= usage.inputTokensDetails[].cached_tokens); the Anthropic-style cache_read_input_tokens field is always 0."""
    ts, calls, reqs = [], 0, {}
    for r in _rows(Path(path)):
        if "timestamp" in r:
            ts.append(r["timestamp"] / 1000)
        if r.get("type") == "function_call":
            calls += 1
        pd = r.get("providerData") or {}
        u = pd.get("usage")
        if u:
            raw = pd.get("rawUsage") or {}
            hit = raw.get("prompt_cache_hit_tokens")
            if hit is None:
                hit = sum((d or {}).get("cached_tokens", 0) or 0 for d in u.get("inputTokensDetails") or [])
            reqs[pd.get("messageId") or len(reqs)] = (u.get("inputTokens", 0) or 0, u.get("outputTokens", 0) or 0,
                                                      hit or 0, raw.get("credit") or 0.0)
    vals = list(reqs.values())
    tin, tout, hit = (sum(v[i] for v in vals) for i in range(3))
    return {"requests": len(vals), "tool_calls": calls, "input_tokens": tin, "output_tokens": tout,
            "cached_input_tokens": hit, "cache_hit_ratio": round(hit / tin, 3) if tin else None,
            "credit": round(sum(v[3] for v in vals), 1), "last_input_tokens": vals[-1][0] if vals else 0,
            "span_seconds": round(ts[-1] - ts[0], 1) if ts else None}


def transcript_index(max_bytes: int = 50_000_000) -> list:
    """[(path, first_user_text, [user message timestamps], last_ts)] of all local transcripts (for matching
    legacy runs that did not record session ids)."""
    out = []
    for f in TRANSCRIPTS.glob("*/*.jsonl"):
        if f.stat().st_size > max_bytes:
            continue
        users, first, last = [], None, None
        for r in _rows(f):
            if "timestamp" in r:
                last = r["timestamp"] / 1000
            if r.get("type") == "message" and r.get("role") == "user":
                c = r.get("content")
                txt = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                users.append(r["timestamp"] / 1000)
                first = first if first is not None else txt
        if users:
            out.append((f, first or "", users, last))
    return out
