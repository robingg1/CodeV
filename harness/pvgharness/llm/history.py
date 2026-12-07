"""Cross-round memory for backends without server-side sessions: the last few (task, answer)
pairs are kept in the caller-owned session dict and prepended to the next request."""

from __future__ import annotations

from typing import Optional

KEEP = 3
MAX_CHARS = 6000


def with_history(prompt: str, session: Optional[dict]) -> str:
    hist = (session or {}).get("history") or []
    if not hist:
        return prompt
    past = "\n\n".join(f"[earlier request]\n{h['task']}\n[your answer]\n{h['answer']}" for h in hist)
    return f"CONTEXT FROM EARLIER ROUNDS (for reference):\n{past}\n\n=== CURRENT REQUEST ===\n{prompt}"


def remember(session: Optional[dict], task: str, answer: str) -> None:
    if session is None:
        return
    hist = session.setdefault("history", [])
    hist.append({"task": task[-MAX_CHARS:], "answer": answer[-MAX_CHARS:]})
    del hist[:-KEEP]
