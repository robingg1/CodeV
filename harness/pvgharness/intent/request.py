"""[ref_grounder].agent_gate = "director": the Director decides which reference pictures the Grounder reads.

Default ("always") is the old flow: the Grounder agent reads EVERY picture before the storyboard. With "director":

  1. the Director writes the storyboard first and, in its References section, tags every picture with one
     machine-read line `<Picture N> use: <role>; needs_grounding: yes|no; question: <what to measure>`;
  2. the harness grounds only the pictures tagged `needs_grounding: yes` — plus the ones it must never skip (a
     coordinate sidecar, the lexical detector's triggered pictures) — and passes the Director's questions on;
     no picture selected -> 00_intent/grounding.json is written with status "not_requested" (no Grounder call, no
     hold, no "cannot be approved" note);
  3. when a grounding was produced, the Director revises the storyboard once against its summary.

The selection is persisted in 00_intent/grounder_request.json; grounder_agent._context() reads it, so the grounding
document's `inputs` (and load_valid / the cache key) are always computed over the same picture subset.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

INTENT_DIR = "00_intent"
REQUEST_FILE = "grounder_request.json"
ROLES = ("identity", "scene", "layout", "routes", "cameras", "timing_panels", "style", "other")
GATES = ("always", "director")


def agent_gate() -> str:
    """[ref_grounder].agent_gate / PVG_GROUNDER_AGENT_GATE: "auto" = "director" under [motion_prior_v2],
    else "always" | "always" (Grounder reads every picture before the storyboard) | "director" (the Director
    picks only pictures needing geometric grounding; see the module doc)."""
    from .. import config

    v = str(config.v2_setting("ref_grounder", "agent_gate", "always", "director", "PVG_GROUNDER_AGENT_GATE")).strip().lower()
    return v if v in GATES else "always"


def request_path(prod):
    return prod.root / INTENT_DIR / REQUEST_FILE


def load_request(prod) -> Optional[dict]:
    f = request_path(prod)
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except ValueError:
        return None


def selected_pictures(prod) -> Optional[List[int]]:
    """Picture numbers the Grounder reads; None = every picture (no Director request on disk: the old flow)."""
    req = load_request(prod)
    if not req or not isinstance(req.get("selected"), list):
        return None
    return sorted({int(n) for n in req["selected"]})


DIRECTOR_NOTE = """PICTURE USES (machine-read; required because a picture is attached): in the References section write,
for EVERY picture, one line of exactly this form (any other prose may follow on the next lines):
  <Picture N> use: <role>; needs_grounding: yes|no; question: <what must be measured, or ->
  role is one of: identity (who / what a subject looks like), scene (look of a place), layout (a plan / map / top
  view or a photo whose arrangement you must reproduce), routes (drawn paths / arrows), cameras (marked camera
  positions / framings), timing_panels (numbered storyboard panels / a timeline), style, other.
  needs_grounding: yes ONLY when the picture carries drawn or annotated geometry the brief relies on (a floor plan,
  marked positions, arrows, numbered panels, a timeline) that you cannot pin down reliably by eye. A separate
  grounding pass then measures those pictures (and only those) and you revise the storyboard once against its
  reading. Identity / style / scene photos are "no". The question says what to measure, e.g. "door and corridor
  positions; A's route from the door to the desk"."""

_PIC = re.compile(r"(?:<\s*picture\s*(\d+)\s*>|\bpicture\s*(\d+)\b|\bimage\s*(\d+)\b|图\s*(\d+)|第\s*(\d+)\s*张)", re.I)
_NEEDS = re.compile(r"needs[_ ]grounding\s*[:=]\s*(yes|no|true|false|y|n)\b", re.I)
_ROLE = re.compile(r"\buse\s*[:=]\s*([a-z_]+)", re.I)
_QUESTION = re.compile(r"\bquestion\s*[:=]\s*(.+)$", re.I)


def parse_picture_uses(storyboard: str, n_pictures: int) -> Dict[int, dict]:
    """{picture_n: {role, needs_grounding, question}} from the storyboard's PICTURE USES lines. A line counts only
    when it names one picture and carries needs_grounding; the first such line per picture wins."""
    out: Dict[int, dict] = {}
    for line in (storyboard or "").splitlines():
        need = _NEEDS.search(line)
        if not need:
            continue
        m = _PIC.search(line)
        if not m:
            continue
        n = int(next(g for g in m.groups() if g))
        if not 1 <= n <= n_pictures or n in out:
            continue
        role = (_ROLE.search(line).group(1).lower() if _ROLE.search(line) else "other")
        q = _QUESTION.search(line)
        question = q.group(1).strip().strip("`").strip() if q else ""
        out[n] = {"role": role if role in ROLES else "other",
                  "needs_grounding": need.group(1).lower() in ("yes", "true", "y"),
                  "question": "" if question in ("-", "—", "none", "n/a") else question[:400]}
    return out


def forced_pictures(prod) -> Dict[int, str]:
    """Pictures the Grounder always reads, whatever the Director says: {n: why}."""
    out: Dict[int, str] = {}
    n_pics = len(prod.images or [])
    for m in ((prod.source or {}).get("ref_grounder") or {}).get("pictures_meta") or []:
        if m.get("sidecar_path") and m.get("n"):
            out[int(m["n"])] = "sidecar"
    ri = prod.root / INTENT_DIR / "reference_intent.json"
    if ri.exists():
        try:
            for i in json.loads(ri.read_text()).get("intents") or []:
                if i.get("picture_n") is not None:
                    out.setdefault(int(i["picture_n"]), "sidecar")
        except ValueError:
            pass
    dj = prod.root / INTENT_DIR / "detect.json"
    if dj.exists():
        try:
            for n in json.loads(dj.read_text()).get("triggered_pictures") or []:
                out.setdefault(int(n), "detector")
        except (ValueError, TypeError):
            pass
    return {n: w for n, w in out.items() if 1 <= n <= n_pics}


def decide(prod) -> dict:
    """Read the current storyboard's PICTURE USES lines and write 00_intent/grounder_request.json."""
    n_pics = len(prod.images or [])
    uses = parse_picture_uses(prod.read(prod.storyboard) if prod.storyboard.exists() else "", n_pics)
    forced = forced_pictures(prod)
    pics, selected = [], []
    for n in range(1, n_pics + 1):
        u = uses.get(n)
        src = forced.get(n) or ("director" if u and u["needs_grounding"] else None)
        pics.append({"picture_n": n, "role": (u or {}).get("role"), "needs_grounding": bool(u and u["needs_grounding"]),
                     "question": (u or {}).get("question", ""), "tagged": u is not None, "selected_by": src})
        if src:
            selected.append(n)
    req = {"mode": "director", "storyboard_version": prod.storyboard_version, "pictures": pics,
           "selected": selected, "untagged": [p["picture_n"] for p in pics if not p["tagged"]],
           "status": "requested" if selected else "not_requested"}
    old = load_request(prod) or {}
    if old.get("revised_for_digest") and old.get("selected") == selected and old.get("pictures") == pics:
        req["revised_for_digest"] = old["revised_for_digest"]
    f = request_path(prod)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(req, indent=1, ensure_ascii=False))
    return req


def mark_revised(prod, digest: str) -> None:
    req = load_request(prod)
    if req is not None:
        req["revised_for_digest"] = digest
        request_path(prod).write_text(json.dumps(req, indent=1, ensure_ascii=False))
