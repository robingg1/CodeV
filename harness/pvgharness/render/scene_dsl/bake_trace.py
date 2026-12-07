#!/usr/bin/env python
"""Bake a CWM scene spec into pvg trace.json — runs in the host python (vendored cwm).

    python bake_trace.py --scene scenes/x.json --out runs/x/trace.json

``world.bake`` is pure numpy (no Blender), so the trace — everything the numeric spec
asserts on — is produced without rendering. That is what makes the Coder's dry_run cheap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="CWM scene spec -> pvg trace.json")
    ap.add_argument("--scene", required=True, help="CWM scene DSL json")
    ap.add_argument("--out", required=True, help="trace.json destination")
    a = ap.parse_args()

    sys.path.insert(0, str(HERE))

    from proxy_scene import world  # noqa: E402
    from trace_map import build_trace  # noqa: E402

    spec = world.load_spec(a.scene)
    from pvgdsl import preprocess  # noqa: E402  (pvg DSL extensions -> plain DSL v2; rewrites the scene file)

    spec, warnings = preprocess.run(spec, a.scene)
    states = world.bake(spec)
    trace = build_trace(spec, states)
    if warnings:
        trace["meta"]["warnings"] = warnings
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace))
    print(f"WROTE {out} actors={len(trace['actors'])} props={len(trace['props'])} "
          f"shots={len(trace['shots'])} frames={len(states)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
