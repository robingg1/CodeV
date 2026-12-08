# CodeV-Harness

Build a 3D motion proxy from a prompt and a staging diagram.

![CodeV-Harness method figure](assets/harness-orchestration.webp)

## Quick start · Pool Game

Requires Python 3.11+, Node.js 20+, npm and FFmpeg with libx264. Run from the `harness/` directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy
(cd pvgharness/render/threejs && npm ci && npx playwright install --with-deps chromium)
python replay.py pool --output pool.mp4
```

This renders the 15-second pool shot locally. Edit the ball paths in [make_spec.py](examples/pool/shot_code/make_spec.py) to change the rebound or the pocket. The other two examples run with `python replay.py soccer` and `python replay.py go`. All three use the saved scene or motion plan and require no API key.

## Generate a new proxy

Install the Harness and choose a backend. The model used by the Coder must support tool calls. Roles that read reference images also need image input.

**Tencent Copilot API** uses `TENCENT_API_KEY` from the environment. Set `TENCENT_BASE_URL` only for a custom endpoint. Replace `MODEL_ID` with a model available to your account.

```bash
python -m pip install -e .
export PVG_LLM='copilot:MODEL_ID'
```

**CodeBuddy Agent SDK** uses your local CodeBuddy CLI login. Install the SDK extra and sign in through the CLI. To use the model selected in CodeBuddy, set:

```bash
python -m pip install -e '.[codebuddy]'
export PVG_LLM='codebuddy'
```

Then start a production run with the two images named in the pool prompt:

```bash
pvg shoot "$(cat examples/pool/prompt.txt)" \
  --image examples/pool/inputs/staging.jpg --image examples/pool/inputs/appearance.jpg \
  --ir --ref-grounder --rounds 3 --output runs/pool
```

The proxy is written to `runs/pool/final/video.mp4`. To use Copilot for planning and CodeBuddy for coding, set `PVG_LLM=copilot:MODEL_ID` and `PVG_LLM_CODER=codebuddy`. To select a specific CodeBuddy model and effort, use `codebuddy:MODEL_ID?effort=medium`.

## Scene code

`proxy_scene/` is the Python scene runtime from Code World Model. Scene programs import `proxy_scene.world` for scene state, `proxy_scene.rig` for joints and prop attachments, and `proxy_scene.motion` for motion helpers. Three.js renders the baked frames.

For footwork or whole-body action, set `"hand_policy": "omit_unspecified"` on the actor. Specify `hand_style`, `hand_pose` or `hand_curl` on any side that needs a visible grip or gesture. Wrist joints remain available for prop attachment.

## Performance and quality switches

All switches can be set via environment variables (or a `pvg.toml` file pointed to by `PVG_CONFIG`):

| Switch / Env | Default | Purpose |
|---|---|---|
| `PVG_ASSIST_CODER_FLASH` (`[assist].coder-flash`) | `0` (off) | Switches the Coder from "plan and write the whole scene in one shot" to small, verified `edit_batch`/`dry_run` steps (and raises the per-round `dry_run` floor to 12), cutting long hidden-thinking spikes on complex scenes. Legacy alias: `PVG_ASSIST_SMALL_STEPS`. |
| `PVG_THREEJS_GL` / `PVG_THREEJS_WORKERS` | `auto` / `1` | `auto` prefers GPU WebGL (ANGLE/EGL) and falls back to SwiftShader with a warning if no GPU is available; `gpu` fails fast on software WebGL. Keep `workers=1` to avoid GPU canvas pressure. |
| `PVG_DSL_BAKE_CACHE` | `1` (on) | In-process LRU cache for DSL bakes keyed by `shot_code/` content so `dry_run`, `preview`, `body_inspector`, and final render reuse one bake when code is unchanged. |
| `PVG_LIMB_REPAIR` | `1` (on) | Pre-bake anatomical swivel & hinge repair for both elbows and knees across all DSL scenes (preserving wrist/ankle placement). |
| `PVG_GROUNDER_AGENT_GATE` / `PVG_GROUNDER_HOLD_MODE` | `auto` / `auto` | Under `--motion-prior-v2`, `agent_gate` defaults to `director` (ground only pictures flagged as geometric plans/routes) and `hold_mode` defaults to `advise_if_visual_ok` (grounding bookkeeping holds are recorded as advisories once L0 + fresh visual review pass). |
| `PVG_BODY_INSPECTOR_FOLLOWUP_STEPS` / `FOLLOWUP_DRY_RUNS` / `MAX_FOLLOWUPS` / `FOLLOWUP_TIMEOUT` | `15` / `2` / `1` / `300` | Hard bounds on the automatic end-of-round Body Inspector follow-up so a single follow-up cannot grow into a full extra coding round. |
