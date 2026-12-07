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
