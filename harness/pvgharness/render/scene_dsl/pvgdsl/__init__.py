"""pvgdsl — pvg's helper library for CWM proxy-DSL scene code (make_spec.py).

Importable from make_spec.py (both the cwm and the three.js backend put pvgharness/render/scene_dsl on PYTHONPATH):

    from pvgdsl import poses, contacts, camhelp

Runs in the bake's python: modules may import the vendored proxy_scene.world / proxy_scene.rig / proxy_scene.motion. ``occlusion`` is pure
numpy and is also imported by the host-side checks (pvgharness.checks), so it must not import cwm. Nothing here
changes the CWM renderer: every helper produces plain DSL v2 (track keys, attach, camera keys).
"""
