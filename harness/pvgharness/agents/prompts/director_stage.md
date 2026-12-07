## Stage
ONE fenced json block: the ONLY place you write the cast, the set, the blocking and the shots. Do NOT write Cast / Set /
Blocking / Shot list tables: the harness renders them from this block and compiles it into the control plan, so every
number here is executed literally (metres, Z up, yaw in degrees CCW from +X, seconds).
{"schema": "pvg-stage/1",
 "cast": [{"id": "A1", "name": "…", "picture": 1, "appearance": "…", "height": 1.72, "colour": [0.8, 0.1, 0.1],
           "pos": [0, 0], "yaw": 0}],
 "set": [{"id": "floor", "category": "ground", "type": "box", "size": [20, 20, 0.1], "pos": [0, 0, -0.1], "yaw": 0,
          "semantic": "terrain", "note": "…"}],
 "blocking": [{"actor": "A1", "t0": 0, "t1": 2.4, "action": "walk", "to": [3, 0], "yaw": 0,
               "body": "brisk stride, arms swinging", "beat_s": null}],
 "carry": [{"object": "sword", "actor": "A1", "joint": "r_hand", "t0": 0, "t1": -1}],
 "object_paths": [{"id": "ball", "path": [[0, 0, 0, 1], [1, 2, 0, 0.1]]}],
 "shots": [{"id": "shot1", "t0": 0, "t1": 3, "camera": "cam_shot1", "subject": "A1", "must_show": ["A1", "A2"],
            "size": "MS", "azimuth": 30, "elevation": 0, "focal_mm": 35, "fstop": "-", "focus": "-", "shutter": "-",
            "wb_k": "-", "move": "static", "composition": "A1 on the left third, A2 right"},
           {"id": "shot2", "t0": 3, "t1": 5, "camera": "cam_shot2", "continues": true, "subject": "A1", "size": "CU",
            "focal_mm": [[3, 35], [3.6, 50]], "move": "push in 1.2 m over 0.6 s while zooming 35->50 mm, hold"}]}
- cast: colour 0–1 rgb; name / picture / appearance as the Cast rules above say (the brief's language).
- set: category = the plan class (ground | box | prop | building | tree | car | animal | effect: the floor is ground,
  walls / rooms building, held or story props prop); type = the build shape (box / cylinder / wall / room / marker);
  pos = bottom centre [x, y, z]; size [sx, sy, sz] m; semantic as the Set rules above. Always a floor. A held prop is
  a set row with its size plus a carry row (t1 = -1: until the end; one owner per window).
- blocking: each actor's rows run back to back from 0 to the end (t1 of a row = t0 of the next, no gaps). A row starts
  where the previous one ended (the cast pos / yaw for the first): write only where it ENDS — "to" [x, y] (omit =
  stays) and "yaw" (end heading; omit = face the travel direction, or keep). Optional: "via" [[t, x, y], …] corners,
  "ease": "in" | "out" | "inout" (the harness splits speed changes), "speed": [min, max] m/s. A person's position is
  continuous over the whole clip — never a jump between rows, not even across a cut (an entrance / exit is a walk
  into / out of frame; a far-away second location needs the travel, or a second cast member). action: walk | run | turn | hold | stand, or one free word (lunge, kneel,
  slide back, punch) — the harness derives the root motion from the geometry. body: ENGLISH, what the body does in
  the row (limbs, torso, weight: "right straight punch, weight onto the front foot") — it selects the motion prior;
  required on every row that is not plain walking / standing. beat_s: the impact / contact / landing time, inside its
  row, for every strike, grab or landing.
- shots: back to back, exactly the target length; names follow the engine (shot1 / cam_shot1 …). A shot is a window, a
  CUT happens only at a shot without "continues": "continues": true = the same camera take carries on (no cut): its
  camera starts at the previous shot's last position / aim / focal (the harness enforces it; a different focal_mm
  becomes a 0.5 s zoom), so write how it MOVES to its new size (push / pull / orbit / zoom), not where it jumps to.
  One-take briefs (一镜到底 / 长镜头 / 不得跳切 / 不是硬切) set it on every shot after the first; otherwise cut only where
  the brief cuts. focal_mm: a number, or a zoom [from, to] over the shot / keys [[t, mm], …]. subject = the actor
  the shot is about; must_show = everything that must be on screen. size ∈ ECU CU MCU MS MLS FS WS EWS; azimuth = deg
  around the subject relative to ITS facing (0 front, 90 its left, 180 behind, -90 its right); elevation = deg of the
  camera above the subject's eye (+ high angle, - low angle, 0 eye level). The harness places the camera from
  subject / size / azimuth / elevation / focal; give "position" [x, y, z] (or keys [[t, x, y, z], …] over the shot) and
  "look_at" ([x, y, z] or a cast / set id to aim at) only when the brief or a reference picture fixes the viewpoint
  or the move needs a path. Lens: focal_mm,
  fstop ("f/4" or "-"), focus (actor id or "-"), shutter ("1/50s" or "-"), wb_k (5600 or "-") exactly as the brief
  gives them. move = type + numbers + timing ("static", "slow push-in 0.5 m over 3 s"); optional "angle" = free text
  for what the numbers do not say (over A2's shoulder, through the doorway).
- With a REFERENCE GROUNDING block in the brief: optionally "grounding": {"symbols": {"<symbol>": "<your id>"}} —
  which of your cast / set ids builds each grounded symbol (the planner binds the rest).
- Valid JSON: double quotes, no comments, no trailing commas, plain numbers (no expressions).
