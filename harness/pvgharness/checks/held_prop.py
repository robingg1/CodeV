"""Body-first held props: a prop carried in a hand is posed BY that hand.

The failure this catches: the scene code keys a staff / sword / cup along its own world path and then IKs the
arms onto it, so the person chases the prop (arms fold or flip, the body's rhythm and the prop's swing fall
apart). A prop that moves while a palm stays on it must either be attached to that hand for the span, or move
rigidly with it (same pose in the hand's frame). Measured on the actual trace; a trace without moving props
passes (nothing held)."""

from __future__ import annotations

import numpy as np

from .base import fail_if

NEAR_M = 0.08          # a wrist within 8 cm of the prop's box is on the prop
MIN_SPAN_S = 0.5       # ... for at least this long while the prop moves
MOVE_MPS = 0.15        # mean speed of the prop over the span above which it is "moving with the hand"
RIGID_POS_M = 0.06     # unattached but rigid in the hand's frame: position spread
RIGID_ROT_DEG = 12.0   # ... and orientation spread
HAND_SIZE_MAX_M = 3.0  # props larger than this (cars, doors in a frame, set pieces) are not hand-held


def _qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qrot(q, v):
    return _qmul(_qmul(q, np.array([0.0, *v])), _qconj(q))[1:]


def _runs(flags):
    out, i = [], 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j + 1 < len(flags) and flags[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


HAND_PARTS = ("hand", "wrist", "palm", "grip", "finger", "thumb", "index")


def _is_hand(joint, side=None):
    j = str(joint)
    sides = (side,) if side else ("l", "r")
    return any(j.startswith(f"{s}_{part}") for s in sides for part in HAND_PARTS)


def _covers(h, t0, t1):
    return h["t0"] <= t0 + 1e-6 and (h.get("t1") is None or h["t1"] >= t1 - 1e-6)


def _attached(prop, actor, side, t0, t1):
    return any(h.get("to") == actor and _is_hand(h.get("joint", ""), side) and _covers(h, t0, t1)
               for h in prop.get("held_by") or ())


def _worn(prop, t0, t1):
    """Attached to a non-hand body joint for the whole span (clothes, a head mesh, a staff slung on the back):
    it moves with the body, a hand passing over it is not holding it."""
    return any(h.get("to") and not _is_hand(h.get("joint", "")) and _covers(h, t0, t1)
               for h in prop.get("held_by") or ())


def held_prop_test():
    """[harness] a prop moving with a palm on it is carried by that hand (attached / rigid), not keyed on its own
    path with the arm IK-chasing it"""

    def test_held_prop_follows_hand(tr):
        bad, rows = [], []
        min_frames = max(2, int(round(MIN_SPAN_S * tr.fps)))
        for pid, p in tr.props.items():
            pos = p.get("pos_t")
            lo_t, hi_t = p.get("bbox_min_t"), p.get("bbox_max_t")
            if not pos or not lo_t or len(pos) < min_frames:
                continue
            lo, hi, P = np.asarray(lo_t, float), np.asarray(hi_t, float), np.asarray(pos, float)
            if float(np.max(hi - lo)) > HAND_SIZE_MAX_M:
                continue
            Q = np.asarray(p["quat_t"], float) if p.get("quat_t") else None
            for aid, a in tr.actors.items():
                for side, jn in (("l", "wrist.L"), ("r", "wrist.R")):
                    W = a.get("joints", {}).get(jn)
                    if not W:
                        continue
                    W = np.asarray(W, float)
                    n = min(len(W), len(P), len(lo))
                    d = np.linalg.norm(np.maximum(0, np.maximum(lo[:n] - W[:n], W[:n] - hi[:n])), axis=1)
                    for f0, f1 in _runs(list(d <= NEAR_M)):
                        if f1 - f0 + 1 < min_frames:
                            continue
                        span = P[f0:f1 + 1]
                        speed = float(np.mean(np.linalg.norm(np.diff(span, axis=0), axis=1))) * tr.fps
                        if speed < MOVE_MPS:
                            continue
                        t0, t1 = f0 / tr.fps, (f1 + 1) / tr.fps
                        row = {"prop": pid, "actor": aid, "hand": side, "t": [round(t0, 2), round(t1, 2)],
                               "speed_mps": round(speed, 2)}
                        if _worn(p, t0, t1):
                            continue
                        if _attached(p, aid, side, t0, t1):
                            row["held"] = "attached"
                            rows.append(row)
                            continue
                        other = "r" if side == "l" else "l"
                        if _attached(p, aid, other, t0, t1):     # two-hand grip: the other palm carries it
                            row["held"] = "second_grip"
                            rows.append(row)
                            continue
                        if all(_worn(p, f / tr.fps, f / tr.fps) or _attached(p, aid, "l", f / tr.fps, f / tr.fps)
                               or _attached(p, aid, "r", f / tr.fps, f / tr.fps) for f in range(f0, f1 + 1)):
                            row["held"] = "handover"          # body slot -> hand (or hand -> hand) inside the span
                            rows.append(row)
                            continue
                        WQ = (a.get("joint_quat") or {}).get(jn)
                        if WQ and Q is not None and all(WQ[f] is not None for f in range(f0, f1 + 1)):
                            rel_p, rel_q = [], []
                            for f in range(f0, f1 + 1):
                                wq = np.asarray(WQ[f], float)
                                rel_p.append(_qrot(_qconj(wq), P[f] - W[f]))
                                rel_q.append(_qmul(_qconj(wq), Q[f]))
                            rel_p = np.asarray(rel_p)
                            spread = float(np.max(np.linalg.norm(rel_p - np.median(rel_p, axis=0), axis=1)))
                            q0 = rel_q[len(rel_q) // 2]
                            rot = max(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q0, q)))))) for q in rel_q)
                            row.update(pos_spread_m=round(spread, 3), rot_spread_deg=round(rot, 1))
                            if spread <= RIGID_POS_M and rot <= RIGID_ROT_DEG:
                                row["held"] = "rigid"
                                rows.append(row)
                                continue
                        row["held"] = "no"
                        rows.append(row)
                        bad.append(f"{pid} moves {speed:.2f} m/s in {aid}'s {side} hand {t0:.2f}-{t1:.2f} s but is "
                                   f"neither attached to that hand nor rigid in it — the arm is chasing a keyed "
                                   f"prop path; attach the prop to the hand (hold()) and let the body swing it")
        # attached, but not in the hand: an attach without an offset glues the prop wherever it was at the
        # grab; a release that leaves it hanging in the air
        events = held_events(tr)
        for r in events:
            if r.get("grab_ok") is False and _is_hand(r["joint"]):
                bad.append(f"{r['prop']} is attached to {r['actor']}.{r['joint']} at {r['t0']:g}s but rides "
                           f"{r['grab_gap_m']:.2f} m from the hand (give the attach an offset: hold() / the "
                           "palm frame, or put the hand on it first)")
            if r.get("rest_ok") is False:
                bad.append(f"{r['prop']} released by {r['actor']} at {r['t1']:g}s floats {r['rest_gap_m']:.2f} m "
                           f"above {r['rests_on']} (after='track' + a key on the support, or release it there)")
        fail_if(bool(bad), "; ".join(bad[:3]))
        return {"held": rows, "carries": events}

    return test_held_prop_follows_hand


# ------------------------------------------------------------------ grab / release measurement (dry_run, review)
GRAB_GAP_M = 0.15      # the prop's box further than this from the carrying wrist at the grab = not in the hand
REST_GAP_M = 0.08      # a released prop whose bottom is more than this above the nearest support is floating
RELEASE_SETTLE_S = 0.3


def _carry_point(tr, actor, joint, t):
    """World point of the joint a prop is attached to (hand -> finger / wrist joint of that side)."""
    j = str(joint)
    side = "L" if j.startswith("l_") else "R" if j.startswith("r_") else None
    names = tr.actors[actor]["joints"]
    if side and _is_hand(j):
        cand = [f"fingers.{side}", f"wrist.{side}"]
    elif side:
        cand = [f"{j[2:]}.{side}"]
    else:
        cand = [{"pelvis": "hips", "root": "hips"}.get(j, j), "chest", "hips"]
    for c in cand:
        if c in names:
            return tr.joint(actor, c, t), c
    return None, None


def _box_gap(p, lo, hi) -> float:
    d = np.maximum(np.maximum(lo - p, 0.0), p - hi)
    return float(np.linalg.norm(d))


def _support_under(tr, name, t):
    """(gap in metres between the prop's bottom and what is under it, the support's name): the floor (z = 0) or
    the highest other non-person box under the prop's centre whose top is not above the prop's bottom + 5 cm."""
    lo, hi = tr.prop_bbox(name, t)
    cx, cy, bottom = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, float(lo[2])
    best, who = 0.0, "floor"
    for n, p in tr.props.items():
        if n == name or p.get("semantic") == "person" or tr.held_by_at(n, t):
            continue
        for a, b in tr.prop_part_boxes(n, t):
            if not (a[0] - 0.02 <= cx <= b[0] + 0.02 and a[1] - 0.02 <= cy <= b[1] + 0.02):
                continue
            if a[2] - 0.02 <= bottom <= b[2] + 0.05 and b[2] - bottom <= 0.25:   # on / in its top (board, bowl)
                return 0.0, n
            if best < b[2] <= bottom:
                best, who = float(b[2]), n
    return round(bottom - best, 3), who


def held_events(tr) -> list:
    """Per carry interval of every prop (not clothes worn for the whole clip): the gap between the prop and the
    carrying joint at the grab, and after a release what the prop rests on. Measured on the trace."""
    out = []
    for name, p in tr.props.items():
        if p.get("semantic") == "person":
            continue
        for h in p.get("held_by") or ():
            actor, joint = h.get("to"), h.get("joint", "")
            if actor not in tr.actors:
                continue
            t0, t1 = float(h.get("t0", 0.0)), h.get("t1")
            if t0 <= 1e-6 and t1 is None and not _is_hand(joint):
                continue                                      # worn all clip long
            row = {"prop": name, "actor": actor, "joint": joint, "t0": round(t0, 2),
                   "t1": None if t1 is None else round(float(t1), 2)}
            tg = min(t0 + 1.0 / tr.fps, tr.duration)
            pt, jn = _carry_point(tr, actor, joint, tg)
            if pt is not None:
                lo, hi = tr.prop_bbox(name, tg)
                row["grab_gap_m"] = round(_box_gap(pt, lo, hi), 3)
                row["grab_ok"] = row["grab_gap_m"] <= GRAB_GAP_M if _is_hand(joint) else row["grab_gap_m"] <= 0.3
            if t1 is not None and float(t1) < tr.duration - 1e-6:
                tr_ = min(float(t1) + RELEASE_SETTLE_S, tr.duration)
                a0, b0 = tr.prop_bbox(name, tr_)
                a1, b1 = tr.prop_bbox(name, min(tr_ + 0.2, tr.duration))
                flying = float(np.linalg.norm((a1 + b1 - a0 - b0) / 2)) / 0.2 > 0.5   # thrown / falling
                if not tr.held_by_at(name, tr_) and not flying:   # not handed on, not in flight
                    gap, who = _support_under(tr, name, tr_)
                    row.update(rest_gap_m=gap, rests_on=who, rest_ok=gap <= REST_GAP_M)
            out.append(row)
    return out


def held_lines(tr, limit: int = 12) -> str:
    """The trace summary's "held props" line(s): grab gap / release support per carry; problems first."""
    rows = held_events(tr)
    if not rows:
        return ""

    def txt(r):
        end = "end" if r["t1"] is None else f"{r['t1']:g}"
        s = f"{r['prop']} on {r['actor']}.{r['joint']} [{r['t0']:g},{end})"
        if "grab_gap_m" in r:
            s += f": grab gap {r['grab_gap_m']:.2f} m" + ("" if r["grab_ok"] else " (NOT in the hand at the grab: "
                                                              "the prop rides that far from it)")
        if "rest_gap_m" in r:
            s += (f"; after release rests on {r['rests_on']}" if r["rest_ok"] else
                  f"; after release FLOATS {r['rest_gap_m']:.2f} m above {r['rests_on']}")
        return s
    bad = [r for r in rows if r.get("grab_ok") is False or r.get("rest_ok") is False]
    good = [r for r in rows if r not in bad]
    head = "held props (measured in the render): " + ("; ".join(txt(r) for r in (bad + good)[:limit]))
    if len(rows) > limit:
        head += f"; ... {len(rows) - limit} more"
    return head
