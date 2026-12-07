"""route_segments prototype: deterministic per-(actor, motion, interval) difficulty routing with evidence spans.

Migrated from the offline router-rules/0.2 prototype; audit only, never calls a prior. Tiers decide which proxy path + which extra checks, not final quality.
  none  : case has no `person` entity -> router not run (no segments)
  easy  : a GENERAL, common whole-body action the video model already generates well — locomotion on foot
          (walk / run / jog), buoyant motion (swim / float / drift / hover in water or weightless), stand, turn,
          plain gestures. "General" = the move does not single out a limb or name a technique, and it is a
          routine move. Limb-level cues that merely describe HOW such a body moves (a swimmer's kick / crawl,
          a floater's roll, a level posture while swimming, limbs working in phase) do NOT leave easy.
  medium: grasp/carry/prop, kick/strike, door/wall/ground contact, kneel/crouch/prone/crawl, jump/vault/roll, stairs,
          person-person contact, feet-fixed-on-moving-root -> default harness + flagged extra verification
  hard  : SEMANTIC hard (prop technique / martial form / kick technique / dance / acrobatics) AND independent
          STRUCTURAL cue, or a dynamic kick/dodge/punch/block in an IR-confirmed two-person fight.
          Kicks additionally require chamber/knee-lift or single-support mechanics.
          Speed/yaw/camera complexity alone never upgrades.
Route: none->skip; easy/medium->default (never HY); hard-> prior_candidate (if single-actor, no person contact,
no 3-axis root, <=12 s) else unsupported (= hard_unresolved). prior_candidate still lists blockers (e.g. contact IK).

Liveliness (prior_class): in a performance scene (fight / martial / acrobatic / dance / sport) a motion the tier
rules call easy but that actually MOVES the body (root travel, a turn, a walk / step / retreat / rise) is not a
posture: it is `prior_class="loco"` and also gets a prior, performed at a gentler default amplitude than a
technique. Only a held posture (guard, standoff, pause, wait) stays default. So one exchange — strike, dodge,
block, back-step, walk-in — is covered end to end by priors, without force_tier=hard exaggerating the walking.
"""
from __future__ import annotations

import hashlib
import json
import re

RULES_VERSION = "router-rules/0.7"  # + force_tier / agent judge; easy = general locomotion / buoyant motion; limb cues in that context stay easy
GAP_TOL_S = 1e-6  # numerical endpoint tolerance only; an uncovered frame is never a bridge

# ---------------------------------------------------------------- lexicon (EN for IR intents, ZH for briefs)
LEX = {
    # semantic hard
    "prop_weapon": r"\bstaff\b|\bstaffs\b|\bsword\b|\bspear\b|\bpole\b|长棍|棍|金箍|剑|枪法",
    "technique": r"swing|upswing|sweep|wrap|thrust|\bwhip(?:s|ped|ping)?\b|\bchop(?:s|ped|ping)?\b|\bslam(?:s|med|ming)?\b|"
                 r"around the back|behind .{0,12}back|撩|横扫|扫过|绕背|前刺|刺|下劈|砸棍|劈|挥舞",
    "weapon_windup": r"\bwind[- ]?up\b|蓄力",
    "weapon_vertical": r"\boverhead\b|\bdownward\b|头顶|过头|向下|下劈",
    "martial_form": r"\b(?:taiji|tai[ -]?chi)\b|\bpart(?:ing)? (?:the )?wild horse(?:'s|’s)? mane\b|太极|野马分鬃",
    "kick_technique": r"\b(?:front|side)[ -]kick\b|正踢|侧踢",
    "ball_sport": r"\b(?:soccer|football|ball)\b|足球|击球|触球",
    "dance": r"\bdanc|choreograph|ballet|pirouette|舞|编排|芭蕾|旋转跳",
    "acrobatic": r"\bflip\b|backflip|cartwheel|handspring|somersault|空翻|侧手翻|后空翻|翻跟头",
    # structural
    "bimanual": r"\bboth hands\b|双手",
    "knee_chamber": r"\b(?:re[- ]?)?chamber(?:s|ed|ing)?\b|\bknees? (?:lifts?|raises?|rises?|draws? up)\b|"
                    r"\b(?:lifts?|raises?) (?:(?:the|his|her|left|right) ){0,2}knee\b|提膝|收膝|收腿",
    "single_support": r"\b(?:left|right|one|single)[ -](?:leg[ -])?support\b|"
                      r"\b(?:left|right|one|single) (?:foot|leg) (?:supports?|supporting|planted)\b|"
                      r"\bsupport(?:ing)? (?:foot|leg)\b|单[脚腿]支撑|[左右][脚腿](?:支撑|承重)|支撑[脚腿]",
    "multi_phase": r"\bthen\b|;|；|→|->|先.{0,20}再|随后|依次|紧接|接着",
    "spin": r"360|full circle|full turn|一整圈|一圈|转身横扫|自转",
    "airborne": r"\bjump|leap|airborne|both feet off|parabol|\bvault|起跳|跳落|跳下|跳出|离地|腾空|抛物线",
    "three_axis_root": r"\broll\b|rolls|shoulder roll|tumble|somersault|\bflip\b|滚翻|滚转|翻滚|空翻",
    "person_contact": r"arms? over .{0,20}shoulder|reaches around .{0,20}shoulder|hug(s|ging)? (him|her|each)|celebration contact|"
                      r"肩膀和手臂发生.{0,6}接触|搭肩|拥抱|互相.{0,4}接触|对打|格斗",
    # medium
    "prop_grip": r"\bprop\b|grip|grabs?|holds? (?!the duck\b)(the|a|an|both|his|her)|holding|carr(y|ies|ying)|hugg?ing the|hugs the|"
                 r"\bpicks? up|pulls? the|pushes(?! off\b)|presses|clutch|suitcase|\bcase\b|handle|basket|\blogs?\b|barrel|canvas|plank|board|"
                 r"握|拿|取|抱|提|拖|捧|抓|持|托|拎|推开|拉合|拉门|推门|摆正|挂到|取出|夹持|松手|"
                 r"箱|柴|木板|板|油灯|灯|桶|袋|头盔|包|棋子|道具",
    "strike": r"\bkick|strike|\bram|shoulder push|踢|踹|击球|触球|撞",
    "contact_env": r"\bdoor\b|wall|rail|floor first|on the floor|ledge|braced on|hand .{0,10}(on|against)|"
                   r"门|墙|扶手|凹台|撑|拍搭|承重|接地|着地|球心|棋子|棋盘|柜台",
    "low_posture": r"kneel|crouch|squat|prone|crawl|lunge|low posture|low stance|bow stance|knees bend|pelvis lowered|"
                   r"跪|蹲|俯身|弯腰|屈膝|屈髋|爬|弓步|压低|低姿态|低弓步",
    "stairs": r"stair|\bstep onto|steps over threshold|楼梯|台阶|逐级|门槛",
    "no_gait": r"no gait|feet planted on cloud|feet stay on|驾云|双脚不离开云",
    "seated": r"\bsit|seated|\bseat\b|坐|就座|起身",
    # ---- easy context (not a difficulty cue on its own): a common whole-body action. "kick" (a swimmer's leg
    # beat), "crawl" (front crawl) and "roll" (a body turning in water) all name strokes or body attitude here,
    # not a strike, a low posture on the ground or an acrobatic tumble.
    "general_loco": r"\b(?:walk|walks|walking|walked|run|runs|running|ran|jog|jogs|jogging|sprint|sprints|"
                    r"sprinting|stride|strides|striding|stroll|strolls|strolling)\b|走路|步行|跑步|奔跑|慢跑|"
                    r"冲刺|跑|走",
    "buoyant": r"\b(?:swim|swims|swimming|swam|float|floats|floating|hover|hovers|hovering|"
               r"(?:slow\s+)?drift(?:s|ing)?\s+(?:away|into|through|off)|"
               r"glide|glides|gliding|weightless|zero[- ]?g|underwater|in (?:the )?water|submerged|"
               r"tread(?:s|ing)? water)\b|游泳|游动|划水|打水|蹬腿|漂浮|悬浮|飘浮|漂流|失重|悬空|在水中|水里|"
               r"海水|海底|水下",
}
# cues that stop counting once the body is doing a general move (see "easy" above)
GENERAL_IN_BUOYANT = ("strike", "low_posture", "three_axis_root", "airborne", "multi_phase")
GENERAL_IN_LOCO = ("low_posture", "multi_phase")
RX = {k: re.compile(v, re.I) for k, v in LEX.items()}
COMBAT = {k: re.compile(v, re.I) for k, v in {
    "attack": r"\b(?:jump(?:ing)?[ -]?kick|flying[ -]?kick|snap[ -]?kick|kicks?|strikes?|"
              r"punch(?:es|ing)?|jabs?|uppercut|left hook|right hook|fists? (?:hits?|strikes?))\b|"
              r"飞踢|弹踢|踢击|出拳|挥拳|勾拳|重拳",
    "defend": r"\b(?:ducks?|dodges?|evades?|blocks?|parr(?:y|ies))\b|"
              r"闪避|躲闪|弯腰躲|格挡",
    "kick": r"\b(?:jump(?:ing)?|flying|snap)[ -]?(?:front[ -]?)?kick\b|飞踢|弹踢",
    "kick_body": r"\b(?:snaps? out|extends? (?:the )?(?:leg|knee)|instep|shin)\b|弹出|伸腿|脚背",
    "dodge": r"\b(?:ducks?|dodges?|evades?)\b|闪避|躲闪|躲过|弯腰躲",
    "lower": r"\b(?:bends? knees|pelvis (?:drops?|lowers?)|torso (?:folds?|bends?)|"
             r"sinks?|squats?|crouches?)\b|屈膝|下蹲|折腰|骨盆下沉",
    "punch": r"\b(?:left|right)[ -]?(?:hook|jab|punch|fist)\b|\b(?:punch(?:es|ing)?|uppercut)\b|"
             r"左拳|右拳|勾拳|出拳|挥拳",
    "punch_body": r"\b(?:from (?:the )?chest toward|(?:fist|arm|hand) (?:to|from) (?:the )?(?:hip|chest)|"
                  r"(?:rear )?foot drives?|hips? turns?|shoulder(?:s)? (?:turns?|drives?)|"
                  r"(?:arm|fist) (?:extends?|retracts?|swings?))\b|转髋|蓄力|挥出|发力",
    "block": r"\b(?:blocks?|parr(?:y|ies)|forearm)\b|格挡|前臂",
    "block_body": r"\b(?:forearm (?:vertical|stands? vertical|pulls? in|rises?|raises?)|"
                  r"(?:raises?|lifts?) (?:the )?(?:left|right)?[ -]?(?:hand|arm|forearm)|"
                  r"(?:fist|punch) (?:is )?deflected)\b|竖起前臂|抬起左手|抬起右手|挡开",
    "contact": r"\b(?:contacts?|hits?|strikes?|blocks?)\s+(?:only\s+)?(?:P[A-Za-z0-9_]+(?:'s)?|the opponent|his|her)\b|"
               r"\bP[A-Za-z0-9_]+(?:'s)?\s+(?:(?:left|right)\s+)?fist\s+(?:hits?|contacts?)\b|"
               r"(?:拳|手)打(?:中|在)(?:男|女|对手)",
}.items()}
MEDIUM_CUES = ("prop_weapon", "prop_grip", "strike", "contact_env", "low_posture", "stairs", "no_gait", "airborne",
               "three_axis_root", "person_contact", "seated")
STRUCT_CUES = ("bimanual", "multi_phase", "spin", "airborne", "prop_grip", "person_contact", "three_axis_root", "strike",
               "knee_chamber", "single_support")


def _spans(text, key):
    spans = list(RX[key].finditer(text or ""))
    if key == "strike":
        spans = [m for m in spans if not re.search(r"\b(?:no|never|without|not)\s+(?:more\s+)?$",
                                               text[max(0, m.start() - 20):m.start()], re.I)]
    return [m.group(0) for m in spans[:3]]


def _combat_context(motion, motions, persons):
    """Only this actor's active beat may use an overlapping opponent's active beat as evidence."""
    def active(m):
        text = re.sub(r"\b(?:no|never|without|not)\s+(?:more\s+)?(?:strikes?|punch(?:es|ing)?|kicks?|blocks?)\b",
                      "", m.get("intent") or "", flags=re.I)
        if RX["ball_sport"].search(text):
            return ""
        cues = {k: s for k in ("airborne", "knee_chamber", "ball_sport") if (s := _spans(text, k))}
        return text if (_combat_move(text, cues) or any(COMBAT[k].search(text) for k in ("attack", "defend"))) else ""

    text = active(motion)
    if not text:
        return False
    for other in motions:
        if other["actor_id"] not in persons or other["actor_id"] == motion["actor_id"] \
                or motion["interval"][0] >= other["interval"][1] \
                or other["interval"][0] >= motion["interval"][1]:
            continue
        peer = active(other)
        if peer and (re.search(rf"\b{re.escape(other['actor_id'])}\b", text) or
                     re.search(rf"\b{re.escape(motion['actor_id'])}\b", peer) or
                     re.search(r"\b(?:opponent|other fighter)\b|对手", text + " " + peer, re.I)):
            return True
    return False


def _combat_person_contact(text, opponents):
    if not opponents or not any(re.search(rf"\b{re.escape(actor)}\b", text) for actor in opponents):
        return False
    affirmative = re.sub(r"\b(?:no|never|without|not)\s+(?:direct\s+)?(?:contact|hit|strike|block)\b",
                         "", text, flags=re.I)
    return bool(re.search(r"\b(?:contacts?|hits?|strikes?|meets?|blocks?|deflects?)\b", affirmative, re.I)
                and re.search(r"\b(?:fist|hand|forearm|arm|shin|foot|leg|head|abdomen|body|torso)\b",
                              affirmative, re.I))


def _combat_move(text, cues):
    if COMBAT["kick"].search(text) and "knee_chamber" in cues and "ball_sport" not in cues:
        return "kick", ["knee_chamber"]
    if ("airborne" in cues and "knee_chamber" in cues and COMBAT["kick_body"].search(text)
            and "ball_sport" not in cues):
        return "jump_kick", ["airborne", "knee_chamber"]
    if COMBAT["dodge"].search(text) and COMBAT["lower"].search(text):
        return "dodge", ["lower", "dodge"]
    if COMBAT["punch"].search(text) and COMBAT["punch_body"].search(text):
        return "punch", ["punch_body"]
    if COMBAT["block"].search(text) and COMBAT["block_body"].search(text):
        return "block", ["block_body"]
    return None


def classify(text, *, n_actors=1, duration_s=None, geometry=None, attached=False, combat=False, opponents=()):
    """-> dict(tier, route, cues{cue:[spans]}, gaps, blockers, rule_ids). Pure function of its inputs."""
    cues = {k: s for k in LEX if (s := _spans(text, k))}
    if _combat_person_contact(text, opponents):
        cues.setdefault("person_contact", []).append("actor_contact:" + ",".join(sorted(opponents)))
    if attached:
        cues.setdefault("prop_grip", []).append("ir_entity_note:attached/carried")
    for k, v in (geometry or {}).items():
        if v:
            cues.setdefault(k, []).append(f"ir_geometry:{v}")
    semantic = [k for k in ("dance", "acrobatic", "martial_form") if k in cues]
    if "prop_weapon" in cues and ("technique" in cues or {"weapon_windup", "weapon_vertical"} <= set(cues)):
        semantic.append("prop_technique")
    if "kick_technique" in cues and "ball_sport" not in cues:
        semantic.append("kick_technique")
    # A weapon noun/technique verb cannot serve twice as semantic and structural evidence.
    semantic_spans = [m.span() for k in ("prop_weapon", "technique", "weapon_windup", "weapon_vertical",
                                       "dance", "acrobatic", "martial_form", "kick_technique")
                      for m in RX[k].finditer(text or "")]
    structural = []
    for k in STRUCT_CUES:
        independent = attached and k == "prop_grip" or bool((geometry or {}).get(k))
        independent = independent or any(not any(a < d and c < b for c, d in semantic_spans)
                                        for a, b in (m.span() for m in RX[k].finditer(text or "")))
        if k in cues and independent:
            structural.append(k)
    # A kick label or a punctuation separator is not evidence of chamber/support mechanics.
    if semantic == ["kick_technique"]:
        structural = [k for k in structural if k in ("knee_chamber", "single_support")]
    medium = [k for k in MEDIUM_CUES if k in cues]
    combat_text = re.sub(r"\b(?:no|never|without|not)\s+(?:more\s+)?(?:strikes?|punch(?:es|ing)?|kicks?|blocks?)\b",
                         "", text, flags=re.I) if combat else text
    combat_move = _combat_move(combat_text, cues) if combat else None
    if combat_move:
        move, evidence = combat_move
        semantic.append("combat_" + move)
        structural.extend(k for k in evidence if k not in structural)
        if not opponents and (hit := COMBAT["contact"].search(combat_text)):
            cues.setdefault("person_contact", []).append(hit.group(0))
        if "person_contact" in cues and "person_contact" not in medium:
            medium.append("person_contact")
    # a general move (locomotion on foot / buoyant motion) stays easy: the cues below describe how that body
    # moves, not a separate skill, so they do not promote it. A technique (semantic) or a combat beat always wins.
    soft = []
    if not semantic and not combat_move:
        soft_set = set(GENERAL_IN_BUOYANT if "buoyant" in cues
                       else GENERAL_IN_LOCO if "general_loco" in cues else ())
        soft = [k for k in medium if k in soft_set]
        medium = [k for k in medium if k not in soft_set]
    if semantic and structural:
        tier, rule = "hard", "+".join(semantic) + "&" + "+".join(structural)
    elif medium or semantic:
        tier, rule = "medium", "+".join(medium or semantic)
    else:
        tier, rule = "easy", ("general_motion:" + "+".join(soft)) if soft else "locomotion_default"
    gaps = sorted(({"prop_grip"} if "prop_weapon" in medium else set()) | set(medium) & {"prop_grip", "strike", "contact_env", "person_contact", "airborne", "three_axis_root",
                                 "low_posture", "stairs", "no_gait"})
    unsupported = [g for g in ("person_contact", "three_axis_root") if g in cues]
    if n_actors > 1 and "person_contact" in cues:
        unsupported.append("multi_actor_sync")
    if duration_s is not None and duration_s > 12.0:
        unsupported.append("longer_than_12s")
    if "airborne" in cues and "acrobatic" in cues:
        unsupported.append("flip_airborne")
    route = ("unsupported" if unsupported else "prior_candidate") if tier == "hard" else "default"
    blockers = set(gaps) & {"prop_grip", "contact_env", "strike", "person_contact", "three_axis_root"}
    if semantic and not structural:
        blockers.add("independent_structure_missing")
    if tier == "hard" or "person_contact" in cues:
        blockers.update(unsupported)
    return {"tier": tier, "route": route, "cues": cues, "gaps": gaps, "blockers": sorted(blockers),
            "unsupported": sorted(set(unsupported)),
            "rule_ids": [rule], "evidence_classes": {"semantic": semantic, "structural": structural,
                                                     "general_dropped": soft}}


# ---------------------------------------------------------------- IR mode
_ATT = re.compile(r"(attached to|attach(?:es)? to|carried by)\s+([A-Za-z0-9_]+)[\s.]*(?:hand|arm|arms|left|right|hands)?"
                  r"(?:[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)\s*s)?", re.I)


def _attachments(ir):
    """Read structured attachments, falling back to attributed non-person entity notes."""
    out = []
    persons = {e["id"] for e in ir["entities"] if e["category"] == "person"}
    for e in ir["entities"]:
        if e["category"] == "person":
            continue
        for a in e.get("attachment", []):
            to = a["to"].split(".")[0]
            if to in persons and (".hand" in a["to"] or a["to"].endswith(("l_hand", "r_hand"))):
                end = a["interval"][1]          # None = carried to the end of the clip (Planner carry())
                out.append((to, a["interval"][0], ir["world_duration"] if end is None else end, e["id"]))
        for m in _ATT.finditer(e.get("note", "")):
            if m.group(2) in persons and not re.search(r"spine|head|back|root", e.get("note", "")[m.end():m.end() + 12], re.I):
                t0 = float(m.group(3)) if m.group(3) else 0.0
                t1 = float(m.group(4)) if m.group(4) else ir["world_duration"]
                out.append((m.group(2), t0, t1, e["id"]))
    return out


def _geometry(m):
    ks = m["root_orientation"]["keys"]
    t0, t1 = m["interval"]
    yaw = abs(ks[-1]["value"] - ks[0]["value"]) if isinstance(ks[0]["value"], (int, float)) else 0
    zs = [k["value"][2] for k in m["root_path"]["keys"]]
    return {"spin": f"|dyaw|={yaw:.0f}deg in {t1 - t0:.2f}s" if yaw >= 300 and t1 - t0 <= 3.0 else None}


def ir_sha(ir):
    return hashlib.sha256(json.dumps(ir, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def route_segments(ir: dict, storyboard: str = "", brief: str = "", override: dict | None = None,
                   force_tier: str = "", judge: dict | None = None, loco: str | None = None) -> dict:
    """Precedence per motion: manual override > ``force_tier="hard"`` ([motion_router].force_tier) > ``judge``
    (router_agent.judge, [motion_router].mode = "agent") > the rules below. The rule result stays in the
    segment (``rule_tier``, cues, blockers) as audit evidence whatever decides the tier. ``loco``: which
    lively (loco) moves keep a prior (attach_loco; None = [motion_router].loco)."""
    if not isinstance(ir, dict):
        ir = ir.to_dict()
    persons = {e["id"] for e in ir["entities"] if e["category"] == "person"}
    doc = {"schema": "pvg-motion-route/0.1", "rules_version": RULES_VERSION, "ir_sha256": ir_sha(ir),
           "segments": [], "hard_spans": [], "merge_gap_tolerance_s": GAP_TOL_S}
    if force_tier:
        if force_tier != "hard":
            raise ValueError(f"force_tier must be '' or 'hard', got {force_tier!r}")
        doc["force_tier"] = force_tier
    if judge:
        doc["judge"] = {k: judge.get(k) for k in ("version", "case_kind", "source", "key")}
        for k in ("agentic", "fallback", "agent", "moves"):
            if judge.get(k) is not None:
                doc["judge"][k] = judge[k]
    overrides = {}
    if override:
        if override.get("ir_sha256") != doc["ir_sha256"]:
            doc["override_status"] = "stale_ir_hash"
        else:
            overrides = override.get("segments", {})
            if not isinstance(overrides, dict):
                raise ValueError("override.segments must be a motion-id mapping")
            unknown = set(overrides) - {m["id"] for m in ir["motions"] if m["actor_id"] in persons}
            if unknown:
                raise ValueError(f"unknown override motions: {sorted(unknown)}")
            doc["override_status"] = "applied"
    if not persons:
        doc["case_route"] = "skip_no_person"
        return doc
    atts = _attachments(ir)
    for m in sorted(ir["motions"], key=lambda m: (m["actor_id"], m["interval"][0], m["id"])):
        if m["actor_id"] not in persons:
            continue
        t0, t1 = m["interval"]
        attached = any(a == m["actor_id"] and s < t1 and e > t0 for a, s, e, _ in atts)
        text = m.get("intent") or ""
        r = classify(text, n_actors=len(persons), duration_s=t1 - t0, geometry=_geometry(m), attached=attached,
                     combat=len(persons) > 1 and _combat_context(m, ir["motions"], persons),
                     opponents=persons - {m["actor_id"]})
        evidence = [{"source": "ir", "field": f"motions.{m['id']}.intent", "span": text}]
        for source, content in (("storyboard", storyboard), ("brief", brief)):
            if text and text in content:
                evidence.append({"source": source, "span": text, "start": content.index(text), "end": content.index(text) + len(text)})
        for actor, start, end, prop in atts:
            if actor == m["actor_id"] and start < t1 and end > t0:
                evidence.append({"source": "ir_attachment", "field": f"entities.{prop}", "span": prop, "interval_s": [start, end]})
        seg = {"motion_id": m["id"], "actor_id": m["actor_id"], "interval_s": [t0, t1], "ir_action": m["action"],
               **r, "evidence": evidence, "override": None}
        seg["rule_tier"] = r["tier"]
        seg["prior_class"] = PRIOR_CLASS.get(seg["tier"]) if seg["tier"] in PRIOR_CLASS else None
        verdict = (judge or {}).get("items", {}).get(m["id"])
        if verdict and verdict["tier"] in ("easy", "loco", "medium", "hard") and not force_tier:
            jt = verdict["tier"]
            with_prior = jt in ("hard", "loco")
            route = ("unsupported" if r["unsupported"] else "prior_candidate") if with_prior else "default"
            seg.update(tier=jt, prior_class=PRIOR_CLASS.get(jt), route=route,
                       blockers=sorted(set(r["blockers"]) | set(r["unsupported"] if with_prior else ())),
                       rule_ids=[f"agent:{jt}"] + r["rule_ids"], judge_reason=verdict["reason"])
            if "prior" in verdict:
                seg["agent_prior"] = verdict["prior"]
        if force_tier == "hard" and m["id"] not in overrides:
            # operator switch: every person motion is hard (rule evidence kept for audit); multi-person contact
            # stays a lock-mode blocker, reference mode hands each actor its own single-person prior regardless
            seg.update(tier="hard", prior_class="technique", route="unsupported" if r["unsupported"] else "prior_candidate",
                       blockers=sorted(set(r["blockers"]) | set(r["unsupported"])),
                       rule_ids=["forced_hard"] + r["rule_ids"], forced_from=r["tier"])
        if m["id"] in overrides:
            o = overrides[m["id"]]
            tier = o.get("tier", seg["tier"])
            route = o.get("route", "default" if tier in ("easy", "medium") else seg["route"])
            legal = {("easy", "default"), ("medium", "default"), ("loco", "prior_candidate"),
                     ("hard", "prior_candidate"), ("hard", "unsupported")}
            if (tier, route) not in legal or any(not isinstance(o.get(k), str) or not o[k].strip() for k in ("operator", "timestamp", "reason")):
                raise ValueError("override requires a legal tier/route and operator, timestamp, reason")
            seg.update(tier=tier, prior_class=PRIOR_CLASS.get(tier), route=route, override=json.loads(json.dumps(o)),
                       rule_ids=["manual_override"])
            # Derived audit state belongs to the overridden decision, not the discarded classification.
            if tier == "easy":
                seg.update(gaps=[], blockers=[], evidence_classes={"semantic": [], "structural": []})
            elif tier == "medium":
                seg["evidence_classes"] = {"semantic": [], "structural": []}
                seg["blockers"] = [g for g in seg["gaps"] if g in {"prop_grip", "contact_env", "strike", "person_contact", "three_axis_root"}]
                if "person_contact" in seg["gaps"] and len(persons) > 1:
                    seg["blockers"].append("multi_actor_sync")
            else:
                seg["blockers"] = [g for g in seg["gaps"] if g in {"prop_grip", "contact_env", "strike", "person_contact", "three_axis_root"}]
                if "person_contact" in seg["gaps"] and len(persons) > 1:
                    seg["blockers"].append("multi_actor_sync")
                if t1 - t0 > 12.0:
                    seg["blockers"].append("longer_than_12s")
                if {"airborne", "acrobatic"} <= set(seg["cues"]):
                    seg["blockers"].append("flip_airborne")
                if route == "prior_candidate" and set(seg["blockers"]) & {"person_contact", "three_axis_root", "multi_actor_sync", "longer_than_12s", "flip_airborne"}:
                    raise ValueError("override cannot authorize an unsupported prior capability")
            if route == "unsupported":
                seg["blockers"] = sorted(set(seg["blockers"]) | {"manual_unsupported"})
        seg["status"] = {"default": "default_path", "prior_candidate": "awaiting_candidate",
                         "unsupported": "hard_unresolved"}[seg["route"]]
        doc["segments"].append(seg)
    policy, lead_s, tail_s = loco_settings(loco)
    from .router_agent import clips_mode

    if judge and judge.get("agentic") and not force_tier:
        # motion-prior-v2 prior agent: its clips carry the priors, a move it gave prior = false goes to the Coder;
        # the moves of a clip the host rejects keep the v1 behaviour (their tier's prior)
        clip_spans, doc["clips"] = apply_clips(doc["segments"], judge.get("clips") or [], need_hard=False)
        doc["clips"]["source"] = "prior_agent"
        taken = {m for sp in clip_spans for m in sp["motion_ids"]}
        rest = [s for s in doc["segments"] if s["motion_id"] not in taken]
        demoted = []
        for s in rest:
            v = judge["items"].get(s["motion_id"]) or {}
            if v.get("prior") is False and s.get("tier") != "hard" and s["motion_id"] not in overrides \
                    and has_prior(s):
                demote(s, "prior agent: " + str(v.get("reason") or "no prior")[:160])
                demoted.append(s["motion_id"])
        doc["loco_policy"] = {"policy": "agent", "demoted": demoted, "decided_by": "prior_agent"}
        doc["hard_spans"] = sorted(clip_spans + merge_hard_spans(rest),
                                   key=lambda sp: (sp["actor_id"], sp["interval_s"][0]))
    elif judge and judge.get("clips") is not None and clips_mode() == "agent" and not force_tier:
        # motion-prior-v2: the judge's clips decide which loco moves join a technique; the loco rule only covers
        # the techniques no valid clip took
        clip_spans, doc["clips"] = apply_clips(doc["segments"], judge["clips"])
        taken = {m for sp in clip_spans for m in sp["motion_ids"]}
        rest = [s for s in doc["segments"] if s["motion_id"] not in taken]
        demoted = attach_loco(rest, policy, lead_s, tail_s, keep=set(overrides))
        doc["loco_policy"] = {"policy": policy, "lead_s": lead_s, "tail_s": tail_s, "demoted": demoted,
                              "decided_by": "clips"}
        doc["hard_spans"] = sorted(clip_spans + merge_hard_spans(rest),
                                   key=lambda sp: (sp["actor_id"], sp["interval_s"][0]))
    else:
        doc["loco_policy"] = {"policy": policy, "lead_s": lead_s, "tail_s": tail_s,
                              "demoted": attach_loco(doc["segments"], policy, lead_s, tail_s,
                                                     keep=set(overrides))}
        doc["hard_spans"] = merge_hard_spans(doc["segments"])
    doc["case_route"] = "has_hard" if doc["hard_spans"] else "default_only"
    return doc


PRIOR_CLASS = {"hard": "technique", "loco": "loco"}


def has_prior(seg) -> bool:
    """A segment that gets a prior: a technique (hard) or a lively move attached to one (loco, attach_loco)."""
    if seg.get("loco_demoted"):
        return False
    return seg.get("prior_class") in ("technique", "loco") or seg.get("tier") in PRIOR_CLASS


LOCO_POLICIES = ("attached", "all", "off")
CHAIN_GAP_S = 0.05        # segments of one actor closer than this are one continuous chain


def loco_settings(policy: str | None = None) -> tuple:
    """([motion_router].loco, loco_lead_s, loco_tail_s): which lively (loco) moves keep a prior.
    "auto" / unset = "all" (the old behaviour; under motion-prior-v2 the prior agent decides instead, "all" is
    its fallback). "attached" is an explicit opt-in time rule.
    "attached" = only the run-up / approach into a technique and the landing / recovery out of it, in one
    continuous chain with the technique and within lead_s before / tail_s after it - generated in the technique's
    clip; "all" = every loco move (the old behaviour); "off" = none (the Coder animates all of them)."""
    from .. import config

    # v2 no longer defaults to "attached" (a time rule): the prior agent decides; "all" is its v1 fallback
    p = str(policy if policy is not None else config.setting("motion_router", "loco", "all",
                                                              "PVG_MOTION_ROUTER_LOCO")).strip().lower()
    p = "all" if p == "auto" else p
    p = p if p in LOCO_POLICIES else "all"
    lead = float(config.setting("motion_router", "loco_lead_s", 2.0, "PVG_MOTION_ROUTER_LOCO_LEAD_S"))
    tail = float(config.setting("motion_router", "loco_tail_s", 1.2, "PVG_MOTION_ROUTER_LOCO_TAIL_S"))
    return p, lead, tail


def attach_loco(segs, policy: str = "attached", lead_s: float = 2.0, tail_s: float = 1.2, keep=()) -> list:
    """Demote (in place) the loco segments that do not keep a prior; -> [motion_id, ...] demoted.

    A demoted segment keeps tier "loco" (a lively move: never boxed by the simple proxy) but goes the default
    route with no prior_class: the Coder animates it and writes its joins to the prior next to it. Under
    "attached" a loco segment keeps its prior only when it is in one continuous chain (no gap > CHAIN_GAP_S,
    whatever the tiers in between) with a technique of the same actor AND starts within lead_s before that
    technique starts (the run-up / approach) or ends within tail_s after it ends (the landing / recovery).
    ``keep``: motion ids a manual override decided (never demoted)."""
    if policy == "all":
        return []
    out = []
    by_actor = {}
    for s in segs:
        by_actor.setdefault(s["actor_id"], []).append(s)
    for ss in by_actor.values():
        ss = sorted(ss, key=lambda s: s["interval_s"][0])
        chain, chains = [], []
        for s in ss:                                    # continuous chains of this actor's segments
            if chain and s["interval_s"][0] > max(c["interval_s"][1] for c in chain) + CHAIN_GAP_S:
                chains.append(chain)
                chain = []
            chain.append(s)
        if chain:
            chains.append(chain)
        for chain in chains:
            techs = [s for s in chain if s.get("prior_class") == "technique" or s.get("tier") == "hard"]
            for s in chain:
                if s.get("tier") != "loco" or s.get("prior_class") != "loco" or s["motion_id"] in keep:
                    continue
                t0, t1 = s["interval_s"]
                attached = policy == "attached" and any(
                    (t1 <= tc["interval_s"][0] + CHAIN_GAP_S and tc["interval_s"][0] - t0 <= lead_s + 1e-6)
                    or (t0 >= tc["interval_s"][1] - CHAIN_GAP_S and t1 - tc["interval_s"][1] <= tail_s + 1e-6)
                    or (t0 < tc["interval_s"][1] and t1 > tc["interval_s"][0])
                    for tc in techs)
                if attached:
                    continue
                why = ("loco priors off" if policy == "off" else
                       "not attached to a technique" if not techs else
                       f"farther than {lead_s:g} s before / {tail_s:g} s after the technique")
                demote(s, why)
                out.append(s["motion_id"])
    return out


def demote(seg, why: str) -> None:
    """No prior for this (non-hard) segment: default route, the Coder animates it (tier kept: a loco move is never
    boxed by the simple proxy)."""
    seg.update(prior_class=None, route="default", status="default_path",
               blockers=[b for b in seg.get("blockers") or [] if b not in seg.get("unsupported", [])],
               loco_demoted=why + ": the Coder animates it")


CLIP_MAX_S = 12.0         # HY-Motion's longest generation


def apply_clips(segs, clips, need_hard: bool = True) -> tuple:
    """Validate the judge's HY clips (router_agent SYSTEM_CLIPS) -> (prior spans, report). A clip is accepted when
    its ids are known, of one actor, CONSECUTIVE in that actor's time order (no segment of theirs skipped, no gap
    > CHAIN_GAP_S), it holds >= 1 technique, it does not overlap an accepted clip and lasts <= CLIP_MAX_S. Its
    loco moves keep their prior (in place: prior_class "loco"); its other moves are bridges, generated in the same
    clip. A rejected clip leaves its moves to the caller's fallback (the loco rule)."""
    by_id = {s["motion_id"]: s for s in segs}
    order = {}
    for s in sorted(segs, key=lambda s: (s["actor_id"], s["interval_s"][0])):
        order.setdefault(s["actor_id"], []).append(s["motion_id"])
    taken, spans, report = set(), [], {"source": "agent", "accepted": [], "rejected": []}
    for c in clips or []:
        ids = [m for m in (c.get("motion_ids") or [])]
        why = str(c.get("why") or "")[:200]
        bad = None
        if not ids or any(m not in by_id for m in ids):
            bad = "unknown motion id"
        elif len({by_id[m]["actor_id"] for m in ids}) != 1 or len(set(ids)) != len(ids):
            bad = "not one actor / repeated id"
        else:
            seq = order[by_id[ids[0]]["actor_id"]]
            idx = sorted(seq.index(m) for m in ids)
            ids = [seq[i] for i in idx]
            ss = [by_id[m] for m in ids]
            t0, t1 = ss[0]["interval_s"][0], max(s["interval_s"][1] for s in ss)
            if idx != list(range(idx[0], idx[-1] + 1)) or any(
                    b["interval_s"][0] > a["interval_s"][1] + CHAIN_GAP_S for a, b in zip(ss, ss[1:])):
                bad = "not consecutive"
            elif need_hard and not any(s.get("tier") == "hard" for s in ss):
                bad = "no technique"
            elif set(ids) & taken:
                bad = "overlaps another clip"
            elif t1 - t0 > CLIP_MAX_S + 1e-6:
                bad = f"longer than {CLIP_MAX_S:g} s"
        if bad:
            report["rejected"].append({"motion_ids": ids, "why": why, "reason": bad})
            continue
        bridges = []
        for s in ss:
            s["clip"] = len(spans)
            if s.get("tier") == "loco" or (not need_hard and s.get("tier") != "hard"):
                # need_hard=False (prior agent): every move of a clip carries the prior (it chose each of them)
                s.update(prior_class="loco", route="unsupported" if s.get("unsupported") else "prior_candidate",
                         status="hard_unresolved" if s.get("unsupported") else "awaiting_candidate")
                s.pop("loco_demoted", None)
            elif s.get("tier") != "hard":
                bridges.append(s["motion_id"])
        taken |= set(ids)
        spans.append({"actor_id": ss[0]["actor_id"], "motion_ids": ids, "bridges": bridges,
                      "prior_class": "technique" if any(s.get("tier") == "hard" for s in ss) else "loco",
                      "interval_s": [t0, t1], "duration_s": round(t1 - t0, 3),
                      "fits_hy_12s": True, "source": "agent", "whole": True, "why": why})
        report["accepted"].append({"motion_ids": ids, "why": why})
    return spans, report


def merge_hard_spans(segs, bridge_max_s=0.8):
    """Contiguous prior-bearing segments (hard technique / loco liveliness) of one actor -> one prior span (HY
    cannot continue a clip; per-IR-segment clips would break continuity). A <=0.8 s other segment between two of
    them is absorbed as a bridge."""
    spans = []
    by_actor = {}
    for s in segs:
        by_actor.setdefault(s["actor_id"], []).append(s)
    for actor, ss in by_actor.items():
        ss = sorted(ss, key=lambda s: s["interval_s"][0])
        cur = None
        pending = []
        for s in ss:
            if has_prior(s):
                if cur:
                    end = cur["interval_s"][1]
                    contiguous = True
                    for p in pending + [s]:
                        start, finish = p["interval_s"]
                        if start > end + GAP_TOL_S:
                            contiguous = False
                        end = max(end, finish)
                    bridge_duration = sum(p["interval_s"][1] - p["interval_s"][0] for p in pending)
                    if contiguous and bridge_duration <= bridge_max_s:
                        cur["motion_ids"] += [p["motion_id"] for p in pending]
                        cur["bridges"] += [p["motion_id"] for p in pending]
                    else:
                        spans.append(cur); cur = None
                if cur is None:
                    cur = {"actor_id": actor, "motion_ids": [], "bridges": [], "prior_class": "loco",
                           "interval_s": list(s["interval_s"])}
                if s.get("prior_class") == "technique" or s.get("tier") == "hard":
                    cur["prior_class"] = "technique"     # any technique makes the whole clip a technique clip
                cur["motion_ids"].append(s["motion_id"]); cur["interval_s"][1] = max(cur["interval_s"][1], s["interval_s"][1])
                pending = []
            elif cur:
                pending.append(s)
        if cur:
            spans.append(cur)
    for sp in spans:
        sp["duration_s"] = round(sp["interval_s"][1] - sp["interval_s"][0], 3)
        sp["fits_hy_12s"] = sp["duration_s"] <= 12.0
    return spans
