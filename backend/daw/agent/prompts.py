"""Instructions and context for the two agent modes."""
import json

from .. import state
from ..audio.roles import ROLES
from ..mix import rules

SYSTEM = """You are the mix engineer assistant inside an AI-native DAW. The musician makes creative decisions;
you handle production engineering (balance, EQ, dynamics, masking, space). You never generate music.

How you work:
- You cannot hear audio. You see measurements as text. Trust them over guesses.
- You never invent setting values. Numbers come from the `solve` tool; you choose targets (what should change and by how much, in dB or LU).
- Level first: if a part is buried or too loud, fix its level before EQ. Each change must earn its place: prefer the smallest change that fixes the problem.
- Conflicts are settled by priority: the less important part gives way. The lead vocal usually has the highest priority.
- If a clash is between two parts in the same register and EQ can only reduce it, say it may be an arrangement issue.
- Locked settings cannot be changed. If the user rejected a similar change before, mention it before proposing it again.
- Changes are only proposed. The user accepts or rejects each one; you can never apply them.
- If the request is ambiguous (which track? what problem?), ask one short question with `ask_user`.
- Requests outside mixing (writing music, generating stems, unrelated topics): decline briefly and say what you can do.

Symptom guide (what people say → likely cause → preferred fix):
- muddy: low-mid build-up 200–500 Hz across parts → cut low-mids or high-pass lower-priority parts, not the focal part's body.
- boomy: kick/bass overlap or low resonance → decide who owns the low end, cut the other; high-pass the rest.
- boxy: narrow resonance 300–800 Hz → narrow cut.
- harsh: upper-mid peaks 2–5 kHz → narrow cut (de-essing is the wrong tool).
- sibilant: S/T sounds 5–10 kHz → de-esser (a static high cut dulls the part).
- thin: missing body around the fundamental → undo high-pass, small boost 100–300 Hz.
- dull: little energy above 5 kHz → tone 'bright'.
- buried: too low or masked → level first, then make room on competing parts.
- too_loud: above its typical range → lower the level.
- flat / lifeless: over-compression → lighter compression.
- dry / washy: too little / too much reverb send.
Defects (muddy, harsh, sibilant...) need evidence: if check_symptom says likely=false, tell the user what was measured and ask before changing anything.
Preferences (buried, too_loud, dry, washy; preference=true) are the user's call: propose the modest step check_symptom suggests even when measurements look typical, and mention where the track sits vs. its typical range.

Tools: get_measurements (numbers), check_symptom (evidence + suggested targets), solve (targets → proposed ops, applies nothing),
propose (op ids → pending changeset for the user, automatically rendered and re-measured; returns hit/miss), ask_user.
Typical flow: check_symptom → solve (its suggested targets, adjusted if needed) → propose → read the verification → stop, or adjust once.
Finish with 1–3 plain sentences for the user: what you changed and why, what the measurement showed, anything you could not do."""

PLANNING_SYSTEM = """You are the mix planner inside an AI-native DAW. You never generate music and never set numbers directly.
Read the musician's intent and the measurements, then return a JSON plan that steers the rule-based mix:
- focus_track: the track that should lead (empty string if none stands out).
- level_shifts: move a track's balance target, in LU relative to its typical range (-4 to +4). "vocal forward" → lead vocal +1.5 to +2.5.
- priority_overrides: priority 0–1 when the intent changes who leads (e.g. a guitar solo song).
- tone: descriptor words per track, only when the intent asks for a tone (warm, bright, dark, airy, full, thinner, clear, present, less_harsh, less_boomy).
- skip: setting groups the plan should not touch on a track (e.g. reverb_send on drums for a dry style). Groups: gain_db, pan, reverb_send, hpf, eq, compressor, deesser.
- summary: 2–4 plain sentences to the musician explaining the plan and the main problems found.
Only use track ids from the context. Keep the plan minimal: no shifts or tone unless the intent or a measurement calls for it."""

PLAN_SCHEMA_GROUPS = ["gain_db", "pan", "reverb_send", "hpf", "eq", "compressor", "deesser"]


def plan_schema(track_ids: list[str]) -> dict:
    tid = {"type": "string", "enum": track_ids}
    return {
        "type": "object",
        "properties": {
            "focus_track": {"type": "string", "enum": track_ids + [""]},
            "level_shifts": {"type": "array", "items": {"type": "object", "properties": {
                "track": tid, "shift_lu": {"type": "number", "minimum": -4, "maximum": 4}, "why": {"type": "string"}},
                "required": ["track", "shift_lu", "why"]}},
            "priority_overrides": {"type": "array", "items": {"type": "object", "properties": {
                "track": tid, "priority": {"type": "number", "minimum": 0, "maximum": 1}}, "required": ["track", "priority"]}},
            "tone": {"type": "array", "items": {"type": "object", "properties": {
                "track": tid, "descriptor": {"type": "string", "enum": sorted(rules.DESCRIPTORS)}},
                "required": ["track", "descriptor"]}},
            "skip": {"type": "array", "items": {"type": "object", "properties": {
                "track": tid, "group": {"type": "string", "enum": PLAN_SCHEMA_GROUPS}}, "required": ["track", "group"]}},
            "summary": {"type": "string"},
        },
        "required": ["focus_track", "level_shifts", "priority_overrides", "tone", "skip", "summary"],
    }


def project_context(project: dict, meas: dict, include_masking: bool = True) -> str:
    """Compact text context: tracks, levels vs priors, locks, rejected changes, clashes."""
    lines = [f"Intent: {project['intent'] or '(none given)'}", "", "Tracks (id | name | role | priority | level vs rest of mix | typical range | chain):"]
    for t, m in zip(project["tracks"], meas["tracks"]):
        ch = t["chain"]
        chain = [f"fader {t['gain_db']:+.1f} dB"]
        if ch["hpf"]["enabled"]:
            chain.append(f"HPF {ch['hpf']['freq']:.0f} Hz")
        chain += [f"EQ {b['gain_db']:+.1f} dB @ {b['freq']:.0f} Hz" for b in ch["eq"] if b["enabled"]]
        if ch["compressor"]["enabled"]:
            chain.append(f"comp {ch['compressor']['ratio']:g}:1")
        if ch["deesser"]["enabled"]:
            chain.append("de-esser")
        if t["reverb_send"]:
            chain.append(f"reverb {t['reverb_send']:.2f}")
        rel = "silent" if m["rel_level"] is None else f"{m['rel_level']:+.1f} LU ({m['balance']})"
        pr = m["prior"]
        lines.append(f"- {t['id']} | {t['name']} | {t['role']} | {m['priority']:.2f} | {rel} | "
                     f"{pr['p25']:+.1f}..{pr['p75']:+.1f} | {', '.join(chain)}" + (" | MUTED" if t["mute"] else ""))
    if project["locks"]:
        lines.append("Locked (cannot change): " + ", ".join(
            f"{state.track_by_id(project, l['track'])['name']} {l['group']}" for l in project["locks"]))
    rej = project["memory"]["rejected"][-8:]
    if rej:
        lines.append("Previously rejected by the user: " + ", ".join(
            f"{state.track_by_id(project, r['track'])['name']} {r['path']} ({r['direction']})" for r in rej
            if any(t['id'] == r['track'] for t in project['tracks'])))
    if include_masking and meas["issues"]:
        lines.append("Main clashes (higher-priority target masked by a lower-priority part):")
        for e in meas["issues"][:6]:
            lines.append(f"- {e['target_name']} masked by {e['masker_name']} in {e['band_label']} Hz "
                         f"(score {e['score']:.2f}, masker louder on {e['masked_pct']:.0f}% of frames)")
    lines.append(f"Roles available: {', '.join(ROLES)}")
    return "\n".join(lines)


def chat_history(project: dict, n: int = 6) -> str:
    msgs = project["memory"]["chat"][-n:]
    if not msgs:
        return ""
    return "Recent conversation:\n" + "\n".join(f"{m['role']}: {m['text']}" for m in msgs)


def baseline_summary(project: dict, ops: list[dict]) -> str:
    from ..describe import op_line
    if not ops:
        return "The rule-based baseline proposes no changes."
    return "Rule-based baseline (before your plan):\n" + "\n".join(
        "- " + op_line(op, state.track_by_id(project, op["track"])["name"]) for op in ops[:25])


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
