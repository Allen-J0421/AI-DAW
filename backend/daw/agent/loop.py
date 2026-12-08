"""The agent's two modes (DAW_build_plan.md §6).

Planning mode (automix, new track): no tools. Code builds the context; the LLM returns a
JSON plan (focus, level shifts, priorities, tone, skips); the rules + solver build the ops.
Instruction mode ("the vocal sounds harsh"): a tool loop over the five tools.

Without a Gemini key both modes fall back to deterministic keyword handling, which is
also the rules-only baseline for evaluation. Every run writes a trace.
"""
import re

from .. import config, engine, progress, state
from ..describe import op_line
from ..mix import rules
from . import llm, prompts
from .tools import Session, specs
from .trace import Trace


# ---------- planning mode ----------

def plan_mix(project: dict, trigger: str = "automix", scope: list[str] | None = None) -> dict:
    n = len(scope) if scope else len(project["tracks"])
    progress.step(f"Measuring {n} track{'s' if n != 1 else ''}: loudness, tone, dynamics and masking")
    meas = engine.measurements(project)
    use_llm = llm.available()
    model = config.GEMINI_PLANNER_MODEL if use_llm else "rules-only"
    trace = Trace(project["id"], "planning", model, project["intent"])
    progress.step("Applying mixing rules to the measurements")
    base_ops, _ = rules.baseline(project, scope=scope)
    progress.step(f"Rules suggest {len(base_ops)} starting change{'s' if len(base_ops) != 1 else ''}", kind="detail")
    trace.event("baseline", ops=[op_line(o, state.track_by_id(project, o["track"])["name"]) for o in base_ops])

    plan, llm_failed = None, ""
    if use_llm:
        prompt = prompts.project_context(project, meas) + "\n\n" + prompts.baseline_summary(project, base_ops)
        if scope:
            prompt += "\n\nScope: only these new or changed tracks may be adjusted (plus room on parts they clash with): " \
                      + ", ".join(state.track_by_id(project, t)["name"] for t in scope)
        trace.event("llm_request", system=prompts.PLANNING_SYSTEM, prompt=prompt)
        progress.step(f"Asking Gemini ({model}) to plan the mix" + (f" for \"{project['intent']}\"" if project["intent"] else ""))
        try:
            plan, resp = llm.generate_json(model, prompts.PLANNING_SYSTEM, prompt,
                                           prompts.plan_schema([t["id"] for t in project["tracks"]]))
            trace.usage(resp.usage_metadata)
            trace.event("llm_response", plan=plan)
            if plan.get("summary"):
                progress.step(plan["summary"], kind="thought")
        except Exception as exc:  # network, quota, schema: fall back to rules, but record it
            trace.event("llm_error", error=f"{type(exc).__name__}: {exc}")
            progress.step(f"Gemini failed ({type(exc).__name__}), so falling back to the rule-based plan", kind="detail")
            plan, llm_failed = None, f"{getattr(exc, 'code', '') or type(exc).__name__}"
    if plan is None:
        if not use_llm:
            progress.step("Planning with the rule-based assistant" + (f" for \"{project['intent']}\"" if project["intent"] else ""))
        plan = fallback_plan(project)
        if use_llm:
            plan["summary"] = (f"Gemini was unavailable ({llm_failed}), so this is the rule-based mix. "
                               + plan["summary"].replace("Rule-based mix (no LLM): ", ""))
        trace.event("fallback_plan", plan=plan)

    ids = {t["id"] for t in project["tracks"]}
    shifts = {s["track"]: float(s["shift_lu"]) for s in plan.get("level_shifts", []) if s.get("track") in ids}
    overrides = {o["track"]: float(o["priority"]) for o in plan.get("priority_overrides", []) if o.get("track") in ids}
    if plan.get("focus_track") in ids:
        overrides[plan["focus_track"]] = 1.0
    tone = [x for x in plan.get("tone", []) if x.get("track") in ids]
    skip = {(s["track"], s["group"]) for s in plan.get("skip", []) if s.get("track") in ids}

    progress.step("Turning the plan into concrete settings")
    ops, skipped = rules.baseline(project, scope=scope, shifts=shifts, priority_overrides=overrides, tone=tone)
    ops = [op for op in ops if (op["track"], state.group_of(op["path"])) not in skip]
    trace.event("rules", ops=[op_line(o, state.track_by_id(project, o["track"])["name"]) for o in ops],
                skipped=[s.get("reason") for s in skipped])
    if scope:
        title = "New track: " + ", ".join(state.track_by_id(project, t)["name"] for t in scope)
    else:
        title = "Mix proposal" + (f" — {project['intent']}" if project["intent"] else "")
    cs = engine.propose(project, ops, author="ai", trigger=trigger, title=title[:90], mode="auto",
                        summary=plan.get("summary", ""))
    cs["blocked"] += [{"op": s["op"], "reason": s["reason"]} for s in skipped if "op" in s]
    cs["trace_id"] = trace.id
    trace.event("propose", changeset=cs["id"], ops=len(cs["ops"]),
                verification=[{k: v[k] for k in ("track_name", "metric", "measured", "hit")} for v in cs["verification"]],
                blocked=[b["reason"] for b in cs["blocked"]])
    trace.finish({"status": "proposed", "changeset": cs["id"], "ops": len(cs["ops"])})
    return cs


_SHIFT_PHRASES = [
    (r"vocals? (forward|up front|upfront|louder|on top|front)|(forward|loud|upfront) vocals?|vocal[- ]forward", "lead_vocal", 2.0),
    (r"vocals? (back|tucked|quieter|down|in the mix)|(tucked|quiet) vocals?", "lead_vocal", -1.5),
    (r"(more|big|heavy|fat) bass|bass[- ]heavy|bass (up|louder)", "bass", 2.0),
    (r"(less|lighter) bass|bass (down|quieter)", "bass", -2.0),
    (r"(big|punchy|loud) drums|drums? (up|louder|forward)", "drums", 1.5),
    (r"guitars? (up|louder|forward)|(loud|big) guitars?", "electric_guitar", 1.5),
]


def fallback_plan(project: dict) -> dict:
    """Keyword reading of the intent (used without an LLM)."""
    text = (project["intent"] or "").lower()
    shifts, notes = [], []
    for pattern, role, amount in _SHIFT_PHRASES:
        if re.search(pattern, text):
            for t in project["tracks"]:
                if t["role"] == role or (role == "drums" and t["role"] in ("kick", "snare")):
                    shifts.append({"track": t["id"], "shift_lu": amount, "why": f"intent: '{pattern}'"})
                    notes.append(f"{t['name']} {amount:+.1f} LU")
    tone = []
    for word in ("warm", "bright", "dark", "airy"):
        if word in text:
            tone += [{"track": t["id"], "descriptor": word} for t in project["tracks"] if t["role"] == "lead_vocal"]
    summary = "Rule-based mix (no LLM): high-pass, dynamics and clash fixes in priority order, then balance to measured ranges."
    if notes:
        summary += " From your intent: " + ", ".join(notes) + "."
    return {"focus_track": "", "level_shifts": shifts, "priority_overrides": [], "tone": tone, "skip": [],
            "summary": summary}


# ---------- instruction mode ----------

def instruct(project: dict, message: str) -> dict:
    project["memory"]["chat"].append({"role": "user", "text": message, "at": state.now()})
    use_llm = llm.available()
    trace = Trace(project["id"], "instruction", config.GEMINI_MODEL if use_llm else "rules-only", message)
    session = Session(project, "instruction")
    progress.step("Reading your message")
    if use_llm:
        try:
            reply = _llm_loop(session, message, trace)
        except LLMFailed as exc:
            trace.event("fallback", note=f"Gemini unavailable ({exc}); rule-based handling")
            reply = f"(Gemini is unavailable right now — {exc} — so I used the rule-based assistant.) " \
                    + _fallback_instruction(session, message, trace)
    else:
        reply = _fallback_instruction(session, message, trace)
    cs_id = session.changeset_id
    if cs_id:
        project["changesets"][cs_id]["trace_id"] = trace.id
    progress.step("Writing the reply")
    project["memory"]["chat"].append({"role": "assistant", "text": reply, "at": state.now(), "changeset_id": cs_id,
                                      "question": session.question, "trace_id": trace.id,
                                      "steps": progress.current_steps()})
    trace.finish({"status": "question" if session.question else "proposed" if cs_id else "replied",
                  "changeset": cs_id, "reply": reply})
    return {"reply": reply, "changeset_id": cs_id, "question": session.question, "trace_id": trace.id}


class LLMFailed(Exception):
    pass


def _text_of(resp) -> str:
    try:
        parts = resp.candidates[0].content.parts or []
    except (AttributeError, IndexError, TypeError):
        return ""
    return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)).strip()


def _llm_loop(session: Session, message: str, trace: Trace) -> str:
    project = session.project
    progress.step(f"Measuring the mix ({len(project['tracks'])} tracks)")
    meas = engine.measurements(project)
    context = prompts.project_context(project, meas)
    history = prompts.chat_history(project, 7)
    first = f"{context}\n\n{history}\n\nUser instruction: {message}"
    trace.event("llm_request", system=prompts.SYSTEM, prompt=first)
    contents = [llm.user_text(first)]
    tools = llm.tool_declarations(specs(project))
    mode = "VALIDATED"
    for step in range(config.AGENT_MAX_STEPS):
        progress.step(f"Asking Gemini what to do" + (f" (step {step + 1})" if step else ""))
        try:
            resp = llm.generate_with_tools(config.GEMINI_MODEL, prompts.SYSTEM, contents, tools, mode)
        except Exception as exc:
            trace.event("llm_error", step=step, mode=mode, error=f"{type(exc).__name__}: {exc}")
            timed_out = "timeout" in f"{type(exc).__name__} {exc}".lower()
            if mode == "VALIDATED" and not timed_out:
                mode = "AUTO"
                continue
            if not session.changeset_id:
                raise LLMFailed(f"no answer within {config.LLM_TIMEOUT_S:.0f} s" if timed_out
                                else str(getattr(exc, "code", "") or type(exc).__name__))
            return f"The model call failed ({type(exc).__name__}) after proposing changes; review them in Changes."
        trace.usage(resp.usage_metadata)
        calls = list(resp.function_calls or [])
        text = _text_of(resp)
        trace.event("llm_response", step=step, text=text, calls=[{"name": c.name, "args": dict(c.args or {})} for c in calls])
        if text and calls:
            progress.step(text, kind="thought")
        if not calls:
            return text or "Done."
        contents.append(resp.candidates[0].content)
        results = []
        for c in calls:
            args = dict(c.args or {})
            out = session.call(c.name, args)
            trace.event("tool", name=c.name, args=args, result=out)
            results.append((c.name, getattr(c, "id", None), out))
        contents.append(llm.function_responses(results))
        if session.question:
            return session.question["question"]
    trace.event("stopped", reason=f"step limit {config.AGENT_MAX_STEPS}")
    return (f"I stopped after {config.AGENT_MAX_STEPS} steps without finishing."
            + (" A partial proposal is waiting for your review." if session.changeset_id else ""))


SYMPTOM_WORDS = [
    (r"harsh|shrill|piercing|brittle|edgy", "harsh"), (r"sibilan|essy|\besses\b|\bs+es\b|s sounds|hissy|sharp s", "sibilant"),
    (r"mudd|\bmud\b|murky|cloudy", "muddy"), (r"boom|woofy|tubby", "boomy"), (r"box|honky|cardboard", "boxy"),
    (r"\bthin\b|weak body|no body", "thin"), (r"dull|lifeless top|muffled|\bdark\b", "dull"),
    (r"buried|can'?t hear|lost|too quiet|louder|more of|bring up|turn up", "buried"),
    (r"too loud|quieter|less of|turn down|bring down|sticks out", "too_loud"),
    (r"flat|squashed|over-?compress|no dynamics", "flat"), (r"\bdry\b|too close|no space", "dry"),
    (r"washy|too wet|too much reverb|distant", "washy"),
]
ROLE_WORDS = [
    (r"vocal|vox|singer|voice", "lead_vocal"), (r"backing|harmon", "backing_vocal"), (r"kick", "kick"),
    (r"snare", "snare"), (r"drum|kit|beat", "drums"), (r"bass", "bass"), (r"guitar|gtr", "electric_guitar"),
    (r"acoustic", "acoustic_guitar"), (r"piano|keys|organ", "keys"), (r"pad", "synth_pad"),
    (r"synth|lead", "synth_lead"), (r"string|violin|cello", "strings"),
]
OUT_OF_SCOPE = (r"\b(write|compose|generate)\b"
                r"|\b(make|create|add|record)\b( me)? (a|an|some|new|another)( new)? "
                r"(song|melody|beat|chorus|verse|bassline|bass line|chords?|drum part|part|track|lyrics)\b")


def _fallback_instruction(session: Session, message: str, trace: Trace) -> str:
    project, text = session.project, message.lower()
    trace.event("fallback", note="no LLM: keyword mapping of symptom and track")
    if re.search(OUT_OF_SCOPE, text):
        return "I only do mixing and production engineering, not writing or generating music. I can fix levels, tone, clashes, dynamics and space."
    symptom = next((s for pat, s in SYMPTOM_WORDS if re.search(pat, text)), None)
    tracks = [t for t in project["tracks"] if t["name"].lower() in text]
    if not tracks:
        for pat, role in ROLE_WORDS:
            if re.search(pat, text):
                tracks = [t for t in project["tracks"] if t["role"] == role]
                if role == "electric_guitar" and not tracks:
                    tracks = [t for t in project["tracks"] if t["role"] == "acoustic_guitar"]
                if tracks:
                    break
    trace.event("parsed", symptom=symptom, tracks=[t["name"] for t in tracks])
    if symptom is None:
        session.ask_user("What should change? For example: harsh, muddy, buried, too loud, sibilant, dull, dry.",
                         ["harsh", "muddy", "buried", "too loud", "sibilant"])
        return session.question["question"]
    target = None
    if len(tracks) == 1:
        target = tracks[0]["id"]
    elif not tracks and symptom in ("muddy", "harsh", "boomy") and "mix" in text:
        target = "mix"
    if target is None:
        names = [t["name"] for t in (tracks or project["tracks"])]
        session.ask_user(f"Which track sounds {symptom.replace('_', ' ')}?", names)
        return session.question["question"]
    check = session.call("check_symptom", {"track": target, "symptom": symptom})
    trace.event("tool", name="check_symptom", args={"track": target, "symptom": symptom}, result=check)
    if "error" in check:
        return check["error"]
    if not check["likely"] and check.get("preference") and check["suggested_targets"]:
        check["evidence"] += " That's within the typical range, so this is a taste call: a modest step."
    elif not check["likely"]:
        session.ask_user(f"The measurements don't clearly show that: {check['evidence']} Should I make a small change anyway?",
                         ["yes, small change", "no"])
        return session.question["question"]
    solved = session.call("solve", {"targets": check["suggested_targets"]})
    trace.event("tool", name="solve", args={"targets": check["suggested_targets"]}, result=solved)
    if not session.solved:
        return f"{check['evidence']} I couldn't find a change to make: {solved['ops']}"
    summary = f"{symptom.replace('_', ' ').capitalize()} on {check['track']}: {check['evidence'].rstrip('. ')}."
    out = session.call("propose", {"op_ids": list(session.solved), "summary": summary})
    trace.event("tool", name="propose", args={"op_ids": list(session.solved)}, result=out)
    if "error" in out:
        return out["error"]
    blocked = f" Blocked: {'; '.join(out['blocked'])}." if out["blocked"] else ""
    warn = f" Note: {'; '.join(out['warnings'])}." if out["warnings"] else ""
    return f"{summary} I proposed {out['proposed_ops']} change(s); re-measured: {out['verification']}.{blocked}{warn}"
