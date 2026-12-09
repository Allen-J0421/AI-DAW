"""The five agent tools: thin wrappers over the same functions the UI and tests use.

Design rules (DAW_build_plan.md §6): few task-shaped tools; strict schemas with enums;
read tools have no side effects; only `propose` changes anything, and only into a
pending changeset; results are short text compared against targets or priors; the
model never sets a value directly (propose only accepts op ids produced by solve).
"""
import copy

from .. import engine, progress, state
from ..audio.analysis import BAND_LABELS
from ..describe import op_line, verification_line
from ..mix import rules

KINDS = ["levels", "bands", "dynamics", "sibilance", "masking"]


def specs(project: dict) -> list[dict]:
    ids = [t["id"] for t in project["tracks"]]
    track = {"type": "string", "enum": ids, "description": "track id"}
    return [
        {"name": "get_measurements",
         "description": "Read cached measurements (computes nothing new). Use 'all' or a list of track ids.",
         "parameters": {"type": "object", "properties": {
             "tracks": {"type": "array", "items": {"type": "string", "enum": ids + ["all"]}},
             "kind": {"type": "string", "enum": KINDS}}, "required": ["tracks", "kind"]}},
        {"name": "check_symptom",
         "description": "Test the evidence for a symptom on a track (or 'mix' for muddy/harsh/boomy). "
                        "Returns whether it is likely, the evidence, and suggested targets for solve.",
         "parameters": {"type": "object", "properties": {
             "track": {"type": "string", "enum": ids + ["mix"]},
             "symptom": {"type": "string", "enum": rules.SYMPTOMS}}, "required": ["track", "symptom"]}},
        {"name": "solve",
         "description": "Turn targets into exact settings (ops). Applies nothing. Target types: "
                        "band {track, band_hz:[lo,hi], change_db}; spot {track, symptom: harsh, peak_hz, target_db} "
                        "(a narrow cut aimed at one bright spot, checked on the spot itself); level {track, rel_level_lu | change_db}; "
                        "balance {shifts:[{track, shift_lu}], focus_track?}; sibilance {track, reduce_db}; "
                        "dynamics {track, amount: light|medium|heavy|off}; highpass {track, freq_hz}; "
                        "reverb {track, amount: none|low|medium|high}; tone {track, descriptor}; pan {track, position -1..1}.",
         "parameters": {"type": "object", "properties": {"targets": {"type": "array", "items": {
             "type": "object", "properties": {
                 "type": {"type": "string", "enum": rules.TARGET_TYPES},
                 "track": track,
                 "band_hz": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                 "change_db": {"type": "number", "minimum": -12, "maximum": 6},
                 "symptom": {"type": "string", "enum": ["harsh"]},
                 "peak_hz": {"type": "number", "minimum": 2000, "maximum": 5000},
                 "target_db": {"type": "number", "minimum": 0, "maximum": 3},
                 "rel_level_lu": {"type": "number", "minimum": -30, "maximum": 10},
                 "reduce_db": {"type": "number", "minimum": 1, "maximum": 10},
                 "amount": {"type": "string", "enum": ["light", "medium", "heavy", "off", "none", "low", "high"]},
                 "freq_hz": {"type": "number", "minimum": 20, "maximum": 400},
                 "descriptor": {"type": "string", "enum": sorted(rules.DESCRIPTORS)},
                 "position": {"type": "number", "minimum": -1, "maximum": 1},
                 "focus_track": track,
                 "shifts": {"type": "array", "items": {"type": "object", "properties": {
                     "track": track, "shift_lu": {"type": "number", "minimum": -4, "maximum": 4}},
                     "required": ["track", "shift_lu"]}},
             }, "required": ["type"]}}}, "required": ["targets"]}},
        {"name": "propose",
         "description": "Put solved ops (by id) into one pending changeset for the user to review. The changed tracks "
                        "are rendered and re-measured automatically; returns hit/miss per expectation and anything "
                        "blocked (locked settings). Calling it again replaces this run's changeset.",
         "parameters": {"type": "object", "properties": {
             "op_ids": {"type": "array", "items": {"type": "string"}},
             "summary": {"type": "string", "description": "one or two plain sentences for the user"}},
             "required": ["op_ids", "summary"]}},
        {"name": "ask_user",
         "description": "Ask the user one short question when the request is ambiguous. Ends your turn.",
         "parameters": {"type": "object", "properties": {
             "question": {"type": "string"},
             "options": {"type": "array", "items": {"type": "string"}}}, "required": ["question"]}},
    ]


class Session:
    """State of one agent run."""

    def __init__(self, project: dict, trigger: str = "instruction"):
        self.project = project
        self.trigger = trigger
        self.solved: dict[str, dict] = {}
        self.changeset_id: str | None = None
        self.question: dict | None = None

    def name(self, tid: str) -> str:
        return state.track_by_id(self.project, tid)["name"]

    # ----- tools -----
    def get_measurements(self, tracks: list[str], kind: str) -> dict:
        meas = engine.measurements(self.project)
        ids = [t["id"] for t in self.project["tracks"]] if "all" in tracks else tracks
        rows = {m["id"]: m for m in meas["tracks"]}
        lines = []
        if kind == "masking":
            for e in meas["masking"]:
                if e["target"] in ids and e["score"] >= 0.2:
                    lines.append(f"{e['target_name']} masked by {e['masker_name']} in {e['band_label']} Hz: score "
                                 f"{e['score']:.2f}, masker louder on {e['masked_pct']:.0f}% of frames, median diff {e['margin_db']:+.1f} dB")
            return {"result": "\n".join(lines[:20]) or "No significant masking for these tracks."}
        for tid in ids:
            m = rows.get(tid)
            if not m:
                continue
            n = m["name"]
            if kind == "levels":
                pr = m["prior"]
                rel = "silent" if m["rel_level"] is None else f"{m['rel_level']:+.1f} LU vs rest ({m['balance']})"
                lines.append(f"{n}: {m['lufs']} LUFS, {rel}; typical {pr['p25']:+.1f} to {pr['p75']:+.1f} LU [{pr['source']}]; "
                             f"peak {m['peak_dbfs']} dBFS")
            elif kind == "bands":
                lines.append(f"{n} band share (dB of track energy): " + ", ".join(
                    f"{lab} {v:.0f}" for lab, v in zip(BAND_LABELS, m["band_share_db"])))
            elif kind == "dynamics":
                lines.append(f"{n}: loudness range {m['loudness_range']:.1f} LU, crest {m['crest_db']:.1f} dB, "
                             f"noise floor {m['noise_floor_db']:.0f} dB")
            elif kind == "sibilance":
                lines.append(f"{n}: sibilance peaks {m['sibilance_par_db']:.1f} dB above typical 5–9 kHz level; "
                             f"harsh peak {m['harsh_peak_db']:+.1f} dB at {m['harsh_peak_hz']:.0f} Hz")
        return {"result": "\n".join(lines) or "No data."}

    def check_symptom(self, track: str, symptom: str) -> dict:
        return rules.check_symptom(self.project, track, symptom)

    def solve(self, targets: list[dict]) -> dict:
        ops, problems = rules.solve_targets(self.project, targets)
        lines = []
        for op in ops:
            self.solved[op["id"]] = op
            pred = ""
            if op.get("predicted"):
                pred = " (predicted: " + ", ".join(f"{k} {v:+.1f}" for k, v in op["predicted"].items()) + ")"
            lines.append(f"{op['id']}: {op_line(op, self.name(op['track']))}{pred}. {op['reason']}")
        for p in problems:
            lines.append(f"not solved: {p.get('reason') or p.get('error')}")
        return {"ops": "\n".join(lines) or "No change needed for these targets.",
                "next": "Call propose with the op ids you want to keep."}

    def propose(self, op_ids: list[str], summary: str) -> dict:
        unknown = [i for i in op_ids if i not in self.solved]
        if unknown:
            return {"error": f"unknown op ids {unknown}; only ids returned by solve can be proposed"}
        ops = [copy.deepcopy(self.solved[i]) for i in op_ids]
        cs = engine.propose(self.project, ops, author="ai", trigger=self.trigger, title=summary[:80] or "Proposal",
                            mode="instruction", summary=summary, replace_cs=self.changeset_id)
        self.changeset_id = cs["id"]
        ver = [verification_line(v) for v in cs["verification"]]
        return {"changeset": cs["id"], "proposed_ops": len(cs["ops"]),
                "verification": "; ".join(ver) or "nothing to verify",
                "blocked": [f"{self.name(b['op']['track'])} {b['op']['path']}: {b['reason']}" for b in cs["blocked"]],
                "warnings": cs["warnings"], "note": "Pending: the user will review and accept or reject each change."}

    def ask_user(self, question: str, options: list[str] | None = None) -> dict:
        self.question = {"question": question, "options": options or []}
        return {"status": "question shown to the user; end your turn"}

    def _names(self, tids) -> str:
        tids = tids if isinstance(tids, list) else [tids]
        if "all" in tids or "mix" in tids:
            return "the whole mix"
        names = []
        for t in tids:
            try:
                names.append(self.name(t))
            except KeyError:
                names.append(str(t))
        return ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")

    def _describe(self, name: str, args: dict) -> str:
        """What a tool call is doing, in words for the progress feed."""
        if name == "get_measurements":
            kind = {"levels": "levels", "bands": "tone (frequency bands)", "dynamics": "dynamics",
                    "sibilance": "sibilance", "masking": "masking (what covers what)"}.get(args.get("kind"), args.get("kind", ""))
            return f"Looking at {kind} for {self._names(args.get('tracks', ['all']))}"
        if name == "check_symptom":
            return f"Checking whether {self._names(args.get('track', ''))} really sounds {str(args.get('symptom', '')).replace('_', ' ')}"
        if name == "solve":
            return "Working out settings that fix it"
        if name == "propose":
            return "Preparing the proposal"
        if name == "ask_user":
            return "Asking you a question"
        return f"Using {name}"

    def call(self, name: str, args: dict) -> dict:
        fn = {"get_measurements": self.get_measurements, "check_symptom": self.check_symptom, "solve": self.solve,
              "propose": self.propose, "ask_user": self.ask_user}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        progress.step(self._describe(name, args), tool=name)
        try:
            out = fn(**args)
        except (KeyError, ValueError, TypeError) as exc:
            out = {"error": f"{type(exc).__name__}: {exc}"}
        if "error" in out:
            progress.step(f"That didn't work: {out['error']}", kind="detail")
        elif name == "check_symptom" and out.get("evidence"):
            progress.step(out["evidence"], kind="detail")
        elif name == "solve":
            progress.step(f"Found {len(self.solved)} setting change{'s' if len(self.solved) != 1 else ''}", kind="detail")
        return out
