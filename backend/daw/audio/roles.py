"""Track roles: a fixed list, suggested from the filename and confirmed by the user.
No audio model in the MVP (see DAW_build_plan.md §7)."""
import re

ROLES = [
    "lead_vocal", "backing_vocal", "drums", "kick", "snare", "overheads",
    "bass", "electric_guitar", "acoustic_guitar", "keys", "synth_pad",
    "synth_lead", "strings", "other",
]

ROLE_LABELS = {
    "lead_vocal": "Lead vocal", "backing_vocal": "Backing vocal", "drums": "Drums (full kit)",
    "kick": "Kick", "snare": "Snare", "overheads": "Overheads / room", "bass": "Bass",
    "electric_guitar": "Electric guitar", "acoustic_guitar": "Acoustic guitar", "keys": "Keys / piano",
    "synth_pad": "Synth pad", "synth_lead": "Synth lead", "strings": "Strings", "other": "Other",
}

# Ordered: the first matching rule wins, so more specific words come first.
_KEYWORDS: list[tuple[str, list[str]]] = [
    ("backing_vocal", ["bv", "bvs", "backing", "bgv", "harmony", "harmonies", "choir", "double", "dbl"]),
    ("lead_vocal", ["leadvox", "leadvocal", "vocal", "vocals", "vox", "voc", "vo", "lead vocal", "singer", "voice"]),
    ("kick", ["kick", "kik", "bd", "bassdrum"]),
    ("snare", ["snare", "snr", "sn"]),
    ("overheads", ["overhead", "overheads", "oh", "room", "rooms", "amb", "cymbal", "cymbals"]),
    ("drums", ["drum", "drums", "kit", "perc", "percussion", "beat", "loop"]),
    ("bass", ["bass", "bas", "sub", "808", "di bass"]),
    ("acoustic_guitar", ["acoustic", "acgtr", "ac gtr", "agtr", "nylon"]),
    ("electric_guitar", ["guitar", "gtr", "egtr", "elecgtr", "riff", "lead gtr"]),
    ("synth_pad", ["pad", "pads", "atmos", "ambient"]),
    ("synth_lead", ["lead", "synthlead", "pluck", "arp"]),
    ("keys", ["piano", "pno", "keys", "key", "rhodes", "organ", "wurli", "ep", "synth", "syn"]),
    ("strings", ["string", "strings", "violin", "viola", "cello", "str", "orch"]),
]


def _tokens(filename: str) -> list[str]:
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", filename).lower()
    parts = re.split(r"[^a-z0-9]+", stem)
    # also split camelCase-ish joins like "LeadVox" already lowered → keep joined forms
    return [p for p in parts if p]


def suggest_role(filename: str) -> dict:
    """Return {role, matched, confident}. Unmatched names fall back to 'other'."""
    toks = _tokens(filename)
    joined = " ".join(toks)
    squashed = "".join(toks)
    for role, words in _KEYWORDS:
        for w in words:
            if " " in w:
                if w in joined:
                    return {"role": role, "matched": w, "confident": True}
            elif w in toks or (len(w) >= 5 and w in squashed):
                return {"role": role, "matched": w, "confident": True}
    return {"role": "other", "matched": None, "confident": False}
