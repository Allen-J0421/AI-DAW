# AI DAW — mix assistant (MVP)

Upload stems, confirm each track's role, and get a proposed mix. Every change comes with a reason and the measurement behind it, and is re-measured after rendering. You accept or reject each change, A/B the result at matched loudness, undo, and ask for fixes in plain words ("the vocal sounds harsh"). Export a WAV plus the mix state as JSON. Design: [../DAW_build_plan.md](../DAW_build_plan.md).

## Run

All commands start from this folder (`app/`). The venv lives one level up, at `AI_DAW/.venv`.

**Once, to set up:**

```bash
python3 -m venv ../.venv && ../.venv/bin/pip install -r backend/requirements.txt
cd frontend && npm install && cd ..
cp .env.example .env          # optional: add GEMINI_API_KEY (no key = rules-only mode)
```

**Backend (terminal 1):**

```bash
cd backend && ../../.venv/bin/uvicorn daw.api:app --reload --port 8000
```

It is up when it prints `Uvicorn running on http://127.0.0.1:8000`. Check it from another terminal:

```bash
curl http://localhost:8000/api/health
```

`"ok": true` means the server works. `"llm": true` means it found a Gemini key in `.env`; `"llm": false` means rules-only mode.

**Frontend (terminal 2):**

```bash
cd frontend && npm run dev
```

Open http://localhost:5173. Stop either server with Ctrl+C.

**Try a full mix:**

1. Create a project.
2. Upload `vocals.wav`, `drums.wav`, `bass.wav` and `other.wav` from any song folder in `../datasets/musdb18hq/{train,test}/`. Skip `mixture.wav`.
3. Confirm each track's role, then run automix.
4. Send a chat message such as "the vocal sounds harsh". If the reply says "The model call failed", the Gemini call is failing: check the key, and set `DAW_GEMINI_MODEL` in `.env` to a model your key can use.

## Using it

The layout follows the usual DAW layout: transport on top, inspector on the left (EQ curve, compressor, de-esser, AI locks, measurements), tracks with waveforms in the middle, mixer below, and the AI assistant on the right (chat, proposed changes, analysis, history, traces).

| Key | Action |
|---|---|
| Space | Play / pause |
| Return / Home | Go to start |
| C | Compare: A (current) ↔ B (proposed), loudness-matched |
| X | Show / hide mixer |
| ⌘Z / ⇧⌘Z | Undo / redo |

Faders, pan and send knobs, and EQ nodes change the sound live while you drag; letting go commits one undo step. Double-click a fader or knob to reset it; in the EQ, double-click empty space to add a band, a node to remove it, and use the wheel on a node for Q. Proposed changes show as amber outlines and ghost fader caps until you apply them. If you change a setting by hand, any pending AI change to that setting is withdrawn.

Playback runs in the browser from per-track stems rendered by the backend (high-pass, EQ, compressor, de-esser), with the same pan law and reverb impulse response as the export. Export also normalises to −14 LUFS and limits to −1 dBTP.

Gemini calls time out after 45 s (`DAW_LLM_TIMEOUT_S`) and fall back to the rule-based assistant, saying so in the reply.

## Test

```bash
cd backend
../../.venv/bin/python -m pytest -q                                  # 15 tests: DSP, solver, history, validator, full API journey
```

## Where things are

| Path | What |
|---|---|
| `backend/daw/audio/` | DSP, analysis, masking, rendering, role suggestions |
| `backend/daw/mix/` | Rules, solver, balance priors (`data/priors.json`, measured on MUSDB18) |
| `backend/daw/agent/` | Gemini planning and tool loop, the 5 tools, prompts, traces |
| `backend/daw/engine.py` | Propose → render → re-measure → hit/miss; preview and export |
| `projects/<id>/` | Project state, cached analysis, renders, exports, `traces/` (one JSON per agent run) |

Observability: every agent run writes `projects/<id>/traces/<trace>.json` (prompts, tool calls and results, tokens, latency, outcome), also browsable in the app's "Agent traces" panel.
