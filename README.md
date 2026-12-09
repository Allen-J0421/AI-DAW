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

## Switch between baseline and Experiment 2

The baseline runs from this folder (`AI_DAW/app`, branch `main`). Experiment 2 is checked out in its own folder, `AI_DAW/app_exp2` (branch `exp2-group-balance`), so there is no need to switch branches. Only the backend changes; the frontend terminal (5173) keeps running. Both versions use this folder's `projects/`, so the same project list shows in either one.

Do this in the backend terminal (the one showing the uvicorn log).

**Baseline → Experiment 2:**

1. Press Ctrl+C to stop the baseline.
2. Run:
   ```bash
   cd ~/Documents/workspace/AI_DAW/app_exp2/backend
   DAW_PROJECTS_DIR=~/Documents/workspace/AI_DAW/app/projects ../../.venv/bin/uvicorn daw.api:app --reload --port 8000
   ```
3. Refresh the browser at http://localhost:5173.

**Experiment 2 → baseline:**

1. Press Ctrl+C to stop Experiment 2.
2. Run:
   ```bash
   cd ~/Documents/workspace/AI_DAW/app/backend
   ../../.venv/bin/uvicorn daw.api:app --reload --port 8000
   ```
3. Refresh the browser at http://localhost:5173.

## Using it

The layout follows the usual DAW layout: transport on top, inspector on the left (EQ curve, compressor, de-esser, AI locks, measurements), tracks with waveforms in the middle, mixer below, and the AI assistant on the right (chat, proposed changes, analysis, history, traces).

| Key | Action |
|---|---|
| Space | Play / pause |
| Return / Home | Go to start |
| C | Compare: A (current) ↔ B (proposed), loudness-matched |
| X | Show / hide mixer |
| ⌘Z / ⇧⌘Z | Undo / redo |
| G / H | Zoom out / in (or pinch on the trackpad) |
| R (or numpad *) | Record / stop and keep the take |
| Esc | While recording: discard the take |
| 1 2 3 4 5 7 8 9 | Tools: Object, Range, Split, Glue, Erase, Mute, Draw, Comp (Cubase's keys) |
| Delete | Erase selected clips, or the audio in a range |
| ⌥X | Split selected clips at the playhead, or at the edges of a range |
| ⌘C / ⌘V / ⌘D | Copy / paste at the playhead / duplicate clips |
| J | Snap on/off |
| / | Cycle (loop) on/off |
| P | Set the cycle to the range or selected clips |

Faders, pan and send knobs, and EQ nodes change the sound live while you drag; letting go commits one undo step. Double-click a fader or knob to reset it; in the EQ, double-click empty space to add a band, a node to remove it, and use the wheel on a node for Q. Proposed changes show as amber outlines and ghost fader caps until you apply them. If you change a setting by hand, any pending AI change to that setting is withdrawn.

Playback runs in the browser from per-track stems rendered by the backend (high-pass, EQ, compressor, de-esser), with the same pan law and reverb impulse response as the export. Export also normalises to −14 LUFS and limits to −1 dBTP.

### Recording and editing

Tracks hold clips (audio events), like Cubase. Recording never overwrites anything: a take is laid **on top** of the track's clips and the topmost clip is what you hear, the way Cubase's default "Keep History" mode works. Everything you do to clips, including recording, deleting a track, and replacing a file, is one step on the same undo stack as the mix. The assistant can't touch clips.

- **Record.** Arm tracks with ● on the track header and pick each one's input (In 1, In 1/2, …); several tracks can record different inputs of one interface at once. With nothing armed, R records into a new track. `+ Track` adds an empty track to arm. The first time, the browser asks for microphone access; echo cancellation, noise suppression and auto gain are switched off.
- **🎙 Input** (toolbar): device and per-channel meters, monitoring through the app (off by default; use headphones), click (off / while recording / always), count-in (0–2 bars), and a latency offset. Takes are aligned using the latency the browser reports; if a clap test lands consistently early or late, adjust the offset once.
- **Tempo and grid.** `♩ 120 · 4/4` sets tempo, meter and where bar 1 starts, with Tap and Detect (estimated from drums and bass). The ruler shows bars or time; Snap uses the grid (bar, beat, 1/8, 1/16) and clip edges.
- **Cycle.** Drag in the top strip of the ruler to set the locators. Playback loops; recording in cycle makes one clip per pass, each on its own take lane. Open lanes with ≡ on a track and use the Comp tool to pick the best part of each take (drag over it), or click a take to bring it all to the front.
- **Draw** sets a clip's volume curve (0 dB sits a quarter of the way down the clip).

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
