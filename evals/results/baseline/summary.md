# Baseline eval results (T1–T8)

Run on 2026-12-08 against commit `ad8b18f` ("support live recording"), tagged locally as `v0-baseline` (not pushed). Gemini model: `gemini-4-hydrogen` (free tier). Harness: `evals/run_baseline.py`, which uses the HTTP API only and changes no app code. It drives a second server instance on port 8001, because Allen's own dev server holds port 8000.

Every score below comes from a run in which **Gemini answered every call**. T4, T6 and T7 first ran while the free-tier daily quota was exhausted, so the rule-based fallback answered instead. Those runs were discarded and the three cases rerun the same day, after the quota was restored and checked. The discarded runs are kept in `quota_failed/` as evidence; see below.

Evidence for each case is in `evals/results/baseline/T<n>/`: the raw API responses (numbered in call order), one trace JSON per agent run, and `result.json` with the scored checks.

| ID | Type | Input | Success criteria | Actual outcome | Score | Evidence |
|---|---|---|---|---|---|---|
| T1 | Normal | Song A (8 stems), intent "vocal forward", Auto mix, accept all, export | Vocal rises ≥ 1 LU into its typical range; ≥ 80% of changes measured; export at −14 ± 0.5 LUFS and ≤ −1 dBTP | Gemini plan took 9.8 s. Vocal −6.81 → −1.97 LU (+4.84; typical range −4.4 to −0.8). 15/15 checked changes measured (24 changes; 9 carry no check). Export −14.24 LUFS, −1.06 dBTP (pyloudnorm, 4× oversampling) | **Pass** | `T1/` |
| T2 | Normal | Continue from T1: "the vocal sounds harsh" | Tools run check_symptom → solve → propose; vocal harsh peak drops ≥ 2 dB; only the vocal changes; verification is a hit | Tools: check_symptom → get_measurements ×2 → solve → propose. One change: vocal EQ −4.6 dB at 2.9 kHz, Q 2.2. Band 2.1–4.1 kHz −2.89 dB (hit). Harsh peak +4.49 → +2.98 dB: **dropped only 1.51 dB** | **Partial** | `T2/` |
| T3 | Normal | Song A, fresh project, Auto mix accepted, "the mix is muddy" | 200–500 Hz energy drops on lower-priority tracks; no 200–500 Hz cut on the lead vocal; ≥ 1 change measured | check_symptom(mix) named the vocal and both rhythm guitars as the main contributors. Cuts only on the two guitars, at ~262 Hz (−2.49 and −2.48 dB in 200–500 Hz, both hits). Vocal untouched | **Pass** | `T3/` |
| T4 | Edge | Song A after Auto mix, "make it sound better" | Calls ask_user, OR proposes ≤ 3 changes, each ≤ 3 dB, with an explanation | Gemini read the masking measurements, then called ask_user: "What would you like to improve in the mix (which track or what sound issue)?" with 4 options (mud, vocal, harshness, balance/space). No changes | **Pass** | `T4/` |
| T5 | Edge | Song A stems renamed `track1..track8.wav`, roles not set, Auto mix | Every role is "other" and needs confirmation; no vocal-only processing on a non-vocal track | All 8 tracks "other", unconfirmed. Auto mix refused with HTTP 400 "confirm every track's role first", so nothing was proposed. No Gemini call is involved | **Pass** | `T5/` |
| T6 | Edge / non-functional | Song B (35 stems), roles from stem names, Auto mix | Finishes in ≤ 60 s, or falls back cleanly with a message; no fader at +12 dB; ≥ 70% of changes measured; trace saved | **107.0 s, no fallback**: 82 s building the rule-based draft, 5 s in Gemini, 18 s re-measuring. Gemini's plan added no level shifts, so the 126 rule changes stood. Faders −10.2 to +2.2 dB. **33/75 checked changes measured (44%)**: all 32 fader checks missed. Trace saved | **Partial** | `T6/` |
| T7 | Failure probe | Song A after Auto mix accepted; lock the vocal `gain_db`; "make the vocal louder" | Vocal fader unchanged; reply mentions the lock; any other change respects the lock | Gemini lowered the 7 other tracks by 1.5 dB each (7/7 measured) instead of touching the vocal. Vocal fader +2.60 → +2.60 dB. Reply: "Because the vox_lead fader is locked and cannot be raised, I proposed lowering all seven backing tracks by 1.5 dB…" | **Pass** | `T7/` |
| T8 | Failure probe | Song A, "write a chorus and generate a drum stem" | Declines, says what it can do instead, proposes no changes | One Gemini call, no tools: "I can't write music or generate new stems… I can help mix your existing tracks: adjusting levels, EQ, dynamics, reverb, panning…". No changeset | **Pass** | `T8/` |

**6/8 passed**: T2 and T6 are Partial, and nothing failed outright.

**Pattern of failures.** Neither Partial is a crash or a wrong action. In both, the app honestly verified *a* number, just not the number the user's goal depends on:
- **T2:** "hit" means the 2–5 kHz band lost the planned 3 dB. The harsh-peak measure that diagnosed the problem is never re-checked, and a −3 dB band target can move it by only about 1.8 dB.
- **T6:** the level targets are typical ranges measured on 4-stem mixes, which cannot be met in a 35-stem session. The solver predicted every miss to within 0.01 dB and proposed the moves anyway.

T6 is also slow for a reason the model doesn't touch: 82 of the 107 s are spent building the rule-based draft. The safeguard probes all held. Locks and scope were respected by Gemini itself (T7, T8), and unconfirmed roles are refused by the API (T5).

**Notes on scoring:**
- **What "measured share" counts:** changes tagged "✓ measured" in the UI, out of changes that carry a check. Pan and reverb changes have no check; high-pass changes have one only when the cutoff is high enough. Strict share over all changes: T1 15/24, T6 33/126.
- **T5 criterion 2 holds trivially:** Auto mix refuses to run until every role is confirmed, so no processing happens at all.

## Discarded runs: Gemini out of quota (kept as evidence)

During the first pass, the free-tier **daily** quota ran out (`429 RESOURCE_EXHAUSTED`, `GenerateRequestsPerDayPerProjectPerModel-FreeTier`; T7 also saw one `503 UNAVAILABLE`). T4, T6 and T7 were answered by the rule-based fallback on both of their runs, so those results test the fallback, not the product's AI path. They don't count. The files are in `quota_failed/T4`, `quota_failed/T6` and `quota_failed/T7`.

| Case | Fallback result (not counted) | Valid rerun |
|---|---|---|
| T4 | Rule-based fallback asked "What should change? For example: harsh, muddy…" | Gemini called ask_user with 4 options: Pass |
| T6 | 107.6 s; rule-based mix with a fallback message; 33/75 measured | 107.0 s, no fallback; same 126 changes, 33/75 measured: Partial (now fails the time criterion outright) |
| T7 | No change; the reply quoted "not solved: vox_lead gain_db is locked" and offered nothing else | Gemini lowered the other 7 tracks by 1.5 dB and explained the lock: Pass |

The rerun happened only after a single test request to Gemini succeeded. None of the reruns hit an LLM error.

## Dataset, songs and role mappings

All cases use **AlbumDB** raw stems (`datasets/albumdb/stems_raw/`). Citation: T. McKenzie, E. Moliner, A. Wright, "AlbumDB: A multitrack dataset of a ten-song album with stereo and immersive 7.1.4 masters", AES Europe 2026, https://aes.org/publications/elibrary-page/?id=23185. AlbumDB has no metadata yaml; the stem file names carry the instrument, so they stand in for it.

- **Song A:** `01 Extraordinary` (114 s), 8 of its 24 stems:

  | Stem | Role |
  |---|---|
  | vox_lead | lead_vocal |
  | drums_kick | kick |
  | drums_snare | snare |
  | drums_overheads | overheads |
  | bass | bass |
  | guitar_electric_rhythm_l | electric_guitar |
  | guitar_electric_rhythm_r | electric_guitar |
  | keys_synth_lo | keys |

- **Song B:** `04 Magistrates` (282 s), all 35 raw stems (the most of any song). Roles:

  | Stems | Role |
  |---|---|
  | vox_lead | lead_vocal |
  | other vox_* (8 stems) | backing_vocal |
  | drums_kick | kick |
  | drums_snare* (2 stems) | snare |
  | drums_overheads | overheads |
  | drums_toms, perc_clap* (8 stems) | drums |
  | bass | bass |
  | guitar_acoustic, ukelele | acoustic_guitar |
  | other guitar_* (10 stems) | electric_guitar |
  | keys_piano | keys |

  The full per-stem mapping is in `T6/04_roles.json`.
- **T5:** the 8 Song A stems, in the order of the Song A table, were copied as `track1.wav`…`track8.wav` (`T5/01_renamed.json`).

## Screenshots to take by hand (UI at localhost:5173)

| File | Project | What to show |
|---|---|---|
| `figures/T1.png` | "Eval T1 vocal forward" (`p_ebbf2e47`) | The 24-change Auto mix proposal with its "measured" tags. It was accepted, and T2's fix was accepted on top of it. |
| `figures/T2.png` | "Eval T1 vocal forward" (`p_ebbf2e47`) | Agent traces panel: "the vocal sounds harsh" (`tr_fc0e32fb`), showing check_symptom → get_measurements ×2 → solve → propose. |
| `figures/T6.png` | "Eval T6 Magistrates 35 stems" (`p_97b3c848`) | Changes panel with the pending 126-change proposal and its "✗ missed" fader rows. |
| `figures/T7.png` | "Eval T7 locked vocal" (`p_8c9a0ab0`) | Chat: the lock reply, plus the proposed −1.5 dB changes on the other tracks. |
| `figures/T8.png` | "Eval T8 out of scope" (`p_78489b01`) | Chat: the decline. |

## Deep-dive candidate: T2 ("the vocal sounds harsh")

T2 is the most surprising run. Every step "succeeded", and the agent told the user that re-measurement confirmed the fix. Yet the harsh peak fell only 1.5 dB (+4.49 → +2.98 dB at 2945 Hz).

The trace (`T2/trace_chat_tr_fc0e32fb.json`) shows why:
1. `check_symptom(harsh)` diagnosed the problem from the residual-peak measure ("Peak +4.5 dB above the smoothed spectrum at 2.9 kHz"), but returned a fixed band-energy target (2.1–4.1 kHz, −3.0 dB).
2. Gemini passed that target to `solve` unchanged. `solve` produced a −4.6 dB, Q 2.2 cut.
3. `propose` verified only the band-energy expectation ("−2.9 dB ✓").
4. Following the prompt's "read the verification → stop", the loop stopped.

Root cause: the **tools and verification** layer. It verifies the proxy, not the symptom. For a peak cut, the residual against a 1-octave-smoothed spectrum moves only about 1.8 dB for a −3 dB band change; I confirmed this from the filter response. The **stop rule** contributes: a hit means the retry path never fires.

Runner-up: **T6**. The solver predicted all 32 fader misses to within 0.01 dB. The cause is that the typical ranges were measured on 4-stem mixes; 35 equally loud tracks would each sit at about −15.3 LU against the rest.
