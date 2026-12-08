// Types mirror the backend's JSON (daw/api.py view()).

export type EqBand = { enabled: boolean; type: string; freq: number; gain_db: number; q: number };
export type Chain = {
  hpf: { enabled: boolean; freq: number };
  eq: EqBand[];
  compressor: { enabled: boolean; threshold_db: number; ratio: number; attack_ms: number; release_ms: number; makeup_db: number };
  deesser: { enabled: boolean; freq: number; threshold_db: number; ratio: number };
};
/** An audio event on a track's timeline (samples at SR). Later in the list = on top = heard. */
export type Clip = {
  id: string; asset: string; asset_len: number; start: number; offset: number; length: number;
  mute: boolean; lane: number; env: [number, number][];
};
export type Track = {
  id: string; name: string; filename: string; role: string; role_source: string; role_confirmed: boolean;
  gain_db: number; pan: number; reverb_send: number; mute: boolean; chain: Chain; duration_s: number;
  n_samples: number; clips: Clip[]; stem_key: string;
};
export type Tempo = { bpm: number; sig: [number, number]; offset_s: number };
export const SR = 44100;
export type Stem = { url: string; gain_db: number; key: string };
export type Audition = {
  tracks: Record<string, { gain_db: number; pan: number; reverb_send: number; stem: Stem | null }>;
  lufs_a: number | null; lufs_b: number | null;
};
export type Verification = { op_id: string; track_name: string; metric: string; expected: Record<string, unknown>; measured: number | null; hit: boolean | null };
export type Op = {
  id: string; track: string; track_name: string; path: string; setting: string; from_text: string; to_text: string;
  from: unknown; to: unknown;
  line: string; reason: string; evidence: string; verification: Verification[];
};
export type ChangeSet = {
  id: string; author: string; trigger: string; title: string; summary: string; ops: Op[]; status: string;
  blocked: { reason: string; line?: string }[]; warnings: string[]; trace_id: string | null;
};
/** One line of live progress from an agent run: a stage, a note under it, or the model's own words. */
export type Step = { kind: "step" | "detail" | "thought"; text: string; t: number; tool?: string;
  done?: number; total?: number; changeset?: string | null; failed?: boolean };
export type ChatMsg = { role: "user" | "assistant"; text: string; changeset_id?: string | null; question?: { question: string; options: string[] } | null; trace_id?: string; steps?: Step[] };
export type Project = {
  id: string; name: string; intent: string; tracks: Track[]; locks: { track: string; group: string }[];
  history: string[]; redo: string[]; chat: ChatMsg[]; pending: ChangeSet[]; tempo: Tempo;
  applied: { id: string; title: string; author: string; ops: number }[];
  rejected: { track: string; path: string; direction: string }[];
};
export type Prior = { p25: number; median: number; p75: number; source: string };
export type TrackMeas = {
  id: string; name: string; role: string; priority: number; lufs: number | null; rel_level: number | null; prior: Prior;
  balance: string | null; peak_dbfs: number; crest_db: number; loudness_range: number; sibilance_par_db: number;
  true_peak_dbtp: number; centroid_hz: number; spectrum_db: number[]; band_db: number[];
};
export type MaskEntry = { target: string; masker: string; band: number; band_label: string; score: number; target_name: string; masker_name: string; masked_pct: number };
export type Analysis = {
  tracks: TrackMeas[]; masking: MaskEntry[]; issues: MaskEntry[]; bands: string[]; mix_lufs_estimate: number | null; spectrum_freqs: number[];
};
export type Health = { llm: boolean; model: string; roles: string[]; role_labels: Record<string, string>; groups: string[] };
export type TraceSummary = { id: string; mode: string; model: string; user_input: string; started_at: number; duration_s: number; usage: Record<string, number>; outcome: string };

async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  const r = await fetch(url, init);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail ?? detail; } catch { /* not json */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json() as Promise<T>;
}

const P = (pid: string) => `/api/projects/${pid}`;

export const api = {
  health: () => call<Health>("GET", "/api/health"),
  projects: () => call<{ id: string; name: string; tracks: number }[]>("GET", "/api/projects"),
  create: (name: string) => call<Project>("POST", "/api/projects", { name }),
  get: (pid: string) => call<Project>("GET", P(pid)),
  remove: (pid: string) => call<{ deleted: string }>("DELETE", P(pid)),
  /** Stores the audio and returns at once (tracks are playable); analysis continues in the background, see run. */
  upload: (pid: string, files: FileList | File[], run?: string) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    return call<{ project: Project; added: string[]; analyzing: boolean; changeset: string | null }>("POST", `${P(pid)}/tracks${run ? `?run=${run}` : ""}`, fd);
  },
  patchTrack: (pid: string, tid: string, body: { role?: string; mute?: boolean; name?: string }) => call<Project>("PATCH", `${P(pid)}/tracks/${tid}`, body),
  deleteTrack: (pid: string, tid: string) => call<Project>("DELETE", `${P(pid)}/tracks/${tid}`),
  intent: (pid: string, intent: string) => call<Project>("PUT", `${P(pid)}/intent`, { intent }),
  lock: (pid: string, track: string, group: string, locked: boolean) => call<Project>("POST", `${P(pid)}/locks`, { track, group, locked }),
  edit: (pid: string, track: string, path: string, to: number | object) => call<Project>("POST", `${P(pid)}/edit`, { edits: [{ track, path, to }] }),
  /** Several tracks' clip lists in one undoable step (e.g. moving a clip to another track). */
  editClips: (pid: string, edits: { track: string; clips: Clip[] }[]) =>
    call<Project>("POST", `${P(pid)}/edit`, { edits: edits.map((e) => ({ track: e.track, path: "clips", to: e.clips })) }),
  emptyTrack: (pid: string, name = "") => call<{ project: Project; track: string }>("POST", `${P(pid)}/tracks/empty`, { name }),
  /** Recorded takes: one WAV per target (a track id, or "new:<name>"). One undoable step. */
  record: (pid: string, takes: { file: Blob; target: string }[], startS: number, cycle: [number, number] | null, run?: string) => {
    const fd = new FormData();
    takes.forEach((t, i) => { fd.append("files", t.file, `take${i + 1}.wav`); fd.append("targets", t.target); });
    fd.append("start_s", String(startS));
    if (cycle) { fd.append("cycle_start_s", String(cycle[0])); fd.append("cycle_end_s", String(cycle[1])); }
    return call<{ project: Project; tracks: string[]; analyzing: boolean }>("POST", `${P(pid)}/record${run ? `?run=${run}` : ""}`, fd);
  },
  setTempo: (pid: string, t: Tempo) => call<Project>("PUT", `${P(pid)}/tempo`, t),
  detectTempo: (pid: string) => call<{ bpm: number | null; offset_s: number; confidence: number }>("POST", `${P(pid)}/tempo/detect`),
  stem: (pid: string, tid: string) => call<Stem>("GET", `${P(pid)}/tracks/${tid}/stem`),
  audition: (pid: string, op_ids: string[]) => call<Audition>("POST", `${P(pid)}/audition`, { op_ids }),
  analysis: (pid: string) => call<Analysis>("GET", `${P(pid)}/analysis`),
  automix: (pid: string, run?: string) => call<{ project: Project; changeset: string }>("POST", `${P(pid)}/automix${run ? `?run=${run}` : ""}`),
  chat: (pid: string, message: string, run?: string) =>
    call<{ project: Project; reply: string; changeset_id: string | null; trace_id: string }>("POST", `${P(pid)}/chat${run ? `?run=${run}` : ""}`, { message }),
  review: (pid: string, cid: string, accept: string[]) => call<{ project: Project; status: string }>("POST", `${P(pid)}/changesets/${cid}/review`, { accept }),
  undo: (pid: string) => call<{ project: Project }>("POST", `${P(pid)}/undo`),
  redo: (pid: string) => call<{ project: Project }>("POST", `${P(pid)}/redo`),
  exportMix: (pid: string) => call<{ wav: string; json: string; report: Record<string, number | boolean> }>("POST", `${P(pid)}/export`),
  traces: (pid: string) => call<TraceSummary[]>("GET", `${P(pid)}/traces`),
  trace: (pid: string, id: string) => call<Record<string, unknown>>("GET", `${P(pid)}/traces/${id}`),
};

export const newRunId = () =>
  "r_" + (crypto.randomUUID?.() ?? `${Date.now()}${Math.random()}`).replace(/[^a-zA-Z0-9]/g, "").slice(0, 20);

/** Follow an agent run's progress (server-sent events). Calls onStep for each step, onDone at the end.
 *  Returns a function that stops listening. */
export function watchProgress(runId: string, onStep: (s: Step) => void, onDone: () => void): () => void {
  const es = new EventSource(`/api/progress/${runId}`);
  es.onmessage = (e) => { try { onStep(JSON.parse(e.data) as Step); } catch { /* ignore a bad line */ } };
  es.addEventListener("done", () => { es.close(); onDone(); });
  es.onerror = () => { if (es.readyState === EventSource.CLOSED) onDone(); };
  return () => es.close();
}
