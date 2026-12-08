import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, newRunId, watchProgress, type Analysis, type Audition, type Health, type Project } from "./api";
import { engine } from "./audio/engine";
import { StudioCtx, type Activity, type Agent, type Importing, type Run, type Studio } from "./studio";
import Transport from "./components/Transport";
import Arrange from "./components/Arrange";
import Mixer from "./components/Mixer";
import Inspector from "./components/Inspector";
import Assistant from "./components/Assistant";
import Hub from "./components/Hub";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hub, setHub] = useState(true);
  const [mixerOpen, setMixerOpen] = useState(true);
  const [selected, select] = useState<string | null>(null);
  const [checks, setChecks] = useState<Record<string, Set<string>>>({});
  const [auditionCsId, setAuditionCsId] = useState<string | null>(null);
  const [audition, setAudition] = useState<Audition | null>(null);
  const [traceTick, setTraceTick] = useState(0);
  const [activity, setActivity] = useState<Activity | null>(null);
  const [importing, setImporting] = useState<Importing | null>(null);
  const analyzingPid = useRef<string | null>(null); // skip analysis refreshes while the import job measures
  const currentPid = useRef<string | null>(null);
  const loadingStems = useRef(new Set<string>());

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setError(`Backend not reachable (${e.message}). Start it with: cd app/backend && ../../.venv/bin/uvicorn daw.api:app --port 8000`));
  }, []);

  const refreshAnalysis = useCallback(async (pid: string) => {
    if (analyzingPid.current === pid) return; // would wait for (and compete with) the background analysis
    try { setAnalysis(await api.analysis(pid)); } catch { setAnalysis(null); }
  }, []);

  const run: Run = useCallback(async (label, fn, pick) => {
    setBusy(label); setError(null);
    try {
      const r = await fn();
      const p = pick(r);
      if (p) { setProject(p); void refreshAnalysis(p.id); }
      setTraceTick((t) => t + 1);
      return r;
    } catch (e) {
      setError((e as Error).message);
      return null;
    } finally { setBusy(null); }
  }, [refreshAnalysis]);

  // Agent work (auto-mix, chat): stream the steps it reports into `activity` while it runs.
  const agent: Agent = useCallback(async (kind, title, fn, pick, userText) => {
    const runId = newRunId();
    const mine = (a: Activity | null) => a?.runId === runId;
    setActivity({ runId, kind, title, userText, steps: [], running: true, failed: false, startedAt: Date.now() });
    const stop = watchProgress(runId,
      (step) => setActivity((a) => (mine(a) ? { ...a!, steps: [...a!.steps, step] } : a)),
      () => undefined);
    const r = await run(title, () => fn(runId), pick);
    setActivity((a) => (mine(a) ? { ...a!, running: false, failed: r === null, endedAt: Date.now() } : a));
    setTimeout(stop, 3000); // let the last steps arrive, then stop listening
    return r;
  }, [run]);

  const open = useCallback(async (p: Project) => {
    localStorage.setItem("lastProject", p.id);
    engine.stop(); engine.keep([]); engine.clearAllB();
    loadingStems.current.clear();
    setProject(p); setHub(false); setActivity(null); select(p.tracks[0]?.id ?? null); setChecks({}); setAuditionCsId(null);
    void refreshAnalysis(p.id);
  }, [refreshAnalysis]);

  const onDeleted = useCallback((pid: string) => {
    if (localStorage.getItem("lastProject") === pid) localStorage.removeItem("lastProject");
    if (project?.id !== pid) return;
    engine.stop(); engine.keep([]); engine.clearAllB();
    loadingStems.current.clear();
    setProject(null); setAnalysis(null); setAudition(null); setAuditionCsId(null); setChecks({}); select(null);
  }, [project]);

  useEffect(() => { // reopen ?p=<id> or the last project
    const pid = new URLSearchParams(location.search).get("p") ?? localStorage.getItem("lastProject");
    if (pid) api.get(pid).then(open).catch(() => localStorage.removeItem("lastProject"));
  }, [open]);

  // Import: the server stores the audio and returns, so the tracks appear and play right away.
  // Measuring them continues in the background; its steps show in the Tracks bar.
  const upload = useCallback((files: FileList | File[]) => {
    if (!project || !files.length) return;
    const list = Array.from(files), pid = project.id, runId = newRunId();
    const mine = (i: Importing | null) => i?.runId === runId;
    analyzingPid.current = pid;
    setImporting({ runId, pid, files: list.length, steps: [], done: false, failed: false });
    let failed = false;
    let stop = () => {};
    const uploaded = run(`Importing ${list.length} file(s)`, () => api.upload(pid, list, runId), (r) => r.project).then((r) => {
      if (!r) { // the upload itself failed: nothing is analyzing
        stop();
        if (analyzingPid.current === pid) analyzingPid.current = null;
        setImporting((i) => (mine(i) ? null : i));
      }
      return r;
    });
    const finish = async () => {
      if (!(await uploaded)) return; // don't let the upload's (older) project replace the fresh one below
      setImporting((i) => (mine(i) ? { ...i!, done: true, failed } : i));
      if (analyzingPid.current === pid) analyzingPid.current = null;
      if (currentPid.current === pid) {
        try { setProject(await api.get(pid)); } catch { /* project gone */ }
        void refreshAnalysis(pid);
      }
      setTimeout(() => setImporting((i) => (mine(i) && !i!.failed ? null : i)), 4000);
    };
    stop = watchProgress(runId, (step) => {
      if (step.failed) failed = true;
      setImporting((i) => (mine(i) ? { ...i!, steps: [...i!.steps, step] } : i));
    }, () => void finish());
  }, [project, run, refreshAnalysis]);
  useEffect(() => { currentPid.current = project?.id ?? null; }, [project?.id]);

  // ---- keep the playback engine in step with the project ----
  useEffect(() => {
    if (!project) return;
    engine.keep(project.tracks.map((t) => t.id));
    for (const t of project.tracks) {
      engine.setParams(t.id, { gainDb: t.gain_db, pan: t.pan, send: t.reverb_send, mute: t.mute });
      const k = `${t.id}:${t.stem_key}`;
      if (!engine.hasKey(t.id, t.stem_key) && !loadingStems.current.has(k)) {
        loadingStems.current.add(k);
        api.stem(project.id, t.id).then((s) => engine.load(t.id, "A", s.url, s.gain_db, s.key))
          .catch((e) => setError(`Could not load audio for ${t.name}: ${e.message}`))
          .finally(() => loadingStems.current.delete(k));
      }
    }
  }, [project]);

  // ---- pending changes: which one is auditioned, which ops are ticked ----
  const pending = useMemo(() => project?.pending ?? [], [project]);
  useEffect(() => {
    setChecks((old) => {
      const next: Record<string, Set<string>> = {};
      for (const cs of pending) next[cs.id] = old[cs.id] ?? new Set(cs.ops.map((o) => o.id));
      return next;
    });
    if (!pending.some((c) => c.id === auditionCsId)) setAuditionCsId(pending.length ? pending[pending.length - 1].id : null);
  }, [pending, auditionCsId]);

  const auditionCs = pending.find((c) => c.id === auditionCsId) ?? null;
  const checked = useMemo(() => (auditionCs && checks[auditionCs.id]) || new Set<string>(), [auditionCs, checks]);
  const checkedOps = useMemo(() => auditionCs?.ops.filter((o) => checked.has(o.id)) ?? [], [auditionCs, checked]);

  useEffect(() => {
    if (!project || !checkedOps.length) {
      engine.clearAllB(); engine.setSlot("A"); setAudition(null);
      return;
    }
    let cancelled = false;
    const h = setTimeout(async () => {
      try {
        const a = await api.audition(project.id, checkedOps.map((o) => o.id));
        if (cancelled) return;
        engine.clearAllB();
        for (const [tid, v] of Object.entries(a.tracks)) {
          const t = project.tracks.find((x) => x.id === tid);
          engine.setB(tid, { gainDb: v.gain_db, pan: v.pan, send: v.reverb_send, mute: t?.mute ?? false });
          if (v.stem) void engine.load(tid, "B", v.stem.url, v.stem.gain_db, v.stem.key);
        }
        if (a.lufs_a != null && a.lufs_b != null) engine.setTrim(a.lufs_a - a.lufs_b);
        setAudition(a);
      } catch (e) { if (!cancelled) setError((e as Error).message); }
    }, 200);
    return () => { cancelled = true; clearTimeout(h); };
  }, [project, checkedOps]);

  // ---- keyboard ----
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable) return;
      if (!project) return;
      const mod = e.metaKey || e.ctrlKey;
      if (e.code === "Space") { e.preventDefault(); engine.toggle(); }
      else if (e.key === "Enter" || e.key === "Home") { e.preventDefault(); engine.seek(0); }
      else if (e.key.toLowerCase() === "x" && !mod) setMixerOpen((m) => !m);
      else if (e.key.toLowerCase() === "c" && !mod && audition) engine.setSlot(engine.slot === "A" ? "B" : "A");
      else if (mod && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) void run("Redo", () => api.redo(project.id), (r) => r.project);
        else void run("Undo", () => api.undo(project.id), (r) => r.project);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [project, run, audition]);

  const studio: Studio | null = project && {
    project, analysis, health, run, agent, activity, importing, selected, select, auditionCs, checked, checkedOps, audition, upload,
    setChecked: (csId, ids) => setChecks((c) => ({ ...c, [csId]: ids })),
    auditionCsId, setAuditionCsId,
  };

  return (
    <div className="daw">
      {studio ? (
        <StudioCtx.Provider value={studio}>
          <Transport busy={busy} onHub={() => setHub(true)} mixerOpen={mixerOpen} toggleMixer={() => setMixerOpen((m) => !m)} />
          <div className="workspace">
            <Inspector />
            <div className="center">
              <Arrange />
              {mixerOpen && <Mixer />}
            </div>
            <Assistant traceTick={traceTick} />
          </div>
        </StudioCtx.Provider>
      ) : (
        <div className="transport empty-transport"><div className="brand">◆ AI DAW</div></div>
      )}
      {(hub || !project) && <Hub health={health} current={project} onOpen={open} onDeleted={onDeleted} onClose={project ? () => setHub(false) : undefined} />}
      {error && <div className="toast error" onClick={() => setError(null)}>{error}<span>×</span></div>}
    </div>
  );
}
