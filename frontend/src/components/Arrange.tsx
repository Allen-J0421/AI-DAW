import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { api, SR, type Clip, type Track } from "../api";
import { engine } from "../audio/engine";
import { recorder } from "../audio/recorder";
import { audibleRuns, clipEnd, compRange, eraseRange, gainAt, glue, glueNext, maxLane, pasteAt, removeEnvPoint, setEnvPoint, splitAt, splitRange, toFront } from "../lib/clips";
import { roleColor } from "../lib/format";
import { isTyping } from "../lib/keys";
import { gridLines, snap as snapTime, type GridRes } from "../lib/grid";
import { toggleMute, toggleSolo } from "../lib/monitor";
import { assetPeaks, usePeaksVersion } from "../lib/peaks";
import { useEngine, useStudio, type Importing } from "../studio";
import { ArrangeTools, TOOLS, type Tool } from "./ArrangeTools";
import { Meter } from "./controls";

const HEAD = 232, ROW = 72, LANE_H = 46, RULER = 34, MAX_CANVAS = 30000;
const sec = (samples: number) => samples / SR;
const smp = (s: number) => Math.round(s * SR);

/** A row of the arrangement: a track, or one of its take lanes (when lanes are shown). */
type Row = { kind: "track"; t: Track; i: number; y: number; h: number } | { kind: "lane"; t: Track; lane: number; y: number; h: number }
  | { kind: "new"; y: number; h: number };
type Range = { a: number; b: number; tids: string[] };

// ---------- envelope scale: 0 dB a quarter down, +6 dB at the top, -60 dB at the bottom ----------
const dbToF = (db: number) => (db >= 0 ? 0.25 * (1 - db / 6) : 0.25 + (Math.min(60, -db) / 60) * 0.75);
const fToDb = (f: number) => (f <= 0.25 ? 6 * (1 - f / 0.25) : -((f - 0.25) / 0.75) * 60);

function ClipBox({ clip, name, color, pps, h, top, sel, ghost, lit, dim, tool, onDown }: {
  clip: Clip; name: string; color: string; pps: number; h: number; top: number; sel: boolean;
  ghost?: { dt: number } | null; lit?: { a: number; b: number }[] | null; dim?: boolean; tool: Tool;
  onDown: (e: React.PointerEvent, clip: Clip, boxTop: number, boxH: number) => void;
}) {
  const { project } = useStudio();
  usePeaksVersion();
  const ref = useRef<HTMLCanvasElement>(null);
  const pk = assetPeaks(project.id, clip.asset);
  const w = Math.max(2, Math.round(sec(clip.length) * pps));
  const head = h >= 40 ? 14 : 0, H = Math.max(4, h - 6 - head);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !pk) return;
    const dpr = window.devicePixelRatio || 1, cw = Math.min(w, MAX_CANVAS);
    cv.width = cw; cv.height = H * dpr;
    const g = cv.getContext("2d")!;
    g.setTransform(1, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cw, H);
    g.fillStyle = color;
    const mid = H / 2, perPx = SR / pps, n = pk.data.length / 2;
    for (let x = 0; x < cw; x++) {
      const s0 = clip.offset + x * perPx, s1 = s0 + perPx;
      const b0 = Math.floor(s0 / pk.bucket), b1 = Math.max(b0 + 1, Math.floor(s1 / pk.bucket));
      let lo = 0, hi = 0;
      for (let b = b0; b < b1 && b < n; b++) { const mn = pk.data[2 * b], mx = pk.data[2 * b + 1]; if (mn < lo) lo = mn; if (mx > hi) hi = mx; }
      const gain = clip.env.length ? Math.pow(10, gainAt(clip, x * perPx) / 20) : 1;
      const y0 = mid - Math.min(1, (hi / 127) * gain) * mid * 0.95, y1 = mid - Math.max(-1, (lo / 127) * gain) * mid * 0.95;
      g.fillRect(x, y0, 1, Math.max(1, y1 - y0));
    }
  }, [pk, w, H, pps, color, clip.offset, clip.env]);
  const showEnv = clip.env.length > 0 || tool === "draw";
  const envPts = clip.env.length ? clip.env : [[0, 0], [clip.length, 0]];
  const x0 = sec(clip.start) * pps + (ghost ? ghost.dt * pps : 0);
  return (
    <div className={`clip ${sel ? "sel" : ""} ${clip.mute ? "muted" : ""} ${ghost ? "ghost" : ""} ${dim ? "dim" : ""} tool-${tool}`}
      style={{ left: x0, width: w, top, height: h - 4, ["--c" as string]: color }}
      onPointerDown={(e) => onDown(e, clip, top + head + 2, H)}>
      {head > 0 && <div className="clip-name">{name}{clip.mute ? " (muted)" : ""}</div>}
      {pk ? <canvas ref={ref} style={{ width: Math.min(w, MAX_CANVAS), height: H }} /> : <div className="clip-empty">…</div>}
      {lit?.map((r, k) => <div key={k} className="clip-lit" style={{ left: (sec(r.a - clip.start)) * pps, width: sec(r.b - r.a) * pps }} />)}
      {showEnv && (
        <svg className="clip-env" width={w} height={H} style={{ top: head }}>
          <polyline points={envPts.map(([p, g]) => `${sec(p) * pps},${dbToF(g) * H}`).join(" ")} />
          {clip.env.map(([p, g], k) => <circle key={k} cx={sec(p) * pps} cy={dbToF(g) * H} r={3.5} />)}
        </svg>
      )}
    </div>
  );
}

/** What is being recorded into a row right now, drawn from the live input. */
function LiveTake({ ch, top, h, pps }: { ch: number; top: number; h: number; pps: number }) {
  const { rec } = useStudio();
  useSyncExternalStore(recorder.subscribe, recorder.getVersion);
  const ref = useRef<HTMLCanvasElement>(null);
  const live = recorder.live[ch];
  const bucket = recorder.liveBucket;
  const elapsed = live ? (live.min.length * bucket) / SR : 0;
  let a = rec.startPos, b = rec.startPos + elapsed;
  if (rec.cycle && b > rec.cycle[1]) { a = Math.min(a, rec.cycle[0]); b = rec.cycle[1]; }
  const w = Math.max(2, Math.min(MAX_CANVAS, (b - a) * pps)), H = h - 22;
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !live) return;
    cv.width = w; cv.height = H;
    const g = cv.getContext("2d")!;
    g.clearRect(0, 0, w, H);
    g.fillStyle = "#ffd6cf";
    const per = (SR / pps) / bucket, n = live.min.length, mid = H / 2;
    const from = rec.cycle && rec.startPos + elapsed > rec.cycle[1] ? Math.max(0, n - Math.round(((b - a) * SR) / bucket)) : 0;
    for (let x = 0; x < w; x++) {
      const i0 = from + Math.floor(x * per), i1 = Math.max(i0 + 1, from + Math.floor((x + 1) * per));
      let lo = 0, hi = 0;
      for (let i = i0; i < i1 && i < n; i++) { if (live.min[i] < lo) lo = live.min[i]; if (live.max[i] > hi) hi = live.max[i]; }
      g.fillRect(x, mid - Math.min(1, hi) * mid, 1, Math.max(1, (hi - lo) * mid));
    }
  });
  if (rec.status !== "recording" && rec.status !== "saving") return null;
  return (
    <div className="clip live" style={{ left: a * pps, width: w, top, height: h - 4 }}>
      <div className="clip-name">● Recording{rec.cycle ? " (cycle)" : ""}</div>
      <canvas ref={ref} style={{ width: w, height: H }} />
    </div>
  );
}

/** Right-click menu at the pointer. Closes on any click outside, Escape, scroll or resize. */
function ContextMenu({ x, y, onClose, children }: { x: number; y: number; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ x, y });
  useLayoutEffect(() => {
    const r = ref.current?.getBoundingClientRect();
    if (r) setPos({ x: Math.min(x, window.innerWidth - r.width - 4), y: Math.min(y, window.innerHeight - r.height - 4) });
  }, [x, y]);
  useEffect(() => {
    const down = (e: PointerEvent) => { if (!ref.current?.contains(e.target as Node)) onClose(); };
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    window.addEventListener("pointerdown", down, true);
    window.addEventListener("keydown", key, true);
    window.addEventListener("scroll", onClose, true);
    window.addEventListener("resize", onClose);
    return () => {
      window.removeEventListener("pointerdown", down, true);
      window.removeEventListener("keydown", key, true);
      window.removeEventListener("scroll", onClose, true);
      window.removeEventListener("resize", onClose);
    };
  }, [onClose]);
  return createPortal(
    <div ref={ref} className="ctx-menu" style={{ left: pos.x, top: pos.y }} onContextMenu={(e) => e.preventDefault()}>{children}</div>,
    document.body);
}

function TrackHead({ t, i, lanesOpen, toggleLanes, gridRow }: { t: Track; i: number; lanesOpen: boolean; toggleLanes: () => void; gridRow: number }) {
  const { project, run, selected, select, health, checkedOps, armed, toggleArm, inputOf, setInput, rec, selClips, setSelClips } = useStudio();
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  useEngine();
  useSyncExternalStore(recorder.subscribe, recorder.getVersion);
  const pid = project.id;
  const locks = project.locks.filter((l) => l.track === t.id);
  const pendingN = checkedOps.filter((o) => o.track === t.id).length;
  const solo = engine.isSolo(t.id);
  const isArmed = armed.includes(t.id);
  const spec = inputOf(t.id);
  const nIn = Math.max(recorder.channels, 1);
  const lanes = maxLane(t.clips) + 1;
  const deleteTrack = () => {
    setMenu(null);
    if (isArmed) toggleArm(t.id);
    const mine = new Set(t.clips.map((c) => c.id));
    if ([...selClips].some((id) => mine.has(id))) setSelClips(new Set([...selClips].filter((id) => !mine.has(id))));
    if (selected === t.id) {
      const rest = project.tracks.filter((x) => x.id !== t.id);
      select(rest[Math.min(i, rest.length - 1)]?.id ?? null);
    }
    void run("Deleting track", () => api.deleteTrack(pid, t.id), (p) => p);
  };
  return (
    <div className={`trk-head ${selected === t.id ? "sel" : ""}`} onClick={() => select(t.id)}
      onContextMenu={(e) => { e.preventDefault(); select(t.id); setMenu({ x: e.clientX, y: e.clientY }); }}
      style={{ ["--c" as string]: roleColor(t.role), gridRow, gridColumn: 1 }}>
      {menu && (
        <ContextMenu x={menu.x} y={menu.y} onClose={closeMenu}>
          <button className="ctx-item danger" disabled={rec.status !== "idle"} onClick={(e) => { e.stopPropagation(); deleteTrack(); }}
            title={rec.status !== "idle" ? "Stop recording first" : undefined}>
            Delete track<span className="ctx-hint">⌘Z undoes</span>
          </button>
        </ContextMenu>
      )}
      <div className="trk-color" />
      <div className="trk-num">{i + 1}</div>
      <div className="trk-main">
        <div className="trk-name" title={t.filename}>{t.name}</div>
        <div className="trk-role">
          <select value={t.role} className={t.role_confirmed ? "" : "unconfirmed"} onClick={(e) => e.stopPropagation()}
            onChange={(e) => { e.target.blur(); void run("Setting role", () => api.patchTrack(pid, t.id, { role: e.target.value }), (p) => p); }}>
            {health?.roles.map((r) => <option key={r} value={r}>{health.role_labels[r]}</option>)}
          </select>
          {!t.role_confirmed && (
            <button className="confirm" title={t.role_source === "filename" ? "Guessed from the name — click to confirm" : "No guess — pick a role"}
              onClick={(e) => { e.stopPropagation(); void run("Confirming role", () => api.patchTrack(pid, t.id, { role: t.role }), (p) => p); }}>✓?</button>
          )}
        </div>
        {isArmed && (
          <div className="trk-input" onClick={(e) => e.stopPropagation()}>
            <select value={`${spec.ch}:${spec.stereo ? 2 : 1}`} title="Input channel(s) this track records"
              onChange={(e) => { e.target.blur(); const [c, n] = e.target.value.split(":").map(Number); setInput(t.id, { ch: c, stereo: n === 2 }); }}>
              {Array.from({ length: nIn }, (_, c) => <option key={`m${c}`} value={`${c}:1`}>In {c + 1}</option>)}
              {Array.from({ length: Math.max(0, nIn - 1) }, (_, c) => <option key={`s${c}`} value={`${c}:2`}>In {c + 1}/{c + 2}</option>)}
            </select>
            <Meter get={() => { const v = recorder.level(spec.ch); return [v, spec.stereo ? recorder.level(spec.ch + 1) : v]; }} horizontal height={60} width={6} />
          </div>
        )}
      </div>
      <div className="trk-btns">
        <div className="trk-btn-row">
          <button className={`ms m ${t.mute ? "on" : ""}`} title="Mute (turns solo off)" onClick={(e) => { e.stopPropagation(); void toggleMute(run, pid, t); }}>M</button>
          <button className={`ms s ${solo ? "on" : ""}`} title="Solo, monitoring only (turns mute off)" onClick={(e) => { e.stopPropagation(); toggleSolo(run, pid, t); }}>S</button>
        </div>
        <div className="trk-btn-row">
          <button className={`ms r ${isArmed ? "on" : ""} ${isArmed && rec.status === "recording" ? "live" : ""}`} title="Record enable: R records into armed tracks (nothing armed → a new track)"
            onClick={(e) => { e.stopPropagation(); toggleArm(t.id); }} disabled={rec.status !== "idle"}>●</button>
          <button className={`ms l ${lanesOpen ? "on" : ""}`} title={`Show take lanes (${lanes})`} onClick={(e) => { e.stopPropagation(); toggleLanes(); }}>≡</button>
        </div>
        <div className="trk-flags">
          {locks.length > 0 && <span title={`Locked for AI: ${locks.map((l) => l.group).join(", ")}`}>🔒</span>}
          {pendingN > 0 && <span className="pend" title={`${pendingN} proposed change(s)`}>{pendingN}</span>}
        </div>
      </div>
      <Meter get={() => engine.levels(t.id)} height={ROW - 14} width={8} />
    </div>
  );
}

/** Background analysis after an import or a recording. The tracks already play. */
function ImportStatus({ imp }: { imp: Importing }) {
  const last = imp.steps[imp.steps.length - 1];
  const total = last?.total ?? imp.files, done = last?.done ?? 0;
  const err = imp.steps.find((s) => s.failed);
  if (imp.done && err) return <div className="import-status err" title={err.text}>✗ {err.text}</div>;
  if (imp.done) return <div className="import-status ok">✓ Analysis ready{last?.changeset ? " · new proposal in Changes" : ""}</div>;
  const label = !last ? "Starting analysis…"
    : last.text.startsWith("Analyzing") ? `Analyzing ${Math.min(done + 1, total)}/${total}`
    : done >= total ? "Finding clashes…" : last.text;
  return (
    <div className="import-status" title={`${last?.text ?? "Starting"} — you can already play the tracks. Auto-mix and the assistant use these measurements.`}>
      <span className="spinner" />
      <span>{label}</span>
      <span className="import-bar"><span style={{ width: `${total ? (100 * done) / total : 0}%` }} /></span>
      <span className="dim">playable now</span>
    </div>
  );
}

function Ruler({ pps, total, mode, tempo, cycle, onCycle, onSeek }: {
  pps: number; total: number; mode: "bars" | "time"; tempo: import("../api").Tempo;
  cycle: { on: boolean; L: number; R: number }; onCycle: (e: React.PointerEvent) => void; onSeek: (e: React.MouseEvent) => void;
}) {
  const ticks: React.ReactNode[] = [];
  if (mode === "time") {
    const step = [0.5, 1, 2, 5, 10, 15, 30, 60].find((s) => s * pps >= 64) ?? 60;
    for (let t = 0; t <= total + step; t += step) {
      const m = Math.floor(t / 60), s = t - m * 60;
      ticks.push(<div key={t} className="tick" style={{ left: t * pps }}><span>{step < 1 ? `${m}:${s.toFixed(1).padStart(4, "0")}` : `${m}:${String(Math.round(s)).padStart(2, "0")}`}</span></div>);
      for (let k = 1; k < 4; k++) ticks.push(<div key={`${t}-${k}`} className="tick minor" style={{ left: (t + (k * step) / 4) * pps }} />);
    }
  } else {
    for (const g of gridLines(0, total, tempo, pps)) {
      ticks.push(<div key={g.s} className={`tick ${g.bar !== null ? "" : g.strong ? "mid" : "minor"}`} style={{ left: g.s * pps }}>{g.bar !== null && <span>{g.bar}</span>}</div>);
    }
  }
  return (
    <div className="ruler" style={{ gridRow: 1, gridColumn: 2 }}>
      <div className="loc-strip" onPointerDown={onCycle} title="Drag to set the cycle (loop) range; drag its ends to adjust. / toggles cycle.">
        {cycle.R > cycle.L && <div className={`loc ${cycle.on ? "on" : ""}`} style={{ left: cycle.L * pps, width: (cycle.R - cycle.L) * pps }} />}
      </div>
      <div className="ruler-ticks" onClick={onSeek}>{ticks}</div>
    </div>
  );
}

type Gesture =
  | { kind: "move"; x0: number; y0: number; clip: Clip; tid: string; ids: Set<string>; moved: boolean; dt: number; dTrack: number; laneRow: boolean }
  | { kind: "marquee"; x0: number; y0: number; x1: number; y1: number; shift: boolean }
  | { kind: "range"; t0: number; t1: number; r0: number; r1: number }
  | { kind: "comp"; tid: string; lane: number; t0: number; t1: number; clip: Clip | null }
  | { kind: "env"; tid: string; clip: Clip; index: number; boxTop: number; boxH: number }
  | { kind: "cycle"; edge: "L" | "R" | "new"; t0: number; before: { on: boolean; L: number; R: number } };

export default function Arrange() {
  const { project, run, upload, selected, select, importing, editClips, selClips, setSelClips, rec, setError } = useStudio();
  useEngine();
  const scroll = useRef<HTMLDivElement>(null);
  const grid = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [viewW, setViewW] = useState(900);
  const [zoom, setZoom] = useState(1);
  const [drag, setDrag] = useState(false);
  const [tool, setTool] = useState<Tool>("object");
  const [snapOn, setSnapOn] = useState(() => localStorage.getItem("snap") !== "0");
  const [res, setRes] = useState<GridRes>(() => (localStorage.getItem("gridRes") as GridRes) || "beat");
  const [rulerMode, setRulerMode] = useState<"bars" | "time">(() => (localStorage.getItem("ruler") as "bars" | "time") || "bars");
  const [lanesOpen, setLanesOpen] = useState<Set<string>>(new Set());
  const [range, setRange] = useState<Range | null>(null);
  const [gesture, setGesture] = useState<Gesture | null>(null);
  const clipboard = useRef<{ tid: string; clips: Clip[] }[]>([]);
  useEffect(() => { localStorage.setItem("snap", snapOn ? "1" : "0"); localStorage.setItem("gridRes", res); localStorage.setItem("ruler", rulerMode); }, [snapOn, res, rulerMode]);

  const tracks = project.tracks;
  const tempo = project.tempo;
  const recording = rec.status === "recording" || rec.status === "saving";
  const contentEnd = Math.max(engine.duration, ...tracks.map((t) => t.duration_s), engine.cycle.on ? engine.cycle.R : 0, recording ? engine.position() + 2 : 0, 1);
  const total = contentEnd + Math.max(10, contentEnd * 0.15);
  const fit = Math.max(2, (viewW - HEAD - 24) / contentEnd);
  const zoomMax = Math.max(1, MAX_CANVAS / total / fit);
  const pps = Math.min(fit * zoom, MAX_CANVAS / total);
  const unconfirmed = tracks.filter((t) => !t.role_confirmed);

  // ---- rows ----
  const rows = useMemo(() => {
    const out: Row[] = [];
    let y = 0;
    tracks.forEach((t, i) => {
      out.push({ kind: "track", t, i, y, h: ROW }); y += ROW;
      if (lanesOpen.has(t.id)) for (let l = 0; l <= maxLane(t.clips); l++) { out.push({ kind: "lane", t, lane: l, y, h: LANE_H }); y += LANE_H; }
    });
    if (recording && rec.targets.some((x) => !x.tid)) { out.push({ kind: "new", y, h: ROW }); y += ROW; }
    return out;
  }, [tracks, lanesOpen, recording, rec.targets]);
  const trackRows = rows.filter((r): r is Extract<Row, { kind: "track" }> => r.kind === "track");
  const edges = useCallback((exclude: Set<string>) => {
    const out: number[] = [0, engine.position()];
    for (const t of tracks) for (const c of t.clips) if (!exclude.has(c.id)) out.push(sec(c.start), sec(clipEnd(c)));
    return out;
  }, [tracks]);
  const snapS = useCallback((s: number, exclude: Set<string> = new Set()) =>
    snapTime(s, { on: snapOn, tempo, res, edges: edges(exclude), pps }), [snapOn, tempo, res, edges, pps]);

  // ---- coordinates ----
  const at = (e: { clientX: number; clientY: number }) => {
    const r = grid.current!.getBoundingClientRect();
    return { t: Math.max(0, (e.clientX - r.left - HEAD) / pps), y: e.clientY - r.top - RULER };
  };
  const rowAt = (y: number) => rows.find((r) => y >= r.y && y < r.y + r.h) ?? null;
  const trackIndexAt = (y: number) => {
    const r = rowAt(y);
    if (!r) return y < 0 ? 0 : trackRows.length - 1;
    if (r.kind === "new") return trackRows.length - 1;
    return trackRows.findIndex((x) => x.t.id === r.t.id);
  };

  // ---- zoom: slider, trackpad pinch (or ⌘/Ctrl + scroll), and G (out) / H (in) as in Cubase ----
  const live = useRef({ pps, zoom, zoomMax });
  live.current = { pps, zoom, zoomMax };
  const anchor = useRef<{ time: number; x: number } | null>(null);
  const zoomTo = useCallback((next: (z: number) => number, clientX?: number) => {
    const el = scroll.current;
    if (!el) return;
    const { pps: p, zoom: z, zoomMax: zmax } = live.current;
    const nz = Math.min(zmax, Math.max(1, next(z)));
    if (Math.abs(nz - z) < 1e-4) return;
    let x: number;
    if (clientX !== undefined) x = clientX - el.getBoundingClientRect().left;
    else {
      const ph = HEAD + engine.position() * p - el.scrollLeft;
      x = ph >= HEAD && ph <= el.clientWidth ? ph : HEAD + (el.clientWidth - HEAD) / 2;
    }
    anchor.current = { time: Math.max(0, (el.scrollLeft + x - HEAD) / p), x };
    setZoom(nz);
  }, []);
  useLayoutEffect(() => {
    const a = anchor.current, el = scroll.current;
    if (!a || !el) return;
    anchor.current = null;
    el.scrollLeft = Math.max(0, a.time * pps + HEAD - a.x);
  }, [pps]);
  useEffect(() => {
    const el = scroll.current;
    if (!el) return;
    let pinch: { start: number } | null = null;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      if (pinch) return;
      zoomTo((z) => z * Math.exp(-e.deltaY * 0.01), e.clientX);
    };
    type G = Event & { scale: number; clientX: number };
    const onStart = (e: Event) => { e.preventDefault(); pinch = { start: live.current.zoom }; };
    const onChange = (e: Event) => { e.preventDefault(); const g = e as G; if (pinch) { const s = pinch.start; zoomTo(() => s * g.scale, g.clientX); } };
    const onEnd = (e: Event) => { e.preventDefault(); pinch = null; };
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("gesturestart", onStart);
    el.addEventListener("gesturechange", onChange);
    el.addEventListener("gestureend", onEnd);
    return () => {
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("gesturestart", onStart);
      el.removeEventListener("gesturechange", onChange);
      el.removeEventListener("gestureend", onEnd);
    };
  }, [zoomTo, tracks.length === 0]);

  useLayoutEffect(() => {
    const el = scroll.current!;
    const ro = new ResizeObserver(() => setViewW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => { // playhead + follow
    let raf = 0;
    const tick = () => {
      const el = scroll.current, ph = head.current;
      if (el && ph) {
        const x = HEAD + engine.position() * pps;
        ph.style.transform = `translateX(${x}px)`;
        if (engine.playing && (x > el.scrollLeft + el.clientWidth - 40 || x < el.scrollLeft + HEAD)) el.scrollLeft = x - HEAD - 40;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [pps]);

  // ---- edits ----
  const clipsOf = (tid: string) => tracks.find((t) => t.id === tid)!.clips;
  const commit = (changes: Map<string, Clip[]>, label: string) => {
    if (!changes.size) return;
    void editClips([...changes].map(([track, clips]) => ({ track, clips })), label);
  };
  const one = (tid: string, clips: Clip[], label: string) => commit(new Map([[tid, clips]]), label);

  const moveClips = (ids: Set<string>, dt: number, dTrack: number, keepLane: boolean) => {
    const next = new Map<string, Clip[]>();
    const get = (tid: string) => next.get(tid) ?? clipsOf(tid);
    const moving: { clip: Clip; to: string }[] = [];
    const minStart = Math.min(...tracks.flatMap((t) => t.clips.filter((c) => ids.has(c.id)).map((c) => c.start)));
    const d = Math.max(smp(dt), -minStart);
    tracks.forEach((t, i) => {
      const mine = t.clips.filter((c) => ids.has(c.id));
      if (!mine.length) return;
      next.set(t.id, get(t.id).filter((c) => !ids.has(c.id)));
      const j = Math.min(tracks.length - 1, Math.max(0, i + dTrack));
      for (const c of mine) moving.push({ clip: { ...c, start: c.start + d, lane: j === i || keepLane ? c.lane : 0 }, to: tracks[j].id });
    });
    for (const m of moving) next.set(m.to, [...get(m.to), m.clip]); // moved clips land on top
    commit(next, dTrack ? "Move clips to another track" : "Move clips");
  };

  const deleteSelection = () => {
    if (range) {
      const next = new Map<string, Clip[]>();
      for (const tid of range.tids) next.set(tid, eraseRange(clipsOf(tid), smp(range.a), smp(range.b)));
      commit(next, "Delete range");
      return;
    }
    if (!selClips.size) return;
    const next = new Map<string, Clip[]>();
    for (const t of tracks) if (t.clips.some((c) => selClips.has(c.id))) next.set(t.id, t.clips.filter((c) => !selClips.has(c.id)));
    commit(next, `Delete ${selClips.size} clip${selClips.size > 1 ? "s" : ""}`);
    setSelClips(new Set());
  };
  const splitSelection = () => {
    if (range) {
      const next = new Map<string, Clip[]>();
      for (const tid of range.tids) next.set(tid, splitRange(clipsOf(tid), smp(range.a), smp(range.b)));
      commit(next, "Split at range");
      return;
    }
    const p = smp(engine.position());
    const next = new Map<string, Clip[]>();
    const ids = selClips.size ? selClips : new Set((tracks.find((t) => t.id === selected)?.clips ?? []).map((c) => c.id));
    for (const t of tracks) {
      let cl = t.clips;
      for (const c of t.clips) if (ids.has(c.id)) cl = splitAt(cl, c.id, p);
      if (cl !== t.clips) next.set(t.id, cl);
    }
    commit(next, "Split at playhead");
  };
  const copySelection = () => {
    const by = new Map<string, Clip[]>();
    for (const t of tracks) { const c = t.clips.filter((x) => selClips.has(x.id)); if (c.length) by.set(t.id, c); }
    clipboard.current = [...by].map(([tid, clips]) => ({ tid, clips }));
  };
  const pasteClipboard = (t: number) => {
    const cb = clipboard.current;
    if (!cb.length) return;
    const first = Math.min(...cb.flatMap((x) => x.clips.map((c) => c.start)));
    const next = new Map<string, Clip[]>();
    const target = cb.length === 1 && selected ? selected : null;
    for (const x of cb) {
      const tid = target ?? x.tid;
      if (!tracks.some((tt) => tt.id === tid)) continue;
      const shifted = x.clips.map((c) => ({ ...c, start: c.start - first }));
      next.set(tid, pasteAt(next.get(tid) ?? clipsOf(tid), shifted, smp(t) + Math.min(...shifted.map((c) => c.start))));
    }
    commit(next, "Paste clips");
  };

  // ---- keyboard: tools 1-9, J snap, / cycle, P locators, Delete, ⌥X, ⌘C/⌘V/⌘D, G/H zoom ----
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target, e)) return;
      const mod = e.metaKey || e.ctrlKey;
      const k = e.key.toLowerCase();
      if (mod && !e.altKey) {
        if (k === "c" && selClips.size) { e.preventDefault(); copySelection(); }
        else if (k === "v") { e.preventDefault(); pasteClipboard(engine.position()); }
        else if (k === "d" && selClips.size) {
          e.preventDefault(); copySelection();
          const end = Math.max(...tracks.flatMap((t) => t.clips.filter((c) => selClips.has(c.id)).map((c) => sec(clipEnd(c)))));
          pasteClipboard(end);
        }
        return;
      }
      if (e.altKey && e.code === "KeyX") { e.preventDefault(); splitSelection(); return; }
      if (e.altKey) return;
      const t = TOOLS.find((x) => x.key === e.key);
      if (t) { e.preventDefault(); setTool(t.id); return; }
      if (k === "g") { e.preventDefault(); zoomTo((z) => z / 1.5); }
      else if (k === "h") { e.preventDefault(); zoomTo((z) => z * 1.5); }
      else if (k === "j") { e.preventDefault(); setSnapOn((s) => !s); }
      else if (e.key === "/") { e.preventDefault(); if (engine.cycle.R > engine.cycle.L) engine.setCycle({ on: !engine.cycle.on }); }
      else if (k === "p") {
        e.preventDefault();
        if (range) engine.setCycle({ L: range.a, R: range.b });
        else if (selClips.size) {
          const sel = tracks.flatMap((tt) => tt.clips.filter((c) => selClips.has(c.id)));
          engine.setCycle({ L: sec(Math.min(...sel.map((c) => c.start))), R: sec(Math.max(...sel.map(clipEnd))) });
        }
      }
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteSelection(); }
      else if (e.key === "Escape" && !recording) { setSelClips(new Set()); setRange(null); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // ---- pointer gestures ----
  const startGesture = (e: React.PointerEvent, g: Gesture) => {
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    setGesture(g);
  };
  const onClipDown = (row: Row, e: React.PointerEvent, clip: Clip, boxTop: number, boxH: number) => {
    if (e.button !== 0 || row.kind === "new") return;
    e.stopPropagation();
    const tid = row.t.id;
    const { t } = at(e);
    if (rec.status !== "idle") return;
    select(tid);
    if (tool === "split") { one(tid, splitAt(clipsOf(tid), clip.id, smp(snapS(t))), "Split clip"); return; }
    if (tool === "erase") { one(tid, clipsOf(tid).filter((c) => c.id !== clip.id), "Erase clip"); return; }
    if (tool === "mute") { one(tid, clipsOf(tid).map((c) => (c.id === clip.id ? { ...c, mute: !c.mute } : c)), clip.mute ? "Unmute clip" : "Mute clip"); return; }
    if (tool === "glue") {
      if (glueNext(clipsOf(tid), clip.id)) one(tid, glue(clipsOf(tid), clip.id), "Glue clips");
      else setError("Glue joins a clip with the next piece of the same recording (for example after a split).");
      return;
    }
    if (tool === "draw") {
      const px = e.clientX - (e.currentTarget as HTMLElement).getBoundingClientRect().left;
      const yIn = e.clientY - (grid.current!.getBoundingClientRect().top + RULER + boxTop);
      const near = clip.env.findIndex(([p, g]) => Math.abs(sec(p) * pps - px) < 7 && Math.abs(dbToF(g) * boxH - yIn) < 7);
      if (near >= 0 && e.altKey) { one(tid, clipsOf(tid).map((c) => (c.id === clip.id ? removeEnvPoint(c, near) : c)), "Remove envelope point"); return; }
      let idx = near, cur = clip;
      if (near < 0) { const r2 = setEnvPoint(clip, null, (px / pps) * SR, fToDb(yIn / boxH)); cur = r2.clip; idx = r2.index; }
      startGesture(e, { kind: "env", tid, clip: cur, index: idx, boxTop, boxH });
      return;
    }
    if (tool === "comp") {
      if (row.kind === "lane") startGesture(e, { kind: "comp", tid, lane: row.lane, t0: t, t1: t, clip });
      return;
    }
    if (tool === "range") { onLaneDown(row, e); return; }
    // object selection
    let ids = new Set(selClips);
    if (e.shiftKey) { if (ids.has(clip.id)) ids.delete(clip.id); else ids.add(clip.id); }
    else if (!ids.has(clip.id)) ids = new Set([clip.id]);
    setSelClips(ids); setRange(null);
    if (ids.has(clip.id)) startGesture(e, { kind: "move", x0: e.clientX, y0: e.clientY, clip, tid, ids, moved: false, dt: 0, dTrack: 0, laneRow: row.kind === "lane" });
  };
  const onLaneDown = (row: Row, e: React.PointerEvent) => {
    if (e.button !== 0) return;
    const { t, y } = at(e);
    if (tool === "range") {
      const ri = trackIndexAt(y), s = snapS(t);
      setSelClips(new Set());
      startGesture(e, { kind: "range", t0: s, t1: s, r0: ri, r1: ri });
      return;
    }
    if (tool === "comp" && row.kind === "lane") { startGesture(e, { kind: "comp", tid: row.t.id, lane: row.lane, t0: t, t1: t, clip: null }); return; }
    if (row.kind !== "new") select(row.t.id);
    startGesture(e, { kind: "marquee", x0: e.clientX, y0: e.clientY, x1: e.clientX, y1: e.clientY, shift: e.shiftKey });
  };
  const onMove = (e: React.PointerEvent) => {
    const g = gesture;
    if (!g) return;
    const { t, y } = at(e);
    if (g.kind === "move") {
      const moved = g.moved || Math.abs(e.clientX - g.x0) + Math.abs(e.clientY - g.y0) > 3;
      if (!moved) return;
      const raw = sec(g.clip.start) + (e.clientX - g.x0) / pps;
      const dt = (e.altKey ? Math.max(0, raw) : snapS(raw, g.ids)) - sec(g.clip.start);
      const from = trackRows.findIndex((r) => r.t.id === g.tid);
      const dTrack = g.laneRow ? 0 : trackIndexAt(y) - from;
      setGesture({ ...g, moved, dt, dTrack });
    } else if (g.kind === "marquee") setGesture({ ...g, x1: e.clientX, y1: e.clientY });
    else if (g.kind === "range") setGesture({ ...g, t1: snapS(t), r1: trackIndexAt(y) });
    else if (g.kind === "comp") setGesture({ ...g, t1: t });
    else if (g.kind === "env") {
      const r = grid.current!.getBoundingClientRect();
      const yIn = e.clientY - (r.top + RULER + g.boxTop);
      const pos = t * SR - g.clip.start;
      const res2 = setEnvPoint(g.clip, g.index, pos, fToDb(Math.min(1, Math.max(0, yIn / g.boxH))));
      setGesture({ ...g, clip: res2.clip, index: res2.index });
    } else if (g.kind === "cycle") {
      const s = snapS(t);
      if (g.edge === "L") engine.setCycle({ L: Math.min(s, engine.cycle.R - 0.05) });
      else if (g.edge === "R") engine.setCycle({ R: Math.max(s, engine.cycle.L + 0.05) });
      else engine.setCycle({ L: Math.min(g.t0, s), R: Math.max(g.t0, s) });
    }
  };
  const onUp = (e: React.PointerEvent) => {
    const g = gesture;
    setGesture(null);
    if (!g) return;
    const { t } = at(e);
    if (g.kind === "move") {
      if (g.moved && (Math.abs(g.dt) > 1e-6 || g.dTrack)) moveClips(g.ids, g.dt, g.dTrack, g.laneRow);
    } else if (g.kind === "marquee") {
      const small = Math.abs(g.x1 - g.x0) + Math.abs(g.y1 - g.y0) < 4;
      if (small) { engine.seek(t); if (!g.shift) setSelClips(new Set()); setRange(null); return; }
      const a = at({ clientX: Math.min(g.x0, g.x1), clientY: Math.min(g.y0, g.y1) }), b = at({ clientX: Math.max(g.x0, g.x1), clientY: Math.max(g.y0, g.y1) });
      const ids = new Set(g.shift ? selClips : []);
      for (const r of rows) {
        if (r.kind === "new" || r.y + r.h < a.y || r.y > b.y) continue;
        for (const c of r.t.clips) {
          if (r.kind === "lane" && c.lane !== r.lane) continue;
          if (sec(clipEnd(c)) > a.t && sec(c.start) < b.t) ids.add(c.id);
        }
      }
      setSelClips(ids); setRange(null);
    } else if (g.kind === "range") {
      if (Math.abs(g.t1 - g.t0) < 1e-3) { setRange(null); engine.seek(g.t0); return; }
      const [r0, r1] = [Math.min(g.r0, g.r1), Math.max(g.r0, g.r1)];
      setRange({ a: Math.min(g.t0, g.t1), b: Math.max(g.t0, g.t1), tids: trackRows.slice(r0, r1 + 1).map((r) => r.t.id) });
    } else if (g.kind === "comp") {
      const a = Math.min(g.t0, g.t1), b = Math.max(g.t0, g.t1);
      if ((b - a) * pps < 3) { if (g.clip) one(g.tid, toFront(clipsOf(g.tid), g.clip.id), "Comp: take to front"); return; }
      const sa = snapS(a), sb = snapS(b);
      if (sb > sa) one(g.tid, compRange(clipsOf(g.tid), g.lane, smp(sa), smp(sb)), `Comp: take ${g.lane + 1}`);
    } else if (g.kind === "env") {
      one(g.tid, clipsOf(g.tid).map((c) => (c.id === g.clip.id ? g.clip : c)), "Clip volume envelope");
    } else if (g.kind === "cycle" && (engine.cycle.R - engine.cycle.L) * pps < 4) {
      engine.setCycle(g.before); // a click, not a drag: leave the cycle as it was
    }
  };

  const onCycleDown = (e: React.PointerEvent) => {
    const { t } = at(e);
    const { L, R } = engine.cycle;
    const near = (s: number) => Math.abs(s - t) * pps < 6;
    const edge = R > L && near(L) ? "L" : R > L && near(R) ? "R" : "new";
    const before = { ...engine.cycle };
    if (edge === "new") engine.setCycle({ L: snapS(t), R: snapS(t), on: true });
    startGesture(e, { kind: "cycle", edge, t0: snapS(t), before });
  };
  const seekAt = (e: React.MouseEvent) => engine.seek(snapS(at(e).t));

  // ---- render ----
  const g = gesture;
  const ghost = g?.kind === "move" && g.moved ? g : null;
  const envLive = g?.kind === "env" ? g : null;
  const runsOf = (t: Track) => audibleRuns(t.clips);
  const lines = rulerMode === "bars" ? gridLines(0, total, tempo, pps) : [];
  const height = rows.reduce((h, r) => Math.max(h, r.y + r.h), 0);
  const marquee = g?.kind === "marquee" && Math.abs(g.x1 - g.x0) + Math.abs(g.y1 - g.y0) >= 4 ? g : null;
  const rangeLive = g?.kind === "range" ? (() => {
    const [r0, r1] = [Math.min(g.r0, g.r1), Math.max(g.r0, g.r1)];
    return { a: Math.min(g.t0, g.t1), b: Math.max(g.t0, g.t1), tids: trackRows.slice(r0, r1 + 1).map((r) => r.t.id) };
  })() : range;
  const compLive = g?.kind === "comp" ? g : null;
  const showGrid = tracks.length > 0 || recording;

  const renderClip = (row: Row & { kind: "track" | "lane" }, c: Clip, top: number, h: number, lit: { a: number; b: number }[] | null, dim: boolean) => {
    const shown = envLive && envLive.clip.id === c.id ? envLive.clip : c;
    const moving = ghost && ghost.ids.has(c.id);
    return (
      <ClipBox key={c.id + (moving ? "-src" : "")} clip={shown} name={c.lane > 0 ? `${row.t.name} · take ${c.lane + 1}` : row.t.name}
        color={roleColor(row.t.role)} pps={pps} h={h} top={top} sel={selClips.has(c.id)} lit={lit} dim={dim || !!moving} tool={tool}
        onDown={(e, clip, bt, bh) => onClipDown(row, e, clip, row.y + bt, bh)} />
    );
  };

  return (
    <div className="arrange">
      <div className="pane-bar">
        <span className="pane-title">Tracks</span>
        <button className="btn sm" onClick={() => fileRef.current?.click()}>+ Import audio</button>
        <button className="btn sm" title="An empty audio track to arm and record into" onClick={() => run("New track", () => api.emptyTrack(project.id), (r) => r.project)}>+ Track</button>
        <input ref={fileRef} type="file" multiple hidden accept="audio/*,video/mp4,.wav,.flac,.aif,.aiff,.mp3,.m4a,.mp4,.aac,.ogg,.opus,.mov,.webm"
          onChange={(e) => { if (e.target.files) upload(e.target.files); e.target.value = ""; }} />
        {unconfirmed.length > 0 && (
          <div className="notice">
            {unconfirmed.length} role{unconfirmed.length > 1 ? "s" : ""} to check (amber) — the AI mixes by role
            <button className="btn sm accent" onClick={async () => { for (const t of unconfirmed) await run(`Confirming ${t.name}`, () => api.patchTrack(project.id, t.id, { role: t.role }), (p) => p); }}>Confirm all</button>
          </div>
        )}
        {importing && importing.pid === project.id && <ImportStatus imp={importing} />}
        <div className="tp-spacer" />
        <span className="dim" title="Pinch on the trackpad (or ⌘ + scroll) over the tracks, or press G to zoom out and H to zoom in">Zoom <kbd>G</kbd><kbd>H</kbd></span>
        <input type="range" min={1} max={zoomMax} step="any" value={Math.min(zoom, zoomMax)} title="Zoom (G out, H in, or pinch)"
          onChange={(e) => { const v = parseFloat(e.target.value); zoomTo(() => v); }} />
      </div>
      <ArrangeTools tool={tool} setTool={setTool} snapOn={snapOn} setSnapOn={setSnapOn} res={res} setRes={setRes}
        rulerMode={rulerMode} setRulerMode={setRulerMode} hasRange={!!range} />
      <div className={`arr-scroll ${drag ? "drop" : ""}`} ref={scroll}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }}>
        {!showGrid ? (
          <div className="drop-empty" onClick={() => fileRef.current?.click()}>
            <div className="big">Drop stems here</div>
            <div>WAV, FLAC, AIFF, MP3, MP4/M4A… all starting at 0:00 — or click to browse</div>
            <div>…or press <kbd>R</kbd> to record from your microphone</div>
            <div className="dim">e.g. datasets/musdb18hq/test/&lt;song&gt;/ vocals, drums, bass, other</div>
          </div>
        ) : (
          <div className={`arr-grid tool-${tool}`} ref={grid} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={() => setGesture(null)}
            style={{ gridTemplateColumns: `${HEAD}px ${total * pps}px`, gridTemplateRows: `${RULER}px ${rows.map((r) => `${r.h}px`).join(" ")}` }}>
            <div className="arr-corner" style={{ gridRow: 1, gridColumn: 1 }}>{tracks.length} tracks{snapOn ? " · snap" : ""}</div>
            <Ruler pps={pps} total={total} mode={rulerMode} tempo={tempo} cycle={engine.cycle} onCycle={onCycleDown} onSeek={seekAt} />
            <div className="arr-gridlines" style={{ gridRow: `2 / span ${Math.max(1, rows.length)}`, height }}>
              {lines.map((l) => <div key={l.s} className={`gl ${l.bar !== null || l.strong ? "bar" : ""}`} style={{ left: l.s * pps }} />)}
              {engine.cycle.on && engine.cycle.R > engine.cycle.L && <div className="cycle-band" style={{ left: engine.cycle.L * pps, width: (engine.cycle.R - engine.cycle.L) * pps }} />}
            </div>
            {rows.map((row, ri) => {
              const at2 = { gridRow: ri + 2 };
              if (row.kind === "new") {
                const tg = rec.targets.find((x) => !x.tid)!;
                return [
                  <div key="h-new" className="trk-head new-rec" style={{ ...at2, gridColumn: 1 }}><div className="trk-main"><div className="trk-name">● {tg.target.slice(4)}</div><div className="dim">new track</div></div></div>,
                  <div key="l-new" className="lane" style={{ ...at2, gridColumn: 2 }}><LiveTake ch={tg.spec.ch} top={4} h={ROW} pps={pps} /></div>,
                ];
              }
              const t = row.t;
              const inRange = rangeLive && rangeLive.tids.includes(t.id) && row.kind === "track";
              if (row.kind === "lane") {
                const runs = runsOf(t);
                return [
                  <div key={`h${t.id}-${row.lane}`} className="trk-lanehead" style={{ ["--c" as string]: roleColor(t.role), ...at2, gridColumn: 1 }}>Take {row.lane + 1}</div>,
                  <div key={`l${t.id}-${row.lane}`} className="lane take-lane" style={{ ...at2, gridColumn: 2 }} onPointerDown={(e) => onLaneDown(row, e)}>
                    {t.clips.filter((c) => c.lane === row.lane).map((c) => renderClip(row, c, 2, LANE_H, runs.filter((r) => r.id === c.id), true))}
                    {compLive && compLive.tid === t.id && compLive.lane === row.lane && (
                      <div className="range-sel" style={{ left: Math.min(compLive.t0, compLive.t1) * pps, width: Math.abs(compLive.t1 - compLive.t0) * pps }} />
                    )}
                  </div>,
                ];
              }
              const armedTarget = recording ? rec.targets.find((x) => x.tid === t.id) : null;
              return [
                <TrackHead key={`h${t.id}`} t={t} i={row.i} gridRow={ri + 2} lanesOpen={lanesOpen.has(t.id)}
                  toggleLanes={() => setLanesOpen((s) => { const n = new Set(s); if (n.has(t.id)) n.delete(t.id); else n.add(t.id); return n; })} />,
                <div key={`l${t.id}`} className={`lane ${selected === t.id ? "sel" : ""}`} style={{ ...at2, gridColumn: 2 }} onPointerDown={(e) => onLaneDown(row, e)}>
                  {engine.isLoading(t.id) && <div className="lane-loading">rendering…</div>}
                  {t.clips.map((c) => renderClip(row, c, 4, ROW, null, false))}
                  {inRange && <div className="range-sel" style={{ left: rangeLive!.a * pps, width: (rangeLive!.b - rangeLive!.a) * pps }} />}
                  {armedTarget && <LiveTake ch={armedTarget.spec.ch} top={4} h={ROW} pps={pps} />}
                </div>,
              ];
            })}
            {ghost && (
              <div className="ghost-layer" style={{ gridRow: `2 / span ${rows.length}`, height }}>
                {tracks.flatMap((t) => t.clips.filter((c) => ghost.ids.has(c.id)).map((c) => {
                  const from = trackRows.findIndex((r) => r.t.id === t.id);
                  const to = trackRows[Math.min(trackRows.length - 1, Math.max(0, from + ghost.dTrack))];
                  const srcRow = rows.find((r) => r.kind === "lane" && r.t.id === t.id && r.lane === c.lane && ghost.laneRow);
                  const y = (srcRow ?? to).y;
                  return <div key={c.id} className="ghost-clip" style={{ left: (sec(c.start) + ghost.dt) * pps, width: sec(c.length) * pps, top: y + 4, height: (srcRow ? LANE_H : ROW) - 8 }} />;
                }))}
              </div>
            )}
            {marquee && (() => {
              const r = grid.current!.getBoundingClientRect();
              return <div className="marquee" style={{ left: Math.min(marquee.x0, marquee.x1) - r.left, top: Math.min(marquee.y0, marquee.y1) - r.top, width: Math.abs(marquee.x1 - marquee.x0), height: Math.abs(marquee.y1 - marquee.y0) }} />;
            })()}
            <div className="playhead" ref={head} />
          </div>
        )}
      </div>
    </div>
  );
}
