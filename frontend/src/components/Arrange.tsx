import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { api, type Track } from "../api";
import { engine } from "../audio/engine";
import { roleColor } from "../lib/format";
import { useEngine, useStudio, type Importing } from "../studio";
import { toggleMute, toggleSolo } from "../lib/monitor";
import { Meter } from "./controls";

const HEAD = 232, ROW = 72, MAX_CANVAS = 30000;

function Region({ track, pps, selected }: { track: Track; pps: number; selected: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const v = useEngine();
  const peaks = engine.peaks(track.id);
  const loading = engine.isLoading(track.id);
  const dur = peaks ? (peaks.min.length * peaks.samplesPerBucket) / peaks.sr : track.duration_s;
  const width = Math.max(1, Math.round(dur * pps));
  const color = roleColor(track.role);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !peaks) return;
    const H = ROW - 26, dpr = window.devicePixelRatio || 1;
    cv.width = width; cv.height = H * dpr;
    const g = cv.getContext("2d")!;
    g.setTransform(1, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, H);
    const per = peaks.min.length / width, mid = H / 2;
    g.fillStyle = color;
    g.globalAlpha = 0.95;
    for (let x = 0; x < width; x++) {
      const a = Math.floor(x * per), b = Math.max(a + 1, Math.floor((x + 1) * per));
      let lo = 0, hi = 0;
      for (let i = a; i < b && i < peaks.min.length; i++) { if (peaks.min[i] < lo) lo = peaks.min[i]; if (peaks.max[i] > hi) hi = peaks.max[i]; }
      const y0 = mid - hi * mid * 0.95, y1 = mid - lo * mid * 0.95;
      g.fillRect(x, y0, 1, Math.max(1, y1 - y0));
    }
  }, [peaks, width, color, v]);
  return (
    <div className={`region ${selected ? "sel" : ""} ${track.mute ? "muted" : ""}`} style={{ width, ["--c" as string]: color }}>
      <div className="region-name">{track.name}{loading && " · loading…"}</div>
      {peaks ? <canvas ref={ref} style={{ width, height: ROW - 26 }} /> : <div className="region-empty">{loading ? "loading audio…" : ""}</div>}
    </div>
  );
}

function Ruler({ pps, duration }: { pps: number; duration: number }) {
  const step = [0.5, 1, 2, 5, 10, 15, 30, 60].find((s) => s * pps >= 64) ?? 60;
  const ticks = [];
  for (let t = 0; t <= duration + step; t += step) {
    const m = Math.floor(t / 60), s = t - m * 60;
    ticks.push(
      <div key={t} className="tick" style={{ left: t * pps }}>
        <span>{step < 1 ? `${m}:${s.toFixed(1).padStart(4, "0")}` : `${m}:${String(Math.round(s)).padStart(2, "0")}`}</span>
      </div>,
    );
    for (let k = 1; k < 4; k++) ticks.push(<div key={`${t}-${k}`} className="tick minor" style={{ left: (t + (k * step) / 4) * pps }} />);
  }
  return <>{ticks}</>;
}

function TrackHead({ t, i }: { t: Track; i: number }) {
  const { project, run, selected, select, health, checkedOps } = useStudio();
  useEngine();
  const pid = project.id;
  const locks = project.locks.filter((l) => l.track === t.id);
  const pendingN = checkedOps.filter((o) => o.track === t.id).length;
  const solo = engine.isSolo(t.id);
  return (
    <div className={`trk-head ${selected === t.id ? "sel" : ""}`} onClick={() => select(t.id)} style={{ ["--c" as string]: roleColor(t.role) }}>
      <div className="trk-color" />
      <div className="trk-num">{i + 1}</div>
      <div className="trk-main">
        <div className="trk-name" title={t.filename}>{t.name}</div>
        <div className="trk-role">
          <select value={t.role} className={t.role_confirmed ? "" : "unconfirmed"} onClick={(e) => e.stopPropagation()}
            onChange={(e) => run("Setting role", () => api.patchTrack(pid, t.id, { role: e.target.value }), (p) => p)}>
            {health?.roles.map((r) => <option key={r} value={r}>{health.role_labels[r]}</option>)}
          </select>
          {!t.role_confirmed && (
            <button className="confirm" title={t.role_source === "filename" ? "Guessed from the filename — click to confirm" : "No guess — pick a role"}
              onClick={(e) => { e.stopPropagation(); void run("Confirming role", () => api.patchTrack(pid, t.id, { role: t.role }), (p) => p); }}>✓?</button>
          )}
        </div>
      </div>
      <div className="trk-btns">
        <button className={`ms m ${t.mute ? "on" : ""}`} title="Mute (turns solo off)" onClick={(e) => { e.stopPropagation(); void toggleMute(run, pid, t); }}>M</button>
        <button className={`ms s ${solo ? "on" : ""}`} title="Solo, monitoring only (turns mute off)" onClick={(e) => { e.stopPropagation(); toggleSolo(run, pid, t); }}>S</button>
        <div className="trk-flags">
          {locks.length > 0 && <span title={`Locked for AI: ${locks.map((l) => l.group).join(", ")}`}>🔒</span>}
          {pendingN > 0 && <span className="pend" title={`${pendingN} proposed change(s)`}>{pendingN}</span>}
        </div>
      </div>
      <Meter get={() => engine.levels(t.id)} height={ROW - 14} width={8} />
    </div>
  );
}

/** Background analysis after an import. The tracks already play; this is the measuring that
 *  Auto-mix, chat and the Analysis tab use. */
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

export default function Arrange() {
  const { project, run, upload, selected, importing } = useStudio();
  useEngine();
  const scroll = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [viewW, setViewW] = useState(900);
  const [zoom, setZoom] = useState(1);
  const [drag, setDrag] = useState(false);
  const duration = Math.max(engine.duration, ...project.tracks.map((t) => t.duration_s), 1);
  const fit = Math.max(2, (viewW - HEAD - 24) / duration);
  const zoomMax = Math.max(1, MAX_CANVAS / duration / fit); // beyond this the waveform canvas can't get wider
  const pps = Math.min(fit * zoom, MAX_CANVAS / duration);
  const unconfirmed = project.tracks.filter((t) => !t.role_confirmed);

  // ---- zoom: slider, trackpad pinch (or ⌘/Ctrl + scroll), and G (out) / H (in) as in Cubase ----
  const live = useRef({ pps, zoom, zoomMax });
  live.current = { pps, zoom, zoomMax };
  const anchor = useRef<{ time: number; x: number } | null>(null);
  /** Zoom while keeping one point of the timeline still: the pointer, else the playhead if it is
   *  on screen, else the middle of the view. */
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
  useLayoutEffect(() => { // after a zoom, scroll so the anchor point is where it was
    const a = anchor.current, el = scroll.current;
    if (!a || !el) return;
    anchor.current = null;
    el.scrollLeft = Math.max(0, a.time * pps + HEAD - a.x);
  }, [pps]);

  useEffect(() => {
    const el = scroll.current;
    if (!el) return;
    let gesture: { start: number } | null = null; // Safari pinch
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return; // a trackpad pinch arrives as Ctrl + wheel; plain scrolling still scrolls
      e.preventDefault(); // and keep the browser from zooming the whole page
      if (gesture) return;
      zoomTo((z) => z * Math.exp(-e.deltaY * 0.01), e.clientX);
    };
    type Gesture = Event & { scale: number; clientX: number };
    const onGestureStart = (e: Event) => { e.preventDefault(); gesture = { start: live.current.zoom }; };
    const onGestureChange = (e: Event) => {
      e.preventDefault();
      const g = e as Gesture;
      if (gesture) { const start = gesture.start; zoomTo(() => start * g.scale, g.clientX); }
    };
    const onGestureEnd = (e: Event) => { e.preventDefault(); gesture = null; };
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("gesturestart", onGestureStart);
    el.addEventListener("gesturechange", onGestureChange);
    el.addEventListener("gestureend", onGestureEnd);
    return () => {
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("gesturestart", onGestureStart);
      el.removeEventListener("gesturechange", onGestureChange);
      el.removeEventListener("gestureend", onGestureEnd);
    };
  }, [zoomTo]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "g") { e.preventDefault(); zoomTo((z) => z / 1.5); }
      else if (k === "h") { e.preventDefault(); zoomTo((z) => z * 1.5); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [zoomTo]);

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

  const seekAt = (e: React.MouseEvent) => {
    const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
    engine.seek(Math.max(0, (e.clientX - rect.left) / pps));
  };

  return (
    <div className="arrange">
      <div className="pane-bar">
        <span className="pane-title">Tracks</span>
        <button className="btn sm" onClick={() => fileRef.current?.click()}>+ Import audio</button>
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
      <div className={`arr-scroll ${drag ? "drop" : ""}`} ref={scroll}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }}>
        {project.tracks.length === 0 ? (
          <div className="drop-empty" onClick={() => fileRef.current?.click()}>
            <div className="big">Drop stems here</div>
            <div>WAV, FLAC, AIFF, MP3, MP4/M4A… all starting at 0:00 — or click to browse</div>
            <div className="dim">e.g. datasets/musdb18hq/test/&lt;song&gt;/ vocals, drums, bass, other</div>
          </div>
        ) : (
          <div className="arr-grid" style={{ gridTemplateColumns: `${HEAD}px ${duration * pps + 40}px` }}>
            <div className="arr-corner">{project.tracks.length} tracks</div>
            <div className="ruler" onClick={seekAt}><Ruler pps={pps} duration={duration} /></div>
            {project.tracks.map((t, i) => [
              <TrackHead key={`h${t.id}`} t={t} i={i} />,
              <div key={`l${t.id}`} className={`lane ${selected === t.id ? "sel" : ""}`} onClick={seekAt}><Region track={t} pps={pps} selected={selected === t.id} /></div>,
            ])}
            <div className="playhead" ref={head} />
          </div>
        )}
      </div>
    </div>
  );
}
