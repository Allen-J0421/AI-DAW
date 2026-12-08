// The arrangement toolbar: Cubase's project-window tools (same number keys), snap and grid,
// ruler format, tempo, cycle, click / count-in, and the input (recording) settings.
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { api } from "../api";
import { engine } from "../audio/engine";
import type { ClickMode } from "../audio/metronome";
import { recorder } from "../audio/recorder";
import { GRID_RES, type GridRes } from "../lib/grid";
import { useEngine, useStudio } from "../studio";
import { Meter } from "./controls";

export type Tool = "object" | "range" | "split" | "glue" | "erase" | "mute" | "draw" | "comp";
export const TOOLS: { id: Tool; key: string; icon: string; label: string; help: string }[] = [
  { id: "object", key: "1", icon: "↖", label: "Object Selection", help: "Select clips (drag a box, ⇧ adds). Drag to move, also to another track; ⌥ while dragging ignores snap. Delete erases, ⌘C/⌘V/⌘D copy, paste at the playhead, duplicate." },
  { id: "range", key: "2", icon: "⇹", label: "Range Selection", help: "Drag a time range over tracks. Delete removes the audio in it, ⌥X splits at its edges, P sets the cycle to it." },
  { id: "split", key: "3", icon: "✂", label: "Split", help: "Click a clip to cut it there (snapped). ⌥X splits the selected clips at the playhead." },
  { id: "glue", key: "4", icon: "⊕", label: "Glue", help: "Click a clip to join it with the next piece of the same recording." },
  { id: "erase", key: "5", icon: "⌫", label: "Erase", help: "Click a clip to delete it. The audio stays stored, so ⌘Z brings it back." },
  { id: "mute", key: "7", icon: "⊘", label: "Mute", help: "Click a clip to mute or unmute it. A muted clip lets the one underneath play." },
  { id: "draw", key: "8", icon: "✎", label: "Draw", help: "Click or drag on a clip to draw its volume curve (0 dB is a quarter down). ⌥-click removes a point." },
  { id: "comp", key: "9", icon: "⧉", label: "Comp", help: "In take lanes (≡ on a track): drag over a take to use that part of it; click a take to bring it all to the front." },
];

function Popover({ label, title, children, active }: { label: React.ReactNode; title: string; children: React.ReactNode; active?: boolean }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    window.addEventListener("mousedown", close);
    return () => window.removeEventListener("mousedown", close);
  }, [open]);
  return (
    <div className="pop-wrap" ref={ref}>
      <button className={`tb ${active ? "on" : ""} ${open ? "open" : ""}`} title={title} onClick={() => setOpen((o) => !o)}>{label}</button>
      {open && <div className="popover">{children}</div>}
    </div>
  );
}

function TempoPanel() {
  const { project, run } = useStudio();
  const t = project.tempo;
  const [bpm, setBpm] = useState(String(t.bpm));
  const [offset, setOffset] = useState(String(t.offset_s));
  const [detected, setDetected] = useState<{ bpm: number | null; offset_s: number; confidence: number } | null>(null);
  const taps = useRef<number[]>([]);
  useEffect(() => { setBpm(String(t.bpm)); setOffset(String(t.offset_s)); }, [t.bpm, t.offset_s]);
  const save = (p: Partial<typeof t>) => run("Setting tempo", () => api.setTempo(project.id, { ...t, ...p }), (r) => r);
  const tap = () => {
    const now = performance.now();
    taps.current = [...taps.current.filter((x) => now - x < 3000), now].slice(-6);
    const ts = taps.current;
    if (ts.length >= 3) {
      const avg = (ts[ts.length - 1] - ts[0]) / (ts.length - 1);
      setBpm((60000 / avg).toFixed(1));
    }
  };
  return (
    <div className="panel-form">
      <h4>Tempo &amp; grid</h4>
      <label>Tempo <input type="number" min={20} max={300} step={0.1} value={bpm} onChange={(e) => setBpm(e.target.value)}
        onBlur={() => { const v = parseFloat(bpm); if (v >= 20 && v <= 300 && v !== t.bpm) void save({ bpm: v }); }}
        onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} /> BPM</label>
      <label>Meter <select value={`${t.sig[0]}/${t.sig[1]}`} onChange={(e) => { const [a, b] = e.target.value.split("/").map(Number); void save({ sig: [a, b] }); }}>
        {["4/4", "3/4", "2/4", "5/4", "6/8", "7/8", "12/8"].map((s) => <option key={s}>{s}</option>)}
      </select></label>
      <label title="Where bar 1 starts, in seconds from 0:00">Bar 1 at <input type="number" min={0} step={0.001} value={offset} onChange={(e) => setOffset(e.target.value)}
        onBlur={() => { const v = parseFloat(offset); if (v >= 0 && v !== t.offset_s) void save({ offset_s: v }); }}
        onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} /> s</label>
      <div className="row">
        <button className="btn sm" onClick={tap} title="Tap along to the beat (3+ taps)">Tap</button>
        {bpm !== String(t.bpm) && <button className="btn sm accent" onClick={() => { const v = parseFloat(bpm); if (v >= 20 && v <= 300) void save({ bpm: v }); }}>Use {bpm}</button>}
        <button className="btn sm" disabled={!project.tracks.length} title="Estimate from the drums and bass (or everything)"
          onClick={async () => { const r = await run("Detecting tempo", () => api.detectTempo(project.id), () => null); if (r) setDetected(r); }}>Detect</button>
      </div>
      {detected && (
        <div className="detected">
          {detected.bpm ? <>Sounds like <b>{detected.bpm} BPM</b>, first beat at {detected.offset_s.toFixed(3)} s{detected.confidence < 0.3 ? " (not sure)" : ""}
            <button className="btn sm accent" onClick={() => { void save({ bpm: detected.bpm!, offset_s: detected.offset_s }); setDetected(null); }}>Apply</button></>
            : "No steady beat found."}
        </div>
      )}
    </div>
  );
}

function InputPanel() {
  const { recSettings, setRecSettings, setError } = useStudio();
  useSyncExternalStore(recorder.subscribe, recorder.getVersion);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  useEffect(() => { recorder.devices().then(setDevices).catch(() => undefined); }, [recorder.isOpen]);
  const openDev = (id: string) => {
    setRecSettings({ deviceId: id });
    recorder.open(id).then(() => recorder.devices().then(setDevices)).catch((e) => setError((e as Error).message));
  };
  return (
    <div className="panel-form">
      <h4>Recording input</h4>
      {!recorder.isOpen ? (
        <button className="btn sm accent" onClick={() => openDev(recSettings.deviceId)}>Enable microphone / interface</button>
      ) : (
        <>
          <label>Device <select value={recorder.deviceId} onChange={(e) => openDev(e.target.value)}>
            {devices.map((d) => <option key={d.deviceId} value={d.deviceId}>{d.label || "Input"}</option>)}
          </select></label>
          <div className="in-meters">
            {Array.from({ length: recorder.channels }, (_, c) => (
              <div key={c} className="in-meter"><span>In {c + 1}</span><Meter get={() => { const v = recorder.level(c); return [v, v]; }} horizontal height={120} width={6} /></div>
            ))}
          </div>
          <div className="dim">{recorder.channels} input channel{recorder.channels > 1 ? "s" : ""}. Arm tracks with ● and pick each one's input.</div>
        </>
      )}
      <label className="check"><input type="checkbox" checked={recSettings.monitor} onChange={(e) => setRecSettings({ monitor: e.target.checked })} />
        Monitor armed inputs through the app <span className="dim">(adds a little delay; use headphones)</span></label>
      <label>Click <select value={recSettings.click} onChange={(e) => setRecSettings({ click: e.target.value as ClickMode })}>
        <option value="off">Off</option><option value="record">While recording</option><option value="always">Always</option>
      </select></label>
      <label>Count-in <select value={recSettings.countIn} onChange={(e) => setRecSettings({ countIn: Number(e.target.value) })}>
        <option value={0}>None</option><option value={1}>1 bar</option><option value={2}>2 bars</option>
      </select></label>
      <label title="If recordings land consistently early, raise this; late, lower it. Test by clapping along to a drum track.">
        Latency offset <input type="number" step={1} value={recSettings.latencyMs} onChange={(e) => setRecSettings({ latencyMs: Number(e.target.value) || 0 })} /> ms</label>
      <div className="dim">Measured automatically: {(recorder.latency(0) * 1000).toFixed(1)} ms. Record with headphones so the song doesn't bleed into the microphone.</div>
    </div>
  );
}

export function ArrangeTools({ tool, setTool, snapOn, setSnapOn, res, setRes, rulerMode, setRulerMode, hasRange }: {
  tool: Tool; setTool: (t: Tool) => void; snapOn: boolean; setSnapOn: (f: (s: boolean) => boolean) => void;
  res: GridRes; setRes: (r: GridRes) => void; rulerMode: "bars" | "time"; setRulerMode: (m: "bars" | "time") => void; hasRange: boolean;
}) {
  const { project, recSettings, setRecSettings } = useStudio();
  useEngine();
  const cyc = engine.cycle;
  return (
    <div className="arr-tools">
      <div className="tb-group">
        {TOOLS.map((t) => (
          <button key={t.id} className={`tb tool ${tool === t.id ? "on" : ""}`} title={`${t.label} (${t.key}) — ${t.help}`} onClick={() => setTool(t.id)}>
            <span className="ti">{t.icon}</span><span className="tl">{t.label.split(" ")[0]}</span>
          </button>
        ))}
      </div>
      <div className="tb-group">
        <button className={`tb ${snapOn ? "on" : ""}`} title="Snap to grid and clip edges (J)" onClick={() => setSnapOn((s) => !s)}>Snap</button>
        <select className="tb-sel" value={res} title="Grid" onChange={(e) => { e.target.blur(); setRes(e.target.value as GridRes); }}>
          {GRID_RES.map((r) => <option key={r} value={r}>{r === "bar" ? "Bar" : r === "beat" ? "Beat" : r}</option>)}
        </select>
        <button className="tb" title="Ruler: bars and beats, or minutes and seconds" onClick={() => setRulerMode(rulerMode === "bars" ? "time" : "bars")}>
          {rulerMode === "bars" ? "Bars" : "Time"}
        </button>
      </div>
      <div className="tb-group">
        <Popover label={<>♩ {project.tempo.bpm} · {project.tempo.sig[0]}/{project.tempo.sig[1]}</>} title="Tempo, meter, tap and detect"><TempoPanel /></Popover>
        <button className={`tb ${cyc.on ? "on cycle" : ""}`} disabled={cyc.R - cyc.L < 0.05}
          title={cyc.R - cyc.L < 0.05 ? "Drag in the top strip of the ruler to set a cycle range (or P with a range)" : "Cycle: loop playback and recording between the locators (/)"}
          onClick={() => engine.setCycle({ on: !cyc.on })}>⟲ Cycle</button>
        <button className={`tb ${recSettings.click !== "off" ? "on" : ""}`} title={`Click: ${recSettings.click === "off" ? "off" : recSettings.click === "record" ? "while recording" : "always"} (click to change)`}
          onClick={() => setRecSettings({ click: recSettings.click === "off" ? "record" : recSettings.click === "record" ? "always" : "off" })}>
          {recSettings.click === "always" ? "Click ∞" : recSettings.click === "record" ? "Click ●" : "Click"}
        </button>
        <Popover label={<>🎙 Input</>} title="Microphone / interface, monitoring, count-in, latency" active={recorder.isOpen}><InputPanel /></Popover>
      </div>
      {hasRange && <span className="dim hint">Range: <kbd>Del</kbd> remove · <kbd>⌥X</kbd> split · <kbd>P</kbd> cycle</span>}
    </div>
  );
}
