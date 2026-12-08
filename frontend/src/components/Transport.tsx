import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { engine } from "../audio/engine";
import { fmtTime } from "../lib/format";
import { useEngine, useStudio } from "../studio";
import { Meter } from "./controls";

function Clock() {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    let raf = 0;
    const tick = () => { if (ref.current) ref.current.textContent = fmtTime(engine.position()); raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);
  return <span ref={ref} className="lcd-time">00:00.000</span>;
}

export default function Transport({ busy, onHub, mixerOpen, toggleMixer }: { busy: string | null; onHub: () => void; mixerOpen: boolean; toggleMixer: () => void }) {
  const { project, analysis, health, run, audition, agent } = useStudio();
  useEngine();
  const [exp, setExp] = useState<{ wav: string; json: string; report: Record<string, number | boolean> } | null>(null);
  const pid = project.id;
  const canMix = project.tracks.length > 0 && project.tracks.every((t) => t.role_confirmed);

  useEffect(() => { // stop at the end of the song
    let raf = 0;
    const tick = () => { if (engine.playing && engine.position() >= engine.duration - 0.01) engine.stop(); raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <div className="transport">
      <button className="brand" onClick={onHub} title="Projects">◆ AI DAW</button>
      <div className="proj-name" onClick={onHub}>{project.name}</div>

      <div className="tp-group">
        <button className="tp-btn" title="Go to start (Return)" onClick={() => engine.seek(0)}>⏮</button>
        <button className="tp-btn" title="Stop" onClick={() => engine.stop()}>■</button>
        <button className={`tp-btn play ${engine.playing ? "on" : ""}`} title="Play / pause (Space)" onClick={() => engine.toggle()} disabled={!engine.duration}>
          {engine.playing ? "❚❚" : "▶"}
        </button>
      </div>

      <div className="lcd">
        <Clock />
        <div className="lcd-sub">
          <span>{engine.duration ? `/ ${fmtTime(engine.duration)}` : "no audio"}</span>
          <span>{analysis?.mix_lufs_estimate != null ? `mix ≈ ${analysis.mix_lufs_estimate.toFixed(1)} LUFS` : ""}</span>
        </div>
      </div>

      <div className={`ab ${audition ? "" : "off"}`} title={audition ? "Compare (C). Loudness-matched, so you judge the mix, not the volume." : "Nothing proposed to compare"}>
        <button className={engine.slot === "A" ? "on" : ""} disabled={!audition} onClick={() => engine.setSlot("A")}>A<small>current</small></button>
        <button className={engine.slot === "B" ? "on b" : ""} disabled={!audition} onClick={() => engine.setSlot("B")}>B<small>proposed</small></button>
      </div>

      <Meter get={() => engine.masterLevels()} horizontal height={150} width={14} />

      <div className="tp-spacer" />
      {busy && <div className="busy"><span className="spinner" />{busy}…</div>}

      <div className="tp-group">
        <button className="tp-btn" title="Undo (⌘Z)" disabled={!project.history.length} onClick={() => run("Undo", () => api.undo(pid), (r) => r.project)}>↶</button>
        <button className="tp-btn" title="Redo (⇧⌘Z)" disabled={!project.redo.length} onClick={() => run("Redo", () => api.redo(pid), (r) => r.project)}>↷</button>
      </div>
      <button className={`tp-text ${mixerOpen ? "on" : ""}`} title="Mixer (X)" onClick={toggleMixer}>Mixer</button>
      <button className="tp-text accent" disabled={!canMix || !!busy} title={canMix ? "Analyze and propose a full mix" : "Import stems and confirm their roles first"}
        onClick={() => agent("automix", "Auto-mix", (runId) => api.automix(pid, runId), (r) => r.project)}>✦ Auto-mix</button>
      <button className="tp-text" disabled={!project.tracks.length || !!busy}
        onClick={async () => { const r = await run("Rendering export", () => api.exportMix(pid), () => null); if (r) setExp(r); }}>Export</button>
      <div className={`ai-pill ${health?.llm ? "on" : ""}`} title={health?.llm ? `Gemini: ${health.model}` : "No GEMINI_API_KEY in app/.env: rule-based mode"}>
        {health?.llm ? health.model : "rules only"}
      </div>

      {exp && (
        <div className="modal-back" onClick={() => setExp(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h3>Export finished</h3>
            <table className="kv">
              <tbody>
                <tr><td>Loudness</td><td>{String(exp.report.lufs)} LUFS <span className="dim">(target {String(exp.report.target_lufs)})</span> {exp.report.lufs_ok ? "✓" : "✗"}</td></tr>
                <tr><td>True peak</td><td>{String(exp.report.true_peak_dbtp)} dBTP <span className="dim">(ceiling {String(exp.report.ceiling_dbtp)})</span> {exp.report.true_peak_ok ? "✓" : "✗"}</td></tr>
                <tr><td>Gain applied</td><td>{String(exp.report.gain_db)} dB</td></tr>
              </tbody>
            </table>
            <div className="row">
              <a className="btn accent" href={exp.wav}>Download WAV (24-bit)</a>
              <a className="btn" href={exp.json} target="_blank">Mix state JSON</a>
              <button className="btn" onClick={() => setExp(null)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
