import { useMemo, useRef, useState } from "react";
import { api, SR, type Chain, type Clip, type EqBand, type Track } from "../api";
import { engine } from "../audio/engine";
import { withOps } from "../lib/chain";
import { toFront } from "../lib/clips";
import { fmtTime } from "../lib/format";
import { barBeat } from "../lib/grid";
import { bandOn, bandResponse, chainResponse, logFreqs } from "../lib/eq";
import { clamp, fmtDb, fmtHz, roleColor } from "../lib/format";
import { useEngine, useStudio } from "../studio";
import { DragNumber } from "./controls";

const W = 252, H = 150, DB = 15, F0 = 20, F1 = 20000;
const fx = (f: number) => (Math.log(f / F0) / Math.log(F1 / F0)) * W;
const xf = (x: number) => F0 * Math.pow(F1 / F0, clamp(x, 0, W) / W);
const gy = (db: number) => H / 2 - (db / DB) * (H / 2);
const yg = (y: number) => ((H / 2 - y) / (H / 2)) * DB;
const FREQS = logFreqs(200);
const EQ_TYPES: [string, string][] = [["peak", "Bell"], ["low_shelf", "Low shelf"], ["high_shelf", "High shelf"]];

function path(vals: number[]) {
  return vals.map((v, i) => `${i ? "L" : "M"}${fx(FREQS[i]).toFixed(1)},${gy(clamp(v, -DB - 2, DB + 2)).toFixed(1)}`).join(" ");
}

function EqGraph({ chain, compare, spectrum, color, disabled, onLive, onCommit }: {
  chain: Chain; compare: Chain | null; spectrum: { f: number[]; db: number[] } | null; color: string; disabled: boolean;
  onLive: (c: Chain) => void; onCommit: (path: string, value: object) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const curve = useMemo(() => chainResponse(chain, FREQS), [chain]);
  const cmp = useMemo(() => (compare ? chainResponse(compare, FREQS) : null), [compare]);
  const specPath = useMemo(() => {
    if (!spectrum) return null;
    const top = Math.max(...spectrum.db);
    const pts = spectrum.f.map((f, i) => `${fx(f).toFixed(1)},${(((top - spectrum.db[i]) / 60) * H + 6).toFixed(1)}`);
    return `M0,${H} L${pts.join(" L")} L${W},${H} Z`;
  }, [spectrum]);

  const local = (e: React.PointerEvent | React.MouseEvent | React.WheelEvent) => {
    const r = svg.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
  };
  const dragNode = (e: React.PointerEvent, idx: number | "hpf") => {
    if (disabled) return;
    e.stopPropagation(); e.preventDefault();
    let cur = chain;
    const move = (ev: PointerEvent) => {
      const [x, y] = local(ev as unknown as React.PointerEvent);
      const next: Chain = structuredClone(chain);
      if (idx === "hpf") next.hpf.freq = Math.round(clamp(xf(x), 20, 400));
      else {
        const b = next.eq[idx];
        b.freq = Math.round(clamp(xf(x), 30, 16000));
        b.gain_db = Math.round(clamp(yg(y), -12, 6) * 10) / 10;
      }
      cur = next; onLive(next);
    };
    const up = () => {
      window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
      if (cur === chain) return;
      if (idx === "hpf") onCommit("hpf", cur.hpf); else onCommit(`eq.${idx}`, cur.eq[idx]);
    };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  };
  const wheelNode = (e: React.WheelEvent, idx: number) => {
    if (disabled) return;
    const b = { ...chain.eq[idx], q: Math.round(clamp(chain.eq[idx].q * (e.deltaY > 0 ? 0.87 : 1.15), 0.3, 8) * 100) / 100 };
    onCommit(`eq.${idx}`, b);
  };
  const addBand = (e: React.MouseEvent) => {
    if (disabled) return;
    const slot = chain.eq.findIndex((b) => !b.enabled);
    if (slot < 0) return;
    const [x, y] = local(e);
    onCommit(`eq.${slot}`, { enabled: true, type: "peak", freq: Math.round(clamp(xf(x), 30, 16000)), gain_db: Math.round(clamp(yg(y), -12, 6) * 10) / 10, q: 1 });
  };

  return (
    <svg ref={svg} className="eq-graph" viewBox={`0 0 ${W} ${H}`} onDoubleClick={addBand}>
      {[50, 100, 200, 500, 1000, 2000, 5000, 10000].map((f) => (
        <g key={f}><line x1={fx(f)} x2={fx(f)} y1={0} y2={H} className="grid" /><text x={fx(f) + 2} y={H - 3} className="grid-t">{fmtHz(f)}</text></g>
      ))}
      {[-12, -6, 6, 12].map((d) => <g key={d}><line x1={0} x2={W} y1={gy(d)} y2={gy(d)} className="grid" /><text x={2} y={gy(d) - 2} className="grid-t">{d > 0 ? `+${d}` : d}</text></g>)}
      <line x1={0} x2={W} y1={gy(0)} y2={gy(0)} className="grid zero" />
      {specPath && <path d={specPath} className="spectrum" />}
      {chain.eq.filter(bandOn).map((b, i) => <path key={i} d={path(bandResponse(b, FREQS))} className="band-curve" style={{ stroke: color }} />)}
      {cmp && <path d={path(cmp)} className="curve compare" />}
      <path d={path(curve)} className="curve" style={{ stroke: color }} />
      {chain.hpf.enabled && (
        <g className="node hp" onPointerDown={(e) => dragNode(e, "hpf")} onDoubleClick={(e) => { e.stopPropagation(); onCommit("hpf", { ...chain.hpf, enabled: false }); }}>
          <circle cx={fx(chain.hpf.freq)} cy={gy(-3)} r={7} /><text x={fx(chain.hpf.freq)} y={gy(-3) + 3}>H</text>
        </g>
      )}
      {chain.eq.map((b, i) => b.enabled && (
        <g key={i} className="node" onPointerDown={(e) => dragNode(e, i)} onWheel={(e) => wheelNode(e, i)}
          onDoubleClick={(e) => { e.stopPropagation(); onCommit(`eq.${i}`, { ...b, enabled: false, gain_db: 0 }); }}>
          <circle cx={fx(b.freq)} cy={gy(b.gain_db)} r={7} style={{ fill: color }} /><text x={fx(b.freq)} y={gy(b.gain_db) + 3}>{i + 1}</text>
        </g>
      ))}
    </svg>
  );
}

function Section({ title, children, right }: { title: string; children: React.ReactNode; right?: React.ReactNode }) {
  const [open, setOpen] = useState(true);
  return (
    <div className="insp-sec">
      <div className="insp-sec-head" onClick={() => setOpen(!open)}><span>{open ? "▾" : "▸"} {title}</span>{right}</div>
      {open && <div className="insp-sec-body">{children}</div>}
    </div>
  );
}

const LOCKS: [string, string][] = [["gain_db", "Fader"], ["pan", "Pan"], ["hpf", "High-pass"], ["eq", "EQ"], ["compressor", "Compressor"], ["deesser", "De-esser"], ["reverb_send", "Reverb send"]];

/** The selected clip (audio event): where it sits, what it plays, and quick actions. */
function ClipInfo({ t, clip }: { t: Track; clip: Clip }) {
  const { project, editClips, setSelClips } = useStudio();
  const set = (clips: Clip[], label: string) => void editClips([{ track: t.id, clips }], label);
  const top = t.clips[t.clips.length - 1]?.id === clip.id;
  return (
    <Section title="Clip" right={<span className="dim">{clip.lane > 0 ? `take ${clip.lane + 1}` : ""}</span>}>
      <table className="kv clip-kv"><tbody>
        <tr><td>Start</td><td>{fmtTime(clip.start / SR)} <span className="dim">bar {barBeat(clip.start / SR, project.tempo)}</span></td></tr>
        <tr><td>Length</td><td>{(clip.length / SR).toFixed(3)} s</td></tr>
        <tr><td>Plays</td><td>{fmtTime(clip.offset / SR)}–{fmtTime((clip.offset + clip.length) / SR)} <span className="dim">of a {(clip.asset_len / SR).toFixed(1)} s recording</span></td></tr>
        {clip.env.length > 0 && <tr><td>Volume</td><td>{clip.env.length} point{clip.env.length > 1 ? "s" : ""}</td></tr>}
      </tbody></table>
      <div className="row">
        <button className="btn sm" disabled={top} title="Bring this clip on top of overlapping ones, so it is the one heard"
          onClick={() => set(toFront(t.clips, clip.id), "Clip to front")}>To front</button>
        <button className="btn sm" onClick={() => set(t.clips.map((c) => (c.id === clip.id ? { ...c, mute: !c.mute } : c)), clip.mute ? "Unmute clip" : "Mute clip")}>{clip.mute ? "Unmute" : "Mute"}</button>
        {clip.env.length > 0 && <button className="btn sm" onClick={() => set(t.clips.map((c) => (c.id === clip.id ? { ...c, env: [] } : c)), "Reset clip volume")}>Reset volume</button>}
        <button className="btn sm" onClick={() => { set(t.clips.filter((c) => c.id !== clip.id), "Erase clip"); setSelClips(new Set()); }}>Delete</button>
      </div>
    </Section>
  );
}

function TrackName({ t }: { t: Track }) {
  const { project, run } = useStudio();
  const [v, setV] = useState(t.name);
  const [editing, setEditing] = useState(false);
  if (!editing) return <div className="insp-name" title="Double-click to rename" onDoubleClick={() => { setV(t.name); setEditing(true); }}>{t.name}</div>;
  const done = () => {
    setEditing(false);
    if (v.trim() && v.trim() !== t.name) void run("Renaming track", () => api.patchTrack(project.id, t.id, { name: v.trim() }), (p) => p);
  };
  return <input className="insp-name-edit" autoFocus value={v} onChange={(e) => setV(e.target.value)} onBlur={done}
    onKeyDown={(e) => { if (e.key === "Enter") done(); if (e.key === "Escape") setEditing(false); }} />;
}

export default function Inspector() {
  const { project, analysis, run, selected, checkedOps, audition, health, selClips } = useStudio();
  useEngine();
  const t0 = project.tracks.find((t) => t.id === selected) ?? null;
  const [liveChain, setLiveChain] = useState<{ id: string; chain: Chain } | null>(null);
  if (!t0) return <aside className="inspector"><div className="dim pad">Select a track.</div></aside>;

  const inB = engine.slot === "B" && !!audition;
  const tB: Track = withOps(t0, checkedOps);
  const changed = JSON.stringify(tB.chain) !== JSON.stringify(t0.chain);
  const t = inB ? tB : t0;
  const chain = liveChain?.id === t.id ? liveChain.chain : t.chain;
  const meas = analysis?.tracks.find((m) => m.id === t.id);
  const color = roleColor(t.role);
  const pid = project.id;
  const isLocked = (g: string) => project.locks.some((l) => l.track === t.id && l.group === g);
  const commit = (path: string, value: object) => {
    void run("Applying edit", () => api.edit(pid, t.id, path, value), (p) => p).then(() => setLiveChain(null));
  };
  const c = chain.compressor, d = chain.deesser;

  return (
    <aside className="inspector" style={{ ["--c" as string]: color }}>
      <div className="insp-head">
        <div className="insp-color" />
        <div>
          <TrackName key={t.id} t={t} />
          <div className="dim">{health?.role_labels[t.role] ?? t.role}{t.role_confirmed ? "" : " · unconfirmed"}</div>
        </div>
      </div>
      {inB && <div className="b-banner">Showing B — the proposed settings. Switch to A to edit.</div>}
      {selClips.size === 1 && (() => {
        const clip = t0.clips.find((c) => selClips.has(c.id));
        return clip ? <ClipInfo t={t0} clip={clip} /> : null;
      })()}

      <Section title="Channel EQ" right={chain.hpf.enabled || chain.eq.some(bandOn) ? <span className="led on" /> : <span className="led" />}>
        <EqGraph chain={chain} compare={!inB && changed ? tB.chain : null} color={color} disabled={inB}
          spectrum={meas && analysis ? { f: analysis.spectrum_freqs, db: meas.spectrum_db } : null}
          onLive={(ch) => setLiveChain({ id: t.id, chain: ch })} onCommit={commit} />
        <div className="hint">drag nodes · wheel = Q · double-click empty = add band, node = remove{!inB && changed ? " · dashed = proposed" : ""}</div>
        <table className="params">
          <thead><tr><th /><th style={{ textAlign: "left" }}>Type</th><th>Freq</th><th>Gain</th><th>Q</th></tr></thead>
          <tbody>
            <tr>
              <td><button className={`led-btn ${chain.hpf.enabled ? "on" : ""}`} disabled={inB} onClick={() => commit("hpf", { ...chain.hpf, enabled: !chain.hpf.enabled })}>HP</button></td>
              <td className="dim">High-pass</td>
              <td><DragNumber value={chain.hpf.freq} min={20} max={400} step={1} log disabled={inB || !chain.hpf.enabled} fmt={(v) => `${Math.round(v)}`} onCommit={(v) => commit("hpf", { ...chain.hpf, freq: v })} /></td>
              <td /><td />
            </tr>
            {chain.eq.map((b, i) => {
              const set = (patch: Partial<EqBand>) => commit(`eq.${i}`, { ...b, ...patch });
              return (
                <tr key={i} className={b.enabled ? "" : "off"}>
                  <td><button className={`led-btn ${b.enabled ? "on" : ""}`} disabled={inB} onClick={() => set({ enabled: !b.enabled })}>{i + 1}</button></td>
                  <td>
                    <select value={b.type} disabled={inB || !b.enabled} onChange={(e) => set({ type: e.target.value })}>
                      {EQ_TYPES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
                    </select>
                  </td>
                  <td><DragNumber value={b.freq} min={30} max={16000} step={1} log disabled={inB || !b.enabled} fmt={(v) => fmtHz(v)} onCommit={(v) => set({ freq: v })} /></td>
                  <td><DragNumber value={b.gain_db} min={-12} max={6} step={0.1} disabled={inB || !b.enabled} fmt={(v) => fmtDb(v)} onCommit={(v) => set({ gain_db: v })} /></td>
                  <td><DragNumber value={b.q} min={0.3} max={8} step={0.05} log disabled={inB || !b.enabled} fmt={(v) => v.toFixed(2)} onCommit={(v) => set({ q: v })} /></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Section>

      <Section title="Compressor" right={<button className={`led-btn ${c.enabled ? "on" : ""}`} disabled={inB} onClick={(e) => { e.stopPropagation(); commit("compressor", { ...c, enabled: !c.enabled }); }}>{c.enabled ? "ON" : "OFF"}</button>}>
        <div className={`param-grid ${c.enabled ? "" : "off"}`}>
          <label>Threshold</label><DragNumber value={c.threshold_db} min={-50} max={0} step={0.5} disabled={inB || !c.enabled} fmt={(v) => `${v.toFixed(1)} dB`} onCommit={(v) => commit("compressor", { ...c, threshold_db: v })} />
          <label>Ratio</label><DragNumber value={c.ratio} min={1} max={8} step={0.1} disabled={inB || !c.enabled} fmt={(v) => `${v.toFixed(1)}:1`} onCommit={(v) => commit("compressor", { ...c, ratio: v })} />
          <label>Attack</label><DragNumber value={c.attack_ms} min={0.5} max={100} step={0.5} log disabled={inB || !c.enabled} fmt={(v) => `${v.toFixed(1)} ms`} onCommit={(v) => commit("compressor", { ...c, attack_ms: v })} />
          <label>Release</label><DragNumber value={c.release_ms} min={20} max={1000} step={5} log disabled={inB || !c.enabled} fmt={(v) => `${Math.round(v)} ms`} onCommit={(v) => commit("compressor", { ...c, release_ms: v })} />
          <label>Makeup</label><DragNumber value={c.makeup_db} min={0} max={12} step={0.5} disabled={inB || !c.enabled} fmt={(v) => `${v.toFixed(1)} dB`} onCommit={(v) => commit("compressor", { ...c, makeup_db: v })} />
        </div>
      </Section>

      <Section title="De-esser" right={<button className={`led-btn ${d.enabled ? "on" : ""}`} disabled={inB} onClick={(e) => { e.stopPropagation(); commit("deesser", { ...d, enabled: !d.enabled }); }}>{d.enabled ? "ON" : "OFF"}</button>}>
        <div className={`param-grid ${d.enabled ? "" : "off"}`}>
          <label>Frequency</label><DragNumber value={d.freq} min={3000} max={12000} step={50} log disabled={inB || !d.enabled} fmt={(v) => `${fmtHz(v)} Hz+`} onCommit={(v) => commit("deesser", { ...d, freq: v })} />
          <label>Threshold</label><DragNumber value={d.threshold_db} min={-60} max={0} step={0.5} disabled={inB || !d.enabled} fmt={(v) => `${v.toFixed(1)} dB`} onCommit={(v) => commit("deesser", { ...d, threshold_db: v })} />
          <label>Ratio</label><DragNumber value={d.ratio} min={1} max={10} step={0.5} disabled={inB || !d.enabled} fmt={(v) => `${v.toFixed(1)}:1`} onCommit={(v) => commit("deesser", { ...d, ratio: v })} />
        </div>
      </Section>

      <Section title="AI locks" right={<span className="dim">AI can't change these</span>}>
        <div className="locks">
          {LOCKS.map(([g, label]) => (
            <button key={g} className={`lock ${isLocked(g) ? "on" : ""}`} onClick={() => run("Updating lock", () => api.lock(pid, t.id, g, !isLocked(g)), (p) => p)}>
              {isLocked(g) ? "🔒" : "🔓"} {label}
            </button>
          ))}
        </div>
      </Section>

      {meas && (
        <Section title="Measured">
          <div className="level-vs">
            <div className="lv-bar">
              {(() => {
                const x = (v: number) => `${clamp(((v + 20) / 24) * 100, 0, 100)}%`;
                return <>
                  <div className="lv-range" style={{ left: x(meas.prior.p25), width: `calc(${x(meas.prior.p75)} - ${x(meas.prior.p25)})` }} />
                  {meas.rel_level != null && <div className="lv-mark" style={{ left: x(meas.rel_level) }} />}
                </>;
              })()}
            </div>
            <div className="dim small">Level vs rest of mix: <b>{meas.rel_level != null ? `${fmtDb(meas.rel_level)} LU` : "—"}</b> · typical {fmtDb(meas.prior.p25)} to {fmtDb(meas.prior.p75)} ({meas.balance})</div>
          </div>
          <div className="param-grid ro">
            <label>Loudness</label><span>{meas.lufs?.toFixed(1)} LUFS</span>
            <label>Peak / true peak</label><span>{meas.peak_dbfs?.toFixed(1)} / {meas.true_peak_dbtp?.toFixed(1)}</span>
            <label>Crest factor</label><span>{meas.crest_db?.toFixed(1)} dB</span>
            <label>Loudness range</label><span>{meas.loudness_range?.toFixed(1)} LU</span>
            <label>Brightness</label><span>{fmtHz(meas.centroid_hz)} Hz</span>
            <label>Sibilance peaks</label><span>{meas.sibilance_par_db?.toFixed(1)} dB</span>
          </div>
        </Section>
      )}
    </aside>
  );
}
