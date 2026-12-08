import { useState } from "react";
import { api, type Track } from "../api";
import { engine } from "../audio/engine";
import { groupOf } from "../lib/chain";
import { fmtDb, fmtHz, fmtPan, roleColor } from "../lib/format";
import { useEngine, useStudio } from "../studio";
import { toggleMute, toggleSolo } from "../lib/monitor";
import { Fader, Knob, Meter } from "./controls";

function inserts(t: Track): { group: string; label: string; on: boolean; detail: string }[] {
  const c = t.chain, eqOn = c.eq.filter((b) => b.enabled && Math.abs(b.gain_db) > 1e-6);
  return [
    { group: "hpf", label: "HPF", on: c.hpf.enabled, detail: c.hpf.enabled ? `${fmtHz(c.hpf.freq)} Hz` : "" },
    { group: "eq", label: "EQ", on: eqOn.length > 0, detail: eqOn.length ? `${eqOn.length} band${eqOn.length > 1 ? "s" : ""}` : "" },
    { group: "compressor", label: "Comp", on: c.compressor.enabled, detail: c.compressor.enabled ? `${c.compressor.ratio}:1` : "" },
    { group: "deesser", label: "De-ess", on: c.deesser.enabled, detail: c.deesser.enabled ? `${fmtHz(c.deesser.freq)}+` : "" },
  ];
}

function Strip({ t }: { t: Track }) {
  const { project, run, selected, select, checkedOps, audition, analysis } = useStudio();
  useEngine();
  const [live, setLive] = useState<{ gain?: number; pan?: number; send?: number }>({});
  const inB = engine.slot === "B" && !!audition;
  const b = audition?.tracks[t.id];
  const pendingGroups = new Set(checkedOps.filter((o) => o.track === t.id).map((o) => groupOf(o.path)));
  const locked = (g: string) => project.locks.some((l) => l.track === t.id && (l.group === g || l.group === "*"));
  const gain = live.gain ?? (inB && b ? b.gain_db : t.gain_db);
  const pan = live.pan ?? (inB && b ? b.pan : t.pan);
  const send = live.send ?? (inB && b ? b.reverb_send : t.reverb_send);
  const solo = engine.isSolo(t.id);
  const meas = analysis?.tracks.find((m) => m.id === t.id);
  const params = (o: Partial<{ gain: number; pan: number; send: number }>) =>
    engine.setParams(t.id, { gainDb: o.gain ?? gain, pan: o.pan ?? pan, send: o.send ?? send, mute: t.mute });
  const commit = (path: string, key: "gain" | "pan" | "send", v: number, cur: number) => {
    if (Math.abs(v - cur) < 1e-6) { setLive({}); return; }
    void run("Applying edit", () => api.edit(project.id, t.id, path, v), (p) => p).then((r) => {
      setLive({});
      if (!r) engine.setParams(t.id, { gainDb: t.gain_db, pan: t.pan, send: t.reverb_send, mute: t.mute }); // edit refused: undo the live value
    });
    setLive((l) => ({ ...l, [key]: v }));
  };

  return (
    <div className={`strip ${selected === t.id ? "sel" : ""} ${t.mute ? "muted" : ""}`} onPointerDown={() => select(t.id)} style={{ ["--c" as string]: roleColor(t.role) }}>
      <div className="strip-role">{t.role.replace("_", " ")}</div>
      <div className="slots">
        <div className="slot-label">Inserts</div>
        {inserts(t).map((s) => (
          <div key={s.group} className={`slot ${s.on ? "on" : ""} ${pendingGroups.has(s.group) ? "pending" : ""}`}
            title={`${s.label}${s.on ? ` · ${s.detail}` : " (off)"}${locked(s.group) ? " · locked for AI" : ""}${pendingGroups.has(s.group) ? " · change proposed" : ""}`}>
            <span>{s.label}</span><small>{s.detail}{locked(s.group) ? " 🔒" : ""}</small>
          </div>
        ))}
        <div className="slot-label">Send</div>
        <div className={`slot send ${send > 0 ? "on" : ""} ${pendingGroups.has("reverb_send") ? "pending" : ""}`}>
          <Knob size={26} value={send} min={0} max={0.5} display={send > 0 ? `${Math.round(send * 100)}%` : "off"} label="Verb "
            disabled={inB} ghost={!inB && b && pendingGroups.has("reverb_send") ? b.reverb_send : null}
            onChange={(v) => { setLive((l) => ({ ...l, send: v })); params({ send: v }); }}
            onCommit={(v) => commit("reverb_send", "send", v, t.reverb_send)} />
        </div>
      </div>
      <div className={`pan ${pendingGroups.has("pan") ? "pending" : ""}`}>
        <Knob value={pan} min={-1} max={1} bipolar display={fmtPan(pan)} disabled={inB}
          ghost={!inB && b && pendingGroups.has("pan") ? b.pan : null}
          onChange={(v) => { setLive((l) => ({ ...l, pan: v })); params({ pan: v }); }}
          onCommit={(v) => commit("pan", "pan", v, t.pan)} />
      </div>
      <div className="readout">
        <span className={pendingGroups.has("gain_db") ? "pending-text" : ""}>{fmtDb(gain)}</span>
        <span className="dim">{meas?.lufs != null ? `${meas.lufs.toFixed(0)}` : ""}</span>
      </div>
      <div className="fader-row">
        <Fader value={gain} disabled={inB} ghost={!inB && b && pendingGroups.has("gain_db") ? b.gain_db : null}
          onChange={(v) => { setLive((l) => ({ ...l, gain: v })); params({ gain: v }); }}
          onCommit={(v) => commit("gain_db", "gain", v, t.gain_db)} />
        <Meter get={() => engine.levels(t.id)} />
      </div>
      <div className="ms-row">
        <button className={`ms m ${t.mute ? "on" : ""}`} title="Mute (turns solo off)" onClick={() => void toggleMute(run, project.id, t)}>M</button>
        <button className={`ms s ${solo ? "on" : ""}`} title="Solo, monitoring only (turns mute off)" onClick={() => toggleSolo(run, project.id, t)}>S</button>
      </div>
      <div className="strip-name" title={t.name}>{t.name}</div>
    </div>
  );
}

function MasterStrip() {
  useEngine();
  const { audition } = useStudio();
  const [live, setLive] = useState<number | null>(null);
  const v = live ?? engine.masterDb;
  return (
    <div className="strip master">
      <div className="strip-role">master</div>
      <div className="slots">
        <div className="slot-label">Monitor</div>
        <div className="master-note">
          Playback only. Export adds loudness normalisation (−14 LUFS) and a −1 dBTP limiter.
          {audition && engine.slot === "B" && Math.abs(engine.trimDb) > 0.05 && <div className="pending-text">B trimmed {fmtDb(engine.trimDb)} dB to match A's loudness</div>}
        </div>
      </div>
      <div className="readout"><span>{fmtDb(v)}</span></div>
      <div className="fader-row">
        <Fader value={v} onChange={(x) => { setLive(x); engine.setMaster(x); }} onCommit={(x) => { setLive(null); engine.setMaster(x); }} />
        <Meter get={() => engine.masterLevels()} width={16} />
      </div>
      <div className="ms-row" />
      <div className="strip-name">Stereo Out</div>
    </div>
  );
}

export default function Mixer() {
  const { project } = useStudio();
  return (
    <div className="mixer">
      <div className="mixer-strips">
        {project.tracks.map((t) => <Strip key={t.id} t={t} />)}
        {project.tracks.length === 0 && <div className="dim pad">Import stems to see channel strips.</div>}
      </div>
      <MasterStrip />
    </div>
  );
}
