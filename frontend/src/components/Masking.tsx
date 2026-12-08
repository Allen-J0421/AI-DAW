import { fmtDb, roleColor } from "../lib/format";
import { useStudio } from "../studio";

// Who covers whom, per frequency band, plus each track's level against its typical range.
export default function Masking() {
  const { analysis, project } = useStudio();
  if (!analysis) return <div className="dim pad">Analyzing…</div>;
  if (analysis.tracks.length < 1) return <div className="dim pad">Import stems to analyze.</div>;
  const pairs = new Map<string, { label: string; scores: number[] }>();
  for (const e of analysis.masking) {
    if (e.score < 0.15) continue;
    const key = `${e.target}|${e.masker}`;
    if (!pairs.has(key)) pairs.set(key, { label: `${e.target_name} ← ${e.masker_name}`, scores: analysis.bands.map(() => 0) });
    pairs.get(key)!.scores[e.band] = e.score;
  }
  const rows = [...pairs.values()].sort((a, b) => Math.max(...b.scores) - Math.max(...a.scores)).slice(0, 12);
  const x = (v: number) => `${Math.min(100, Math.max(0, ((v + 20) / 24) * 100))}%`;
  return (
    <div className="analysis">
      <h4>Balance <span className="dim">level vs rest of mix · shaded = typical for the role</span></h4>
      {analysis.tracks.map((m) => {
        const t = project.tracks.find((tt) => tt.id === m.id);
        return (
          <div key={m.id} className="bal-row" style={{ ["--c" as string]: roleColor(m.role) }}>
            <span className="bal-name">{m.name}</span>
            <div className="lv-bar">
              <div className="lv-range" style={{ left: x(m.prior.p25), width: `calc(${x(m.prior.p75)} - ${x(m.prior.p25)})` }} />
              {m.rel_level != null && <div className="lv-mark" style={{ left: x(m.rel_level) }} />}
            </div>
            <span className="bal-val">{m.rel_level != null ? fmtDb(m.rel_level) : t?.mute ? "muted" : "—"}</span>
          </div>
        );
      })}
      <h4>Masking <span className="dim">how much each track is covered, per band</span></h4>
      {rows.length === 0 ? <div className="dim">No significant masking.</div> : (
        <table className="heat">
          <thead><tr><th />{analysis.bands.map((b) => <th key={b}><span>{b}</span></th>)}</tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <td className="heat-label" title={r.label}>{r.label}</td>
                {r.scores.map((s, i) => <td key={i} title={s ? s.toFixed(2) : ""} style={{ background: s ? `rgba(232, 92, 60, ${Math.min(1, s * 1.5)})` : undefined }} />)}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {analysis.issues.length > 0 && (
        <ul className="issues">
          {analysis.issues.slice(0, 6).map((e, i) => <li key={i}><b>{e.target_name}</b> masked by <b>{e.masker_name}</b> in {e.band_label} Hz <span className="dim">({e.score.toFixed(2)})</span></li>)}
        </ul>
      )}
    </div>
  );
}
