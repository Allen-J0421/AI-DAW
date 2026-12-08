import { useEffect, useState } from "react";
import { api, type TraceSummary } from "../api";
import { useStudio } from "../studio";

// Every agent run (planning or instruction): prompts, tool calls, results, tokens, latency.
export default function Traces({ tick }: { tick: number }) {
  const { project } = useStudio();
  const [list, setList] = useState<TraceSummary[]>([]);
  const [open, setOpen] = useState<Record<string, unknown> | null>(null);
  useEffect(() => { api.traces(project.id).then(setList).catch(() => setList([])); }, [project.id, tick]);
  if (open) {
    return (
      <div className="traces">
        <button className="btn sm" onClick={() => setOpen(null)}>← All runs</button>
        <pre className="trace-json">{JSON.stringify(open, null, 2)}</pre>
      </div>
    );
  }
  return (
    <div className="traces">
      {list.length === 0 && <div className="dim pad">No agent runs yet.</div>}
      {list.map((t) => (
        <button key={t.id} className="trace-row" onClick={async () => setOpen(await api.trace(project.id, t.id))}>
          <span className="trace-mode">{t.mode}</span>
          <span className="trace-in">{t.user_input || "auto-mix"}</span>
          <span className="dim">{new Date(t.started_at * 1000).toLocaleTimeString()} · {t.duration_s}s · {t.model}{t.usage.llm_calls ? ` · ${t.usage.prompt_tokens}+${t.usage.output_tokens} tok` : ""} · {t.outcome}</span>
        </button>
      ))}
    </div>
  );
}
