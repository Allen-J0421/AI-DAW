import { useEffect, useState } from "react";
import { api, type Health, type Project } from "../api";

// Project hub: open a recent project or start a new one.
export default function Hub({ health, current, onOpen, onDeleted, onClose }: {
  health: Health | null; current: Project | null; onOpen: (p: Project) => void; onDeleted: (pid: string) => void; onClose?: () => void;
}) {
  const [list, setList] = useState<{ id: string; name: string; tracks: number; created_at?: number }[]>([]);
  const [name, setName] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  useEffect(() => { api.projects().then(setList).catch((e) => setErr(e.message)); }, []);
  const create = async () => {
    try { onOpen(await api.create(name.trim() || "Untitled")); } catch (e) { setErr((e as Error).message); }
  };
  const remove = async (p: { id: string; name: string; tracks: number }) => {
    const what = p.tracks ? `its ${p.tracks} imported track${p.tracks === 1 ? "" : "s"}, mix history, renders and exports` : "its mix history";
    if (!confirm(`Delete "${p.name}"?\n\nThis removes ${what}. It can't be undone.`)) return;
    setDeleting(p.id); setErr(null);
    try {
      await api.remove(p.id);
      setList((l) => l.filter((x) => x.id !== p.id));
      onDeleted(p.id);
    } catch (e) { setErr((e as Error).message); } finally { setDeleting(null); }
  };
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="hub" onClick={(e) => e.stopPropagation()}>
        <div className="hub-brand">◆ AI DAW <span>mix assistant</span></div>
        <div className="hub-cols">
          <div>
            <h4>New project</h4>
            <input autoFocus placeholder="Song name" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && create()} />
            <button className="btn accent wide" onClick={create}>Create</button>
            <p className="dim small">Then drop 4–8 stems (all starting at 0:00) onto the track area.</p>
            <p className="dim small">{health ? (health.llm ? `Assistant: Gemini (${health.model})` : "Assistant: rule-based (add GEMINI_API_KEY to app/.env for Gemini)") : "Connecting to backend…"}</p>
          </div>
          <div>
            <h4>Recent</h4>
            <div className="hub-list">
              {list.length === 0 && <div className="dim">No projects yet.</div>}
              {[...list].reverse().map((p) => (
                <div key={p.id} className="hub-row">
                  <button className={`hub-item ${current?.id === p.id ? "on" : ""}`} disabled={deleting === p.id} onClick={async () => onOpen(await api.get(p.id))}>
                    <span>{p.name}</span><span className="dim">{p.tracks} tracks</span>
                  </button>
                  <button className="hub-del" title={`Delete ${p.name}`} aria-label={`Delete ${p.name}`} disabled={deleting !== null} onClick={() => remove(p)}>
                    {deleting === p.id ? "…" : "✕"}
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
        {err && <div className="toast-inline">{err}</div>}
      </div>
    </div>
  );
}
