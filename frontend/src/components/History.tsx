import { api } from "../api";
import { useStudio } from "../studio";

export default function History() {
  const { project, run } = useStudio();
  const pid = project.id;
  return (
    <div className="history">
      <div className="row">
        <button className="btn" disabled={!project.history.length} onClick={() => run("Undo", () => api.undo(pid), (r) => r.project)}>↶ Undo</button>
        <button className="btn" disabled={!project.redo.length} onClick={() => run("Redo", () => api.redo(pid), (r) => r.project)}>↷ Redo</button>
      </div>
      <ol className="hist-list">
        {project.applied.length === 0 && <li className="dim">Nothing applied yet.</li>}
        {[...project.applied].reverse().map((a, i) => (
          <li key={a.id} className={i === 0 ? "top" : ""}>
            <span className={`who ${a.author}`}>{a.author === "ai" ? "AI" : "you"}</span>
            {a.title} <span className="dim">· {a.ops} change{a.ops === 1 ? "" : "s"}</span>
          </li>
        ))}
      </ol>
      {project.redo.length > 0 && <div className="dim small">{project.redo.length} undone step(s) can be redone.</div>}
      {project.rejected.length > 0 && (
        <div className="dim small">{project.rejected.length} rejected change(s) remembered — auto-mix won't propose them again.</div>
      )}
    </div>
  );
}
