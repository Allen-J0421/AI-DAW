import { useEffect, useRef, useState } from "react";
import { api, type ChangeSet, type Step } from "../api";
import { engine } from "../audio/engine";
import { roleColor } from "../lib/format";
import { useEngine, useStudio } from "../studio";
import Masking from "./Masking";
import History from "./History";
import Traces from "./Traces";

function Elapsed({ from, to }: { from: number; to?: number }) {
  const [, tick] = useState(0);
  useEffect(() => {
    if (to) return;
    const h = setInterval(() => tick((x) => x + 1), 250);
    return () => clearInterval(h);
  }, [to]);
  return <span className="dim">{(((to ?? Date.now()) - from) / 1000).toFixed(1)} s</span>;
}

/** The agent's steps, like a thinking trace: a spinner on the stage in progress, ticks on finished ones,
 *  notes and the model's own words underneath. Live runs start open; finished ones fold to one line. */
function Steps({ steps, running, title, startedAt, endedAt }: { steps: Step[]; running: boolean; title: string; startedAt?: number; endedAt?: number }) {
  const [open, setOpen] = useState(running);
  useEffect(() => { if (running) setOpen(true); }, [running]);
  const stages = steps.filter((s) => s.kind === "step").length;
  const duration = steps.length ? steps[steps.length - 1].t : 0;
  const lastStage = steps.map((s) => s.kind).lastIndexOf("step");
  return (
    <div className={`steps ${running ? "live" : ""}`}>
      <button className="steps-head" onClick={() => setOpen((o) => !o)}>
        {running ? <span className="spinner" /> : <span className="steps-ok">✓</span>}
        <span>{running ? `${title}…` : `${title} · ${stages} step${stages === 1 ? "" : "s"}`}</span>
        {startedAt ? <Elapsed from={startedAt} to={running ? undefined : endedAt} /> : duration >= 0.1 && <span className="dim">{duration.toFixed(1)} s</span>}
        <span className="steps-caret">{open ? "▾" : "▸"}</span>
      </button>
      {open && (
        <div className="steps-list">
          {steps.length === 0 && running && <div className="step"><span className="step-icon"><span className="spinner" /></span>Starting…</div>}
          {steps.map((s, i) =>
            s.kind === "step" ? (
              <div key={i} className="step">
                <span className="step-icon">{running && i === lastStage ? <span className="spinner" /> : "✓"}</span>{s.text}
              </div>
            ) : (
              <div key={i} className={`step-${s.kind}`}>{s.text}</div>
            ))}
        </div>
      )}
    </div>
  );
}

const EXAMPLES = ["the vocal sounds harsh", "the bass is muddy", "I can't hear the drums", "the vocal is too dry"];

function Chat({ showChanges }: { showChanges: () => void }) {
  const { project, run, agent, activity } = useStudio();
  const [intent, setIntent] = useState(project.intent);
  const [msg, setMsg] = useState("");
  const end = useRef<HTMLDivElement>(null);
  const chatLenAtSend = useRef(0);
  const live = activity?.kind === "chat" ? activity : null;
  const sending = !!live?.running;
  // Show the message you sent right away, until the server's copy of the conversation includes it.
  const optimistic = live && (live.running || live.failed) && project.chat.length <= chatLenAtSend.current ? live : null;
  const automix = activity?.kind === "automix" ? activity : null;
  useEffect(() => { setIntent(project.intent); }, [project.id, project.intent]);
  useEffect(() => { void end.current?.scrollIntoView({ block: "end" }); },
    [project.chat.length, activity?.steps.length, activity?.running]);

  const send = (text: string) => {
    if (!text.trim() || sending) return;
    setMsg("");
    chatLenAtSend.current = project.chat.length;
    void agent("chat", "Working on it", (runId) => api.chat(project.id, text.trim(), runId), (r) => r.project, text.trim());
  };
  const last = project.chat[project.chat.length - 1];
  return (
    <div className="chat-pane">
      <div className="intent">
        <label>Mix intent</label>
        <input value={intent} placeholder='e.g. "warm indie, vocal forward"' onChange={(e) => setIntent(e.target.value)}
          onBlur={() => intent !== project.intent && run("Saving intent", () => api.intent(project.id, intent), (p) => p)}
          onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
      </div>
      <div className="chat-log">
        {project.chat.length === 0 && !optimistic && !automix && (
          <div className="dim pad">
            Tell me what you hear, in plain words. I measure, propose changes, and you accept or reject each one.
            <div className="examples">
              {EXAMPLES.map((x) => <button key={x} className="chip" onClick={() => send(x)}>{x}</button>)}
            </div>
          </div>
        )}
        {project.chat.map((m, i) => (
          <div key={i} className={`msg-wrap ${m.role}`}>
            {m.role === "assistant" && m.steps && m.steps.length > 0 && <Steps steps={m.steps} running={false} title="Worked through it" />}
            <div className={`msg ${m.role}`}>
              {m.text}
              {m.changeset_id && <button className="msg-link" onClick={showChanges}>→ review in Changes</button>}
            </div>
          </div>
        ))}
        {last?.role === "assistant" && last.question?.options?.length && !sending ? (
          <div className="examples">{last.question.options.map((o) => <button key={o} className="chip" onClick={() => send(o)}>{o}</button>)}</div>
        ) : null}
        {optimistic && (
          <>
            <div className="msg-wrap user">
              <div className={`msg user ${optimistic.failed ? "failed" : ""}`}>{optimistic.userText}</div>
              {optimistic.failed
                ? <div className="msg-status err">Not delivered. <button className="link" onClick={() => send(optimistic.userText ?? "")}>Retry</button></div>
                : <div className="msg-status">Sent</div>}
            </div>
            {!optimistic.failed && (
              <div className="msg-wrap assistant">
                <Steps steps={optimistic.steps} running title="Working on it" startedAt={optimistic.startedAt} />
              </div>
            )}
          </>
        )}
        {automix && (
          <div className="msg-wrap assistant">
            <div className="automix-label">✦ Auto-mix</div>
            <Steps steps={automix.steps} running={automix.running} title={automix.running ? "Mixing" : "Mixed"}
              startedAt={automix.startedAt} endedAt={automix.endedAt} />
            {!automix.running && (automix.failed
              ? <div className="msg assistant">Auto-mix stopped with an error (see the message at the bottom of the screen).</div>
              : <div className="msg assistant">Done. <button className="msg-link" onClick={showChanges}>→ review in Changes</button></div>)}
          </div>
        )}
        <div ref={end} />
      </div>
      <form className="chat-input" onSubmit={(e) => { e.preventDefault(); send(msg); }}>
        <input placeholder={sending ? "Working on your last message…" : "Ask for a change…"} value={msg} onChange={(e) => setMsg(e.target.value)} />
        <button className="btn accent" type="submit" disabled={sending || !msg.trim()}>{sending ? <span className="spinner" /> : "Send"}</button>
      </form>
    </div>
  );
}

function Verify({ op }: { op: ChangeSet["ops"][number] }) {
  if (!op.verification.length) return null;
  const ok = op.verification.every((v) => v.hit !== false);
  return <span className={`vbadge ${ok ? "hit" : "miss"}`} title={op.verification.map((v) => `${v.metric}: measured ${v.measured} vs ${JSON.stringify(v.expected)}`).join("\n")}>{ok ? "✓ measured" : "✗ missed"}</span>;
}

function Changes() {
  const { project, run, auditionCs, auditionCsId, setAuditionCsId, checked, setChecked, audition } = useStudio();
  useEngine();
  const [open, setOpen] = useState<string | null>(null);
  const pending = project.pending;
  if (!pending.length) return <div className="dim pad">No proposed changes. Use ✦ Auto-mix or ask the assistant.</div>;
  const cs = auditionCs ?? pending[pending.length - 1];
  const toggle = (id: string) => { const n = new Set(checked); if (n.has(id)) n.delete(id); else n.add(id); setChecked(cs.id, n); };
  const byTrack = new Map<string, ChangeSet["ops"]>();
  cs.ops.forEach((o) => byTrack.set(o.track, [...(byTrack.get(o.track) ?? []), o]));

  return (
    <div className="changes">
      {pending.length > 1 && (
        <div className="cs-tabs">
          {pending.map((c) => <button key={c.id} className={c.id === auditionCsId ? "on" : ""} onClick={() => setAuditionCsId(c.id)}>{c.title}</button>)}
        </div>
      )}
      <div className="cs-head">
        <div className="cs-title">{cs.title}</div>
        <div className="dim small">{cs.author === "ai" ? "AI" : "you"} · {cs.trigger.replace("_", " ")} · {cs.ops.length} changes</div>
        {cs.summary && <div className="cs-summary">{cs.summary}</div>}
      </div>
      <div className="listen">
        <span>Listen</span>
        <div className="ab small-ab">
          <button className={engine.slot === "A" ? "on" : ""} onClick={() => engine.setSlot("A")} disabled={!audition}>A current</button>
          <button className={engine.slot === "B" ? "on b" : ""} onClick={() => engine.setSlot("B")} disabled={!audition}>B with {checked.size} ticked</button>
        </div>
        <button className="btn sm" onClick={() => engine.toggle()}>{engine.playing ? "❚❚" : "▶"}</button>
      </div>
      <div className="ops">
        {[...byTrack.entries()].map(([tid, ops]) => (
          <div key={tid} className="op-group">
            <div className="op-track" style={{ ["--c" as string]: roleColor(project.tracks.find((t) => t.id === tid)?.role ?? "other") }}>{ops[0].track_name}</div>
            {ops.map((op) => (
              <div key={op.id} className={`op ${checked.has(op.id) ? "" : "unticked"}`}>
                <label className="op-line">
                  <input type="checkbox" checked={checked.has(op.id)} onChange={() => toggle(op.id)} />
                  <span className="op-setting">{op.setting}</span>
                  <Verify op={op} />
                  <button className="why-btn" onClick={(e) => { e.preventDefault(); setOpen(open === op.id ? null : op.id); }}>{open === op.id ? "less" : "why?"}</button>
                </label>
                <div className="op-vals"><span className="op-from">{op.from_text}</span><span className="dim">→</span><span className="op-to">{op.to_text}</span></div>
                {open === op.id && (
                  <div className="op-why">
                    <div>{op.reason}</div>
                    {op.evidence && <div className="dim">Measured: {op.evidence}</div>}
                  </div>
                )}
              </div>
            ))}
          </div>
        ))}
        {cs.blocked.length > 0 && <div className="blocked"><b>Not proposed</b>{cs.blocked.map((b, i) => <div key={i}>{b.line ? `${b.line} — ` : ""}{b.reason}</div>)}</div>}
        {cs.warnings.length > 0 && <div className="blocked">{cs.warnings.map((w, i) => <div key={i}>⚠ {w}</div>)}</div>}
      </div>
      <div className="cs-actions">
        <button className="btn" onClick={() => setChecked(cs.id, checked.size === cs.ops.length ? new Set() : new Set(cs.ops.map((o) => o.id)))}>
          {checked.size === cs.ops.length ? "Untick all" : "Tick all"}
        </button>
        <button className="btn" onClick={() => { engine.setSlot("A"); void run("Rejecting", () => api.review(project.id, cs.id, []), (r) => r.project); }}>Reject all</button>
        <button className="btn accent" onClick={() => { engine.setSlot("A"); void run("Applying", () => api.review(project.id, cs.id, [...checked]), (r) => r.project); }}>
          Apply {checked.size}{checked.size < cs.ops.length ? ` · reject ${cs.ops.length - checked.size}` : ""}
        </button>
      </div>
    </div>
  );
}

const TABS = ["Assistant", "Changes", "Analysis", "History", "Traces"] as const;

export default function Assistant({ traceTick }: { traceTick: number }) {
  const { project, activity } = useStudio();
  const [tab, setTab] = useState<(typeof TABS)[number]>("Assistant");
  const n = project.pending.reduce((s, c) => s + c.ops.length, 0);
  const lastPending = project.pending[project.pending.length - 1]?.id;
  const fromChat = useRef(false);
  fromChat.current = activity?.kind === "chat";
  // A new proposal opens Changes, except one made from the chat: there the reply links to it, and
  // jumping away would hide the conversation you are in.
  useEffect(() => { if (lastPending && !fromChat.current) setTab("Changes"); }, [lastPending]);
  // While the agent works, show its progress.
  useEffect(() => { if (activity?.running) setTab("Assistant"); }, [activity?.runId, activity?.running]);
  return (
    <aside className="assistant">
      <div className="tabs">
        {TABS.map((t) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
            {t === "Assistant" ? "✦ Assistant" : t}{t === "Changes" && n > 0 && <span className="count">{n}</span>}
          </button>
        ))}
      </div>
      <div className="tab-body">
        {tab === "Assistant" && <Chat showChanges={() => setTab("Changes")} />}
        {tab === "Changes" && <Changes />}
        {tab === "Analysis" && <Masking />}
        {tab === "History" && <History />}
        {tab === "Traces" && <Traces tick={traceTick} />}
      </div>
    </aside>
  );
}
