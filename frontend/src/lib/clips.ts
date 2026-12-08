// Pure editing operations on a track's clip list (Cubase-style audio events). Positions are in
// samples. List order is stacking order: the last clip is on top and is the one heard. None of
// these touch audio: they only rearrange which part of which recording plays where.
import type { Clip } from "../api";

export const newClipId = () => "c_" + (crypto.randomUUID?.() ?? `${Date.now()}${Math.random()}`).replace(/[^a-f0-9]/g, "").slice(0, 8);

export const clipEnd = (c: Clip) => c.start + c.length;

/** Cut part of a clip out as its own clip: timeline range [a, b) of clip c (clamped to it). */
function slice(c: Clip, a: number, b: number, id: string): Clip | null {
  const lo = Math.max(a, c.start), hi = Math.min(b, clipEnd(c));
  if (hi <= lo) return null;
  const shift = lo - c.start;
  const env = c.env.length
    ? [[0, gainAt(c, shift)] as [number, number],
      ...c.env.filter(([p]) => p > shift && p < shift + (hi - lo)).map(([p, g]) => [p - shift, g] as [number, number]),
      [hi - lo, gainAt(c, shift + (hi - lo))] as [number, number]]
    : [];
  return { ...c, id, start: lo, offset: c.offset + shift, length: hi - lo, env };
}

/** Envelope gain (dB) at a position inside the clip (linear in dB between points, flat outside). */
export function gainAt(c: Clip, pos: number): number {
  const e = c.env;
  if (!e.length) return 0;
  if (pos <= e[0][0]) return e[0][1];
  for (let i = 1; i < e.length; i++) {
    const [p0, g0] = e[i - 1], [p1, g1] = e[i];
    if (pos <= p1) return p1 === p0 ? g1 : g0 + ((pos - p0) / (p1 - p0)) * (g1 - g0);
  }
  return e[e.length - 1][1];
}

/** Split one clip at timeline position t (no-op if t isn't strictly inside it). */
export function splitAt(clips: Clip[], id: string, t: number): Clip[] {
  const i = clips.findIndex((c) => c.id === id);
  if (i < 0) return clips;
  const c = clips[i];
  if (t <= c.start || t >= clipEnd(c)) return clips;
  const left = slice(c, c.start, t, c.id)!, right = slice(c, t, clipEnd(c), newClipId())!;
  return [...clips.slice(0, i), left, right, ...clips.slice(i + 1)];
}

/** Split every clip that crosses t. */
export function splitAllAt(clips: Clip[], t: number): Clip[] {
  let out = clips;
  for (const c of clips) if (t > c.start && t < clipEnd(c)) out = splitAt(out, c.id, t);
  return out;
}

/** The clip that continues `c` seamlessly (same recording, contiguous, no envelopes), if any. */
export function glueNext(clips: Clip[], id: string): Clip | null {
  const c = clips.find((x) => x.id === id);
  if (!c) return null;
  return clips.find((x) => x.id !== c.id && x.asset === c.asset && x.start === clipEnd(c)
    && x.offset - x.start === c.offset - c.start && x.lane === c.lane && !x.env.length && !c.env.length) ?? null;
}

/** Join a clip with the next piece of the same recording (undoes a split). */
export function glue(clips: Clip[], id: string): Clip[] {
  const n = glueNext(clips, id);
  if (!n) return clips;
  return clips.filter((x) => x.id !== n.id).map((x) => (x.id === id ? { ...x, length: x.length + n.length, mute: x.mute && n.mute } : x));
}

/** Remove the audio in [a, b): clips are cut at the edges and the parts inside dropped. */
export function eraseRange(clips: Clip[], a: number, b: number): Clip[] {
  const out: Clip[] = [];
  for (const c of clips) {
    if (clipEnd(c) <= a || c.start >= b) { out.push(c); continue; }
    const l = slice(c, c.start, a, c.id), r = slice(c, b, clipEnd(c), l ? newClipId() : c.id);
    if (l) out.push(l);
    if (r) out.push(r);
  }
  return out;
}

/** Split all clips at both edges of [a, b). */
export const splitRange = (clips: Clip[], a: number, b: number) => splitAllAt(splitAllAt(clips, a), b);

export function toFront(clips: Clip[], id: string): Clip[] {
  const c = clips.find((x) => x.id === id);
  return c ? [...clips.filter((x) => x.id !== id), c] : clips;
}

/** Comp: make lane `lane` audible over [a, b). Every clip is split at the edges, then that lane's
 *  pieces inside the range are brought to the top (in their current order). */
export function compRange(clips: Clip[], lane: number, a: number, b: number): Clip[] {
  const cut = splitRange(clips, a, b);
  const inside = (c: Clip) => c.lane === lane && c.start >= a && clipEnd(c) <= b;
  return [...cut.filter((c) => !inside(c)), ...cut.filter(inside)];
}

/** Where each clip is the one heard: [{id, a, b}] runs of the topmost unmuted clip. */
export function audibleRuns(clips: Clip[]): { id: string; a: number; b: number }[] {
  const pts = new Set<number>();
  for (const c of clips) if (!c.mute) { pts.add(c.start); pts.add(clipEnd(c)); }
  const xs = [...pts].sort((x, y) => x - y);
  const runs: { id: string; a: number; b: number }[] = [];
  for (let i = 0; i + 1 < xs.length; i++) {
    const m = (xs[i] + xs[i + 1]) / 2;
    let top: Clip | null = null;
    for (const c of clips) if (!c.mute && c.start <= m && clipEnd(c) > m) top = c;
    if (!top) continue;
    const last = runs[runs.length - 1];
    if (last && last.id === top.id && last.b === xs[i]) last.b = xs[i + 1];
    else runs.push({ id: top.id, a: xs[i], b: xs[i + 1] });
  }
  return runs;
}

/** Place copies of clips (e.g. from the clipboard) so the earliest starts at t, on top. */
export function pasteAt(clips: Clip[], copies: Clip[], t: number): Clip[] {
  if (!copies.length) return clips;
  const first = Math.min(...copies.map((c) => c.start));
  return [...clips, ...copies.map((c) => ({ ...c, id: newClipId(), start: Math.max(0, c.start - first + t) }))];
}

/** Insert or move an envelope point; keeps points sorted and inside the clip. */
export function setEnvPoint(c: Clip, index: number | null, pos: number, db: number): { clip: Clip; index: number } {
  const p = Math.round(Math.min(c.length, Math.max(0, pos)));
  const g = Math.round(Math.min(12, Math.max(-60, db)) * 10) / 10;
  const env = c.env.map((x) => [x[0], x[1]] as [number, number]);
  if (index === null) env.push([p, g]);
  else env[index] = [p, g];
  const tagged = env.map((x, i) => ({ x, mine: index === null ? i === env.length - 1 : i === index }));
  tagged.sort((u, v) => u.x[0] - v.x[0]);
  return { clip: { ...c, env: tagged.map((t) => t.x) }, index: tagged.findIndex((t) => t.mine) };
}

export function removeEnvPoint(c: Clip, index: number): Clip {
  return { ...c, env: c.env.filter((_, i) => i !== index) };
}

export const maxLane = (clips: Clip[]) => clips.reduce((m, c) => Math.max(m, c.lane), 0);
