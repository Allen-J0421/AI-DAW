import type { Op, Track } from "../api";

export const groupOf = (path: string) => path.split(".")[0];

/** A copy of the track with ops applied (same semantics as the backend's set_value). */
export function withOps(track: Track, ops: Op[]): Track {
  const t: Track = structuredClone(track);
  for (const op of ops) {
    if (op.track !== t.id) continue;
    if (op.path === "gain_db" || op.path === "pan" || op.path === "reverb_send") (t as Record<string, unknown>)[op.path] = op.to as number;
    else if (op.path.startsWith("eq.")) t.chain.eq[Number(op.path.split(".")[1])] = structuredClone(op.to) as Track["chain"]["eq"][number];
    else (t.chain as Record<string, unknown>)[op.path] = structuredClone(op.to);
  }
  return t;
}
