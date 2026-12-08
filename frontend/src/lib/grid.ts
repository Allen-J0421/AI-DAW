// Musical time: one tempo and meter for the song (bar 1 at tempo.offset_s), the snap grid,
// and bar/beat labels for the ruler.
import type { Tempo } from "../api";

export type GridRes = "bar" | "beat" | "1/8" | "1/16";
export const GRID_RES: GridRes[] = ["bar", "beat", "1/8", "1/16"];

/** Length of one beat (the signature's note value) in seconds. */
export const beatSec = (t: Tempo) => (60 / t.bpm) * (4 / t.sig[1]);
export const barSec = (t: Tempo) => beatSec(t) * t.sig[0];

export function gridSec(t: Tempo, res: GridRes): number {
  if (res === "bar") return barSec(t);
  if (res === "beat") return beatSec(t);
  return (60 / t.bpm) * (res === "1/8" ? 0.5 : 0.25);
}

/** Nearest grid line to time s. */
export function snapToGrid(s: number, t: Tempo, res: GridRes): number {
  const g = gridSec(t, res);
  return Math.max(0, t.offset_s + Math.round((s - t.offset_s) / g) * g);
}

/** Snap: clip edges within `pxTol` pixels win (Cubase "snap to events"), else the grid. */
export function snap(s: number, opts: { on: boolean; tempo: Tempo; res: GridRes; edges: number[]; pps: number; pxTol?: number }): number {
  if (!opts.on) return Math.max(0, s);
  const tol = (opts.pxTol ?? 8) / opts.pps;
  let best: number | null = null;
  for (const e of opts.edges) if (Math.abs(e - s) <= tol && (best === null || Math.abs(e - s) < Math.abs(best - s))) best = e;
  return best ?? snapToGrid(s, opts.tempo, opts.res);
}

/** "3.2" = bar 3, beat 2 (1-based); bars before bar 1 count down from 0. */
export function barBeat(s: number, t: Tempo): string {
  const b = beatSec(t), beats = Math.floor((s - t.offset_s) / b + 1e-6);
  const bar = Math.floor(beats / t.sig[0]), beat = beats - bar * t.sig[0];
  return `${bar + 1}.${beat + 1}`;
}

/** Grid lines to draw between s0 and s1 at a zoom: {s, bar?} with bar numbers on downbeats. */
export function gridLines(s0: number, s1: number, t: Tempo, pps: number): { s: number; bar: number | null; strong: boolean }[] {
  const beat = beatSec(t), bar = barSec(t);
  let step = beat;
  if (beat * pps < 6) step = bar; // too dense: bars only
  let barEvery = 1;
  while (bar * barEvery * pps < 48) barEvery *= 2; // keep bar labels readable
  const out: { s: number; bar: number | null; strong: boolean }[] = [];
  const first = Math.floor((s0 - t.offset_s) / step);
  for (let k = first; ; k++) {
    const s = t.offset_s + k * step;
    if (s > s1) break;
    if (s < 0) continue;
    const barIdx = Math.round((s - t.offset_s) / bar);
    const isBar = Math.abs(s - (t.offset_s + barIdx * bar)) < 1e-6;
    if (step === bar && barIdx % barEvery !== 0) continue;
    out.push({ s, bar: isBar && barIdx % barEvery === 0 ? barIdx + 1 : null, strong: isBar });
  }
  return out;
}
