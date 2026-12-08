export const ROLE_COLORS: Record<string, string> = {
  lead_vocal: "#e8a33d", backing_vocal: "#d9c25a", drums: "#4f8fe0", kick: "#3f7ad0", snare: "#5da2ee",
  overheads: "#79b6f0", bass: "#9b6be0", electric_guitar: "#e0664f", acoustic_guitar: "#d98a5a",
  keys: "#4fc2a8", synth_pad: "#59b5c9", synth_lead: "#c95fae", strings: "#8fbf5a", other: "#8a94a6",
};
export const roleColor = (role: string) => ROLE_COLORS[role] ?? ROLE_COLORS.other;

export function fmtTime(s: number): string {
  const m = Math.floor(s / 60), sec = s - m * 60;
  return `${String(m).padStart(2, "0")}:${sec.toFixed(3).padStart(6, "0")}`;
}

export const fmtDb = (db: number, digits = 1) => (db <= -100 ? "-∞" : `${db > 0 ? "+" : ""}${db.toFixed(digits)}`);
export const fmtHz = (f: number) => (f >= 1000 ? `${(f / 1000).toFixed(f >= 10000 ? 0 : 1)}k` : `${Math.round(f)}`);
export const fmtPan = (p: number) => (Math.abs(p) < 0.005 ? "C" : `${p < 0 ? "L" : "R"}${Math.round(Math.abs(p) * 100)}`);

// Fader law: position 0..1 ↔ dB. Same feel as hardware/DAW faders: most travel near 0 dB.
const LAW: [number, number][] = [[0, -30], [0.12, -24], [0.3, -15], [0.5, -8], [0.7, -2.5], [0.78, 0], [1, 6]];
export function faderPos(db: number): number {
  if (db <= LAW[0][1]) return 0;
  for (let i = 1; i < LAW.length; i++) {
    const [p0, d0] = LAW[i - 1], [p1, d1] = LAW[i];
    if (db <= d1) return p0 + ((db - d0) / (d1 - d0)) * (p1 - p0);
  }
  return 1;
}
export function faderDb(pos: number): number {
  const p = Math.min(1, Math.max(0, pos));
  for (let i = 1; i < LAW.length; i++) {
    const [p0, d0] = LAW[i - 1], [p1, d1] = LAW[i];
    if (p <= p1) return d0 + ((p - p0) / (p1 - p0)) * (d1 - d0);
  }
  return 6;
}
export const FADER_MARKS = [6, 0, -5, -10, -15, -20, -30];

export const dbToGain = (db: number) => Math.pow(10, db / 20);
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
