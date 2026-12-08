// Magnitude response of a track's HPF + EQ, using the same filters as the backend
// (RBJ cookbook biquads; 2nd-order Butterworth high-pass), so the curve is what you hear.
import type { Chain, EqBand } from "../api";

const SR = 44100;
type Coefs = [number, number, number, number, number]; // b0 b1 b2 a1 a2 (a0 = 1)

function rbj(kind: string, f: number, g: number, q: number): Coefs {
  const A = Math.pow(10, g / 40), w0 = (2 * Math.PI * f) / SR, cw = Math.cos(w0), sw = Math.sin(w0), al = sw / (2 * q);
  let b0, b1, b2, a0, a1, a2;
  if (kind === "low_shelf" || kind === "high_shelf") {
    const sa = 2 * Math.sqrt(A) * al;
    if (kind === "low_shelf") {
      b0 = A * (A + 1 - (A - 1) * cw + sa); b1 = 2 * A * (A - 1 - (A + 1) * cw); b2 = A * (A + 1 - (A - 1) * cw - sa);
      a0 = A + 1 + (A - 1) * cw + sa; a1 = -2 * (A - 1 + (A + 1) * cw); a2 = A + 1 + (A - 1) * cw - sa;
    } else {
      b0 = A * (A + 1 + (A - 1) * cw + sa); b1 = -2 * A * (A - 1 + (A + 1) * cw); b2 = A * (A + 1 + (A - 1) * cw - sa);
      a0 = A + 1 - (A - 1) * cw + sa; a1 = 2 * (A - 1 - (A + 1) * cw); a2 = A + 1 - (A - 1) * cw - sa;
    }
  } else {
    b0 = 1 + al * A; b1 = -2 * cw; b2 = 1 - al * A; a0 = 1 + al / A; a1 = -2 * cw; a2 = 1 - al / A;
  }
  return [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
}

function butterHp(f: number): Coefs {
  // bilinear Butterworth (same as scipy.signal.butter(2, f, 'highpass'))
  const w0 = (2 * Math.PI * f) / SR, cw = Math.cos(w0), al = Math.sin(w0) / (2 * Math.SQRT1_2);
  const a0 = 1 + al;
  return [(1 + cw) / 2 / a0, -(1 + cw) / a0, (1 + cw) / 2 / a0, (-2 * cw) / a0, (1 - al) / a0];
}

function magDb(c: Coefs, f: number): number {
  const w = (2 * Math.PI * f) / SR;
  const [b0, b1, b2, a1, a2] = c;
  const c1 = Math.cos(w), s1 = Math.sin(w), c2 = Math.cos(2 * w), s2 = Math.sin(2 * w);
  const nr = b0 + b1 * c1 + b2 * c2, ni = -(b1 * s1 + b2 * s2);
  const dr = 1 + a1 * c1 + a2 * c2, di = -(a1 * s1 + a2 * s2);
  return 10 * Math.log10((nr * nr + ni * ni) / (dr * dr + di * di));
}

export const bandOn = (b: EqBand) => b.enabled && Math.abs(b.gain_db) > 1e-6;

export function bandResponse(b: EqBand, freqs: number[]): number[] {
  const c = rbj(b.type, b.freq, b.gain_db, b.q);
  return freqs.map((f) => magDb(c, f));
}

export function chainResponse(chain: Chain, freqs: number[]): number[] {
  const parts: Coefs[] = [];
  if (chain.hpf.enabled) parts.push(butterHp(chain.hpf.freq));
  chain.eq.filter(bandOn).forEach((b) => parts.push(rbj(b.type, b.freq, b.gain_db, b.q)));
  return freqs.map((f) => parts.reduce((s, c) => s + magDb(c, f), 0));
}

export const logFreqs = (n = 240, lo = 20, hi = 20000) =>
  Array.from({ length: n }, (_, i) => lo * Math.pow(hi / lo, i / (n - 1)));
