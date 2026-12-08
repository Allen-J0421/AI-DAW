// Click track. A lookahead scheduler (every 25 ms, 120 ms ahead) places short clicks on the
// beats of the project tempo, following the transport through cycle loops; count-in clicks are
// scheduled in one go before the song starts. Clicks go straight to the output, never into the
// mix, the meters or a recording.
import type { Tempo } from "../api";
import { beatSec } from "../lib/grid";
import { engine } from "./engine";

export type ClickMode = "off" | "record" | "always";

class Metronome {
  mode: ClickMode = "record";
  level = 0.5;
  tempo: Tempo = { bpm: 120, sig: [4, 4], offset_s: 0 };
  private until = 0;
  private readonly out: GainNode;

  constructor() {
    this.out = engine.ctx.createGain();
    this.out.connect(engine.ctx.destination);
    window.setInterval(() => this.tick(), 25);
  }

  private get active() { return this.mode === "always" || (this.mode === "record" && engine.recording); }

  private click(at: number, accent: boolean) {
    const ctx = engine.ctx, o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.value = accent ? 1760 : 1320;
    g.gain.setValueAtTime(0.0001, at);
    g.gain.exponentialRampToValueAtTime(this.level * (accent ? 1 : 0.6), at + 0.001);
    g.gain.exponentialRampToValueAtTime(0.0001, at + 0.04);
    o.connect(g).connect(this.out);
    o.start(at); o.stop(at + 0.05);
  }

  private tick() {
    const now = engine.ctx.currentTime;
    if (!engine.playing || !this.active) { this.until = now; return; }
    const t0 = Math.max(this.until, now), t1 = now + 0.12;
    const b = beatSec(this.tempo), per = this.tempo.sig[0];
    for (const seg of engine.timeline(t0, t1)) {
      const p0 = seg.from - seg.startAt, p1 = seg.to - seg.startAt;
      for (let k = Math.ceil((p0 - this.tempo.offset_s) / b - 1e-9); ; k++) {
        const s = this.tempo.offset_s + k * b;
        if (s >= p1) break;
        if (s < 0) continue;
        this.click(seg.startAt + s, ((k % per) + per) % per === 0);
      }
    }
    this.until = t1;
  }

  /** Count-in: `bars` bars of clicks ending at ctx time `songAt` (when the song starts). */
  countIn(songAt: number, bars: number) {
    const b = beatSec(this.tempo), per = this.tempo.sig[0], n = bars * per;
    for (let k = 0; k < n; k++) this.click(songAt - (n - k) * b, k % per === 0);
  }
}

export const metronome = new Metronome();
