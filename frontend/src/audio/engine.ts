// Multitrack playback in the browser. Each track's stem arrives already processed by its chain
// (HPF, EQ, compressor, de-esser rendered by the backend), so fader, pan, mute/solo and the
// reverb send react live here. The pan law and reverb impulse response are the backend's, so
// what you hear matches the render (the export adds loudness normalisation and limiting).
import { dbToGain } from "../lib/format";

export type Params = { gainDb: number; pan: number; send: number; mute: boolean };
export type Slot = "A" | "B";
export type Peaks = { min: Float32Array; max: Float32Array; samplesPerBucket: number; sr: number };

const BUCKET = 256;

class Channel {
  bufA: AudioBuffer | null = null; keyA = ""; compA = 0;
  bufB: AudioBuffer | null = null; keyB = ""; compB = 0;
  paramsA: Params = { gainDb: 0, pan: 0, send: 0, mute: false };
  paramsB: Params | null = null;
  solo = false;
  peaks: Peaks | null = null;
  loading = false;
  src: AudioBufferSourceNode | null = null;
  next: AudioBufferSourceNode | null = null; // the next cycle pass, already scheduled
  readonly stemGain: GainNode; readonly fader: GainNode; readonly gL: GainNode; readonly gR: GainNode;
  readonly muteGain: GainNode; readonly sendGain: GainNode; readonly anL: AnalyserNode; readonly anR: AnalyserNode;

  constructor(ctx: AudioContext, out: AudioNode, reverbIn: AudioNode) {
    this.stemGain = ctx.createGain();
    this.fader = ctx.createGain();
    const split = ctx.createChannelSplitter(2), merge = ctx.createChannelMerger(2);
    this.gL = ctx.createGain(); this.gR = ctx.createGain();
    this.muteGain = ctx.createGain();
    this.sendGain = ctx.createGain(); this.sendGain.gain.value = 0;
    this.stemGain.connect(this.fader).connect(split);
    split.connect(this.gL, 0).connect(merge, 0, 0);
    split.connect(this.gR, 1).connect(merge, 0, 1);
    merge.connect(this.muteGain);
    this.muteGain.connect(out);
    this.muteGain.connect(this.sendGain).connect(reverbIn);
    const msplit = ctx.createChannelSplitter(2);
    this.anL = ctx.createAnalyser(); this.anR = ctx.createAnalyser();
    this.anL.fftSize = this.anR.fftSize = 1024;
    this.muteGain.connect(msplit);
    msplit.connect(this.anL, 0); msplit.connect(this.anR, 1);
  }
}

function computePeaks(buf: AudioBuffer): Peaks {
  const n = Math.ceil(buf.length / BUCKET);
  const min = new Float32Array(n), max = new Float32Array(n);
  const chans = Array.from({ length: buf.numberOfChannels }, (_, i) => buf.getChannelData(i));
  for (let b = 0; b < n; b++) {
    let lo = 0, hi = 0;
    const end = Math.min(buf.length, (b + 1) * BUCKET);
    for (const d of chans) for (let i = b * BUCKET; i < end; i++) { const v = d[i]; if (v < lo) lo = v; else if (v > hi) hi = v; }
    min[b] = lo; max[b] = hi;
  }
  return { min, max, samplesPerBucket: BUCKET, sr: buf.sampleRate };
}

function levelDb(an: AnalyserNode, tmp: Float32Array<ArrayBuffer>): number {
  an.getFloatTimeDomainData(tmp);
  let p = 0;
  for (let i = 0; i < tmp.length; i++) { const v = Math.abs(tmp[i]); if (v > p) p = v; }
  return p > 0 ? 20 * Math.log10(p) : -120;
}

export class MixEngine {
  readonly ctx = new AudioContext({ sampleRate: 44100, latencyHint: "interactive" });
  private readonly master = this.ctx.createGain();
  private readonly trim = this.ctx.createGain();
  private readonly limiter = this.ctx.createDynamicsCompressor();
  private readonly reverbIn = this.ctx.createGain();
  private readonly convolver = this.ctx.createConvolver();
  private readonly mAnL = this.ctx.createAnalyser();
  private readonly mAnR = this.ctx.createAnalyser();
  private readonly channels = new Map<string, Channel>();
  private readonly decoded = new Map<string, AudioBuffer>();
  private readonly tmp = new Float32Array(1024);
  private listeners = new Set<() => void>();
  private startAt = 0;     // ctx time at which position 0 would have played (this cycle pass)
  private pausedAt = 0;
  private startWhen = 0;   // ctx time playback actually begins (after a count-in)
  private pendingLoop: { T: number; startAt: number } | null = null; // next cycle pass, from ctx time T
  private loopTimer = 0;
  playing = false;
  /** While recording the transport may run past the end of the song (or with no song at all). */
  recording = false;
  /** Cycle (loop) between the left and right locators, in seconds. */
  cycle = { on: false, L: 0, R: 0 };
  slot: Slot = "A";
  trimDb = 0;              // loudness match applied while hearing B
  masterDb = 0;
  version = 0;

  constructor() {
    // safety only: transparent until the sum approaches full scale
    this.limiter.threshold.value = -0.5; this.limiter.knee.value = 0; this.limiter.ratio.value = 20;
    this.limiter.attack.value = 0.001; this.limiter.release.value = 0.08;
    this.trim.connect(this.master).connect(this.limiter).connect(this.ctx.destination);
    const split = this.ctx.createChannelSplitter(2);
    this.limiter.connect(split);
    this.mAnL.fftSize = this.mAnR.fftSize = 1024;
    split.connect(this.mAnL, 0); split.connect(this.mAnR, 1);
    this.convolver.normalize = false;
    this.reverbIn.connect(this.convolver).connect(this.trim);
    fetch("/api/reverb-ir").then((r) => r.arrayBuffer()).then((b) => this.ctx.decodeAudioData(b))
      .then((buf) => { this.convolver.buffer = buf; }).catch(() => undefined);
  }

  // ---- subscription for React (useSyncExternalStore) ----
  subscribe = (fn: () => void) => { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; };
  getVersion = () => this.version;
  private emit() { this.version++; this.listeners.forEach((f) => f()); }

  // ---- channels ----
  private ch(tid: string): Channel {
    let c = this.channels.get(tid);
    if (!c) { c = new Channel(this.ctx, this.trim, this.reverbIn); this.channels.set(tid, c); }
    return c;
  }
  keep(ids: string[]) {
    for (const [tid, c] of this.channels) if (!ids.includes(tid)) {
      c.src?.stop(); c.next?.stop(); c.muteGain.disconnect(); this.channels.delete(tid);
    }
  }
  hasKey(tid: string, key: string) { return this.channels.get(tid)?.keyA === key; }
  peaks(tid: string) { return this.channels.get(tid)?.peaks ?? null; }
  isLoading(tid: string) { return this.channels.get(tid)?.loading ?? false; }
  get duration() {
    let d = 0;
    for (const c of this.channels.values()) if (c.bufA) d = Math.max(d, c.bufA.duration);
    return d;
  }

  private async decode(url: string): Promise<AudioBuffer> {
    const hit = this.decoded.get(url);
    if (hit) return hit;
    const data = await (await fetch(url)).arrayBuffer();
    const buf = await this.ctx.decodeAudioData(data);
    this.decoded.set(url, buf);
    while (this.decoded.size > 24) this.decoded.delete(this.decoded.keys().next().value as string);
    return buf;
  }

  async load(tid: string, slot: Slot, url: string, compDb: number, key: string) {
    const c = this.ch(tid);
    if ((slot === "A" ? c.keyA : c.keyB) === key) return;
    if (slot === "A") { c.keyA = key; c.loading = true; this.emit(); }
    const buf = await this.decode(url);
    if (slot === "A" && c.keyA !== key) return; // superseded by a newer stem
    if (slot === "A") { c.bufA = buf; c.compA = compDb; c.peaks = computePeaks(buf); c.loading = false; }
    else { c.bufB = buf; c.compB = compDb; c.keyB = key; }
    this.apply(tid);
    if (this.playing && this.activeBuf(c) === buf) this.restart(c);
    this.emit();
  }

  setParams(tid: string, p: Params) { const c = this.ch(tid); c.paramsA = p; this.apply(tid); }
  setSolo(tid: string, solo: boolean) { this.ch(tid).solo = solo; this.applyAll(); this.emit(); }
  isSolo(tid: string) { return this.channels.get(tid)?.solo ?? false; }

  /** Proposed state for a track (null clears it): buffer (if its chain changes) and params. */
  setB(tid: string, p: Params | null) {
    const c = this.ch(tid);
    c.paramsB = p;
    if (!p) { const had = c.bufB; c.bufB = null; c.keyB = ""; if (had && this.playing && this.slot === "B") this.restart(c); }
    this.apply(tid);
  }
  clearAllB() { for (const tid of this.channels.keys()) this.setB(tid, null); this.trimDb = 0; this.applyTrim(); this.emit(); }

  setSlot(slot: Slot) {
    if (slot === this.slot) return;
    const before = new Map([...this.channels].map(([k, c]) => [k, this.activeBuf(c)]));
    this.slot = slot;
    for (const [tid, c] of this.channels) { this.apply(tid); if (this.playing && before.get(tid) !== this.activeBuf(c)) this.restart(c); }
    this.applyTrim();
    this.emit();
  }
  setTrim(db: number) { this.trimDb = db; this.applyTrim(); this.emit(); }
  setMaster(db: number) { this.masterDb = db; this.master.gain.setTargetAtTime(dbToGain(db), this.ctx.currentTime, 0.01); this.emit(); }
  private applyTrim() { this.trim.gain.setTargetAtTime(dbToGain(this.slot === "B" ? this.trimDb : 0), this.ctx.currentTime, 0.01); }

  private activeBuf(c: Channel) { return this.slot === "B" && c.bufB ? c.bufB : c.bufA; }
  private activeParams(c: Channel) { return this.slot === "B" && c.paramsB ? c.paramsB : c.paramsA; }
  private applyAll() { for (const tid of this.channels.keys()) this.apply(tid); }
  private apply(tid: string) {
    const c = this.channels.get(tid)!;
    const p = this.activeParams(c), t = this.ctx.currentTime;
    const anySolo = [...this.channels.values()].some((x) => x.solo);
    const audible = !p.mute && (!anySolo || c.solo);
    const comp = this.slot === "B" && c.bufB ? c.compB : c.compA;
    // constant-power pan, unity at centre (same law as the backend)
    const th = ((Math.max(-1, Math.min(1, p.pan)) + 1) * Math.PI) / 4;
    c.stemGain.gain.setTargetAtTime(dbToGain(comp), t, 0.005);
    c.fader.gain.setTargetAtTime(dbToGain(p.gainDb), t, 0.01);
    c.gL.gain.setTargetAtTime(Math.cos(th) * Math.SQRT2, t, 0.01);
    c.gR.gain.setTargetAtTime(Math.sin(th) * Math.SQRT2, t, 0.01);
    c.muteGain.gain.setTargetAtTime(audible ? 1 : 0, t, 0.005);
    c.sendGain.gain.setTargetAtTime(p.send, t, 0.01);
  }

  // ---- transport ----
  private get cycling() { return this.cycle.on && this.cycle.R - this.cycle.L > 0.05; }
  /** Ctx time at which song position 0 plays in the current pass (for aligning recordings). */
  get songStart() { this.commitLoop(); return this.startAt; }
  get countingIn() { return this.playing && this.ctx.currentTime < this.startWhen; }

  private commitLoop() {
    const pl = this.pendingLoop;
    if (pl && this.ctx.currentTime >= pl.T) {
      this.startAt = pl.startAt;
      this.pendingLoop = null;
      for (const c of this.channels.values()) { c.src = c.next; c.next = null; }
    }
  }
  position(): number {
    if (!this.playing) return this.pausedAt;
    this.commitLoop();
    if (this.ctx.currentTime < this.startWhen) return this.pausedAt; // count-in
    const p = Math.max(0, this.ctx.currentTime - this.startAt);
    return this.recording || this.cycling ? p : Math.min(p, this.duration || 0);
  }
  /** Start every channel at ctx time `when` from song position `from` (as the next pass if `next`).
   *  In cycle mode a source that starts before R also stops exactly at R. */
  private startSources(when: number, from: number, next: boolean) {
    for (const c of this.channels.values()) {
      const buf = this.activeBuf(c);
      let s: AudioBufferSourceNode | null = null;
      if (buf && from < buf.duration) {
        s = this.ctx.createBufferSource();
        s.buffer = buf; s.connect(c.stemGain); s.start(when, Math.max(0, from));
        if (this.cycling && from < this.cycle.R) s.stop(when + (this.cycle.R - from));
      }
      if (next) c.next = s; else c.src = s;
    }
  }
  /** Schedule the next cycle pass shortly before the current one reaches R. */
  private loopTick() {
    if (!this.playing) return;
    this.commitLoop();
    if (!this.cycling || this.pendingLoop) return;
    const now = this.ctx.currentTime, endT = this.startAt + this.cycle.R;
    if (now - this.startAt >= this.cycle.R || endT - now > 0.2) return; // past R (started after it) or not yet
    this.pendingLoop = { T: endT, startAt: endT - this.cycle.L };
    this.startSources(endT, this.cycle.L, true);
  }
  /** Ctx-time → song-position pieces over [t0, t1) (for the metronome): {from, to, startAt}. */
  timeline(t0: number, t1: number): { from: number; to: number; startAt: number }[] {
    if (!this.playing) return [];
    const from = Math.max(t0, this.startWhen), out: { from: number; to: number; startAt: number }[] = [];
    if (from >= t1) return out;
    const pl = this.pendingLoop;
    const cut = (a: number, b: number, startAt: number) => {
      if (this.cycling && a - startAt < this.cycle.R) b = Math.min(b, startAt + this.cycle.R);
      if (b > a) out.push({ from: a, to: b, startAt });
    };
    if (pl && pl.T < t1) { cut(from, Math.min(t1, pl.T), this.startAt); cut(Math.max(from, pl.T), t1, pl.startAt); }
    else cut(from, t1, this.startAt);
    return out;
  }
  private restart(c: Channel) {
    c.src?.stop(); c.src?.disconnect(); c.src = null;
    const buf = this.activeBuf(c);
    if (!buf || !this.playing) return;
    const when = Math.max(this.ctx.currentTime + 0.02, this.startWhen), offset = when - this.startAt;
    if (offset >= buf.duration) return;
    const s = this.ctx.createBufferSource();
    s.buffer = buf; s.connect(c.stemGain); s.start(when, Math.max(0, offset));
    if (this.cycling && offset < this.cycle.R) s.stop(when + (this.cycle.R - offset));
    c.src = s;
  }
  /** Play from the playhead. `delay` (s) holds the song back, e.g. for a count-in. */
  /** Start the audio clock. Call it straight from a click or key press: browsers only allow
   *  audio to start during one, and that permission lapses a few seconds later (for example
   *  while a microphone prompt is open). Resolves false if the browser keeps audio blocked. */
  async unlock(): Promise<boolean> {
    if (this.ctx.state === "running") return true;
    const resumed = this.ctx.resume().then(() => true, () => false);
    return Promise.race([resumed, new Promise<boolean>((r) => setTimeout(() => r(this.ctx.state === "running"), 1500))]);
  }
  async play(delay = 0) {
    if (this.playing || (!this.duration && !this.recording)) return;
    if (!(await this.unlock())) return;
    if (!this.recording && !this.cycling && this.pausedAt >= this.duration - 0.01) this.pausedAt = 0;
    const when = this.ctx.currentTime + 0.03 + delay;
    this.startWhen = when;
    this.startAt = when - this.pausedAt;
    this.playing = true;
    this.pendingLoop = null;
    this.startSources(when, this.pausedAt, false);
    clearInterval(this.loopTimer);
    this.loopTimer = window.setInterval(() => this.loopTick(), 25);
    this.emit();
  }
  pause() {
    if (!this.playing) return;
    this.pausedAt = this.position();
    this.playing = false;
    this.pendingLoop = null;
    clearInterval(this.loopTimer);
    for (const c of this.channels.values()) {
      c.src?.stop(); c.src?.disconnect(); c.src = null;
      c.next?.stop(); c.next?.disconnect(); c.next = null;
    }
    this.emit();
  }
  toggle() { if (this.playing) this.pause(); else void this.play(); }
  stop() { this.pause(); this.pausedAt = 0; this.emit(); }
  seek(t: number) {
    const was = this.playing;
    if (was) this.pause();
    this.pausedAt = Math.max(0, t); // past the end is fine: you may record there
    this.emit();
    if (was) void this.play();
  }
  setCycle(c: Partial<{ on: boolean; L: number; R: number }>) {
    const next = { ...this.cycle, ...c };
    if (next.R < next.L) [next.L, next.R] = [next.R, next.L];
    const was = this.playing && !this.recording;
    if (was) this.pause();
    this.cycle = next;
    this.emit();
    if (was) void this.play();
  }

  // ---- meters (dBFS sample peak) ----
  levels(tid: string): [number, number] {
    const c = this.channels.get(tid);
    if (!c || !this.playing) return [-120, -120];
    return [levelDb(c.anL, this.tmp), levelDb(c.anR, this.tmp)];
  }
  masterLevels(): [number, number] {
    if (!this.playing) return [-120, -120];
    return [levelDb(this.mAnL, this.tmp), levelDb(this.mAnR, this.tmp)];
  }
}

export const engine = new MixEngine();
