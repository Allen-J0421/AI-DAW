// Microphone / audio-interface input. One device is open at a time; all of its channels are
// captured sample-exactly (AudioWorklet on the playback context, so capture and playback share
// one clock) and each armed track takes the channel(s) it is set to. Browser processing
// (echo cancellation, noise suppression, auto gain) is switched off: a DAW records the raw input.
import { engine } from "./engine";

/** Which input channel(s) a track records: channel `ch` (0-based), or `ch` and `ch + 1` as stereo. */
export type InputSpec = { ch: number; stereo: boolean };
export type Take = { channels: Float32Array[]; firstFrame: number; sr: number };

const BUCKET = 256;

class Recorder {
  stream: MediaStream | null = null;
  deviceId = "";
  channels = 0;
  error: string | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private node: AudioWorkletNode | null = null;
  private split: ChannelSplitterNode | null = null;
  private meters: AnalyserNode[] = [];
  private monitorOut: GainNode | null = null;
  private monitorNodes: AudioNode[] = [];
  private loaded = false;
  private chunks: { frame: number; channels: Float32Array[] }[] = [];
  private done: (() => void) | null = null;
  /** live overview while recording: per channel min/max per BUCKET samples */
  live: { min: number[]; max: number[] }[] = [];
  private liveFill: number[] = [];
  private tmp = new Float32Array(1024);
  private listeners = new Set<() => void>();
  version = 0;

  subscribe = (fn: () => void) => { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; };
  getVersion = () => this.version;
  private emit() { this.version++; this.listeners.forEach((f) => f()); }

  async devices(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput");
  }

  get isOpen() { return !!this.stream && this.stream.active; }

  /** Open (or switch to) an input device. Asks for permission the first time. */
  async open(deviceId = this.deviceId): Promise<void> {
    if (this.isOpen && (!deviceId || deviceId === this.deviceId)) return; // "" = whatever is open
    this.close();
    const ctx = engine.ctx;
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't record audio (use Chrome or Safari on localhost).");
    if (!this.loaded) { await ctx.audioWorklet.addModule("/capture-worklet.js"); this.loaded = true; }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          channelCount: { ideal: 32 },
          echoCancellation: false, noiseSuppression: false, autoGainControl: false,
        },
      });
    } catch (e) {
      const name = (e as DOMException).name;
      throw new Error(name === "NotAllowedError" ? "Microphone access was blocked. Allow it in the browser's site settings and try again."
        : name === "NotFoundError" ? "No audio input found. Connect a microphone or audio interface." : (e as Error).message);
    }
    const track = this.stream.getAudioTracks()[0];
    this.deviceId = track.getSettings().deviceId ?? deviceId;
    try {
      this.source = ctx.createMediaStreamSource(this.stream);
    } catch (e) {
      this.close();
      throw new Error(`This browser can't record from this device at ${ctx.sampleRate} Hz (${(e as Error).message}). Try Chrome or Safari.`);
    }
    this.channels = Math.max(1, track.getSettings().channelCount ?? this.source.channelCount ?? 1);
    this.node = new AudioWorkletNode(ctx, "capture", {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      channelCount: this.channels, channelCountMode: "explicit", channelInterpretation: "discrete",
    });
    const sink = ctx.createGain(); sink.gain.value = 0; // keeps the worklet pulled by the graph
    this.node.connect(sink).connect(ctx.destination);
    this.source.connect(this.node);
    this.split = ctx.createChannelSplitter(this.channels);
    this.source.connect(this.split);
    this.meters = Array.from({ length: this.channels }, (_, i) => {
      const a = ctx.createAnalyser(); a.fftSize = 1024; this.split!.connect(a, i); return a;
    });
    this.monitorOut = ctx.createGain();
    this.monitorOut.connect(ctx.destination);
    this.node.port.onmessage = (e) => {
      const d = e.data as { frame?: number; channels?: Float32Array[]; done?: boolean };
      if (d.done) { this.done?.(); this.done = null; return; }
      if (d.channels) { this.chunks.push({ frame: d.frame!, channels: d.channels }); this.addLive(d.channels); }
    };
    this.error = null;
    this.emit();
  }

  close() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.source?.disconnect(); this.node?.disconnect(); this.split?.disconnect(); this.monitorOut?.disconnect();
    this.monitorNodes.forEach((n) => n.disconnect());
    this.stream = null; this.source = null; this.node = null; this.split = null; this.monitorOut = null;
    this.meters = []; this.monitorNodes = []; this.channels = 0;
    this.emit();
  }

  /** Hear these inputs through the app (each spec mono to both sides, or as a stereo pair). */
  setMonitor(specs: InputSpec[]) {
    this.monitorNodes.forEach((n) => n.disconnect());
    this.monitorNodes = [];
    if (!this.split || !this.monitorOut) return;
    const ctx = engine.ctx;
    for (const s of specs) {
      if (s.ch >= this.channels) continue;
      const merge = ctx.createChannelMerger(2);
      const r = s.stereo && s.ch + 1 < this.channels ? s.ch + 1 : s.ch;
      this.split.connect(merge, s.ch, 0);
      this.split.connect(merge, r, 1);
      merge.connect(this.monitorOut);
      this.monitorNodes.push(merge);
    }
  }

  level(ch: number): number {
    const a = this.meters[ch];
    if (!a) return -120;
    a.getFloatTimeDomainData(this.tmp);
    let p = 0;
    for (let i = 0; i < this.tmp.length; i++) { const v = Math.abs(this.tmp[i]); if (v > p) p = v; }
    return p > 0 ? 20 * Math.log10(p) : -120;
  }

  start() {
    if (!this.node) throw new Error("No input open");
    this.chunks = [];
    this.live = Array.from({ length: this.channels }, () => ({ min: [], max: [] }));
    this.liveFill = Array(this.channels).fill(0);
    this.node.port.postMessage("start");
  }

  private addLive(chs: Float32Array[]) {
    chs.forEach((d, c) => {
      const L = this.live[c];
      if (!L) return;
      for (let i = 0; i < d.length; i++) {
        if (this.liveFill[c] === 0) { L.min.push(0); L.max.push(0); }
        const k = L.min.length - 1, v = d[i];
        if (v < L.min[k]) L.min[k] = v; else if (v > L.max[k]) L.max[k] = v;
        this.liveFill[c] = (this.liveFill[c] + 1) % BUCKET;
      }
    });
    this.emit();
  }
  get liveBucket() { return BUCKET; }

  /** Stop capturing; resolves with everything captured since start(). */
  async stop(): Promise<Take> {
    if (!this.node) throw new Error("No input open");
    await new Promise<void>((res) => { this.done = res; this.node!.port.postMessage("stop"); setTimeout(res, 500); });
    const chunks = this.chunks;
    this.chunks = [];
    const n = chunks.reduce((s, c) => s + c.channels[0].length, 0);
    const nch = chunks[0]?.channels.length ?? this.channels;
    const channels = Array.from({ length: nch }, () => new Float32Array(n));
    let at = 0;
    for (const c of chunks) { c.channels.forEach((d, i) => channels[i].set(d, at)); at += c.channels[0].length; }
    return { channels, firstFrame: chunks[0]?.frame ?? 0, sr: engine.ctx.sampleRate };
  }

  /** Seconds between a sound reaching the performer's ears in sync with the song and its arrival here. */
  latency(userOffsetMs: number): number {
    const ctx = engine.ctx as AudioContext & { outputLatency?: number };
    const input = (this.stream?.getAudioTracks()[0]?.getSettings() as { latency?: number } | undefined)?.latency ?? 0;
    return (ctx.baseLatency || 0) + (ctx.outputLatency || 0) + input + userOffsetMs / 1000;
  }
}

export const recorder = new Recorder();

/** 32-bit float WAV of the given channels. */
export function encodeWav(channels: Float32Array[], sr: number): Blob {
  const nch = channels.length, n = channels[0]?.length ?? 0;
  const buf = new ArrayBuffer(44 + n * nch * 4), v = new DataView(buf);
  const str = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + n * nch * 4, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 3, true); v.setUint16(22, nch, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * nch * 4, true); v.setUint16(32, nch * 4, true); v.setUint16(34, 32, true);
  str(36, "data"); v.setUint32(40, n * nch * 4, true);
  const out = new Float32Array(buf, 44);
  for (let i = 0; i < n; i++) for (let c = 0; c < nch; c++) out[i * nch + c] = channels[c][i];
  return new Blob([buf], { type: "audio/wav" });
}

/** The channel(s) a spec selects from a take. */
export function pick(take: Take, spec: InputSpec): Float32Array[] {
  const L = take.channels[Math.min(spec.ch, take.channels.length - 1)];
  if (!spec.stereo) return [L];
  return [L, take.channels[Math.min(spec.ch + 1, take.channels.length - 1)]];
}
