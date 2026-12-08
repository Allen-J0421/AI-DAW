// Records the input exactly as it arrives in the audio graph. Blocks are posted with the
// context frame of their first sample, so the main thread knows when each sample was captured.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.recording = false;
    this.buf = null;
    this.fill = 0;
    this.frame0 = 0;
    this.port.onmessage = (e) => {
      if (e.data === "start") { this.recording = true; this.buf = null; this.fill = 0; }
      else if (e.data === "stop") { this.flush(); this.recording = false; this.port.postMessage({ done: true }); }
    };
  }
  flush() {
    if (this.buf && this.fill) this.port.postMessage({ frame: this.frame0, channels: this.buf.map((c) => c.slice(0, this.fill)) });
    this.buf = null; this.fill = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!this.recording || !input || !input.length) return true;
    const n = input[0].length;
    if (!this.buf || this.buf.length !== input.length) {
      this.flush();
      this.buf = input.map(() => new Float32Array(4096));
      this.frame0 = currentFrame;
    }
    if (this.fill === 0) this.frame0 = currentFrame;
    for (let c = 0; c < input.length; c++) this.buf[c].set(input[c], this.fill);
    this.fill += n;
    if (this.fill + n > 4096) this.flush();
    return true;
  }
}
registerProcessor("capture", Capture);
