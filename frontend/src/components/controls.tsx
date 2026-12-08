// Mixer primitives: fader, knob, meter, drag-number. Values change live while dragging
// (onChange) and are committed once on release (onCommit) — one undo step per gesture.
import { useEffect, useRef, useState } from "react";
import { clamp, FADER_MARKS, faderDb, faderPos, fmtDb } from "../lib/format";

type Drag = { onChange: (v: number) => void; onCommit: (v: number) => void; disabled?: boolean };

export function Fader({ value, ghost, height = 132, onChange, onCommit, disabled }: Drag & { value: number; ghost?: number | null; height?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const live = useRef(value);
  const travel = height - 24;
  const top = (db: number) => (1 - faderPos(db)) * travel;
  const start = (e: React.PointerEvent) => {
    if (disabled) return;
    e.preventDefault();
    const y0 = e.clientY, p0 = faderPos(value), fine = e.shiftKey ? 0.25 : 1;
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const v = Math.round(faderDb(clamp(p0 - ((ev.clientY - y0) / travel) * fine, 0, 1)) * 10) / 10;
      live.current = v; onChange(v);
    };
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); onCommit(live.current); };
    live.current = value;
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  };
  return (
    <div className={`fader ${disabled ? "disabled" : ""}`} style={{ height }} ref={ref} onDoubleClick={() => !disabled && onCommit(0)}>
      <div className="fader-scale">
        {FADER_MARKS.map((m) => <span key={m} style={{ top: top(m) + 12 }}>{m > 0 ? `+${m}` : m}</span>)}
      </div>
      <div className="fader-slot" />
      {ghost != null && Math.abs(ghost - value) > 0.05 && <div className="fader-cap ghost" style={{ top: top(ghost) }} title={`proposed ${fmtDb(ghost)} dB`} />}
      <div className="fader-cap" style={{ top: top(value) }} onPointerDown={start} />
    </div>
  );
}

export function Knob({ value, min, max, bipolar, size = 34, label, display, onChange, onCommit, reset = 0, disabled, ghost }:
  Drag & { value: number; min: number; max: number; bipolar?: boolean; size?: number; label?: string; display: string; reset?: number; ghost?: number | null }) {
  const live = useRef(value);
  const frac = (v: number) => (clamp(v, min, max) - min) / (max - min);
  const ang = (v: number) => -135 + frac(v) * 270;
  const r = size / 2 - 3, c = size / 2;
  const pt = (a: number) => [c + r * Math.sin((a * Math.PI) / 180), c - r * Math.cos((a * Math.PI) / 180)];
  const arc = (a0: number, a1: number) => {
    const [x0, y0] = pt(a0), [x1, y1] = pt(a1);
    return `M ${x0} ${y0} A ${r} ${r} 0 ${Math.abs(a1 - a0) > 180 ? 1 : 0} ${a1 > a0 ? 1 : 0} ${x1} ${y1}`;
  };
  const from = bipolar ? 0 : -135, to = ang(value);
  const start = (e: React.PointerEvent) => {
    if (disabled) return;
    e.preventDefault();
    const y0 = e.clientY, v0 = value, fine = e.shiftKey ? 0.2 : 1;
    const move = (ev: PointerEvent) => {
      const v = clamp(v0 - ((ev.clientY - y0) / 140) * (max - min) * fine, min, max);
      live.current = Math.round(v * 100) / 100; onChange(live.current);
    };
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); onCommit(live.current); };
    live.current = value;
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  };
  const [gx, gy] = ghost != null ? pt(ang(ghost)) : [0, 0];
  return (
    <div className={`knob ${disabled ? "disabled" : ""}`} onDoubleClick={() => !disabled && onCommit(reset)} title="drag up/down · shift = fine · double-click = reset">
      <svg width={size} height={size} onPointerDown={start}>
        <path d={arc(-135, 135)} className="knob-track" />
        {Math.abs(to - from) > 0.5 && <path d={arc(Math.min(from, to), Math.max(from, to))} className="knob-value" />}
        <line x1={c} y1={c} x2={pt(to)[0]} y2={pt(to)[1]} className="knob-pointer" />
        {ghost != null && Math.abs(ghost - value) > 0.005 && <circle cx={gx} cy={gy} r={2.6} className="knob-ghost" />}
      </svg>
      <div className="knob-text">{label && <span>{label}</span>}{display}</div>
    </div>
  );
}

// dBFS meter, -60..+6, drawn on a canvas from a getter; peak hold 1.5 s.
export function Meter({ get, height = 132, width = 12, horizontal = false }: { get: () => [number, number]; height?: number; width?: number; horizontal?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [clip, setClip] = useState(false);
  const clipRef = useRef(false);
  const getRef = useRef(get);
  getRef.current = get;
  useEffect(() => {
    const cv = ref.current!, g = cv.getContext("2d")!;
    const W = horizontal ? height : width, H = horizontal ? width : height;
    const dpr = window.devicePixelRatio || 1;
    cv.width = (horizontal ? H : W) * dpr; cv.height = (horizontal ? W : H) * dpr;
    let raf = 0;
    const hold = [-120, -120], holdT = [0, 0], shown = [-120, -120];
    const frac = (db: number) => clamp((db + 60) / 66, 0, 1);
    const draw = () => {
      const lv = getRef.current(), now = performance.now();
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (horizontal) { g.translate(0, W); g.rotate(-Math.PI / 2); }
      g.clearRect(0, 0, W, H);
      const bw = (W - 1) / 2;
      for (let i = 0; i < 2; i++) {
        shown[i] = lv[i] > shown[i] ? lv[i] : shown[i] - 0.9; // fast attack, ~50 dB/s fall
        if (lv[i] > hold[i] || now - holdT[i] > 1500) { hold[i] = lv[i]; holdT[i] = now; }
        if (lv[i] > -0.1 && !clipRef.current) { clipRef.current = true; setClip(true); }
        const x = i * (bw + 1), h = frac(shown[i]) * H;
        g.fillStyle = "#1a1d22"; g.fillRect(x, 0, bw, H);
        const grad = g.createLinearGradient(0, H, 0, 0);
        grad.addColorStop(0, "#2fbf71"); grad.addColorStop(0.72, "#7fd34e"); grad.addColorStop(0.86, "#e6c63a"); grad.addColorStop(0.95, "#e5533c");
        g.fillStyle = grad; g.fillRect(x, H - h, bw, h);
        if (hold[i] > -60) { g.fillStyle = hold[i] > -0.1 ? "#ff5a44" : "#d8dde6"; g.fillRect(x, H - frac(hold[i]) * H, bw, 1.5); }
      }
      g.fillStyle = "rgba(255,255,255,0.18)"; g.fillRect(0, H - frac(0) * H, W, 1);
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [height, width, horizontal]);
  const style = horizontal ? { width: height, height: width } : { width, height };
  return (
    <div className="meter" style={{ position: "relative" }}>
      <div className={`clip ${clip ? "on" : ""}`} onClick={() => { clipRef.current = false; setClip(false); }} title="clip (click to reset)" />
      <canvas ref={ref} style={style} />
    </div>
  );
}

// Number you drag vertically (like DAW parameter fields); double-click to type.
export function DragNumber({ value, min, max, step, fmt, onCommit, disabled, log }:
  { value: number; min: number; max: number; step: number; fmt: (v: number) => string; onCommit: (v: number) => void; disabled?: boolean; log?: boolean }) {
  const [live, setLive] = useState<number | null>(null);
  const [typing, setTyping] = useState(false);
  const v = live ?? value;
  const start = (e: React.PointerEvent) => {
    if (disabled || typing) return;
    e.preventDefault();
    const y0 = e.clientY, fine = e.shiftKey ? 0.2 : 1;
    let cur = value;
    const move = (ev: PointerEvent) => {
      const d = (y0 - ev.clientY) * fine;
      const raw = log ? value * Math.pow(max / min, d / 300) : value + (d / 150) * (max - min);
      cur = clamp(Math.round(raw / step) * step, min, max);
      setLive(cur);
    };
    const up = () => {
      window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
      setLive(null);
      if (cur !== value) onCommit(cur);
    };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  };
  if (typing) {
    return <input className="dragnum editing" autoFocus defaultValue={value}
      onBlur={(e) => { setTyping(false); const n = parseFloat(e.target.value); if (!Number.isNaN(n)) onCommit(clamp(n, min, max)); }}
      onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); if (e.key === "Escape") setTyping(false); }} />;
  }
  return <span className={`dragnum ${disabled ? "disabled" : ""}`} onPointerDown={start} onDoubleClick={() => !disabled && setTyping(true)}>{fmt(v)}</span>;
}
