// Waveform overviews of recordings (int8 min/max per 256 samples), fetched once per recording
// and shared by every clip that plays from it.
import { useSyncExternalStore } from "react";

export type AssetPeaks = { data: Int8Array; bucket: number };

const cache = new Map<string, AssetPeaks>();
const pending = new Set<string>();
const listeners = new Set<() => void>();
let version = 0;

export function assetPeaks(pid: string, asset: string): AssetPeaks | null {
  const hit = cache.get(asset);
  if (hit) return hit;
  if (!pending.has(asset)) {
    pending.add(asset);
    fetch(`/api/projects/${pid}/assets/${asset}/peaks`)
      .then(async (r) => {
        if (!r.ok) throw new Error(r.statusText);
        cache.set(asset, { data: new Int8Array(await r.arrayBuffer()), bucket: Number(r.headers.get("X-Bucket") ?? 256) });
        version++;
        listeners.forEach((f) => f());
      })
      .catch(() => undefined)
      .finally(() => pending.delete(asset));
  }
  return null;
}

/** Re-render when any recording's peaks arrive. */
export const usePeaksVersion = () => useSyncExternalStore(
  (f) => { listeners.add(f); return () => { listeners.delete(f); }; },
  () => version,
);
