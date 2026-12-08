import { api, type Track } from "../api";
import { engine } from "../audio/engine";
import type { Run } from "../studio";

// Mute and solo exclude each other on a track: a muted track you solo would stay silent, and a
// soloed track you mute would silence everything else for nothing. So turning one on turns the other off.
// Mute is part of the mix (saved, undoable); solo is monitoring only (lives in the playback engine).

export function toggleMute(run: Run, pid: string, t: Track) {
  const muting = !t.mute;
  if (muting && engine.isSolo(t.id)) engine.setSolo(t.id, false);
  return run(muting ? "Mute" : "Unmute", () => api.patchTrack(pid, t.id, { mute: muting }), (p) => p);
}

export function toggleSolo(run: Run, pid: string, t: Track) {
  const soloing = !engine.isSolo(t.id);
  engine.setSolo(t.id, soloing);
  if (soloing && t.mute) void run("Unmute", () => api.patchTrack(pid, t.id, { mute: false }), (p) => p);
}
