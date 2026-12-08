"""Continuous mode: when a track is added or replaced, propose a minimal changeset for it
and the tracks it clashes with. Only once the user has started mixing (history not empty);
before that, the first full proposal covers every track."""
import logging
import threading

from . import config, engine, progress, state
from .agent import loop

log = logging.getLogger(__name__)


def on_tracks_changed(project: dict, track_ids: list[str]) -> dict | None:
    if not track_ids or not state.is_mixing(project):
        return None
    return loop.plan_mix(project, trigger="new_track", scope=track_ids)


def analyze_in_background(pid: str, track_ids: list[str], run_id: str | None,
                          propose_for: list[str] | None = None) -> threading.Thread:
    """After an import: measure the new tracks, then (in a project already being mixed) propose
    settings for them. Runs on its own thread so the tracks can be played while this works;
    steps go to the progress stream run_id. Holds the project lock only for the proposal.
    propose_for: the tracks that are new to the mix (default: all of track_ids); a take recorded
    onto an existing track is measured but doesn't start a new proposal."""
    propose = track_ids if propose_for is None else propose_for
    def work():
        with progress.running(run_id):
            try:
                p = state.load(pid)
                tracks = [t for t in p["tracks"] if t["id"] in track_ids]
                ctx = engine.MixContext(p)
                for i, t in enumerate(tracks, 1):
                    progress.step(f"Analyzing {t['name']} ({i}/{len(tracks)})", done=i - 1, total=len(tracks))
                    ctx.analysis0(t)
                progress.step("Finding where tracks cover each other (masking)", done=len(tracks), total=len(tracks))
                engine.measurements(p)
                with state.project_lock(pid):
                    p = state.load(pid)
                    still_there = [t["id"] for t in p["tracks"] if t["id"] in propose]
                    cs = on_tracks_changed(p, still_there)
                    if cs:
                        state.save(p)
                progress.step("Analysis ready", kind="detail", done=len(tracks), total=len(tracks),
                              changeset=cs["id"] if cs else None)
            except KeyError:  # the project or a track was deleted meanwhile
                progress.step("Stopped: the project or a track was removed", kind="detail")
            except Exception as exc:
                log.exception("background analysis failed for %s", pid)
                progress.step(f"Analysis failed: {type(exc).__name__}: {exc}", kind="detail", failed=True)

    th = threading.Thread(target=work, name=f"analyze-{pid}", daemon=True)
    th.start()
    return th


def replace_asset(project: dict, tid: str, asset_hash: str, n_samples: int) -> bool:
    """Swap a track's audio. Returns False when the content is identical (nothing to re-analyze)."""
    t = state.track_by_id(project, tid)
    if state.plain_asset(t) == asset_hash:
        return False
    t["clips"] = [state.make_clip(asset_hash, n_samples)]
    state.sync_length(t)
    return True
