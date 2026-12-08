import { createContext, useContext, useSyncExternalStore } from "react";
import type { Analysis, Audition, ChangeSet, Clip, Health, Op, Project, Step } from "./api";
import { engine } from "./audio/engine";
import type { ClickMode } from "./audio/metronome";
import type { InputSpec } from "./audio/recorder";

export type Run = <T>(label: string, fn: () => Promise<T>, pick: (r: T) => Project | null) => Promise<T | null>;

/** A live agent run (auto-mix or a chat message) and the steps it has reported so far. */
export type Activity = {
  runId: string; kind: "automix" | "chat"; title: string; userText?: string;
  steps: Step[]; running: boolean; failed: boolean; startedAt: number; endedAt?: number;
};
/** Background analysis after an import: the tracks already play while this runs. */
export type Importing = { runId: string; pid: string; files: number; steps: Step[]; done: boolean; failed: boolean; label?: string };

/** Recording preferences (kept in this browser). */
export type RecSettings = { deviceId: string; monitor: boolean; latencyMs: number; click: ClickMode; countIn: number };
/** A recording in progress: where it started, which tracks (or a new one) and inputs it feeds. */
export type RecState = {
  status: "idle" | "starting" | "recording" | "saving";
  startPos: number; songStart: number; cycle: [number, number] | null;
  targets: { target: string; tid: string | null; spec: InputSpec }[];
};

/** Like Run, but for agent work: fn gets a run id to pass to the API, and progress streams into `activity`. */
export type Agent = <T>(kind: Activity["kind"], title: string, fn: (runId: string) => Promise<T>,
  pick: (r: T) => Project | null, userText?: string) => Promise<T | null>;

export type Studio = {
  project: Project;
  analysis: Analysis | null;
  health: Health | null;
  run: Run;
  agent: Agent;
  activity: Activity | null;
  importing: Importing | null;
  selected: string | null;
  select: (tid: string | null) => void;
  /** pending changeset being auditioned, the ops ticked in it, and what playback needs for B */
  auditionCs: ChangeSet | null;
  checked: Set<string>;
  setChecked: (csId: string, ids: Set<string>) => void;
  auditionCsId: string | null;
  setAuditionCsId: (id: string) => void;
  audition: Audition | null;
  checkedOps: Op[];
  upload: (files: FileList | File[]) => void;
  /** clip editing: one undoable step over one or more tracks */
  editClips: (edits: { track: string; clips: Clip[] }[], label?: string) => Promise<Project | null>;
  selClips: Set<string>;
  setSelClips: (ids: Set<string>) => void;
  /** recording */
  armed: string[];
  toggleArm: (tid: string) => void;
  inputOf: (tid: string) => InputSpec;
  setInput: (tid: string, spec: InputSpec) => void;
  rec: RecState;
  record: () => void;
  stopRecord: (keep: boolean) => void;
  recSettings: RecSettings;
  setRecSettings: (p: Partial<RecSettings>) => void;
  setError: (msg: string | null) => void;
};

export const StudioCtx = createContext<Studio | null>(null);
export const useStudio = () => useContext(StudioCtx)!;

/** Re-render when the playback engine changes (play state, buffers, A/B, solo). */
export const useEngine = () => useSyncExternalStore(engine.subscribe, engine.getVersion);
