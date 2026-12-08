import { createContext, useContext, useSyncExternalStore } from "react";
import type { Analysis, Audition, ChangeSet, Health, Op, Project, Step } from "./api";
import { engine } from "./audio/engine";

export type Run = <T>(label: string, fn: () => Promise<T>, pick: (r: T) => Project | null) => Promise<T | null>;

/** A live agent run (auto-mix or a chat message) and the steps it has reported so far. */
export type Activity = {
  runId: string; kind: "automix" | "chat"; title: string; userText?: string;
  steps: Step[]; running: boolean; failed: boolean; startedAt: number; endedAt?: number;
};
/** Background analysis after an import: the tracks already play while this runs. */
export type Importing = { runId: string; pid: string; files: number; steps: Step[]; done: boolean; failed: boolean };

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
};

export const StudioCtx = createContext<Studio | null>(null);
export const useStudio = () => useContext(StudioCtx)!;

/** Re-render when the playback engine changes (play state, buffers, A/B, solo). */
export const useEngine = () => useSyncExternalStore(engine.subscribe, engine.getVersion);
