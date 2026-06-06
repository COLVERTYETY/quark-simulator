// Shared tunable parameter set for the benchmark optimizer. The sweep searches a
// single ParamSet that is scored across ALL scenarios, then applied globally to
// Params. Only continuous force/photon/integration knobs are tuned here; discrete
// per-scenario switches (Yukawa on/off, boundary rules) are set by each scenario.

import type { Params } from "../state/uniforms";
import type { ClassifierConfig } from "./Classifier";

export interface ParamSpec {
  key: ParamKey;
  min: number;
  max: number;
  /** Coordinate-descent step as a fraction of (max-min). */
  stepFrac?: number;
}

export type ParamKey =
  | "kE"
  | "kColor"
  | "rColor"
  | "kPauli"
  | "rPauli"
  | "eps"
  | "kYuk"
  | "r0"
  | "emitProb"
  | "energyGap"
  | "rCapture"
  | "cSim"
  | "restitution"
  | "maxSpeed"
  | "baseDt";

export type ParamSet = Record<ParamKey, number>;

export const PARAM_SPECS: ParamSpec[] = [
  { key: "kE", min: 0, max: 8 },
  { key: "kColor", min: 20, max: 300 },
  { key: "rColor", min: 2, max: 20 },
  { key: "kPauli", min: 0, max: 30 },
  { key: "rPauli", min: 0.4, max: 5 },
  { key: "eps", min: 0.3, max: 4 },
  { key: "kYuk", min: 0, max: 60 },
  { key: "r0", min: 1, max: 12 },
  { key: "emitProb", min: 0, max: 4 },
  { key: "energyGap", min: 0.2, max: 4 },
  { key: "rCapture", min: 0.1, max: 4 },
  { key: "cSim", min: 20, max: 160 },
  { key: "restitution", min: 0.3, max: 1 },
  { key: "maxSpeed", min: 10, max: 120 },
  { key: "baseDt", min: 0.004, max: 0.02 },
];

export const PARAM_KEYS: ParamKey[] = PARAM_SPECS.map((s) => s.key);

const clamp = (v: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, v));

/** Snapshot the tunable subset of the live Params. */
export function readParamSet(params: Params): ParamSet {
  const out = {} as ParamSet;
  for (const k of PARAM_KEYS) out[k] = (params as unknown as Record<ParamKey, number>)[k];
  return out;
}

/** Write a ParamSet back onto the live Params (only the tunable keys). */
export function applyParamSet(params: Params, set: ParamSet): void {
  const p = params as unknown as Record<ParamKey, number>;
  for (const k of PARAM_KEYS) {
    if (set[k] !== undefined) p[k] = set[k];
  }
}

/** Clamp every value to its spec range (in place + returned). */
export function clampSet(set: ParamSet): ParamSet {
  for (const spec of PARAM_SPECS) set[spec.key] = clamp(set[spec.key], spec.min, spec.max);
  return set;
}

/** Uniform-random candidate across the full search space. */
export function randomSet(): ParamSet {
  const out = {} as ParamSet;
  for (const spec of PARAM_SPECS) {
    out[spec.key] = spec.min + Math.random() * (spec.max - spec.min);
  }
  return out;
}

export const cloneSet = (set: ParamSet): ParamSet => ({ ...set });

// ---- Classifier thresholds (Stage B calibration) --------------------------
export type ClassifierKey = keyof ClassifierConfig;

export interface ClassifierSpec {
  key: ClassifierKey;
  min: number;
  max: number;
  stepFrac?: number;
}

// Ranges mirror the classifier sliders wired in main.ts.
export const CLASSIFIER_SPECS: ClassifierSpec[] = [
  { key: "bondQuark", min: 1.0, max: 5.0 },
  { key: "atomRadius", min: 4.0, max: 24.0 },
  { key: "colorEps", min: 0.1, max: 1.0 },
  { key: "stableTime", min: 0.2, max: 3.0 },
];

/** Shape of public/tuned-params.json written by the headless optimizer. */
export interface TunedParams {
  params: ParamSet;
  classifier: ClassifierConfig;
  scores?: { physics?: number; labeling?: number };
  createdAt?: string;
}

export const cloneClassifier = (c: ClassifierConfig): ClassifierConfig => ({ ...c });

export function clampClassifier(c: ClassifierConfig): ClassifierConfig {
  for (const spec of CLASSIFIER_SPECS) {
    c[spec.key] = clamp(c[spec.key], spec.min, spec.max);
  }
  return c;
}
