// Headless benchmark runner. Drives the GPU directly (no render) to run each
// scenario under a candidate parameter set and score it. The main rAF loop must
// be suspended while this runs so it owns the device queue. Reuses Simulation's
// existing readback paths and a private Classifier for counts.
//
// Each scenario is run across several seeds: every run applies a deterministic
// initial-condition jitter and pins the emission RNG, so the aggregated score
// (mean/std/pass-rate) reflects robustness rather than one exact setup.

import { MASSES, type BoundaryRule } from "../state/constants";
import { mulberry32 } from "./init";
import { Classifier, type ClassifierConfig } from "./Classifier";
import type { Simulation } from "./Simulation";
import {
  SCENARIOS,
  applyJitter,
  type Probe,
  type Scenario,
  type ScenarioEnv,
} from "./scenarios";
import { applyParamSet, readParamSet, type ParamSet } from "./tuning";
import type { Params } from "../state/uniforms";

export interface ScenarioResult {
  id: string;
  name: string;
  score: number;
  pass: boolean;
  metrics: { label: string; value: number; target: string }[];
}

export interface AggregatedScenarioResult extends ScenarioResult {
  scoreStd: number;
  passRate: number; // fraction of seeds that passed
  runs: number; // seed count
}

export interface AggregateResult {
  total: number;
  perScenario: AggregatedScenarioResult[];
}

export interface RunOpts {
  seeds?: number; // runs per scenario (default 5)
  jitterScale?: number; // global multiplier on per-scenario jitter (default 1)
  cancel?: () => boolean;
}

interface ParamSnapshot {
  set: ParamSet;
  simSpeed: number;
  yukawaOn: boolean;
  matterBoundary: BoundaryRule;
  photonBoundary: BoundaryRule;
  spinSelection: boolean;
  accel: boolean;
}

const STEPS_PER_BATCH = 24;
const MAX_STEPS = 4000;
const CHECKPOINTS = 4; // intermediate probes captured for series-aware scoring

/** FNV-1a style hash so each (scenario, seedIndex) gets an independent stream. */
function hashSeed(id: string, k: number): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619);
  h = Math.imul(h ^ (k + 1), 16777619);
  return (h >>> 0) || 1;
}

function mean(xs: number[]): number {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
}
function std(xs: number[], m: number): number {
  if (xs.length < 2) return 0;
  return Math.sqrt(mean(xs.map((x) => (x - m) * (x - m))));
}

export class BenchmarkRunner {
  private readonly classifier = new Classifier();

  constructor(
    private readonly device: GPUDevice,
    private readonly sim: Simulation,
    private readonly params: Params,
  ) {}

  /** Swap the classifier thresholds used while scoring (Stage B calibration). */
  setClassifierConfig(cfg: ClassifierConfig): void {
    this.classifier.config = { ...cfg };
  }

  private env(): ScenarioEnv {
    return {
      cSim: this.params.cSim,
      halfX: this.params.boxHalfX,
      halfY: this.params.boxHalfY,
      kE: this.params.kE,
      eps: this.params.eps,
      mElectron: MASSES.electron,
    };
  }

  private seedList(n: number): number[] {
    const count = Math.max(1, Math.floor(n));
    return Array.from({ length: count }, (_, i) => i);
  }

  /** Run every scenario across `seeds` seeds; returns mean total + aggregates. */
  async runAll(set: ParamSet, opts?: RunOpts): Promise<AggregateResult> {
    const snap = this.snapshot();
    const seeds = this.seedList(opts?.seeds ?? 5);
    const jitterScale = opts?.jitterScale ?? 1;
    const per: AggregatedScenarioResult[] = [];
    try {
      for (const s of SCENARIOS) {
        per.push(await this.runScenarioSeeds(s, set, seeds, jitterScale, opts));
        if (opts?.cancel?.()) break;
      }
    } finally {
      this.restore(snap);
      this.sim.writeUniforms();
    }
    const total = per.length ? mean(per.map((r) => r.score)) : 0;
    return { total, perScenario: per };
  }

  /** Run one scenario across the given seeds and aggregate the results. */
  async runScenarioSeeds(
    s: Scenario,
    set: ParamSet,
    seeds: number[],
    jitterScale: number,
    opts?: RunOpts,
  ): Promise<AggregatedScenarioResult> {
    const runs: ScenarioResult[] = [];
    for (const seed of seeds) {
      runs.push(await this.runScenario(s, set, seed, jitterScale, opts));
      if (opts?.cancel?.()) break;
    }
    const scores = runs.map((r) => r.score);
    const m = mean(scores);
    // Average each metric by index (labels are stable per scenario).
    const metrics = (runs[0]?.metrics ?? []).map((mt, i) => ({
      label: mt.label,
      value: mean(runs.map((r) => r.metrics[i]?.value ?? 0).filter((v) => isFinite(v))),
      target: mt.target,
    }));
    return {
      id: s.id,
      name: s.name,
      score: m,
      scoreStd: std(scores, m),
      passRate: runs.length ? runs.filter((r) => r.pass).length / runs.length : 0,
      runs: runs.length,
      pass: runs.length ? runs.filter((r) => r.pass).length / runs.length >= 0.5 : false,
      metrics,
    };
  }

  /** Run a single scenario under `set` at one seed and return its scored result. */
  async runScenario(
    s: Scenario,
    set: ParamSet,
    seed: number,
    jitterScale: number,
    opts?: RunOpts,
  ): Promise<ScenarioResult> {
    applyParamSet(this.params, set);
    this.params.simSpeed = 1;
    this.params.yukawaOn = s.yukawa ?? false;
    this.params.matterBoundary = s.matterBoundary ?? "reflect";
    this.params.photonBoundary = s.photonBoundary ?? "escape";
    // Spin selection is a live-sim vertex constraint, not a calibrated knob;
    // keep it off so photon scenarios test the pure energy-tolerance physics.
    this.params.spinSelection = false;
    // Calibrate against the exact all-pairs solver so expected outcomes don't
    // bake in Barnes-Hut approximation error (scenarios are small anyway).
    this.params.accel = false;
    this.params.resetSeed(hashSeed(s.id, seed));

    const setup = s.setup(this.env());
    const jit = s.jitter ?? { pos: 1.2, vel: 2.0 };
    if (jitterScale > 0 && (jit.pos > 0 || jit.vel > 0)) {
      applyJitter(setup.particles, mulberry32(hashSeed(s.id, seed)), jit.pos * jitterScale, jit.vel * jitterScale);
    }

    this.sim.seedState(setup);
    this.classifier.reset();
    this.sim.writeUniforms();

    const start = await this.captureProbe(0);
    const series: Probe[] = [start];

    const dt = Math.max(this.params.baseDt, 1e-4);
    const steps = Math.min(MAX_STEPS, Math.max(1, Math.ceil(s.durationSec / dt)));
    const checkpoints = new Set(
      Array.from({ length: CHECKPOINTS }, (_, i) => Math.floor(((i + 1) * steps) / (CHECKPOINTS + 1))),
    );

    let done = 0;
    while (done < steps) {
      const batch = Math.min(STEPS_PER_BATCH, steps - done);
      this.sim.writeUniforms(); // advances frameSeed once per batch
      const enc = this.device.createCommandEncoder({ label: "bench-batch" });
      for (let k = 0; k < batch; k++) this.sim.step(enc);
      this.device.queue.submit([enc.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      done += batch;
      if (checkpoints.has(done) && done < steps) {
        series.push(await this.captureProbe((done / steps) * s.durationSec));
      }
      if (opts?.cancel?.()) break;
    }

    const end = await this.captureProbe(s.durationSec);
    series.push(end);
    const ev = s.evaluate(end, start, series);
    return { id: s.id, name: s.name, score: ev.score, pass: ev.pass, metrics: ev.metrics };
  }

  /**
   * Score how well the current classifier thresholds reproduce the known
   * identity of each labelable scenario, under frozen physics `set`. Stage B
   * objective: mean count-match accuracy across scenarios and seeds.
   */
  async scoreLabeling(
    set: ParamSet,
    seeds: number[],
    jitterScale: number,
    opts?: RunOpts,
  ): Promise<number> {
    const snap = this.snapshot();
    const labelable = SCENARIOS.filter((s) => s.expected);
    const perScenario: number[] = [];
    try {
      for (const s of labelable) {
        const accs: number[] = [];
        for (const seed of seeds) {
          await this.runScenario(s, set, seed, jitterScale, opts);
          accs.push(countMatch(this.lastCounts, s.expected!));
          if (opts?.cancel?.()) break;
        }
        perScenario.push(mean(accs));
        if (opts?.cancel?.()) break;
      }
    } finally {
      this.restore(snap);
      this.sim.writeUniforms();
    }
    return perScenario.length ? mean(perScenario) : 0;
  }

  /** Counts from the most recent classify (used by scoreLabeling). */
  private lastCounts: Record<string, number> = {};

  /** Encode reduction + particle readback, await, classify -> Probe. */
  private async captureProbe(elapsed: number): Promise<Probe> {
    const enc = this.device.createCommandEncoder({ label: "bench-probe" });
    this.sim.encodeReduction(enc);
    this.sim.encodeParticleReadback(enc);
    this.device.queue.submit([enc.finish()]);

    await this.sim.pollReadout();
    const data = await this.sim.pollParticles();

    let counts: Record<string, number> = {};
    let clusters: Probe["clusters"] = [];
    if (data) {
      const r = this.classifier.classify(data, this.sim.n, Math.max(elapsed, 0.25));
      counts = r.counts;
      clusters = r.clusters;
    }
    this.lastCounts = counts;
    return {
      readout: { ...this.sim.lastReadout },
      counts,
      clusters,
      particles: data ?? new Float32Array(0),
      n: this.sim.n,
      elapsed,
    };
  }

  private snapshot(): ParamSnapshot {
    return {
      set: readParamSet(this.params),
      simSpeed: this.params.simSpeed,
      yukawaOn: this.params.yukawaOn,
      matterBoundary: this.params.matterBoundary,
      photonBoundary: this.params.photonBoundary,
      spinSelection: this.params.spinSelection,
      accel: this.params.accel,
    };
  }

  private restore(s: ParamSnapshot): void {
    applyParamSet(this.params, s.set);
    this.params.simSpeed = s.simSpeed;
    this.params.yukawaOn = s.yukawaOn;
    this.params.matterBoundary = s.matterBoundary;
    this.params.photonBoundary = s.photonBoundary;
    this.params.spinSelection = s.spinSelection;
    this.params.accel = s.accel;
  }
}

/** [0,1] agreement between observed counts and the expected ground truth. */
function countMatch(counts: Record<string, number>, expected: Record<string, number>): number {
  const keys = Object.keys(expected);
  if (keys.length === 0) return 1;
  let acc = 0;
  for (const k of keys) {
    const e = expected[k];
    const c = counts[k] ?? 0;
    acc += e > 0 ? Math.max(0, 1 - Math.abs(c - e) / e) : c === 0 ? 1 : 0;
  }
  return acc / keys.length;
}
