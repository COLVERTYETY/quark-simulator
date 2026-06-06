// Cross-scenario parameter optimizer. Searches one ParamSet that maximizes the
// mean score across ALL benchmark scenarios (BenchmarkRunner.runAll). Strategy:
// random search seeded from the current params, then coordinate descent that
// nudges each parameter up/down with a shrinking step. Heuristic, not global.

import {
  CLASSIFIER_SPECS,
  PARAM_SPECS,
  clampClassifier,
  clampSet,
  cloneClassifier,
  cloneSet,
  randomSet,
  type ClassifierKey,
  type ParamKey,
  type ParamSet,
} from "./tuning";
import type { ClassifierConfig } from "./Classifier";
import type { AggregateResult, BenchmarkRunner, RunOpts } from "./BenchmarkRunner";

export interface OptimizeProgress {
  phase: "random" | "descent";
  step: number;
  total: number;
  bestScore: number;
  lastScore: number;
}

export interface OptimizeOpts {
  budget: number; // random candidates to try
  startSet: ParamSet; // seed (usually current params)
  seeds?: number; // seeds used to score the final winner (default 5)
  searchSeeds?: number; // seeds used during search, for speed (default 3)
  jitterScale?: number; // global jitter multiplier (default 1)
  onProgress?: (p: OptimizeProgress) => void;
  cancel?: () => boolean;
}

export interface OptimizeResult {
  best: ParamSet;
  score: number;
  aggregate: AggregateResult;
}

const DESCENT_PASSES = 3;

export async function optimize(
  runner: BenchmarkRunner,
  opts: OptimizeOpts,
): Promise<OptimizeResult> {
  const jitterScale = opts.jitterScale ?? 1;
  const searchSeeds = opts.searchSeeds ?? 3;
  const finalSeeds = opts.seeds ?? 5;
  const runOpts: RunOpts = { cancel: opts.cancel, seeds: searchSeeds, jitterScale };
  const totalDescent = DESCENT_PASSES * PARAM_SPECS.length * 2;
  const total = opts.budget + 1 + totalDescent;
  let step = 0;

  const report = (phase: OptimizeProgress["phase"], best: number, last: number) => {
    step++;
    opts.onProgress?.({ phase, step, total, bestScore: best, lastScore: last });
  };

  // Baseline: the current params.
  let best = clampSet(cloneSet(opts.startSet));
  let bestAgg = await runner.runAll(best, runOpts);
  let bestScore = bestAgg.total;
  report("random", bestScore, bestScore);

  // Phase 1: random search.
  for (let i = 0; i < opts.budget; i++) {
    if (opts.cancel?.()) return { best, score: bestScore, aggregate: bestAgg };
    const cand = randomSet();
    const agg = await runner.runAll(cand, runOpts);
    if (agg.total > bestScore) {
      best = cand;
      bestScore = agg.total;
      bestAgg = agg;
    }
    report("random", bestScore, agg.total);
  }

  // Phase 2: coordinate descent with a shrinking step.
  for (let pass = 0; pass < DESCENT_PASSES; pass++) {
    const scale = 0.25 / (pass + 1); // 0.25, 0.125, 0.083 of each range
    for (const spec of PARAM_SPECS) {
      const delta = (spec.max - spec.min) * (spec.stepFrac ?? scale);
      for (const dir of [1, -1] as const) {
        if (opts.cancel?.()) return { best, score: bestScore, aggregate: bestAgg };
        const cand = cloneSet(best);
        cand[spec.key as ParamKey] += dir * delta;
        clampSet(cand);
        const agg = await runner.runAll(cand, runOpts);
        if (agg.total > bestScore) {
          best = cand;
          bestScore = agg.total;
          bestAgg = agg;
        }
        report("descent", bestScore, agg.total);
      }
    }
  }

  // Re-score the winner at the full seed count for a less noisy final number.
  if (!opts.cancel?.()) {
    bestAgg = await runner.runAll(best, { cancel: opts.cancel, seeds: finalSeeds, jitterScale });
    bestScore = bestAgg.total;
  }

  return { best, score: bestScore, aggregate: bestAgg };
}

export interface ClassifierOptimizeOpts {
  start: ClassifierConfig; // seed (usually DEFAULT_CLASSIFIER)
  seeds?: number; // default 5
  jitterScale?: number; // default 1
  onProgress?: (step: number, total: number, best: number) => void;
  cancel?: () => boolean;
}

export interface ClassifierOptimizeResult {
  best: ClassifierConfig;
  score: number; // labeling accuracy [0,1]
}

const CLASSIFIER_PASSES = 4;

/**
 * Stage B: with the physics params frozen, coordinate-descend the 4 classifier
 * thresholds to maximize labeling accuracy across the labelable scenarios.
 */
export async function calibrateClassifier(
  runner: BenchmarkRunner,
  frozenSet: ParamSet,
  opts: ClassifierOptimizeOpts,
): Promise<ClassifierOptimizeResult> {
  const jitterScale = opts.jitterScale ?? 1;
  const n = Math.max(1, Math.floor(opts.seeds ?? 5));
  const seeds = Array.from({ length: n }, (_, i) => i);
  const runOpts: RunOpts = { cancel: opts.cancel, seeds: n, jitterScale };

  const score = async (cfg: ClassifierConfig): Promise<number> => {
    runner.setClassifierConfig(cfg);
    return runner.scoreLabeling(frozenSet, seeds, jitterScale, runOpts);
  };

  let best = clampClassifier(cloneClassifier(opts.start));
  let bestScore = await score(best);
  const total = CLASSIFIER_PASSES * CLASSIFIER_SPECS.length * 2 + 1;
  let step = 0;
  opts.onProgress?.(++step, total, bestScore);

  for (let pass = 0; pass < CLASSIFIER_PASSES; pass++) {
    const scale = 0.3 / (pass + 1);
    for (const spec of CLASSIFIER_SPECS) {
      const delta = (spec.max - spec.min) * (spec.stepFrac ?? scale);
      for (const dir of [1, -1] as const) {
        if (opts.cancel?.()) {
          runner.setClassifierConfig(best);
          return { best, score: bestScore };
        }
        const cand = cloneClassifier(best);
        cand[spec.key as ClassifierKey] += dir * delta;
        clampClassifier(cand);
        const s = await score(cand);
        if (s > bestScore) {
          best = cand;
          bestScore = s;
        }
        opts.onProgress?.(++step, total, bestScore);
      }
    }
  }

  runner.setClassifierConfig(best);
  return { best, score: bestScore };
}
