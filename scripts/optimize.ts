// Headless parameter calibration (run: `npm run optimize`).
//
// Brings up a real WebGPU device via Dawn (the `webgpu` node package, no
// canvas), then runs the benchmark suite under large seeded jitter to find a
// robust parameter set. Two stages:
//   A) optimize the physics knobs (PARAM_SPECS), seed-averaged across scenarios;
//   B) freeze physics and calibrate the 4 classifier thresholds against each
//      scenario's known identity.
// The winner is written to public/tuned-params.json, which the UI can load.

import { mkdirSync, writeFileSync } from "node:fs";
import { create, globals } from "webgpu";

import { createBuffers } from "../src/gpu/buffers";
import { createPipelines } from "../src/gpu/pipelines";
import { Params } from "../src/state/uniforms";
import { Simulation } from "../src/sim/Simulation";
import { BenchmarkRunner } from "../src/sim/BenchmarkRunner";
import { optimize, calibrateClassifier } from "../src/sim/optimizer";
import { readParamSet } from "../src/sim/tuning";
import { DEFAULT_CLASSIFIER } from "../src/sim/Classifier";

// dawn.node provides the GPU* globals (GPUBufferUsage, GPUMapMode, ...).
Object.assign(globalThis, globals as Record<string, unknown>);

function numArg(name: string, def: number): number {
  const i = process.argv.indexOf(`--${name}`);
  if (i >= 0 && process.argv[i + 1]) {
    const v = Number(process.argv[i + 1]);
    if (Number.isFinite(v)) return v;
  }
  return def;
}

async function main(): Promise<void> {
  const budget = numArg("budget", 20);
  const seeds = numArg("seeds", 5);
  const searchSeeds = numArg("search-seeds", 3);
  const jitterScale = numArg("jitter", 1.0);

  console.log(
    `[optimize] budget=${budget} seeds=${seeds} searchSeeds=${searchSeeds} jitter=${jitterScale}`,
  );

  const gpu = create([]);
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter (Dawn). Cannot run headless.");
  const device = await adapter.requestDevice();
  device.addEventListener?.("uncapturederror", (e: unknown) => {
    const err = (e as { error?: { message?: string } }).error;
    console.error("[gpu] uncaptured error:", err?.message ?? e);
  });

  const params = new Params();
  const buffers = createBuffers(device);
  const pipelines = createPipelines(device, "bgra8unorm", buffers);
  const sim = new Simulation(device, buffers, pipelines, params);
  const runner = new BenchmarkRunner(device, sim, params);

  // ---- Stage A: physics ----------------------------------------------------
  console.log("[stage A] optimizing physics params...");
  const startSet = readParamSet(params);
  const phys = await optimize(runner, {
    budget,
    startSet,
    seeds,
    searchSeeds,
    jitterScale,
    onProgress: (p) =>
      process.stdout.write(
        `\r  ${p.phase} ${p.step}/${p.total}  best ${p.bestScore.toFixed(3)}   `,
      ),
  });
  console.log(`\n[stage A] best physics mean score ${phys.score.toFixed(3)}`);

  // ---- Stage B: classifier thresholds (physics frozen) ---------------------
  console.log("[stage B] calibrating classifier thresholds...");
  const clf = await calibrateClassifier(runner, phys.best, {
    start: DEFAULT_CLASSIFIER,
    seeds,
    jitterScale,
    onProgress: (step, total, best) =>
      process.stdout.write(`\r  ${step}/${total}  labeling ${best.toFixed(3)}   `),
  });
  console.log(`\n[stage B] best labeling accuracy ${clf.score.toFixed(3)}`);

  // ---- Per-scenario summary ------------------------------------------------
  console.log("\nPer-scenario (winner):");
  for (const r of phys.aggregate.perScenario) {
    const tag = r.pass ? "PASS" : "FAIL";
    console.log(
      `  ${tag}  ${r.name.padEnd(22)} ${r.score.toFixed(2)} +/- ${r.scoreStd.toFixed(2)}  (pass ${Math.round(r.passRate * r.runs)}/${r.runs})`,
    );
  }

  // ---- Write artifact ------------------------------------------------------
  const out = {
    params: phys.best,
    classifier: clf.best,
    scores: { physics: phys.score, labeling: clf.score },
    config: { budget, seeds, searchSeeds, jitterScale },
    createdAt: new Date().toISOString(),
  };
  mkdirSync("public", { recursive: true });
  writeFileSync("public/tuned-params.json", JSON.stringify(out, null, 2));
  console.log("\n[optimize] wrote public/tuned-params.json");

  // Dawn segfaults during its own teardown at natural exit; force a clean exit
  // now that the artifact is on disk.
  process.exit(0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
