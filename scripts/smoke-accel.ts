// Headless smoke test for the Barnes-Hut + grid acceleration path.
//   node --import tsx --import ./scripts/register-wgsl.mjs scripts/smoke-accel.ts
//
// 1) Seeds one soup, evaluates the force/PE readout under the exact brute-force
//    solver and the Barnes-Hut solver, and reports the relative error (the tree
//    is monopole+dipole with opening angle theta, so a few % is expected).
// 2) Runs many steps at a large N with accel on to confirm the pipeline is
//    stable (no GPU validation errors, finite energy).

import { create, globals } from "webgpu";

import { createBuffers } from "../src/gpu/buffers";
import { createPipelines } from "../src/gpu/pipelines";
import { Params } from "../src/state/uniforms";
import { Simulation, type Readout } from "../src/sim/Simulation";
import { seedSoup } from "../src/sim/init";
import { DEFAULT_INIT } from "../src/state/constants";
import type { Particle } from "../src/state/particle";

Object.assign(globalThis, globals as Record<string, unknown>);

async function main(): Promise<void> {
  const gpu = create([]);
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter (Dawn).");
  const device = await adapter.requestDevice();
  device.addEventListener?.("uncapturederror", (e: unknown) => {
    const err = (e as { error?: { message?: string } }).error;
    console.error("[gpu] uncaptured error:", err?.message ?? e);
    process.exitCode = 1;
  });

  const params = new Params();
  const buffers = createBuffers(device);
  const pipelines = createPipelines(device, "bgra8unorm", buffers);
  const sim = new Simulation(device, buffers, pipelines, params);

  const oneStepReadout = async (
    soup: Particle[],
    accel: boolean,
  ): Promise<Readout> => {
    sim.seed(soup);
    params.accel = accel;
    params.spinSelection = false;
    params.emitProb = 0; // no photon emission, keep the comparison about forces
    sim.writeUniforms();
    const enc = device.createCommandEncoder();
    sim.step(enc);
    sim.encodeReduction(enc);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await sim.pollReadout();
    return { ...sim.lastReadout };
  };

  // ---- Part 1: brute vs tree on an identical configuration -----------------
  const init = { ...DEFAULT_INIT, n: 2000, seed: 12345 };
  const soup = seedSoup(init, params.boxHalfX, params.boxHalfY);
  const brute = await oneStepReadout(soup, false);
  const tree = await oneStepReadout(soup, true);

  const rel = (a: number, b: number) =>
    Math.abs(a - b) / Math.max(1e-6, Math.abs(a));
  console.log(`N = ${init.n}, gridDim = ${params.gridDim}, cellSize = ${params.cellSize.toFixed(2)}, levels = ${params.numLevels}`);
  console.log("                 brute        tree        rel.err");
  const row = (name: string, a: number, b: number) =>
    console.log(`  ${name.padEnd(12)} ${a.toFixed(3).padStart(11)} ${b.toFixed(3).padStart(11)}   ${(rel(a, b) * 100).toFixed(2)}%`);
  row("PE", brute.pe, tree.pe);
  row("KE", brute.ke, tree.ke);
  row("fCoulomb", brute.fCoulomb, tree.fCoulomb);
  row("fColor", brute.fColor, tree.fColor);
  row("fPauli", brute.fPauli, tree.fPauli);
  row("|p|", Math.hypot(brute.momentumX, brute.momentumY), Math.hypot(tree.momentumX, tree.momentumY));

  // ---- Part 2: multi-step stability at large N -----------------------------
  const bigInit = { ...DEFAULT_INIT, n: 8000, seed: 7 };
  sim.seed(seedSoup(bigInit, params.boxHalfX, params.boxHalfY));
  params.accel = true;
  params.emitProb = 0;
  const STEPS = 300;
  const t0 = Date.now();
  for (let i = 0; i < STEPS; i++) {
    sim.writeUniforms();
    const enc = device.createCommandEncoder();
    sim.step(enc);
    if (i === STEPS - 1) sim.encodeReduction(enc);
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  await sim.pollReadout();
  const dtMs = (Date.now() - t0) / STEPS;
  const r = sim.lastReadout;
  const total = r.ke + r.pe + r.radiated + r.escapedKE + r.internalEnergy + r.leaked;
  console.log(`\nstability @ N=${bigInit.n}: ${STEPS} steps, ${dtMs.toFixed(2)} ms/step (encode)`);
  console.log(`  KE=${r.ke.toFixed(1)} PE=${r.pe.toFixed(1)} total=${total.toFixed(1)} finite=${Number.isFinite(total)}`);

  process.exit(process.exitCode ?? 0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
