// Per-frame clear of the per-matter absorption accumulators (Addendum A
// foundation). Runs before the photon pass so each frame starts fresh. The
// header counters (emitCursor, radiated, escapedKE, leaked) are NOT touched
// here: emitCursor is a free-running ring cursor, and the energy counters are
// drained (atomicExchange) by the reduction at its own cadence.

@group(0) @binding(0) var<storage, read_write> aux : Aux;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= MAXP) { return; }
  atomicStore(&aux.absorbExcite[i], 0u);
}
