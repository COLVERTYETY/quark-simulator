// Throttled reduction (spec §7, Addendum B §B1). One workgroup of 256 lanes sums
// the per-particle rows written by the force kernel plus the photon pool into the
// readout buffer the stats page plots. Each lane accumulates a strided slice into
// a workgroup-shared partial, then a tree reduction collapses them; lane 0 writes
// the totals and drains the cumulative energy counters. Scales to tens of
// thousands of particles (the old version was a single serial lane).

@group(0) @binding(0) var<storage, read> particles : array<Particle>;
@group(0) @binding(1) var<storage, read_write> out : array<f32, 16>;
@group(0) @binding(2) var<uniform> uni : Uniforms;
@group(0) @binding(3) var<storage, read> stats : array<f32>;
@group(0) @binding(4) var<storage, read> photons : array<Particle>;
@group(0) @binding(5) var<storage, read_write> aux : Aux;

const WG : u32 = 256u;

struct Accum {
  ke : f32,
  px : f32,
  py : f32,
  pe : f32,
  fC : f32,
  fCol : f32,
  fP : f32,
  fY : f32,
  cluster : f32,
  internalE : f32,
  mcount : f32,
  pcount : f32,
  penergy : f32,
};

var<workgroup> part : array<Accum, 256>;

fn addAccum(a : Accum, b : Accum) -> Accum {
  var r : Accum;
  r.ke = a.ke + b.ke;
  r.px = a.px + b.px;
  r.py = a.py + b.py;
  r.pe = a.pe + b.pe;
  r.fC = a.fC + b.fC;
  r.fCol = a.fCol + b.fCol;
  r.fP = a.fP + b.fP;
  r.fY = a.fY + b.fY;
  r.cluster = a.cluster + b.cluster;
  r.internalE = a.internalE + b.internalE;
  r.mcount = a.mcount + b.mcount;
  r.pcount = a.pcount + b.pcount;
  r.penergy = a.penergy + b.penergy;
  return r;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>) {
  let t = lid.x;
  var a : Accum;
  a.ke = 0.0; a.px = 0.0; a.py = 0.0; a.pe = 0.0;
  a.fC = 0.0; a.fCol = 0.0; a.fP = 0.0; a.fY = 0.0;
  a.cluster = 0.0; a.internalE = 0.0; a.mcount = 0.0;
  a.pcount = 0.0; a.penergy = 0.0;

  // Strided slice of matter.
  for (var i : u32 = t; i < uni.N; i = i + WG) {
    let p = particles[i];
    if (p.kind != KIND_MATTER) { continue; }
    let v2 = dot(p.vel, p.vel);
    a.ke += 0.5 * p.mass * v2;
    a.px += p.mass * p.vel.x;
    a.py += p.mass * p.vel.y;
    a.internalE += p.excite * uni.energyGap;
    a.mcount += 1.0;
    let base = i * 8u;
    a.pe += stats[base + 0u];
    a.fC += stats[base + 1u];
    a.fCol += stats[base + 2u];
    a.fP += stats[base + 3u];
    a.fY += stats[base + 4u];
    a.cluster += stats[base + 5u];
  }

  // Strided slice of the photon pool.
  for (var i : u32 = t; i < uni.maxPhotons; i = i + WG) {
    let ph = photons[i];
    if (ph.kind == KIND_PHOTON) {
      a.pcount += 1.0;
      a.penergy += ph.energy;
    }
  }

  part[t] = a;
  workgroupBarrier();

  // Tree reduction over the 256 partials.
  for (var stride : u32 = WG / 2u; stride > 0u; stride = stride >> 1u) {
    if (t < stride) { part[t] = addAccum(part[t], part[t + stride]); }
    workgroupBarrier();
  }

  if (t == 0u) {
    let r = part[0];
    out[0] = r.ke;
    out[1] = r.px;
    out[2] = r.py;
    out[3] = r.mcount;
    out[4] = r.pe * 0.5; // ordered-pair double count
    out[5] = r.fC;
    out[6] = r.fCol;
    out[7] = r.fP;
    out[8] = r.fY;
    out[9] = r.cluster;
    out[10] = r.pcount;
    // Drain the cumulative counters (atomicExchange to 0) and emit the per-readback
    // delta; the host accumulates the true totals in f64 so these never overflow.
    out[11] = f32(atomicExchange(&aux.radiated, 0u)) / FX;
    out[12] = f32(atomicExchange(&aux.escapedKE, 0u)) / FX;
    out[13] = r.penergy;
    out[14] = r.internalE;
    out[15] = f32(atomicExchange(&aux.leaked, 0u)) / FX;
  }
}
