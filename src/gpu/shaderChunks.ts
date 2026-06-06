// Shared WGSL prepended to every shader module so the Particle and Uniforms
// structs (and a few helpers) are defined in exactly one place. Keeping a single
// source avoids silent layout drift between the compute and render kernels.

export const COMMON_WGSL = /* wgsl */ `
struct Particle {
  pos    : vec2<f32>,
  vel    : vec2<f32>,
  color  : vec2<f32>,
  charge : f32,
  mass   : f32,
  spin   : f32,
  excite : f32,
  energy : f32,
  kind   : f32,   // 0 empty, 1 matter, 2 photon
};

struct Uniforms {
  camPan         : vec2<f32>,
  camZoom        : f32,
  aspect         : f32,
  dt             : f32,
  kE             : f32,
  kColor         : f32,
  rColor         : f32,
  kYuk           : f32,
  r0             : f32,
  kPauli         : f32,
  rPauli         : f32,
  eps            : f32,
  damping        : f32,
  maxSpeed       : f32,
  particleScale  : f32,
  N              : u32,
  colorMode      : u32,
  yukawaOn       : u32,
  flags          : u32,
  time           : f32,
  boxHalfX       : f32,
  boxHalfY       : f32,
  cSim           : f32,
  rCapture       : f32,
  emitProb       : f32,
  energyGap      : f32,
  maxExcite      : u32,
  maxPhotons     : u32,
  hostRangeR     : u32,
  matterBoundary : u32,
  photonBoundary : u32,
  restitution    : f32,
  gridRes        : u32,
  speedBins      : u32,
  frameSeed      : u32,
  spinSelection  : u32,
  gridDim        : u32,   // finest-level cells per axis (power of two, <= GRID_MAX_DIM)
  cellSize       : f32,   // world size of one finest cell
  gridOrigin     : f32,   // min corner of the square accel domain (both axes)
  numLevels      : u32,   // pyramid levels: gridDim -> ... -> 1
  theta          : f32,   // Barnes-Hut opening angle (smaller = more accurate)
  accel          : u32,   // 0 = brute force O(N^2), 1 = grid + tree
  _padB          : f32,
  _padC          : f32,
  _padD          : f32,
};

const PI : f32 = 3.14159265359;
const KIND_EMPTY  : f32 = 0.0;
const KIND_MATTER : f32 = 1.0;
const KIND_PHOTON : f32 = 2.0;

// Matter capacity; MUST equal MAX_PARTICLES in constants.ts (aux array sizing).
const MAXP : u32 = 32768u;
// Fixed-point scale for atomic<u32> energy accumulators (no f32 atomics in WGSL).
const FX : f32 = 1024.0;

// Per-matter absorption accumulators + global energy counters, all atomic<u32>.
// radiated/escapedKE/leaked hold per-readback deltas: the reduction drains them
// (atomicExchange to 0) and the host accumulates the true cumulative totals, so
// these counters never overflow no matter how long the sim runs.
struct Aux {
  emitCursor   : atomic<u32>,           // ring cursor for kernel-emitted photons
  radiated     : atomic<u32>,           // escaped photon energy since last reduce (x FX)
  escapedKE    : atomic<u32>,           // escaped matter KE since last reduce (x FX)
  leaked       : atomic<u32>,           // energy dropped by the excite cap + overwritten photons since last reduce (x FX)
  absorbExcite : array<atomic<u32>, MAXP>,  // pending excite gains per matter slot
};

// Boundary rule codes (match BOUNDARY_CODE in constants.ts).
const BC_REFLECT  : u32 = 0u;
const BC_THERMAL  : u32 = 1u;
const BC_ESCAPE   : u32 = 2u;
const BC_PERIODIC : u32 = 3u;

// World position -> clip space using the simple 2D ortho camera in Uniforms.
fn worldToClip(world : vec2<f32>, u : Uniforms) -> vec2<f32> {
  let p = (world - u.camPan) * u.camZoom;
  return vec2<f32>(p.x / u.aspect, p.y);
}

fn hsv2rgb(h : f32, s : f32, v : f32) -> vec3<f32> {
  let k = vec3<f32>(5.0, 3.0, 1.0);
  let p = abs(fract(vec3<f32>(h) + k / 6.0) * 6.0 - 3.0);
  return v * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

// Photon energy -> approximate spectral color (low = red, high = violet).
fn energyToRgb(energy : f32, gap : f32, maxLevel : f32) -> vec3<f32> {
  let refE = max(gap * maxLevel, 0.001);
  let t = clamp(energy / refE, 0.0, 1.0);
  return hsv2rgb(0.72 * t, 0.9, 1.0);
}

// ---- Shared matter coloring (used by particle.wgsl AND metaballs.wgsl) -------
// Kept here so the dots and the metaball blobs always agree with the selected
// color mode and the legend. labelColor maps a classifier (typeId | stable<<8)
// id; the case colors mirror state/labels.ts. colorFor handles modes 0..5 and
// takes Uniforms explicitly (module-scope bindings can't be read from a chunk).
fn labelColor(packed : u32) -> vec3<f32> {
  let t = packed & 0xFFu;
  let stable = (packed >> 8u) & 0x1u;
  var c = vec3<f32>(0.55, 0.57, 0.62); // unknown
  switch (t) {
    case 1u:  { c = vec3<f32>(0.95, 0.6, 0.3); }   // free quark
    case 2u:  { c = vec3<f32>(0.95, 0.35, 0.35); } // proton
    case 3u:  { c = vec3<f32>(0.45, 0.6, 0.95); }  // neutron
    case 4u:  { c = vec3<f32>(0.8, 0.5, 0.95); }   // meson
    case 5u:  { c = vec3<f32>(0.4, 0.85, 0.95); }  // electron
    case 6u:  { c = vec3<f32>(0.5, 0.9, 0.55); }   // atom
    case 7u:  { c = vec3<f32>(0.95, 0.85, 0.4); }  // baryon/cluster
    case 8u:  { c = vec3<f32>(0.95, 0.45, 0.85); } // nucleus
    case 9u:  { c = vec3<f32>(0.35, 0.78, 0.72); } // antiproton
    case 10u: { c = vec3<f32>(0.97, 0.72, 0.4); }  // positron
    case 11u: { c = vec3<f32>(0.66, 0.55, 0.97); } // deuteron
    case 12u: { c = vec3<f32>(0.97, 0.8, 0.5); }   // alpha
    case 13u: { c = vec3<f32>(0.55, 0.95, 0.85); } // ion
    default:  { c = vec3<f32>(0.55, 0.57, 0.62); }
  }
  if (stable == 0u) { c = c * 0.45; }
  return c;
}

fn colorFor(p : Particle, u : Uniforms) -> vec3<f32> {
  let grey = vec3<f32>(0.55, 0.57, 0.62);
  switch (u.colorMode) {
    // colorCharge: hue = atan2(color.y, color.x); grey if colorless.
    case 0u: {
      let mag = length(p.color);
      if (mag < 0.05) { return grey; }
      let h = (atan2(p.color.y, p.color.x) / (2.0 * PI)) + 0.5;
      return hsv2rgb(h, 0.85, 1.0);
    }
    // electricCharge: red = +, blue = -, grey = 0.
    case 1u: {
      if (p.charge > 0.01) { return vec3<f32>(0.95, 0.35, 0.35); }
      if (p.charge < -0.01) { return vec3<f32>(0.35, 0.55, 0.95); }
      return grey;
    }
    // spin: up vs down two-tone.
    case 2u: {
      if (p.spin >= 0.0) { return vec3<f32>(0.95, 0.78, 0.30); }
      return vec3<f32>(0.45, 0.80, 0.95);
    }
    // speed / KE: heatmap of 0.5 m v^2 (the "temperature" view).
    case 3u: {
      let ke = 0.5 * p.mass * dot(p.vel, p.vel);
      let t = clamp(ke / 80.0, 0.0, 1.0);
      return hsv2rgb((1.0 - t) * 0.66, 0.9, 0.6 + 0.4 * t);
    }
    // mass: size + shade.
    case 4u: {
      let s = clamp(p.mass, 0.0, 1.2) / 1.2;
      return mix(vec3<f32>(0.3, 0.3, 0.35), vec3<f32>(0.95, 0.9, 0.8), s);
    }
    // excitation: ground state grey, then cool -> hot as the level rises.
    case 5u: {
      if (p.excite < 0.5) { return grey; }
      let mx = max(f32(u.maxExcite), 1.0);
      let t = clamp(p.excite / mx, 0.0, 1.0);
      return hsv2rgb((1.0 - t) * 0.66, 0.9, 0.6 + 0.4 * t);
    }
    // label (mode 6) is resolved by the caller via labelColor(labels[i]).
    default: {
      return grey;
    }
  }
}

// ---- Spatial grid / Barnes-Hut tree helpers --------------------------------
// The accel domain is a square of side gridDim*cellSize with min corner
// (gridOrigin, gridOrigin). The finest level (level 0) is gridDim x gridDim
// cells; each coarser level halves the resolution up to a single root node.
// treeNodes packs one vec4 per node: (Q = sum charge, Px, Py = dipole about the
// cell's geometric center, count = particle count).

fn gridCellCoord(pos : vec2<f32>, u : Uniforms) -> vec2<u32> {
  let m = f32(u.gridDim) - 1.0;
  let gx = clamp(floor((pos.x - u.gridOrigin) / u.cellSize), 0.0, m);
  let gy = clamp(floor((pos.y - u.gridOrigin) / u.cellSize), 0.0, m);
  return vec2<u32>(u32(gx), u32(gy));
}

fn gridCellIndex(pos : vec2<f32>, u : Uniforms) -> u32 {
  let c = gridCellCoord(pos, u);
  return c.y * u.gridDim + c.x;
}

// First node-array index of pyramid level "level" (level 0 = finest).
fn levelOffset(u : Uniforms, level : u32) -> u32 {
  var off = 0u;
  var d = u.gridDim;
  for (var l = 0u; l < level; l = l + 1u) { off = off + d * d; d = d >> 1u; }
  return off;
}

// World-space center of the cell (ix,iy) at the given level.
fn nodeCenter(u : Uniforms, level : u32, ix : u32, iy : u32) -> vec2<f32> {
  let size = u.cellSize * f32(1u << level);
  return vec2<f32>(
    u.gridOrigin + (f32(ix) + 0.5) * size,
    u.gridOrigin + (f32(iy) + 0.5) * size,
  );
}

// Small integer hash -> [0,1) for cheap per-invocation randomness.
fn hash_u32(x_in : u32) -> u32 {
  var x = x_in;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
fn rng01(a : u32, b : u32) -> f32 {
  return f32(hash_u32(a * 2654435761u + b * 40503u + 0x9e3779b9u)) / 4294967296.0;
}
`;
