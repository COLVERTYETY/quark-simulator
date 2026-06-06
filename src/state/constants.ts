// Shared constants: color-charge basis (spec §3) and default force params (spec §4).

export type Vec2 = readonly [number, number];

// SU(3) root-plane color basis. Three colors are unit vectors 120 deg apart;
// anticolors are their negatives. Colorless particles use (0, 0).
const COS210 = Math.cos((210 * Math.PI) / 180); // -0.8660254
const SIN210 = Math.sin((210 * Math.PI) / 180); // -0.5
const COS330 = Math.cos((330 * Math.PI) / 180); //  0.8660254
const SIN330 = Math.sin((330 * Math.PI) / 180); // -0.5

export const COLORS = {
  R: [0, 1] as Vec2,
  G: [COS210, SIN210] as Vec2,
  B: [COS330, SIN330] as Vec2,
  Rbar: [0, -1] as Vec2,
  Gbar: [-COS210, -SIN210] as Vec2,
  Bbar: [-COS330, -SIN330] as Vec2,
  none: [0, 0] as Vec2,
} as const;

export type ColorName = keyof typeof COLORS;
export const COLOR_NAMES: ColorName[] = [
  "R",
  "G",
  "B",
  "Rbar",
  "Gbar",
  "Bbar",
  "none",
];

// World box (sim coordinates). The soup is seeded inside [-BOX/2, BOX/2]^2.
export const BOX_SIZE = 100;

// Particle capacity allocated up front so the add-particle tool has room (spec §7).
// MUST equal the `MAXP` const in shaderChunks.ts (aux atomics array sizing).
export const MAX_PARTICLES = 32768;

// ---- Acceleration structure (uniform grid + Barnes-Hut treecode) -----------
// The finest grid level is at most GRID_MAX_DIM x GRID_MAX_DIM cells, sized so a
// single-workgroup exclusive prefix scan covers it (GRID_MAX_DIM^2 <= 4096).
// Buffers are allocated for this maximum; the live gridDim shrinks with the box.
export const GRID_MAX_DIM = 64;
export const GRID_MAX_CELLS = GRID_MAX_DIM * GRID_MAX_DIM; // 4096

// Total multipole nodes across the full pyramid (gridDim, gridDim/2, ... 1) at
// the maximum resolution: sum_{l} (GRID_MAX_DIM >> l)^2.
export const TREE_MAX_NODES = (() => {
  let total = 0;
  for (let d = GRID_MAX_DIM; d >= 1; d >>= 1) total += d * d;
  return total; // 5461 for GRID_MAX_DIM = 64
})();

// Photon pool (Addendum A §4.6). Photons live in their own persistent buffer,
// split into a host-injector ring [0, R) and a kernel-emission range [R, MAX).
export const MAX_PHOTONS = 2048;
export const PHOTON_HOST_RANGE = 768; // R

// Particle class kind, stored in the formerly-_pad slot of the state vector.
export const KIND = { empty: 0, matter: 1, photon: 2 } as const;

// Boundary rules (Addendum B §B2). Numeric codes are written into the uniform.
export const BOUNDARY_RULES = [
  "reflect", // elastic
  "reflectThermal", // inelastic, scales by restitution
  "escape", // crosses + removed; energy leaves system
  "periodic", // wrap
] as const;
export type BoundaryRule = (typeof BOUNDARY_RULES)[number];
export const BOUNDARY_CODE: Record<BoundaryRule, number> = {
  reflect: 0,
  reflectThermal: 1,
  escape: 2,
  periodic: 3,
};

// Color modes for the channel selector (spec §5.3). Order matters: index is the
// value written into the `colorMode` uniform.
export const COLOR_MODES = [
  "colorCharge",
  "electricCharge",
  "spin",
  "speedKE",
  "mass",
  "excitation",
  "label", // classifier output (shipped); colors by detected identity
] as const;
export type ColorMode = (typeof COLOR_MODES)[number];

// Overlay layers (spec §6). Bit positions packed into the `flags` uniform.
export const OVERLAY_FLAGS = {
  particles: 1 << 0,
  colorField: 1 << 1,
  chargeField: 1 << 2,
  velocity: 1 << 3,
  binding: 1 << 4, // stub, disabled
  labels: 1 << 5, // classifier identity tags (active)
  metaballs: 1 << 6,
  photons: 1 << 7,
} as const;

// Default force parameters (spec §4.2: kColor >> kE). All exposed as live sliders.
export const DEFAULT_FORCES = {
  baseDt: 0.012,
  simSpeed: 1.0,
  kE: 1.0,
  kColor: 120.0, // ~100x kE per the critical tuning constraint
  rColor: 7.0,
  kYuk: 18.0,
  yukawaOn: false, // try residual color alone first (spec §4.1c)
  r0: 3.0,
  kPauli: 6.0,
  rPauli: 1.6,
  eps: 1.0, // softening ~ sim Bohr radius a0
  damping: 0.0, // global damping removed (Addendum B §B3); kept as debug-only, default off
  maxSpeed: 45.0, // crude c_sim clamp for matter
  particleScale: 1.2,
} as const;

// Photon emission / absorption + boundary defaults (Addendum A foundation, B §B2).
export const DEFAULT_PHOTONS = {
  cSim: 70.0, // photon speed (world units / sim-second)
  rCapture: 0.4, // absorption reach ADDED to a particle's drawn radius (contact)
  emitProb: 2.5, // per-second probability an excited level drops (scaled by dt)
  energyGap: 1.0, // energy emitted per excite level
  maxExcite: 4, // hard cap on excite level
  matterBoundary: "reflectThermal" as BoundaryRule,
  photonBoundary: "escape" as BoundaryRule,
  restitution: 0.85, // edge-dissipation strength for thermal walls
};

// Statistics page config (Addendum B §B1).
export const STATS = {
  speedBins: 32,
  gridRes: 16, // gridRes x gridRes spatial occupancy grid
  historyLen: 240, // ring-buffer samples kept per metric
  sampleHz: 8,
};

// Default soup composition (spec §7 init params + Addendum A §A1.3).
export const DEFAULT_INIT = {
  n: 300,
  upRatio: 0.36,
  downRatio: 0.36,
  electronRatio: 0.28,
  temperature: 4.0, // initial velocity spread
  boxSize: BOX_SIZE,
  seed: 1337,
  preExcitedFraction: 0.4, // §A1.3 share of massive particles seeded excited
  maxExciteSeed: 3, // §A1.3 highest starting excite level
  exciteSeedBias: "uniform" as "uniform" | "mild" | "dramatic",
};

// Particle masses (constituent scale; tuned for sim stability, not literal).
export const MASSES = {
  quark: 1.0,
  electron: 0.2,
};

/**
 * Tangential speed for a circular orbit under the softened Coulomb law used in
 * forces.wgsl (F = kE * |q1 q2| / (r^2 + eps^2)); the centripetal balance
 * m v^2 / r = F gives the closed form below. `qq` is the magnitude of the
 * charge product (default 1 for a unit +1/-1 pair; ~2 for a He nucleus + e).
 * Shared by the Hydrogen/Helium scenarios and add-particle presets so electrons
 * are seeded onto bound orbits for whatever kE/eps is active.
 */
export function circularOrbitV(
  kE: number,
  r: number,
  eps: number,
  m: number,
  qq = 1,
): number {
  const f = (kE * Math.abs(qq)) / (r * r + eps * eps);
  return Math.sqrt(Math.max((f * r) / Math.max(m, 1e-4), 0));
}
