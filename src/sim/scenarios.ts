// Benchmark scenarios: small, deterministic setups with a known expected outcome
// and a [0,1] score. They are run headless by BenchmarkRunner under a candidate
// parameter set; the optimizer maximizes the mean score across all of them to
// deduce one good global parameter set. Scenarios are also loadable live.

import {
  COLORS,
  KIND,
  MASSES,
  circularOrbitV,
  type BoundaryRule,
  type Vec2,
} from "../state/constants";
import { F, PARTICLE_FLOATS, makePhoton, type Particle } from "../state/particle";
import type { Readout } from "./Simulation";
import type { ClusterLabel } from "./Classifier";
import type { PhotonSource } from "./PhotonInjector";

export interface Probe {
  readout: Readout;
  counts: Record<string, number>;
  clusters: ClusterLabel[];
  particles: Float32Array; // full packed matter buffer
  n: number;
  elapsed: number;
}

export interface Metric {
  label: string;
  value: number;
  target: string;
}

export interface ScenarioEval {
  score: number; // [0,1]
  pass: boolean;
  metrics: Metric[];
}

export interface ScenarioSetup {
  particles: Particle[];
  photons?: Particle[];
  injector?: PhotonSource[];
}

export interface ScenarioEnv {
  cSim: number;
  halfX: number;
  halfY: number;
  // Active force params, so setups can seed physically-consistent states
  // (e.g. a circular orbit for the Hydrogen scenario under the current kE).
  kE: number;
  eps: number;
  mElectron: number;
}

export interface Scenario {
  id: string;
  name: string;
  description: string;
  expectation: string;
  durationSec: number;
  yukawa?: boolean;
  matterBoundary?: BoundaryRule;
  photonBoundary?: BoundaryRule;
  /** Per-seed initial-condition jitter amplitudes (scaled by a global factor). */
  jitter?: { pos: number; vel: number };
  /** Known ground-truth classifier counts, used by the labeling calibration. */
  expected?: Record<string, number>;
  setup(env: ScenarioEnv): ScenarioSetup;
  /**
   * `series` (when provided by the headless runner) holds intermediate probes
   * start..end so a scenario can score sustained behavior, not just the final
   * frame. Live/UI evaluation passes only end+start.
   */
  evaluate(end: Probe, start: Probe, series?: Probe[]): ScenarioEval;
}

/** Perturb matter positions/velocities in place (seeded per benchmark run). */
export function applyJitter(
  ps: Particle[],
  rng: () => number,
  posAmp: number,
  velAmp: number,
): void {
  for (const p of ps) {
    p.pos[0] += (rng() * 2 - 1) * posAmp;
    p.pos[1] += (rng() * 2 - 1) * posAmp;
    p.vel[0] += (rng() * 2 - 1) * velAmp;
    p.vel[1] += (rng() * 2 - 1) * velAmp;
  }
}

// ---- Scoring helpers -------------------------------------------------------
const clamp01 = (x: number) => Math.max(0, Math.min(1, x));

/** 1 when v<=good, 0 when v>=bad, linear between (good<bad). */
function scoreBelow(v: number, good: number, bad: number): number {
  if (!isFinite(v)) return 0;
  if (v <= good) return 1;
  if (v >= bad) return 0;
  return (bad - v) / (bad - good);
}
/** 1 when v>=good, 0 when v<=bad, linear between (bad<good). */
function scoreAbove(v: number, good: number, bad: number): number {
  if (!isFinite(v)) return 0;
  if (v >= good) return 1;
  if (v <= bad) return 0;
  return (v - bad) / (good - bad);
}
/** 1 inside [lo,hi], tapering linearly over a margin of (hi-lo) outside. */
function band(v: number, lo: number, hi: number): number {
  if (!isFinite(v)) return 0;
  if (v >= lo && v <= hi) return 1;
  const m = hi - lo || 1;
  return v < lo ? clamp01(1 - (lo - v) / m) : clamp01(1 - (v - hi) / m);
}

// ---- Particle/probe helpers ------------------------------------------------
interface Pt {
  x: number;
  y: number;
  m: number;
}

function activePoints(p: Probe): Pt[] {
  const out: Pt[] = [];
  for (let i = 0; i < p.n; i++) {
    const o = i * PARTICLE_FLOATS;
    if (p.particles[o + F.Kind] !== KIND.matter) continue;
    out.push({ x: p.particles[o + F.PosX], y: p.particles[o + F.PosY], m: p.particles[o + F.Mass] });
  }
  return out;
}
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

function pairDistance(p: Probe): number {
  const pts = activePoints(p);
  if (pts.length < 2) return Infinity;
  return dist(pts[0], pts[1]);
}

/** Max distance of any quark (mass>0.5) from the quark centroid. */
function clusterSpread(p: Probe): number {
  const q = activePoints(p).filter((pt) => pt.m > 0.5);
  if (q.length === 0) return Infinity;
  let cx = 0;
  let cy = 0;
  for (const pt of q) {
    cx += pt.x;
    cy += pt.y;
  }
  cx /= q.length;
  cy /= q.length;
  let mx = 0;
  for (const pt of q) mx = Math.max(mx, Math.hypot(pt.x - cx, pt.y - cy));
  return mx;
}

/** Distance from the (single) electron to the quark centroid. */
function electronToBaryon(p: Probe): number {
  const pts = activePoints(p);
  const q = pts.filter((pt) => pt.m > 0.5);
  const e = pts.find((pt) => pt.m <= 0.5);
  if (!e || q.length === 0) return Infinity;
  let cx = 0;
  let cy = 0;
  for (const pt of q) {
    cx += pt.x;
    cy += pt.y;
  }
  return Math.hypot(e.x - cx / q.length, e.y - cy / q.length);
}

const momentumMag = (r: Readout) => Math.hypot(r.momentumX, r.momentumY);

// ---- Particle builders -----------------------------------------------------
type Opt = { vel?: [number, number]; spin?: number; excite?: number };

function quark(x: number, y: number, color: Vec2, charge: number, o: Opt = {}): Particle {
  return {
    pos: [x, y],
    vel: o.vel ?? [0, 0],
    color: [color[0], color[1]],
    charge,
    mass: MASSES.quark,
    spin: o.spin ?? 0.5,
    excite: o.excite ?? 0,
  };
}
function lepton(x: number, y: number, charge: number, o: Opt = {}): Particle {
  return {
    pos: [x, y],
    vel: o.vel ?? [0, 0],
    color: [0, 0],
    charge,
    mass: MASSES.electron,
    spin: o.spin ?? 0.5,
    excite: o.excite ?? 0,
  };
}

const TRI = [90, 210, 330].map((d) => (d * Math.PI) / 180);
function protonAt(cx: number, cy: number, vel: [number, number] = [0, 0]): Particle[] {
  const r = 1.2;
  return [
    quark(cx + Math.cos(TRI[0]) * r, cy + Math.sin(TRI[0]) * r, COLORS.R, 2 / 3, { vel }),
    quark(cx + Math.cos(TRI[1]) * r, cy + Math.sin(TRI[1]) * r, COLORS.G, 2 / 3, { vel, spin: -0.5 }),
    quark(cx + Math.cos(TRI[2]) * r, cy + Math.sin(TRI[2]) * r, COLORS.B, -1 / 3, { vel }),
  ];
}
function neutronAt(cx: number, cy: number, vel: [number, number] = [0, 0]): Particle[] {
  const r = 1.2;
  return [
    quark(cx + Math.cos(TRI[0]) * r, cy + Math.sin(TRI[0]) * r, COLORS.R, 2 / 3, { vel }),
    quark(cx + Math.cos(TRI[1]) * r, cy + Math.sin(TRI[1]) * r, COLORS.G, -1 / 3, { vel, spin: -0.5 }),
    quark(cx + Math.cos(TRI[2]) * r, cy + Math.sin(TRI[2]) * r, COLORS.B, -1 / 3, { vel }),
  ];
}

// ---- Scenarios -------------------------------------------------------------
export const SCENARIOS: Scenario[] = [
  {
    id: "meson-bind",
    name: "Meson binding",
    description: "A quark and matching antiquark at rest.",
    expectation: "They bind into a colorless meson and stay close.",
    durationSec: 3,
    expected: { meson: 1 },
    setup: () => ({
      particles: [
        quark(-1, 0, COLORS.R, 2 / 3),
        quark(1, 0, COLORS.Rbar, -2 / 3, { spin: -0.5 }),
      ],
    }),
    evaluate: (p) => {
      const d = pairDistance(p);
      const meson = (p.counts.meson ?? 0) >= 1;
      const score = 0.6 * (meson ? 1 : 0) + 0.4 * scoreBelow(d, 3, 12);
      return {
        score,
        pass: meson && d < 6,
        metrics: [
          { label: "mesons", value: p.counts.meson ?? 0, target: ">=1" },
          { label: "pair dist", value: d, target: "<6" },
        ],
      };
    },
  },
  {
    id: "proton-stability",
    name: "Proton stability",
    description: "A uud color-neutral triplet.",
    expectation: "Stays bound and compact, classified as a proton.",
    durationSec: 3,
    expected: { proton: 1 },
    setup: () => ({ particles: protonAt(0, 0) }),
    evaluate: (p) => {
      const spread = clusterSpread(p);
      const proton = (p.counts.proton ?? 0) >= 1;
      const score = 0.6 * (proton ? 1 : 0) + 0.4 * scoreBelow(spread, 3, 10);
      return {
        score,
        pass: proton && spread < 5,
        metrics: [
          { label: "protons", value: p.counts.proton ?? 0, target: ">=1" },
          { label: "spread", value: spread, target: "<5" },
        ],
      };
    },
  },
  {
    id: "diquark-confinement",
    name: "Confinement",
    description: "Quark + antiquark fired apart.",
    expectation: "The color force pulls them back; they don't escape.",
    durationSec: 3,
    setup: () => ({
      particles: [
        quark(-1, 0, COLORS.R, 2 / 3, { vel: [-8, 0] }),
        quark(1, 0, COLORS.Rbar, -2 / 3, { vel: [8, 0], spin: -0.5 }),
      ],
    }),
    evaluate: (p) => {
      const d = pairDistance(p);
      const score = scoreBelow(d, 6, 24);
      return {
        score,
        pass: d < 12,
        metrics: [{ label: "sep", value: d, target: "<12" }],
      };
    },
  },
  {
    id: "hydrogen",
    name: "Hydrogen atom",
    description: "Proton + an electron seeded on a circular orbit for the active kE.",
    expectation: "The electron stays bound for the whole run (an atom), never wandering off.",
    durationSec: 6,
    expected: { atom: 1 },
    // Modest jitter: a stable orbit should survive a small perturbation, but a
    // big kick would just turn this into a different (escape) test.
    jitter: { pos: 0.6, vel: 0.8 },
    setup: (env) => {
      const orbitR = 8;
      const v = circularOrbitV(env.kE, orbitR, env.eps, env.mElectron);
      return { particles: [...protonAt(0, 0), lepton(orbitR, 0, -1, { vel: [0, v] })] };
    },
    evaluate: (p, _p0, series) => {
      // Sustained binding: the electron must stay within a generous atomic
      // radius at EVERY sampled checkpoint, so a slow escape now fails.
      const probes = series && series.length > 0 ? series : [p];
      let maxDist = 0;
      for (const pr of probes) maxDist = Math.max(maxDist, electronToBaryon(pr));
      const eEnd = electronToBaryon(p);
      const atom = (p.counts.atom ?? 0) >= 1;
      const score =
        0.5 * (atom ? 1 : 0) +
        0.35 * scoreBelow(maxDist, 16, 30) +
        0.15 * scoreAbove(eEnd, 1.5, 0.4);
      return {
        score,
        pass: atom && maxDist < 18 && eEnd > 1,
        metrics: [
          { label: "atoms", value: p.counts.atom ?? 0, target: ">=1" },
          { label: "max e- dist", value: maxDist, target: "<16" },
          { label: "e- dist end", value: eEnd, target: ">1.5" },
        ],
      };
    },
  },
  {
    id: "deuteron",
    name: "Deuteron (nuclear)",
    description: "Proton + neutron with the residual Yukawa force on.",
    expectation: "They bind into a nucleus.",
    durationSec: 4,
    yukawa: true,
    expected: { nucleus: 1 },
    setup: () => ({
      particles: [...protonAt(-1.8, 0), ...neutronAt(1.8, 0)],
    }),
    evaluate: (p) => {
      const nucleus = (p.counts.nucleus ?? 0) >= 1;
      const spread = clusterSpread(p);
      const score = 0.7 * (nucleus ? 1 : 0) + 0.3 * scoreBelow(spread, 5, 16);
      return {
        score,
        pass: nucleus,
        metrics: [
          { label: "nuclei", value: p.counts.nucleus ?? 0, target: ">=1" },
          { label: "spread", value: spread, target: "<8" },
        ],
      };
    },
  },
  {
    id: "pauli-exclusion",
    name: "Pauli exclusion",
    description: "Same-spin quark+antiquark that attract via color.",
    expectation: "Pauli repulsion keeps them from collapsing to a point.",
    durationSec: 3,
    setup: () => ({
      particles: [
        quark(-0.8, 0, COLORS.R, 2 / 3, { spin: 0.5 }),
        quark(0.8, 0, COLORS.Rbar, -2 / 3, { spin: 0.5 }),
      ],
    }),
    evaluate: (p) => {
      const d = pairDistance(p);
      const score = band(d, 0.5, 5);
      return {
        score,
        pass: d > 0.4 && d < 6,
        metrics: [{ label: "sep", value: d, target: "0.5-5" }],
      };
    },
  },
  {
    id: "charge-attract",
    name: "Charge attraction",
    description: "Opposite-charge colorless leptons.",
    expectation: "Coulomb attraction brings them together.",
    durationSec: 3,
    setup: () => ({
      particles: [lepton(-4, 0, -1), lepton(4, 0, 1)],
    }),
    evaluate: (p, p0) => {
      const d = pairDistance(p);
      const d0 = pairDistance(p0);
      const score = scoreBelow(d, 4, d0);
      return {
        score,
        pass: d < d0 - 1,
        metrics: [{ label: "dist", value: d, target: `<${d0.toFixed(1)}` }],
      };
    },
  },
  {
    id: "charge-repel",
    name: "Charge repulsion",
    description: "Like-charge colorless leptons at rest.",
    expectation: "Coulomb repulsion drives them apart.",
    durationSec: 3,
    setup: () => ({
      particles: [lepton(-2, 0, -1), lepton(2, 0, -1)],
    }),
    evaluate: (p, p0) => {
      const d = pairDistance(p);
      const d0 = pairDistance(p0);
      const score = scoreAbove(d, d0 + 4, d0);
      return {
        score,
        pass: d > d0 + 1,
        metrics: [{ label: "dist", value: d, target: `>${d0.toFixed(1)}` }],
      };
    },
  },
  {
    id: "photon-absorption",
    name: "Photon absorption",
    description: "A ground-state particle hit by a stream of photons.",
    expectation: "Photons are absorbed; the particle gains internal energy.",
    durationSec: 2,
    photonBoundary: "escape",
    setup: (env) => ({
      particles: [quark(0, 0, COLORS.R, 2 / 3)],
      photons: Array.from({ length: 8 }, (_, i) =>
        makePhoton([-22 + i * 1.5, 0], [env.cSim, 0], 1.5),
      ),
    }),
    evaluate: (p) => {
      const absorbed = p.readout.internalEnergy > 0.01;
      const score =
        0.5 * scoreAbove(p.readout.internalEnergy, 1, 0) +
        0.5 * scoreBelow(p.readout.photonCount, 1, 8);
      return {
        score,
        pass: absorbed && p.readout.photonCount < 4,
        metrics: [
          { label: "internalE", value: p.readout.internalEnergy, target: ">0" },
          { label: "photons", value: p.readout.photonCount, target: "low" },
        ],
      };
    },
  },
  {
    id: "photon-emission",
    name: "Photon emission",
    description: "A highly-excited particle, no incoming light.",
    expectation: "It emits photons and radiates energy away.",
    durationSec: 3,
    photonBoundary: "escape",
    setup: () => ({
      particles: [quark(0, 0, COLORS.R, 2 / 3, { excite: 4 })],
    }),
    evaluate: (p) => {
      const radiated = p.readout.radiated + p.readout.photonEnergy;
      const score = scoreAbove(radiated, 0.5, 0);
      return {
        score,
        pass: radiated > 0.01,
        metrics: [
          { label: "radiated", value: radiated, target: ">0" },
          { label: "photons", value: p.readout.photonCount, target: ">0" },
        ],
      };
    },
  },
  {
    id: "radiative-cooling",
    name: "Radiative cooling",
    description: "A hot, excited cluster with escaping walls.",
    expectation: "Kinetic energy falls as energy radiates and leaks out.",
    durationSec: 4,
    matterBoundary: "reflectThermal",
    photonBoundary: "escape",
    setup: () => {
      const ps: Particle[] = [];
      const ring = 5;
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        ps.push(
          quark(Math.cos(a) * ring, Math.sin(a) * ring, [COLORS.R, COLORS.G, COLORS.B][i % 3], 2 / 3, {
            vel: [Math.cos(a + 1.6) * 14, Math.sin(a + 1.6) * 14],
            excite: 3,
          }),
        );
      }
      return { particles: ps };
    },
    evaluate: (p, p0) => {
      const ratio = p.readout.ke / Math.max(p0.readout.ke, 1e-3);
      const radiated = p.readout.radiated + p.readout.escapedKE;
      const score = 0.6 * scoreBelow(ratio, 0.8, 1.15) + 0.4 * scoreAbove(radiated, 1, 0);
      return {
        score,
        pass: ratio < 0.95,
        metrics: [
          { label: "KE end/start", value: ratio, target: "<0.8" },
          { label: "radiated", value: radiated, target: ">0" },
        ],
      };
    },
  },
  {
    id: "momentum-conservation",
    name: "Momentum conservation",
    description: "Two quarks collide with periodic walls, no radiation.",
    expectation: "Total momentum stays essentially constant.",
    durationSec: 3,
    matterBoundary: "periodic",
    setup: () => ({
      particles: [
        quark(-5, 0, COLORS.R, 2 / 3, { vel: [3, 1] }),
        quark(5, 0, COLORS.Rbar, -2 / 3, { vel: [-1, -1], spin: -0.5 }),
      ],
    }),
    evaluate: (p, p0) => {
      const drift = Math.hypot(
        p.readout.momentumX - p0.readout.momentumX,
        p.readout.momentumY - p0.readout.momentumY,
      );
      const score = scoreBelow(drift, 0.5, 6);
      return {
        score,
        pass: drift < 2,
        metrics: [
          { label: "|p| drift", value: drift, target: "<0.5" },
          { label: "|p|", value: momentumMag(p.readout), target: "~const" },
        ],
      };
    },
  },
  {
    id: "energy-conservation",
    name: "Energy conservation",
    description: "A bound pair oscillating with periodic walls, no damping.",
    expectation: "Total energy KE+PE stays roughly constant (no blow-up).",
    durationSec: 3,
    matterBoundary: "periodic",
    setup: () => ({
      particles: [
        quark(-2.5, 0, COLORS.R, 2 / 3),
        quark(2.5, 0, COLORS.Rbar, -2 / 3, { spin: -0.5 }),
      ],
    }),
    evaluate: (p, p0) => {
      const e0 = p0.readout.ke + p0.readout.pe;
      const e1 = p.readout.ke + p.readout.pe;
      const rel = Math.abs(e1 - e0) / Math.max(Math.abs(e0), 1);
      const score = scoreBelow(rel, 0.1, 0.6);
      return {
        score,
        pass: rel < 0.25,
        metrics: [{ label: "dE/E", value: rel, target: "<0.1" }],
      };
    },
  },

  // ---- Targeted calibration scenarios -------------------------------------
  // Each primarily constrains one weakly-covered knob:
  //   free-flight        -> maxSpeed (lower bound) + integrator sanity
  //   color-over-coulomb -> kColor >> kE ratio
  //   soft-core          -> eps softening (+ maxSpeed backstop)
  //   photon-transit     -> cSim (lower bound)
  //   photon-miss        -> rCapture (upper bound)
  //   thermal-wall       -> restitution
  //   stiff-oscillator   -> baseDt (upper bound)
  //   neutron-stability  -> labeling: proton/neutron charge split + colorEps
  {
    id: "free-flight",
    name: "Free flight",
    description: "A lone quark coasting with no neighbors, periodic walls.",
    expectation: "No force acts; speed and momentum are preserved (no clamp).",
    durationSec: 3,
    matterBoundary: "periodic",
    expected: { freeQuark: 1 },
    setup: () => ({ particles: [quark(0, 0, COLORS.R, 2 / 3, { vel: [28, 0] })] }),
    evaluate: (p, p0) => {
      const v1 = momentumMag(p.readout) / Math.max(MASSES.quark, 1e-3);
      const v0 = momentumMag(p0.readout) / Math.max(MASSES.quark, 1e-3);
      const ratio = v1 / Math.max(v0, 1e-3);
      const drift = Math.hypot(
        p.readout.momentumX - p0.readout.momentumX,
        p.readout.momentumY - p0.readout.momentumY,
      );
      const score = 0.6 * band(ratio, 0.97, 1.03) + 0.4 * scoreBelow(drift, 0.3, 5);
      return {
        score,
        pass: ratio > 0.9 && drift < 2,
        metrics: [
          { label: "speed end/start", value: ratio, target: "~1" },
          { label: "|p| drift", value: drift, target: "<0.3" },
        ],
      };
    },
  },
  {
    id: "color-over-coulomb",
    name: "Color beats Coulomb",
    description: "Two like-charge quarks with complementary colors.",
    expectation: "Color attraction overcomes Coulomb repulsion; they bind.",
    durationSec: 3,
    setup: () => ({
      particles: [
        quark(-1, 0, COLORS.R, 2 / 3),
        quark(1, 0, COLORS.Rbar, 2 / 3, { spin: -0.5 }),
      ],
    }),
    evaluate: (p, p0) => {
      const d = pairDistance(p);
      const d0 = pairDistance(p0);
      const score = scoreBelow(d, 3, Math.max(d0 + 6, 12));
      return {
        score,
        pass: d < Math.max(d0, 3) + 1,
        metrics: [{ label: "pair dist", value: d, target: "<3" }],
      };
    },
  },
  {
    id: "soft-core",
    name: "Soft core (eps)",
    description: "Opposite-charge leptons started very close, at rest.",
    expectation: "Softening keeps them from a singular blow-up; bounded, still near.",
    durationSec: 3,
    matterBoundary: "periodic",
    jitter: { pos: 0.3, vel: 0.5 },
    setup: () => ({ particles: [lepton(-0.35, 0, -1), lepton(0.35, 0, 1)] }),
    evaluate: (p) => {
      const d = pairDistance(p);
      const ke = p.readout.ke;
      const score = 0.6 * band(d, 0.3, 5) + 0.4 * scoreBelow(ke, 30, 300);
      return {
        score,
        pass: isFinite(d) && d > 0.2 && d < 8 && ke < 400,
        metrics: [
          { label: "pair dist", value: d, target: "0.3-5" },
          { label: "KE", value: ke, target: "bounded" },
        ],
      };
    },
  },
  {
    id: "photon-transit",
    name: "Photon transit (cSim)",
    description: "A single photon crossing the box, escape walls, no matter.",
    expectation: "At the nominal speed it reaches the far wall and escapes in time.",
    durationSec: 1.6,
    photonBoundary: "escape",
    jitter: { pos: 0, vel: 0 },
    setup: (env) => ({
      particles: [],
      photons: [makePhoton([-env.halfX * 0.9, 0], [env.cSim, 0], 1.5)],
    }),
    evaluate: (p) => {
      const gone = p.readout.photonCount < 1;
      const radiated = p.readout.radiated;
      const score = 0.5 * (gone ? 1 : 0) + 0.5 * scoreAbove(radiated, 0.5, 0);
      return {
        score,
        pass: gone && radiated > 0.01,
        metrics: [
          { label: "photons left", value: p.readout.photonCount, target: "0" },
          { label: "radiated", value: radiated, target: ">0" },
        ],
      };
    },
  },
  {
    id: "photon-miss",
    name: "Photon miss (rCapture)",
    description: "A photon passing a particle just outside its capture radius.",
    expectation: "It is NOT absorbed; it flies past and escapes.",
    durationSec: 1.2,
    photonBoundary: "escape",
    jitter: { pos: 0, vel: 0 },
    setup: (env) => ({
      particles: [quark(0, 0, COLORS.R, 2 / 3)],
      // y-offset clears a nominal capture radius (~1.7) but not an inflated one.
      photons: [makePhoton([-env.halfX * 0.4, 2.4], [env.cSim, 0], 1.5)],
    }),
    evaluate: (p) => {
      const internal = p.readout.internalEnergy;
      const score =
        0.7 * scoreBelow(internal, 0.01, 1.0) + 0.3 * scoreAbove(p.readout.radiated, 0.5, 0);
      return {
        score,
        pass: internal < 0.5,
        metrics: [
          { label: "internalE", value: internal, target: "~0 (miss)" },
          { label: "radiated", value: p.readout.radiated, target: ">0" },
        ],
      };
    },
  },
  {
    id: "thermal-wall",
    name: "Thermal wall (restitution)",
    description: "A lone lepton bouncing off inelastic walls, no forces.",
    expectation: "Each wall hit removes energy; KE decays but doesn't vanish.",
    durationSec: 5,
    matterBoundary: "reflectThermal",
    jitter: { pos: 0.5, vel: 0.5 },
    setup: () => ({ particles: [lepton(0, 30, -1, { vel: [3, -22] })] }),
    evaluate: (p, p0) => {
      const ratio = p.readout.ke / Math.max(p0.readout.ke, 1e-3);
      const score = band(ratio, 0.35, 0.95);
      return {
        score,
        pass: ratio < 0.98 && ratio > 0.1,
        metrics: [{ label: "KE end/start", value: ratio, target: "0.35-0.95" }],
      };
    },
  },
  {
    id: "stiff-oscillator",
    name: "Stiff oscillator (baseDt)",
    description: "A tightly bound pair slammed together, periodic walls.",
    expectation: "A small enough dt keeps KE+PE bounded; too-large dt blows up.",
    durationSec: 3,
    matterBoundary: "periodic",
    jitter: { pos: 0.3, vel: 0.5 },
    setup: () => ({
      particles: [
        quark(-0.75, 0, COLORS.R, 2 / 3, { vel: [7, 0] }),
        quark(0.75, 0, COLORS.Rbar, -2 / 3, { vel: [-7, 0], spin: -0.5 }),
      ],
    }),
    evaluate: (p, p0) => {
      const e0 = p0.readout.ke + p0.readout.pe;
      const e1 = p.readout.ke + p.readout.pe;
      const rel = Math.abs(e1 - e0) / Math.max(Math.abs(e0), 1);
      const score = scoreBelow(rel, 0.15, 0.8);
      return {
        score,
        pass: rel < 0.35 && isFinite(rel),
        metrics: [{ label: "dE/E", value: rel, target: "<0.15" }],
      };
    },
  },
  {
    id: "neutron-stability",
    name: "Neutron stability",
    description: "A udd color-neutral triplet (net charge 0).",
    expectation: "Stays bound and is classified as a neutron, not a proton.",
    durationSec: 3,
    expected: { neutron: 1 },
    setup: () => ({ particles: neutronAt(0, 0) }),
    evaluate: (p) => {
      const spread = clusterSpread(p);
      const neutron = (p.counts.neutron ?? 0) >= 1;
      const score = 0.6 * (neutron ? 1 : 0) + 0.4 * scoreBelow(spread, 3, 10);
      return {
        score,
        pass: neutron && spread < 5,
        metrics: [
          { label: "neutrons", value: p.counts.neutron ?? 0, target: ">=1" },
          { label: "spread", value: spread, target: "<5" },
        ],
      };
    },
  },
];

export const SCENARIO_BY_ID: Record<string, Scenario> = Object.fromEntries(
  SCENARIOS.map((s) => [s.id, s]),
);
