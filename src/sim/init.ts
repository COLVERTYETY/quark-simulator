// Soup seeding (spec §7 init params, §9 phases 4-5). Seeded RNG so a given seed
// reproduces the same soup. Particles carry no type label -- only the state
// vector. "up", "down", "electron" here are just seeding recipes.

import { COLORS, MASSES, type Vec2 } from "../state/constants";
import type { Particle } from "../state/particle";

export interface InitParams {
  n: number;
  upRatio: number;
  downRatio: number;
  electronRatio: number;
  temperature: number; // initial velocity spread
  boxSize: number;
  seed: number;
  // Addendum A §A1.3: pre-excited soup so emission fires immediately on reseed.
  preExcitedFraction: number; // share of massive particles seeded excited
  maxExciteSeed: number; // highest starting excite level
  exciteSeedBias: "uniform" | "mild" | "dramatic";
}

/** mulberry32 — small, fast, deterministic PRNG. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const QUARK_COLORS: Vec2[] = [COLORS.R, COLORS.G, COLORS.B];

export function seedSoup(
  params: InitParams,
  halfX: number,
  halfY: number,
): Particle[] {
  const rng = mulberry32(params.seed);
  const n = Math.max(0, Math.floor(params.n));

  // Normalize ratios into integer counts that sum to n.
  const total = params.upRatio + params.downRatio + params.electronRatio || 1;
  const nUp = Math.round((params.upRatio / total) * n);
  const nDown = Math.round((params.downRatio / total) * n);
  const nElectron = Math.max(0, n - nUp - nDown);

  const particles: Particle[] = [];

  const randPos = (): [number, number] => [
    (rng() * 2 - 1) * halfX * 0.92,
    (rng() * 2 - 1) * halfY * 0.92,
  ];
  const randVel = (): [number, number] => [
    (rng() * 2 - 1) * params.temperature,
    (rng() * 2 - 1) * params.temperature,
  ];
  const randSpin = () => (rng() < 0.5 ? 0.5 : -0.5);

  // Pre-excitation: a fraction of massive particles start with excite > 0. The
  // bias shapes the distribution of starting levels (Addendum A §A1.3).
  const maxLevel = Math.max(0, Math.floor(params.maxExciteSeed));
  const frac = Math.min(1, Math.max(0, params.preExcitedFraction));
  const randExcite = (mass: number): number => {
    if (mass <= 0 || maxLevel <= 0 || rng() >= frac) return 0;
    const u = rng();
    let t: number;
    switch (params.exciteSeedBias) {
      case "mild": // skew toward lower levels
        t = u * u;
        break;
      case "dramatic": // skew toward higher levels
        t = 1 - (1 - u) * (1 - u);
        break;
      default:
        t = u;
    }
    return 1 + Math.floor(t * maxLevel * 0.999);
  };

  let colorCursor = 0;
  const nextColor = (): [number, number] => {
    const c = QUARK_COLORS[colorCursor % 3];
    colorCursor++;
    return [c[0], c[1]];
  };

  for (let i = 0; i < nUp; i++) {
    particles.push({
      pos: randPos(),
      vel: randVel(),
      color: nextColor(),
      charge: 2 / 3,
      mass: MASSES.quark,
      spin: randSpin(),
      excite: randExcite(MASSES.quark),
    });
  }
  for (let i = 0; i < nDown; i++) {
    particles.push({
      pos: randPos(),
      vel: randVel(),
      color: nextColor(),
      charge: -1 / 3,
      mass: MASSES.quark,
      spin: randSpin(),
      excite: randExcite(MASSES.quark),
    });
  }
  for (let i = 0; i < nElectron; i++) {
    particles.push({
      pos: randPos(),
      vel: randVel(),
      color: [0, 0],
      charge: -1,
      mass: MASSES.electron,
      spin: randSpin(),
      excite: randExcite(MASSES.electron),
    });
  }

  return particles;
}
