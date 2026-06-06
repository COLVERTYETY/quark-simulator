// Composite particle presets for the add tool. A proton/neutron is not a heavy
// single particle but a bound, color-neutral triplet of quarks (spec §3, §9); so
// each preset expands into its constituent state-vector particles placed tightly
// enough that the strong force (kColor) binds them. The classifier later detects
// what actually formed -- nothing here stores a "type" on the particle.

import { COLORS, MASSES, circularOrbitV, type Vec2 } from "./constants";
import type { Particle } from "./particle";

/** Force context needed to seed physically-consistent presets (Hydrogen orbit). */
export interface PresetEnv {
  kE: number;
  eps: number;
}

const DEFAULT_PRESET_ENV: PresetEnv = { kE: 1.0, eps: 1.0 };

export type PresetName =
  | "custom"
  | "up"
  | "down"
  | "electron"
  | "proton"
  | "neutron"
  | "meson"
  | "hydrogen"
  | "deuteron"
  | "alpha"
  | "helium";

export const PRESET_NAMES: PresetName[] = [
  "custom",
  "up",
  "down",
  "electron",
  "proton",
  "neutron",
  "meson",
  "hydrogen",
  "deuteron",
  "alpha",
  "helium",
];

export const PRESET_LABELS: Record<PresetName, string> = {
  custom: "Custom (single)",
  up: "Up quark",
  down: "Down quark",
  electron: "Electron",
  proton: "Proton (uud)",
  neutron: "Neutron (udd)",
  meson: "Meson (q q\u0304)",
  hydrogen: "Hydrogen (p + e)",
  deuteron: "Deuteron (p + n)",
  alpha: "Alpha (2p + 2n)",
  helium: "Helium (\u03b1 + 2e)",
};

const TRI_R = 1.2; // baryon constituent radius (< rColor so it binds)

type QuarkSpec = { color: Vec2; charge: number };

let spinToggle = 0;
function nextSpin(): number {
  spinToggle ^= 1;
  return spinToggle ? 0.5 : -0.5;
}

const add = (a: Vec2, b: Vec2): [number, number] => [a[0] + b[0], a[1] + b[1]];

/** Three quarks on a small triangle around `center`, sharing `vel`. */
function baryon(
  center: Vec2,
  vel: Vec2,
  quarks: [QuarkSpec, QuarkSpec, QuarkSpec],
): Particle[] {
  const angles = [90, 210, 330].map((d) => (d * Math.PI) / 180);
  return quarks.map((q, i) => ({
    pos: add(center, [Math.cos(angles[i]) * TRI_R, Math.sin(angles[i]) * TRI_R]),
    vel: [vel[0], vel[1]] as [number, number],
    color: [q.color[0], q.color[1]] as [number, number],
    charge: q.charge,
    mass: MASSES.quark,
    spin: nextSpin(),
  }));
}

const proton = (c: Vec2, v: Vec2): Particle[] =>
  baryon(c, v, [
    { color: COLORS.R, charge: 2 / 3 },
    { color: COLORS.G, charge: 2 / 3 },
    { color: COLORS.B, charge: -1 / 3 },
  ]);

const neutron = (c: Vec2, v: Vec2): Particle[] =>
  baryon(c, v, [
    { color: COLORS.R, charge: 2 / 3 },
    { color: COLORS.G, charge: -1 / 3 },
    { color: COLORS.B, charge: -1 / 3 },
  ]);

function single(
  c: Vec2,
  v: Vec2,
  color: Vec2,
  charge: number,
  mass: number,
): Particle[] {
  return [
    {
      pos: [c[0], c[1]],
      vel: [v[0], v[1]],
      color: [color[0], color[1]],
      charge,
      mass,
      spin: nextSpin(),
    },
  ];
}

/**
 * Expand a preset at a drop point with a group (COM) velocity. `custom` is
 * handled by the caller (it uses the live single-particle fields).
 */
export function buildPreset(
  name: PresetName,
  center: Vec2,
  vel: Vec2,
  env: PresetEnv = DEFAULT_PRESET_ENV,
): Particle[] {
  switch (name) {
    case "up":
      return single(center, vel, COLORS.R, 2 / 3, MASSES.quark);
    case "down":
      return single(center, vel, COLORS.R, -1 / 3, MASSES.quark);
    case "electron":
      return single(center, vel, COLORS.none, -1, MASSES.electron);
    case "proton":
      return proton(center, vel);
    case "neutron":
      return neutron(center, vel);
    case "meson":
      return [
        ...single([center[0] - 0.6, center[1]], vel, COLORS.R, 2 / 3, MASSES.quark),
        ...single(
          [center[0] + 0.6, center[1]],
          vel,
          COLORS.Rbar,
          -2 / 3,
          MASSES.quark,
        ),
      ];
    case "hydrogen": {
      const orbitR = 8;
      // Tangential velocity for a bound circular orbit under the active kE/eps,
      // so the electron actually orbits instead of wandering off.
      const vOrbit = circularOrbitV(env.kE, orbitR, env.eps, MASSES.electron);
      const e = single(
        [center[0] + orbitR, center[1]],
        [vel[0], vel[1] + vOrbit],
        COLORS.none,
        -1,
        MASSES.electron,
      );
      return [...proton(center, vel), ...e];
    }
    case "deuteron":
      return [
        ...proton([center[0] - 1.6, center[1]], vel),
        ...neutron([center[0] + 1.6, center[1]], vel),
      ];
    case "alpha":
      return alphaNucleus(center, vel);
    case "helium": {
      // Alpha nucleus (charge +2) with two electrons on opposite sides of a
      // circular orbit. The orbit speed accounts for the |q1 q2| ~ 2 product.
      const orbitR = 11;
      const v = circularOrbitV(env.kE, orbitR, env.eps, MASSES.electron, 2);
      const e1 = single(
        [center[0] + orbitR, center[1]],
        [vel[0], vel[1] + v],
        COLORS.none,
        -1,
        MASSES.electron,
      );
      const e2 = single(
        [center[0] - orbitR, center[1]],
        [vel[0], vel[1] - v],
        COLORS.none,
        -1,
        MASSES.electron,
      );
      return [...alphaNucleus(center, vel), ...e1, ...e2];
    }
    default:
      return [];
  }
}

/** 2 protons + 2 neutrons in a tight diamond (needs Yukawa on to stay bound). */
function alphaNucleus(center: Vec2, vel: Vec2): Particle[] {
  const d = 1.8;
  return [
    ...proton([center[0] - d, center[1] - d], vel),
    ...proton([center[0] + d, center[1] + d], vel),
    ...neutron([center[0] + d, center[1] - d], vel),
    ...neutron([center[0] - d, center[1] + d], vel),
  ];
}
