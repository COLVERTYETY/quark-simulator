// Particle state vector packing helpers (spec §3, Addendum A §A3).
//
// Layout MUST match the WGSL `Particle` struct in sim/forces.wgsl and
// render/particle.wgsl exactly. Three vec2<f32> first (8-byte aligned), then
// six f32, for a clean 48-byte stride with no internal padding. The base spec's
// `_pad` slot is now `kind` (0 empty / 1 matter / 2 photon) — no struct resize.
//
//   pos    : vec2<f32>   offset  0
//   vel    : vec2<f32>   offset  8
//   color  : vec2<f32>   offset 16
//   charge : f32         offset 24
//   mass   : f32         offset 28
//   spin   : f32         offset 32
//   excite : f32         offset 36
//   energy : f32         offset 40
//   kind   : f32         offset 44
//                        size   48

import { KIND } from "./constants";

export const PARTICLE_FLOATS = 12;
export const PARTICLE_STRIDE = PARTICLE_FLOATS * 4; // 48 bytes

export interface Particle {
  pos: [number, number];
  vel: [number, number];
  color: [number, number];
  charge: number;
  mass: number;
  spin: number;
  excite?: number;
  energy?: number;
  kind?: number; // defaults to matter
}

// f32 indices into a particle slot.
export const enum F {
  PosX = 0,
  PosY = 1,
  VelX = 2,
  VelY = 3,
  ColorX = 4,
  ColorY = 5,
  Charge = 6,
  Mass = 7,
  Spin = 8,
  Excite = 9,
  Energy = 10,
  Kind = 11,
}

/** Write one particle into `target` (a Float32Array) at particle index `i`. */
export function packParticle(
  target: Float32Array,
  i: number,
  p: Particle,
): void {
  const o = i * PARTICLE_FLOATS;
  target[o + F.PosX] = p.pos[0];
  target[o + F.PosY] = p.pos[1];
  target[o + F.VelX] = p.vel[0];
  target[o + F.VelY] = p.vel[1];
  target[o + F.ColorX] = p.color[0];
  target[o + F.ColorY] = p.color[1];
  target[o + F.Charge] = p.charge;
  target[o + F.Mass] = p.mass;
  target[o + F.Spin] = p.spin;
  target[o + F.Excite] = p.excite ?? 0;
  target[o + F.Energy] = p.energy ?? 0;
  target[o + F.Kind] = p.kind ?? KIND.matter;
}

/** Build a photon Particle (mass 0, charge 0, colorless, spin ±1). */
export function makePhoton(
  pos: [number, number],
  vel: [number, number],
  energy: number,
  spin = 1,
): Particle {
  return {
    pos,
    vel,
    color: [0, 0],
    charge: 0,
    mass: 0,
    spin,
    excite: 0,
    energy,
    kind: KIND.photon,
  };
}

/** Pack a single particle into its own 48-byte buffer (for writeBuffer). */
export function packOne(p: Particle): Float32Array<ArrayBuffer> {
  const buf = new Float32Array(PARTICLE_FLOATS);
  packParticle(buf, 0, p);
  return buf;
}

/** Read one particle out of a Float32Array at index `i`. */
export function unpackParticle(src: Float32Array, i: number): Particle {
  const o = i * PARTICLE_FLOATS;
  return {
    pos: [src[o + F.PosX], src[o + F.PosY]],
    vel: [src[o + F.VelX], src[o + F.VelY]],
    color: [src[o + F.ColorX], src[o + F.ColorY]],
    charge: src[o + F.Charge],
    mass: src[o + F.Mass],
    spin: src[o + F.Spin],
    excite: src[o + F.Excite],
    energy: src[o + F.Energy],
    kind: src[o + F.Kind],
  };
}

// Compile-time sanity: stride must be 48 bytes.
if (PARTICLE_STRIDE !== 48) {
  throw new Error(`Particle stride must be 48 bytes, got ${PARTICLE_STRIDE}`);
}
