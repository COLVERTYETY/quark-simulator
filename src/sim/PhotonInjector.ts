// Host photon injector (Addendum A §A2). The kernel owns photon emission inside
// the GPU; the host owns "rain" sources. Both share one persistent photon pool,
// partitioned to avoid a CPU/GPU shared atomic:
//   [0, R)            -> host ring (this file)
//   [R, maxPhotons)   -> kernel emission (forces.wgsl, aux.emitCursor)
//
// Each frame: for every enabled source, count = floor(rate * dt + carry); the
// fractional remainder is carried so low rates still emit on average. New photons
// are packed and uploaded via queue.writeBuffer into ring slots, splitting at the
// wrap boundary so we never spill into the kernel range.

import { PHOTON_HOST_RANGE } from "../state/constants";
import {
  PARTICLE_FLOATS,
  PARTICLE_STRIDE,
  makePhoton,
  packParticle,
  type Particle,
} from "../state/particle";
import type { Params } from "../state/uniforms";

export type SourceGeometry =
  | "top" // rain straight down from the top edge
  | "allSides" // every edge, aimed inward
  | "radial" // burst outward from a center point
  | "curtain"; // narrow vertical band raining down

export interface PhotonSource {
  enabled: boolean;
  geometry: SourceGeometry;
  rate: number; // photons per second
  energyMin: number;
  energyMax: number;
  spread: number; // angular jitter (radians) around the nominal direction
  cx: number; // center, fraction of half-box [-1,1] (radial / curtain)
  cy: number;
}

export function defaultSource(geometry: SourceGeometry = "top"): PhotonSource {
  return {
    // Off by default: the soup is more legible without an immediate photon
    // storm. Toggle "Enabled" in the Photon Rain panel to heat it up.
    enabled: false,
    geometry,
    rate: 60,
    energyMin: 0.5,
    energyMax: 2.0,
    spread: 0.15,
    cx: 0,
    cy: 0,
  };
}

export class PhotonInjector {
  sources: PhotonSource[] = [defaultSource("top")];
  private cursor = 0; // ring position in [0, R)
  private carry: number[] = [0];
  private lastCount = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly photonBuffer: GPUBuffer,
    private readonly params: Params,
    private readonly R = PHOTON_HOST_RANGE,
  ) {}

  /** Photons uploaded on the most recent update (for the live readout). */
  get lastInjected(): number {
    return this.lastCount;
  }

  /** Reset the ring + carry (call on reseed so a fresh soup starts clean). */
  reset(): void {
    this.cursor = 0;
    this.carry = this.sources.map(() => 0);
  }

  /** Advance all sources by real seconds and upload the new photons. */
  update(dtRealSec: number): void {
    const dt = Math.min(Math.max(dtRealSec, 0), 0.1); // clamp pauses / tab-outs
    while (this.carry.length < this.sources.length) this.carry.push(0);

    const batch: Particle[] = [];
    for (let s = 0; s < this.sources.length; s++) {
      const src = this.sources[s];
      if (!src.enabled || src.rate <= 0) {
        this.carry[s] = 0;
        continue;
      }
      const want = src.rate * dt + this.carry[s];
      const count = Math.floor(want);
      this.carry[s] = want - count;
      for (let k = 0; k < count; k++) batch.push(this.sample(src));
    }

    this.lastCount = batch.length;
    if (batch.length > 0) this.upload(batch);
  }

  /** Inject a one-shot burst of `n` photons from the first enabled source. */
  burstNow(n: number): void {
    const src = this.sources.find((s) => s.enabled) ?? this.sources[0];
    if (!src) return;
    const batch: Particle[] = [];
    for (let k = 0; k < n; k++) batch.push(this.sample(src));
    this.lastCount = batch.length;
    this.upload(batch);
  }

  private sample(src: PhotonSource): Particle {
    const hx = this.params.boxHalfX;
    const hy = this.params.boxHalfY;
    const c = this.params.cSim;
    const energy = src.energyMin + Math.random() * (src.energyMax - src.energyMin);

    let pos: [number, number];
    let angle: number; // travel direction

    switch (src.geometry) {
      case "allSides": {
        const edge = Math.floor(Math.random() * 4);
        if (edge === 0) {
          pos = [(Math.random() * 2 - 1) * hx, hy];
          angle = -Math.PI / 2;
        } else if (edge === 1) {
          pos = [(Math.random() * 2 - 1) * hx, -hy];
          angle = Math.PI / 2;
        } else if (edge === 2) {
          pos = [-hx, (Math.random() * 2 - 1) * hy];
          angle = 0;
        } else {
          pos = [hx, (Math.random() * 2 - 1) * hy];
          angle = Math.PI;
        }
        break;
      }
      case "radial": {
        pos = [src.cx * hx, src.cy * hy];
        angle = Math.random() * Math.PI * 2;
        break;
      }
      case "curtain": {
        const bandHalf = 0.18 * hx;
        pos = [src.cx * hx + (Math.random() * 2 - 1) * bandHalf, hy];
        angle = -Math.PI / 2;
        break;
      }
      default: {
        // top rain
        pos = [(Math.random() * 2 - 1) * hx, hy];
        angle = -Math.PI / 2;
      }
    }

    angle += (Math.random() * 2 - 1) * src.spread;
    const dir: [number, number] = [Math.cos(angle), Math.sin(angle)];
    const vel: [number, number] = [dir[0] * c, dir[1] * c];

    // Sub-step jitter along the travel direction so a frame's whole batch does
    // not spawn on one line (which reads as photons dying in synchronized rows).
    const stepDist = c * this.params.baseDt;
    const j = Math.random() * stepDist;
    const start: [number, number] = [pos[0] + dir[0] * j, pos[1] + dir[1] * j];
    return makePhoton(start, vel, energy, Math.random() < 0.5 ? 1 : -1);
  }

  /** Write photons into the ring, splitting at the [0,R) wrap boundary. */
  private upload(photons: Particle[]): void {
    let idx = 0;
    let remaining = photons.length;
    // Cap at R so a giant burst can't loop forever overwriting itself.
    remaining = Math.min(remaining, this.R);
    while (remaining > 0) {
      const space = this.R - this.cursor;
      const chunk = Math.min(space, remaining);
      const buf = new Float32Array(chunk * PARTICLE_FLOATS);
      for (let k = 0; k < chunk; k++) packParticle(buf, k, photons[idx + k]);
      this.device.queue.writeBuffer(
        this.photonBuffer,
        this.cursor * PARTICLE_STRIDE,
        buf,
      );
      this.cursor = (this.cursor + chunk) % this.R;
      idx += chunk;
      remaining -= chunk;
    }
  }
}
