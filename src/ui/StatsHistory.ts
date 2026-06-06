// Host-side time-series ring buffers (Addendum B §B1). The GPU reduction produces
// one Readout per throttle tick; this accumulates them (plus host-computed
// entropy) into capped series the stats page plots and can export as CSV.

import type { Readout } from "../sim/Simulation";

export interface StatSample {
  t: number; // seconds since first sample
  ke: number;
  pe: number;
  systemEnergy: number; // ke + pe + photonEnergy + internalEnergy (in-box)
  totalEnergy: number; // systemEnergy + radiated + escapedKE + leaked (should stay flat)
  momentum: number;
  fCoulomb: number;
  fColor: number;
  fPauli: number;
  fYukawa: number;
  cluster: number;
  photonCount: number;
  radiated: number;
  escapedKE: number;
  leaked: number; // cumulative energy dropped by the excite cap / photon-ring overwrite
  sV: number; // Boltzmann (speed) entropy proxy
  sX: number; // Shannon (spatial) entropy proxy
}

export interface SeriesDef {
  key: keyof StatSample;
  label: string;
  color: string;
}

// What the stats page draws, grouped into small multiples.
export const SERIES: SeriesDef[] = [
  { key: "ke", label: "Kinetic E", color: "#ff7a59" },
  { key: "pe", label: "Potential E", color: "#59a6ff" },
  { key: "systemEnergy", label: "System E (in box)", color: "#8aff80" },
  { key: "totalEnergy", label: "Total E (+leaked)", color: "#ffd84d" },
  { key: "momentum", label: "|Momentum|", color: "#c79cff" },
  { key: "fColor", label: "Σ|F| color", color: "#ff5fa2" },
  { key: "fCoulomb", label: "Σ|F| coulomb", color: "#5fd0ff" },
  { key: "fPauli", label: "Σ|F| pauli", color: "#ffa14d" },
  { key: "cluster", label: "Colorless clusters", color: "#7dffd6" },
  { key: "photonCount", label: "Photons (live)", color: "#fff27d" },
  { key: "radiated", label: "Radiated E (cum)", color: "#ff6b6b" },
  { key: "leaked", label: "Leaked E (cum)", color: "#ff9e64" },
  { key: "sV", label: "Entropy S_v", color: "#b0ffb0" },
  { key: "sX", label: "Entropy S_x", color: "#b0d0ff" },
];

export class StatsHistory {
  private samples: StatSample[] = [];
  private t0 = 0;
  capacity: number;

  constructor(capacity = 240) {
    this.capacity = capacity;
  }

  clear(): void {
    this.samples = [];
    this.t0 = 0;
  }

  get length(): number {
    return this.samples.length;
  }

  /** Append a sample built from the latest reduction readout + entropy values. */
  push(r: Readout, nowMs: number, sV: number, sX: number): void {
    if (this.samples.length === 0) this.t0 = nowMs;
    const photonEnergy = r.photonEnergy;
    const systemEnergy = r.ke + r.pe + photonEnergy + r.internalEnergy;
    const totalEnergy = systemEnergy + r.radiated + r.escapedKE + r.leaked;
    this.samples.push({
      t: (nowMs - this.t0) / 1000,
      ke: r.ke,
      pe: r.pe,
      systemEnergy,
      totalEnergy,
      momentum: Math.hypot(r.momentumX, r.momentumY),
      fCoulomb: r.fCoulomb,
      fColor: r.fColor,
      fPauli: r.fPauli,
      fYukawa: r.fYukawa,
      cluster: r.cluster,
      photonCount: r.photonCount,
      radiated: r.radiated,
      escapedKE: r.escapedKE,
      leaked: r.leaked,
      sV,
      sX,
    });
    while (this.samples.length > this.capacity) this.samples.shift();
  }

  series(key: keyof StatSample): number[] {
    return this.samples.map((s) => s[key]);
  }

  latest(): StatSample | undefined {
    return this.samples[this.samples.length - 1];
  }

  toCSV(): string {
    if (this.samples.length === 0) return "";
    const keys = Object.keys(this.samples[0]) as (keyof StatSample)[];
    const header = keys.join(",");
    const rows = this.samples.map((s) =>
      keys.map((k) => String(s[k])).join(","),
    );
    return [header, ...rows].join("\n");
  }
}
