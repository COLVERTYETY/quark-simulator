// Owns the matter buffers, ping-pong index, per-frame compute passes, uniform
// updates, throttled readback, and the add-particle write path (spec §2.2, §4,
// §7, Addendum A/B).
//
// Per-frame pass order (one encoder, WebGPU inserts inter-pass barriers):
//   clear aux -> photon update -> matter force/integrate -> (throttled) reduce.
// The buffer the matter kernel writes is the very buffer the render pass reads.

import {
  AUX_U32,
  LEVEL_PARAM_STRIDE,
  READOUT_FLOATS,
  type GpuBuffers,
} from "../gpu/buffers";
import type { Pipelines } from "../gpu/pipelines";
import { MAX_PARTICLES, MAX_PHOTONS, STATS } from "../state/constants";
import {
  PARTICLE_FLOATS,
  PARTICLE_STRIDE,
  packOne,
  packParticle,
  type Particle,
} from "../state/particle";
import type { Params } from "../state/uniforms";

const WORKGROUP_SIZE = 64;

/** Shannon entropy (nats) of a histogram of counts. */
function shannon(counts: Uint32Array): number {
  let total = 0;
  for (let i = 0; i < counts.length; i++) total += counts[i];
  if (total === 0) return 0;
  let s = 0;
  for (let i = 0; i < counts.length; i++) {
    const c = counts[i];
    if (c > 0) {
      const p = c / total;
      s -= p * Math.log(p);
    }
  }
  return s;
}

export interface Readout {
  ke: number;
  momentumX: number;
  momentumY: number;
  n: number;
  pe: number;
  fCoulomb: number;
  fColor: number;
  fPauli: number;
  fYukawa: number;
  cluster: number;
  photonCount: number;
  radiated: number;
  escapedKE: number;
  photonEnergy: number;
  internalEnergy: number;
  leaked: number;
}

const EMPTY_READOUT: Readout = {
  ke: 0,
  momentumX: 0,
  momentumY: 0,
  n: 0,
  pe: 0,
  fCoulomb: 0,
  fColor: 0,
  fPauli: 0,
  fYukawa: 0,
  cluster: 0,
  photonCount: 0,
  radiated: 0,
  escapedKE: 0,
  photonEnergy: 0,
  internalEnergy: 0,
  leaked: 0,
};

export class Simulation {
  /** Index of the buffer holding the latest state (read by render + next step). */
  private src = 0;
  private readbackPending = false;
  lastReadout: Readout = { ...EMPTY_READOUT };

  // Cumulative energy that has left the system (or leaked). The GPU counters
  // hold only the delta since the last reduce; we sum the drained deltas here in
  // f64 so the running totals can't overflow a u32 over a long run.
  private radiatedTotal = 0;
  private escapedTotal = 0;
  private leakedTotal = 0;

  private readonly zeroPhotons = new Float32Array(MAX_PHOTONS * PARTICLE_FLOATS);
  private readonly zeroAux = new Uint32Array(AUX_U32);
  private readonly zeroSpeed = new Uint32Array(STATS.speedBins);
  private readonly zeroGrid = new Uint32Array(STATS.gridRes * STATS.gridRes);

  /** Host-computed entropies from the latest histogram readback (nats). */
  lastEntropy = { sV: 0, sX: 0 };

  constructor(
    private readonly device: GPUDevice,
    private readonly buffers: GpuBuffers,
    private readonly pipelines: Pipelines,
    private readonly params: Params,
  ) {}

  /** Replace all matter, reset N, and clear the photon pool + aux counters. */
  seed(particles: Particle[]): void {
    const n = Math.min(particles.length, MAX_PARTICLES);
    const host = new Float32Array(n * PARTICLE_FLOATS);
    for (let i = 0; i < n; i++) packParticle(host, i, particles[i]);
    this.device.queue.writeBuffer(this.buffers.particles[0], 0, host);
    this.device.queue.writeBuffer(this.buffers.particles[1], 0, host);
    // Reset photons + aux so radiated/escaped/emitCursor start fresh each soup.
    this.device.queue.writeBuffer(this.buffers.photons, 0, this.zeroPhotons);
    this.device.queue.writeBuffer(this.buffers.aux, 0, this.zeroAux);
    this.src = 0;
    this.params.n = n;
    this.lastReadout = { ...EMPTY_READOUT };
    this.radiatedTotal = 0;
    this.escapedTotal = 0;
    this.leakedTotal = 0;
  }

  /**
   * Write exact photons into the host range of the photon pool (from slot 0).
   * Used by benchmark scenarios that need deterministic photons; `seed()` has
   * already zeroed the pool, so any slots left untouched stay empty.
   */
  seedPhotons(photons: Particle[]): void {
    const m = Math.min(photons.length, MAX_PHOTONS);
    if (m === 0) return;
    const host = new Float32Array(m * PARTICLE_FLOATS);
    for (let i = 0; i < m; i++) packParticle(host, i, photons[i]);
    this.device.queue.writeBuffer(this.buffers.photons, 0, host);
  }

  /** Seed exact matter + photons in one call (benchmark scenarios). */
  seedState(state: { particles: Particle[]; photons?: Particle[] }): void {
    this.seed(state.particles);
    if (state.photons && state.photons.length > 0) this.seedPhotons(state.photons);
  }

  /** Append one matter particle at index N and bump N (add-particle tool). */
  addParticle(p: Particle): boolean {
    if (this.params.n >= MAX_PARTICLES) return false;
    const data = packOne(p);
    this.device.queue.writeBuffer(
      this.buffers.particles[this.src],
      this.params.n * PARTICLE_STRIDE,
      data,
    );
    this.params.n += 1;
    return true;
  }

  /** Push current Params values into the uniform buffer. */
  writeUniforms(): void {
    this.device.queue.writeBuffer(this.buffers.uniform, 0, this.params.pack());
  }

  /**
   * Encode one simulation substep into a single compute pass. WebGPU inserts the
   * required memory barriers between consecutive dispatches in the pass, so the
   * stages below see each other's storage writes in order:
   *   clear aux -> [build grid + tree] -> photon update -> matter force/integrate.
   * The acceleration-structure build is skipped in brute-force mode (accel off).
   */
  step(encoder: GPUCommandEncoder): void {
    // gridDim/numLevels are derived from the box; keep them current for dispatch
    // sizing even if writeUniforms() hasn't run yet this frame.
    this.params.computeGrid();
    const n = this.params.n;
    const nGroups = Math.ceil(n / WORKGROUP_SIZE);
    const cells = this.params.gridDim * this.params.gridDim;
    const cellGroups = Math.ceil(cells / WORKGROUP_SIZE);

    const pass = encoder.beginComputePass({ label: "sim-step" });

    // 1) Clear per-matter absorb accumulators.
    pass.setPipeline(this.pipelines.clear);
    pass.setBindGroup(0, this.pipelines.clearBindGroup);
    pass.dispatchWorkgroups(Math.ceil(MAX_PARTICLES / WORKGROUP_SIZE));

    // 2) Build the uniform grid + Barnes-Hut multipole pyramid from matter[src].
    if (this.params.accel && nGroups > 0) {
      pass.setPipeline(this.pipelines.gridReset);
      pass.setBindGroup(0, this.pipelines.gridResetBindGroup);
      pass.dispatchWorkgroups(cellGroups);

      pass.setPipeline(this.pipelines.gridCount);
      pass.setBindGroup(0, this.pipelines.gridCountBindGroups[this.src]);
      pass.dispatchWorkgroups(nGroups);

      pass.setPipeline(this.pipelines.gridScan);
      pass.setBindGroup(0, this.pipelines.gridScanBindGroup);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pipelines.gridScatter);
      pass.setBindGroup(0, this.pipelines.gridScatterBindGroups[this.src]);
      pass.dispatchWorkgroups(nGroups);

      pass.setPipeline(this.pipelines.treeLeaf);
      pass.setBindGroup(0, this.pipelines.treeLeafBindGroups[this.src]);
      pass.dispatchWorkgroups(cellGroups);

      // Reduce the pyramid bottom-up, one dispatch per upper level.
      pass.setPipeline(this.pipelines.treeReduce);
      for (let level = 1; level < this.params.numLevels; level++) {
        const dim = this.params.gridDim >> level;
        pass.setBindGroup(0, this.pipelines.treeReduceBindGroup, [
          (level - 1) * LEVEL_PARAM_STRIDE,
        ]);
        pass.dispatchWorkgroups(Math.ceil((dim * dim) / WORKGROUP_SIZE));
      }
    }

    // 3) Photon update (reads current matter, writes photons + absorb claims).
    pass.setPipeline(this.pipelines.photon);
    pass.setBindGroup(0, this.pipelines.photonBindGroups[this.src]);
    pass.dispatchWorkgroups(Math.ceil(MAX_PHOTONS / WORKGROUP_SIZE));

    // 4) Matter force/integrate (applies absorb, emits photons).
    pass.setPipeline(this.pipelines.compute);
    pass.setBindGroup(0, this.pipelines.computeBindGroups[this.src]);
    if (nGroups > 0) pass.dispatchWorkgroups(nGroups);

    pass.end();
    this.src = 1 - this.src;
  }

  /** Index of the buffer holding the latest state (for overlay bind groups). */
  get srcIndex(): number {
    return this.src;
  }

  /** True while a staging readback is mapped/in flight (skip new reductions). */
  get readbackBusy(): boolean {
    return this.readbackPending;
  }

  /** Encode reduction + histograms and copy results to staging (throttled). */
  encodeReduction(encoder: GPUCommandEncoder): void {
    // Histograms accumulate, so zero them first (queue-ordered before the pass).
    this.device.queue.writeBuffer(this.buffers.speedHist, 0, this.zeroSpeed);
    this.device.queue.writeBuffer(this.buffers.gridHist, 0, this.zeroGrid);

    const pass = encoder.beginComputePass({ label: "stats-pass" });
    pass.setPipeline(this.pipelines.reduce);
    pass.setBindGroup(0, this.pipelines.reduceBindGroups[this.src]);
    pass.dispatchWorkgroups(1);

    const groups = Math.ceil(this.params.n / WORKGROUP_SIZE);
    if (groups > 0) {
      pass.setPipeline(this.pipelines.histogram);
      pass.setBindGroup(0, this.pipelines.histogramBindGroups[this.src]);
      pass.dispatchWorkgroups(groups);
    }
    pass.end();

    encoder.copyBufferToBuffer(
      this.buffers.readout,
      0,
      this.buffers.staging,
      0,
      READOUT_FLOATS * 4,
    );
    encoder.copyBufferToBuffer(
      this.buffers.speedHist,
      0,
      this.buffers.stagingSpeed,
      0,
      this.zeroSpeed.byteLength,
    );
    encoder.copyBufferToBuffer(
      this.buffers.gridHist,
      0,
      this.buffers.stagingGrid,
      0,
      this.zeroGrid.byteLength,
    );
  }

  /** Map the staging buffers, update lastReadout, and compute entropies. */
  async pollReadout(): Promise<void> {
    if (this.readbackPending) return;
    this.readbackPending = true;
    try {
      await Promise.all([
        this.buffers.staging.mapAsync(GPUMapMode.READ),
        this.buffers.stagingSpeed.mapAsync(GPUMapMode.READ),
        this.buffers.stagingGrid.mapAsync(GPUMapMode.READ),
      ]);
      const arr = new Float32Array(this.buffers.staging.getMappedRange().slice(0));
      const speed = new Uint32Array(
        this.buffers.stagingSpeed.getMappedRange().slice(0),
      );
      const grid = new Uint32Array(
        this.buffers.stagingGrid.getMappedRange().slice(0),
      );
      this.buffers.staging.unmap();
      this.buffers.stagingSpeed.unmap();
      this.buffers.stagingGrid.unmap();

      // arr[11], arr[12], arr[15] are per-readback deltas drained on the GPU;
      // accumulate them into the f64 running totals.
      this.radiatedTotal += arr[11];
      this.escapedTotal += arr[12];
      this.leakedTotal += arr[15];

      this.lastReadout = {
        ke: arr[0],
        momentumX: arr[1],
        momentumY: arr[2],
        n: arr[3],
        pe: arr[4],
        fCoulomb: arr[5],
        fColor: arr[6],
        fPauli: arr[7],
        fYukawa: arr[8],
        cluster: arr[9],
        photonCount: arr[10],
        radiated: this.radiatedTotal,
        escapedKE: this.escapedTotal,
        photonEnergy: arr[13],
        internalEnergy: arr[14],
        leaked: this.leakedTotal,
      };
      this.lastEntropy = { sV: shannon(speed), sX: shannon(grid) };
    } catch {
      // Device lost or buffer in flight; ignore and retry next tick.
    } finally {
      this.readbackPending = false;
    }
  }

  // ---- Full matter readback for the CPU classifier (reduced rate) -----------
  private particlesBusy = false;

  get classifierBusy(): boolean {
    return this.particlesBusy;
  }

  /** Copy the latest matter buffer into its staging buffer (classifier cadence). */
  encodeParticleReadback(encoder: GPUCommandEncoder): void {
    encoder.copyBufferToBuffer(
      this.buffers.particles[this.src],
      0,
      this.buffers.stagingParticles,
      0,
      this.buffers.particleCapacityBytes,
    );
  }

  /** Map the matter staging buffer and return a copy of the packed floats. */
  async pollParticles(): Promise<Float32Array | null> {
    if (this.particlesBusy) return null;
    this.particlesBusy = true;
    try {
      await this.buffers.stagingParticles.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(
        this.buffers.stagingParticles.getMappedRange().slice(0),
      );
      this.buffers.stagingParticles.unmap();
      return data;
    } catch {
      return null;
    } finally {
      this.particlesBusy = false;
    }
  }

  /** Upload classifier label ids (typeId | stable<<8) for the label color mode. */
  writeLabels(labels: Uint32Array<ArrayBuffer>): void {
    this.device.queue.writeBuffer(this.buffers.labels, 0, labels);
  }

  get n(): number {
    return this.params.n;
  }
}
