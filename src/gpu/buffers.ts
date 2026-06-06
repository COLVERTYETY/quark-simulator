// GPU buffer allocation (spec §2.2, Addendum A/B). Matter lives in two ping-pong
// STORAGE|VERTEX buffers; photons live in their own persistent pool buffer; an
// aux atomics buffer carries emission/absorption/radiated counters; per-particle
// stats + histogram buffers feed the stats page.

import {
  GRID_MAX_CELLS,
  GRID_MAX_DIM,
  MAX_PARTICLES,
  MAX_PHOTONS,
  STATS,
  TREE_MAX_NODES,
} from "../state/constants";
import { PARTICLE_STRIDE } from "../state/particle";
import { UNIFORM_BYTES } from "../state/uniforms";

// Per-dispatch parameter block for the tree-reduce pass, addressed via a dynamic
// uniform offset (must be a multiple of minUniformBufferOffsetAlignment = 256).
export const LEVEL_PARAM_STRIDE = 256;
// Upper pyramid levels reduced bottom-up (gridDim/2 ... 1); log2(GRID_MAX_DIM).
export const MAX_UPPER_LEVELS = Math.round(Math.log2(GRID_MAX_DIM));

// Stats reduction output (readout buffer), in f32 slots:
export const READOUT_FLOATS = 16;
// 0 ke, 1 px, 2 py, 3 matterCount, 4 pe, 5 fCoulomb, 6 fColor, 7 fPauli,
// 8 fYukawa, 9 clusterCount, 10 photonCount, 11 radiated(delta), 12 escapedKE(delta),
// 13 photonEnergy, 14 internalEnergy, 15 leaked(delta)
// Slots 11/12/15 are per-readback deltas drained on the GPU; the host sums them.

// perParticleStats row (f32 per matter particle):
export const STATS_ROW_FLOATS = 8;
// 0 pe(full), 1 fCoulomb, 2 fColor, 3 fPauli, 4 fYukawa, 5 colorlessFlag, 6 ke, 7 _

// aux atomics (u32): header (4: emitCursor, radiated, escapedKE, leaked) + absorbExcite[MAX_PARTICLES]
export const AUX_HEADER_U32 = 4;
export const AUX_U32 = AUX_HEADER_U32 + MAX_PARTICLES;

export interface GpuBuffers {
  particles: [GPUBuffer, GPUBuffer];
  photons: GPUBuffer;
  uniform: GPUBuffer;
  aux: GPUBuffer;
  perParticleStats: GPUBuffer;
  speedHist: GPUBuffer;
  gridHist: GPUBuffer;
  /** Per-particle classifier label (typeId | stable<<8), read by the label color mode. */
  labels: GPUBuffer;
  /** Uniform-grid counting-sort cell list (finest level). */
  cellCount: GPUBuffer; // particles per finest cell (atomic during count)
  cellStart: GPUBuffer; // exclusive prefix sum of cellCount
  cellCursor: GPUBuffer; // running write offset per cell during scatter
  sortedIdx: GPUBuffer; // matter indices grouped by finest cell
  /** Barnes-Hut multipole pyramid: vec4 per node (Q, dipoleX, dipoleY, count). */
  treeNodes: GPUBuffer;
  /** Per-level reduce params (parent level index), addressed via dynamic offset. */
  levelParams: GPUBuffer;
  /** Reduction output (stats sums) written on the GPU. */
  readout: GPUBuffer;
  /** MAP_READ staging buffers. */
  staging: GPUBuffer; // readout
  stagingSpeed: GPUBuffer;
  stagingGrid: GPUBuffer;
  stagingParticles: GPUBuffer; // full matter readback for the classifier
  particleCapacityBytes: number;
}

export function createBuffers(device: GPUDevice): GpuBuffers {
  const particleCapacityBytes = MAX_PARTICLES * PARTICLE_STRIDE;

  const makeParticleBuffer = (label: string, count: number) =>
    device.createBuffer({
      label,
      size: count * PARTICLE_STRIDE,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.VERTEX |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });

  const particles: [GPUBuffer, GPUBuffer] = [
    makeParticleBuffer("particlesA", MAX_PARTICLES),
    makeParticleBuffer("particlesB", MAX_PARTICLES),
  ];

  const photons = makeParticleBuffer("photons", MAX_PHOTONS);

  const uniform = device.createBuffer({
    label: "uniforms",
    size: UNIFORM_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const aux = device.createBuffer({
    label: "aux-atomics",
    size: AUX_U32 * 4,
    usage:
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });

  const perParticleStats = device.createBuffer({
    label: "per-particle-stats",
    size: MAX_PARTICLES * STATS_ROW_FLOATS * 4,
    usage: GPUBufferUsage.STORAGE,
  });

  const speedHist = device.createBuffer({
    label: "speed-hist",
    size: STATS.speedBins * 4,
    usage:
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });

  const gridHist = device.createBuffer({
    label: "grid-hist",
    size: STATS.gridRes * STATS.gridRes * 4,
    usage:
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });

  const labels = device.createBuffer({
    label: "labels",
    size: MAX_PARTICLES * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  const cellBuffer = (label: string) =>
    device.createBuffer({
      label,
      size: GRID_MAX_CELLS * 4,
      usage: GPUBufferUsage.STORAGE,
    });
  const cellCount = cellBuffer("cell-count");
  const cellStart = cellBuffer("cell-start");
  const cellCursor = cellBuffer("cell-cursor");

  const sortedIdx = device.createBuffer({
    label: "sorted-idx",
    size: MAX_PARTICLES * 4,
    usage: GPUBufferUsage.STORAGE,
  });

  const treeNodes = device.createBuffer({
    label: "tree-nodes",
    size: TREE_MAX_NODES * 4 * 4, // vec4<f32> per node
    usage: GPUBufferUsage.STORAGE,
  });

  // One 256-byte-aligned entry per upper level; entry i holds the parent level
  // index (i + 1). Static for the lifetime of the device.
  const levelParams = device.createBuffer({
    label: "level-params",
    size: MAX_UPPER_LEVELS * LEVEL_PARAM_STRIDE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const lp = new Uint32Array(LEVEL_PARAM_STRIDE / 4);
  for (let i = 0; i < MAX_UPPER_LEVELS; i++) {
    lp[0] = i + 1;
    device.queue.writeBuffer(levelParams, i * LEVEL_PARAM_STRIDE, lp);
  }

  const readout = device.createBuffer({
    label: "readout",
    size: READOUT_FLOATS * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });

  const staging = device.createBuffer({
    label: "readout-staging",
    size: READOUT_FLOATS * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const stagingSpeed = device.createBuffer({
    label: "speed-staging",
    size: STATS.speedBins * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const stagingGrid = device.createBuffer({
    label: "grid-staging",
    size: STATS.gridRes * STATS.gridRes * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const stagingParticles = device.createBuffer({
    label: "particles-staging",
    size: particleCapacityBytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  return {
    particles,
    photons,
    uniform,
    aux,
    perParticleStats,
    speedHist,
    gridHist,
    labels,
    cellCount,
    cellStart,
    cellCursor,
    sortedIdx,
    treeNodes,
    levelParams,
    readout,
    staging,
    stagingSpeed,
    stagingGrid,
    stagingParticles,
    particleCapacityBytes,
  };
}
