// Sim/render uniform buffer (spec §2.2, Addendum A/B). One buffer shared by all
// compute kernels and the render pipelines.
//
// WGSL uniform layout (must match the `Uniforms` struct in shaderChunks.ts):
//   0  camPan.x        12 eps            24 rCapture        36 spinSelection(u32)
//   1  camPan.y        13 damping        25 emitProb        37 gridDim (u32)
//   2  camZoom         14 maxSpeed       26 energyGap       38 cellSize
//   3  aspect          15 particleScale  27 maxExcite (u32) 39 gridOrigin
//   4  dt              16 N (u32)        28 maxPhotons(u32) 40 numLevels (u32)
//   5  kE              17 colorMode(u32) 29 hostRangeR(u32) 41 theta
//   6  kColor          18 yukawaOn(u32)  30 matterBoundary  42 accel (u32)
//   7  rColor          19 flags (u32)    31 photonBoundary  43 _padB
//   8  kYuk            20 time           32 restitution     44 _padC
//   9  r0              21 boxHalfX       33 gridRes (u32)   45 _padD
//   10 kPauli          22 boxHalfY       34 speedBins (u32) 46 _padE
//   11 rPauli          23 cSim           35 frameSeed (u32) 47 _padF
// -> 48 f32 = 192 bytes (16-byte multiple).

import {
  BOUNDARY_CODE,
  BOX_SIZE,
  DEFAULT_FORCES,
  DEFAULT_PHOTONS,
  GRID_MAX_DIM,
  MAX_PHOTONS,
  OVERLAY_FLAGS,
  PHOTON_HOST_RANGE,
  STATS,
  type BoundaryRule,
} from "./constants";

export const UNIFORM_FLOATS = 48;
export const UNIFORM_BYTES = UNIFORM_FLOATS * 4; // 192

const enum U {
  CamPanX = 0,
  CamPanY = 1,
  CamZoom = 2,
  Aspect = 3,
  Dt = 4,
  KE = 5,
  KColor = 6,
  RColor = 7,
  KYuk = 8,
  R0 = 9,
  KPauli = 10,
  RPauli = 11,
  Eps = 12,
  Damping = 13,
  MaxSpeed = 14,
  ParticleScale = 15,
  N = 16,
  ColorMode = 17,
  YukawaOn = 18,
  Flags = 19,
  Time = 20,
  BoxHalfX = 21,
  BoxHalfY = 22,
  CSim = 23,
  RCapture = 24,
  EmitProb = 25,
  EnergyGap = 26,
  MaxExcite = 27,
  MaxPhotons = 28,
  HostRangeR = 29,
  MatterBoundary = 30,
  PhotonBoundary = 31,
  Restitution = 32,
  GridRes = 33,
  SpeedBins = 34,
  FrameSeed = 35,
  SpinSelection = 36,
  GridDim = 37,
  CellSize = 38,
  GridOrigin = 39,
  NumLevels = 40,
  Theta = 41,
  Accel = 42,
}

export class Params {
  // Camera
  camPan: [number, number] = [0, 0];
  camZoom = 0.018;
  aspect = 1;

  // Integration
  baseDt: number = DEFAULT_FORCES.baseDt;
  simSpeed: number = DEFAULT_FORCES.simSpeed;

  // Forces
  kE: number = DEFAULT_FORCES.kE;
  kColor: number = DEFAULT_FORCES.kColor;
  rColor: number = DEFAULT_FORCES.rColor;
  kYuk: number = DEFAULT_FORCES.kYuk;
  yukawaOn: boolean = DEFAULT_FORCES.yukawaOn;
  r0 = DEFAULT_FORCES.r0;
  kPauli = DEFAULT_FORCES.kPauli;
  rPauli = DEFAULT_FORCES.rPauli;
  eps = DEFAULT_FORCES.eps;
  damping = DEFAULT_FORCES.damping; // global damping (debug/quench only, default 0)
  maxSpeed = DEFAULT_FORCES.maxSpeed;
  particleScale = DEFAULT_FORCES.particleScale;

  // Counts / modes
  n = 0; // matter count
  colorMode = 0;
  flags = OVERLAY_FLAGS.particles | OVERLAY_FLAGS.photons | OVERLAY_FLAGS.labels;
  time = 0;
  boxHalfY = BOX_SIZE / 2;
  boxHalfX = BOX_SIZE / 2;

  // Photons (Addendum A foundation)
  cSim = DEFAULT_PHOTONS.cSim;
  rCapture = DEFAULT_PHOTONS.rCapture;
  emitProb = DEFAULT_PHOTONS.emitProb;
  energyGap = DEFAULT_PHOTONS.energyGap;
  maxExcite = DEFAULT_PHOTONS.maxExcite;
  maxPhotons = MAX_PHOTONS;
  hostRangeR = PHOTON_HOST_RANGE;
  // Spin selection rule at the §4.5 emit/absorb vertex (angular-momentum
  // constraint, not a force). On by default for the live sim.
  spinSelection = true;

  // Boundaries (Addendum B §B2)
  matterBoundary: BoundaryRule = DEFAULT_PHOTONS.matterBoundary;
  photonBoundary: BoundaryRule = DEFAULT_PHOTONS.photonBoundary;
  restitution = DEFAULT_PHOTONS.restitution;

  // Performance / acceleration structure (Barnes-Hut + uniform grid).
  // accel=true switches the force/photon kernels from the O(N^2) all-pairs loop
  // to the grid (short-range) + multipole treecode (long-range Coulomb) path.
  accel = true;
  theta = 0.7; // Barnes-Hut opening angle; smaller = more accurate, slower.
  // Derived from the box + rColor each pack(); see computeGrid().
  gridDim = GRID_MAX_DIM;
  cellSize = 1;
  gridOrigin = -BOX_SIZE / 2;
  numLevels = 1;

  // Stats
  gridRes = STATS.gridRes;
  speedBins = STATS.speedBins;
  private frameSeed = 1;

  private readonly buffer = new ArrayBuffer(UNIFORM_BYTES);
  private readonly f32 = new Float32Array(this.buffer);
  private readonly u32 = new Uint32Array(this.buffer);

  /**
   * Recompute the accel-domain grid from the current box + rColor. The domain is
   * a square (side = 2*max(boxHalfX, boxHalfY)) centered at the origin so it
   * always contains the box. The finest cell targets ~rColor; gridDim is the
   * smallest power of two that keeps the cell near that target, capped at
   * GRID_MAX_DIM so the finest level fits a single-workgroup prefix scan.
   */
  computeGrid(): void {
    const half = Math.max(this.boxHalfX, this.boxHalfY);
    const side = 2 * half;
    const target = Math.max(this.rColor, 1e-3);
    let dim = 4;
    while (dim < side / target && dim < GRID_MAX_DIM) dim <<= 1;
    this.gridDim = Math.max(4, Math.min(GRID_MAX_DIM, dim));
    this.cellSize = side / this.gridDim;
    this.gridOrigin = -half;
    this.numLevels = Math.round(Math.log2(this.gridDim)) + 1;
  }

  /** Serialize current values into the host-side ArrayBuffer view. */
  pack(): ArrayBuffer {
    this.computeGrid();
    const f = this.f32;
    const u = this.u32;
    f[U.CamPanX] = this.camPan[0];
    f[U.CamPanY] = this.camPan[1];
    f[U.CamZoom] = this.camZoom;
    f[U.Aspect] = this.aspect;
    f[U.Dt] = this.baseDt * this.simSpeed;
    f[U.KE] = this.kE;
    f[U.KColor] = this.kColor;
    f[U.RColor] = this.rColor;
    f[U.KYuk] = this.kYuk;
    f[U.R0] = this.r0;
    f[U.KPauli] = this.kPauli;
    f[U.RPauli] = this.rPauli;
    f[U.Eps] = this.eps;
    f[U.Damping] = this.damping;
    f[U.MaxSpeed] = this.maxSpeed;
    f[U.ParticleScale] = this.particleScale;
    u[U.N] = this.n;
    u[U.ColorMode] = this.colorMode;
    u[U.YukawaOn] = this.yukawaOn ? 1 : 0;
    u[U.Flags] = this.flags;
    f[U.Time] = this.time;
    f[U.BoxHalfX] = this.boxHalfX;
    f[U.BoxHalfY] = this.boxHalfY;
    f[U.CSim] = this.cSim;
    f[U.RCapture] = this.rCapture;
    f[U.EmitProb] = this.emitProb;
    f[U.EnergyGap] = this.energyGap;
    u[U.MaxExcite] = this.maxExcite;
    u[U.MaxPhotons] = this.maxPhotons;
    u[U.HostRangeR] = this.hostRangeR;
    u[U.MatterBoundary] = BOUNDARY_CODE[this.matterBoundary];
    u[U.PhotonBoundary] = BOUNDARY_CODE[this.photonBoundary];
    f[U.Restitution] = this.restitution;
    u[U.GridRes] = this.gridRes;
    u[U.SpeedBins] = this.speedBins;
    u[U.FrameSeed] = this.frameSeed >>> 0;
    this.frameSeed = (this.frameSeed * 1664525 + 1013904223) >>> 0;
    u[U.SpinSelection] = this.spinSelection ? 1 : 0;
    u[U.GridDim] = this.gridDim;
    f[U.CellSize] = this.cellSize;
    f[U.GridOrigin] = this.gridOrigin;
    u[U.NumLevels] = this.numLevels;
    f[U.Theta] = this.theta;
    u[U.Accel] = this.accel ? 1 : 0;
    return this.buffer;
  }

  /**
   * Reset the emission-RNG stream to a deterministic start (benchmark seeds).
   * `frameSeed` is the only stochastic source the GPU kernels read; pinning it
   * lets each headless run reproduce an independent realization.
   */
  resetSeed(seed: number): void {
    this.frameSeed = (seed >>> 0) || 1;
  }

  setOverlay(flag: number, on: boolean): void {
    if (on) this.flags |= flag;
    else this.flags &= ~flag;
  }

  hasOverlay(flag: number): boolean {
    return (this.flags & flag) !== 0;
  }
}
