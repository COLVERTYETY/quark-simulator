// Force + integrate compute kernel (spec §4, Addendum A/B). One invocation per
// matter slot. Two force paths, selected by uni.accel:
//   accel == 0: the original O(N^2) all-pairs loop (exact; used for small scenes
//               and as a correctness reference).
//   accel == 1: uniform-grid neighborhood for the short-range forces (color /
//               Pauli / Yukawa + the cluster stat) plus a Barnes-Hut multipole
//               treecode for long-range Coulomb (near leaves direct-summed with
//               the exact softened kernel, far nodes via monopole + dipole).
// Both paths feed the same accumulators, then semi-implicit Euler integrates.
//
// Beyond forces it also: applies photon absorption queued in `aux` by the photon
// pass (excite++ / spin flip), probabilistically emits photons, writes a
// per-particle stats row for the reduction, and applies the per-class boundary
// rule with edge dissipation (Addendum B §B3).
//
// Sign convention: `f` is the scalar force along r-hat (unit vector i -> j).
// Positive f means attraction toward j; negative means repulsion.

@group(0) @binding(0) var<storage, read> pin : array<Particle>;
@group(0) @binding(1) var<storage, read_write> pout : array<Particle>;
@group(0) @binding(2) var<uniform> uni : Uniforms;
@group(0) @binding(3) var<storage, read_write> aux : Aux;
@group(0) @binding(4) var<storage, read_write> photons : array<Particle>;
@group(0) @binding(5) var<storage, read_write> stats : array<f32>;
@group(0) @binding(6) var<storage, read> cellStart : array<u32>;
@group(0) @binding(7) var<storage, read> sortedIdx : array<u32>;
@group(0) @binding(8) var<storage, read> treeNodes : array<vec4<f32>>;
// NOTE: per-cell counts come from treeNodes[cell].w (level-0 node), avoiding a
// 9th storage binding so the kernel stays within the portable 8-per-stage limit.

// Accumulators shared between the force paths, written via these module-scope
// vars so the two paths stay readable. (WGSL has no out-params for structs.)
var<private> g_force : vec2<f32>;
var<private> g_peFull : f32;
var<private> g_fCoulomb : f32;
var<private> g_fColor : f32;
var<private> g_fPauli : f32;
var<private> g_fYukawa : f32;
var<private> g_colorSum : vec2<f32>;
var<private> g_nearCount : u32;

// One short-range pair (color + Yukawa + Pauli). Coulomb is handled separately
// (brute path inline, accel path by the tree) to avoid double counting.
fn shortRangePair(me : Particle, other : Particle, meColorMag : f32) {
  let d = other.pos - me.pos;
  let r2 = dot(d, d) + 1e-6;
  let r = sqrt(r2);
  let rhat = d / r;
  var f : f32 = 0.0;

  let colorAlign = dot(me.color, other.color);
  let wColor = exp(-r / uni.rColor);
  let fcol = uni.kColor * (-colorAlign) * wColor;
  f += fcol;
  g_fColor += abs(fcol);
  g_peFull += -uni.kColor * (-colorAlign) * uni.rColor * wColor;
  if (r < uni.rColor) {
    g_colorSum += other.color;
    g_nearCount += 1u;
  }

  if (uni.yukawaOn != 0u) {
    let otherColorMag = length(other.color);
    if (me.mass > 0.0 && other.mass > 0.0 &&
        meColorMag < 0.15 && otherColorMag < 0.15) {
      let fy = uni.kYuk * exp(-r / uni.r0) / r;
      f += fy;
      g_fYukawa += abs(fy);
      g_peFull += -uni.kYuk * uni.r0 * exp(-r / uni.r0);
    }
  }

  if (r < uni.rPauli &&
      abs(me.spin - other.spin) < 0.01 &&
      abs(me.charge - other.charge) < 0.01) {
    let fp = -uni.kPauli / (r2 + uni.eps * uni.eps);
    f += fp;
    g_fPauli += abs(fp);
    g_peFull += uni.kPauli / sqrt(r2 + uni.eps * uni.eps);
  }

  g_force += f * rhat;
}

// Exact softened Coulomb for one near pair (matches the brute-force kernel).
fn coulombPair(me : Particle, other : Particle) {
  let d = other.pos - me.pos;
  let r2 = dot(d, d) + 1e-6;
  let eps2 = uni.eps * uni.eps;
  let fc = -uni.kE * me.charge * other.charge / (r2 + eps2);
  g_fCoulomb += abs(fc);
  g_peFull += uni.kE * me.charge * other.charge / sqrt(r2 + eps2);
  g_force += fc * (d / sqrt(r2));
}

// Far-field Coulomb from a tree node (monopole + dipole about its center).
fn coulombMultipole(me : Particle, center : vec2<f32>, q : f32, dipole : vec2<f32>) {
  let R = me.pos - center;
  let dist2 = dot(R, R);
  let invR = inverseSqrt(dist2);
  let invR2 = invR * invR;
  let invR3 = invR2 * invR;
  let invR5 = invR3 * invR2;
  let RdotP = dot(R, dipole);
  let fv = uni.kE * me.charge *
    (q * R * invR3 - dipole * invR3 + 3.0 * RdotP * R * invR5);
  g_force += fv;
  g_fCoulomb += length(fv);
  g_peFull += uni.kE * me.charge * (q * invR + RdotP * invR3);
}

// Barnes-Hut traversal: walk the multipole pyramid from the root, accepting
// nodes that pass the opening-angle test, direct-summing near leaves.
fn coulombTree(i : u32, me : Particle) {
  // Stack of packed nodes: level<<24 | iy<<12 | ix.
  var stack : array<u32, 64>;
  var sp : u32 = 0u;
  stack[0] = ((uni.numLevels - 1u) << 24u); // root: level=numLevels-1, ix=iy=0
  sp = 1u;

  loop {
    if (sp == 0u) { break; }
    sp = sp - 1u;
    let packed = stack[sp];
    let level = packed >> 24u;
    let iy = (packed >> 12u) & 0xFFFu;
    let ix = packed & 0xFFFu;

    let dim = uni.gridDim >> level;
    let nodeIdx = levelOffset(uni, level) + iy * dim + ix;
    let node = treeNodes[nodeIdx];
    let cnt = node.w;
    if (cnt < 0.5) { continue; } // empty region

    let center = nodeCenter(uni, level, ix, iy);
    let dist = length(me.pos - center);
    let size = uni.cellSize * f32(1u << level);

    if (dist > 0.0 && size < uni.theta * dist) {
      // Far enough: use the node's monopole + dipole.
      coulombMultipole(me, center, node.x, vec2<f32>(node.y, node.z));
    } else if (level == 0u) {
      // Near leaf: exact pairwise over the cell's matter (count = node.w).
      let start = cellStart[nodeIdx];
      let n = u32(cnt);
      for (var k : u32 = 0u; k < n; k = k + 1u) {
        let j = sortedIdx[start + k];
        if (j == i) { continue; }
        coulombPair(me, pin[j]);
      }
    } else if (sp + 4u <= 64u) {
      // Open: push the four children.
      let cl = level - 1u;
      for (var dy : u32 = 0u; dy < 2u; dy = dy + 1u) {
        for (var dx : u32 = 0u; dx < 2u; dx = dx + 1u) {
          stack[sp] = (cl << 24u) | (((iy * 2u + dy) & 0xFFFu) << 12u) | ((ix * 2u + dx) & 0xFFFu);
          sp = sp + 1u;
        }
      }
    }
  }
}

// Short-range forces over the local cell neighborhood (accel path). The radius
// captures ~3*rColor so the exponential color tail is not abruptly clipped.
fn shortRangeGrid(i : u32, me : Particle, meColorMag : f32) {
  let myCell = gridCellCoord(me.pos, uni);
  let reach = 3.0 * uni.rColor;
  let nbR = i32(max(1u, u32(ceil(reach / uni.cellSize))));
  let dim = i32(uni.gridDim);
  let cx = i32(myCell.x);
  let cy = i32(myCell.y);

  for (var gy = cy - nbR; gy <= cy + nbR; gy = gy + 1) {
    if (gy < 0 || gy >= dim) { continue; }
    for (var gx = cx - nbR; gx <= cx + nbR; gx = gx + 1) {
      if (gx < 0 || gx >= dim) { continue; }
      let c = u32(gy) * uni.gridDim + u32(gx);
      let start = cellStart[c];
      let n = u32(treeNodes[c].w);
      for (var k : u32 = 0u; k < n; k = k + 1u) {
        let j = sortedIdx[start + k];
        if (j == i) { continue; }
        shortRangePair(me, pin[j], meColorMag);
      }
    }
  }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= uni.N) { return; }

  var me = pin[i];

  // Inactive (escaped) slots: pass through untouched, contribute nothing.
  if (me.kind != KIND_MATTER) {
    pout[i] = me;
    let base0 = i * 8u;
    for (var k : u32 = 0u; k < 8u; k = k + 1u) { stats[base0 + k] = 0.0; }
    return;
  }

  let meColorMag = length(me.color);

  g_force = vec2<f32>(0.0, 0.0);
  g_peFull = 0.0;
  g_fCoulomb = 0.0;
  g_fColor = 0.0;
  g_fPauli = 0.0;
  g_fYukawa = 0.0;
  g_colorSum = me.color;
  g_nearCount = 0u;

  if (uni.accel == 0u) {
    // Brute-force O(N^2) reference path.
    for (var j : u32 = 0u; j < uni.N; j = j + 1u) {
      if (j == i) { continue; }
      let other = pin[j];
      if (other.kind != KIND_MATTER) { continue; }
      coulombPair(me, other);
      shortRangePair(me, other, meColorMag);
    }
  } else {
    // Grid (short-range) + Barnes-Hut tree (long-range Coulomb).
    shortRangeGrid(i, me, meColorMag);
    coulombTree(i, me);
  }

  let force = g_force;
  var peFull = g_peFull;
  let fCoulomb = g_fCoulomb;
  let fColor = g_fColor;
  let fPauli = g_fPauli;
  let fYukawa = g_fYukawa;
  let colorSum = g_colorSum;
  let nearCount = g_nearCount;

  // --- Integrate (semi-implicit Euler) ---------------------------------------
  let m = max(me.mass, 1e-3);
  var vel = me.vel + (force / m) * uni.dt;

  // Photon absorption (queued by the photon pass): energy enters the internal
  // excite reservoir, not kinetic energy. Temperature-independent so re-emission
  // works even in a cold, collapsed blob.
  let nAbs = atomicLoad(&aux.absorbExcite[i]);
  if (nAbs > 0u) {
    let before = me.excite;
    me.excite = min(me.excite + f32(nAbs), f32(uni.maxExcite));
    // Energy the excite cap couldn't store doesn't just vanish: bank it in the
    // `leaked` counter so the conservation plot's totalEnergy stays flat.
    let lost = f32(nAbs) - (me.excite - before);
    if (lost > 0.0) { atomicAdd(&aux.leaked, u32(lost * uni.energyGap * FX)); }
    // Spin selection: absorbing a photon flips the fermion's spin (the photon
    // pass already gated absorption to spin-opposite photons). One flip per
    // step regardless of count keeps the state in ±0.5.
    if (uni.spinSelection != 0u) { me.spin = -me.spin; }
  }

  // Photon emission: drain one excite level into a photon of energyGap. No KE
  // gate or recoil — the energy comes from the reservoir (excite * energyGap),
  // which the reduction counts as internal energy for the conservation plot.
  if (me.excite >= 1.0) {
    let pr = clamp(uni.emitProb * uni.dt, 0.0, 1.0);
    let roll = rng01(i, uni.frameSeed);
    if (roll < pr) {
      me.excite = me.excite - 1.0;
      let kernelRange = max(uni.maxPhotons - uni.hostRangeR, 1u);
      let slot = uni.hostRangeR + (atomicAdd(&aux.emitCursor, 1u) % kernelRange);
      let ang = rng01(i, uni.frameSeed ^ 0x9e37u) * 2.0 * PI;
      let dir = vec2<f32>(cos(ang), sin(ang));
      // Spawn just outside the emitter's own capture radius so the photon pass
      // (which advances ~cSim*dt < captureDist per step) can't instantly
      // re-absorb it into the emitter. Avoids the emit->reabsorb stall.
      let selfR = uni.particleScale * (0.6 + 0.5 * sqrt(max(me.mass, 0.05)));
      let spawnOffset = selfR + uni.rCapture + 0.6;
      var photon : Particle;
      photon.pos = me.pos + dir * spawnOffset;
      photon.vel = dir * uni.cSim;
      photon.color = vec2<f32>(0.0, 0.0);
      photon.charge = 0.0;
      photon.mass = 0.0;
      // Spin selection: the emitted photon carries the unit of spin the emitter
      // sheds, and the emitter's spin flips. Without the rule, spin is random.
      var emitSpin = select(-1.0, 1.0, rng01(i, uni.frameSeed ^ 0x2bd1u) > 0.5);
      if (uni.spinSelection != 0u) {
        emitSpin = select(-1.0, 1.0, me.spin >= 0.0);
        me.spin = -me.spin;
      }
      photon.spin = emitSpin;
      photon.excite = 0.0;
      photon.energy = uni.energyGap;
      photon.kind = KIND_PHOTON;
      // If the ring wrapped onto a still-live photon, account its energy before
      // clobbering it so the overwrite doesn't silently break conservation.
      let occupant = photons[slot];
      if (occupant.kind == KIND_PHOTON) {
        atomicAdd(&aux.leaked, u32(max(occupant.energy, 0.0) * FX));
      }
      photons[slot] = photon;
    }
  }

  // Optional global damping — debug/quench only, defaults to 0 (Addendum B §B3).
  vel = vel * (1.0 - uni.damping);

  let speed = length(vel);
  if (speed > uni.maxSpeed) {
    vel = vel * (uni.maxSpeed / speed);
  }
  var pos = me.pos + vel * uni.dt;

  // --- Boundary (per-class matter rule) --------------------------------------
  let wallX = uni.boxHalfX;
  let wallY = uni.boxHalfY;
  let rule = uni.matterBoundary;
  if (rule == BC_PERIODIC) {
    if (pos.x < -wallX) { pos.x = pos.x + 2.0 * wallX; }
    if (pos.x >  wallX) { pos.x = pos.x - 2.0 * wallX; }
    if (pos.y < -wallY) { pos.y = pos.y + 2.0 * wallY; }
    if (pos.y >  wallY) { pos.y = pos.y - 2.0 * wallY; }
  } else if (rule == BC_ESCAPE) {
    if (pos.x < -wallX || pos.x > wallX || pos.y < -wallY || pos.y > wallY) {
      atomicAdd(&aux.escapedKE, u32(0.5 * m * dot(vel, vel) * FX));
      me.kind = KIND_EMPTY;
    }
  } else {
    // reflect (elastic) or reflectThermal (inelastic edge dissipation).
    let rest = select(1.0, uni.restitution, rule == BC_THERMAL);
    if (pos.x < -wallX) { pos.x = -wallX; vel.x =  abs(vel.x) * rest; }
    if (pos.x >  wallX) { pos.x =  wallX; vel.x = -abs(vel.x) * rest; }
    if (pos.y < -wallY) { pos.y = -wallY; vel.y =  abs(vel.y) * rest; }
    if (pos.y >  wallY) { pos.y =  wallY; vel.y = -abs(vel.y) * rest; }
  }

  me.vel = vel;
  me.pos = pos;
  pout[i] = me;

  // --- Stats row -------------------------------------------------------------
  let localColor = length(colorSum);
  let cluster = select(0.0, 1.0, nearCount >= 2u && localColor < 0.4);
  let base = i * 8u;
  stats[base + 0u] = peFull;
  stats[base + 1u] = fCoulomb;
  stats[base + 2u] = fColor;
  stats[base + 3u] = fPauli;
  stats[base + 4u] = fYukawa;
  stats[base + 5u] = cluster;
  stats[base + 6u] = select(0.0, 0.5 * m * dot(vel, vel), me.kind == KIND_MATTER);
  stats[base + 7u] = 0.0;
}
