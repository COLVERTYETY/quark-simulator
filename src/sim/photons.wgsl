// Photon-update pass (Addendum A foundation, base §4.5/4.6 absorption + motion).
// Photons are straight-line movers (no force). Each photon: advances, then either
// gets absorbed by a nearby matter particle (claim via aux atomics) or hits the
// boundary (escape -> radiated, reflect, or periodic). Updated in place in the
// persistent photon pool buffer; only this invocation writes its own slot.

@group(0) @binding(0) var<storage, read_write> photons : array<Particle>;
@group(0) @binding(1) var<storage, read> matter : array<Particle>;
@group(0) @binding(2) var<storage, read_write> aux : Aux;
@group(0) @binding(3) var<uniform> uni : Uniforms;
@group(0) @binding(4) var<storage, read> cellStart : array<u32>;
@group(0) @binding(5) var<storage, read> cellCount : array<u32>;
@group(0) @binding(6) var<storage, read> sortedIdx : array<u32>;

// Try to absorb the photon into matter slot j. Returns true if claimed.
fn tryAbsorb(i : u32, j : u32, ph : Particle, pos : vec2<f32>) -> bool {
  let m = matter[j];
  if (m.kind != KIND_MATTER) { return false; }
  let matterR = uni.particleScale * (0.6 + 0.5 * sqrt(max(m.mass, 0.05)));
  let capture = matterR + uni.rCapture;
  let d = m.pos - pos;
  if (dot(d, d) >= capture * capture) { return false; }
  // Spin selection rule (§4.5 vertex constraint): a spin-±1 photon can only be
  // absorbed if it flips the fermion's spin consistently (opposite signs).
  if (uni.spinSelection != 0u && ph.spin * m.spin >= 0.0) { return false; }
  atomicAdd(&aux.absorbExcite[j], 1u);
  return true;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= uni.maxPhotons) { return; }

  var ph = photons[i];
  if (ph.kind != KIND_PHOTON) { return; } // empty slot, nothing to do

  var pos = ph.pos + ph.vel * uni.dt;

  // --- Absorption: first matter particle in visual contact claims the photon --
  // Capture distance tracks the particle's drawn radius (radiusFor in
  // render/particle.wgsl) plus a small reach (rCapture), so a photon only
  // vanishes when it actually overlaps a dot rather than in empty space.
  var claimed = false;
  if (uni.accel == 0u) {
    for (var j : u32 = 0u; j < uni.N; j = j + 1u) {
      if (tryAbsorb(i, j, ph, pos)) { claimed = true; break; }
    }
  } else {
    // Only matter in the photon's local cell neighborhood can be in contact;
    // capture distance is tiny relative to a cell, so a small radius suffices.
    let reach = uni.particleScale * 1.5 + uni.rCapture + 0.5;
    let nbR = i32(max(1u, u32(ceil(reach / uni.cellSize))));
    let cell = gridCellCoord(pos, uni);
    let dim = i32(uni.gridDim);
    let cx = i32(cell.x);
    let cy = i32(cell.y);
    for (var gy = cy - nbR; gy <= cy + nbR && !claimed; gy = gy + 1) {
      if (gy < 0 || gy >= dim) { continue; }
      for (var gx = cx - nbR; gx <= cx + nbR && !claimed; gx = gx + 1) {
        if (gx < 0 || gx >= dim) { continue; }
        let c = u32(gy) * uni.gridDim + u32(gx);
        let start = cellStart[c];
        let n = cellCount[c];
        for (var k : u32 = 0u; k < n; k = k + 1u) {
          if (tryAbsorb(i, sortedIdx[start + k], ph, pos)) { claimed = true; break; }
        }
      }
    }
  }
  if (claimed) {
    ph.kind = KIND_EMPTY;
    photons[i] = ph;
    return;
  }

  // --- Boundary handling (photon rule: reflect / escape / periodic) -----------
  let wallX = uni.boxHalfX;
  let wallY = uni.boxHalfY;
  var vel = ph.vel;

  if (uni.photonBoundary == BC_PERIODIC) {
    if (pos.x < -wallX) { pos.x = pos.x + 2.0 * wallX; }
    if (pos.x >  wallX) { pos.x = pos.x - 2.0 * wallX; }
    if (pos.y < -wallY) { pos.y = pos.y + 2.0 * wallY; }
    if (pos.y >  wallY) { pos.y = pos.y - 2.0 * wallY; }
  } else if (uni.photonBoundary == BC_ESCAPE) {
    if (pos.x < -wallX || pos.x > wallX || pos.y < -wallY || pos.y > wallY) {
      atomicAdd(&aux.radiated, u32(max(ph.energy, 0.0) * FX));
      ph.kind = KIND_EMPTY;
      photons[i] = ph;
      return;
    }
  } else {
    // Reflect (elastic; photons are massless so thermal == elastic here).
    if (pos.x < -wallX) { pos.x = -wallX; vel.x =  abs(vel.x); }
    if (pos.x >  wallX) { pos.x =  wallX; vel.x = -abs(vel.x); }
    if (pos.y < -wallY) { pos.y = -wallY; vel.y =  abs(vel.y); }
    if (pos.y >  wallY) { pos.y =  wallY; vel.y = -abs(vel.y); }
  }

  ph.pos = pos;
  ph.vel = vel;
  photons[i] = ph;
}
