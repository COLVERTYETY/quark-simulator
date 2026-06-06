// Entropy histograms (Addendum B §B1.4). One invocation per matter particle bins
// into a speed histogram (Boltzmann S_v proxy) and a spatial occupancy grid
// (Shannon S_x proxy) via atomicAdd. Bin counts are read back at the throttle
// cadence and the host turns them into entropies. Buffers are zeroed by the host
// before each dispatch.

@group(0) @binding(0) var<storage, read> matter : array<Particle>;
@group(0) @binding(1) var<storage, read_write> speedHist : array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> gridHist : array<atomic<u32>>;
@group(0) @binding(3) var<uniform> uni : Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= uni.N) { return; }
  let p = matter[i];
  if (p.kind != KIND_MATTER) { return; }

  // Speed bin (reference scale = maxSpeed clamp).
  let speed = length(p.vel);
  let sref = max(uni.maxSpeed, 1e-3);
  let sb = uni.speedBins;
  var bin = u32(clamp(speed / sref, 0.0, 0.999) * f32(sb));
  if (bin >= sb) { bin = sb - 1u; }
  atomicAdd(&speedHist[bin], 1u);

  // Spatial occupancy cell.
  let g = uni.gridRes;
  let fx = clamp((p.pos.x + uni.boxHalfX) / (2.0 * uni.boxHalfX), 0.0, 0.999);
  let fy = clamp((p.pos.y + uni.boxHalfY) / (2.0 * uni.boxHalfY), 0.0, 0.999);
  let gx = u32(fx * f32(g));
  let gy = u32(fy * f32(g));
  atomicAdd(&gridHist[gy * g + gx], 1u);
}
