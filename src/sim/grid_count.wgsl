// Uniform-grid build, pass 2/4: count matter particles per finest cell.
// One invocation per matter slot; atomicAdd into the particle's cell bucket.

@group(0) @binding(0) var<storage, read> matter : array<Particle>;
@group(0) @binding(1) var<storage, read_write> cellCount : array<atomic<u32>>;
@group(0) @binding(2) var<uniform> uni : Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= uni.N) { return; }
  let p = matter[i];
  if (p.kind != KIND_MATTER) { return; }
  atomicAdd(&cellCount[gridCellIndex(p.pos, uni)], 1u);
}
