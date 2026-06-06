// Uniform-grid build, pass 4/4: scatter matter indices into the sorted list,
// grouped by finest cell. Each particle claims a slot via an atomic per-cell
// cursor added to its cell's start offset (counting sort).

@group(0) @binding(0) var<storage, read> matter : array<Particle>;
@group(0) @binding(1) var<storage, read> cellStart : array<u32>;
@group(0) @binding(2) var<storage, read_write> cellCursor : array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sortedIdx : array<u32>;
@group(0) @binding(4) var<uniform> uni : Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= uni.N) { return; }
  let p = matter[i];
  if (p.kind != KIND_MATTER) { return; }
  let c = gridCellIndex(p.pos, uni);
  let slot = cellStart[c] + atomicAdd(&cellCursor[c], 1u);
  sortedIdx[slot] = i;
}
