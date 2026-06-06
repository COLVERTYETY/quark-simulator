// Uniform-grid build, pass 1/4: zero the active finest-level cell counters.
// One invocation per finest cell. Only the live gridDim^2 range is touched; the
// rest of the GRID_MAX_CELLS allocation is never read.

@group(0) @binding(0) var<storage, read_write> cellCount : array<u32>;
@group(0) @binding(1) var<storage, read_write> cellCursor : array<u32>;
@group(0) @binding(2) var<uniform> uni : Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = gid.x;
  let cells = uni.gridDim * uni.gridDim;
  if (c >= cells) { return; }
  cellCount[c] = 0u;
  cellCursor[c] = 0u;
}
