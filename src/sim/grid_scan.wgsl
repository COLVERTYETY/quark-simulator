// Uniform-grid build, pass 3/4: exclusive prefix sum of the cell counts into
// cell-start offsets. Single invocation over gridDim^2 <= GRID_MAX_CELLS (4096)
// cells; trivial cost at the once-per-step cadence. (A multi-block scan would be
// the upgrade if GRID_MAX_DIM ever grows past 64.)

@group(0) @binding(0) var<storage, read> cellCount : array<u32>;
@group(0) @binding(1) var<storage, read_write> cellStart : array<u32>;
@group(0) @binding(2) var<uniform> uni : Uniforms;

@compute @workgroup_size(1)
fn main() {
  let cells = uni.gridDim * uni.gridDim;
  var acc : u32 = 0u;
  for (var c : u32 = 0u; c < cells; c = c + 1u) {
    cellStart[c] = acc;
    acc = acc + cellCount[c];
  }
}
