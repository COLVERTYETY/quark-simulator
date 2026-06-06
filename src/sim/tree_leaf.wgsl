// Barnes-Hut build, leaf pass: compute the level-0 multipole moments. One
// invocation per finest cell sums the matter charges it holds (via the sorted
// cell list) into a monopole Q and a dipole P taken about the cell's geometric
// center. Stored as vec4(Q, P.x, P.y, count). Level-0 node index == cell index.

@group(0) @binding(0) var<storage, read> matter : array<Particle>;
@group(0) @binding(1) var<storage, read> cellStart : array<u32>;
@group(0) @binding(2) var<storage, read> cellCount : array<u32>;
@group(0) @binding(3) var<storage, read> sortedIdx : array<u32>;
@group(0) @binding(4) var<storage, read_write> nodes : array<vec4<f32>>;
@group(0) @binding(5) var<uniform> uni : Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let cells = uni.gridDim * uni.gridDim;
  let c = gid.x;
  if (c >= cells) { return; }

  let ix = c % uni.gridDim;
  let iy = c / uni.gridDim;
  let center = nodeCenter(uni, 0u, ix, iy);

  let start = cellStart[c];
  let cnt = cellCount[c];
  var q : f32 = 0.0;
  var p = vec2<f32>(0.0, 0.0);
  for (var k : u32 = 0u; k < cnt; k = k + 1u) {
    let m = matter[sortedIdx[start + k]];
    q = q + m.charge;
    p = p + m.charge * (m.pos - center);
  }
  nodes[c] = vec4<f32>(q, p.x, p.y, f32(cnt));
}
