// Barnes-Hut build, reduce pass: aggregate one pyramid level from its children
// (M2M translation). Dispatched once per upper level (parent level read from a
// dynamic-offset uniform), one invocation per parent node. Children at level-1
// are already finalized (WebGPU inserts the inter-dispatch barrier within the
// pass). The dipole is re-expanded about the parent's center.

struct LevelParam { level : u32 };

@group(0) @binding(0) var<storage, read_write> nodes : array<vec4<f32>>;
@group(0) @binding(1) var<uniform> lp : LevelParam;
@group(0) @binding(2) var<uniform> uni : Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let level = lp.level;
  let pdim = uni.gridDim >> level;          // parent resolution
  let cdim = uni.gridDim >> (level - 1u);   // child resolution
  let pcells = pdim * pdim;
  let pc = gid.x;
  if (pc >= pcells) { return; }

  let pix = pc % pdim;
  let piy = pc / pdim;
  let pOff = levelOffset(uni, level);
  let cOff = levelOffset(uni, level - 1u);
  let pcenter = nodeCenter(uni, level, pix, piy);

  var q : f32 = 0.0;
  var p = vec2<f32>(0.0, 0.0);
  var cnt : f32 = 0.0;
  for (var dy : u32 = 0u; dy < 2u; dy = dy + 1u) {
    for (var dx : u32 = 0u; dx < 2u; dx = dx + 1u) {
      let cix = pix * 2u + dx;
      let ciy = piy * 2u + dy;
      let node = nodes[cOff + ciy * cdim + cix];
      let cq = node.x;
      let cp = vec2<f32>(node.y, node.z);
      let ccenter = nodeCenter(uni, level - 1u, cix, ciy);
      q = q + cq;
      p = p + cp + cq * (ccenter - pcenter);
      cnt = cnt + node.w;
    }
  }
  nodes[pOff + pc] = vec4<f32>(q, p.x, p.y, cnt);
}
