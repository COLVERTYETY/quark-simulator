// Photon glyph render (base §5.4). A second instanced draw over the persistent
// photon pool buffer. Photons are drawn as velocity-aligned capsule streaks
// (length scales with speed, like a light trail); energy maps to a spectral hue.
// Inactive pool slots are discarded. Additive blending so they read as bright.

@group(0) @binding(0) var<uniform> uni : Uniforms;
@group(0) @binding(1) var<storage, read> photons : array<Particle>;

struct VSOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) local : vec2<f32>,                 // world-space local: x along axis, y across
  @location(1) rgb : vec3<f32>,
  @location(2) @interpolate(flat) kill : u32,
  @location(3) @interpolate(flat) dims : vec2<f32>, // (halfLen, halfW)
};

@vertex
fn vs(
  @builtin(vertex_index) vi : u32,
  @builtin(instance_index) ii : u32,
) -> VSOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
  );
  let p = photons[ii];
  let corner = corners[vi];

  // Orientation along velocity; safe fallback if (nearly) stationary.
  let speed = length(p.vel);
  var fwd = vec2<f32>(1.0, 0.0);
  if (speed > 1e-4) { fwd = p.vel / speed; }
  let perp = vec2<f32>(-fwd.y, fwd.x);

  let halfW = uni.particleScale * 0.18;
  // Streak length grows with how far the photon travels per step.
  let halfLen = clamp(speed * uni.dt * 1.5, halfW * 1.5, uni.particleScale * 3.0);

  let world = p.pos + fwd * (corner.x * halfLen) + perp * (corner.y * halfW);

  var out : VSOut;
  out.clip = vec4<f32>(worldToClip(world, uni), 0.0, 1.0);
  out.local = vec2<f32>(corner.x * halfLen, corner.y * halfW);
  out.rgb = energyToRgb(p.energy, uni.energyGap, f32(uni.maxExcite));
  out.kill = select(1u, 0u, p.kind == KIND_PHOTON);
  out.dims = vec2<f32>(halfLen, halfW);
  return out;
}

@fragment
fn fs(in : VSOut) -> @location(0) vec4<f32> {
  if (in.kill == 1u) { discard; }
  // Capsule SDF: distance from the central segment, radius = halfW.
  let halfLen = in.dims.x;
  let halfW = in.dims.y;
  let segHalf = max(halfLen - halfW, 0.0);
  let q = vec2<f32>(abs(in.local.x) - segHalf, in.local.y);
  let d = length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - halfW;
  // Bright core along the spine, soft glow toward the edge.
  let core = 1.0 - smoothstep(-halfW * 0.6, 0.0, d);
  let glow = (1.0 - smoothstep(-halfW, halfW * 0.5, d)) * 0.45;
  let a = clamp(core + glow, 0.0, 1.0);
  if (a < 0.01) { discard; }
  return vec4<f32>(in.rgb * a, a);
}
