// Instanced SDF particle render (spec §5). One unit quad, instanced N times,
// indexed into the particle storage buffer via @builtin(instance_index) so the
// same buffer the compute kernel wrote feeds the vertex stage with zero readback.

@group(0) @binding(0) var<uniform> uni : Uniforms;
@group(0) @binding(1) var<storage, read> particles : array<Particle>;
// Classifier output: per-particle (typeId | stable<<8). Used by the label mode.
@group(0) @binding(2) var<storage, read> labels : array<u32>;

// labelColor() and colorFor() live in COMMON_WGSL (shaderChunks.ts) so the dots
// and the metaball blobs share exactly the same color logic and legend.

struct VSOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) localUV : vec2<f32>,   // quad corner in [-1, 1]
  @location(1) rgb : vec3<f32>,
  @location(2) @interpolate(flat) kill : u32,  // 1 for non-matter (escaped) slots
};

fn radiusFor(p : Particle) -> f32 {
  // Base radius in world units, gently scaled by mass so heavier particles read
  // as larger. Massless carriers (none in v1) would fall back to the base size.
  let m = max(p.mass, 0.05);
  return uni.particleScale * (0.6 + 0.5 * sqrt(m));
}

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
  let p = particles[ii];
  let corner = corners[vi];
  let r = radiusFor(p);
  let world = p.pos + corner * r;

  var out : VSOut;
  out.clip = vec4<f32>(worldToClip(world, uni), 0.0, 1.0);
  out.localUV = corner;
  if (uni.colorMode == 6u) {
    out.rgb = labelColor(labels[ii]);
  } else {
    out.rgb = colorFor(p, uni);
  }
  out.kill = select(0u, 1u, p.kind != KIND_MATTER);
  return out;
}

@fragment
fn fs(in : VSOut) -> @location(0) vec4<f32> {
  if (in.kill == 1u) { discard; } // escaped / empty slot
  // Circle SDF in local quad space; antialias edge in screen space (spec §5.1).
  let d = length(in.localUV) - 1.0;
  let aa = fwidth(d);
  let a = 1.0 - smoothstep(-aa, aa, d);
  if (a < 0.01) { discard; }
  // Premultiplied alpha output to match the canvas alphaMode.
  return vec4<f32>(in.rgb * a, a);
}
