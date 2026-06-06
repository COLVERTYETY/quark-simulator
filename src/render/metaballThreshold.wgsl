// Metaball threshold pass (spec §5.2): reads the summed field texture and renders
// blobs where the field crosses a threshold, with a soft antialiased rim.

@group(0) @binding(0) var fieldTex : texture_2d<f32>;
@group(0) @binding(1) var fieldSampler : sampler;

struct VOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi : u32) -> VOut {
  var tri = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  let p = tri[vi];
  var out : VOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fs(in : VOut) -> @location(0) vec4<f32> {
  let s = textureSample(fieldTex, fieldSampler, in.uv);
  let field = s.a;
  // Soft isosurface: a single particle (peak ~1.0) reads as a blob; overlapping
  // particles push the field higher and merge into one shape.
  let edge = smoothstep(0.3, 0.85, field);
  if (edge < 0.01) { discard; }
  let col = s.rgb / max(s.a, 1e-4);
  // Slight rim brightening where the field is thin, for a gel-like look.
  let rim = 1.0 + 0.5 * (1.0 - smoothstep(0.3, 1.2, field));
  return vec4<f32>(col * rim * edge, edge);
}
